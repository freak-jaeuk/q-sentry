"""P2R-01 (c): the closed state of the results sink and the event log (K10).

Defect: JsonlSink had no closed state. A result emitted after close() (an emit thread that outlived
the engine's stop) made the next flush reopen results.jsonl, with 'wb' in video-clock mode, so the
run's lines were truncated away while status said lines_lost 0. Now close() is final: nothing is
written or reopened after it, late lines count in lines_lost, close() is idempotent, waits for the
writer for a bounded time (what is unwritten then counts lost) and releases a caller waiting for
room.
"""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.events import EventLog
from qsentry.sink.jsonl import JsonlSink
from tests.unit.test_p2fix_output_writers_threads import BlockingFile
from tests.unit.test_status_and_sink import result


def seqs(path: Path) -> list[int]:
    return [json.loads(x)["seq"] for x in path.read_text().splitlines()]


class LateLineTests(unittest.TestCase):
    def test_a_result_after_close_is_lost_and_never_reopens_the_file(self):
        for flush_interval_s in (0.0, 1.0):
            with self.subTest(flush_interval_s=flush_interval_s), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "results.jsonl"
                sink = JsonlSink(path, [VideoClock()], live=False, flush_interval_s=flush_interval_s)
                for seq in range(40):
                    sink(result(seq))
                sink.close()
                sink(result(40))  # a late result from an emit thread still running
                sink.flush()
                sink.tick()
                sink.close()  # idempotent
                self.assertEqual(seqs(path), list(range(40)))
                self.assertEqual((sink.lines, sink.lines_lost), (40, 1))
                self.assertEqual(sink.stats()["lines_lost"], 1)

    def test_live_rotated_sink_after_close(self):
        with tempfile.TemporaryDirectory() as d:
            sink = JsonlSink(Path(d) / "results.jsonl", [LiveClock()], live=True, rotate_bytes=10**6,
                             include_perf=False, flush_interval_s=0.0)
            for seq in range(3):
                sink(result(seq))
            sink.close()
            before = sorted(p.name for p in Path(d).iterdir())
            sink(result(3))
            time.sleep(0.05)
            after = sorted(p.name for p in Path(d).iterdir())
            self.assertEqual(before, after)
            self.assertEqual(seqs(sink.current_path), [0, 1, 2])
        self.assertEqual((sink.lines, sink.lines_lost), (3, 1))

    def test_event_log_after_close(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False)
            for n in range(40):
                log.event({"kind": "update", "seq": n})
            log.close()
            log.event({"kind": "alarm", "seq": 40})
            log.candidate({"ch": "c", "seq": 41})
            log.flush()
            log.tick()
            log.close()
            self.assertEqual(seqs(Path(d) / "events.jsonl"), list(range(40)))
            self.assertEqual((Path(d) / "candidates.jsonl").read_text(), "")
        self.assertEqual((log.events.lines, log.events.lines_lost, log.candidates.lines_lost, log.lines_lost),
                         (40, 1, 1, 2))


class BoundedCloseTests(unittest.TestCase):
    def test_close_gives_up_on_a_stuck_writer_and_counts_the_lines_lost(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            sink = JsonlSink(path, [VideoClock()], live=False, flush_interval_s=0.0)
            sink._writer.close_timeout_s = 0.3
            blk = BlockingFile(sink._fh, hold_s=30.0)
            sink._fh = blk
            sink(result(0))
            self.assertTrue(blk.entered.wait(2.0))  # the writer is stuck in write() with line 0
            for seq in range(1, 5):
                sink(result(seq))
            with self.assertLogs("qsentry.sink.jsonl", level="WARNING") as logs:
                t0 = time.monotonic()
                sink.close()
                took = time.monotonic() - t0
            at_close = (sink.lines, sink.lines_lost)
            sink(result(5))  # late
            blk.gate.set()  # the stall ends after close() gave up
            end = time.monotonic() + 5.0
            while sink.lines == 0 and time.monotonic() < end:
                time.sleep(0.01)
            time.sleep(0.05)
            final = (sink.lines, sink.lines_lost)
            on_disk = seqs(path)
        self.assertLess(took, 2.0)
        self.assertIn("did not finish", logs.output[0])
        self.assertEqual(at_close, (0, 5))  # every unwritten line counted lost when close() returned
        self.assertEqual(final, (1, 5))  # line 0 did reach the file later: counted written, not lost
        self.assertEqual(on_disk, [0])  # the queued lines were not written after close() gave up

    def test_close_releases_a_caller_waiting_for_room(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False, flush_interval_s=3600.0)
            log._writer.close_timeout_s = 0.3
            log._writer.max_lines = 3
            blk = BlockingFile(log.events.fh, hold_s=30.0)
            log.events.fh = blk
            log.event({"n": 0})
            threading.Thread(target=log.flush, daemon=True).start()
            self.assertTrue(blk.entered.wait(2.0))
            for n in range(1, 4):
                log.event({"n": n})  # fills the queue (3 lines)
            waiter = threading.Thread(target=log.event, args=({"n": 4},), daemon=True)
            waiter.start()
            time.sleep(0.2)
            self.assertTrue(waiter.is_alive())  # waits for room (video-clock back-pressure)
            with self.assertLogs("qsentry.events.log", level="WARNING"):
                log.close()
            waiter.join(1.0)
            released = not waiter.is_alive()
            lost = log.events.lines_lost
            blk.gate.set()
        self.assertTrue(released)
        self.assertEqual(lost, 5)  # 1 in flight + 3 queued + 1 waiting


if __name__ == "__main__":
    unittest.main()
