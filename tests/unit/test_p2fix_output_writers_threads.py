"""P2R-12: the results sink and the event log write on their own writer threads.

Defect: JsonlSink.__call__ and EventLog.event() wrote under their locks on the caller's thread (the
engine's emit thread; live alarm lines at once), and tick()/stats() took the same locks, so a
stalled output volume stopped every channel and froze status.json. Now the callers only encode
and queue: live mode never waits (a full queue drops and counts), video-clock mode waits for room
(back-pressure, nothing dropped), tick()/stats() never wait, and stats() shows writer_stalled_s.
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
from tests.unit.test_status_and_sink import result

FAST_S = 0.05  # K11: the calls return within 50 ms while a write() is blocked


class BlockingFile:
    """An open file whose write() blocks until ``gate`` is set (a stalled output volume). The stall
    ends by itself after ``hold_s`` (so a run against the pre-fix writers ends too)."""

    def __init__(self, fh, hold_s: float = 5.0):
        self.fh = fh
        self.hold_s = hold_s
        self.gate = threading.Event()
        self.entered = threading.Event()

    def write(self, b):
        self.entered.set()
        if not self.gate.wait(self.hold_s):
            self.gate.set()
        return self.fh.write(b)

    def tell(self):
        return self.fh.tell()

    def close(self):
        self.gate.set()
        self.fh.close()


def timed(fn) -> float:
    t0 = time.monotonic()
    fn()
    return time.monotonic() - t0


def rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


class LiveWritesNeverBlockTests(unittest.TestCase):
    def test_calls_return_at_once_while_a_write_is_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            sink = JsonlSink(Path(d) / "results.jsonl", [LiveClock()], live=True, flush_interval_s=0.0)
            log = EventLog(d, live=True, flush_interval_s=0.0)
            sblk, eblk = BlockingFile(sink._fh), BlockingFile(log.events.fh)
            sink._fh, log.events.fh = sblk, eblk
            try:
                first = [timed(lambda: sink(result(0))), timed(lambda: log.event({"kind": "alarm", "n": 0}))]
                self.assertTrue(sblk.entered.wait(2.0) and eblk.entered.wait(2.0))  # both writers are stuck
                took = {
                    "sink()": timed(lambda: sink(result(1))),
                    "event(alarm)": timed(lambda: log.event({"kind": "alarm", "n": 1})),
                    "candidate()": timed(lambda: log.candidate({"ch": "c", "n": 1})),
                    "sink.tick()": timed(sink.tick),
                    "log.tick()": timed(log.tick),
                    "sink.stats()": timed(sink.stats),
                    "log.stats()": timed(log.stats),
                    "counters": timed(lambda: (sink.lines, sink.lines_lost, log.lines_lost, log.write_errors)),
                }
                time.sleep(0.3)
                stalled = (sink.stats().get("writer_stalled_s"), log.stats().get("writer_stalled_s"))
            finally:
                sblk.gate.set()
                eblk.gate.set()
            sink.flush()
            log.flush()
            idle = (sink.stats().get("writer_stalled_s"), log.stats().get("writer_stalled_s"))
            sink.close()
            log.close()
            self.assertEqual([r["seq"] for r in rows(Path(d) / "results.jsonl")], [0, 1])
            self.assertEqual([r["n"] for r in rows(Path(d) / "events.jsonl")], [0, 1])
            self.assertEqual([r["n"] for r in rows(Path(d) / "candidates.jsonl")], [1])
        self.assertLess(max(first), FAST_S, first)
        for name, s in took.items():
            self.assertLess(s, FAST_S, f"{name} took {s:.3f} s while a write was blocked")
        self.assertTrue(all(s is not None and s >= 0.25 for s in stalled), stalled)  # the stall is visible
        self.assertEqual(idle, (0.0, 0.0))
        self.assertEqual((sink.lines, sink.lines_lost, sink.stats()["queue_dropped"]), (2, 0, 0))
        self.assertEqual((log.events.lines, log.candidates.lines, log.lines_lost), (2, 1, 0))

    def test_a_full_queue_drops_and_counts_in_live_mode(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=True, flush_interval_s=0.0)
            blk = BlockingFile(log.events.fh)
            log.events.fh = blk
            log.event({"kind": "update", "n": 0})
            self.assertTrue(blk.entered.wait(2.0))
            calls = 10_050  # more than the 10,000 lines one file's queue holds
            t0 = time.monotonic()
            with self.assertLogs("qsentry.events.log", level="WARNING") as logs:
                for n in range(1, calls):
                    log.event({"kind": "update", "n": n})
            spent = time.monotonic() - t0
            st = log.stats()
            blk.gate.set()
            log.close()
            written = rows(Path(d) / "events.jsonl")
        self.assertLess(spent, 5.0)  # never waited for the disk
        self.assertEqual(len(logs.output), 1)  # one rate-limited warning about the drops
        self.assertIn("queue full", logs.output[0])
        self.assertEqual(st.get("queue_dropped"), 49)
        self.assertEqual(st["lines_lost"], 49)
        self.assertEqual(log.events.lines + log.lines_lost, calls)
        self.assertEqual(len(written), log.events.lines)
        self.assertEqual([r["n"] for r in written], list(range(calls - 49)))  # the newest are dropped, in order


class VideoClockBackPressureTests(unittest.TestCase):
    def test_a_full_queue_makes_the_caller_wait_and_nothing_is_lost(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False, flush_interval_s=3600.0)
            blk = BlockingFile(log.events.fh, hold_s=20.0)
            log.events.fh = blk
            log.event({"n": 0})
            flusher = threading.Thread(target=log.flush, daemon=True)
            flusher.start()  # the writer takes line 0 and blocks in write()
            self.assertTrue(blk.entered.wait(5.0))
            calls = [0]
            total = 10_002  # line 0, then 10,000 that fill the queue, then one that has to wait

            def produce():
                for n in range(1, total):
                    log.event({"n": n})
                    calls[0] = n

            producer = threading.Thread(target=produce, daemon=True)
            producer.start()
            end = time.monotonic() + 20.0
            while calls[0] < total - 2 and time.monotonic() < end:
                time.sleep(0.01)
            time.sleep(0.3)
            waiting = (calls[0], producer.is_alive())
            took = [timed(log.stats), timed(log.tick), timed(lambda: log.lines_lost)]
            blk.gate.set()
            producer.join(20.0)
            flusher.join(20.0)
            log.close()
            written = rows(Path(d) / "events.jsonl")
        self.assertEqual(waiting, (total - 2, True))  # the last call waits for room ...
        self.assertTrue(all(s < FAST_S for s in took), took)  # ... without holding up stats() or tick()
        self.assertFalse(producer.is_alive())
        self.assertEqual((log.events.lines, log.lines_lost, log.stats()["queue_dropped"]), (total, 0, 0))
        self.assertEqual([r["n"] for r in written], list(range(total)))

    def test_a_write_stall_loses_nothing_in_video_clock_mode(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            sink = JsonlSink(path, [VideoClock()], live=False, flush_interval_s=0.0)
            blk = BlockingFile(sink._fh, hold_s=0.5)  # the first write stalls for 0.5 s
            sink._fh = blk
            for seq in range(200):
                sink(result(seq))
            sink.close()
            seqs = [r["seq"] for r in rows(path)]
        self.assertEqual(seqs, list(range(200)))
        self.assertEqual((sink.lines, sink.lines_lost), (200, 0))


class FlushAndRotationTests(unittest.TestCase):
    def test_flush_blocks_until_the_lines_are_written(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            sink = JsonlSink(path, [VideoClock()], live=False, flush_interval_s=3600.0)
            for seq in range(5):
                sink(result(seq))
            self.assertEqual(path.read_text(), "")  # queued: the interval has not passed
            sink.flush()
            self.assertEqual([r["seq"] for r in rows(path)], [0, 1, 2, 3, 4])
            sink.close()

    def test_a_batch_rotates_before_the_line_that_would_cross_the_bound(self):
        # K11: with lines batched by the writer, a rotated file still never exceeds rotate_bytes
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=True, rotate_bytes=300, flush_interval_s=3600.0)
            for i in range(40):
                log.event({"kind": "update", "n": i, "pad": "x" * 30})
            log.close()  # one batch of 40 lines
            files = sorted(Path(d).glob("events-*.jsonl"))
            sizes = [p.stat().st_size for p in files]
            ns = [r["n"] for p in files for r in rows(p)]
        self.assertTrue(all(0 < s <= 300 for s in sizes), sizes)
        self.assertEqual(ns, list(range(40)))
        with tempfile.TemporaryDirectory() as d:
            sink = JsonlSink(Path(d) / "results.jsonl", [LiveClock()], live=True, rotate_bytes=2000,
                             flush_interval_s=3600.0, include_perf=False)
            for seq in range(30):
                sink(result(seq))
            sink.close()
            files = sorted(Path(d).glob("results-*.jsonl"))
            sizes = [p.stat().st_size for p in files]
            seqs = [r["seq"] for p in files for r in rows(p)]
        self.assertGreater(len(files), 1)
        self.assertTrue(all(0 < s <= 2000 for s in sizes), sizes)
        self.assertEqual(seqs, list(range(30)))

    def test_a_single_line_larger_than_the_bound_gets_its_own_file(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=True, rotate_bytes=100, flush_interval_s=3600.0)
            log.event({"kind": "update", "n": 0})
            log.event({"kind": "update", "n": 1, "pad": "y" * 200})
            log.event({"kind": "update", "n": 2})
            log.close()
            per_file = [[r["n"] for r in rows(p)] for p in sorted(Path(d).glob("events-*.jsonl"))]
        self.assertEqual(per_file, [[0], [1], [2]])

    def test_stats_keys(self):
        with tempfile.TemporaryDirectory() as d:
            sink = JsonlSink(Path(d) / "results.jsonl", [VideoClock()], live=False)
            log = EventLog(d, live=False)
            s, e = sink.stats(), log.stats()
            sink.close()
            log.close()
        self.assertEqual(set(s), {"file", "lines", "lines_lost", "write_errors", "files_deleted", "queue_dropped",
                                  "writer_stalled_s"})
        self.assertEqual((s["queue_dropped"], s["writer_stalled_s"]), (0, 0.0))
        self.assertEqual((e["queue_dropped"], e["writer_stalled_s"]), (0, 0.0))
        self.assertEqual(e["events"], {"file": "events.jsonl", "lines": 0, "lines_lost": 0, "write_errors": 0})
        self.assertIsInstance(e["writer_stalled_s"], float)


if __name__ == "__main__":
    unittest.main()
