"""P2R-33: the results sink after a write cut off inside a line (a filling disk).

Defect: JsonlSink counted the whole batch lost when an OSError followed a partial write, did not
advance its byte count and kept no torn state, so the next record was glued to the cut line and
counted written while the cut batch's complete lines were counted lost. Now it counts the written
prefix exactly, puts a line break before the next line and checks the tail of a file it appends to
(as the event log already did; both share one writer).
"""

import errno
import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.events import EventLog
from qsentry.sink.jsonl import JsonlSink
from tests.unit.test_status_and_sink import result


class FillingDisk:
    """A file on a filling disk: a write that does not fit writes what fits (a short write), the
    next one fails with ENOSPC; ``free`` gives the space back."""

    def __init__(self, fh, free: int = 10**9):
        self.fh, self.free = fh, free

    def write(self, b) -> int:
        if self.free <= 0:
            raise OSError(errno.ENOSPC, "No space left on device")
        k = self.fh.write(bytes(b[:self.free]))
        self.free -= k
        return k

    def tell(self):
        return self.fh.tell()

    def close(self):
        self.fh.close()


def parse(path: Path) -> tuple[list[dict], list[bytes]]:
    good, bad = [], []
    for raw in path.read_bytes().split(b"\n"):
        if raw:
            try:
                good.append(json.loads(raw))
            except ValueError:
                bad.append(raw)
    return good, bad


class ShortWriteTests(unittest.TestCase):
    def run_sink(self, flush_interval_s: float):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            sink = JsonlSink(path, [VideoClock()], live=False, flush_interval_s=flush_interval_s)
            line = len(json.dumps(sink.record(result(0)), separators=(",", ":"))) + 1
            disk = FillingDisk(sink._fh)
            sink._fh = disk
            with self.assertLogs("qsentry.sink.jsonl", level="WARNING"):
                for seq in range(5):
                    sink(result(seq))
                sink.flush()
                disk.free = int(line * 2.5)  # the disk fills inside the 3rd line of the next 5
                for seq in range(5, 10):
                    sink(result(seq))
                sink.flush()
            disk.free = 10**9  # space is back
            for seq in range(10, 15):
                sink(result(seq))
            sink.close()
            good, bad = parse(path)
        return sink, good, bad

    def check(self, sink, good, bad):
        seqs = [r["seq"] for r in good]
        self.assertEqual(len(bad), 1, bad)  # only the cut line itself, on its own line
        self.assertEqual(sink.lines, len(good))
        self.assertEqual(sink.lines + sink.lines_lost, 15)
        self.assertEqual(seqs, [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14])
        self.assertGreaterEqual(sink.write_errors, 1)
        self.assertTrue(bad[0].startswith(b'{"ch":"c0","seq":7,'))

    def test_batched_lines(self):
        self.check(*self.run_sink(3600.0))

    def test_line_by_line(self):
        self.check(*self.run_sink(0.0))

    def test_event_log_same_disk(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False, flush_interval_s=3600.0)
            disk = FillingDisk(log.candidates.fh)
            log.candidates.fh = disk
            recs = [{"seq": s, "pad": "z" * 40} for s in range(15)]
            line = len(json.dumps(recs[0], separators=(",", ":"))) + 1
            with self.assertLogs("qsentry.events.log", level="WARNING"):
                for r in recs[:5]:
                    log.candidate(r)
                log.flush()
                disk.free = int(line * 2.5)
                for r in recs[5:10]:
                    log.candidate(r)
                log.flush()
            disk.free = 10**9
            for r in recs[10:]:
                log.candidate(r)
            log.close()
            good, bad = parse(Path(d) / "candidates.jsonl")
        self.assertEqual(len(bad), 1)
        self.assertEqual([r["seq"] for r in good], [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14])
        self.assertEqual((log.candidates.lines, log.candidates.lines + log.candidates.lines_lost), (12, 15))

    def test_append_to_a_file_cut_by_an_earlier_run(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            path.write_bytes(b'{"ch":"c0","seq":1}\n{"ch":"c0","se')
            sink = JsonlSink(path, [LiveClock()], live=True, append=True, include_perf=False)
            sink(result(2))
            sink.close()
            parts = path.read_bytes().split(b"\n")
        self.assertEqual(parts[:2], [b'{"ch":"c0","seq":1}', b'{"ch":"c0","se'])
        self.assertEqual(json.loads(parts[2])["seq"], 2)
        self.assertEqual(parts[3:], [b""])
        self.assertEqual((sink.lines, sink.lines_lost), (1, 0))

    def test_append_to_an_intact_file_adds_no_blank_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            path.write_bytes(b'{"ch":"c0","seq":1}\n')
            sink = JsonlSink(path, [LiveClock()], live=True, append=True, include_perf=False)
            sink(result(2))
            sink.close()
            lines = path.read_text().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertEqual(json.loads(lines[1])["seq"], 2)

    def test_a_cut_line_does_not_follow_into_the_next_rotated_file(self):
        with tempfile.TemporaryDirectory() as d:
            sink = JsonlSink(Path(d) / "results.jsonl", [LiveClock()], live=True, rotate_bytes=1, include_perf=False,
                             flush_interval_s=0.0)
            disk = FillingDisk(sink._fh, free=30)  # the first line is cut after 30 bytes
            sink._fh = disk
            with self.assertLogs("qsentry.sink.jsonl", level="WARNING"):
                sink(result(0))
                sink.flush()
            sink(result(1))  # rotates: a fresh file starts with the line itself
            sink.close()
            files = sorted(Path(d).glob("results-*.jsonl"))
            first, second = (p.read_bytes() for p in files)
        self.assertEqual(len(first), 30)
        self.assertEqual(json.loads(second)["seq"], 1)
        self.assertEqual((sink.lines, sink.lines_lost), (1, 1))


if __name__ == "__main__":
    unittest.main()
