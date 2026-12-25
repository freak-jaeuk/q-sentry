"""P2R-13 and P2R-34: rotated file names and retention of the results sink and the event log.

P2R-13 defect: retention sorted the names as strings and deleted from the front, so past index
9999 (4-digit names) or after a start with the wall clock behind an earlier run it deleted the
newest closed files. Now names carry an 8-digit number and retention orders by a parsed key
(earlier runs first by start tag and number, then this run by number); other names are left alone.

P2R-34 defect: retention ran only at a rotation, so restarts that never rotate kept every run's
files beyond the limits. Now it also runs after the first open when rotating.
"""

import datetime as _dt
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.clock import LiveClock
from qsentry.events import EventLog
from qsentry.sink.jsonl import JsonlSink, rotated_files, rotated_key
from tests.unit.test_status_and_sink import result

DAY = 86400.0
BIG = 64 * 1024 * 1024


def clock_at(*fields):
    """A stand-in for the writers' ``_dt`` module whose ``datetime.now`` returns a fixed UTC time."""

    class Fixed(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return _dt.datetime(*fields, tzinfo=_dt.timezone.utc)

    return types.SimpleNamespace(datetime=Fixed, timezone=_dt.timezone)


def names(d: str, stem: str) -> list[str]:
    return sorted(p.name for p in Path(d).iterdir() if p.name.startswith(stem + "-"))


def seqs(path: Path) -> list[int]:
    return [json.loads(x)["seq"] for x in path.read_text().splitlines()]


def live_sink(d: str, **kw) -> JsonlSink:
    kw.setdefault("flush_interval_s", 0.0)
    return JsonlSink(Path(d) / "results.jsonl", [LiveClock()], live=True, include_perf=False, append=True, **kw)


class NameTests(unittest.TestCase):
    def test_rotated_names_have_eight_digits_and_parse(self):
        with tempfile.TemporaryDirectory() as d:
            with mock.patch("qsentry.sink.jsonl._dt", clock_at(2026, 11, 28, 1, 2, 3)):
                sink = live_sink(d, rotate_bytes=1)
            with mock.patch("qsentry.events.log._dt", clock_at(2026, 11, 28, 1, 2, 4)):
                log = EventLog(d, live=True, rotate_bytes=1, flush_interval_s=0.0)
            for seq in range(2):
                sink(result(seq))
                log.event({"kind": "update", "n": seq})
            sink.close()
            log.close()
            self.assertEqual(names(d, "results"), ["results-20261128T010203Z-00000000.jsonl",
                                                   "results-20261128T010203Z-00000001.jsonl"])
            self.assertEqual(names(d, "events"), ["events-20261128T010204Z-00000000.jsonl",
                                                  "events-20261128T010204Z-00000001.jsonl"])
        base = Path("/x/results.jsonl")
        self.assertEqual(rotated_key(base, "results-20261128T010203Z-0042.jsonl"), ("20261128T010203Z", 42))
        self.assertEqual(rotated_key(base, "results-20261128T010203Z-100000000.jsonl"), ("20261128T010203Z", 10**8))
        for other in ("results.jsonl", "results-notes.jsonl", "results-20261128T010203Z-12.jsonl",
                      "results-20261128T010203Z-0001.jsonl.bak", "events-20261128T010203Z-0001.jsonl"):
            self.assertIsNone(rotated_key(base, other), other)


class OrderTests(unittest.TestCase):
    def test_index_past_9998_keeps_the_newest(self):
        # the contract's case (K11): index preset to 9998, retain 3
        with tempfile.TemporaryDirectory() as d:
            sink = live_sink(d, rotate_bytes=1, retain_files=3)
            sink._file.index = 9998
            log = EventLog(d, live=True, rotate_bytes=1, retain_files=3, flush_interval_s=0.0)
            log.events.index = 9998
            for seq in range(6):
                sink(result(seq))
                log.event({"kind": "update", "seq": seq})
            sink.close()
            log.close()
            kept = {stem: [rotated_key(Path(d) / f"{stem}.jsonl", n)[1] for n in names(d, stem)]
                    for stem in ("results", "events")}
            last = {stem: [seqs(Path(d) / n) for n in names(d, stem)] for stem in ("results", "events")}
        self.assertEqual(kept["results"], [10000, 10001, 10002])  # this run's first file (seq 0) went first
        self.assertEqual(kept["events"], [10000, 10001, 10002])
        self.assertEqual(last["results"], [[3], [4], [5]])
        self.assertEqual(last["events"], [[3], [4], [5]])

    def test_numbers_are_ordered_as_numbers_not_as_names(self):
        # 99,999,999 -> 100,000,000 changes the width: name order would delete the newest file
        with tempfile.TemporaryDirectory() as d:
            sink = live_sink(d, rotate_bytes=1, retain_files=3)
            sink._file.index = 99_999_998
            for seq in range(5):
                sink(result(seq))
            sink.close()
            kept = [(rotated_key(Path(d) / "results.jsonl", n)[1], seqs(Path(d) / n)) for n in names(d, "results")]
        self.assertEqual(sorted(kept), [(99_999_999, [2]), (100_000_000, [3]), (100_000_001, [4])])

    def test_earlier_runs_and_four_digit_names_go_first_oldest_first(self):
        with tempfile.TemporaryDirectory() as d:
            old = ["results-20250101T000000Z-9998.jsonl", "results-20250101T000000Z-9999.jsonl",
                   "results-20250101T000000Z-10000.jsonl", "results-20250102T000000Z-0000.jsonl"]
            for i, n in enumerate(old):
                (Path(d) / n).write_text(json.dumps({"seq": -1 - i}) + "\n")
            sink = live_sink(d, rotate_bytes=1, retain_files=4)
            sink(result(0))
            sink(result(1))
            sink.close()
            left = names(d, "results")
        # 6 rotated files, retain 4: the two oldest of the earlier runs go (9998 before 10000)
        self.assertEqual([n for n in left if n in old], old[2:])
        self.assertEqual(len(left), 4)

    def test_a_start_with_the_clock_behind_keeps_the_new_runs_files(self):
        with tempfile.TemporaryDirectory() as d:
            run1 = live_sink(d, rotate_bytes=1, retain_files=3)
            log1 = EventLog(d, live=True, rotate_bytes=1, retain_files=3, flush_interval_s=0.0)
            for seq in range(3):
                run1(result(seq))
                log1.event({"kind": "update", "seq": seq})
            run1.close()
            log1.close()
            # the second start has its wall clock at 2000-01-01 (before NTP sync)
            with mock.patch("qsentry.sink.jsonl._dt", clock_at(2000, 1, 1, 0, 0, 5)):
                run2 = live_sink(d, rotate_bytes=1, retain_files=3)
            with mock.patch("qsentry.events.log._dt", clock_at(2000, 1, 1, 0, 0, 5)):
                log2 = EventLog(d, live=True, rotate_bytes=1, retain_files=3, flush_interval_s=0.0)
            for seq in range(100, 105):
                run2(result(seq))
                log2.event({"kind": "update", "seq": seq})
            run2.close()
            log2.close()
            kept = {stem: sorted(s for n in names(d, stem) for s in seqs(Path(d) / n)) for stem in ("results", "events")}
            tags = {stem: {n.split("-")[1] for n in names(d, stem)} for stem in ("results", "events")}
        self.assertEqual(kept, {"results": [102, 103, 104], "events": [102, 103, 104]})
        self.assertEqual(tags, {"results": {"20000101T000005Z"}, "events": {"20000101T000005Z"}})

    def test_names_of_another_form_are_never_deleted_or_counted(self):
        with tempfile.TemporaryDirectory() as d:
            keep = ["events-notes.jsonl", "events-20250101T000000Z-12.jsonl", "events-20250101T000000Z-0001.jsonl.gz"]
            for n in keep:
                (Path(d) / n).write_text("x" * 5000)
            (Path(d) / "events-20250101T000000Z-0002.jsonl").mkdir()  # a folder with a rotated name
            stale = Path(d) / "events-20250101T000000Z-0003.jsonl"
            stale.write_text("{}\n")
            log = EventLog(d, live=True, rotate_bytes=1, retain_bytes=60, flush_interval_s=0.0)  # 24-byte lines
            for i in range(4):
                log.event({"kind": "update", "n": i})
            log.close()
            left = sorted(p.name for p in Path(d).iterdir())
            rotated = [n for n in left if rotated_key(Path(d) / "events.jsonl", n)]
        for n in keep + ["events-20250101T000000Z-0002.jsonl"]:
            self.assertIn(n, left)
        self.assertNotIn(stale.name, left)
        self.assertEqual(len([n for n in rotated if "20250101" not in n]), 3)  # not crowded out by the 'x' files

    def test_rotated_files_lists_oldest_first(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("results-20250101T000000Z-10000.jsonl", "results-20250101T000000Z-9999.jsonl",
                      "results-20240101T000000Z-00000005.jsonl", "results.jsonl", "results-x.jsonl"):
                (Path(d) / n).write_text("")
            got = [p.name for p in rotated_files(Path(d) / "results.jsonl")]
        self.assertEqual(got, ["results-20240101T000000Z-00000005.jsonl", "results-20250101T000000Z-9999.jsonl",
                               "results-20250101T000000Z-10000.jsonl"])


class StartupRetentionTests(unittest.TestCase):
    def test_restarts_that_never_rotate_keep_the_limits(self):
        with tempfile.TemporaryDirectory() as d:
            for k in range(4):  # 4 short runs (distinct start tags), each far below rotate_bytes/rotate_s
                with mock.patch("qsentry.events.log._dt", clock_at(2026, 11, 28, 1, 0, k)):
                    log = EventLog(d, live=True, rotate_bytes=BIG, rotate_s=DAY, retain_files=2)
                log.event({"kind": "alarm", "run": k})
                log.candidate({"ch": "c", "run": k})
                log.close()
                with mock.patch("qsentry.sink.jsonl._dt", clock_at(2026, 11, 28, 1, 0, k)):
                    sink = live_sink(d, rotate_bytes=BIG, rotate_s=3600.0, retain_files=2)
                sink(result(k))
                sink.close()
            left = {stem: names(d, stem) for stem in ("events", "candidates", "results")}
            runs = [json.loads(x)["run"] for n in left["events"] for x in (Path(d) / n).read_text().splitlines()]
        self.assertEqual({k: len(v) for k, v in left.items()}, {"events": 2, "candidates": 2, "results": 2})
        self.assertEqual(runs, [2, 3])  # the newest runs are kept
        self.assertEqual(log.stats()["files_deleted"], 2)
        self.assertEqual(sink.files_deleted, 1)

    def test_startup_retention_by_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            for k in range(3):
                (Path(d) / f"results-20250101T00000{k}Z-00000000.jsonl").write_text("x" * 600 + "\n")
            sink = live_sink(d, rotate_bytes=BIG, retain_bytes=1500)
            left = names(d, "results")
            deleted = sink.files_deleted
            sink.close()
        self.assertEqual(deleted, 1)
        self.assertNotIn("results-20250101T000000Z-00000000.jsonl", left)  # the oldest went
        self.assertEqual(len(left), 3)

    def test_rotation_off_means_no_retention(self):
        with tempfile.TemporaryDirectory() as d:
            stale = Path(d) / "events-20250101T000000Z-0000.jsonl"
            stale.write_text("{}\n" * 100)
            log = EventLog(d, live=True, retain_files=1, retain_bytes=10)  # rotation 0/0: one plain file
            log.event({"kind": "alarm"})
            log.close()
            self.assertTrue(stale.exists())
            self.assertTrue((Path(d) / "events.jsonl").exists())
            self.assertNotIn("files_deleted", log.stats())


if __name__ == "__main__":
    unittest.main()
