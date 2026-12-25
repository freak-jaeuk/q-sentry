"""EventLog: urgent media lines in live mode (decision P2D-17 (c)) and the mode of
the folder it creates (decision P2D-10)."""

import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.events import EventLog

MEDIA = {"kind": "media", "event_id": "e1", "ch": "cam1", "media": "snapshot", "state": "complete",
         "path": "cam1/20261126/e1_snapshot.jpg", "sha256": "0" * 64, "start_t": 1.0, "end_t": 1.0,
         "request_id": "e1:snapshot", "size_bytes": 1234, "error": None}


def _lines(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text().splitlines()]


def _wait_for_lines(path: Path, n: int, timeout_s: float) -> list[dict]:
    deadline = time.monotonic() + timeout_s
    while True:
        rows = _lines(path)
        if len(rows) >= n or time.monotonic() >= deadline:
            return rows
        time.sleep(0.02)


class UrgentMediaLineTests(unittest.TestCase):
    def test_a_live_media_line_reaches_the_file_without_waiting_for_the_flush_interval(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, True, flush_interval_s=3600.0)
            self.addCleanup(log.close)
            log.event(MEDIA)  # no alarm line after it
            rows = _wait_for_lines(Path(d) / "events.jsonl", 1, 1.0)
            log.close()
        self.assertEqual(rows, [MEDIA])

    def test_other_live_lines_still_wait_for_the_flush_interval(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, True, flush_interval_s=3600.0)
            self.addCleanup(log.close)
            log.event({"kind": "update", "event_id": "e1", "ch": "cam1", "t": 1.0})
            log.candidate({"ch": "cam1", "seq": 1, "kind": "media"})  # candidates.jsonl lines are never urgent
            rows = _wait_for_lines(Path(d) / "events.jsonl", 1, 0.3)
            cands = _lines(Path(d) / "candidates.jsonl")
            log.close()
            after = _lines(Path(d) / "events.jsonl")
        self.assertEqual((rows, cands), ([], []))
        self.assertEqual(len(after), 1)  # written at close

    def test_explicit_urgent_kinds_and_video_clock_mode_are_unchanged(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            explicit = EventLog(a, True, flush_interval_s=3600.0, urgent_kinds=("alarm",))
            self.addCleanup(explicit.close)
            video = EventLog(b, False, flush_interval_s=3600.0)
            self.addCleanup(video.close)
            explicit.event(MEDIA)
            video.event(MEDIA)
            rows = _wait_for_lines(Path(a) / "events.jsonl", 1, 0.3) + _wait_for_lines(Path(b) / "events.jsonl", 1,
                                                                                     0.05)
            explicit.close()
            video.close()
        self.assertEqual(rows, [])


class FolderModeTests(unittest.TestCase):
    def setUp(self):
        self.old_umask = os.umask(0o022)
        self.addCleanup(os.umask, self.old_umask)

    @staticmethod
    def mode(p: Path) -> int:
        return stat.S_IMODE(os.stat(p).st_mode)

    def test_a_missing_folder_is_created_0750(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "parent" / "out"
            log = EventLog(out, False)
            log.event({"kind": "end", "event_id": "e1"})
            log.close()
            self.assertEqual(self.mode(out), 0o750)
            self.assertEqual(self.mode(out.parent), 0o755)  # missing ancestors: the default mode
            self.assertEqual(len(_lines(out / "events.jsonl")), 1)

    def test_an_existing_folder_keeps_its_mode(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            out.mkdir(mode=0o755)
            log = EventLog(out, True, flush_interval_s=3600.0)
            log.close()
            self.assertEqual(self.mode(out), 0o755)


if __name__ == "__main__":
    unittest.main()
