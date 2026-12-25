"""Decision P2D-03 (B-dedup), retention side: re-notification alarms request their
media under numbered names ``<event_id>_<n>_snapshot.jpg`` / ``<event_id>_<n>_clip.mp4`` (n = 1, 2,
... per incident and kind). Retention treats them as product media: they match the product layout,
are deleted after ``retention_days`` with a destruction record, orphaned temporary files of them are
cleaned, and an event-id hold keeps them. These pins pass before the change too (the product pattern
already admits ``<uuid>_<n>``); they keep it that way.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.media import make_sweeper
from qsentry.media.config import MediaConfig
from qsentry.media.retention import DAY_NS
from qsentry.media.storage import is_product_path, temp_target

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-00000000abcd"
OTHER = "0190a1b2-0000-7000-8000-00000000ef01"
DAY = "cam01/20261001"


class ProductPatternTests(unittest.TestCase):
    def test_numbered_names_are_product_paths(self):
        for name in (f"{EID}_1_snapshot.jpg", f"{EID}_12_clip.mp4", f"{EID}_snapshot.jpg", f"{EID}_clip.mp4"):
            with self.subTest(name=name):
                self.assertTrue(is_product_path(f"{DAY}/{name}"))
        for name in (f"{EID}_snapshot_1.jpg", f"{EID}_clip_2.mp4", f"{EID}_1_snapshot.png"):
            with self.subTest(name=name):
                self.assertFalse(is_product_path(f"{DAY}/{name}"))
        self.assertEqual(temp_target(f".{EID}_3_snapshot.jpg.4242.tmp"), f"{EID}_3_snapshot.jpg")


class RetentionOfNumberedFilesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.root = self.base / "media"
        self.root.mkdir()
        (self.root / "legal_hold.json").write_text(json.dumps({"event_ids": [], "paths": []}))

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, rel, age_days=40.0):
        f = self.root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"media")
        t = NOW - int(age_days * DAY_NS)
        os.utime(f, ns=(t, t))
        return f

    def sweep(self, event_ids=()):
        (self.root / "legal_hold.json").write_text(json.dumps({"event_ids": list(event_ids), "paths": []}))
        return make_sweeper(MediaConfig(dir=str(self.root)), self.base / "out").sweep(NOW)

    def records(self):
        log = self.root / "destruction_log.jsonl"
        return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    def test_swept_after_retention_and_held_by_event_id(self):
        held = [self.make(f"{DAY}/{EID}_{n}_{kind}") for n, kind in ((1, "snapshot.jpg"), (2, "snapshot.jpg"),
                                                                    (1, "clip.mp4"), (12, "clip.mp4"))]
        free = [self.make(f"{DAY}/{OTHER}_1_snapshot.jpg"), self.make(f"{DAY}/{OTHER}_3_clip.mp4")]
        young = self.make(f"{DAY}/{OTHER}_4_clip.mp4", age_days=2)
        orphan = self.make(f"{DAY}/.{OTHER}_2_snapshot.jpg.4242.tmp", age_days=1)
        report = self.sweep(event_ids=[EID.upper()])
        self.assertIsNone(report.hold_error)
        self.assertEqual((report.scanned, report.expired, report.held, report.deleted), (7, 6, 4, 2))
        self.assertEqual((report.orphans_deleted, report.ignored, report.holds_unmatched), (1, 0, 0))
        self.assertTrue(all(f.exists() for f in held))
        self.assertFalse(any(f.exists() for f in free))
        self.assertTrue(young.exists())
        self.assertFalse(orphan.exists())
        recs = {r["path"]: r["reason"] for r in self.records()}
        self.assertEqual(recs, {f"{DAY}/{OTHER}_1_snapshot.jpg": "retention period expired",
                                f"{DAY}/{OTHER}_3_clip.mp4": "retention period expired",
                                f"{DAY}/.{OTHER}_2_snapshot.jpg.4242.tmp": "orphaned temporary file"})
        report = self.sweep()  # the hold released
        self.assertEqual(report.deleted, 4)
        self.assertEqual(len(self.records()), 7)


if __name__ == "__main__":
    unittest.main()
