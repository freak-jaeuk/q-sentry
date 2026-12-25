"""Adversarial tests of retention, legal hold and destruction records (MUST-06 AC4; analysis R-S1
표준지침 42조②). Each test reproduces a defect found in review:

* a legal hold file with a misspelt key held nothing and the evidence was destroyed;
* hold paths written as ``./a/b``, ``a//b``, with blanks, back slashes or as an absolute path
  below the media root did not match, so held media was destroyed;
* destruction records were buffered until the end of the sweep: a sweep interrupted after deleting
  files left no record at all, and a damaged index value crashed the sweep after a deletion;
* orphaned temporary files were deleted even when their media was under legal hold;
* a hold file saved with a UTF-8 byte order mark stopped retention for good, and an unreadable
  media index made ``sweep()`` raise instead of returning a report.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.media.retention import DAY_NS, LegalHold, RetentionSweeper
from qsentry.media.storage import MediaIndex

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z


class SweepBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "media"
        self.root.mkdir()
        self.hold_file = self.root / "legal_hold.json"
        # P2D-11: an existing media root without its hold file is not swept; the operator writes
        # the empty hold file once (a test that wants holds overwrites it).
        self.hold_file.write_text('{"event_ids": [], "paths": []}\n')
        self.log_file = self.root / "destruction_log.jsonl"

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, rel, age_days=40.0, data=b"x" * 64):
        f = self.root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        t = (NOW - int(age_days * DAY_NS)) / 1e9
        os.utime(f, (t, t))
        return f

    def sweep(self, hold=None):
        if hold is not None:
            self.hold_file.write_text(hold if isinstance(hold, str) else json.dumps(hold))
        return RetentionSweeper(self.root, legal_hold_file=self.hold_file, destruction_log=self.log_file).sweep(NOW)

    def records(self):
        return [json.loads(x) for x in self.log_file.read_text().splitlines()] if self.log_file.exists() else []


class LegalHoldFileTests(SweepBase):
    def test_misspelt_key_stops_the_sweep_instead_of_holding_nothing(self):
        f = self.make("cam0/20261001/evA_clip.mp4")
        for bad in ({"event_id": ["evA"]}, {"eventIds": ["evA"]}, {"event_ids": [], "path": ["cam0/"]},
                    {"event_ids": ["evX"], "Paths": ["cam0/20261001/"]}):
            with self.subTest(hold=bad):
                with self.assertLogs("qsentry.media.retention", "ERROR"):
                    report = self.sweep(bad)
                self.assertIsNotNone(report.hold_error)
                self.assertIn("unknown key", report.hold_error)
                self.assertEqual(report.deleted, 0)
                self.assertTrue(f.exists(), "held evidence destroyed")
        self.assertEqual(self.records(), [])

    def test_comment_and_note_keys_are_allowed(self):
        f = self.make("cam0/20261001/evA_clip.mp4")
        report = self.sweep({"event_ids": ["evA"], "comment": "case 2026-17", "note": ["requested by police"]})
        self.assertIsNone(report.hold_error)
        self.assertEqual((report.held, report.deleted), (1, 0))
        self.assertTrue(f.exists())

    def test_hold_paths_are_normalised(self):
        rel = "cam0/20261001/abc_clip.mp4"
        variants = [
            f"./{rel}", "cam0//20261001/abc_clip.mp4", f"  {rel} ", "cam0\\20261001\\abc_clip.mp4",
            f"{self.root}/{rel}", f"{self.root.resolve()}/{rel}", "./cam0/20261001/", "cam0/./20261001",
            f"{self.root}/cam0/", "/cam0/20261001/abc_clip.mp4",
        ]
        for variant in variants:
            with self.subTest(path=variant):
                f = self.make(rel)
                report = self.sweep({"paths": [variant]})
                self.assertIsNone(report.hold_error)
                self.assertEqual((report.held, report.deleted), (1, 0))
                self.assertTrue(f.exists(), f"hold {variant!r} did not keep {rel}")
        self.assertEqual(self.records(), [])

    def test_whole_root_hold_and_dotdot(self):
        f = self.make("cam0/20261001/abc_clip.mp4")
        for everything in (".", "/", "./", str(self.root), f"{self.root}/"):
            with self.subTest(path=everything):
                report = self.sweep({"paths": [everything]})
                self.assertEqual((report.held, report.deleted), (1, 0))
                self.assertTrue(f.exists())
        with self.assertLogs("qsentry.media.retention", "ERROR"):
            report = self.sweep({"paths": ["../media/cam0/20261001/abc_clip.mp4"]})
        self.assertIn("..", report.hold_error)
        self.assertTrue(f.exists())
        report = self.sweep({"paths": ["", "  "], "event_ids": [" "]})  # blank entries hold nothing
        self.assertEqual(report.deleted, 1)

    def test_event_ids_with_blanks_and_plain_list_paths(self):
        a = self.make("cam0/20261001/evA_clip.mp4")
        b = self.make("cam1/20261001/evB_clip.mp4")
        report = self.sweep([" evA ", "./cam1/"])
        self.assertEqual((report.held, report.deleted), (2, 0))
        self.assertTrue(a.exists() and b.exists())

    def test_matching_stays_exact_for_other_paths(self):
        h = LegalHold(set(), {"./cam1/", "cam2//x.mp4"}, root=self.root)
        self.assertTrue(h.holds("cam1/d/a.mp4", None))
        self.assertTrue(h.holds("cam2/x.mp4", None))
        self.assertFalse(h.holds("cam10/d/a.mp4", None))
        self.assertFalse(h.holds("cam2/x.mp4.old/a.mp4", None))
        self.assertFalse(h.hold_all)

    def test_hold_file_with_a_byte_order_mark_is_read(self):
        # Saved as "UTF-8 with BOM" by a Windows editor: retention stopped for good before.
        f = self.make("cam0/20261001/evA_clip.mp4")
        g = self.make("cam0/20261001/evB_clip.mp4")
        self.hold_file.write_bytes(b"\xef\xbb\xbf" + json.dumps({"event_ids": ["evA"]}).encode())
        report = RetentionSweeper(self.root, legal_hold_file=self.hold_file, destruction_log=self.log_file).sweep(NOW)
        self.assertIsNone(report.hold_error)
        self.assertEqual((report.held, report.deleted), (1, 1))
        self.assertTrue(f.exists())
        self.assertFalse(g.exists())

    def test_unreadable_index_stops_the_sweep_with_a_report(self):
        f = self.make("cam0/20261001/evA_clip.mp4")
        (self.root / ".qsentry_media_index.jsonl").mkdir()  # reading the index fails
        with self.assertLogs("qsentry.media.retention", "ERROR"):
            report = self.sweep()
        self.assertIn("IsADirectoryError", report.index_error)  # a report, not an exception
        self.assertEqual(report.deleted, 0)
        self.assertTrue(f.exists())

    def test_orphaned_temporary_file_under_hold_is_kept(self):
        held = self.make("cam0/20261001/.evH_snapshot.jpg.123.tmp", age_days=2)
        free = self.make("cam0/20261001/.evF_snapshot.jpg.124.tmp", age_days=2)
        report = self.sweep({"event_ids": ["evH"]})
        self.assertTrue(held.exists(), "partial file of held media deleted")
        self.assertFalse(free.exists())
        self.assertEqual((report.orphans_held, report.orphans_deleted), (1, 1))
        self.assertEqual([r["path"] for r in self.records()], ["cam0/20261001/.evF_snapshot.jpg.124.tmp"])


class DestructionRecordTests(SweepBase):
    def test_interrupted_sweep_keeps_the_records_of_what_it_deleted(self):
        files = [self.make(f"cam0/20261001/ev{i}_clip.mp4") for i in range(3)]
        calls = {"n": 0}
        original = LegalHold.holds

        def interrupted(self_, rel, event_id):
            calls["n"] += 1
            if calls["n"] == 3:
                raise KeyboardInterrupt  # SIGINT / shutdown in the middle of a sweep
            return original(self_, rel, event_id)

        with mock.patch.object(LegalHold, "holds", interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.sweep()
        deleted = [f for f in files if not f.exists()]
        self.assertEqual(len(deleted), 2)
        self.assertEqual(sorted(r["path"] for r in self.records()),
                         sorted(f.relative_to(self.root).as_posix() for f in deleted),
                         "every deleted file needs its destruction record (표준지침 42조②)")
        for r in self.records():
            self.assertEqual((r["actor"], r["policy"], r["reason"]), ("housekeeper", "retention 30d",
                                                                        "retention period expired"))

    def test_damaged_index_value_neither_crashes_nor_loses_records(self):
        a = self.make("cam0/20261001/evA_clip.mp4")
        b = self.make("cam0/20261001/evB_clip.mp4")
        index = MediaIndex(self.root)
        index.append({"path": "cam0/20261001/evA_clip.mp4", "kind": "clip", "event_id": "evA",
                      "created_ns": -10 ** 30})  # far before the epoch: expired, not representable
        index.append({"path": "cam0/20261001/evB_clip.mp4", "kind": "clip", "event_id": "evB", "created_ns": True})
        report = self.sweep()
        self.assertEqual(report.deleted, 2)
        self.assertFalse(a.exists() or b.exists())
        recs = {r["path"]: r for r in self.records()}
        self.assertEqual(set(recs), {"cam0/20261001/evA_clip.mp4", "cam0/20261001/evB_clip.mp4"})
        self.assertIsNone(recs["cam0/20261001/evA_clip.mp4"]["created_at"])
        # a boolean is not a creation time: the file's mtime (40 days) is used
        self.assertEqual(recs["cam0/20261001/evB_clip.mp4"]["created_at"][:10], "2026-10-17")

    def test_records_are_written_one_by_one(self):
        # The record of a deletion is on disk before the next file is touched.
        files = [self.make(f"cam0/20261001/ev{i}_clip.mp4") for i in range(3)]
        seen = []
        original = RetentionSweeper._delete

        def delete(self_, path, report):
            seen.append(len(self.records()))
            return original(self_, path, report)

        with mock.patch.object(RetentionSweeper, "_delete", delete):
            report = self.sweep()
        self.assertEqual(report.deleted, 3)
        self.assertEqual(seen, [0, 1, 2])
        self.assertFalse(any(f.exists() for f in files))


if __name__ == "__main__":
    unittest.main()
