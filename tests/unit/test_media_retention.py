"""Retention with legal hold and destruction records (MUST-06 AC4; analysis R-S1 표준지침 42조②)."""

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import IPPP, FakeChannel, ring_packets, wait_results
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.media.config import MediaConfig
from qsentry.media.retention import DAY_NS, LegalHold, RetentionSweeper, iso_utc
from qsentry.media.storage import INDEX_NAME, MediaIndex
from qsentry.media.worker import MediaWorker

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "media"
        self.root.mkdir()
        # P2D-11: an existing media root is swept only once its hold file exists; the operator
        # writes the empty one once (sweeper(hold) overwrites it).
        (self.root / "legal_hold.json").write_text('{"event_ids": [], "paths": []}\n')
        self.index = MediaIndex(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, rel, age_days=None, mtime_days=None, event=None, sha="ab" * 32, kind="clip", data=b"x" * 100):
        f = self.root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        if mtime_days is not None:
            t = (NOW - int(mtime_days * DAY_NS)) / 1e9
            os.utime(f, (t, t))
        if age_days is not None:
            self.index.append({"path": rel, "kind": kind, "state": "complete", "event_id": event, "sha256": sha,
                               "size_bytes": len(data), "created_ns": NOW - int(age_days * DAY_NS)})
        return f

    def sweeper(self, hold=None, **kw):
        hold_file = self.root / "legal_hold.json"
        if hold is not None:
            hold_file.write_text(hold if isinstance(hold, str) else json.dumps(hold))
        return RetentionSweeper(self.root, legal_hold_file=hold_file, destruction_log=self.root / "destruction_log.jsonl",
                                **kw)

    def records(self):
        p = self.root / "destruction_log.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []

    def test_sweep_with_index_mtime_fallback_and_holds(self):
        self.make("cam0/20261001/evA_snapshot.jpg", age_days=40, event="evA", kind="snapshot")
        self.make("cam0/20261001/evB_clip.mp4", age_days=40, event="evB")
        self.make("cam0/20261124/evC_clip.mp4", age_days=2, event="evC", mtime_days=90)  # index wins over mtime
        self.make("cam1/20261001/evD_snapshot.jpg", mtime_days=40)  # no index entry: mtime
        self.make("cam2/20261002/evE_clip.mp4", mtime_days=40)
        self.make("cam2/20261026/evF-x_clip.mp4", mtime_days=31)
        self.make("notes.txt", mtime_days=400)
        self.make("cam0/20261124/.evX_snapshot.jpg.123.tmp", mtime_days=1)
        self.make("cam0/20261125/.evY_snapshot.jpg.124.tmp", mtime_days=60 / 86400)  # being written right now
        outside = Path(self._tmp.name) / "outside.jpg"
        outside.write_bytes(b"keep")
        t = (NOW - 100 * DAY_NS) / 1e9
        os.utime(outside, (t, t))
        (self.root / "cam1/link.jpg").symlink_to(outside)
        report = self.sweeper({"event_ids": ["evB", "evF"], "paths": ["cam2/20261002/"]}).sweep(NOW)
        self.assertEqual((report.scanned, report.expired, report.held, report.deleted), (6, 5, 3, 2))
        self.assertEqual((report.orphans_deleted, report.errors), (1, 0))
        self.assertGreaterEqual(report.ignored, 2)  # notes.txt, the symlink
        left = sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())
        self.assertIn("cam0/20261001/evB_clip.mp4", left)
        self.assertIn("cam0/20261124/evC_clip.mp4", left)
        self.assertIn("cam2/20261002/evE_clip.mp4", left)
        self.assertIn("cam2/20261026/evF-x_clip.mp4", left)  # held by event id in the file name
        self.assertIn("notes.txt", left)
        self.assertIn("cam0/20261125/.evY_snapshot.jpg.124.tmp", left)
        self.assertNotIn("cam0/20261001/evA_snapshot.jpg", left)
        self.assertNotIn("cam1/20261001/evD_snapshot.jpg", left)
        self.assertTrue(outside.exists())
        self.assertFalse((self.root / "cam1/20261001").exists())  # emptied day directory removed
        recs = {r["path"]: r for r in self.records()}
        self.assertEqual(set(recs), {"cam0/20261001/evA_snapshot.jpg", "cam1/20261001/evD_snapshot.jpg",
                                     "cam0/20261124/.evX_snapshot.jpg.123.tmp"})
        a = recs["cam0/20261001/evA_snapshot.jpg"]
        self.assertEqual(a["sha256"], "ab" * 32)
        self.assertEqual((a["kind"], a["event_id"], a["size_bytes"]), ("snapshot", "evA", 100))
        self.assertEqual(a["deleted_at"], "2026-11-26T00:00:00.000Z")
        self.assertEqual(a["created_at"], iso_utc(NOW - 40 * DAY_NS))
        self.assertEqual((a["policy"], a["actor"], a["reason"]), ("retention 30d", "housekeeper", "retention period expired"))
        d = recs["cam1/20261001/evD_snapshot.jpg"]
        self.assertIsNone(d["sha256"])
        self.assertEqual(d["created_at"], iso_utc(NOW - 40 * DAY_NS))
        self.assertEqual(recs["cam0/20261124/.evX_snapshot.jpg.123.tmp"]["reason"], "orphaned temporary file")
        idx = self.index.load()
        self.assertEqual(set(idx), {"cam0/20261001/evB_clip.mp4", "cam0/20261124/evC_clip.mp4"})  # compacted
        self.assertTrue((self.root / INDEX_NAME).exists())
        again = self.sweeper({"event_ids": ["evB", "evF"], "paths": ["cam2/20261002/"]}).sweep(NOW)
        self.assertEqual((again.deleted, again.held), (0, 3))
        self.assertEqual(len(self.records()), 3)

    def test_hold_list_form_and_release(self):
        self.make("cam0/d/ev1_clip.mp4", age_days=31, event="ev1")
        self.assertEqual(self.sweeper(["ev1"]).sweep(NOW).held, 1)
        self.assertTrue((self.root / "cam0/d/ev1_clip.mp4").exists())
        self.assertEqual(self.sweeper([]).sweep(NOW).deleted, 1)  # hold released

    def test_bad_hold_file_deletes_nothing(self):
        self.make("cam0/d/ev1_clip.mp4", age_days=31, event="ev1")
        for bad in ("{not json", json.dumps({"event_ids": "ev1"}), json.dumps([1, 2]), json.dumps(7)):
            with self.subTest(bad=bad):
                with self.assertLogs("qsentry.media.retention", "ERROR"):
                    report = self.sweeper(bad).sweep(NOW)
                self.assertIsNotNone(report.hold_error)
                self.assertEqual(report.deleted, 0)
                self.assertTrue((self.root / "cam0/d/ev1_clip.mp4").exists())

    def test_missing_hold_file_deletes_nothing(self):
        # P2D-11: a configured hold file that does not exist meant 'no hold' and the clip was
        # deleted; now nothing is deleted and the report says why (fail safe).
        f = self.make("cam0/d/ev1_clip.mp4", age_days=31, event="ev1")
        with self.assertLogs("qsentry.media.retention", "ERROR"):
            report = RetentionSweeper(self.root, legal_hold_file=self.root / "none.json").sweep(NOW)
        self.assertEqual((report.deleted, report.hold_file_present), (0, False))
        self.assertIn("legal hold file not found", report.hold_error)
        self.assertTrue(f.exists())
        self.assertEqual(self.records(), [])
        report = RetentionSweeper(self.root, legal_hold_file=self.root / "legal_hold.json").sweep(NOW)
        self.assertEqual(report.deleted, 1)
        self.assertEqual(len(self.records()), 1)  # default log: <root>/destruction_log.jsonl

    def test_unwritable_destruction_log_still_reports_records(self):
        self.make("cam0/d/ev1_clip.mp4", age_days=31, event="ev1")
        log_dir = self.root / "logdir"
        log_dir.mkdir()
        sw = RetentionSweeper(self.root, destruction_log=log_dir)  # a directory: appends fail
        with self.assertLogs("qsentry.media.retention", "ERROR") as cm:
            report = sw.sweep(NOW)
        self.assertEqual(report.deleted, 1)
        self.assertIsNotNone(report.log_error)
        self.assertTrue(any("ev1_clip.mp4" in line for line in cm.output))

    def test_policy_text_and_retention_period(self):
        self.make("cam0/d/a.mp4", age_days=0.6)
        self.make("cam0/d/b.mp4", age_days=0.4)
        sw = self.sweeper(None, retention_days=0.5)
        self.assertEqual(sw.policy, "retention 0.5d")
        self.assertEqual(sw.sweep(NOW).deleted, 1)
        self.assertEqual(self.records()[0]["policy"], "retention 0.5d")
        self.assertEqual(MediaConfig(retention_days=30).retention_policy(), "retention 30d")

    def test_legal_hold_matching(self):
        h = LegalHold({"e1"}, {"cam1/", "/cam2/x.mp4", "cam3"})
        self.assertTrue(h.holds("cam0/d/a.mp4", "e1"))
        self.assertTrue(h.holds("cam0/d/e1_clip.mp4", None))
        self.assertTrue(h.holds("cam1/d/a.mp4", None))
        self.assertTrue(h.holds("cam2/x.mp4", None))
        self.assertTrue(h.holds("cam3/d/a.mp4", None))
        self.assertFalse(h.holds("cam10/d/a.mp4", None))
        self.assertFalse(h.holds("cam2/x.mp4.old/a.mp4", "e2"))

    def test_sweeps_media_made_by_the_worker(self):
        cfg = MediaConfig(min_free_mb=0.0, fsync=False)
        w = MediaWorker(cfg, self.root, live=True, wall_ns=lambda: NOW - 31 * DAY_NS)
        ch = FakeChannel(w)
        ch.segment(IPPP)
        w.start()
        try:
            ch.feed(ring_packets(IPPP))
            w.request(MediaRequest("r1", MediaKind.SNAPSHOT, "cam0", 0, "ev9", 3.0, 38400, "cam0/20261026/ev9_snapshot.jpg"))
            done = [r for r in wait_results(w, 1) if r.state is MediaState.COMPLETE][0]
        finally:
            w.close()
        report = self.sweeper(None).sweep(NOW)
        self.assertEqual(report.deleted, 1)
        rec = self.records()[0]
        self.assertEqual((rec["path"], rec["sha256"], rec["event_id"]), (done.rel_path, done.sha256, "ev9"))
        self.assertEqual(rec["created_at"], iso_utc(NOW - 31 * DAY_NS))
        self.assertEqual(self.index.load(), {})

    def test_index_keeps_the_earliest_creation_time(self):
        self.make("cam0/d/c.mp4")
        self.index.append({"path": "cam0/d/c.mp4", "state": "generating", "created_ns": NOW - 5})
        self.index.append({"path": "cam0/d/c.mp4", "state": "complete", "sha256": "cd" * 32, "created_ns": NOW})
        self.index.append({"path": "cam0/d/c.mp4", "state": "complete", "created_ns": None})
        e = self.index.load()["cam0/d/c.mp4"]
        self.assertEqual((e["state"], e["created_ns"]), ("complete", NOW - 5))
        with open(self.root / INDEX_NAME, "ab") as fh:
            fh.write(b'{"path": "torn')  # a torn last line is skipped
        self.assertEqual(len(self.index.load()), 1)
        self.assertEqual(self.index.compact(), 1)

    def test_hold_by_the_index_event_id_only(self):
        # The file name does not contain the id: only the index entry ties it to the held event.
        f = self.make("cam0/20261001/renamed_clip.mp4", age_days=40, event="evZ", mtime_days=40)
        report = self.sweeper({"event_ids": ["evZ"]}).sweep(NOW)
        self.assertEqual((report.held, report.deleted), (1, 0))
        self.assertTrue(f.exists(), "held evidence (index event id) destroyed")

    def test_orphan_age_guard_is_relative_to_now(self):
        fresh = self.make("cam0/20261125/.ev1_snapshot.jpg.4242.tmp", mtime_days=600 / 86400)
        old = self.make("cam0/20261125/.ev2_snapshot.jpg.4243.tmp", mtime_days=2 / 24)
        report = self.sweeper(None).sweep(NOW)
        self.assertTrue(fresh.exists(), "temporary file of a snapshot being written deleted")
        self.assertFalse(old.exists())
        self.assertEqual((report.orphans_deleted, report.orphans_held), (1, 0))

    def test_empty_or_missing_root(self):
        self.assertEqual(RetentionSweeper(Path(self._tmp.name) / "nope").sweep(NOW).scanned, 0)
        self.assertEqual(self.sweeper(None).sweep(time.time_ns()).deleted, 0)


if __name__ == "__main__":
    unittest.main()
