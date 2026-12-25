"""Legal hold defects found in the P2 review (MUST-06 AC4; design 16장: a hold file that cannot be
read stops deletion, a hold must never be lost silently). Each test failed before the fix:

* P2R-02: a hold file entry that exists but cannot be read (a dangling link to a share that is not
  mounted, a link loop) read as 'no holds' and the held clip was deleted; a hold file in a folder
  that cannot be searched made ``sweep()`` raise instead of returning a report. A hold file with
  no directory entry at all meant 'no holds' until P2D-11; it now stops deletion as well (an
  existing media root is not swept until its hold file exists).
* P2R-04: an absolute hold path that names the media root through another spelling (an install
  reached through a link) held nothing, and an absolute path outside the root (a typo) was turned
  into a root-relative path that held nothing, silently.
* P2R-30: event ids were compared case-sensitively, so a hold naming the UUID in upper case, in
  braces or as a ``urn:uuid:`` held nothing.
* Holds that match no media file are counted in the report (``holds_unmatched``) and logged.

Round-1 review: a hold naming an existing file that is not product media is not counted as a typo
(R1-5); a stale ``/cam07/...`` entry names both readings in ``hold_error`` (R1-5); a hold file
larger than ``HOLD_FILE_MAX_BYTES`` is refused instead of read whole (R1-8).
"""

import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.media import make_sweeper, retention
from qsentry.media.config import MediaConfig
from qsentry.media.retention import DAY_NS, LegalHold
from qsentry.media.storage import MediaIndex

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "5cbaf7ab-cc9f-8d8f-9b38-b91c5063d526"  # an event id as the events layer writes it (lower-case UUID)
LOG = "qsentry.media.retention"


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.root = self.base / "media"
        self.root.mkdir()
        self.hold_file = self.root / "legal_hold.json"
        self.log_file = self.root / "destruction_log.jsonl"

    def tearDown(self):
        for d in self.base.rglob("*"):
            if d.is_dir() and not d.is_symlink():
                os.chmod(d, 0o755)
        os.chmod(self.base, 0o755)
        self._tmp.cleanup()

    def make(self, rel, age_days=40.0, root=None):
        f = (root or self.root) / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"evidence")
        t = NOW - int(age_days * DAY_NS)
        os.utime(f, ns=(t, t))
        return f

    def sweep(self, hold=None, root=None, **media):
        """A sweep as the pipeline builds it (parse result -> make_sweeper)."""
        if hold is not None:
            self.hold_file.write_text(hold if isinstance(hold, str) else json.dumps(hold))
        cfg = MediaConfig(dir=str(root or self.root), **media)
        return make_sweeper(cfg, self.base / "out").sweep(NOW)

    def records(self):
        return [json.loads(x) for x in self.log_file.read_text().splitlines()] if self.log_file.exists() else []


class HoldFileUnreachableTests(Base):
    """P2R-02 (C006)."""

    def assert_nothing_deleted(self, report, *files):
        for f in files:
            self.assertTrue(f.exists(), f"{f.name} deleted although the hold file could not be read")
        self.assertEqual((report.deleted, report.expired), (0, 0))
        self.assertIsNotNone(report.hold_error)
        self.assertIn("unreadable", report.hold_error)
        self.assertEqual(self.records(), [])

    def test_dangling_link_to_a_share_that_is_not_mounted_deletes_nothing(self):
        held = self.make(f"cam01/20261001/{EID}_clip.mp4")
        other = self.make("cam01/20261001/0190a1b2-0000-7000-8000-000000000001_clip.mp4")
        self.hold_file.symlink_to(self.base / "share_not_mounted" / "legal_hold.json")
        with self.assertLogs(LOG, "ERROR"):
            report = self.sweep()
        self.assert_nothing_deleted(report, held, other)

    def test_link_loop_deletes_nothing(self):
        held = self.make(f"cam01/20261001/{EID}_clip.mp4")
        second = self.root / "hold2.json"
        self.hold_file.symlink_to(second)
        second.symlink_to(self.hold_file)
        with self.assertLogs(LOG, "ERROR"):
            report = self.sweep()
        self.assert_nothing_deleted(report, held)

    @unittest.skipIf(os.geteuid() == 0, "root can search any folder")
    def test_hold_file_in_a_folder_that_cannot_be_searched_gives_a_report(self):
        held = self.make(f"cam01/20261001/{EID}_clip.mp4")
        legal = self.base / "legal"
        legal.mkdir()
        (legal / "hold.json").write_text(json.dumps({"event_ids": [EID]}))
        os.chmod(legal, 0o600)  # no search permission: the stat of the file fails with EACCES
        with self.assertLogs(LOG, "ERROR"):
            report = self.sweep(legal_hold_file=str(legal / "hold.json"))  # a report, not an exception
        self.assert_nothing_deleted(report, held)
        self.assertIn("PermissionError", report.hold_error)

    def test_hold_file_that_is_not_a_regular_file_deletes_nothing(self):
        held = self.make(f"cam01/20261001/{EID}_clip.mp4")
        os.mkfifo(self.hold_file)  # reading it would block the sweep forever
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("report", self.sweep()), daemon=True)
        with self.assertLogs(LOG, "ERROR"):
            t.start()
            t.join(10)
        self.assertFalse(t.is_alive(), "the sweep blocked on a FIFO hold file")
        self.assert_nothing_deleted(out["report"], held)

    def test_missing_hold_file_deletes_nothing(self):
        # P2D-11: a hold file with no directory entry at all meant 'no holds' and this clip was
        # deleted. Now nothing is deleted until the file exists, whether the default path or an
        # explicitly configured one is absent (fail safe; P2R-02 covered entries that exist).
        f = self.make(f"cam01/20261001/{EID}_clip.mp4")
        for where in (None, str(self.base / "elsewhere" / "hold.json")):
            media = {} if where is None else {"legal_hold_file": where}
            with self.subTest(legal_hold_file=where), self.assertLogs(LOG, "ERROR"):
                report = self.sweep(**media)
            self.assertTrue(f.exists(), "clip deleted although the hold file does not exist")
            self.assertEqual((report.deleted, report.expired), (0, 0))
            self.assertTrue(report.hold_error.startswith("legal hold file not found"), report.hold_error)
            self.assertIs(report.hold_file_present, False)
        self.hold_file.write_text('{"event_ids": [], "paths": []}\n')  # what the operator writes once
        report = self.sweep()
        self.assertIsNone(report.hold_error)
        self.assertEqual((report.deleted, report.hold_file_present, report.holds_loaded), (1, True, 0))
        self.assertFalse(f.exists())

    def test_readable_link_still_holds(self):
        held = self.make(f"cam01/20261001/{EID}_clip.mp4")
        real = self.base / "legal_real.json"
        real.write_text(json.dumps([EID]))
        self.hold_file.symlink_to(real)
        report = self.sweep()
        self.assertEqual((report.held, report.deleted, report.hold_error), (1, 0, None))
        self.assertTrue(held.exists())


class AbsoluteHoldPathTests(Base):
    """P2R-04 (C007)."""

    def setUp(self):
        super().setUp()
        # The install is reached through a link: <base>/share -> <base>/disk1; the media root is
        # known by its real path, the operator copies paths through the link.
        self.real_root = self.base / "disk1" / "media"
        self.real_root.mkdir(parents=True)
        self.alias = self.base / "share"
        self.alias.symlink_to(self.base / "disk1")
        self.hold_file = self.real_root / "legal_hold.json"
        self.log_file = self.real_root / "destruction_log.jsonl"

    def test_absolute_path_through_a_linked_install_holds(self):
        rel = f"cam01/20261001/{EID}_clip.mp4"
        held = self.make(rel, root=self.real_root)
        free = self.make("cam01/20261001/0190a1b2-0000-7000-8000-000000000002_clip.mp4", root=self.real_root)
        report = self.sweep({"paths": [str(self.alias / "media" / rel)]}, root=self.real_root)
        self.assertIsNone(report.hold_error)
        self.assertTrue(held.exists(), "held evidence destroyed")
        self.assertFalse(free.exists())
        self.assertEqual((report.held, report.deleted), (1, 1))

    def test_absolute_folder_path_through_a_linked_install_holds_everything_below(self):
        a = self.make(f"cam01/20261001/{EID}_clip.mp4", root=self.real_root)
        b = self.make(f"cam01/20261001/{EID}_snapshot.jpg", root=self.real_root)
        c = self.make("cam02/20261001/0190a1b2-0000-7000-8000-000000000003_clip.mp4", root=self.real_root)
        report = self.sweep({"paths": [f"{self.alias}/media/cam01/"]}, root=self.real_root)
        self.assertEqual((report.held, report.deleted), (2, 1))
        self.assertTrue(a.exists() and b.exists())
        self.assertFalse(c.exists())
        report = self.sweep({"paths": [f"{self.alias}/media/cam02"]}, root=self.real_root)  # folder without '/'
        self.assertIsNone(report.hold_error)

    def test_root_configured_through_the_link_and_the_hold_written_with_the_real_path(self):
        rel = f"cam01/20261001/{EID}_clip.mp4"
        held = self.make(rel, root=self.real_root)
        report = self.sweep({"paths": [str(self.real_root / rel)]}, root=self.alias / "media")
        self.assertEqual((report.held, report.deleted, report.hold_error), (1, 0, None))
        self.assertTrue(held.exists())

    def test_absolute_path_outside_the_media_root_fails_safe(self):
        rel = f"cam01/20261001/{EID}_clip.mp4"
        held = self.make(rel, root=self.real_root)
        other = self.make("cam01/20261001/0190a1b2-0000-7000-8000-000000000004_clip.mp4", root=self.real_root)
        for typo in (str(self.base / "disk1" / "medai" / rel), "/srv/elsewhere/media/" + rel):
            with self.subTest(hold=typo):
                with self.assertLogs(LOG, "ERROR"):
                    report = self.sweep({"paths": [typo]}, root=self.real_root)
                self.assertIn("outside the media root", report.hold_error or "")
                self.assertEqual(report.deleted, 0)
                self.assertTrue(held.exists() and other.exists(), "the sweep went on with a hold it could not place")

    def test_root_relative_leading_slash_still_holds(self):
        # The tested convention: '/cam01/...' names a path below the media root.
        rel = f"cam01/20261001/{EID}_clip.mp4"
        held = self.make(rel, root=self.real_root)
        report = self.sweep({"paths": ["/" + rel, "/cam01/20261001/"]}, root=self.real_root)
        self.assertEqual((report.held, report.deleted, report.hold_error), (1, 0, None))
        self.assertTrue(held.exists())

    def test_whole_root_forms_still_hold_everything(self):
        f = self.make(f"cam01/20261001/{EID}_clip.mp4", root=self.real_root)
        for everything in ("/", str(self.real_root), f"{self.alias}/media", f"{self.alias}/media/"):
            with self.subTest(hold=everything):
                report = self.sweep({"paths": [everything]}, root=self.real_root)
                self.assertEqual((report.held, report.deleted, report.hold_error), (1, 0, None))
                self.assertTrue(f.exists())

    def test_hold_built_without_a_root_keeps_the_root_relative_reading(self):
        h = LegalHold(set(), {"/cam2/x.mp4"})
        self.assertTrue(h.holds("cam2/x.mp4", None))


class EventIdCaseTests(Base):
    """P2R-30 (C008)."""

    def files(self):
        named = self.make(f"cam01/20261001/{EID}_clip.mp4")  # video-clock media: no index entry
        rel = "cam01/20261002/renamed_snapshot.jpg"  # the id only in the index entry
        indexed = self.make(rel)
        MediaIndex(self.root).append({"path": rel, "kind": "snapshot", "event_id": EID,
                                      "created_ns": NOW - 40 * DAY_NS})
        return named, indexed

    def test_upper_case_event_id_holds(self):
        named, indexed = self.files()
        report = self.sweep({"event_ids": [EID.upper()]})
        self.assertTrue(named.exists() and indexed.exists(), "held evidence destroyed")
        self.assertEqual((report.held, report.deleted), (2, 0))

    def test_other_spellings_of_the_uuid_hold(self):
        named, indexed = self.files()
        for spelling in ("{" + EID + "}", "urn:uuid:" + EID, EID.replace("-", "").upper(),
                         " {" + EID.upper() + "} "):
            with self.subTest(hold=spelling):
                report = self.sweep([spelling])  # plain list form: id and path
                self.assertEqual((report.held, report.deleted, report.hold_error), (2, 0, None))
                self.assertTrue(named.exists() and indexed.exists())

    def test_ids_that_are_not_uuids_match_without_case(self):
        f = self.make("cam01/20261001/evA-17_clip.mp4")
        report = self.sweep({"event_ids": ["EVA-17"]})
        self.assertEqual((report.held, report.deleted), (1, 0))
        self.assertTrue(f.exists())

    def test_matching_stays_exact_otherwise(self):
        h = LegalHold({EID.upper()}, set())
        self.assertTrue(h.holds("cam01/d/x_clip.mp4", EID))
        self.assertTrue(h.holds(f"cam01/d/{EID}_clip.mp4", None))
        self.assertFalse(h.holds("cam01/d/x_clip.mp4", "5cbaf7ab-cc9f-8d8f-9b38-b91c5063d527"))
        self.assertFalse(h.holds("cam01/d/x_clip.mp4", None))


class UnmatchedHoldTests(Base):
    """A hold entry that matches no media file (a typo) is counted and logged, never silent."""

    def test_entries_matching_no_media_are_counted_and_logged(self):
        self.make(f"cam01/20261001/{EID}_clip.mp4")
        self.make("cam02/20261125/0190a1b2-0000-7000-8000-000000000005_clip.mp4", age_days=1)
        hold = {"event_ids": [EID, "0190a1b2-0000-7000-8000-00000000000f"],
                "paths": ["cam02/20261125/", "cam09/"]}
        with self.assertLogs(LOG, "WARNING") as cm:
            report = self.sweep(hold)
        self.assertEqual((report.held, report.deleted), (1, 0))
        self.assertEqual(report.holds_unmatched, 2)  # the second id and cam09/; cam02 holds a recent file
        self.assertTrue(any("2 " in line and "match no media" in line for line in cm.output), cm.output)
        self.assertEqual(report.as_dict()["holds_unmatched"], 2)

    def test_no_warning_when_every_entry_matches(self):
        self.make(f"cam01/20261001/{EID}_clip.mp4")
        with self.assertNoLogs(LOG, "WARNING"):
            report = self.sweep({"event_ids": [EID], "paths": ["cam01/"]})
        self.assertEqual(report.holds_unmatched, 0)
        with self.assertNoLogs(LOG, "WARNING"):
            report = self.sweep({"paths": ["/"]})  # the whole root
        self.assertEqual(report.holds_unmatched, 0)

    def test_hold_naming_an_existing_file_that_is_not_product_media_is_not_a_typo(self):
        # Round-1 review R1-5: the hold names something that exists; the sweep never deletes it anyway.
        (self.root / "VMS_export").mkdir()
        (self.root / "VMS_export" / "x.mp4").write_bytes(b"export")
        (self.root / "cam05").mkdir()  # an empty channel folder
        with self.assertNoLogs(LOG, "WARNING"):
            report = self.sweep({"paths": ["VMS_export/x.mp4", "/VMS_export/", "cam05/"]})
        self.assertEqual((report.holds_unmatched, report.hold_error), (0, None))
        self.assertTrue((self.root / "VMS_export" / "x.mp4").exists())


class StaleAndLargeHoldTests(Base):
    """Round-1 review R1-5 and R1-8."""

    def test_stale_root_relative_hold_names_both_readings(self):
        f = self.make(f"cam01/20261001/{EID}_clip.mp4")
        with self.assertLogs(LOG, "ERROR"):
            report = self.sweep({"paths": ["/cam07/20261001/old_clip.mp4"]})  # cam07 is gone
        self.assertIn("names nothing below the media root", report.hold_error or "")
        self.assertIn("/<folder>/", report.hold_error)
        self.assertIn("until the hold file is corrected", report.hold_error)
        self.assertEqual(report.deleted, 0)
        self.assertTrue(f.exists())

    def test_hold_file_larger_than_the_cap_deletes_nothing(self):
        f = self.make(f"cam01/20261001/{EID}_clip.mp4")
        text = json.dumps({"comment": "x" * 200, "event_ids": []})
        with mock.patch.object(retention, "HOLD_FILE_MAX_BYTES", len(text) - 1):
            with self.assertLogs(LOG, "ERROR"):
                report = self.sweep(text)
        self.assertIn("unreadable", report.hold_error or "")
        self.assertIn("larger than", report.hold_error)
        self.assertEqual(report.deleted, 0)
        self.assertTrue(f.exists())
        with mock.patch.object(retention, "HOLD_FILE_MAX_BYTES", len(text)):  # at the cap: read as usual
            report = self.sweep(text)
        self.assertEqual((report.hold_error, report.deleted), (None, 1))


if __name__ == "__main__":
    unittest.main()
