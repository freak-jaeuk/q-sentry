"""Which files the retention sweep may delete (P2R-03, review C016; MUST-06 AC4). Before the fix
every old .jpg/.jpeg/.mp4 below media.dir was deleted and recorded as 'retention period expired',
also files Q-SENTRY never wrote (a VMS export, the channel's own input clip). Product media are
exactly the files of the product layout (design 16장; contract K15)::

    <safe_component(channel id)>/<YYYYMMDD>/<safe_component(event id)>_snapshot.jpg | _clip.mp4

plus write_atomic's temporary files ``.<name>.<pid>.tmp`` next to them, plus any file with a media
index entry (live mode). Video-clock media have no index entry, so the layout alone must count.
Everything else is counted as ``ignored`` and never deleted.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.events.records import safe_component, utc_day
from qsentry.media.retention import DAY_NS, RetentionSweeper
from qsentry.media.storage import MediaIndex

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-000000000000"


class ScopeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve() / "share"
        self.root.mkdir()
        self.log_file = self.root / "destruction_log.jsonl"

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, rel, age_days=60.0):
        f = self.root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 10)
        t = NOW - int(age_days * DAY_NS)
        os.utime(f, ns=(t, t))
        return f

    def sweep(self):
        return RetentionSweeper(self.root, destruction_log=self.log_file).sweep(NOW)

    def records(self):
        return [json.loads(x) for x in self.log_file.read_text().splitlines()] if self.log_file.exists() else []

    def test_only_product_media_is_deleted(self):
        foreign = [self.make("input/people.mp4"), self.make("VMS_export/x.mp4")]
        product = self.make(f"cam0/20261001/{EID}_clip.mp4")
        report = self.sweep()
        self.assertFalse(product.exists())
        for f in foreign:
            self.assertTrue(f.exists(), f"{f.relative_to(self.root)} is not Q-SENTRY media but was deleted")
        self.assertEqual([r["path"] for r in self.records()], [f"cam0/20261001/{EID}_clip.mp4"])
        self.assertEqual((report.scanned, report.expired, report.deleted, report.errors), (1, 1, 1, 0))
        self.assertGreaterEqual(report.ignored, 2)
        self.assertTrue((self.root / "input").is_dir())  # only folders the sweep emptied are removed

    def test_names_next_to_the_layout_are_not_product_media(self):
        keep = [
            "cam0/20261001/notes.mp4",                 # no _snapshot.jpg / _clip.mp4 suffix
            f"cam0/20261001/{EID}_snapshot.jpeg",      # the layout writes .jpg
            f"cam0/20261001/{EID}_CLIP.MP4",           # the layout writes lower case
            f"cam0/2026100/{EID}_clip.mp4",            # 7 digits
            f"cam0/2026-10-01/{EID}_clip.mp4",
            f"cam0/20261001/sub/{EID}_clip.mp4",       # too deep
            f"20261001/{EID}_clip.mp4",                # too shallow
            f"{EID}_clip.mp4",
            f"caméra/20261001/{EID}_clip.mp4",         # safe_component never writes this
            f"cam0/20261001/{EID} copy_clip.mp4",
            "cam0/20261001/_clip.mp4",                 # no event id part
            "x" * 65 + f"/20261001/{EID}_clip.mp4",    # longer than safe_component allows
        ]
        files = [self.make(rel) for rel in keep]
        report = self.sweep()
        self.assertEqual([f.relative_to(self.root).as_posix() for f in files if not f.exists()], [])
        self.assertEqual((report.scanned, report.deleted), (0, 0))
        self.assertEqual(report.ignored, len(keep))
        self.assertEqual(self.records(), [])

    def test_paths_built_like_the_events_layer_are_product_media(self):
        rels = [f"{safe_component(cid)}/{utc_day(wall)}/{safe_component(eid)}{suffix}"
                for cid, wall, eid, suffix in (
                    ("cam 01/측면", NOW - 40 * DAY_NS, EID, "_snapshot.jpg"),
                    ("a.b-c_d" * 12, None, EID.upper(), "_clip.mp4"),  # 84 characters: cut to 64
                    ("cam02", NOW - 31 * DAY_NS, "ev.1-x", "_clip.mp4"))]
        files = [self.make(rel) for rel in rels]
        report = self.sweep()
        self.assertEqual([f for f in files if f.exists()], [])
        self.assertEqual(sorted(r["path"] for r in self.records()), sorted(rels))
        self.assertEqual((report.deleted, report.ignored), (3, 0))

    def test_a_file_with_an_index_entry_is_product_media(self):
        rel = "cam0/ev1_snapshot.jpg"  # outside the layout, but the live worker indexed it
        f = self.make(rel)
        MediaIndex(self.root).append({"path": rel, "kind": "snapshot", "event_id": "ev1", "sha256": "ab" * 32,
                                      "created_ns": NOW - 40 * DAY_NS})
        report = self.sweep()
        self.assertFalse(f.exists())
        self.assertEqual(report.deleted, 1)
        self.assertEqual(self.records()[0]["sha256"], "ab" * 32)

    def test_temporary_files(self):
        product_tmp = self.make(f"cam0/20261001/.{EID}_snapshot.jpg.123.tmp", age_days=2)
        indexed_tmp = self.make(".ev1_snapshot.jpg.7.tmp", age_days=2)  # temporary file of an indexed name
        MediaIndex(self.root).append({"path": "ev1_snapshot.jpg", "created_ns": NOW - DAY_NS})
        foreign = [self.make(rel, age_days=2) for rel in (
            "VMS_export/.x.mp4.99.tmp", "cam0/20261001/.notes.txt.5.tmp", f"cam0/.{EID}_snapshot.jpg.8.tmp",
            f"cam0/20261001/.{EID}_snapshot.jpg.tmp", f"cam0/20261001/.{EID}_snapshot.jpg.12a.tmp")]
        report = self.sweep()
        self.assertFalse(product_tmp.exists())
        self.assertFalse(indexed_tmp.exists())
        self.assertEqual([f for f in foreign if not f.exists()], [])
        self.assertEqual(report.orphans_deleted, 2)
        self.assertGreaterEqual(report.ignored, len(foreign))
        self.assertEqual(sorted(r["path"] for r in self.records()),
                         sorted([".ev1_snapshot.jpg.7.tmp", f"cam0/20261001/.{EID}_snapshot.jpg.123.tmp"]))

    def test_non_utf8_name_in_a_product_folder_is_ignored(self):
        p = os.path.join(os.fsencode(self.root), b"cam0/20261001/" + "증거".encode("cp949") + b"_clip.mp4")
        os.makedirs(os.path.dirname(p))
        with open(p, "wb") as fh:
            fh.write(b"x")
        os.utime(p, ns=(NOW - 60 * DAY_NS,) * 2)
        report = self.sweep()
        self.assertTrue(os.path.exists(p))
        self.assertEqual((report.deleted, report.ignored), (0, 1))


if __name__ == "__main__":
    unittest.main()
