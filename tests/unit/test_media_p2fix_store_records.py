"""Destruction records and media index lines found broken in the P2 review (MUST-06 AC4; analysis
R-S1 표준지침 42조②: a record for every deletion). Each test failed before the fix:

* P2R-15: a media file whose name is not valid UTF-8 was unlinked and then writing its record raised
  UnicodeEncodeError: no record anywhere and ``sweep()`` raised (later files and the compaction
  skipped).
* P2R-31: after a short write (a full disk) the destruction log and the media index ended in a torn
  line; the next record or entry was glued to it and lost to every reader.

``WriteOnlyLogTests`` guards a regression of the first P2R-31 fix (round-1 review R1-4): it passed
before the fix and failed after it, when the log was opened for reading too.
"""

import errno
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.media.retention import DAY_NS, RetentionSweeper
from qsentry.media.storage import INDEX_NAME, MediaIndex

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
LOG = "qsentry.media.retention"
CP949 = "증거".encode("cp949")  # not valid UTF-8: os.walk returns it with surrogate escapes


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve() / "media"
        self.root.mkdir()
        # P2D-11: an existing media root is swept only once its hold file exists (operator, once).
        (self.root / "legal_hold.json").write_text('{"event_ids": [], "paths": []}\n')
        self.log_file = self.root / "destruction_log.jsonl"
        self.index = MediaIndex(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, rel: str | bytes, age_days=40.0, index=False) -> bytes:
        rel_b = rel if isinstance(rel, bytes) else rel.encode()
        p = os.path.join(os.fsencode(self.root), rel_b)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(b"x" * 100)
        t = NOW - int(age_days * DAY_NS)
        os.utime(p, ns=(t, t))
        if index:
            self.index.append({"path": os.fsdecode(rel_b), "kind": "clip", "event_id": "ev", "sha256": "ab" * 32,
                               "size_bytes": 100, "created_ns": t})
        return p

    def sweeper(self, **kw):
        kw.setdefault("destruction_log", self.log_file)
        return RetentionSweeper(self.root, legal_hold_file=self.root / "legal_hold.json", **kw)

    def lines(self) -> tuple[list[dict], list[bytes]]:
        ok, bad = [], []
        for raw in self.log_file.read_bytes().splitlines():
            try:
                ok.append(json.loads(raw))
            except ValueError:
                bad.append(raw)
        return ok, bad


def short_then_enospc(suffix: str):
    """os.write that writes half of the first buffer for a file whose path ends with ``suffix`` and
    fails with ENOSPC after that (a disk with room for half a record)."""
    real_write = os.write
    torn: set[int] = set()

    def write(fd, data):
        try:
            path = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            path = ""
        if path.endswith(suffix) and len(data) >= 2:
            if fd not in torn:
                torn.add(fd)
                return real_write(fd, bytes(data[: len(data) // 2]))
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_write(fd, data)

    return write


class NonUtf8NameTests(Base):
    """P2R-15 (C005). Product media can carry such a name only through an index entry (product
    names are ASCII, P2R-03), so the files here are indexed."""

    def test_every_deleted_file_has_a_record_and_the_sweep_completes(self):
        names = [b"cam01/20261001/a_snapshot.jpg", b"cam01/20261001/" + CP949 + b"_snapshot.jpg",
                 b"cam02/20261001/z_clip.mp4"]
        paths = [self.make(n, index=True) for n in names]
        report = self.sweeper().sweep(NOW)  # must not raise
        self.assertEqual((report.deleted, report.errors, report.log_error), (3, 0, None))
        self.assertFalse(any(os.path.exists(p) for p in paths))
        recs, bad = self.lines()
        self.assertEqual(bad, [])
        self.assertEqual(sorted(os.fsencode(r["path"]) for r in recs), sorted(names),
                         "every deleted file needs its destruction record (표준지침 42조②)")
        self.assertEqual(self.index.load(), {})  # the sweep went on to the compaction
        self.assertTrue(self.log_file.read_bytes().isascii())  # the name is escaped (\udcXX), not lost

    def test_record_goes_to_the_error_log_when_the_log_cannot_be_written(self):
        p = self.make(b"cam01/20261001/" + CP949 + b"_clip.mp4", index=True)
        log_dir = self.root / "logdir"
        log_dir.mkdir()
        with self.assertLogs(LOG, "ERROR") as cm:
            report = self.sweeper(destruction_log=log_dir).sweep(NOW)  # a folder: appends fail
        self.assertEqual(report.deleted, 1)
        self.assertFalse(os.path.exists(p))
        self.assertIsNotNone(report.log_error)
        rec = [line for line in cm.output if "destruction record:" in line]
        self.assertEqual(len(rec), 1)
        self.assertIn("\\udc", rec[0])  # escaped, so the record survives any log encoding


class TornTailTests(Base):
    """P2R-31 (C018)."""

    def test_fragment_at_the_end_of_the_log_does_not_swallow_the_next_record(self):
        self.log_file.write_bytes(b'{"path":"cam0/20261001/old_snapshot.jpg","sha2')
        self.make("cam0/20261002/f00_snapshot.jpg")
        report = self.sweeper().sweep(NOW)
        self.assertEqual((report.deleted, report.errors), (1, 0))
        recs, bad = self.lines()
        self.assertEqual([r["path"] for r in recs], ["cam0/20261002/f00_snapshot.jpg"])
        self.assertEqual(bad, [b'{"path":"cam0/20261001/old_snapshot.jpg","sha2'])  # the fragment stays as it was

    def test_short_write_then_the_next_sweep_on_a_healthy_disk(self):
        self.make("cam0/20261001/e00_snapshot.jpg")
        self.make("cam0/20261001/e01_snapshot.jpg")
        with mock.patch("os.write", short_then_enospc("destruction_log.jsonl")):
            with self.assertLogs(LOG, "ERROR") as cm:
                first = self.sweeper().sweep(NOW)
        self.assertEqual(first.deleted, 2)
        self.assertIn("No space left", first.log_error)
        self.assertEqual(sum("destruction record:" in line for line in cm.output), 2)  # both in the error log
        self.make("cam0/20261002/f00_snapshot.jpg")
        self.make("cam0/20261002/f01_snapshot.jpg")
        second = self.sweeper().sweep(NOW)
        self.assertEqual((second.deleted, second.errors, second.log_error), (2, 0, None))
        recs, bad = self.lines()
        self.assertEqual([r["path"] for r in recs], ["cam0/20261002/f00_snapshot.jpg", "cam0/20261002/f01_snapshot.jpg"])
        self.assertEqual(len(bad), 1)  # only the half record of the first sweep

    def test_fragment_at_the_end_of_the_index_does_not_swallow_the_next_entry(self):
        (self.root / INDEX_NAME).write_bytes(b'{"path":"cam0/20261001/a_snapshot.jpg","crea')
        entry = {"path": "cam0/20261001/b_snapshot.jpg", "kind": "snapshot", "event_id": "evB",
                 "sha256": "bb" * 32, "created_ns": NOW - 40 * DAY_NS}
        self.index.append(entry)
        self.assertEqual(self.index.load(), {entry["path"]: entry})

    def test_short_index_write_then_append_keeps_the_entry_and_its_record(self):
        a = {"path": "cam0/20261001/evA_snapshot.jpg", "kind": "snapshot", "event_id": "evA", "sha256": "aa" * 32,
             "created_ns": NOW - 40 * DAY_NS}
        b = {**a, "path": "cam0/20261001/evB_snapshot.jpg", "event_id": "evB", "sha256": "bb" * 32}
        self.make(a["path"])
        self.make(b["path"])
        with mock.patch("os.write", short_then_enospc(INDEX_NAME)):
            with self.assertRaises(OSError):
                self.index.append(a)  # the worker logs a warning and goes on
        self.index.append(b)
        self.assertEqual(set(self.index.load()), {b["path"]})
        report = self.sweeper().sweep(NOW)
        self.assertEqual(report.deleted, 2)
        recs = {r["path"]: r for r in self.lines()[0]}
        self.assertEqual((recs[b["path"]]["sha256"], recs[b["path"]]["kind"], recs[b["path"]]["event_id"]),
                         ("bb" * 32, "snapshot", "evB"))


@unittest.skipIf(os.geteuid() == 0, "root can read any file")
class WriteOnlyLogTests(Base):
    """Round-1 review R1-4: the tail check needs read access; a destruction log the housekeeper may
    write but not read (a hardened audit file, 0200) must still get every record."""

    def test_write_only_destruction_log_gets_the_records(self):
        audit = self.root.parent / "audit" / "destruction.jsonl"
        audit.parent.mkdir()
        audit.write_bytes(b'{"path":"cam0/20261001/earlier_snapshot.jpg"}\n')
        os.chmod(audit, 0o200)
        self.make("cam0/20261002/f00_snapshot.jpg")
        self.make("cam0/20261002/f01_snapshot.jpg")
        try:
            with self.assertNoLogs(LOG, "ERROR"):
                report = self.sweeper(destruction_log=audit).sweep(NOW)
        finally:
            os.chmod(audit, 0o600)
        self.assertEqual((report.deleted, report.errors, report.log_error), (2, 0, None))
        self.assertEqual([json.loads(x)["path"] for x in audit.read_text().splitlines()],
                         ["cam0/20261001/earlier_snapshot.jpg", "cam0/20261002/f00_snapshot.jpg",
                          "cam0/20261002/f01_snapshot.jpg"])


if __name__ == "__main__":
    unittest.main()
