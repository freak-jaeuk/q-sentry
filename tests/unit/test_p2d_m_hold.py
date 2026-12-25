"""Decision P2D-11 (b + e), media side: the legal hold file.

* (e) When the product creates the media root itself (``MediaStore.make_parent``,
  ``MediaIndex.locked``), it also creates ``<root>/legal_hold.json`` with exactly
  ``{"event_ids": [], "paths": []}`` and a newline, mode 0640. An existing root never gets one.
* From then on an absent hold file, at the default or a configured path, is ``hold_error`` ("legal
  hold file not found ...") and nothing is deleted, on every sweep until the file exists. Before the
  decision it meant "no holds", and the start-up sweep deleted held media silently.
* (b) The sweep report (and so status.json ``media.retention``) gains ``hold_file_present`` (True,
  False, or None when the sweep did not look) and ``holds_loaded`` (distinct non-blank entries).
* ``LegalHold.load(None)`` (library use; the product always passes a path) still means no holds.
"""

import errno
import json
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.media import make_sweeper, storage
from qsentry.media.config import MediaConfig
from qsentry.media.retention import DAY_NS, LegalHold, RetentionSweeper, SweepReport
from qsentry.media.storage import MediaIndex, MediaStore

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "5cbaf7ab-cc9f-8d8f-9b38-b91c5063d526"
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'
LOG = "qsentry.media.retention"


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.root = self.base / "out" / "media"
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        for d in self.base.rglob("*"):
            if d.is_dir() and not d.is_symlink():
                os.chmod(d, 0o755)
        self._tmp.cleanup()

    def old_clip(self, rel, age_days=40.0):
        f = self.root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"evidence")
        t = NOW - int(age_days * DAY_NS)
        os.utime(f, ns=(t, t))
        return f

    def sweep(self, **media):
        cfg = MediaConfig(dir=str(self.root), **media)
        return make_sweeper(cfg, self.base / "out").sweep(NOW)

    def records(self):
        log = self.root / "destruction_log.jsonl"
        return log.read_text().splitlines() if log.exists() else []


class ProductMadeRootTests(Base):
    def check_hold_file(self):
        hold = self.root / "legal_hold.json"
        self.assertTrue(hold.is_file(), "no hold file in a media root the product made")  # none before P2D-11
        self.assertEqual(hold.read_bytes(), EMPTY_HOLD)
        self.assertEqual(stat.S_IMODE(os.lstat(hold).st_mode), 0o640)
        self.assertEqual(json.loads(hold.read_text()), {"event_ids": [], "paths": []})

    def test_make_parent_creates_the_hold_file_with_the_root(self):
        for fsync in (False, True):
            with self.subTest(fsync=fsync):
                MediaStore(self.root, fsync=fsync).make_parent(self.root / "cam01/20261201/x_snapshot.jpg")
                self.check_hold_file()
                self.assertEqual(storage.DEFAULT_HOLD_NAME, "legal_hold.json")
                self.assertEqual(MediaConfig().legal_hold_file, storage.DEFAULT_HOLD_NAME)
                for p in sorted(self.base.rglob("*"), reverse=True):  # start over
                    p.unlink() if p.is_file() else p.rmdir()

    def test_write_atomic_and_the_index_create_it_too(self):
        MediaStore(self.root, fsync=False).write_atomic(self.root / "cam01/20261201/x_snapshot.jpg", b"jpeg")
        self.check_hold_file()
        other = self.base / "idx" / "media"
        MediaIndex(other).append({"path": "cam01/20261201/x_clip.mp4", "created_ns": 1})
        self.assertEqual((other / "legal_hold.json").read_bytes(), EMPTY_HOLD)

    def test_an_existing_root_never_gets_one(self):
        self.root.mkdir(parents=True)
        MediaStore(self.root, fsync=False).make_parent(self.root / "cam01/20261201/x_snapshot.jpg")
        MediaIndex(self.root).append({"path": "cam01/20261201/x_clip.mp4", "created_ns": 1})
        self.assertFalse(os.path.lexists(self.root / "legal_hold.json"))

    def test_the_operator_file_is_never_replaced(self):
        # A root made by the product whose hold file an operator filled is not touched later.
        store = MediaStore(self.root, fsync=False)
        store.make_parent(self.root / "cam01/20261201/x_snapshot.jpg")
        (self.root / "legal_hold.json").write_text(json.dumps({"event_ids": [EID], "paths": []}))
        store.make_parent(self.root / "cam02/20261202/y_snapshot.jpg")
        self.assertEqual(json.loads((self.root / "legal_hold.json").read_text())["event_ids"], [EID])

    def test_a_failed_creation_is_logged_and_changes_nothing_else(self):
        real_open = os.open

        def refuse(path, flags, mode=0o777, *a, **kw):
            if str(path).endswith("legal_hold.json"):
                raise OSError(errno.EACCES, "Permission denied")
            return real_open(path, flags, mode, *a, **kw)

        with mock.patch.object(storage.os, "open", refuse), self.assertLogs("qsentry.media.storage", "WARNING"):
            MediaStore(self.root, fsync=False).write_atomic(self.root / "cam01/20261201/x_snapshot.jpg", b"jpeg")
        self.assertEqual((self.root / "cam01/20261201/x_snapshot.jpg").read_bytes(), b"jpeg")
        self.assertFalse(os.path.lexists(self.root / "legal_hold.json"))

    def test_a_product_made_root_keeps_deleting_on_schedule(self):
        MediaStore(self.root, fsync=False).make_parent(self.root / "cam01/20261001/x_clip.mp4")
        clip = self.old_clip(f"cam01/20261001/{EID}_clip.mp4")
        report = self.sweep()
        self.assertIsNone(report.hold_error)
        self.assertEqual((report.deleted, report.hold_file_present, report.holds_loaded), (1, True, 0))
        self.assertFalse(clip.exists())


class HoldFileCreationTests(Base):
    """The creation details of the hold file: O_EXCL|O_NOFOLLOW (an existing entry, a link included,
    is never written through), fsync of the file and the root when fsync is on, and no partial file
    after a failed write. (Since dev batch 1's second round the hold file is made in the descriptor of
    the root folder the call made; these tests open the folder for it. Since its third round the
    fsync test requires the root's fsync on that descriptor: a fsync of the root reopened by path
    fails it.)"""

    def setUp(self):
        super().setUp()
        self.root.mkdir(parents=True)
        self.hold = self.root / storage.DEFAULT_HOLD_NAME

    def create(self, fsync: bool) -> None:
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            storage._create_hold_file(self.root, fsync, fd)
        finally:
            os.close(fd)

    def test_an_existing_file_is_kept(self):
        self.hold.write_text(json.dumps({"event_ids": [EID], "paths": []}))
        self.create(False)
        self.assertEqual(json.loads(self.hold.read_text()), {"event_ids": [EID], "paths": []})

    def test_a_link_at_the_hold_path_is_not_followed(self):
        target = self.base / "elsewhere.json"
        self.hold.symlink_to(target)  # dangling: a followed link would create the target
        self.create(False)
        self.assertFalse(os.path.lexists(target))
        self.assertTrue(self.hold.is_symlink())

    def test_a_failed_write_leaves_no_partial_file(self):
        # A real short write, then ENOSPC: the hold file's first os.write stores 5 bytes and returns 5,
        # the next one fails. Since dev batch 1's fifth round the hold file is written by a loop of
        # os.write in _create_hold_file (it counts the bytes), not by _write_all. (Sixth round, X8: the
        # mock wrote 5 bytes and raised in the same call, so the loop never saw the short write.)
        real_write = os.write
        writes = []

        def fail(fd, data):
            if os.readlink(f"/proc/self/fd/{fd}").endswith("/" + storage.DEFAULT_HOLD_NAME):
                writes.append(len(data))
                if len(writes) == 1:
                    return real_write(fd, bytes(data[:5]))
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_write(fd, data)

        with mock.patch.object(os, "write", fail), self.assertLogs("qsentry.media.storage", "WARNING"):
            self.create(False)
        self.assertEqual(writes, [len(EMPTY_HOLD), len(EMPTY_HOLD) - 5])  # the rest after the short write
        self.assertFalse(os.path.lexists(self.hold))

    def test_fsync_of_the_file_and_the_root_when_on(self):
        for fsync in (True, False):
            with self.subTest(fsync=fsync):
                calls = []
                real_fsync = os.fsync
                me = threading.get_ident()  # os.fsync is patched process-wide: count this thread only
                root_fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)  # the root folder the call made

                def spy(fd):
                    if threading.get_ident() == me:
                        if fd == root_fd:
                            calls.append(("root descriptor", str(self.root)))
                        elif stat.S_ISDIR(os.fstat(fd).st_mode):  # a folder opened anew (by path)
                            calls.append(("other folder descriptor", os.readlink(f"/proc/self/fd/{fd}")))
                        else:
                            calls.append(("file", os.fstat(fd).st_ino))
                    real_fsync(fd)

                def spy_dir(p):
                    if threading.get_ident() == me:
                        calls.append(("folder by path", str(p)))

                try:
                    with mock.patch.object(storage.os, "fsync", spy), \
                            mock.patch.object(storage, "fsync_dir", spy_dir):
                        storage._create_hold_file(self.root, fsync, root_fd)
                finally:
                    os.close(root_fd)
                self.assertEqual(self.hold.read_bytes(), EMPTY_HOLD)
                # the file, then its folder through the root's descriptor, never reopened by path
                expected = [("file", os.lstat(self.hold).st_ino), ("root descriptor", str(self.root))] if fsync else []
                self.assertEqual(calls, expected)
                self.hold.unlink()


class FsyncFlagTests(Base):
    """The fsync setting reaches the hold file of a new media root through every product entry point
    (``MediaStore.make_parent``, ``MediaIndex.locked`` and the media worker's index)."""

    def hold_file_fsync(self, make) -> list:
        seen = []
        real = storage._create_hold_file

        def spy(root, fsync, *rest):  # rest: the root's descriptor
            seen.append(fsync)
            return real(root, fsync, *rest)

        with mock.patch.object(storage, "_create_hold_file", spy):
            make()
        return seen

    def test_media_store_passes_its_flag(self):
        for fsync in (False, True):
            with self.subTest(fsync=fsync):
                root = self.base / f"store{int(fsync)}" / "media"
                store = MediaStore(root, fsync=fsync)
                seen = self.hold_file_fsync(lambda: store.make_parent(root / "cam01/20261201/x_snapshot.jpg"))
                self.assertEqual(seen, [fsync])
                self.assertEqual((root / "legal_hold.json").read_bytes(), EMPTY_HOLD)

    def test_media_index_passes_its_flag(self):
        for fsync in (False, True):
            with self.subTest(fsync=fsync):
                root = self.base / f"index{int(fsync)}" / "media"
                index = MediaIndex(root, fsync=fsync)
                seen = self.hold_file_fsync(lambda: index.append({"path": "cam01/20261201/x_clip.mp4",
                                                                  "created_ns": 1}))
                self.assertEqual(seen, [fsync])
                self.assertEqual((root / "legal_hold.json").read_bytes(), EMPTY_HOLD)

    def test_media_worker_index_follows_the_config(self):
        from qsentry.media.worker import MediaWorker

        for fsync in (False, True):
            with self.subTest(fsync=fsync):
                w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=fsync), self.base / f"w{int(fsync)}" / "media",
                                live=False)
                try:
                    self.assertIs(w.index.fsync, fsync)
                    self.assertIs(w.store.fsync, fsync)
                finally:
                    w.close(timeout_s=5)


class AbsentHoldFileTests(Base):
    def assert_kept(self, report, clip):
        self.assertTrue(clip.exists(), "an expired clip was deleted although the hold file is absent")
        self.assertEqual((report.deleted, report.expired), (0, 0))
        self.assertTrue(report.hold_error.startswith("legal hold file not found"), report.hold_error)
        self.assertEqual(report.errors, 1)
        self.assertIs(report.hold_file_present, False)
        self.assertEqual(report.holds_loaded, 0)
        self.assertEqual(self.records(), [])

    def test_existing_root_without_the_file_deletes_nothing(self):
        clip = self.old_clip(f"cam01/20261001/{EID}_clip.mp4")
        for _ in range(2):  # on every sweep until the file exists
            with self.assertLogs(LOG, "ERROR"):
                self.assert_kept(self.sweep(), clip)
        (self.root / "legal_hold.json").write_bytes(EMPTY_HOLD)  # an operator creates it once
        report = self.sweep()
        self.assertEqual((report.deleted, report.hold_error, report.hold_file_present), (1, None, True))

    def test_configured_absent_path_outside_the_root(self):
        clip = self.old_clip(f"cam01/20261001/{EID}_clip.mp4")
        with self.assertLogs(LOG, "ERROR"):
            self.assert_kept(self.sweep(legal_hold_file=str(self.base / "share" / "hold.json")), clip)

    def test_configured_absent_path_inside_the_root(self):
        clip = self.old_clip(f"cam01/20261001/{EID}_clip.mp4")
        with self.assertLogs(LOG, "ERROR"):
            self.assert_kept(self.sweep(legal_hold_file="holds/hold.json"), clip)

    def test_hold_file_inside_a_dangling_folder_link(self):
        clip = self.old_clip(f"cam01/20261001/{EID}_clip.mp4")
        (self.base / "legal").symlink_to(self.base / "share_not_mounted")
        with self.assertLogs(LOG, "ERROR"):
            self.assert_kept(self.sweep(legal_hold_file=str(self.base / "legal" / "hold.json")), clip)

    def test_load_raises_for_an_absent_path(self):
        with self.assertRaises(ValueError) as ctx:
            LegalHold.load(self.base / "nothing.json", self.base)
        self.assertTrue(str(ctx.exception).startswith("legal hold file not found"))

    def test_no_path_still_means_no_holds(self):  # library use only (pin)
        hold = LegalHold.load(None)
        self.assertFalse(hold.holds(f"cam01/20261001/{EID}_clip.mp4", EID))
        clip = self.old_clip(f"cam01/20261001/{EID}_clip.mp4")
        report = RetentionSweeper(self.root).sweep(NOW)
        self.assertFalse(clip.exists())
        self.assertEqual((report.deleted, report.hold_error, report.hold_file_present, report.holds_loaded),
                         (1, None, None, 0))


class ReportKeyTests(Base):
    def test_keys_and_their_place(self):
        keys = list(SweepReport().as_dict())
        self.assertEqual(keys[keys.index("holds_unmatched"):keys.index("holds_unmatched") + 3],
                         ["holds_unmatched", "hold_file_present", "holds_loaded"])
        self.assertEqual((SweepReport().hold_file_present, SweepReport().holds_loaded), (None, 0))

    def test_holds_loaded_counts_distinct_entries(self):
        self.root.mkdir(parents=True)
        cases = [
            ({"event_ids": [EID], "paths": ["cam09/"]}, 2),
            ({"event_ids": [EID, " "], "paths": [EID, ""], "note": "x"}, 1),  # the same text once; blanks not
            ([EID, EID + " ", "cam09/20261001/"], 2),  # the plain list form: each string once
            (["."], 1),  # '.' holds everything and counts
            ({"event_ids": [], "paths": []}, 0),
        ]
        for data, n in cases:
            with self.subTest(data=data):
                (self.root / "legal_hold.json").write_text(json.dumps(data))
                report = self.sweep()
                self.assertIsNone(report.hold_error)
                self.assertEqual((report.holds_loaded, report.hold_file_present), (n, True))
                self.assertEqual(report.as_dict()["holds_loaded"], n)
                self.assertIs(report.as_dict()["hold_file_present"], True)

    def test_present_but_unreadable(self):
        self.root.mkdir(parents=True)
        (self.root / "legal_hold.json").symlink_to(self.base / "gone.json")  # an entry, no target
        with self.assertLogs(LOG, "ERROR"):
            report = self.sweep()
        self.assertIn("unreadable", report.hold_error)
        self.assertEqual((report.hold_file_present, report.holds_loaded), (True, 0))
        (self.root / "legal_hold.json").unlink()
        (self.root / "legal_hold.json").write_text("{not json")
        with self.assertLogs(LOG, "ERROR"):
            report = self.sweep()
        self.assertEqual((report.hold_file_present, report.holds_loaded), (True, 0))

    @unittest.skipIf(os.geteuid() == 0, "root can search any folder")
    def test_presence_unknown_when_the_folder_cannot_be_searched(self):
        self.root.mkdir(parents=True)
        legal = self.base / "legal"
        legal.mkdir()
        (legal / "hold.json").write_bytes(EMPTY_HOLD)
        os.chmod(legal, 0o600)
        with self.assertLogs(LOG, "ERROR"):
            report = self.sweep(legal_hold_file=str(legal / "hold.json"))
        self.assertIn("PermissionError", report.hold_error)
        self.assertIsNone(report.hold_file_present)

    def test_no_media_root_yet(self):
        report = self.sweep()
        self.assertEqual((report.hold_file_present, report.holds_loaded, report.hold_error), (None, 0, None))
        self.assertIn("hold_file_present", report.as_dict())


if __name__ == "__main__":
    unittest.main()
