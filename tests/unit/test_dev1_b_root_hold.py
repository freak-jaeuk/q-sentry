"""The hold file of a new media root and the retention sweep (dev batch 1, item B2; P2D follow-up N7;
revised in the fix round after the review of dev batch 1).

Decision P2D-11: when the product creates the media root, it also creates ``<root>/legal_hold.json``
(no holds), and a sweep that finds no hold file deletes nothing and reports ``hold_error``. The
root is made with ``mkdir`` alone and gets its hold file right after, as before dev batch 1. Lane B
had made the root under a temporary name next to it and renamed it into place, so that a sweep
could never find the new root without its hold file. The review of the batch found that
this added a removal through a path another process can substitute (S1), could replace an
operator's empty folder made at the root's name and so change the retention decision (S6), broke a
spelling that needs the hold file's name as a folder on the way (S7, ``test_dev1_b_root_spelling``)
and still left the race open on its fallback paths. The fix round reverted it:

* the race that remains is fail safe and pinned here: a sweep between the root's ``mkdir`` and its
  hold file finds the root without the file, reports ``hold_error`` and deletes nothing (here not
  even an expired product file another writer put there meanwhile); status.json and the Prometheus
  hold gauge show the error until the next sweep, which reads the file and deletes on schedule;
* RED (failed on the integrated tree of dev batch 1): an empty folder that an operator makes at the
  root's name right before the product's ``mkdir`` is kept as it is (the same folder, its mode, no
  hold file added: an existing root never gets one), as before dev batch 1;
* pins: another writer's root and hold file are kept, concurrent writers make one root with one
  hold file and nothing next to it, the hold file and the root's entry are made durable, a failed
  hold file is a warning (the sweep then reports the absent file), an existing root never gets one,
  missing folders above the root keep the default mode, retention deletes on schedule in a root the
  product made.

Five of these failed on the integrated tree: the RED test, and four pins of how the creation with
``mkdir`` alone behaves where the rename behaved otherwise: both race pins (the hold file was made in
the temporary folder, before the root had its name), another writer's root (the rename made the root
without a ``mkdir`` at its name, where this test lets the other writer in first) and the durable hold
file (made durable under the temporary folder's name).

Second round, after the review of the fix round: the root is made with ``mkdir`` in its
parent folder's descriptor and its hold file in the root's descriptor (finding T1,
``test_dev1_b_root_spelling``), so the tests that let an operator or another writer in right before
the root's ``mkdir`` see both call forms (a path, or a name and ``dir_fd``). RED (second round),
finding T2: when the write or ``fsync`` of the new hold file failed, its name was removed without
looking, also when an operator had meanwhile installed a policy there by a rename; that policy was
lost. The name is removed now only while it still shows the file this call created.

The review of the second round (B1): the second round first opened the root's parent folder for
reading, which a ``mkdir`` by path never needed; below a parent the service may write and search
but not read (0300), every media write then failed with EACCES and the root was never made. The
parent is opened with O_PATH now. The test of that failed on the second round's first version and
passes on the trees before it (it pins what ``mkdir`` by path allowed).
"""

from __future__ import annotations

import errno
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.common.masking import mask_text
from qsentry.media import make_sweeper, storage
from qsentry.media.config import MediaConfig
from qsentry.media.retention import DAY_NS
from qsentry.media.storage import MediaIndex, MediaStore

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-00000000b002"
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'
OPERATOR_HOLD = b'{"event_ids": ["0190a1b2-0000-7000-8000-00000000b0ff"], "paths": []}\n'
LOG = "qsentry.media.retention"


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def made_by(path, dir_fd=None, **_) -> str:
    """The folder an ``os.mkdir`` call makes: its path, or its name in the folder open on ``dir_fd``
    (the media root since the second round)."""
    if dir_fd is None:
        return os.fspath(path)
    return os.path.join(os.readlink(f"/proc/self/fd/{dir_fd}"), os.fspath(path))


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.out = self.base / "out"
        self.out.mkdir()
        self.root = self.out / "media"
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        self._tmp.cleanup()

    def sweep(self):
        return make_sweeper(MediaConfig(dir=str(self.root)), self.out).sweep(NOW)

    def assert_new_root(self, hold: bytes = EMPTY_HOLD):
        self.assertEqual((self.root / "legal_hold.json").read_bytes(), hold)
        self.assertEqual(mode(self.root), 0o750)
        self.assertEqual(mode(self.root / "legal_hold.json"), 0o640)
        self.assertEqual(sorted(os.listdir(self.out)), ["media"], "something was left next to the root")


class HoldRaceFailSafeTests(Base):
    """A sweep between the root's mkdir and its hold file (the retention thread runs at start and
    every ``sweep_interval_s`` in the inference process, while ingest workers may create the root)."""

    def racing_sweep(self, reports: list):
        """A ``_create_hold_file`` that runs the retention sweep first: the root exists, its hold file
        not yet. Another writer sharing the root has already put an expired product clip there."""
        real = storage._create_hold_file

        def racing(folder, fsync, *rest):  # rest: the root's descriptor (second round)
            self.assertEqual(Path(folder), self.root)
            self.assertTrue(self.root.is_dir(), "the root does not exist yet")
            self.clip.parent.mkdir(parents=True, exist_ok=True)
            self.clip.write_bytes(b"old evidence")
            os.utime(self.clip, ns=(NOW - 40 * DAY_NS,) * 2)
            with self.assertLogs(LOG, "ERROR") as cm:
                reports.append(self.sweep())
            self.assertIn("legal hold file not found", "\n".join(cm.output))
            return real(folder, fsync, *rest)

        return mock.patch.object(storage, "_create_hold_file", racing)

    def setUp(self):
        super().setUp()
        self.clip = self.root / f"cam07/20261001/{EID}_clip.mp4"

    def check(self, reports: list):
        self.assertEqual(len(reports), 1)
        r = reports[0]
        self.assertTrue(r.hold_error.startswith("legal hold file not found"), r.hold_error)
        self.assertEqual((r.hold_file_present, r.deleted, r.errors), (False, 0, 1))
        self.assertTrue(self.clip.is_file(), "a sweep without the hold file deleted a file")
        self.assert_new_root()
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweep()  # the next sweep reads the empty hold file and deletes on schedule
        self.assertEqual((report.hold_error, report.hold_file_present, report.holds_loaded, report.errors),
                         (None, True, 0, 0))
        self.assertEqual(report.deleted, 1)
        self.assertFalse(self.clip.exists())

    def test_media_store(self):  # pin of the fail-safe race (the integrated tree had no race here)
        reports = []
        with self.racing_sweep(reports):
            MediaStore(self.root, fsync=True).write_atomic(self.root / f"cam01/20261201/{EID}_snapshot.jpg", b"jpeg")
        self.check(reports)
        self.assertEqual((self.root / f"cam01/20261201/{EID}_snapshot.jpg").read_bytes(), b"jpeg")

    def test_media_index(self):  # pin of the fail-safe race
        reports = []
        with self.racing_sweep(reports):
            MediaIndex(self.root, fsync=False).append({"path": f"cam01/20261201/{EID}_clip.mp4", "created_ns": 1})
        self.check(reports)


class CreationDetailTests(Base):
    def test_an_operators_empty_folder_made_right_before_the_root_is_kept(self):  # RED: replaced by the rename
        made: dict = {}
        real_mkdir, real_rename = os.mkdir, os.rename

        def operator_first(target) -> None:
            """The operator's mkdir, right before the product makes or publishes the root there."""
            if not made and os.fspath(target) == os.fspath(self.root) and not os.path.lexists(self.root):
                real_mkdir(self.root, 0o700)
                made["ino"] = os.lstat(self.root).st_ino

        def mkdir(path, mode=0o777, *a, **kw):
            operator_first(made_by(path, **kw))
            return real_mkdir(path, mode, *a, **kw)

        def rename(src, dst, *a, **kw):
            operator_first(dst)
            return real_rename(src, dst, *a, **kw)

        created = []
        with mock.patch.object(os, "mkdir", mkdir), mock.patch.object(os, "rename", rename):
            storage._make_root(self.root, created, fsync=False)
        self.assertTrue(made, "the product never made the root")
        self.assertEqual(created, [], "this call did not make the root")
        self.assertEqual(os.lstat(self.root).st_ino, made["ino"], "the operator's folder was replaced")
        self.assertEqual(mode(self.root), 0o700)  # that folder, not the product's
        self.assertEqual(os.listdir(self.root), [])  # no hold file added: an existing root never gets one
        self.assertEqual(os.listdir(self.out), ["media"])
        with self.assertLogs(LOG, "ERROR"):
            self.assertTrue(self.sweep().hold_error.startswith("legal hold file not found"))  # deletes nothing

    def test_another_writer_makes_the_root_meanwhile(self):  # pin: its root and its hold file are kept
        real_mkdir = os.mkdir

        def other_writer_first(path, mode=0o777, *a, **kw):
            if made_by(path, **kw) == os.fspath(self.root) and not os.path.lexists(self.root):
                real_mkdir(self.root, 0o750)  # the other writer's root and hold file, right before ours
                fd = os.open(self.root / "legal_hold.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640)
                os.write(fd, OPERATOR_HOLD)
                os.close(fd)
            return real_mkdir(path, mode, *a, **kw)

        created = []
        with mock.patch.object(os, "mkdir", other_writer_first):
            storage._make_root(self.root, created, fsync=False)
        self.assertEqual(created, [], "this call did not make the root")
        self.assert_new_root(OPERATOR_HOLD)
        MediaStore(self.root, fsync=False).write_atomic(self.root / f"cam01/20261201/{EID}_snapshot.jpg", b"j")
        self.assertEqual((self.root / "legal_hold.json").read_bytes(), OPERATOR_HOLD)

    def test_concurrent_writers_make_one_root_with_one_hold_file(self):  # pin
        for round_no in range(10):
            root = self.out / f"media{round_no}"
            barrier = threading.Barrier(6)
            errors = []

            def write(i, root=root, barrier=barrier, errors=errors):
                try:
                    barrier.wait(5)
                    if i % 2:
                        MediaIndex(root, fsync=False).append({"path": f"cam0{i}/x_clip.mp4", "created_ns": i})
                    else:
                        MediaStore(root, fsync=False).write_atomic(root / f"cam0{i}/20261201/s{i}_snapshot.jpg", b"j")
                except BaseException as exc:  # noqa: BLE001 - reported below
                    errors.append(exc)

            threads = [threading.Thread(target=write, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(30)
            self.assertEqual(errors, [])
            self.assertEqual((root / "legal_hold.json").read_bytes(), EMPTY_HOLD)
            self.assertEqual(mode(root), 0o750)
        self.assertEqual(sorted(os.listdir(self.out)), [f"media{i}" for i in range(10)])

    def test_the_hold_file_and_the_roots_entry_are_durable(self):  # pin (fsync on)
        seen = []
        real_fsync = os.fsync
        me = threading.get_ident()

        def spy(fd):
            if threading.get_ident() == me:
                seen.append(os.readlink(f"/proc/self/fd/{fd}"))
            return real_fsync(fd)

        with mock.patch.object(os, "fsync", spy):
            MediaStore(self.root, fsync=True).make_parent(self.root / f"cam01/20261201/{EID}_clip.mp4")
        self.assert_new_root()
        hold = str(self.root / "legal_hold.json")
        self.assertIn(hold, seen)
        self.assertLess(seen.index(hold), seen.index(str(self.root)), seen)  # the file, then its folder
        self.assertIn(str(self.out), seen)  # the root's entry in its parent

    def test_a_failed_hold_file_still_makes_the_root(self):  # pin (as before: a warning, the sweep reports)
        real_open = os.open

        def refuse(path, flags, mode=0o777, *a, **kw):
            if str(path).endswith("legal_hold.json"):
                raise OSError(errno.EACCES, "Permission denied")
            return real_open(path, flags, mode, *a, **kw)

        with mock.patch.object(os, "open", refuse), self.assertLogs("qsentry.media.storage", "WARNING") as cm:
            MediaStore(self.root, fsync=False).write_atomic(self.root / f"cam01/20261201/{EID}_snapshot.jpg", b"j")
        self.assertEqual(sorted(os.listdir(self.out)), ["media"])
        self.assertEqual(mode(self.root), 0o750)
        self.assertFalse(os.path.lexists(self.root / "legal_hold.json"))
        self.assertIn(mask_text(str(self.root / "legal_hold.json")), cm.output[0])  # masked, as the warning shows it
        with self.assertLogs(LOG, "ERROR"):
            self.assertTrue(self.sweep().hold_error.startswith("legal hold file not found"))

    def test_a_failed_hold_file_keeps_an_operators_policy_renamed_over_it(self):  # RED (second round): T2
        for step in ("write", "fsync"):
            with self.subTest(step):
                root = self.out / f"media_{step}"
                hold = root / "legal_hold.json"
                real = getattr(os, step)
                hit = []

                def failing(fd, *args, hold=hold, root=root, real=real, hit=hit):
                    if not hit and os.readlink(f"/proc/self/fd/{fd}") == str(hold):
                        hit.append(True)
                        new = root / ".policy.new"
                        new.write_bytes(OPERATOR_HOLD)
                        os.replace(new, hold)  # an operator installs a policy by a rename meanwhile
                        raise OSError(errno.EIO, "Input/output error")
                    return real(fd, *args)

                with mock.patch.object(os, step, failing), \
                        self.assertLogs("qsentry.media.storage", "WARNING") as cm:
                    MediaStore(root, fsync=True).make_parent(root / f"cam01/20261201/{EID}_clip.mp4")
                self.assertEqual(hit, [True])
                self.assertTrue(os.path.lexists(hold), "the operator's policy was removed")
                self.assertEqual(hold.read_bytes(), OPERATOR_HOLD)
                self.assertIn(mask_text(str(hold)), cm.output[0])  # masked, as the warning shows it
                self.assertIn("Input/output error", cm.output[0])
                self.assertEqual(mode(root), 0o750)
                with self.assertNoLogs(LOG, "ERROR"):
                    report = make_sweeper(MediaConfig(dir=str(root)), self.out).sweep(NOW)
                self.assertEqual((report.hold_error, report.holds_loaded), (None, 1))  # the operator's policy

    @unittest.skipIf(os.geteuid() == 0, "root may read every folder: no read permission to withhold")
    def test_a_parent_folder_without_read_permission_gets_its_root(self):  # RED (second round's review)
        # A drop-box parent folder (0300: write and search, no read), or a confined service without
        # 'read' on it. A mkdir by path needs only write and search permission there, and so does
        # the open of the parent for the root's mkdir (O_PATH). The second round first opened it for
        # reading: EACCES on every write, and the root was never made.
        snapshot, clip = f"cam01/20261201/{EID}_snapshot.jpg", f"cam01/20261201/{EID}_clip.mp4"

        def store(root):
            MediaStore(root, fsync=False).write_atomic(root / snapshot, b"jpeg")
            self.assertEqual((root / snapshot).read_bytes(), b"jpeg")

        def index(root):  # fsync on: the hold file and the root are fsynced through their descriptors
            MediaIndex(root).append({"path": clip, "created_ns": 1})
            self.assertIn(clip, MediaIndex(root).load())

        for name, write in (("media_store", store), ("media_index", index)):
            with self.subTest(name):
                parent = self.base / name
                parent.mkdir()
                root = parent / "media"
                os.chmod(parent, 0o300)
                try:
                    write(root)
                except OSError as exc:
                    self.fail(f"{name} below a parent without read permission: {exc!r}")
                finally:
                    os.chmod(parent, 0o755)
                self.assertEqual(os.listdir(parent), ["media"])
                self.assertEqual(mode(root), 0o750)
                self.assertEqual((root / "legal_hold.json").read_bytes(), EMPTY_HOLD)
                self.assertEqual(mode(root / "legal_hold.json"), 0o640)

    def test_an_existing_root_still_never_gets_one(self):  # pin
        self.root.mkdir()
        MediaStore(self.root, fsync=False).write_atomic(self.root / f"cam01/20261201/{EID}_snapshot.jpg", b"j")
        MediaIndex(self.root).append({"path": f"cam01/20261201/{EID}_clip.mp4", "created_ns": 1})
        self.assertFalse(os.path.lexists(self.root / "legal_hold.json"))
        self.assertEqual(os.listdir(self.out), ["media"])

    def test_missing_folders_above_the_root_keep_the_default_mode(self):  # pin
        root = self.base / "a" / "b" / "media"
        MediaStore(root, fsync=True).write_atomic(root / f"cam01/20261201/{EID}_snapshot.jpg", b"j")
        self.assertEqual((mode(self.base / "a"), mode(self.base / "a/b"), mode(root)), (0o755, 0o755, 0o750))
        self.assertEqual((root / "legal_hold.json").read_bytes(), EMPTY_HOLD)
        self.assertEqual(os.listdir(self.base / "a" / "b"), ["media"])

    def test_retention_still_deletes_on_schedule_in_a_product_made_root(self):  # pin
        MediaStore(self.root, fsync=False).make_parent(self.root / "cam01/20261001/x_clip.mp4")
        clip = self.root / f"cam01/20261001/{EID}_clip.mp4"
        clip.write_bytes(b"old")
        os.utime(clip, ns=(NOW - 40 * DAY_NS,) * 2)
        report = self.sweep()
        self.assertEqual((report.deleted, report.hold_error, report.hold_file_present), (1, None, True))


if __name__ == "__main__":
    unittest.main()
