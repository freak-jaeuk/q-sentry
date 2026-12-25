"""What a failed hold file of a new media root leaves, and what its warning says (dev batch 1, third
round, after the review of the second round: finding U1 and the cleanup points).

When the write or the fsync of the new ``legal_hold.json`` fails, the file is removed through the
root's descriptor, only while its name still shows that file (second round). That removal is best
effort: an error of its ``fstat``, ``lstat`` or ``unlink`` leaves the file, and the caller could not
tell. The warning said 'retention deletes nothing until a hold file exists there' in every case,
also when the complete file had stayed: every later sweep then read it as a valid empty policy and
deleted on schedule. A failed fsync of the root folder (it makes the file's entry durable) left the
complete file as well, with the same warning (before dev batch 1 too). Now
``safe_files.remove_created`` says whether it removed the name, and the warning says what is left:

* nothing: retention deletes nothing until a hold file exists there (pin);
* a complete file whose fsync failed: it stays, perhaps not durable, and retention applies it;
* a partial file (the write failed part-way): it stays, retention reports it unreadable and deletes
  nothing until it is replaced;
* the root folder's fsync failed: the complete file stays and retention applies it; after a crash
  its entry may be lost, and then retention deletes nothing until a hold file exists there.

Tests marked RED failed on the tree of the second round: the warning texts, and the return value of
``remove_created`` (None).

Fourth round, after the review of the third round (findings V4, V5 and its coverage note): the
warnings say what retention does only for the default hold file (``media.legal_hold_file`` may name
another one), a file that holds the complete JSON but whose final newline's write failed counts as
complete (``test_dev1_j_hold_warnings``), and the 'nothing' warning mentions the empty file of a
refused new file that could not be removed. The tests here check the new texts, so they fail on the
third round's tree too, the pin of a removed file included. The cleanup mocks fail only the calls the
removal makes: the name ``DEFAULT_HOLD_NAME`` relative to the root's descriptor (``dir_fd``); a
removal by path, or relative to another folder, no longer meets them.
"""

from __future__ import annotations

import contextlib
import errno
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.common import safe_files
from qsentry.common.masking import mask_text
from qsentry.media import make_sweeper
from qsentry.media.config import MediaConfig
from qsentry.media import storage
from qsentry.media.retention import DAY_NS
from qsentry.media.storage import DEFAULT_HOLD_NAME, MediaStore

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-00000000b011"
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'
STORAGE_LOG = "qsentry.media.storage"
NOTHING_LEFT = "no file of this call is left there"
IF_DEFAULT = "if retention reads this file (the default media.legal_hold_file), it"
UNLESS = "unless its name was replaced or removed meanwhile"


def eio(path=None) -> OSError:
    return OSError(errno.EIO, os.strerror(errno.EIO), *(() if path is None else (os.fspath(path),)))


def names(fd: int) -> str:
    """The path of an open descriptor ('' when it cannot be read)."""
    try:
        return os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        return ""


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.out = self.base / "out"
        self.out.mkdir()
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        self._tmp.cleanup()

    def make_root(self, root: Path) -> str:
        """Make the media root through ``make_parent`` (fsync on); the one warning of the storage."""
        with self.assertLogs(STORAGE_LOG, "WARNING") as cm:
            MediaStore(root, fsync=True).make_parent(root / f"cam01/20261201/{EID}_clip.mp4")
        self.assertEqual(len(cm.output), 1, cm.output)
        self.assertEqual(mode(root), 0o750)
        # the path as the warning masks it: any TMPDIR fits (sixth round, NB1: '.../token=blue' failed)
        self.assertIn(mask_text(str(root / "legal_hold.json")), cm.output[0])
        self.assertIn("Input/output error", cm.output[0])
        return cm.output[0]

    def expired_clip(self, root: Path) -> Path:
        clip = root / f"cam07/20261001/{EID}_clip.mp4"
        clip.parent.mkdir(parents=True)
        clip.write_bytes(b"old evidence")
        os.utime(clip, ns=(NOW - 40 * DAY_NS,) * 2)
        return clip

    def sweep(self, root: Path):
        return make_sweeper(MediaConfig(dir=str(root)), self.out).sweep(NOW)


@contextlib.contextmanager
def root_descriptor(seen: list):
    """Record the root folder's descriptor that ``_create_hold_file`` receives."""
    real = storage._create_hold_file

    def spy(root, fsync, root_fd):
        seen.append(root_fd)
        return real(root, fsync, root_fd)

    with mock.patch.object(storage, "_create_hold_file", spy):
        yield


@contextlib.contextmanager
def failing_cleanup(step: str, hit: list):
    """``os.lstat`` or ``os.unlink`` of the hold file fails with EIO: only the call for the name
    ``DEFAULT_HOLD_NAME`` relative to the root's descriptor (``dir_fd``), as the removal makes it;
    every other call goes through."""
    real = getattr(os, step)
    seen: list = []

    def call(p, *a, **kw):
        if p == DEFAULT_HOLD_NAME and seen and kw.get("dir_fd") == seen[-1]:
            hit.append(step)
            raise eio(p)
        return real(p, *a, **kw)

    with root_descriptor(seen), mock.patch.object(os, step, call):
        yield


class WhatIsLeftTests(Base):
    def test_a_complete_file_whose_fsync_failed_and_that_cannot_be_removed(self):  # RED: 'deletes nothing'
        for step in ("lstat", "unlink"):
            with self.subTest(cleanup=step):
                root = self.out / f"media_{step}"
                hold = root / "legal_hold.json"
                real_fsync = os.fsync
                hit = []

                def fsync(fd, hold=hold, hit=hit):
                    if names(fd) == str(hold):
                        hit.append("fsync")
                        raise eio()
                    return real_fsync(fd)

                with mock.patch.object(os, "fsync", fsync), failing_cleanup(step, hit):
                    warning = self.make_root(root)
                self.assertEqual(hit, ["fsync", step])  # the removal was tried and failed
                self.assertEqual(hold.read_bytes(), EMPTY_HOLD)  # the complete file stays
                self.assertEqual(mode(hold), 0o640)
                for said in ("holds the complete empty policy, but writing or syncing it failed",
                             "it could not be removed", f"{UNLESS}, the file stays, perhaps not durable",
                             f"{IF_DEFAULT} applies the empty policy (no holds)"):
                    self.assertIn(said, warning)
                self.assertNotIn("deletes nothing", warning)
                clip = self.expired_clip(root)
                with self.assertNoLogs("qsentry.media.retention", "ERROR"):
                    report = self.sweep(root)  # the empty policy is applied
                self.assertEqual((report.hold_file_present, report.hold_error, report.holds_loaded), (True, None, 0))
                self.assertEqual(report.deleted, 1)
                self.assertFalse(clip.exists())

    def test_a_partial_file_that_cannot_be_removed(self):  # RED: 'deletes nothing until a hold file exists'
        for step in ("lstat", "unlink"):
            with self.subTest(cleanup=step):
                root = self.out / f"media_{step}"
                hold = root / "legal_hold.json"
                real_write = os.write
                writes, hit = [], []

                def write(fd, data, hold=hold, writes=writes):
                    if names(fd) == str(hold):
                        writes.append(len(data))
                        if len(writes) == 1:
                            return real_write(fd, bytes(data[:5]))  # a short write
                        raise eio()  # the next one fails: the disk failed meanwhile
                    return real_write(fd, data)

                with mock.patch.object(os, "write", write), failing_cleanup(step, hit):
                    warning = self.make_root(root)
                self.assertEqual(writes, [len(EMPTY_HOLD), len(EMPTY_HOLD) - 5])
                self.assertEqual(hit, [step])
                self.assertEqual(hold.read_bytes(), EMPTY_HOLD[:5])  # the partial file stays
                for said in ("was not written completely", "it could not be removed",
                             f"{UNLESS}, a partial file stays (perhaps empty; not valid JSON)",
                             f"{IF_DEFAULT} reports the file unreadable and deletes nothing until a valid "
                             "hold file is there"):
                    self.assertIn(said, warning)
                self.assertNotIn(NOTHING_LEFT, warning)
                clip = self.expired_clip(root)
                with self.assertLogs("qsentry.media.retention", "ERROR"):
                    report = self.sweep(root)
                self.assertTrue(report.hold_error.startswith("legal hold file unreadable"), report.hold_error)
                self.assertEqual((report.hold_file_present, report.deleted), (True, 0))
                self.assertTrue(clip.exists())

    def test_a_failed_fsync_of_the_root_folder_leaves_the_complete_file(self):  # RED: 'deletes nothing'
        root = self.out / "media"
        hold = root / "legal_hold.json"
        real_fsync = os.fsync
        hit = []

        def fsync(fd):
            if not hit and names(fd) == str(root):  # the root's first fsync: its hold file's entry
                hit.append(fd)
                raise eio()
            return real_fsync(fd)

        with mock.patch.object(os, "fsync", fsync):
            warning = self.make_root(root)
        self.assertEqual(len(hit), 1)
        self.assertEqual(hold.read_bytes(), EMPTY_HOLD)
        for said in ("is complete, but the fsync of the media root failed", f"{UNLESS}, the file stays",
                     f"{IF_DEFAULT} applies the empty policy (no holds), and after a crash, which may lose "
                     "the file's entry, it deletes nothing until a valid hold file is there"):
            self.assertIn(said, warning)
        clip = self.expired_clip(root)
        with self.assertNoLogs("qsentry.media.retention", "ERROR"):
            report = self.sweep(root)  # the sweep reads it
        self.assertEqual((report.hold_file_present, report.hold_error, report.deleted), (True, None, 1))
        self.assertFalse(clip.exists())

    def test_a_removed_file_leaves_nothing(self):  # pin of the third round; its new text fails on that tree
        for step in ("write", "fsync"):
            with self.subTest(step):
                root = self.out / f"media_{step}"
                hold = root / "legal_hold.json"
                real = getattr(os, step)

                def failing(fd, *args, hold=hold, real=real):
                    if names(fd) == str(hold):
                        raise eio()
                    return real(fd, *args)

                with mock.patch.object(os, step, failing):
                    warning = self.make_root(root)
                self.assertFalse(os.path.lexists(hold))  # removed: nothing is left
                self.assertIn(f"cannot create the empty legal hold file {mask_text(str(hold))}", warning)
                self.assertIn(NOTHING_LEFT, warning)
                self.assertIn(f"{IF_DEFAULT} deletes nothing until a valid hold file is there", warning)
                clip = self.expired_clip(root)
                with self.assertLogs("qsentry.media.retention", "ERROR"):
                    report = self.sweep(root)
                self.assertTrue(report.hold_error.startswith("legal hold file not found"), report.hold_error)
                self.assertEqual((report.hold_file_present, report.deleted), (False, 0))
                self.assertTrue(clip.exists())


class RemoveCreatedTests(unittest.TestCase):
    """``safe_files.remove_created`` returns True when it unlinked the name, False otherwise (the
    name shows another file, or no file, or an error); other callers may ignore the value."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()

    def tearDown(self):
        self._tmp.cleanup()

    def new(self, name: str) -> tuple[Path, int]:
        path = self.base / name
        return path, os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640)

    def test_it_says_whether_it_removed_the_name(self):  # RED: it returned None
        cases = {}
        path, fd = self.new("removed")
        cases["removed"] = (safe_files.remove_created(path, fd), True, False)
        os.close(fd)
        path, fd = self.new("replaced")
        (self.base / "other").write_bytes(b"policy")
        os.replace(self.base / "other", path)  # another file took the name
        cases["replaced"] = (safe_files.remove_created(path, fd), False, True)
        os.close(fd)
        path, fd = self.new("gone")
        os.unlink(path)
        cases["gone"] = (safe_files.remove_created(path, fd), False, False)
        os.close(fd)
        for step in ("fstat", "lstat", "unlink"):
            path, fd = self.new(f"{step}_fails")
            real = getattr(os, step)

            def failing(p, *a, real=real, path=path, fd=fd, **kw):
                if (p == fd) if isinstance(p, int) else os.fspath(p) in (str(path), path.name):
                    raise eio()
                return real(p, *a, **kw)

            with mock.patch.object(os, step, failing):
                cases[f"{step} fails"] = (safe_files.remove_created(path, fd), False, True)
            os.close(fd)
        dir_fd = os.open(self.base, os.O_RDONLY | os.O_DIRECTORY)
        try:
            path, fd = self.new("in_dir_fd")
            cases["dir_fd"] = (safe_files.remove_created(path.name, fd, dir_fd=dir_fd), True, False)
            os.close(fd)
        finally:
            os.close(dir_fd)
        for label, (got, removed, stays) in cases.items():
            with self.subTest(label):
                self.assertIs(got, removed)
        for label, name in (("removed", "removed"), ("replaced", "replaced"), ("gone", "gone"),
                            ("lstat fails", "lstat_fails"), ("unlink fails", "unlink_fails"),
                            ("fstat fails", "fstat_fails"), ("dir_fd", "in_dir_fd")):
            with self.subTest(f"{label}: entry"):
                self.assertEqual(os.path.lexists(self.base / name), cases[label][2])


if __name__ == "__main__":
    unittest.main()
