"""The hold file of a new media root counts the bytes it wrote from ``os.write``, warns once when its
close fails after a successful write, and a refusal of ``safe_files.open_output`` is never replaced by
a close error (dev batch 1, fifth round, after the review of the fourth round: findings W3
and W4, and its note on ``common/safe_files.py``).

W3: after a failed write the fourth round took the bytes written from the descriptor's offset
(``lseek``) and read a failing ``lseek`` as 0 bytes: 30 valid JSON bytes, then EFBIG on the newline,
``lseek`` and the removal failing too gave the 'partial' warning ('deletes nothing'), while retention
applied the file. Now the write loop's own count (the sum of ``os.write``'s return values) decides.

W4: on the success path a failing ``os.close`` of the hold file was ignored without a word; a delayed
write error (EIO, a quota) then showed only when retention next read the file. Now one masked warning
says what is left; nothing propagates and the descriptor is not closed twice; with ``media.fsync`` on
the root's fsync still follows. The failure path keeps the write's error and warning.

``safe_files.open_output``: when the check (or ``ftruncate``) refused the file, a failing
``os.close`` of its descriptor replaced the refusal (before dev batch 1 too). Now the refusal
propagates and a new file is removed as before.

The close spy (``closing_fails`` of ``test_dev1_j_hold_warnings``) records a second close of the
descriptor it released ('close again'), so the one-close assertions here fail when the hold file's or
the refused file's descriptor is closed twice (the review of the fifth round: before, the released
descriptor no longer named the file, and a second close went unseen).

Tests marked RED fail on the tree of the fourth round.
"""

from __future__ import annotations

import contextlib
import errno
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_b_media_files import owned_by_another_user
from tests.unit.test_dev1_j_hold_warnings import (EID, HOLD, IF_DEFAULT, RETENTION_LOG, STORAGE_LOG, UNLESS, Base,
                                                  closing_fails, failing_cleanup, failure, names, root_descriptor,
                                                  short_write)
from tests.unit.test_dev1_j_root_mask import registered
from qsentry.common import safe_files
from qsentry.common.masking import mask_text
from qsentry.media import storage
from qsentry.media.storage import DEFAULT_HOLD_NAME, EMPTY_HOLD, MediaStore


class ByteCountTests(Base):
    def test_30_bytes_then_efbig_with_lseek_failing_leave_the_complete_policy(self):  # RED: 'partial'
        root = self.out / "media"
        hold = root / DEFAULT_HOLD_NAME
        seen, hit, writes, lseeks = [], [], [], []
        real_lseek = os.lseek

        def lseek(fd, *args):  # the offset cannot be read for the hold file (EIO)
            if names(fd).startswith(str(hold)):
                lseeks.append(fd)
                raise failure(errno.EIO)
            return real_lseek(fd, *args)

        warning = self.make_root(root, root_descriptor(seen), failing_cleanup("unlink", seen, hit),
                                 short_write(hold, 30, errno.EFBIG, writes), mock.patch.object(os, "lseek", lseek))
        self.assertEqual(writes, [31, 1])  # 30 bytes, then the newline failed
        self.assertEqual(hit, ["unlink"])  # the removal was tried and failed
        self.assertEqual(hold.read_bytes(), EMPTY_HOLD[:30])
        self.assertEqual(warning, storage._HOLD_FILE_WARNINGS["complete"]
                         % (HOLD, f"OSError: [Errno {errno.EFBIG}] {os.strerror(errno.EFBIG)}"))
        clip = self.expired_clip(root)
        with self.assertNoLogs(RETENTION_LOG, "ERROR"):
            report = self.sweep(root)  # the valid empty policy is applied
        self.assertEqual((report.hold_file_present, report.hold_error, report.deleted), (True, None, 1))
        self.assertFalse(clip.exists())

    def test_a_short_write_before_30_bytes_still_leaves_a_partial_file(self):  # pin
        root = self.out / "media"
        hold = root / DEFAULT_HOLD_NAME
        seen, hit, writes = [], [], []
        warning = self.make_root(root, root_descriptor(seen), failing_cleanup("unlink", seen, hit),
                                 short_write(hold, 29, errno.EFBIG, writes))
        self.assertEqual((writes, hit), ([31, 2], ["unlink"]))
        self.assertEqual(hold.read_bytes(), EMPTY_HOLD[:29])
        self.assertTrue(warning.startswith(f"the empty legal hold file {HOLD} of a new media root was not written "
                                           "completely"), warning)


class CloseWarningTests(Base):
    def fsyncs(self, events: list, seen: list, fail_root: bool = False):
        """Record the fsync of the hold file ('fsync hold') and the first fsync of the root's own
        descriptor ('fsync root'; ``fail_root``: it fails with EIO) in ``events``."""
        real = os.fsync
        hold_names = []

        def fsync(fd):
            if seen and fd == seen[-1] and "fsync root" not in events:
                events.append("fsync root")
                if fail_root:
                    raise failure(errno.EIO)
            elif names(fd).endswith("/" + DEFAULT_HOLD_NAME) and not hold_names:
                hold_names.append(fd)
                events.append("fsync hold")
            return real(fd)

        return mock.patch.object(os, "fsync", fsync)

    def test_a_failing_close_after_a_successful_write_is_warned_once(self):  # RED: no warning
        for fsync in (False, True):
            with self.subTest(fsync=fsync), registered("s3cr3t"):
                root = self.out / f"pw-s3cr3t-{fsync}" / "media"  # a registered secret in the path: masked
                hold = root / DEFAULT_HOLD_NAME
                events, seen = [], []
                with closing_fails(hold, events), root_descriptor(seen), self.fsyncs(events, seen), \
                        self.assertLogs(STORAGE_LOG, "WARNING") as cm:
                    MediaStore(root, fsync=fsync).make_parent(root / f"cam01/20261201/{EID}_clip.mp4")  # no raise
                # one close call (never closed twice); with fsync on, the file was synced before the
                # close and the root's fsync follows it
                self.assertEqual(events, ["fsync hold", "close", "fsync root"] if fsync else ["close"])
                self.assertEqual(len(cm.records), 1, cm.output)
                record = cm.records[0]
                self.assertEqual(record.args, (mask_text(str(hold)), f"OSError: [Errno {errno.EIO}] {os.strerror(errno.EIO)}"))
                self.assertNotIn("s3cr3t", record.getMessage())
                warning = record.msg % (HOLD, *record.args[1:])
                for said in (f"closing the empty legal hold file {HOLD} of a new media root failed: OSError: "
                             f"[Errno {errno.EIO}]", f"{UNLESS}, the file stays",
                             "with media.fsync on, its complete content was synced before the close",
                             "with it off, its content may be incomplete",
                             f"{IF_DEFAULT} applies the empty policy (no holds) when the file is complete, and "
                             "deletes nothing until a valid hold file is there when it is not"):
                    self.assertIn(said, warning)
                self.assertEqual(warning.count("retention"), 1, warning)
                self.assertEqual(hold.read_bytes(), EMPTY_HOLD)
                self.assertTrue((root / "cam01" / "20261201").is_dir())  # the media write went on

    def test_a_failing_root_fsync_after_a_failing_close_is_warned_too(self):  # RED: one warning only
        root = self.out / "media"
        hold = root / DEFAULT_HOLD_NAME
        events, seen = [], []
        with closing_fails(hold, events), root_descriptor(seen), self.fsyncs(events, seen, fail_root=True), \
                self.assertLogs(STORAGE_LOG, "WARNING") as cm:
            MediaStore(root, fsync=True).make_parent(root / f"cam01/20261201/{EID}_clip.mp4")
        self.assertEqual(events, ["fsync hold", "close", "fsync root"])
        self.assertEqual([r.msg for r in cm.records],
                         [storage._HOLD_FILE_WARNINGS.get(key) for key in ("close", "unsynced root")])


class RefusalTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()

    def tearDown(self):
        self._tmp.cleanup()

    @contextlib.contextmanager
    def ftruncate_fails(self, path: Path, code: int):
        real = os.ftruncate

        def ftruncate(fd, length):
            if names(fd).startswith(str(path)):
                raise failure(code)
            return real(fd, length)

        with mock.patch.object(os, "ftruncate", ftruncate):
            yield

    def test_a_failing_close_never_replaces_the_refusal(self):  # RED: the close's EIO propagated
        cases = (
            ("exclusive: refused by the check", dict(append=False, exclusive=True), safe_files.RefusedFileError,
             lambda p: owned_by_another_user(p.name)),
            ("truncating: refused by the check", dict(append=False), safe_files.RefusedFileError,
             lambda p: owned_by_another_user(p.name)),
            ("truncating: ftruncate failing", dict(append=False), OSError,
             lambda p: self.ftruncate_fails(p, errno.ENOSPC)),
        )
        for label, kw, refusal, failing in cases:
            with self.subTest(label):
                path = self.base / f"{label.split(':')[0]}-{len(label)}.bin"
                closes = []
                with failing(path), closing_fails(path, closes):
                    with self.assertRaises(OSError) as cm:
                        safe_files.open_output(path, **kw)
                self.assertIs(type(cm.exception), refusal)
                self.assertNotEqual(cm.exception.errno, errno.EIO)  # the close's error did not replace it
                if refusal is OSError:
                    self.assertEqual(cm.exception.errno, errno.ENOSPC)
                self.assertEqual(closes, ["close"])
                self.assertFalse(os.path.lexists(path))  # the new file it made is removed, as before

    def test_an_existing_entry_stays_when_the_close_fails_too(self):  # RED: the close's EIO propagated
        path = self.base / "existing.bin"
        path.write_bytes(b"kept")
        closes = []
        with owned_by_another_user(path.name), closing_fails(path, closes):
            with self.assertRaises(safe_files.RefusedFileError):
                safe_files.open_output(path, append=False)
        self.assertEqual(closes, ["close"])
        self.assertEqual(path.read_bytes(), b"kept")  # an entry that was there is left as it was


if __name__ == "__main__":
    unittest.main()
