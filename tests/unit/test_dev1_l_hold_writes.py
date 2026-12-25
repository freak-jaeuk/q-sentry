"""The hold file of a new media root counts every successful short write, not only the last one (dev
batch 1, sixth round, after the review of the fifth round: finding X8 and its byte-count
remark).

Since the fifth round ``storage._create_hold_file`` takes the bytes in the file from the sum of
``os.write``'s return values. No test had two successful short writes before a failing one, so a loop
that kept only the last return value (``done = os.write(...)``) passed every test. Here the hold
file's writes store 15 and 15 bytes, then the newline's write fails (30 of 31 bytes: the complete
policy), or 10 and 10, then the next write fails (20 bytes: a partial file); the removal fails in
both, so the warning says what is left. Each write must be given the rest of the content after the
bytes written so far.

Both tests are pins of the fifth round's code (it sums); each fails under a mutation that counts only
the last successful write (the 15-15 case by its warning and its third write, the 10-10 case by its
third write).
"""

from __future__ import annotations

import errno
import os
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_j_hold_warnings import (HOLD, RETENTION_LOG, Base, failing_cleanup, failure, names,
                                                  root_descriptor)
from qsentry.media import storage
from qsentry.media.storage import DEFAULT_HOLD_NAME, EMPTY_HOLD


def short_writes(hold: Path, stored: tuple[int, ...], then: int, writes: list):
    """The hold file's writes store ``stored[i]`` bytes each and return that count (real short
    writes); the write after them fails with ``then``. ``writes``: the length each write was given."""
    real = os.write

    def write(fd, data):
        if names(fd).startswith(str(hold)):
            writes.append(len(data))
            if len(writes) <= len(stored):
                return real(fd, bytes(data[:stored[len(writes) - 1]]))
            raise failure(then)
        return real(fd, data)

    return mock.patch.object(os, "write", write)


class TwoShortWritesTests(Base):
    def leave(self, stored: tuple[int, ...]) -> tuple[Path, str, list]:
        root = self.out / "media"
        hold = root / DEFAULT_HOLD_NAME
        seen, hit, writes = [], [], []
        warning = self.make_root(root, root_descriptor(seen), failing_cleanup("unlink", seen, hit),
                                 short_writes(hold, stored, errno.EIO, writes))
        self.assertEqual(hit, ["unlink"])  # the removal was tried and failed
        return root, warning, writes

    def test_15_and_15_bytes_then_a_failed_newline_leave_the_complete_policy(self):  # pin
        self.assertEqual(len(EMPTY_HOLD), 31)
        root, warning, writes = self.leave((15, 15))
        self.assertEqual(writes, [31, 16, 1])  # the rest each time: only the newline was left
        self.assertEqual((root / DEFAULT_HOLD_NAME).read_bytes(), EMPTY_HOLD[:30])
        self.assertEqual(warning, storage._HOLD_FILE_WARNINGS["complete"]
                         % (HOLD, f"OSError: [Errno {errno.EIO}] {os.strerror(errno.EIO)}"))
        clip = self.expired_clip(root)
        with self.assertNoLogs(RETENTION_LOG, "ERROR"):
            report = self.sweep(root)  # the valid empty policy is applied
        self.assertEqual((report.hold_file_present, report.hold_error, report.deleted), (True, None, 1))
        self.assertFalse(clip.exists())

    def test_10_and_10_bytes_then_a_failed_write_leave_a_partial_file(self):  # pin
        root, warning, writes = self.leave((10, 10))
        self.assertEqual(writes, [31, 21, 11])  # the rest each time: 11 bytes were left
        self.assertEqual((root / DEFAULT_HOLD_NAME).read_bytes(), EMPTY_HOLD[:20])
        self.assertEqual(warning, storage._HOLD_FILE_WARNINGS["partial"]
                         % (HOLD, f"OSError: [Errno {errno.EIO}] {os.strerror(errno.EIO)}"))
        clip = self.expired_clip(root)
        with self.assertLogs(RETENTION_LOG, "ERROR"):
            report = self.sweep(root)  # not valid JSON: nothing is deleted
        self.assertTrue(report.hold_error.startswith("legal hold file unreadable"), report.hold_error)
        self.assertEqual((report.hold_file_present, report.deleted), (True, 0))
        self.assertTrue(clip.exists())


if __name__ == "__main__":
    unittest.main()
