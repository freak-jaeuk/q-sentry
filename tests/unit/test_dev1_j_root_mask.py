"""The media worker masks the media root in error texts before it masks credentials (dev batch 1,
fourth round, after the review of the third round: finding V3).

``MediaWorker._err`` masked credentials first (``mask_text(safe_exc(exc))``) and then replaced the
root's path by '<media>'. When credential masking changed a part of the root's path, the replacement
found nothing and the installation path reached the media records: a registered RTSP password equal to
a folder name above the root (``/srv/customer-a/blue/media`` with the password ``blue``), or a folder
name that looks like a parameter (``token=blue``). Since the third round, an error of the parent's open
or of the root's ``mkdir`` names the whole root as written (before, the relative ``mkdir`` named only
'media'), so a read-only parent folder showed this for the root's own errors as well (as before dev
batch 1). A relative root (library use) was replaced inside the absolute path that ``make_parent``
names, so the working folder stayed in front of '<media>'.

The fourth round replaced the root's spellings first, in the plain exception text, longest first:
the root as given and as an absolute path (taken when the worker is built), each plain and as
``repr`` escapes it; then it masked the whole text. That is no longer the construction (the tests
here still hold). Now (fifth and sixth rounds, ``MediaWorker._err`` and ``worker._root_pattern``):
the spellings are built at each call (the root as given, its absolute path when the worker was built
and at the call, each plain and as ``repr`` escapes it, longest first); an occurrence counts only
where it stands as a whole path (the boundary rules, see ``test_dev1_k_root_mask`` and, since the
sixth round, ``test_dev1_l_root_mask``); the plain text is cut at the occurrences, each piece is
masked on its own (``mask_text``), and the pieces are joined with '<media>' after the type's name and
': '. The records mask that text again as a whole (``_fail``'s ``mask_text``, the media line's
``mask_capped``). Texts without the root come out as ``safe_exc(exc)`` (pins).

Tests marked RED fail on the tree of the third round.
"""

from __future__ import annotations

import contextlib
import errno
import os
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_h_error_texts import Base
from qsentry.common import masking
from qsentry.common.masking import mask_text, safe_exc
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker


@contextlib.contextmanager
def registered(*secrets: str):
    """Register ``secrets`` for the block only (the registry is restored afterwards)."""
    with masking._secrets_lock:
        saved = (set(masking._registered_secrets), masking._secrets_longest_first)
    try:
        for s in secrets:
            masking.register_secret(s)
        yield
    finally:
        with masking._secrets_lock:
            masking._registered_secrets.clear()
            masking._registered_secrets.update(saved[0])
            masking._secrets_longest_first = saved[1]


def rendered(path: str, masked: str) -> str:
    """``masked`` in the quotes Python puts around the file name ``path`` (``repr``: an apostrophe in
    the path makes them double quotes)."""
    r = repr(path)
    return f"{r[0]}{masked}{r[-1]}"


class RootFirstTests(Base):
    def read_only(self, parent: Path) -> Path:
        parent.mkdir(parents=True)
        os.chmod(parent, 0o500)
        return parent / "media"

    def check(self, root: Path, error: str, reason: str, *hidden: str) -> None:
        self.assertEqual(error, f"PermissionError: [Errno {errno.EACCES}] {os.strerror(errno.EACCES)}: "
                                f"{rendered(str(root), '<media>')}")
        self.assertEqual(reason, error)
        for part in (str(self.base), masking.MASK, *hidden):
            self.assertNotIn(part, error)
        self.assertFalse(os.path.lexists(root))

    @unittest.skipIf(os.geteuid() == 0, "root may write every folder: no write permission to withhold")
    def test_a_registered_secret_in_the_roots_path_does_not_unmask_the_root(self):  # RED: the path shown
        root = self.read_only(self.base / "srv" / "customer-a" / "blue")
        with registered("blue"):  # an RTSP password equal to a folder name above the root
            error, reason = self.snapshot_record(root)
        self.check(root, error, reason, "srv", "customer-a", "blue")

    @unittest.skipIf(os.geteuid() == 0, "root may write every folder: no write permission to withhold")
    def test_a_folder_named_like_a_parameter_does_not_unmask_the_root(self):  # RED: the path shown
        root = self.read_only(self.base / "srv" / "token=blue")  # 'token=...' is masked as a parameter
        error, reason = self.snapshot_record(root)
        self.check(root, error, reason, "srv", "token", "blue")

    def test_a_relative_root_is_masked_in_the_record(self):  # RED: the working folder stayed in front
        absolute = self.dangling_parent()  # <base>/a/current/media, 'current' a dangling link
        cwd = os.getcwd()
        os.chdir(self.base)
        try:
            error, reason = self.snapshot_record(Path("a/current/media"))  # library use: a relative root
        finally:
            os.chdir(cwd)
        self.assertEqual(error, f"FileNotFoundError: [Errno {errno.ENOENT}] {os.strerror(errno.ENOENT)}: "
                                f"{rendered(str(absolute), '<media>')}")
        self.assertEqual(reason, error)
        self.assertNotIn(str(self.base), error)
        self.assertNotIn("current", error)


class UnchangedTests(Base):
    def worker(self, root: Path) -> MediaWorker:
        return MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), root, live=False)

    def test_a_password_elsewhere_in_the_text_is_still_masked(self):  # pin
        root = self.base / "media"
        w = self.worker(root)
        with registered("s3cret!"):
            for exc, expected in (
                    (RuntimeError(f"cannot open rtsp://admin:pw@10.0.0.5/s for {root}/cam01/x.mp4"),
                     "RuntimeError: cannot open rtsp://***@10.0.0.5/s for <media>/cam01/x.mp4"),
                    (OSError(errno.EIO, "Input/output error", f"{root}/cam01/s3cret!.jpg"),
                     f"OSError: [Errno {errno.EIO}] Input/output error: {rendered(str(root), '<media>/cam01/***.jpg')}"),
                    (ValueError(f"password=hunter2 for {root}"), "ValueError: password=*** for <media>")):
                with self.subTest(type(exc).__name__):
                    self.assertEqual(w._err(exc), expected)

    def test_a_text_without_the_root_is_unchanged(self):  # pin
        w = self.worker(self.base / "media")
        with registered("s3cret!"):
            for exc in (OSError(errno.ENOSPC, "No space left on device"),
                        OSError(errno.EACCES, "Permission denied", "/elsewhere/s3cret!/x"),
                        RuntimeError("rtsp://user:pw@cam/stream failed; token=abc"),
                        ValueError("bad 'quote\" and \\\\ backslash")):
                with self.subTest(repr(exc)):
                    self.assertEqual(w._err(exc), mask_text(safe_exc(exc)))


if __name__ == "__main__":
    unittest.main()
