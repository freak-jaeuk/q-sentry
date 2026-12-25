"""Error texts of media failures that reach the media records (dev batch 1, third round, after the
review of the second round: findings U3 and U4).

U3: since the second round the media root is made with ``mkdir`` in its parent folder, which is
opened first (``storage._mkdir_root``). An error of that open or of that ``mkdir`` named the parent
folder (an absolute installation path: a dangling link or a regular file as the root's parent) or
the bare name ('media': EACCES or ENOSPC of the relative ``mkdir``). The media worker masks only the
media root's path as '<media>', so the installation path or the bare name reached
``MediaResult.error``, ``detail.reason`` and the media lines of events.jsonl, and a failed
video-clock record depended on the installation path. The fix round before it (``mkdir`` by path)
named the root, which the worker masked. Now such an error names the root as written again (class,
errno and strerror unchanged), so its text is the fix round's.

U4: Python renders the file name of an OSError with ``repr``, so a backslash or a control character
in the path is escaped in ``str(exc)``. The worker masked only the plain spelling of the media root,
and a media root whose path holds a backslash reached the record unmasked. The worker masks the
escaped spelling too now.

All tests here are RED: they failed on the tree of the second round. The four U3 tests pass with
the fix round's source.

Fourth round, after the review of the third round (finding V6): the two record tests built
the expected text with single quotes around '<media>', but Python chooses the quotes of a file name
by the whole name, so a TMPDIR with an apostrophe (and no double quote) gave double quotes and failed
them although the root was masked. They now take the quotes from ``repr`` of the actual path
(``rendered``).
"""

from __future__ import annotations

import contextlib
import errno
import os
import stat
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_b_media_files import owned_by_another_user
from tests.unit.test_media_helpers import IPPP, FakeChannel, ring_packets, wait_results
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.media.config import MediaConfig
from qsentry.media.storage import MediaStore
from qsentry.media.worker import MediaWorker

EID = "0190a1b2-0000-7000-8000-00000000b010"
REL = f"cam01/20261126/{EID}_snapshot.jpg"


def rendered(path: str, masked: str) -> str:
    """``masked`` in the quotes Python puts around the file name ``path`` (``repr``: an apostrophe in
    the path makes them double quotes)."""
    r = repr(path)
    return f"{r[0]}{masked}{r[-1]}"


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        for d in self.base.rglob("*"):  # a read-only folder of a test
            if d.is_dir() and not d.is_symlink():
                os.chmod(d, 0o755)
        self._tmp.cleanup()

    def dangling_parent(self) -> Path:
        """``<base>/a/current/media`` with ``current`` a dangling link (a storage location that is
        not mounted): the media root cannot be made."""
        (self.base / "a").mkdir()
        (self.base / "a" / "current").symlink_to(self.base / "a" / "gone")
        return self.base / "a" / "current" / "media"

    def snapshot_record(self, root: Path, *patches) -> tuple[str, str]:
        """A video-clock media worker on ``root`` whose snapshot fails; (error, reason) of the
        FAILED result. ``patches``: context managers active while the request is handled."""
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), root, live=False)
        ch = FakeChannel(w, channel_id="cam01", keep_s=60)
        ch.segment(IPPP)
        w.start()
        try:
            ch.feed(ring_packets(IPPP))
            with self.assertLogs("qsentry.media.worker", "WARNING"), contextlib.ExitStack() as stack:
                for patch in patches:
                    stack.enter_context(patch)
                w.request(MediaRequest("s", MediaKind.SNAPSHOT, "cam01", 0, EID, 3.0, 38400, REL))
                results = wait_results(w, 1, timeout_s=15.0)
        finally:
            w.close()
        final = [r for r in results if r.state is not MediaState.GENERATING]
        self.assertEqual([r.state for r in final], [MediaState.FAILED])
        return final[0].error, final[0].detail.get("reason")


class RootCreationErrorTests(Base):
    """The error of a media root that cannot be made names the root as written, as ``mkdir`` by
    path named it (fix round): same class, errno and text."""

    def check(self, root: Path, cls: type, err_no: int) -> None:
        with self.assertRaises(OSError) as cm:
            MediaStore(root, fsync=False).write_atomic(root / REL, b"jpeg")
        exc = cm.exception
        self.assertIs(type(exc), cls)
        self.assertEqual(exc.errno, err_no)
        self.assertEqual(exc.filename, str(root))
        self.assertEqual(str(exc), f"[Errno {err_no}] {os.strerror(err_no)}: {str(root)!r}")
        self.assertFalse(os.path.lexists(root))

    def test_a_dangling_link_as_the_roots_parent(self):  # RED: named '<base>/a/current'
        self.check(self.dangling_parent(), FileNotFoundError, errno.ENOENT)

    def test_a_regular_file_as_the_roots_parent(self):  # RED: named '<base>/b/current'
        (self.base / "b").mkdir()
        (self.base / "b" / "current").write_text("x")
        self.check(self.base / "b" / "current" / "media", NotADirectoryError, errno.ENOTDIR)

    @unittest.skipIf(os.geteuid() == 0, "root may write every folder: no write permission to withhold")
    def test_a_read_only_parent(self):  # RED: named 'media' (the relative mkdir)
        parent = self.base / "ro"
        parent.mkdir()
        os.chmod(parent, 0o500)
        self.check(parent / "media", PermissionError, errno.EACCES)
        self.assertEqual(stat.S_IMODE(os.lstat(parent).st_mode), 0o500)


class RecordTextTests(Base):
    def test_a_root_that_cannot_be_made_is_masked_in_the_record(self):  # RED (U3)
        # The parent of the media root is a dangling link. The record names '<media>' (the root),
        # neither the test folder nor the parent's name ('current'), in every installation alike.
        root = self.dangling_parent()
        error, reason = self.snapshot_record(root)
        self.assertEqual(error, f"FileNotFoundError: [Errno 2] No such file or directory: {rendered(str(root), '<media>')}")
        self.assertEqual(reason, error)
        self.assertNotIn(str(self.base), error)
        self.assertNotIn("current", error)

    def test_a_root_whose_path_holds_a_backslash_is_masked_in_the_record(self):  # RED (U4)
        # The snapshot's temporary file is refused (a volume that shows files as another user's);
        # the refusal names the final path, rendered with repr: the backslash is doubled there.
        root = self.base / "qs\\media"
        root.mkdir()
        error, reason = self.snapshot_record(root, owned_by_another_user(".tmp"))
        self.assertEqual(error, f"RefusedFileError: [Errno {errno.EPERM}] refused: owned by uid "
                                f"{os.geteuid() + 1}, not by this user: {rendered(str(root / REL), f'<media>/{REL}')}")
        self.assertEqual(reason, error)
        for shown in (str(self.base), repr(str(self.base))[1:-1], "qs\\", "qs\\\\"):
            self.assertNotIn(shown, error)
        self.assertEqual(os.listdir(root / "cam01" / "20261126"), [])  # no snapshot, no temporary file


if __name__ == "__main__":
    unittest.main()
