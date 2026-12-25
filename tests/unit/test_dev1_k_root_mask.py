"""The media worker replaces the media root in an error text only where it stands as a whole path,
and masks credentials in each piece around it (dev batch 1, fifth round, after the review of
the fourth round: finding W2, the rest of V3, and the fourth round's review notes N2 and N4).

W2: the fourth round replaced every occurrence of the root's spellings before masking. An occurrence
inside other text broke the syntax that masking recognises: with the root ``/admin``, the URL
``rtsp://admin:pw@10.0.0.5/s`` became ``rtsp:/<media>:pw@10.0.0.5/s`` and the short password stayed;
with the root ``/token``, the file ``/token/token=hunter2/x.jpg`` became
``<media><media>=hunter2/x.jpg`` and the value stayed. N4: a sibling folder ``/srv/media-old`` came
out as ``<media>-old``. N2: a registered secret that is a part of '<media>' (``edi``) changed the
token, because the whole text was masked after the replacement. V3 (rest): the absolute spelling of a
relative root was taken when the worker was built; after a change of the current folder an error
named the new absolute path and the working folder stayed in front of '<media>'.

Now the spellings are taken at each call (the root as given, its absolute path when the worker was
built and at the call), each plain and as ``repr`` escapes it, longest first in one pattern; an
occurrence counts only as a whole path: at the start of the text or after a character that is not a
letter, digit, '_', '.', '-' or '~', and at the end of the text or before '/', a quote, white space,
')', ',', ';', ']' or '>'. The text is cut at the occurrences, each piece is masked on its own, and
the pieces are joined with '<media>' (never masked), after the type's name and ': ' (never masked
either). The review of the fifth round added cases that no test held: '=' after a spelling (a
parameter named like the root's last name: a sibling folder ``/data/token=...`` of the root
``/data/token``, a URL parameter ``?token=...`` for the relative root ``token``) and a registered
secret in the type's name ('Error').

Sixth round: '<media>' and the type's name are not masked in ``_err``'s text, but the records mask
that text again as a whole, so 'never masked' holds for ``_err`` only (``test_dev1_l_root_mask``:
'<m***a>' and 'OS***' in the records); the boundaries are now rules v2 (``worker._root_pattern``: a
URL's authority is never the root; '&', '?', '#' end a path, and so do ':', '.', '!' before white
space or the end). Every test here still passes.

Tests marked RED fail on the tree of the fourth round; pins pass there.
"""

from __future__ import annotations

import contextlib
import errno
import os
import random
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_h_error_texts import Base
from tests.unit.test_dev1_j_root_mask import registered, rendered
from qsentry.common.masking import mask_text, safe_exc
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker

EIO_TEXT = f"[Errno {errno.EIO}] {os.strerror(errno.EIO)}"


def worker(root: Path | str) -> MediaWorker:
    """A worker that is never started (its constructor touches no file)."""
    return MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), root, live=False)


@contextlib.contextmanager
def in_folder(path: Path):
    """The current folder is ``path`` inside the block."""
    cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(cwd)


class SyntaxTests(Base):
    def test_a_root_inside_a_url_does_not_unmask_its_password(self):  # RED: 'pw' shown
        w = worker(Path("/admin"))
        for text, expected in (
                ("cannot open rtsp://admin:pw@10.0.0.5/s", "cannot open rtsp://***@10.0.0.5/s"),
                ("cannot open rtsp://admin@10.0.0.5/admin/s", "cannot open rtsp://***@10.0.0.5/admin/s"),
                ("rtsp://u:pw@cam/s failed for /admin/x", "rtsp://***@cam/s failed for <media>/x")):
            with self.subTest(text):
                self.assertEqual(w._err(RuntimeError(text)), f"RuntimeError: {expected}")

    def test_a_root_before_a_parameter_does_not_unmask_its_value(self):  # RED: 'hunter2' shown
        # The root before a parameter named like its last name; and '=' right after a spelling does
        # not end the root (the review of the fifth round: no test held it), so a parameter named like
        # the root's last name, a sibling folder or a URL's parameter, is no occurrence of the root,
        # and masking sees the parameter whole, as in any text without the root.
        for root, exc, expected, without_root in (
                (Path("/token"), PermissionError(errno.EACCES, os.strerror(errno.EACCES), "/token/token=hunter2/x.jpg"),
                 f"PermissionError: [Errno {errno.EACCES}] {os.strerror(errno.EACCES)}: '<media>/token=***'", False),
                (Path("/data/token"), OSError(errno.EIO, os.strerror(errno.EIO), "/data/token=hunter2/x.jpg"),
                 f"OSError: {EIO_TEXT}: '/data/token=***'", True),
                (Path("token"), RuntimeError("cannot open rtsp://10.0.0.5/s?token=hunter2"),
                 "RuntimeError: cannot open rtsp://10.0.0.5/s?token=***", True)):
            with self.subTest(root=str(root)):
                self.assertEqual(worker(root)._err(exc), expected)
                self.assertNotIn("hunter2", expected)
                if without_root:
                    self.assertEqual(expected, mask_text(safe_exc(exc)))

    def test_a_sibling_folder_is_not_taken_for_the_root(self):  # RED: '<media>-old'
        root = self.base / "srv" / "media"
        w = worker(root)
        for other in ("media-old/cam01/x.jpg", "media.bak", "media~/x", "media_2/x", "mediaX", "mediaé"):
            with self.subTest(other):
                exc = OSError(errno.EIO, os.strerror(errno.EIO), str(root.parent / other))
                self.assertEqual(w._err(exc), mask_text(safe_exc(exc)))  # as for any text without the root
        for before in ("x", "_", ".", "-", "~", "é"):  # a longer path that only ends like the root
            with self.subTest(before=before):
                exc = RuntimeError(f"cannot read {before}{root}/cam01/x.jpg")
                self.assertEqual(w._err(exc), mask_text(safe_exc(exc)))
        for after in ("/x.jpg", "'", '"', " next", "\tnext", "\nnext", ")", ",", ";", "]", ">", ""):
            with self.subTest(after=after):  # the root as a whole path: replaced
                self.assertEqual(w._err(RuntimeError(f"({root}{after}")), f"RuntimeError: (<media>{after}")

    def test_a_registered_secret_changes_neither_the_token_nor_the_type_name(self):  # RED: '<m***a>'
        # The type's name goes in front of the masked pieces and is never masked, as in safe_exc
        # (the review of the fifth round: no test held it; the fourth round masked it again, 'OS***').
        root = self.base / "media"
        w = worker(root)
        with registered("edi", "<me", "ia>", "Error"):
            exc = OSError(errno.EIO, os.strerror(errno.EIO), str(root / "cam01" / "edi.jpg"))
            with self.subTest("the root's text"):
                self.assertEqual(w._err(exc), f"OSError: {EIO_TEXT}: "
                                              f"{rendered(str(root / 'cam01/edi.jpg'), '<media>/cam01/***.jpg')}")
            with self.subTest("a text without the root"):
                self.assertEqual(w._err(RuntimeError("an Error without the root")),
                                 "RuntimeError: an *** without the root")


class CurrentFolderTests(Base):
    def test_a_relative_root_after_a_change_of_the_current_folder(self):  # RED: the new folder shown
        (self.base / "one").mkdir()
        two = self.base / "two"
        (two / "a").mkdir(parents=True)
        (two / "a" / "current").symlink_to(two / "a" / "gone")  # the root's parent is a dangling link
        with in_folder(self.base / "one"):  # the worker is built here (library use: a relative root)
            error, reason = self.snapshot_record(Path("a/current/media"), in_folder(two))
        self.assertEqual(error, f"FileNotFoundError: [Errno {errno.ENOENT}] {os.strerror(errno.ENOENT)}: "
                                f"{rendered(str(two / 'a/current/media'), '<media>')}")
        self.assertEqual(reason, error)
        for shown in (str(self.base), "two", "current"):
            self.assertNotIn(shown, error)

    def test_a_relative_root_without_a_current_folder_at_the_call(self):  # pin: no crash
        gone = self.base / "gone"
        gone.mkdir()
        w = worker(Path("media"))
        with in_folder(gone):
            gone.rmdir()  # os.getcwd() fails now
            error = w._err(RuntimeError("cannot write media/cam01/x.jpg"))
        self.assertEqual(error, "RuntimeError: cannot write <media>/cam01/x.jpg")


class UnchangedTests(Base):
    def test_escaped_roots_are_still_masked(self):  # pin
        for name in ("qs\\media", "qs\x01media", "qs\nmedia", "it's \"q\"", "tab\there", "x\x7fy"):
            with self.subTest(repr(name)):
                root = self.base / name
                w = worker(root)
                one = OSError(errno.EIO, os.strerror(errno.EIO), str(root / "cam01" / "x.jpg"))
                self.assertEqual(w._err(one), f"OSError: {EIO_TEXT}: "
                                              f"{rendered(str(root / 'cam01/x.jpg'), '<media>/cam01/x.jpg')}")
                two = OSError(errno.EXDEV, os.strerror(errno.EXDEV), str(root / "a.tmp"), None, str(root / "a.jpg"))
                self.assertEqual(w._err(two), f"OSError: [Errno {errno.EXDEV}] {os.strerror(errno.EXDEV)}: "
                                              f"{rendered(str(root / 'a.tmp'), '<media>/a.tmp')} -> "
                                              f"{rendered(str(root / 'a.jpg'), '<media>/a.jpg')}")
                for shown in (str(self.base), repr(str(self.base))[1:-1]):
                    self.assertNotIn(shown, w._err(one))

    def test_texts_without_the_root_come_out_as_before(self):  # pin: a fixed sample of 2,000 texts
        # Without the root, the text is one piece: the type's name, ': ' and the masked text, which
        # is ``safe_exc(exc)``. The text of the fourth round (and of every round before) masked that
        # once more, ``mask_text(safe_exc(exc))``; the two are equal whenever masking leaves
        # ``safe_exc(exc)`` as it is. Masking is not idempotent in rare texts (a ``token=`` value
        # that held the '/' ending a URL's authority, as in 'rtsp://x&token=a/b;c@h', or a
        # registered secret in the type's name): there the text is now masked once (the fuzz of
        # the fifth round's report lists them).
        rnd = random.Random(20261221)
        parts = ("rtsp://", "admin", ":", "pw", "p@ss", "@", "10.0.0.5", "/", "s", "?", "&", "=", "password=",
                 "token=", "PWD=", "secret", "hunter2", "s3cret!", "'", '"', "\\", "\\\\", " ", "\n", "\t", ";",
                 "카메라", "é", "Ω", "\udcff", "[Errno 5] ", "x.jpg", "http://u:p@h/", "<", ">", "***", ")", ",")
        w = worker(self.base / "media")  # the base folder never appears in these texts
        types = (RuntimeError, ValueError, OSError, PermissionError, KeyError)
        fixed = 0
        with registered("s3cret!", "hunter2", "Ωmega"):
            for i in range(2000):
                text = "".join(rnd.choice(parts) for _ in range(rnd.randint(0, 12)))
                exc = types[i % len(types)](text)
                old = mask_text(safe_exc(exc))
                if mask_text(safe_exc(exc)) == safe_exc(exc):
                    fixed += 1
                    self.assertEqual(w._err(exc), old, repr(text))
        self.assertGreater(fixed, 1900)


if __name__ == "__main__":
    unittest.main()
