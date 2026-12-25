"""The warnings of a failed hold file of a new media root say exactly what is left, and what retention
does with it only for the default hold file (dev batch 1, fourth round, after two reviews of
the third round: findings V4 and V5 and the ``os.close`` point of one, N1 and N2 of the other).

V5: ``EMPTY_HOLD`` is 31 bytes, 30 of JSON and a newline. A write that stops after the 30 JSON bytes
(a 30-byte file size limit on a local file system, SIGXFSZ ignored as CPython does: the first write
returns 30, the next fails with EFBIG) leaves a valid empty policy; when its removal failed too, the
third round warned 'partial' ('deleting nothing'), but retention applied the file. Now the bytes
written are counted (the descriptor's offset), and 30 or more mean the complete policy ('complete',
without claiming that the fsync failed). N2: an exclusive open that refused the file it had just made
and could not remove it leaves that empty file; the 'nothing' warning now says so.

V4: the storage always makes the default ``<root>/legal_hold.json``, while retention reads
``media.legal_hold_file``, which may name another file. The warnings stated unconditionally what
retention does; now each says it only for the default file. The 'unsynced root' warning gets the
qualification of the others (unless its name was replaced or removed meanwhile).

``os.close`` of the hold file: on the failure path its error replaced the write's error and the
warning; on the success path it failed the media write. Now it never propagates.

All tests here are RED: they fail on the tree of the third round.

Fifth round, after the review of the fourth round (findings W3, W4, W5 and the RLIMIT note of
W6): the bytes written are counted from ``os.write``'s return values, not from the descriptor's
offset (``test_dev1_k_hold_close``); a failing close on the success path now gives one warning (the
success subtest of ``CloseTests`` requires it: it fails on the tree of the fourth round, which was
silent). The warnings are checked in their own text, with the hold file's path argument replaced
(the path is checked separately, masked): a TMPDIR named ``retention`` or ``fsync`` failed the counts
and exclusions before. The RLIMIT child's failing removal requires the root's own descriptor (the one
``_create_hold_file`` received), not just any ``dir_fd``. The close spy (``closing_fails``, shared with
``test_dev1_k_hold_close``) remembers the descriptor it released, so a second close of it shows on
either path (the review of the fifth round: before, a released descriptor no longer named the file
and a second close went unseen).
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT
from tests.unit.test_dev1_b_media_files import owned_by_another_user
from qsentry.common.masking import mask_text
from qsentry.media import make_sweeper, storage
from qsentry.media.config import MediaConfig
from qsentry.media.retention import DAY_NS
from qsentry.media.storage import DEFAULT_HOLD_NAME, EMPTY_HOLD, MediaStore

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-00000000b014"
STORAGE_LOG = "qsentry.media.storage"
RETENTION_LOG = "qsentry.media.retention"
IF_DEFAULT = "if retention reads this file (the default media.legal_hold_file), it"
UNLESS = "unless its name was replaced or removed meanwhile"
HOLD = "<hold file>"  # stands for the hold file's path in a warning's text (``Base.make_root``)


def failure(code: int) -> OSError:
    return OSError(code, os.strerror(code))


def names(fd: int) -> str:
    try:
        return os.readlink(f"/proc/self/fd/{fd}")
    except OSError:
        return ""


@contextlib.contextmanager
def root_descriptor(seen: list):
    """Record the root folder's descriptor that ``_create_hold_file`` receives."""
    real = storage._create_hold_file

    def spy(root, fsync, root_fd):
        seen.append(root_fd)
        return real(root, fsync, root_fd)

    with mock.patch.object(storage, "_create_hold_file", spy):
        yield


def failing_cleanup(step: str, seen: list, hit: list):
    """``os.lstat`` or ``os.unlink`` of the hold file fails with EIO: only the call for the name
    ``DEFAULT_HOLD_NAME`` relative to the root's descriptor (``dir_fd``), as the removal makes it."""
    real = getattr(os, step)

    def call(p, *a, **kw):
        if p == DEFAULT_HOLD_NAME and seen and kw.get("dir_fd") == seen[-1]:
            hit.append(step)
            raise failure(errno.EIO)
        return real(p, *a, **kw)

    return mock.patch.object(os, step, call)


def short_write(hold: Path, first: int, then: int, writes: list):
    """The hold file's first write stores ``first`` bytes (a short write), the next fails with ``then``."""
    real = os.write

    def write(fd, data):
        if names(fd).startswith(str(hold)):
            writes.append(len(data))
            if len(writes) == 1:
                return real(fd, bytes(data[:first]))
            raise failure(then)
        return real(fd, data)

    return mock.patch.object(os, "write", write)


def closing_fails(path: Path, hit: list, code: int = errno.EIO):
    """``os.close`` of a descriptor of ``path`` releases it (as Linux does) and fails with ``code``
    ('close' in ``hit``). A later ``os.close`` of a number released so, while nothing has opened it
    again, is a second close of the same descriptor: 'close again' in ``hit`` (fifth round, second
    pass: once released, the descriptor no longer names ``path``, so a second close went unseen)."""
    real = os.close
    released = set()

    def close(fd):
        if fd in released and not names(fd):
            hit.append("close again")
            return real(fd)
        if names(fd).startswith(str(path)):
            real(fd)
            released.add(fd)
            hit.append("close")
            raise failure(code)
        return real(fd)

    return mock.patch.object(os, "close", close)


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

    def make_root(self, root: Path, *patches, fsync: bool = True) -> str:
        """Make the media root through ``make_parent``; the one warning of the storage, with its
        first argument, the hold file's path (masked: checked here), replaced by HOLD. The words of
        a warning are looked for in its own text, whatever the temporary folder's name holds (fifth
        round, W5: a TMPDIR named ``retention`` or ``fsync`` failed the counts and exclusions)."""
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            with self.assertLogs(STORAGE_LOG, "WARNING") as cm:
                MediaStore(root, fsync=fsync).make_parent(root / f"cam01/20261201/{EID}_clip.mp4")
        self.assertEqual(len(cm.records), 1, cm.output)
        return self.without_path(cm.records[0].msg, cm.records[0].args, root)

    def without_path(self, template: str, args, root: Path) -> str:
        """The warning's text with its path argument replaced by HOLD (the path must be the masked
        path of ``root``'s hold file)."""
        self.assertEqual(len(args), 2, args)
        self.assertEqual(args[0], mask_text(str(root / DEFAULT_HOLD_NAME)))
        return template % (HOLD, *args[1:])

    def expired_clip(self, root: Path) -> Path:
        clip = root / f"cam07/20261001/{EID}_clip.mp4"
        clip.parent.mkdir(parents=True)
        clip.write_bytes(b"old evidence")
        os.utime(clip, ns=(NOW - 40 * DAY_NS,) * 2)
        return clip

    def sweep(self, root: Path, **cfg):
        return make_sweeper(MediaConfig(dir=str(root), **cfg), self.out).sweep(NOW)

    def conditional(self, warning: str) -> None:
        """What retention does is said once, and only for the default hold file."""
        self.assertEqual(warning.count("retention"), 1, warning)
        self.assertIn(IF_DEFAULT, warning)


RLIMIT_SCRIPT = """import sys; sys.modules.setdefault('openvino.tools.ovc', None)
import errno, json, logging, os, resource
from pathlib import Path
from qsentry.media import storage
from qsentry.media.storage import DEFAULT_HOLD_NAME, MediaStore
root = Path(sys.argv[1])
root_fds, seen = [], []
real_create, real_unlink = storage._create_hold_file, os.unlink
def create(root, fsync, root_fd):  # the root folder's descriptor the hold file is made in
    root_fds.append(root_fd)
    return real_create(root, fsync, root_fd)
storage._create_hold_file = create
def unlink(p, *a, **kw):  # the removal of the hold file, in the root's own descriptor, fails (EIO)
    if p == DEFAULT_HOLD_NAME and root_fds and kw.get("dir_fd") == root_fds[-1]:
        seen.append("unlink")
        raise OSError(errno.EIO, os.strerror(errno.EIO))
    return real_unlink(p, *a, **kw)
os.unlink = unlink
records = []
handler = logging.Handler(logging.WARNING)
handler.emit = lambda record: records.append([record.msg, [str(a) for a in record.args]])
logging.getLogger("qsentry.media.storage").addHandler(handler)
resource.setrlimit(resource.RLIMIT_FSIZE, (30, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))
MediaStore(root, fsync=True).make_parent(root / "cam01" / "20261201" / "x_clip.mp4")
print(json.dumps({"warnings": records, "removal": seen}))
"""


class WhatIsLeftTests(Base):
    def test_30_of_31_bytes_and_a_failed_removal_leave_the_complete_policy(self):  # RED: 'partial'
        self.assertEqual(len(EMPTY_HOLD), 31)
        self.assertEqual(json.loads(EMPTY_HOLD[:30]), {"event_ids": [], "paths": []})  # valid without the newline
        for then, step in ((errno.EFBIG, "unlink"), (errno.EIO, "lstat")):
            with self.subTest(then=errno.errorcode[then], cleanup=step):
                root = self.out / f"media_{step}"
                hold = root / DEFAULT_HOLD_NAME
                seen, hit, writes = [], [], []
                warning = self.make_root(root, root_descriptor(seen), failing_cleanup(step, seen, hit),
                                         short_write(hold, 30, then, writes))
                self.assertEqual(writes, [31, 1])  # 30 bytes, then the newline failed
                self.assertEqual(hit, [step])  # the removal was tried and failed
                self.assertEqual(hold.read_bytes(), EMPTY_HOLD[:30])
                for said in ("holds the complete empty policy, but writing or syncing it failed",
                             os.strerror(then), "it could not be removed",
                             f"{UNLESS}, the file stays, perhaps not durable",
                             f"{IF_DEFAULT} applies the empty policy (no holds)"):
                    self.assertIn(said, warning)
                self.assertNotIn("fsync", warning)  # the newline's write failed, not an fsync
                self.conditional(warning)
                clip = self.expired_clip(root)
                with self.assertNoLogs(RETENTION_LOG, "ERROR"):
                    report = self.sweep(root)  # the valid empty policy is applied
                self.assertEqual((report.hold_file_present, report.hold_error, report.deleted), (True, None, 1))
                self.assertFalse(clip.exists())

    def test_a_30_byte_file_size_limit_stops_the_write_there(self):  # RED: 'partial'
        # The same on a real local file system: RLIMIT_FSIZE 30 in a child process (CPython ignores
        # SIGXFSZ), whose removal of the hold file fails.
        root = self.out / "media"
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
               "CUDA_VISIBLE_DEVICES": "", "ORT_DISABLE_TELEMETRY": "1"}
        done = subprocess.run([sys.executable, "-B", "-c", RLIMIT_SCRIPT, str(root)], capture_output=True,
                              text=True, timeout=120, env=env, cwd=ROOT)
        self.assertEqual(done.returncode, 0, done.stderr)
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["removal"], ["unlink"])
        self.assertEqual(len(out["warnings"]), 1, out)
        warning = self.without_path(*out["warnings"][0], root)
        self.assertIn("holds the complete empty policy, but writing or syncing it failed", warning)
        self.assertIn(os.strerror(errno.EFBIG), warning)
        self.assertEqual((root / DEFAULT_HOLD_NAME).read_bytes(), EMPTY_HOLD[:30])
        clip = self.expired_clip(root)
        report = self.sweep(root)
        self.assertEqual((report.hold_error, report.deleted), (None, 1))
        self.assertFalse(clip.exists())

    def test_a_refused_new_file_that_cannot_be_removed_leaves_an_empty_file(self):  # RED (N2)
        root = self.out / "media"
        hold = root / DEFAULT_HOLD_NAME
        seen, hit = [], []
        warning = self.make_root(root, root_descriptor(seen), failing_cleanup("unlink", seen, hit),
                                 owned_by_another_user(DEFAULT_HOLD_NAME))
        self.assertEqual(hit, ["unlink"])
        self.assertEqual(hold.read_bytes(), b"")  # the refused new file stays, empty
        for said in (f"cannot create the empty legal hold file {HOLD}", "refused: owned by uid",
                     "no file of this call is left there (an empty one at most, when the new file was "
                     "refused and could not be removed)",
                     f"{IF_DEFAULT} deletes nothing until a valid hold file is there"):
            self.assertIn(said, warning)
        self.conditional(warning)
        clip = self.expired_clip(root)
        with self.assertLogs(RETENTION_LOG, "ERROR"):
            report = self.sweep(root)
        self.assertTrue(report.hold_error.startswith("legal hold file unreadable"), report.hold_error)
        self.assertEqual((report.hold_file_present, report.deleted), (True, 0))
        self.assertTrue(clip.exists())


class ConditionalTests(Base):
    def leave(self, kind: str, root: Path) -> str:
        """Make ``root`` so that its hold file leaves ``kind``; the warning."""
        hold = root / DEFAULT_HOLD_NAME
        seen, hit, writes = [], [], []
        real_fsync = os.fsync

        def fsync_failing(target):  # the first fsync of ``target`` fails (EIO)
            failed = []

            def fsync(fd):
                if not failed and names(fd) == str(target):
                    failed.append(fd)
                    raise failure(errno.EIO)
                return real_fsync(fd)
            return mock.patch.object(os, "fsync", fsync)

        patches = {
            "nothing": [short_write(hold, 5, errno.EIO, writes)],
            "complete": [root_descriptor(seen), failing_cleanup("unlink", seen, hit), fsync_failing(hold)],
            "partial": [root_descriptor(seen), failing_cleanup("lstat", seen, hit), short_write(hold, 5, errno.EIO, writes)],
            "unsynced root": [fsync_failing(root)],
        }[kind]
        return self.make_root(root, *patches)

    def test_no_warning_claims_what_retention_does_unconditionally(self):  # RED
        elsewhere = self.base / "legal" / "holds.json"  # media.legal_hold_file outside the media root
        elsewhere.parent.mkdir()
        elsewhere.write_text(json.dumps({"event_ids": [EID], "paths": []}))  # holds the expired clip
        for kind, left in (("nothing", None), ("complete", EMPTY_HOLD), ("partial", EMPTY_HOLD[:5]),
                           ("unsynced root", EMPTY_HOLD)):
            with self.subTest(kind):
                root = self.out / kind.replace(" ", "_")
                warning = self.leave(kind, root)
                self.conditional(warning)
                hold = root / DEFAULT_HOLD_NAME
                self.assertEqual(hold.read_bytes() if os.path.lexists(hold) else None, left)
                clip = self.expired_clip(root)
                # retention reads the configured file, whatever the default one holds
                with self.assertNoLogs(RETENTION_LOG, "ERROR"):
                    report = self.sweep(root, legal_hold_file=str(elsewhere))
                self.assertEqual((report.hold_error, report.held, report.deleted), (None, 1, 0))
                self.assertTrue(clip.exists())

    def test_the_unsynced_root_warning_says_unless_replaced_or_removed(self):  # RED
        warning = self.leave("unsynced root", self.out / "media")
        for said in ("is complete, but the fsync of the media root failed", f"{UNLESS}, the file stays",
                     f"{IF_DEFAULT} applies the empty policy (no holds), and after a crash, which may lose "
                     "the file's entry, it deletes nothing until a valid hold file is there"):
            self.assertIn(said, warning)


class CloseTests(Base):
    def test_a_failing_close_of_the_hold_file_never_propagates(self):  # RED: the close error escaped
        with self.subTest("the failure path"):  # the write's error and its warning stand
            root = self.out / "failed"
            hold = root / DEFAULT_HOLD_NAME
            hit, writes = [], []
            warning = self.make_root(root, short_write(hold, 5, errno.ENOSPC, writes), closing_fails(hold, hit))
            self.assertEqual(hit, ["close"])  # one close, never a second one
            self.assertIn(f"OSError: [Errno {errno.ENOSPC}] {os.strerror(errno.ENOSPC)}", warning)
            self.assertNotIn(os.strerror(errno.EIO), warning)
            self.assertIn("no file of this call is left there", warning)
            self.assertFalse(os.path.lexists(hold))  # removed before the close
        with self.subTest("the success path"):  # fifth round (W4): one warning, nothing propagates
            root = self.out / "written"
            hold = root / DEFAULT_HOLD_NAME
            hit = []
            warning = self.make_root(root, closing_fails(hold, hit))  # the media write goes on
            self.assertEqual(hit, ["close"])  # one close, never a second one
            self.assertTrue(warning.startswith(f"closing the empty legal hold file {HOLD} of a new media root "
                                               f"failed: OSError: [Errno {errno.EIO}]"), warning)
            self.assertEqual(hold.read_bytes(), EMPTY_HOLD)
            self.assertTrue((root / "cam01" / "20261201").is_dir())


if __name__ == "__main__":
    unittest.main()
