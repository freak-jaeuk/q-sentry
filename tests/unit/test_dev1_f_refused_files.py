"""Refused new files are removed (S4) and a refused snapshot is reported without the writer's pid
(S5): the fix round after the review of dev batch 1.

``common.safe_files.open_output`` checks the descriptor after the open: a regular file of this user
with one name (P2D-10). On a volume that shows every file as another user's (an ownership-mapped
mount, for example), even a file the open has just created is refused. The open closed the
descriptor and raised, but left the new, empty file behind: a zero-byte ``.<snapshot>.<pid>.tmp``,
an empty ``.mp4`` under the clip's final name, an empty media index, or an empty ``legal_hold.json``
in a new media root, which retention then read as an invalid hold file instead of a missing one.
Now the open removes a file that it created itself when the check (or the truncation) refuses it,
after checking that the name still names that file; an entry that existed before the open is never
removed. A non-exclusive open learns whether it created the file by opening without O_CREAT first
and creating only with O_EXCL (an entry made meanwhile is opened as an existing one, a bounded
number of times). Since the second round (below) this holds for exclusive and truncating opens
only; an append open leaves a refused new file, as before dev batch 1.

The snapshot's refusal named its temporary file ``.<name>.<pid>.tmp``. The media worker masks only
the media root, so the pid reached the media line of events.jsonl (which copies the error and the
reason), and the same video-clock input gave different events in two runs or two layouts. The
refusal now names the snapshot's final path.

The exclusive open (temporary files, the hold file) lacked ``O_NONBLOCK``, which the module
docstring promised for every open (finding D2); it has it now, as the other opens.

Tests marked RED failed on the integrated tree of dev batch 1. The pins hold what must not change
(an existing entry is never removed, an operator path still creates through a link, a link is still
never followed) or how the new open behaves (a file another writer makes between the two opens is
not this call's, the retries are bounded; these two failed on the integrated tree too, which had no
such open). The pin of the identity check (a file another writer renames over the new one's name
while the check runs is not removed) passes on the integrated tree, which removed nothing, and fails
when the removal skips the comparison of st_dev and st_ino.

Second round, after the review of the fix round (its finding T3): the identity check shows
that the name still names the file this open created, not that no other process uses that file. A
shared file in append mode has a name, and so other users, from its creation on: another writer
opens the new media index lock file and takes ``flock`` on it before the first opener's check
refuses it (a backup's hard link, a failed ``fstat``); removing it then lets a third writer create
and lock a different file under the name, and two writers hold "the" lock at once (a compaction can
drop a concurrent append). Append opens (the media index, its lock, a destruction log inside the
root, the append-mode outputs) therefore open in one call with ``O_CREAT`` again, as before dev
batch 1, and a refused new file they created stays (empty). Removal stays for exclusive opens
(temporary files, the hold file) and truncating opens (clips, fresh outputs), whose two-step open is
now pinned with a truncating open. Tests marked RED (second round) failed on the tree of the fix
round. The snapshot refusal tests now remove the final path from the error text before they look
for the pids and '.tmp' (finding T7): a TMPDIR such as ``/var/tmp/qs.tmp`` made them fail.

Third round, after the review of the second round (finding U4 and the coverage points):
Python renders the file name of an OSError with ``repr``, so the final path of a TMPDIR with a
backslash is escaped in the error text, where removing ``str(path)`` found nothing. The direct
snapshot test now checks the file name, the reason (``strerror``: no pid, no '.tmp') and the whole
text as rendered; the worker test checks the whole record text (the worker masks the escaped
spelling of the media root too now, ``test_dev1_h_error_texts``). The one-call append test checks
the access mode (``write_only``: O_WRONLY, never O_RDWR), and the bounded open pins five rounds.

Fourth round, after the review of the third round (finding V6): the worker test took single
quotes around the masked path for granted; Python chooses the quotes by the whole file name, so a
TMPDIR with an apostrophe gave double quotes. The expected text takes them from ``repr`` of the
snapshot's actual path now.
"""

from __future__ import annotations

import errno
import fcntl
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_b_media_files import owned_by_another_user
from tests.unit.test_media_helpers import IPPP, FakeChannel, demux, ring_packets, wait_results
from qsentry.common import safe_files
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.media.clip import ClipWriter
from qsentry.media.config import MediaConfig
from qsentry.media.retention import RetentionSweeper
from qsentry.media.storage import INDEX_NAME, LOCK_NAME, MediaIndex, MediaStore
from qsentry.media.worker import MediaWorker

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-00000000b00f"
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'
VICTIM = b"bytes of a file that was there before\n"
LOG = "qsentry.media.retention"
PIDS = (1234567, 7654321)  # two writer processes (the texts are checked so that a test folder that
# holds these digits, ".tmp" or a backslash does not matter)


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.root = self.base / "media"
        self.root.mkdir()
        (self.root / "legal_hold.json").write_bytes(EMPTY_HOLD)  # an existing root: the operator made it
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        self._tmp.cleanup()

    def tree(self) -> list[str]:
        """Every entry below the test's folder (relative paths)."""
        return sorted(str(p.relative_to(self.base)) for p in self.base.rglob("*"))


class RefusedNewFileTests(Base):
    def test_open_temp_removes_the_file_it_created(self):  # RED: a zero-byte temporary file was left
        path = self.root / f".{EID}_snapshot.jpg.{PIDS[0]}.tmp"
        before = self.tree()
        with owned_by_another_user(".tmp"), self.assertRaises(safe_files.RefusedFileError) as cm:
            safe_files.open_temp(path)
        self.assertIn("owned by uid", str(cm.exception))
        self.assertFalse(os.path.lexists(path))
        self.assertEqual(self.tree(), before)

    def test_a_refused_snapshot_leaves_no_temporary_file(self):  # RED: .<name>.<pid>.tmp was left
        target = self.root / "cam01" / "20261126" / f"{EID}_snapshot.jpg"
        store = MediaStore(self.root, fsync=True)
        store.make_parent(target)
        with owned_by_another_user(".tmp"), self.assertRaises(safe_files.RefusedFileError):
            store.write_atomic(target, b"\xff\xd8 snapshot")
        self.assertEqual(os.listdir(target.parent), [])

    def test_the_hold_file_of_a_new_root_is_removed_when_refused(self):  # RED: an empty hold file was left
        root = self.base / "new_root"
        with owned_by_another_user("legal_hold.json"), \
                self.assertLogs("qsentry.media.storage", "WARNING") as cm:
            MediaStore(root, fsync=True).write_atomic(root / f"cam01/20261201/{EID}_snapshot.jpg", b"jpeg")
        self.assertIn("refused: owned by uid", cm.output[0])
        self.assertEqual(sorted(os.listdir(root)), ["cam01"])  # the root without its hold file
        self.assertEqual(mode(root), 0o750)
        with self.assertLogs(LOG, "ERROR"):
            report = RetentionSweeper(root, legal_hold_file=root / "legal_hold.json").sweep(NOW)
        # an absent hold file, as for any failed hold file (before: an empty file, 'invalid')
        self.assertTrue(report.hold_error.startswith("legal hold file not found"), report.hold_error)
        self.assertIs(report.hold_file_present, False)
        self.assertEqual(report.deleted, 0)

    def test_an_exclusive_create_removes_the_file_it_created(self):  # RED: the empty file was left
        path = self.base / "status.json.tmp-x"
        with owned_by_another_user("status.json.tmp-x"), self.assertRaises(safe_files.RefusedFileError):
            safe_files.open_output(path, append=False, exclusive=True)
        self.assertFalse(os.path.lexists(path))

    def test_a_truncating_clip_open_removes_the_file_it_created(self):  # RED: an empty .mp4 was left
        path = self.root / "cam01" / "20261126" / f"{EID}_clip.mp4"
        path.parent.mkdir(parents=True)
        params, _ = demux(IPPP)
        with owned_by_another_user("_clip.mp4"), self.assertRaises(safe_files.RefusedFileError):
            ClipWriter(path, params, step_ticks=512, fsync=False)
        self.assertEqual(os.listdir(path.parent), [])

    def test_a_truncating_open_removes_the_file_it_created(self):  # RED
        path = self.base / "results.jsonl"
        with owned_by_another_user("results.jsonl"), self.assertRaises(safe_files.RefusedFileError):
            safe_files.open_output(path, append=False)
        self.assertFalse(os.path.lexists(path))

    def test_a_refused_new_append_file_is_left(self):  # RED (second round): removed by the fix round
        # A shared file in append mode may be open in another process (the lock file even locked) as
        # soon as it has a name, so a refused new one stays, empty, as before dev batch 1 (T3).
        entry = {"path": f"cam01/20261126/{EID}_clip.mp4", "created_ns": NOW}
        with owned_by_another_user(LOCK_NAME), self.assertRaises(safe_files.RefusedFileError):
            MediaIndex(self.root).append(entry)  # the new lock file is refused
        self.assertTrue(os.path.lexists(self.root / LOCK_NAME), "the refused new lock file was removed")
        self.assertEqual((self.root / LOCK_NAME).read_bytes(), b"")
        self.assertFalse(os.path.lexists(self.root / INDEX_NAME))  # never reached
        with owned_by_another_user(INDEX_NAME), self.assertRaises(safe_files.RefusedFileError):
            MediaIndex(self.root).append(entry)  # the lock file is accepted, the new index refused
        self.assertTrue(os.path.lexists(self.root / INDEX_NAME), "the refused new index was removed")
        self.assertEqual((self.root / INDEX_NAME).read_bytes(), b"")
        self.assertEqual(mode(self.root / INDEX_NAME), 0o640)
        for label, kw in (("append", {}), ("append, write only", {"write_only": True})):
            with self.subTest(label):
                path = self.base / f"events_{len(kw)}.jsonl"
                with owned_by_another_user(path.name), self.assertRaises(safe_files.RefusedFileError):
                    safe_files.open_output(path, append=True, **kw)
                self.assertTrue(os.path.lexists(path), "the refused new file was removed")
                self.assertEqual(path.read_bytes(), b"")
                self.assertEqual(mode(path), 0o640)

    def test_an_append_open_creates_in_one_call(self):  # RED (second round): two opens in the fix round
        # As before dev batch 1: one os.open with O_CREAT and without O_EXCL (never two opens).
        real_open = os.open
        for label, kw in (("append", {}), ("append, write only", {"write_only": True})):
            with self.subTest(label):
                path = self.base / f"new_{len(kw)}.jsonl"
                calls = []

                def spy(p, flags, *a, path=path, calls=calls, **k):
                    if os.fspath(p) == os.fspath(path):
                        calls.append(flags)
                    return real_open(p, flags, *a, **k)

                with mock.patch.object(os, "open", spy):
                    os.close(safe_files.open_output(path, append=True, **kw))
                self.assertEqual(len(calls), 1, calls)
                self.assertTrue(calls[0] & os.O_CREAT and calls[0] & os.O_APPEND and calls[0] & os.O_NOFOLLOW)
                self.assertFalse(calls[0] & os.O_EXCL)
                # write_only: O_WRONLY, never O_RDWR (a log the product may write but not read)
                self.assertEqual(calls[0] & os.O_ACCMODE, os.O_WRONLY if kw else os.O_RDWR)
                self.assertEqual(mode(path), 0o640)

    def test_a_refused_clip_in_the_worker_leaves_no_file(self):  # RED: an empty .mp4 under the final name
        rel = f"cam01/20261126/{EID}_clip.mp4"
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), self.root, live=True)
        ch = FakeChannel(w, channel_id="cam01")
        ch.segment(IPPP)
        w.start()
        try:
            ch.feed(ring_packets(IPPP))
            with owned_by_another_user("_clip.mp4"), self.assertLogs("qsentry.media.worker", "WARNING"):
                w.request(MediaRequest("c", MediaKind.CLIP, "cam01", 0, EID, 3.0, 38400, rel, pre_s=1.0, post_s=1.0))
                results = wait_results(w, 1, timeout_s=15.0)
        finally:
            w.close()
        final = [r for r in results if r.state is not MediaState.GENERATING]
        self.assertEqual([r.state for r in final], [MediaState.FAILED])
        self.assertIn("refused: owned by uid", final[0].error)
        self.assertFalse(os.path.lexists(self.root / rel))


class ExistingEntryTests(Base):
    def test_an_existing_file_that_is_refused_is_never_removed(self):  # pin
        params, _ = demux(IPPP)
        openers = {
            "append": lambda p: safe_files.open_output(p, append=True),
            "append, write only": lambda p: safe_files.open_output(p, append=True, write_only=True),
            "truncate": lambda p: safe_files.open_output(p, append=False),
            "clip": lambda p: ClipWriter(p, params, step_ticks=512, fsync=False),
        }
        for label, opener in openers.items():
            with self.subTest(label):
                path = self.base / f"existing_{len(os.listdir(self.base))}_clip.mp4"
                path.write_bytes(VICTIM)
                with owned_by_another_user(path.name), self.assertRaises(safe_files.RefusedFileError):
                    opener(path)
                self.assertEqual(path.read_bytes(), VICTIM)

    def test_an_existing_hold_file_is_never_opened_or_removed(self):  # pin (O_EXCL: EEXIST)
        path = self.root / "legal_hold.json"
        with owned_by_another_user("legal_hold.json"), self.assertRaises(FileExistsError):
            safe_files.open_output(path, append=False, exclusive=True)
        self.assertEqual(path.read_bytes(), EMPTY_HOLD)

    def test_a_file_another_writer_makes_between_the_two_opens_is_not_removed(self):  # pin of the new open
        # The two-step open is the truncating open's (second round: an append open is one call).
        path = self.base / "fresh.jsonl"
        real_open = os.open
        made = []

        def racing_open(p, flags, *a, **kw):
            if os.fspath(p) == os.fspath(path) and not flags & os.O_CREAT and not made:
                try:
                    return real_open(p, flags, *a, **kw)
                except FileNotFoundError:
                    made.append(True)  # another writer creates the file right after this open missed it
                    fd = real_open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640)
                    os.write(fd, VICTIM)
                    os.close(fd)
                    raise
            return real_open(p, flags, *a, **kw)

        with mock.patch.object(os, "open", racing_open), owned_by_another_user("fresh.jsonl"), \
                self.assertRaises(safe_files.RefusedFileError):
            safe_files.open_output(path, append=False)
        self.assertEqual(made, [True])
        self.assertEqual(path.read_bytes(), VICTIM)  # neither removed nor truncated

    def test_a_file_that_replaced_the_refused_new_one_is_not_removed(self):  # pin of the identity check
        # The open removes the new file it refused only while the name still shows that file (st_dev
        # and st_ino of lstat equal to fstat of its descriptor). Here another writer renames its own
        # file over the name while the check runs: that file stays, whichever open made the new one.
        # (Without the comparison the removal took the other writer's file.) An append open removes
        # nothing since the second round (test_a_refused_new_append_file_is_left).
        openers = {
            "open_temp": safe_files.open_temp,
            "exclusive": lambda p: safe_files.open_output(p, append=False, exclusive=True),
            "truncate": lambda p: safe_files.open_output(p, append=False),
        }
        for label, opener in openers.items():
            with self.subTest(label):
                path = self.base / f"replaced_{label}.jsonl"
                other = self.base / f"other_{label}.part"
                new_files = []

                def replace_then_refuse(fd, p, *, regular_only=False, path=path, other=other, new_files=new_files):
                    new_files.append(os.fstat(fd).st_ino)  # the file this open created
                    other.write_bytes(VICTIM)
                    os.replace(other, path)  # the other writer's file takes the name meanwhile
                    raise safe_files.RefusedFileError(errno.EPERM, "refused: owned by uid 1, not by this user",
                                                      os.fspath(p))

                with mock.patch.object(safe_files, "check_descriptor", replace_then_refuse), \
                        self.assertRaises(safe_files.RefusedFileError):
                    opener(path)
                self.assertEqual(len(new_files), 1, "the open did not reach the check")
                self.assertTrue(os.path.lexists(path), "the other writer's file was removed")
                self.assertNotEqual(os.lstat(path).st_ino, new_files[0])
                self.assertEqual(path.read_bytes(), VICTIM)
                self.assertFalse(os.path.lexists(other))

    def test_an_entry_that_keeps_coming_and_going_ends_the_open(self):  # pin of the new open: bounded
        # A truncating open (the two-step open's user since the second round): exactly five rounds
        # (_OPEN_TRIES, pinned since the third round) of an open without O_CREAT and a create with
        # O_EXCL, then the last EEXIST.
        path = self.base / "flapping.jsonl"
        real_open = os.open
        calls = []

        def flapping(p, flags, *a, **kw):
            if os.fspath(p) == os.fspath(path):
                calls.append(flags)
                if flags & os.O_CREAT:
                    raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), os.fspath(p))
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), os.fspath(p))
            return real_open(p, flags, *a, **kw)

        with mock.patch.object(os, "open", flapping), self.assertRaises(FileExistsError) as cm:
            safe_files.open_output(path, append=False)
        self.assertEqual(cm.exception.errno, errno.EEXIST)
        self.assertEqual(safe_files._OPEN_TRIES, 5)
        self.assertEqual(len(calls), 10)
        self.assertEqual([bool(f & os.O_CREAT) for f in calls], [False, True] * 5)
        self.assertTrue(all(f & os.O_EXCL for f in calls if f & os.O_CREAT), "a create without O_EXCL")
        self.assertTrue(all(f & os.O_NOFOLLOW and f & os.O_NONBLOCK for f in calls))
        self.assertFalse(any(f & os.O_TRUNC for f in calls))
        self.assertFalse(os.path.lexists(path))

    def test_a_refused_new_lock_file_stays_with_the_writer_that_locked_it(self):  # RED (second round): T3
        # Writer A creates the absent index lock file. Before A's check, writer B opens the file (it
        # has a name now), passes its check and takes the lock; then a backup makes a hard link, so A's
        # check refuses the file (two names). The name must still name B's locked file: had A removed
        # it (its identity check passes, it is A's file), writer C would create and lock a new file
        # while B holds the lock on the old one.
        lock = self.root / LOCK_NAME
        self.assertFalse(os.path.lexists(lock))
        real_check = safe_files.check_descriptor
        seen = []
        b_fd = []

        def check(fd, path, *, regular_only=False):
            seen.append(os.fspath(path))
            if len(seen) == 1 and os.fspath(path) == os.fspath(lock):  # A's check of the new lock file
                b_fd.append(safe_files.open_output(lock, append=True))  # B, with its own (real) check
                fcntl.flock(b_fd[0], fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.link(lock, self.base / "backup.lock")  # a backup's hard link
            return real_check(fd, path, regular_only=regular_only)

        try:
            with mock.patch.object(safe_files, "check_descriptor", check), \
                    self.assertRaises(safe_files.RefusedFileError) as cm:
                MediaIndex(self.root).append({"path": f"cam01/20261126/{EID}_clip.mp4", "created_ns": NOW})
            self.assertIn("a file with 2 names", str(cm.exception))
            self.assertEqual(seen, [str(lock), str(lock)])  # A's check, B's check
            self.assertTrue(os.path.lexists(lock), "the lock file B holds was removed")
            self.assertEqual(os.lstat(lock).st_ino, os.fstat(b_fd[0]).st_ino, "the name names another file")
            os.unlink(self.base / "backup.lock")  # the backup is done
            c_fd = safe_files.open_output(lock, append=True)  # writer C
            try:
                with self.assertRaises(BlockingIOError):  # B still holds the lock C asks for
                    fcntl.flock(c_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(c_fd)
        finally:
            for fd in b_fd:
                os.close(fd)
        self.assertFalse(os.path.lexists(self.root / INDEX_NAME))  # A appended nothing

    def test_an_operator_path_still_creates_through_a_link(self):  # pin (links followed, as before)
        target = self.base / "audit" / "destruction.jsonl"
        target.parent.mkdir()
        link = self.base / "destruction_link.jsonl"
        link.symlink_to(target)  # dangling: the audit file does not exist yet
        fd = safe_files.open_output(link, append=True, operator_path=True)
        os.close(fd)
        self.assertTrue(target.is_file())
        self.assertTrue(link.is_symlink())
        self.assertEqual(mode(target), 0o640)

    def test_a_dangling_link_is_never_followed(self):  # pin (O_NOFOLLOW: ELOOP, nothing created)
        target = self.base / "elsewhere.jsonl"
        link = self.base / "planted.jsonl"
        link.symlink_to(target)
        for append in (True, False):
            with self.subTest(append=append), self.assertRaises(OSError) as cm:
                safe_files.open_output(link, append=append)
            self.assertEqual(cm.exception.errno, errno.ELOOP)
        self.assertFalse(os.path.lexists(target))
        self.assertTrue(link.is_symlink())

    def test_every_open_never_waits(self):  # RED (D2): the exclusive flags lacked O_NONBLOCK
        for flags in (safe_files.APPEND_FLAGS, safe_files.TRUNCATE_FLAGS, safe_files.EXCLUSIVE_FLAGS):
            self.assertTrue(flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW)
            self.assertFalse(flags & os.O_TRUNC)


class SnapshotRefusalTextTests(Base):
    def setUp(self):
        super().setUp()
        self.rel = f"cam01/20261126/{EID}_snapshot.jpg"
        self.target = self.root / self.rel

    def test_the_refusal_names_the_snapshot_not_its_temporary_file(self):  # RED: '.<name>.<pid>.tmp'
        store = MediaStore(self.root, fsync=False)
        store.make_parent(self.target)
        texts = []
        for pid in PIDS:
            with mock.patch("os.getpid", return_value=pid), owned_by_another_user(".tmp"), \
                    self.assertRaises(safe_files.RefusedFileError) as cm:
                store.write_atomic(self.target, b"\xff\xd8 snapshot")
            exc = cm.exception
            self.assertEqual(exc.filename, str(self.target))
            self.assertEqual(exc.errno, errno.EPERM)
            # The reason holds neither a pid nor '.tmp', and the text is the number, the reason and
            # the final path as Python renders a file name (repr: a backslash of the test folder is
            # doubled there). A TMPDIR such as /var/tmp/qs.tmp, one with digits (second round, T7) or
            # one with a backslash (third round, U4) must not matter.
            for other in PIDS:
                self.assertNotIn(str(other), exc.strerror)
            self.assertNotIn(".tmp", exc.strerror)
            self.assertEqual(str(exc), f"[Errno {errno.EPERM}] {exc.strerror}: {str(self.target)!r}")
            texts.append(str(exc))
        self.assertEqual(texts[0], texts[1])
        self.assertIn("refused: owned by uid", texts[0])
        self.assertEqual(os.listdir(self.target.parent), [])

    def snapshot_failure(self, pid: int) -> tuple[str, str]:
        """A video-clock media worker whose snapshot temporary file is refused; (error, reason)."""
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), self.root, live=False)
        ch = FakeChannel(w, channel_id="cam01", keep_s=60)
        ch.segment(IPPP)
        w.start()
        try:
            ch.feed(ring_packets(IPPP))
            with mock.patch("os.getpid", return_value=pid), owned_by_another_user(".tmp"), \
                    self.assertLogs("qsentry.media.worker", "WARNING"):
                w.request(MediaRequest("s", MediaKind.SNAPSHOT, "cam01", 0, EID, 3.0, 38400, self.rel))
                results = wait_results(w, 1, timeout_s=15.0)
        finally:
            w.close()
        final = [r for r in results if r.state is not MediaState.GENERATING]
        self.assertEqual([r.state for r in final], [MediaState.FAILED])
        return final[0].error, final[0].detail.get("reason")

    def test_the_media_record_does_not_depend_on_the_process(self):  # RED: the pid was in the record
        first, second = (self.snapshot_failure(pid) for pid in PIDS)
        self.assertEqual(first, second)
        error, reason = first
        self.assertEqual(error, reason)
        # The whole text: the final path below '<media>' (the media root masked in any spelling,
        # third round, U4), so no pid, no '.tmp' and nothing of the test folder (T7).
        quoted = repr(str(self.target))  # Python's quotes for this file name (V6: a TMPDIR with an apostrophe)
        self.assertEqual(error, f"RefusedFileError: [Errno {errno.EPERM}] refused: owned by uid "
                                f"{os.geteuid() + 1}, not by this user: {quoted[0]}<media>/{self.rel}{quoted[-1]}")
        self.assertEqual(os.listdir(self.target.parent), [])  # no snapshot, no temporary file


if __name__ == "__main__":
    unittest.main()
