"""Media files opened by the rule of P2D-10 (dev batch 1, item B1; P2D follow-up N6).

The product's other output files (results, events, status) open through ``common.safe_files``:
never through a link (O_NOFOLLOW), never waiting on a FIFO (O_NONBLOCK), then ``fstat``: a regular
file of this user with a single name, or it is refused, and nothing is truncated before these checks.
Media files did not follow the rule; each test marked RED failed on the tree before the fix:

* a clip opened with O_TRUNC: a planted hard link lost its content and was written through, another
  user's file was written through, a FIFO blocked the media thread (without a reader) or received
  the clip (with one);
* the snapshot's temporary file (O_TRUNC, then a rename): a hard link at the temporary name lost its
  content and became the snapshot, a FIFO there blocked the media thread, a link there failed the
  snapshot;
* the media index and its lock were written through a hard link, another user's file or a FIFO;
  reading an index that is a FIFO blocked the retention sweep and the index compaction (which holds
  the lock every media worker's index append waits for);
* the destruction log inside the media root was appended through a hard link, another user's file
  or a FIFO (the records were lost into the pipe).

The pins (not marked) hold behaviour that must not change: regular files of this user keep working
as before (a clip path or a temporary name that exists is truncated or replaced, appends keep the
content), new files are 0640, a destruction log that an operator put outside the media root may
still be a link, belong to another user (an audit file) or have more names, and a log the product
may write but not read is still appended to.
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_media_helpers import IPPP, FakeChannel, demux, ring_packets, wait_results
from qsentry.common import safe_files
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.media import storage
from qsentry.media.clip import ClipWriter
from qsentry.media.config import MediaConfig
from qsentry.media.retention import DAY_NS, RetentionSweeper
from qsentry.media.storage import COMPACT_TMP_NAME, INDEX_NAME, LOCK_NAME, MediaIndex, MediaStore
from qsentry.media.worker import MediaWorker

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-00000000b001"
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'
VICTIM = b"precious bytes of another file\n"
LOG = "qsentry.media.retention"


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def run_bounded(fn, *, timeout_s: float, fifo: Path | None = None, release_as: str = "reader"):
    """Run ``fn`` on a thread; (hung, {"result"|"error": ...}). A thread still blocked after
    ``timeout_s`` is released through the FIFO (a reader for a blocked writer, a writer for a blocked
    reader; closed right away, so the released side fails or reads EOF) and joined again."""
    out: dict = {}

    def target():
        try:
            out["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 - reported to the test
            out["error"] = exc

    th = threading.Thread(target=target, daemon=True)
    th.start()
    th.join(timeout_s)
    hung = th.is_alive()
    if hung and fifo is not None:  # pragma: no cover - only on a tree that blocks
        flags = os.O_RDONLY if release_as == "reader" else os.O_WRONLY
        try:
            fd = os.open(fifo, flags | os.O_NONBLOCK)
            os.close(fd)
        except OSError:
            pass
        th.join(15.0)
    return hung, out


@contextlib.contextmanager
def owned_by_another_user(suffix: str):
    """``os.fstat`` reports another owner for descriptors whose path ends with ``suffix`` (a file of
    another user without root rights; every other descriptor is reported as it is)."""
    real_fstat = os.fstat
    other = os.geteuid() + 1

    def fstat(fd):
        st = real_fstat(fd)
        try:
            path = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            return st
        if not path.endswith(suffix):
            return st
        cls, (seq, extra) = st.__reduce__()
        seq = list(seq)
        seq[4] = other  # st_uid
        return cls(seq, extra)

    with mock.patch("os.fstat", fstat):
        yield


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.root = self.base / "media"
        self.root.mkdir()
        (self.root / "legal_hold.json").write_bytes(EMPTY_HOLD)  # an existing root: the operator made it
        self.victim = self.base / "victim.bin"  # outside the media root, same file system
        self.victim.write_bytes(VICTIM)
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        self._tmp.cleanup()

    def assert_victim_untouched(self):
        self.assertEqual(self.victim.read_bytes(), VICTIM, "a planted entry was written through")


# ---------------------------------------------------------------------------------------- clips
class ClipOpenTests(Base):
    def setUp(self):
        super().setUp()
        self.params, _ = demux(IPPP)
        self.packets = ring_packets(IPPP)[:60]
        self.path = self.root / "cam01" / "20261126" / f"{EID}_clip.mp4"
        self.path.parent.mkdir(parents=True)

    def writer(self):
        return ClipWriter(self.path, self.params, step_ticks=512, fsync=False)

    def write_clip(self):
        w = self.writer()
        for p in self.packets:
            w.write(p)
        return w.finish()

    def test_fifo_without_a_reader_never_blocks(self):  # RED: the open waited for a reader forever
        os.mkfifo(self.path)
        hung, out = run_bounded(self.writer, timeout_s=5.0, fifo=self.path)
        if "result" in out:  # pragma: no cover - the tree before the fix
            out["result"].abort()
        self.assertFalse(hung, "the clip writer blocked on a FIFO at the clip path")
        self.assertIsInstance(out.get("error"), OSError)
        self.assertTrue(stat.S_ISFIFO(os.lstat(self.path).st_mode), "the planted entry was removed")

    def test_fifo_with_a_reader_gets_no_clip(self):  # RED: the clip went into the pipe
        os.mkfifo(self.path)
        rfd = os.open(self.path, os.O_RDONLY | os.O_NONBLOCK)
        try:
            hung, out = run_bounded(self.writer, timeout_s=5.0)
            if "result" in out:  # pragma: no cover - the tree before the fix
                out["result"].abort()
            self.assertFalse(hung)
            self.assertIsInstance(out.get("error"), safe_files.RefusedFileError)
            self.assertIn("not a regular file", str(out["error"]))
        finally:
            os.close(rfd)
        self.assertTrue(stat.S_ISFIFO(os.lstat(self.path).st_mode))

    def test_hard_link_is_refused_and_keeps_its_content(self):  # RED: truncated, then written through
        os.link(self.victim, self.path)
        with self.assertRaises(safe_files.RefusedFileError) as ctx:
            self.write_clip()
        self.assertIn("hard link", str(ctx.exception))
        self.assert_victim_untouched()
        self.assertEqual(os.lstat(self.path).st_nlink, 2)  # the planted name is left as it was

    def test_another_users_file_is_refused_and_keeps_its_content(self):  # RED: truncated, written through
        self.path.write_bytes(VICTIM)
        with owned_by_another_user(self.path.name), self.assertRaises(safe_files.RefusedFileError) as ctx:
            self.writer()
        self.assertIn("owned by uid", str(ctx.exception))
        self.assertEqual(self.path.read_bytes(), VICTIM)

    def test_a_link_is_never_followed(self):  # pin (O_NOFOLLOW before and after)
        target = self.base / "elsewhere.mp4"
        self.path.symlink_to(target)
        with self.assertRaises(OSError):
            self.writer()
        self.assertFalse(os.path.lexists(target))

    def test_an_existing_clip_of_this_user_is_truncated_and_rewritten(self):  # pin
        self.path.write_bytes(b"x" * 5_000_000)  # longer than the clip: no stale tail may remain
        os.chmod(self.path, 0o600)
        size, sha = self.write_clip()
        data = self.path.read_bytes()
        self.assertEqual(len(data), size)
        self.assertNotIn(b"xxxxxxxx", data)
        self.assertEqual(mode(self.path), 0o600)  # an existing file keeps its mode

    def test_a_new_clip_is_0640(self):  # pin
        self.write_clip()
        self.assertEqual(mode(self.path), 0o640)
        self.assertEqual(os.lstat(self.path).st_nlink, 1)


class WorkerClipRefusalTests(Base):
    """A refused clip ends FAILED like any write error (counted, warned at most once a minute), the
    planted entry stays as it was, and the worker goes on (a snapshot after it completes)."""

    def run_worker(self, plant):
        rel_clip = f"cam01/20261126/{EID}_clip.mp4"
        clip_path = self.root / rel_clip
        clip_path.parent.mkdir(parents=True)
        plant(clip_path)
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), self.root, live=True)
        ch = FakeChannel(w, channel_id="cam01")
        ch.segment(IPPP)
        w.start()
        released = False
        try:
            ch.feed(ring_packets(IPPP))
            with self.assertLogs("qsentry.media.worker", "WARNING") as cm:
                w.request(MediaRequest("c", MediaKind.CLIP, "cam01", 0, EID, 3.0, 38400, rel_clip,
                                       pre_s=1.0, post_s=1.0))
                first = wait_results(w, 1, timeout_s=8.0)
                if not first and stat.S_ISFIFO(os.lstat(clip_path).st_mode):  # pragma: no cover - before the fix
                    released = True
                    fd = os.open(clip_path, os.O_RDONLY | os.O_NONBLOCK)  # unblock the media thread
                    os.close(fd)
                    first = wait_results(w, 1, timeout_s=15.0)
                w.request(MediaRequest("s", MediaKind.SNAPSHOT, "cam01", 0, EID, 3.0, 38400,
                                       f"cam01/20261126/{EID}_snapshot.jpg"))
                results = wait_results(w, 2, timeout_s=15.0, results=first)
        finally:
            w.close()
        return clip_path, released, {r.request_id: r for r in results if r.state is not MediaState.GENERATING}, \
            w.stats(), cm.output

    def check(self, released, final, stats, logs, reason):
        self.assertFalse(released, "the media thread blocked on the clip path")
        self.assertEqual(final["c"].state, MediaState.FAILED, final["c"])
        self.assertIn(reason, final["c"].error)
        self.assertNotIn(str(self.base), final["c"].error)  # no absolute path in a result
        self.assertEqual(final["s"].state, MediaState.COMPLETE)  # the worker went on
        self.assertEqual((stats["clips_failed"], stats["clips_complete"], stats["snapshots_complete"]), (1, 0, 1))
        self.assertTrue(any("clip c failed" in line for line in logs), logs)

    def test_hard_link_at_the_clip_path(self):  # RED: the clip was written through the link (COMPLETE)
        clip_path, released, final, stats, logs = self.run_worker(lambda p: os.link(self.victim, p))
        self.check(released, final, stats, logs, "refused: a file with 2 names")
        self.assert_victim_untouched()
        self.assertEqual(os.lstat(clip_path).st_nlink, 2)

    def test_fifo_at_the_clip_path(self):  # RED: the media thread blocked in the open
        clip_path, released, final, stats, logs = self.run_worker(os.mkfifo)
        self.check(released, final, stats, logs, "No such device or address")  # ENXIO: no reader
        self.assertTrue(stat.S_ISFIFO(os.lstat(clip_path).st_mode))


# ------------------------------------------------------------------------- snapshot temporary file
class SnapshotTemporaryFileTests(Base):
    def setUp(self):
        super().setUp()
        self.store = MediaStore(self.root, fsync=False)
        self.target = self.root / "cam01" / "20261126" / f"{EID}_snapshot.jpg"
        self.store.make_parent(self.target)
        self.tmp = self.target.with_name(f".{self.target.name}.{os.getpid()}.tmp")

    def write(self):
        self.store.write_atomic(self.target, b"\xff\xd8 new snapshot")

    def assert_written(self):
        self.assertEqual(self.target.read_bytes(), b"\xff\xd8 new snapshot")
        self.assertEqual(os.lstat(self.target).st_nlink, 1)
        self.assertFalse(os.path.lexists(self.tmp))

    def test_fifo_at_the_temporary_name_never_blocks(self):  # RED: the open waited for a reader forever
        os.mkfifo(self.tmp)
        hung, out = run_bounded(self.write, timeout_s=5.0, fifo=self.tmp)
        self.assertFalse(hung, "write_atomic blocked on a FIFO at its temporary name")
        self.assertNotIn("error", out)
        self.assert_written()

    def test_hard_link_at_the_temporary_name_keeps_its_content(self):  # RED: the victim became the snapshot
        os.link(self.victim, self.tmp)
        self.write()
        self.assert_written()
        self.assert_victim_untouched()
        self.assertEqual(os.lstat(self.victim).st_nlink, 1)

    def test_link_at_the_temporary_name_is_removed_not_followed(self):  # RED: ELOOP failed the snapshot
        target = self.base / "elsewhere.jpg"
        self.tmp.symlink_to(target)
        self.write()
        self.assert_written()
        self.assertFalse(os.path.lexists(target))

    def test_a_stale_temporary_file_is_replaced(self):  # RED: its mode (0644 here) became the snapshot's
        self.tmp.write_bytes(b"left by a crashed writer of the same pid" * 100)
        self.write()
        self.assert_written()
        self.assertEqual(mode(self.target), 0o640)

    def test_existing_snapshot_is_replaced(self):  # pin
        self.target.write_bytes(b"old")
        self.write()
        self.assert_written()


# ------------------------------------------------------------------------------- index and lock
class IndexAndLockTests(Base):
    def setUp(self):
        super().setUp()
        self.index = MediaIndex(self.root)
        self.entry = {"path": f"cam01/20261126/{EID}_clip.mp4", "created_ns": 1}

    def test_hard_link_at_the_index_is_refused(self):  # RED: the entry was appended to the victim
        os.link(self.victim, self.root / INDEX_NAME)
        with self.assertRaises(safe_files.RefusedFileError):
            self.index.append(self.entry)
        self.assert_victim_untouched()

    def test_fifo_at_the_index_is_refused(self):  # RED: the entry went into the pipe
        os.mkfifo(self.root / INDEX_NAME)
        hung, out = run_bounded(lambda: self.index.append(self.entry), timeout_s=5.0)
        self.assertFalse(hung)
        self.assertIsInstance(out.get("error"), safe_files.RefusedFileError)

    def test_another_users_index_is_refused(self):  # RED: appended to it
        (self.root / INDEX_NAME).write_bytes(VICTIM)
        with owned_by_another_user(INDEX_NAME), self.assertRaises(safe_files.RefusedFileError):
            self.index.append(self.entry)
        self.assertEqual((self.root / INDEX_NAME).read_bytes(), VICTIM)

    def test_hard_link_at_the_lock_is_refused(self):  # RED: the victim was locked and the entry written
        os.link(self.victim, self.root / LOCK_NAME)
        with self.assertRaises(safe_files.RefusedFileError):
            self.index.append(self.entry)
        self.assertFalse(os.path.lexists(self.root / INDEX_NAME))
        self.assert_victim_untouched()

    def test_fifo_at_the_lock_is_refused(self):  # RED: a FIFO served as the lock
        os.mkfifo(self.root / LOCK_NAME)
        hung, out = run_bounded(lambda: self.index.append(self.entry), timeout_s=5.0)
        self.assertFalse(hung)
        self.assertIsInstance(out.get("error"), safe_files.RefusedFileError)
        self.assertFalse(os.path.lexists(self.root / INDEX_NAME))

    def test_another_users_lock_is_refused(self):  # RED: locked another user's file (they could hold it)
        (self.root / LOCK_NAME).write_bytes(b"")
        with owned_by_another_user(LOCK_NAME), self.assertRaises(safe_files.RefusedFileError):
            self.index.append(self.entry)
        self.assertFalse(os.path.lexists(self.root / INDEX_NAME))

    def test_worker_index_refusal_is_a_warning(self):  # RED: appended through; now a warning, the media stays
        os.link(self.victim, self.root / INDEX_NAME)
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), self.root, live=True)
        ch = FakeChannel(w, channel_id="cam01")
        ch.segment(IPPP)
        w.start()
        try:
            ch.feed(ring_packets(IPPP))
            with self.assertLogs("qsentry.media.worker", "WARNING") as cm:
                w.request(MediaRequest("s", MediaKind.SNAPSHOT, "cam01", 0, EID, 3.0, 38400,
                                       f"cam01/20261126/{EID}_snapshot.jpg"))
                results = wait_results(w, 1)
        finally:
            w.close()
        self.assertEqual([r.state for r in results], [MediaState.COMPLETE])
        self.assertTrue(any("media index append failed" in line for line in cm.output), cm.output)
        self.assert_victim_untouched()

    def test_index_that_is_a_fifo_never_blocks_the_sweep(self):  # RED: the sweep waited for a writer
        os.mkfifo(self.root / INDEX_NAME)
        clip = self.root / "cam01/20261001" / f"{EID}_clip.mp4"
        clip.parent.mkdir(parents=True)
        clip.write_bytes(b"x")
        os.utime(clip, ns=(NOW - 40 * DAY_NS,) * 2)
        with self.assertLogs(LOG, "ERROR"):
            hung, out = run_bounded(lambda: RetentionSweeper(self.root, legal_hold_file=self.root / "legal_hold.json")
                                    .sweep(NOW), timeout_s=5.0, fifo=self.root / INDEX_NAME, release_as="writer")
        self.assertFalse(hung, "the retention sweep blocked on a FIFO at the index path")
        report = out["result"]
        self.assertIn("not a regular file", report.index_error)
        self.assertEqual((report.deleted, report.errors), (0, 1))  # fail safe: nothing deleted
        self.assertTrue(clip.exists())

    def test_index_that_is_a_fifo_never_blocks_the_compaction(self):  # RED: blocked holding the lock
        os.mkfifo(self.root / INDEX_NAME)
        hung, out = run_bounded(self.index.compact, timeout_s=5.0, fifo=self.root / INDEX_NAME,
                                release_as="writer")
        self.assertFalse(hung, "the index compaction blocked on a FIFO (holding the lock)")
        self.assertIsInstance(out.get("error"), OSError)
        self.assertTrue(stat.S_ISFIFO(os.lstat(self.root / INDEX_NAME).st_mode))

    def test_fifo_at_the_compaction_temporary_name(self):  # pin: removed first, then created anew
        self.index.append(self.entry)
        (self.root / "cam01/20261126").mkdir(parents=True)
        (self.root / self.entry["path"]).write_bytes(b"clip")
        os.mkfifo(self.root / COMPACT_TMP_NAME)
        hung, out = run_bounded(self.index.compact, timeout_s=5.0, fifo=self.root / COMPACT_TMP_NAME)
        self.assertFalse(hung)
        self.assertEqual(out.get("result"), 1)
        self.assertFalse(os.path.lexists(self.root / COMPACT_TMP_NAME))

    def test_regular_index_and_lock_keep_working(self):  # pin
        self.index.append(self.entry)
        self.index.append({**self.entry, "path": "cam02/20261126/y_clip.mp4"})
        self.assertEqual(set(self.index.load()), {self.entry["path"], "cam02/20261126/y_clip.mp4"})
        for name in (INDEX_NAME, LOCK_NAME):
            self.assertEqual(mode(self.root / name), 0o640, name)
            self.assertEqual(os.lstat(self.root / name).st_nlink, 1)


# ---------------------------------------------------------------------------- destruction log
class DestructionLogTests(Base):
    def setUp(self):
        super().setUp()
        self.clip = self.root / "cam01/20261001" / f"{EID}_clip.mp4"
        self.clip.parent.mkdir(parents=True)
        self.clip.write_bytes(b"old evidence")
        os.utime(self.clip, ns=(NOW - 40 * DAY_NS,) * 2)

    def sweep(self, log_path: Path, timeout_s: float = 10.0):
        sweeper = RetentionSweeper(self.root, legal_hold_file=self.root / "legal_hold.json", destruction_log=log_path)
        hung, out = run_bounded(lambda: sweeper.sweep(NOW), timeout_s=timeout_s, fifo=log_path)
        self.assertFalse(hung, "the sweep blocked on the destruction log")
        self.assertNotIn("error", out)
        return out["result"]

    def assert_records_in_the_error_log(self, report, logs):
        self.assertEqual(report.deleted, 1)
        self.assertFalse(self.clip.exists())
        self.assertIn("refused", report.log_error or "")
        rec = [line for line in logs if "destruction record:" in line]
        self.assertEqual(len(rec), 1, logs)
        self.assertIn(EID, rec[0])

    def test_hard_link_inside_the_root_is_refused(self):  # RED: the records were appended to the victim
        log_path = self.root / "destruction_log.jsonl"
        os.link(self.victim, log_path)
        with self.assertLogs(LOG, "ERROR") as cm:
            report = self.sweep(log_path)
        self.assert_records_in_the_error_log(report, cm.output)
        self.assert_victim_untouched()

    def test_fifo_inside_the_root_is_refused(self):  # RED: the records went into the pipe
        log_path = self.root / "destruction_log.jsonl"
        os.mkfifo(log_path)
        with self.assertLogs(LOG, "ERROR") as cm:
            report = self.sweep(log_path)
        self.assert_records_in_the_error_log(report, cm.output)
        self.assertTrue(stat.S_ISFIFO(os.lstat(log_path).st_mode))

    def test_another_users_log_inside_the_root_is_refused(self):  # RED: appended to it
        log_path = self.root / "destruction_log.jsonl"
        log_path.write_bytes(VICTIM)
        with owned_by_another_user("destruction_log.jsonl"), self.assertLogs(LOG, "ERROR") as cm:
            report = self.sweep(log_path)
        self.assert_records_in_the_error_log(report, cm.output)
        self.assertEqual(log_path.read_bytes(), VICTIM)

    def test_fifo_outside_the_root_is_refused(self):  # RED: the records went into the pipe
        log_path = self.base / "audit" / "destruction.jsonl"
        log_path.parent.mkdir()
        os.mkfifo(log_path)
        with self.assertLogs(LOG, "ERROR") as cm:
            report = self.sweep(log_path)
        self.assert_records_in_the_error_log(report, cm.output)

    def test_a_new_log_inside_the_root_is_0640(self):  # pin
        report = self.sweep(self.root / "destruction_log.jsonl")
        self.assertEqual((report.deleted, report.log_error), (1, None))
        self.assertEqual(mode(self.root / "destruction_log.jsonl"), 0o640)
        self.assertEqual(json.loads((self.root / "destruction_log.jsonl").read_text())["path"],
                         f"cam01/20261001/{EID}_clip.mp4")

    def test_operator_log_outside_the_root_keeps_its_freedoms(self):  # pin
        # Outside the media root the operator chose the path: a hard link (or a link, pinned in
        # test_media_p2fix_store_links) and another owner (an audit file, e.g. root:qsentry 0620)
        # are still appended to.
        audit = self.base / "audit"
        audit.mkdir()
        log_path = audit / "destruction.jsonl"
        log_path.write_bytes(b'{"path":"earlier"}\n')
        os.link(log_path, audit / "second_name.jsonl")
        with owned_by_another_user("destruction.jsonl"):
            report = self.sweep(log_path)
        self.assertEqual((report.deleted, report.log_error, report.errors), (1, None, 0))
        self.assertEqual([json.loads(x)["path"] for x in log_path.read_text().splitlines()],
                         ["earlier", f"cam01/20261001/{EID}_clip.mp4"])

    @unittest.skipIf(os.geteuid() == 0, "root can read any file")
    def test_write_only_log_inside_the_root_still_gets_the_records(self):  # pin
        log_path = self.root / "destruction_log.jsonl"
        log_path.write_bytes(b'{"path":"earlier"}\n')
        os.chmod(log_path, 0o200)
        try:
            with self.assertNoLogs(LOG, "ERROR"):
                report = self.sweep(log_path)
        finally:
            os.chmod(log_path, 0o600)
        self.assertEqual((report.deleted, report.log_error, report.errors), (1, None, 0))
        self.assertEqual(len(log_path.read_text().splitlines()), 2)


# ---------------------------------------------------------------------------------- hold file
def create_hold_file(root: Path, fsync: bool) -> None:
    """``storage._create_hold_file`` in the descriptor of ``root`` (the root folder a call made)."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        storage._create_hold_file(root, fsync, fd)
    finally:
        os.close(fd)


class HoldFileCreationTests(Base):
    def test_fifo_at_the_hold_path_is_kept_without_blocking(self):  # pin (O_EXCL before and after)
        (self.root / "legal_hold.json").unlink()
        os.mkfifo(self.root / "legal_hold.json")
        hung, out = run_bounded(lambda: create_hold_file(self.root, False), timeout_s=5.0,
                                fifo=self.root / "legal_hold.json")
        self.assertFalse(hung)
        self.assertNotIn("error", out)
        self.assertTrue(stat.S_ISFIFO(os.lstat(self.root / "legal_hold.json").st_mode))

    def test_a_new_hold_file_is_checked_and_0640(self):  # pin
        (self.root / "legal_hold.json").unlink()
        create_hold_file(self.root, True)
        self.assertEqual((self.root / "legal_hold.json").read_bytes(), EMPTY_HOLD)
        self.assertEqual(mode(self.root / "legal_hold.json"), 0o640)


if __name__ == "__main__":
    unittest.main()
