"""Adversarial tests of media durability (MUST-06 AC3, AC5). Defect found in review: with
``fsync`` on, a snapshot was renamed into place and reported COMPLETE (with its sha256) without the
folder being fsynced, and new day folders were never made durable either, so a power loss right
after the report could lose the file under its final name; the same for a finished clip.
"""

import errno
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import IPPP, FakeChannel, demux, ring_packets, wait_results
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.media import storage as storage_mod
from qsentry.media.clip import ClipWriter
from qsentry.media.config import MediaConfig
from qsentry.media.storage import MediaStore
from qsentry.media.worker import MediaWorker


class FsyncRecorder:
    """Records every fsync: (path of the fd, is a folder, names in it at that moment)."""

    def __init__(self):
        self.calls = []
        self._fsync = os.fsync

    def __call__(self, fd):
        path = os.readlink(f"/proc/self/fd/{fd}")
        is_dir = stat.S_ISDIR(os.fstat(fd).st_mode)
        self.calls.append((path, is_dir, sorted(os.listdir(path)) if is_dir else None))
        return self._fsync(fd)

    def dirs(self):
        return [(p, names) for p, is_dir, names in self.calls if is_dir]


class DurabilityTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve() / "media"

    def tearDown(self):
        self._tmp.cleanup()

    def test_atomic_write_fsyncs_the_folder_after_the_rename(self):
        store = MediaStore(self.root, fsync=True)
        rec = FsyncRecorder()
        target = self.root / "cam0/20261126/ev_snapshot.jpg"
        with mock.patch.object(os, "fsync", rec):
            store.write_atomic(target, b"jpeg")
        self.assertEqual(target.read_bytes(), b"jpeg")
        dirs = dict(rec.dirs())
        # the file's folder after the rename (the final name is in it, the temporary one is gone)
        self.assertIn(str(target.parent), dirs)
        self.assertEqual(dirs[str(target.parent)], ["ev_snapshot.jpg"])
        # the new folders' entries: media root's parent, the root, cam0
        for d in (self.root.parent, self.root, self.root / "cam0"):
            self.assertIn(str(d), dirs, f"new folder entry in {d} not made durable")

    def test_no_folder_fsync_when_fsync_is_off(self):
        store = MediaStore(self.root, fsync=False)
        rec = FsyncRecorder()
        with mock.patch.object(os, "fsync", rec):
            store.write_atomic(self.root / "cam0/a.jpg", b"x")
        self.assertEqual(rec.calls, [])

    def test_folder_fsync_failure_leaves_no_file(self):
        store = MediaStore(self.root, fsync=True)
        target = self.root / "cam0/a.jpg"
        store.make_parent(target)

        def failing(path):
            raise OSError(errno.EIO, "Input/output error")

        with mock.patch.object(storage_mod, "fsync_dir", failing):
            with self.assertRaises(OSError):
                store.write_atomic(target, b"x")
        self.assertEqual(list(target.parent.iterdir()), [])

    def test_finished_clip_folder_is_fsynced(self):
        params, _ = demux(IPPP)
        packets = ring_packets(IPPP)[:60]
        path = self.root / "cam0/clip.mp4"
        path.parent.mkdir(parents=True)
        rec = FsyncRecorder()
        w = ClipWriter(path, params, step_ticks=512, fsync=True)
        for p in packets:
            w.write(p)
        with mock.patch.object(os, "fsync", rec):
            w.finish()
        self.assertEqual(rec.calls[0][:2], (str(path), False))  # the file first
        self.assertIn((str(path.parent), ["clip.mp4"]), rec.dirs())  # then its folder

    def test_worker_snapshot_fails_cleanly_when_the_folder_cannot_be_synced(self):
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=True), self.root, live=True)
        ch = FakeChannel(w)
        ch.segment(IPPP)
        w.start()
        try:
            ch.feed(ring_packets(IPPP))

            def failing(path):
                raise OSError(errno.EIO, "Input/output error")

            with mock.patch.object(storage_mod, "fsync_dir", failing):
                w.request(MediaRequest("s", MediaKind.SNAPSHOT, "cam0", 0, "ev", 3.0, 38400, "cam0/d/ev_snapshot.jpg"))
                results = wait_results(w, 1)
        finally:
            w.close()
        self.assertEqual([r.state for r in results], [MediaState.FAILED])
        self.assertIn("Input/output error", results[0].error)
        self.assertFalse(any(p.is_file() for p in (self.root / "cam0").rglob("*")))


if __name__ == "__main__":
    unittest.main()
