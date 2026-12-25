"""Links inside the media root and folder modes (P2R-18, review C017; P2R-40, review C075; design
16장: paths below the media root only, modes 0640/0750, files opened with O_NOFOLLOW). Each test
failed before the fix:

* a channel folder linked to another disk was written through (media of people landed outside the
  root) and the sweep skipped it silently, so those files were never deleted (R-S1, 30 days);
* a link planted at the index compaction's temporary name had its target overwritten and became
  the index; a linked index, lock or destruction log inside the root was written through;
* make_parent gave 0750 only to the last folder: the media root and the channel folder got 0755
  under umask 022.

``UnreadableAndRecordFolderTests`` (round-1 review R1-2, R1-3): an unreadable channel or day folder
is now reported (the start tree skipped it silently); its lost+found and legal-share tests guard
against the first fix, which counted those in ``errors`` on every sweep (the start tree did not).
"""

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_media_helpers import IPPP, FakeChannel, ring_packets, wait_results
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.media.config import MediaConfig
from qsentry.media.retention import DAY_NS, RetentionSweeper
from qsentry.media.storage import INDEX_NAME, LOCK_NAME, MediaIndex, MediaStore
from qsentry.media.worker import MediaWorker

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-000000000000"
LOG = "qsentry.media.retention"


def files_below(path: Path) -> list[str]:
    return sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file() or p.is_symlink())


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.root = self.base / "media"
        self.root.mkdir()
        self.outside = self.base / "disk2" / "cam01"
        self.outside.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()


class LinkedFolderWriteTests(Base):
    def setUp(self):
        super().setUp()
        (self.root / "cam01").symlink_to(self.outside)

    def test_atomic_write_through_a_linked_channel_folder_is_refused(self):
        store = MediaStore(self.root, fsync=False)
        with self.assertRaises((OSError, ValueError)):
            store.write_atomic(store.resolve(f"cam01/20261126/{EID}_snapshot.jpg"), b"\xff\xd8 person")
        self.assertEqual(files_below(self.outside), [])
        self.assertFalse((self.outside / "20261126").exists(), "a folder was created outside the media root")

    def test_existing_folder_behind_a_link_is_refused_too(self):
        (self.outside / "20261126").mkdir()  # make_parent used to return early here (is_dir follows links)
        store = MediaStore(self.root, fsync=False)
        with self.assertRaises((OSError, ValueError)):
            store.make_parent(store.resolve(f"cam01/20261126/{EID}_clip.mp4"))
        with self.assertRaises((OSError, ValueError)):
            store.write_atomic(store.resolve(f"cam01/20261126/{EID}_snapshot.jpg"), b"x")
        self.assertEqual(files_below(self.outside), [])

    def test_link_to_another_folder_inside_the_root_is_refused(self):
        # Holds, index entries and records name the path that was asked for; behind a link the
        # sweep would find the file under another name, so links are refused inside the root too.
        (self.root / "cam02_real").mkdir()
        (self.root / "cam02").symlink_to(self.root / "cam02_real")
        store = MediaStore(self.root, fsync=False)
        with self.assertRaises((OSError, ValueError)):
            store.write_atomic(store.resolve(f"cam02/20261126/{EID}_snapshot.jpg"), b"x")
        self.assertEqual(files_below(self.root / "cam02_real"), [])

    def test_linked_day_folder_and_dangling_link_are_refused(self):
        (self.root / "cam03").mkdir()
        (self.root / "cam03" / "20261126").symlink_to(self.outside)
        (self.root / "cam04").symlink_to(self.base / "not_mounted")
        store = MediaStore(self.root, fsync=False)
        for rel in (f"cam03/20261126/{EID}_snapshot.jpg", f"cam04/20261126/{EID}_snapshot.jpg"):
            with self.subTest(rel=rel), self.assertRaises((OSError, ValueError)):
                store.write_atomic(store.resolve(rel), b"x")
        self.assertEqual(files_below(self.outside), [])
        self.assertFalse((self.base / "not_mounted").exists())

    def test_plain_folders_still_work(self):
        store = MediaStore(self.root, fsync=True)
        target = store.resolve(f"cam05/20261126/{EID}_snapshot.jpg")
        store.write_atomic(target, b"jpeg")
        store.write_atomic(target, b"jpeg2")  # the folders exist now
        self.assertEqual(target.read_bytes(), b"jpeg2")
        store.make_parent(self.root / "top.jpg")  # a file directly in the root
        with self.assertRaises(ValueError):
            store.make_parent(self.base / "elsewhere" / "x.jpg")  # not below the root at all

    def test_media_root_reached_through_a_link_is_fine(self):
        real = self.base / "disk3" / "media"
        real.mkdir(parents=True)
        (self.base / "media_link").symlink_to(real)
        store = MediaStore(self.base / "media_link", fsync=False)
        store.write_atomic(store.resolve(f"cam01/20261126/{EID}_snapshot.jpg"), b"x")
        self.assertEqual(files_below(real), [f"cam01/20261126/{EID}_snapshot.jpg"])

    def test_worker_snapshot_and_clip_fail_and_write_nothing_outside(self):
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), self.root, live=True)
        ch = FakeChannel(w, channel_id="cam01")
        ch.segment(IPPP)
        w.start()
        try:
            ch.feed(ring_packets(IPPP))
            w.request(MediaRequest("s", MediaKind.SNAPSHOT, "cam01", 0, EID, 3.0, 38400,
                                   f"cam01/20261126/{EID}_snapshot.jpg"))
            w.request(MediaRequest("c", MediaKind.CLIP, "cam01", 0, EID, 3.0, 38400, f"cam01/20261126/{EID}_clip.mp4",
                                   pre_s=1.0, post_s=1.0))
            results = wait_results(w, 2)
        finally:
            w.close()
        states = {r.request_id: r.state for r in results}
        self.assertEqual(states, {"s": MediaState.FAILED, "c": MediaState.FAILED})
        self.assertEqual(files_below(self.outside), [])
        for r in results:
            self.assertNotIn(str(self.base), r.error or "")  # no absolute path in a result


class LinkedFolderSweepTests(Base):
    def test_linked_folder_is_reported_not_skipped_silently(self):
        (self.root / "cam01").symlink_to(self.outside)
        old = self.outside / "20261001" / f"{EID}_clip.mp4"
        old.parent.mkdir()
        old.write_bytes(b"person")
        os.utime(old, ns=(NOW - 91 * DAY_NS,) * 2)
        with self.assertLogs(LOG, "ERROR") as cm:
            report = RetentionSweeper(self.root).sweep(NOW)
        self.assertGreaterEqual(report.errors, 1)
        self.assertTrue(any("link" in line and "cam01" in line for line in cm.output), cm.output)
        self.assertTrue(old.exists())  # never followed


@unittest.skipIf(os.geteuid() == 0, "root can list any folder")
class UnreadableAndRecordFolderTests(Base):
    """Round-1 review R1-2 and R1-3: errors must mean that product media escape the sweep. A folder
    that cannot be read is an error when product media could lie in it; lost+found at the mount
    point of a media disk (root-owned, 0700) is not, nor is a link to the legal share."""

    def tearDown(self):
        for d in self.root.rglob("*"):
            if d.is_dir() and not d.is_symlink():
                os.chmod(d, 0o755)
        super().tearDown()

    def expired(self, rel):
        f = self.root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x")
        os.utime(f, ns=(NOW - 40 * DAY_NS,) * 2)
        return f

    def test_unreadable_channel_or_day_folder_is_reported(self):
        for rel, media in (("cam01", f"cam01/20261001/{EID}_clip.mp4"), ("cam02/20261001", f"cam02/20261001/{EID}_clip.mp4")):
            with self.subTest(folder=rel):
                f = self.expired(media)
                os.chmod(self.root / rel, 0)
                try:
                    with self.assertLogs(LOG, "ERROR") as cm:
                        report = RetentionSweeper(self.root).sweep(NOW)
                finally:
                    os.chmod(self.root / rel, 0o755)
                self.assertEqual(report.errors, 1)
                self.assertTrue(any("cannot be read" in line for line in cm.output), cm.output)
                self.assertTrue(f.exists())

    def test_unreadable_folder_with_index_entries_below_it_is_reported(self):
        odd = self.root / "exports+old"
        f = odd / f"{EID}_clip.mp4"
        odd.mkdir()
        f.write_bytes(b"x")
        MediaIndex(self.root).append({"path": f"exports+old/{EID}_clip.mp4", "created_ns": NOW - 40 * DAY_NS})
        os.chmod(odd, 0)
        with self.assertLogs(LOG, "ERROR") as cm:
            report = RetentionSweeper(self.root).sweep(NOW)
        self.assertEqual(report.errors, 1)  # the folder; the compaction keeps the entry it cannot check
        self.assertTrue(any("cannot be read" in line for line in cm.output), cm.output)
        os.chmod(odd, 0o755)
        self.assertIn(f"exports+old/{EID}_clip.mp4", MediaIndex(self.root).load())

    def test_lost_and_found_at_a_mount_point_is_not_an_error(self):
        f = self.expired(f"cam01/20261001/{EID}_clip.mp4")
        (self.root / "lost+found").mkdir()
        os.chmod(self.root / "lost+found", 0)
        for i in range(2):
            with self.assertNoLogs(LOG, "ERROR"):
                report = RetentionSweeper(self.root).sweep(NOW + i)
            self.assertEqual(report.errors, 0)
        self.assertFalse(f.exists())

    def test_link_to_the_legal_share_is_not_an_error(self):
        share = self.base / "legal_share"
        share.mkdir()
        (share / "hold.json").write_text(json.dumps({"event_ids": [EID]}))
        (self.root / "legal").symlink_to(share)
        logs = self.base / "audit"
        logs.mkdir()
        (self.root / "audit").symlink_to(logs)
        held = self.expired(f"cam01/20261001/{EID}_clip.mp4")
        free = self.expired("cam01/20261001/0190a1b2-0000-7000-8000-000000000001_clip.mp4")
        with self.assertNoLogs(LOG, "ERROR"):
            report = RetentionSweeper(self.root, legal_hold_file=self.root / "legal" / "hold.json",
                                      destruction_log=self.root / "audit" / "destruction.jsonl").sweep(NOW)
        self.assertEqual((report.held, report.deleted, report.errors, report.hold_error), (1, 1, 0, None))
        self.assertTrue(held.exists())
        self.assertFalse(free.exists())
        self.assertEqual(len((logs / "destruction.jsonl").read_text().splitlines()), 1)

    def test_other_linked_folders_are_still_reported(self):
        share = self.base / "legal_share"
        share.mkdir()
        (share / "hold.json").write_text("[]")
        (self.root / "legal").symlink_to(share)
        (self.root / "cam01").symlink_to(self.outside)
        with self.assertLogs(LOG, "ERROR") as cm:
            report = RetentionSweeper(self.root, legal_hold_file=self.root / "legal" / "hold.json").sweep(NOW)
        self.assertEqual(report.errors, 1)
        self.assertTrue(any("cam01" in line and "link" in line for line in cm.output), cm.output)


class IndexLinkTests(Base):
    def setUp(self):
        super().setUp()
        self.victim = self.base / "victim_events.jsonl"
        self.victim.write_text('{"kind":"alarm","event_id":"precious"}\n')
        self.index = MediaIndex(self.root)

    def test_link_at_the_compaction_temporary_name_leaves_its_target_unchanged(self):
        self.index.append({"path": "cam02/20261126/x_clip.mp4", "created_ns": 1})
        (self.root / "cam02/20261126").mkdir(parents=True)
        (self.root / "cam02/20261126/x_clip.mp4").write_bytes(b"clip")
        for name in (f"{INDEX_NAME}.{os.getpid()}.tmp", f"{INDEX_NAME}.tmp"):  # earlier and current name
            (self.root / name).symlink_to(self.victim)
        self.assertEqual(self.index.compact(), 1)
        self.assertEqual(self.victim.read_text(), '{"kind":"alarm","event_id":"precious"}\n')
        self.assertFalse((self.root / INDEX_NAME).is_symlink())
        self.index.append({"path": "cam03/a.jpg", "created_ns": 2})
        self.assertEqual(self.victim.read_text(), '{"kind":"alarm","event_id":"precious"}\n')
        self.assertEqual(set(self.index.load()), {"cam02/20261126/x_clip.mp4", "cam03/a.jpg"})

    def test_append_does_not_follow_a_linked_index(self):
        (self.root / INDEX_NAME).symlink_to(self.victim)
        with self.assertRaises(OSError):
            self.index.append({"path": "cam03/a.jpg", "created_ns": 2})
        self.assertEqual(self.victim.read_text(), '{"kind":"alarm","event_id":"precious"}\n')

    def test_linked_index_stops_the_sweep_with_a_report(self):
        f = self.root / "cam0/20261001" / f"{EID}_clip.mp4"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
        os.utime(f, ns=(NOW - 40 * DAY_NS,) * 2)
        (self.root / INDEX_NAME).symlink_to(self.victim)
        with self.assertLogs(LOG, "ERROR"):
            report = RetentionSweeper(self.root).sweep(NOW)
        self.assertIsNotNone(report.index_error)  # fail safe: nothing deleted without a readable index
        self.assertEqual(report.deleted, 0)
        self.assertTrue(f.exists())
        self.assertEqual(self.victim.read_text(), '{"kind":"alarm","event_id":"precious"}\n')

    def test_lock_does_not_follow_a_link(self):
        target = self.base / "created_by_the_lock"
        (self.root / LOCK_NAME).symlink_to(target)
        with self.assertRaises(OSError):
            self.index.append({"path": "cam03/a.jpg", "created_ns": 2})
        self.assertFalse(target.exists())


class DestructionLogLinkTests(Base):
    def make_expired(self):
        f = self.root / "cam0/20261001" / f"{EID}_clip.mp4"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x")
        os.utime(f, ns=(NOW - 40 * DAY_NS,) * 2)
        return f

    def test_linked_log_inside_the_root_is_not_written_through(self):
        victim = self.base / "victim.txt"
        victim.write_text("victim content\n")
        (self.root / "destruction_log.jsonl").symlink_to(victim)
        f = self.make_expired()
        with self.assertLogs(LOG, "ERROR") as cm:
            report = RetentionSweeper(self.root).sweep(NOW)
        self.assertFalse(f.exists())
        self.assertEqual(victim.read_text(), "victim content\n")
        self.assertIsNotNone(report.log_error)
        self.assertTrue(any("destruction record:" in line and EID in line for line in cm.output))

    def test_configured_log_outside_the_root_may_be_a_link(self):
        real = self.base / "logs" / "destruction.jsonl"
        real.parent.mkdir()
        link = self.base / "destruction_link.jsonl"
        link.symlink_to(real)
        self.make_expired()
        report = RetentionSweeper(self.root, destruction_log=link).sweep(NOW)
        self.assertEqual((report.deleted, report.log_error), (1, None))
        self.assertEqual(json.loads(real.read_text())["path"], f"cam0/20261001/{EID}_clip.mp4")


class FolderModeTests(unittest.TestCase):
    """P2R-40 (C075)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        self._tmp.cleanup()

    def mode(self, p: Path) -> int:
        return stat.S_IMODE(os.lstat(p).st_mode)

    def test_atomic_write_creates_every_media_folder_with_0750(self):
        root = self.base / "out" / "media"
        MediaStore(root, fsync=False).write_atomic(root / "cam01/20270104/x.jpg", b"x")
        for d in (root, root / "cam01", root / "cam01/20270104"):
            self.assertEqual(oct(self.mode(d)), oct(0o750), d.relative_to(self.base))
        self.assertEqual(oct(self.mode(root / "cam01/20270104/x.jpg")), oct(0o640))
        self.assertEqual(oct(self.mode(self.base / "out")), oct(0o755))  # above the media root: not media

    def test_clip_folders_after_the_index_made_the_root(self):
        root = self.base / "media"
        MediaIndex(root).append({"path": "cam02/20270104/x_clip.mp4", "created_ns": 1})
        MediaStore(root, fsync=True).make_parent(root / "cam02/20270104/x_clip.mp4")
        for d in (root, root / "cam02", root / "cam02/20270104"):
            self.assertEqual(oct(self.mode(d)), oct(0o750), d.relative_to(self.base))
        self.assertEqual(oct(self.mode(root / INDEX_NAME)), oct(0o640))

    def test_existing_folders_keep_their_mode(self):
        root = self.base / "media"
        (root / "cam01").mkdir(parents=True, mode=0o755)
        os.chmod(root / "cam01", 0o755)
        MediaStore(root, fsync=False).write_atomic(root / "cam01/20270104/x.jpg", b"x")
        self.assertEqual(oct(self.mode(root / "cam01")), oct(0o755))
        self.assertEqual(oct(self.mode(root / "cam01/20270104")), oct(0o750))


if __name__ == "__main__":
    unittest.main()
