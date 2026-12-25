"""Lock files of the shared-memory transport never follow a planted link (P2R-17, C068).

The consumer's ``<socket>.lock``, every worker's ``qs_<instance>_w<N>.lock`` and the sweeps open
lock files in the run directory, which design 12장 allows to be group-shared. A symbolic link or
a hard link planted there must make the consumer and the producer refuse to start, and leave the
link's target exactly as it was (the old code truncated it, wrote its pid into it and made it
0660). A dangling link must not make anyone create its target.

The checks must not break the ordinary hand-over of a lock file (review R1-5): a holder unlinks
its file and then unlocks it, so a process that opened the name just before the unlink holds a
file without a name (no links). That is not a planted file: it opens the name again.

The consumer's socket gets its mode the same way (review round 1, R1-5): a name swapped for a
link between ``bind`` and the mode change is refused and its target keeps its mode.
"""

import logging
import os
import stat
import unittest
from multiprocessing import shared_memory
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (sys.path, environment)
from qsentry.transport import shm as shm_mod
from qsentry.transport.shm import SHM_DIR, ShmTransportError, segment_name, sweep_locks, sweep_segments
from tests.unit.test_shm import ShmCase

VICTIM_TEXT = b'{"event": "precious evidence"}\n'


class UnlinkAfterOpen:
    """Stands in for the ``os`` module inside ``qsentry.transport.shm`` (no other module sees
    it): the first ``open`` of ``path`` is followed at once by an unlink of that name, as when the
    lock's holder runs ``_drop_lock`` between our open and our fstat. Everything else is ``os``."""

    def __init__(self, path) -> None:
        self.path = os.fspath(path)
        self.unlinked = 0

    def __getattr__(self, name):
        return getattr(os, name)

    def open(self, path, flags, mode=0o777, *args, **kwargs):
        fd = os.open(path, flags, mode, *args, **kwargs)
        if os.fspath(path) == self.path and not self.unlinked:
            self.unlinked += 1
            os.unlink(path)
        return fd


class PlantedLockTests(ShmCase):
    def plant(self, name: str, how: str = "symlink") -> tuple[str, str]:
        """A 0600 victim file and, at ``name`` in the run directory, a link to it."""
        victim = os.path.join(self.tmp.name, "victim.jsonl")
        with open(victim, "wb") as fh:
            fh.write(VICTIM_TEXT)
        os.chmod(victim, 0o600)
        link = os.path.join(self.tmp.name, name)
        if how == "symlink":
            os.symlink(victim, link)
        else:
            os.link(victim, link)
        self.own_files.update({"victim.jsonl", name})
        return victim, link

    def assertUntouched(self, victim: str) -> None:
        with open(victim, "rb") as fh:
            self.assertEqual(fh.read(), VICTIM_TEXT)
        self.assertEqual(stat.S_IMODE(os.stat(victim).st_mode), 0o600)

    def test_consumer_refuses_a_symlinked_lock_file(self):
        victim, link = self.plant("infer.sock.lock")
        with self.assertRaises(ShmTransportError) as cm:
            self.consumer()
        self.assertIn("symbolic link", str(cm.exception))
        self.assertUntouched(victim)
        self.assertTrue(os.path.islink(link))
        self.assertFalse(os.path.exists(self.sock))  # it never listened

    def test_consumer_refuses_a_hard_linked_lock_file(self):
        victim, _ = self.plant("infer.sock.lock", how="hardlink")
        with self.assertRaises(ShmTransportError) as cm:
            self.consumer()
        self.assertIn("single name", str(cm.exception))
        self.assertUntouched(victim)

    def test_producer_refuses_a_symlinked_worker_lock(self):
        self.consumer()
        victim, link = self.plant(f"qs_{self.instance}_w0.lock")
        with self.assertRaises(ShmTransportError):
            self.producer(worker=0)
        self.assertUntouched(victim)
        self.assertTrue(os.path.islink(link))
        self.assertEqual([n for n in os.listdir(SHM_DIR) if n.startswith(f"qs_{self.instance}_")], [])

    def test_a_dangling_link_creates_nothing(self):
        target = os.path.join(self.tmp.name, "created_through_the_link")
        for name in ("infer.sock.lock", f"qs_{self.instance}_w1.lock", f"qs_{self.instance}_w2.lock"):
            os.symlink(target, os.path.join(self.tmp.name, name))
            self.own_files.add(name)
        with self.assertRaises(ShmTransportError):
            self.consumer()
        with self.assertRaises(ShmTransportError):
            self.producer(worker=1)
        self.assertEqual(sweep_locks(self.instance, self.tmp.name), [])
        # A stale segment of worker 2 makes sweep_segments check that worker's lock: it cannot, so
        # it leaves the segment alone (logged) and creates nothing.
        name = segment_name(self.instance, 2, 1)
        seg = shared_memory.SharedMemory(name=name, create=True, size=4096, track=False)
        try:
            self.assertEqual(sweep_segments(self.instance, self.tmp.name), [])
            self.assertTrue((SHM_DIR / name).exists())
        finally:
            seg.close()
            seg.unlink()
        self.assertFalse(os.path.lexists(target))
        for name in ("infer.sock.lock", f"qs_{self.instance}_w1.lock", f"qs_{self.instance}_w2.lock"):
            self.assertTrue(os.path.islink(os.path.join(self.tmp.name, name)))

    def test_plain_stale_lock_files_still_work(self):
        # What a consumer or producer killed with SIGKILL leaves: a regular file with its pid.
        for name in ("infer.sock.lock", f"qs_{self.instance}_w0.lock"):
            with open(os.path.join(self.tmp.name, name), "w") as fh:
                fh.write("123\n")
        c = self.consumer()
        p = self.producer(worker=0)
        self.connect(c, p)
        with open(p.lock_path, "rb") as fh:
            self.assertEqual(fh.read(), f"{os.getpid()}\n".encode())
        self.assertEqual(stat.S_IMODE(os.stat(p.lock_path).st_mode), 0o660)

    def test_segment_sweep_creates_no_lock_file(self):
        """sweep_segments creates nothing (contract K16): an orphan segment without a lock file
        has no live producer, so it is removed, also from a run directory nobody may write to
        (the old sweep had to create the lock file first: there it failed and kept the segment)."""
        name = segment_name(self.instance, 6, 3)
        seg = shared_memory.SharedMemory(name=name, create=True, size=4096, track=False)
        seg.close()
        os.chmod(self.tmp.name, 0o500)
        try:
            if os.access(self.tmp.name, os.W_OK):  # pragma: no cover - root ignores the mode
                self.skipTest("this user may write to a 0500 directory")
            removed = sweep_segments(self.instance, self.tmp.name)
        finally:
            os.chmod(self.tmp.name, 0o700)
            if (SHM_DIR / name).exists():
                os.unlink(SHM_DIR / name)
        self.assertEqual(removed, [name])
        self.assertEqual(os.listdir(self.tmp.name), [])

    def test_lock_holder_is_never_read_through_a_link(self):
        # A pin of the helper (it is new: base0 has none). With the fix a planted link is refused
        # before the holder is read, so only a race reaches this path.
        victim, link = self.plant("held.lock")
        self.assertEqual(shm_mod._lock_holder(shm_mod.Path(link)), "?")
        self.assertUntouched(victim)


class HandOverTests(ShmCase):
    def test_a_lock_file_its_holder_removes_right_after_our_open_is_taken_again(self):
        path = Path(self.tmp.name) / f"qs_{self.instance}_w0.lock"
        path.write_text("12345\n")  # its holder is just dropping it (_drop_lock: unlink, then unlock)
        proxy = UnlinkAfterOpen(path)
        with mock.patch.object(shm_mod, "os", proxy):
            fd = shm_mod._take_lock(path, 0.0, "producer test/w0")
        try:
            self.assertEqual(proxy.unlinked, 1)
            st = os.fstat(fd)
            self.assertEqual((st.st_nlink, os.lstat(path).st_ino), (1, st.st_ino))  # a new file, ours
            self.assertEqual(path.read_text(), f"{os.getpid()}\n")
        finally:
            shm_mod._drop_lock(path, fd)
        self.assertFalse(path.exists())

    def test_the_sweep_skips_a_lock_file_removed_meanwhile_without_a_warning(self):
        path = Path(self.tmp.name) / f"qs_{self.instance}_w3.lock"
        path.write_text("12345\n")
        proxy = UnlinkAfterOpen(path)
        with mock.patch.object(shm_mod, "os", proxy), self.assertNoLogs(shm_mod.log, logging.WARNING):
            removed = sweep_locks(self.instance, self.tmp.name)
        self.assertEqual((removed, proxy.unlinked), ([], 1))  # gone meanwhile: nothing to remove
        self.assertFalse(path.exists())


class SocketModeTests(ShmCase):
    """The consumer's socket mode (review round 1, R1-5; the same class of defect as C068, in the
    socket instead of a lock file): it binds the socket and then sets its mode, and the old
    ``os.chmod(path)`` followed a link that a member of a group-shared run directory swapped in
    between the two, making the link's target 0660. Now the name itself is checked and changed."""

    assertUntouched = PlantedLockTests.assertUntouched

    def swap_on_bind(self, victim: str, how: str):
        """A ``socket.socket`` whose ``bind`` of the consumer's path is followed at once by a
        swap of that name: the bound socket moves aside, a link to ``victim`` takes its name."""
        real = shm_mod.socket.socket
        sock_path, moved = self.sock, self.sock + ".moved"
        self.own_files.add(os.path.basename(moved))

        class SwapOnBind(real):
            def bind(inner, address):
                super().bind(address)
                if address == sock_path:
                    os.rename(address, moved)
                    (os.symlink if how == "symlink" else os.link)(victim, address)

        self.addCleanup(lambda: os.path.lexists(moved) and os.unlink(moved))
        return mock.patch.object(shm_mod.socket, "socket", SwapOnBind)

    def check_swap(self, how: str) -> None:
        victim = os.path.join(self.tmp.name, "victim.jsonl")
        with open(victim, "wb") as fh:
            fh.write(VICTIM_TEXT)
        os.chmod(victim, 0o600)
        self.own_files.add("victim.jsonl")
        with self.swap_on_bind(victim, how):
            try:
                self.consumer()
            except ShmTransportError as exc:
                error = str(exc)
            else:
                error = None
        self.assertUntouched(victim)  # the old os.chmod(path) made it 0660 through the swapped-in name
        self.assertIsNotNone(error, "the consumer started on a socket name that is not its socket")
        self.assertIn("replaced right after it was bound", error)
        self.assertFalse(os.path.lexists(self.sock))  # the swapped-in name is removed, not followed
        self.assertFalse(os.path.exists(self.sock + ".lock"))  # the consumer let go of its lock
        self.consumer().close()  # and a consumer starts normally afterwards

    def test_a_symbolic_link_swapped_in_after_bind_is_never_chmodded(self):
        self.check_swap("symlink")

    def test_a_hard_link_swapped_in_after_bind_is_never_chmodded(self):
        self.check_swap("hardlink")

if __name__ == "__main__":
    unittest.main()
