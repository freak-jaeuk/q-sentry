"""Shared-memory frames stay mapped while they are still in use (found by the measurement step, 2026-11-28).

``ShmProducer.close()`` and ``ShmConsumer.close()`` relied on ``SharedMemory.close()`` raising
``BufferError`` while a frame view was referenced. It does not: numpy views of the segment keep the
mmap object as their base without holding a buffer export, so ``close()`` unmaps the memory under
them and the next write or read through the view is a SIGSEGV of the whole process. The whole-suite
run crashed this way once in ``test_shm_adversarial.LoadTests.test_close_while_channel_threads_keep_publishing``
on a heavily loaded host; the cases below make the race deterministic.

A segment whose frames may still be in use is handed over to those frames' arrays instead: it stays
mapped while one of them is alive, also when the interpreter exits (where module teardown closed the
kept SharedMemory objects of the first fix under a daemon thread still using a frame, review SHMR-1),
and is unmapped as soon as the last one is gone. The normal close still unmaps at once. What is
mapped is read from /proc/self/maps.

Each case runs in a child process, so a SIGSEGV shows as a failed test (exit code -11) instead of
killing the test run; the child writes no core dump.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

from tests import ROOT

SHM_DIR = "/dev/shm"

PRELUDE = textwrap.dedent("""
    import ctypes, resource
    # A crash (a tree without the fix) must leave no core dump anywhere: no core file, and
    # PR_SET_DUMPABLE 0 keeps the kernel from piping one to the core_pattern helper as well.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    import gc, logging, os, sys, threading, time, uuid
    sys.path.insert(0, os.path.join(sys.argv[1], "src"))
    import qsentry  # first: blocks OpenVINO's import-time telemetry
    from multiprocessing import shared_memory
    from qsentry.transport import shm as shm_mod
    from qsentry.transport.shm import ShmConsumer, ShmProducer
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    sock = os.path.join(sys.argv[2], "infer.sock")
    inst = sys.argv[3]
    SHAPE = (24, 32, 3)
    c = ShmConsumer(sock, inst, SHAPE)
    p = ShmProducer(sock, inst, 0, SHAPE, 4, reconnect_max_s=0.1)
    seg = p.segment_name
    end = time.monotonic() + 5
    while not p.connected and time.monotonic() < end:
        c.receive(0.005)
    assert p.connected, "producer did not connect"

    def pump_while(cond, limit):
        end = time.monotonic() + limit
        while cond() and time.monotonic() < end:
            c.receive(0.005)

    def mapped():
        # Mappings of the producer's segment in this process (its name is unlinked by then).
        path = "/dev/shm/" + seg
        with open("/proc/self/maps") as fh:
            return sum(1 for line in fh if line.rstrip("\\n").split(None, 5)[5:] in ([path], [path + " (deleted)"]))

    def close_segment_objects():
        # What the interpreter's exit does to every segment object still alive: module teardown
        # frees them and SharedMemory.__del__ calls close().
        gc.collect()
        for obj in gc.get_objects():
            if isinstance(obj, shared_memory.SharedMemory):
                obj.close()
        gc.collect()
""")

# A channel thread holds a lease while another thread closes the producer; it finishes writing into
# the slot only after close() had a second to unmap, then abandons the lease. The main thread keeps
# the ended lease: the normal close unmaps the segment all the same.
PRODUCER_LEASE_ENDS = PRELUDE + textwrap.dedent("""
    shm_mod._LEASE_END_WAIT_S = 5.0  # longer than the pump below; close() returns once the lease ends
    held, go = threading.Event(), threading.Event()
    stale = []
    def channel():
        lease = p.acquire()
        stale.append(lease)
        held.set()
        go.wait()
        lease.array[:] = 7
        print("WRITE_OK", flush=True)
        p.abandon(lease)
    a = threading.Thread(target=channel)
    a.start()
    assert held.wait(5)
    closer = threading.Thread(target=p.close)
    closer.start()
    pump_while(closer.is_alive, 1.0)
    print("CLOSE_WAITED" if closer.is_alive() else "CLOSE_RETURNED_UNDER_LEASE", flush=True)
    go.set()
    a.join(5)
    pump_while(closer.is_alive, 10.0)
    print("CLOSE_DONE" if not closer.is_alive() else "CLOSE_HUNG", flush=True)
    print("SEGMENT_GONE", not os.path.exists("/dev/shm/" + seg), flush=True)
    print("LOCK_GONE", not p.lock_path.exists(), flush=True)
    c.close()
    print("MAPPED_AFTER", mapped(), "STALE", len(stale), flush=True)
""")

# The lease is never ended within the bound: close() gives up waiting, unlinks the segment and drops
# the lock, but leaves the memory mapped, so the late write still works. Once the channel thread
# has ended the lease and dropped it, the segment is unmapped.
PRODUCER_LEASE_KEPT = PRELUDE + textwrap.dedent("""
    shm_mod._LEASE_END_WAIT_S = 0.3
    lease = p.acquire()
    t0 = time.monotonic()
    closer = threading.Thread(target=p.close)
    closer.start()
    pump_while(closer.is_alive, 10.0)
    print("CLOSE_S", round(time.monotonic() - t0, 2), flush=True)
    print("SEGMENT_GONE", not os.path.exists("/dev/shm/" + seg), flush=True)
    print("LOCK_GONE", not p.lock_path.exists(), flush=True)
    c.close()
    print("MAPPED", mapped(), flush=True)
    lease.array[:] = 9
    print("WRITE_OK", int(lease.array[0, 0, 0]), flush=True)
    p.abandon(lease)
    del lease
    gc.collect()
    print("MAPPED_AFTER", mapped(), flush=True)
""")

# The same lease still in use when the interpreter exits: the segment objects are closed as module
# teardown closes them, and the write through the lease must still work.
PRODUCER_LEASE_AT_EXIT = PRELUDE + textwrap.dedent("""
    shm_mod._LEASE_END_WAIT_S = 0.3
    lease = p.acquire()
    p.close()
    c.close()
    close_segment_objects()
    print("MAPPED_AT_EXIT", mapped(), flush=True)
    lease.array[:] = 4
    print("WRITE_AFTER_EXIT", int(lease.array[0, 0, 0]), flush=True)
""")

# The consumer is closed while the inference side still holds a frame it received; reading the
# frame afterwards must not fault (the producer may overwrite it, as close() documents). Once the
# frame is gone, so is the mapping.
CONSUMER_FRAME_HELD = PRELUDE + textwrap.dedent("""
    from tests.unit.test_shm import make_meta
    lease = p.acquire()
    lease.array[:] = 5
    p.publish(lease, make_meta(0, 0))
    f = None
    end = time.monotonic() + 5
    while f is None and time.monotonic() < end:
        f = c.receive(0.005)
    assert f is not None and f.array is not None, "no frame"
    c.close()
    print("READ_OK", int(f.array.sum() % 1000), flush=True)
    p.close()
    print("MAPPED", mapped(), flush=True)
    del f
    gc.collect()
    print("MAPPED_AFTER", mapped(), flush=True)
""")

# The same held frame still read when the interpreter exits.
CONSUMER_FRAME_AT_EXIT = PRELUDE + textwrap.dedent("""
    from tests.unit.test_shm import make_meta
    lease = p.acquire()
    lease.array[:] = 5
    p.publish(lease, make_meta(0, 0))
    del lease
    f = None
    end = time.monotonic() + 5
    while f is None and time.monotonic() < end:
        f = c.receive(0.005)
    assert f is not None and f.array is not None, "no frame"
    c.close()
    p.close()
    close_segment_objects()
    print("MAPPED_AT_EXIT", mapped(), flush=True)
    print("READ_AFTER_EXIT", int(f.array[0, 0, 0]), flush=True)
""")

# Every frame was released before the consumer closes: its segment is unmapped at once, although the
# caller still references the released frame (which it must not read any more).
CONSUMER_FRAMES_RELEASED = PRELUDE + textwrap.dedent("""
    from tests.unit.test_shm import make_meta
    lease = p.acquire()
    lease.array[:] = 5
    p.publish(lease, make_meta(0, 0))
    del lease
    f = None
    end = time.monotonic() + 5
    while f is None and time.monotonic() < end:
        f = c.receive(0.005)
    assert f is not None and f.array is not None, "no frame"
    c.release(f.slot)
    c.close()
    p.close()
    print("MAPPED_AFTER", mapped(), "FRAME", f is not None, flush=True)
""")


class FrameMappingTests(unittest.TestCase):
    def run_child(self, code: str) -> tuple[int, str]:
        inst = "u" + os.urandom(6).hex()
        tmp = tempfile.mkdtemp(prefix="qsshm")  # short: the socket path limit is 107 bytes
        try:
            env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT)}
            r = subprocess.run([sys.executable, "-B", "-c", code, str(ROOT), tmp, inst], capture_output=True,
                               text=True, timeout=60, env=env, cwd=str(ROOT))
            return r.returncode, r.stdout + r.stderr
        finally:
            for name in os.listdir(SHM_DIR):  # what a crashed child left behind (its own segment only)
                if name.startswith(f"qs_{inst}_"):
                    os.unlink(os.path.join(SHM_DIR, name))
            for name in os.listdir(tmp):
                os.unlink(os.path.join(tmp, name))
            os.rmdir(tmp)

    def test_producer_close_waits_for_a_lease_still_held(self):
        rc, out = self.run_child(PRODUCER_LEASE_ENDS)
        self.assertEqual(rc, 0, out)  # -11: close() unmapped the slot under the lease
        self.assertIn("CLOSE_WAITED", out)
        self.assertIn("WRITE_OK", out)
        self.assertIn("CLOSE_DONE", out)
        self.assertIn("SEGMENT_GONE True", out)
        self.assertIn("LOCK_GONE True", out)
        self.assertNotIn("stays mapped", out)  # the lease ended in time: unmapped normally ...
        self.assertIn("MAPPED_AFTER 0 STALE 1", out)  # ... at once, though the ended lease is still referenced

    def test_producer_close_keeps_the_mapping_when_a_lease_outlives_the_wait(self):
        rc, out = self.run_child(PRODUCER_LEASE_KEPT)
        self.assertEqual(rc, 0, out)
        self.assertIn("MAPPED 1", out)
        self.assertIn("WRITE_OK 9", out)
        self.assertIn("SEGMENT_GONE True", out)  # the name is unlinked; only the mapping is kept
        self.assertIn("LOCK_GONE True", out)
        self.assertIn("leased frame(s) still in use", out)
        self.assertIn("stays mapped", out)
        close_s = float(out.split("CLOSE_S ", 1)[1].split()[0])
        self.assertLess(close_s, 5.0)  # bounded by _LEASE_END_WAIT_S (0.3 s here) plus the join
        self.assertIn("MAPPED_AFTER 0", out)  # the lease ended and dropped: nothing kept until exit

    def test_a_lease_still_written_when_the_interpreter_exits_stays_mapped(self):
        rc, out = self.run_child(PRODUCER_LEASE_AT_EXIT)
        self.assertEqual(rc, 0, out)  # -11: closing the kept segment object unmapped it under the lease
        self.assertIn("MAPPED_AT_EXIT 1", out)
        self.assertIn("WRITE_AFTER_EXIT 4", out)

    def test_consumer_close_keeps_a_held_frame_readable(self):
        rc, out = self.run_child(CONSUMER_FRAME_HELD)
        self.assertEqual(rc, 0, out)  # -11: close() unmapped the segment under the held frame
        self.assertIn("READ_OK", out)
        self.assertIn("not released", out)
        self.assertIn("MAPPED 1", out)
        self.assertIn("MAPPED_AFTER 0", out)  # the frame is gone: so is its mapping

    def test_a_frame_still_read_when_the_interpreter_exits_stays_mapped(self):
        rc, out = self.run_child(CONSUMER_FRAME_AT_EXIT)
        self.assertEqual(rc, 0, out)  # -11: closing the kept segment object unmapped it under the frame
        self.assertIn("MAPPED_AT_EXIT 1", out)
        self.assertIn("READ_AFTER_EXIT 5", out)

    def test_consumer_close_after_every_frame_was_released_unmaps_at_once(self):
        rc, out = self.run_child(CONSUMER_FRAMES_RELEASED)
        self.assertEqual(rc, 0, out)
        self.assertIn("MAPPED_AFTER 0 FRAME True", out)
        self.assertNotIn("not released", out)
        self.assertNotIn("stay mapped", out)


if __name__ == "__main__":
    unittest.main()
