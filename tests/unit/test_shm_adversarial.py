"""Hostile tests of the shared-memory transport (qsentry.transport.shm).

Each test attacks one way the transport can be misused or can fail, and checks what matters most:
the consumer never reads a slot the producer is writing, the counters still add up, and nothing
is left behind (segments in /dev/shm, socket and lock files, child processes, file descriptors).

* Releases: a token released again after its slot was reused, tokens never handed out, releases
  from other threads.
* Leftovers at start-up: stale segments of every kind, one that cannot be removed, a HELLO for a
  segment whose header names another pid than the HELLO states.
* Start order: a consumer waiting for producers, a HELLO before its segment exists, a consumer
  used after close().
* Restarts: the same worker id again while frames are held (clean and SIGKILL), two live
  producers claiming one worker id, PUBLISH counting across reconnects.
* Garbage: malformed HELLOs and records, zero-length and oversize records, a fake consumer
  sending bad RELEASEs and replies, forged leases, malformed metadata.
* Load: a ring full for a long time (live and video-clock mode), 16 channels on one producer,
  close() while channel threads publish, accept() failing for lack of file descriptors.
* Life cycle: close() before connect(), producer and consumer that fail half-way through start-up,
  close() when another file has replaced our segment name.
* Processes: SIGKILL in the middle of a publish storm (repeated, a frame held across every kill)
  and of a frame write, three producers reusing 4-slot rings while frames are held and released
  in random order (checked byte for byte twice), a restart while the old frames are held, the
  consumer killed while the producer waits for a slot, a HELLO for a segment with another pid in
  its header.

Multi-process cases start children with subprocess (``python -m tests.unit.test_shm_adversarial
<role> <json>``) through the helpers of tests/integration/test_shm_multiproc.py.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import queue
import random
import resource
import socket
import struct
import sys
import threading
import time
import uuid
from collections import defaultdict
from multiprocessing import shared_memory
from unittest import mock

import numpy as np

import tests  # noqa: F401  (sys.path, environment)
from qsentry.transport import shm as shm_mod
from qsentry.transport.base import FrameLease
from qsentry.transport.shm import (
    MAX_REPORT_BYTES, SHM_DIR, ShmConsumer, ShmProducer, list_segments, segment_name, sweep_segments,
)
from tests.integration.test_shm_multiproc import MultiProcessCase, _child_main
from tests.unit.test_shm import SHAPE, ShmCase, fill, intact, make_meta, wait_until

_MODULE = "tests.unit.test_shm_adversarial"
_MULTIPROC = "tests.integration.test_shm_multiproc"
BIG = (640, 640, 3)  # the model input size: a frame write takes ~0.1 ms


def open_fds() -> int:
    return len(os.listdir("/proc/self/fd")) - 1  # minus the descriptor listdir itself used


def reply_of(raw: socket.socket, consumer: ShmConsumer, timeout: float = 5.0) -> bytes:
    """Pump ``consumer`` until ``raw`` has an answer; b"" when the consumer closed the connection.
    Frames that arrive meanwhile (from real producers) are checked and released."""
    raw.setblocking(False)
    end = time.monotonic() + timeout
    while True:
        try:
            return raw.recv(65536)
        except BlockingIOError:
            pass
        except ConnectionResetError:
            return b""
        if time.monotonic() > end:
            raise AssertionError("the consumer gave no answer")
        f = consumer.receive(0.005)
        if f is not None:
            assert intact(f.array, f.meta.channel_idx, f.meta.seq)
            consumer.release(f.slot)


def pump_for(consumer: ShmConsumer, seconds: float, on_frame=None) -> int:
    """Run the consumer's loop for ``seconds``; returns how many frames it handed out."""
    n = 0
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        f = consumer.receive(0.005)
        if f is not None:
            n += 1
            if on_frame is None:
                consumer.release(f.slot)
            else:
                on_frame(f)
            f = None
    return n


def hello_bytes(*, worker: int, generation: int, pid: int, n_slots: int, shape, stride: int, offset: int,
                size: int, instance, segment, version: int = shm_mod.PROTOCOL_VERSION, extra: bytes = b"") -> bytes:
    inst = instance.encode() if isinstance(instance, str) else instance
    seg = segment.encode() if isinstance(segment, str) else segment
    return shm_mod._HELLO_FMT.pack(shm_mod._T_HELLO, version, worker, generation, pid, n_slots, *shape, stride,
                                   offset, size, len(inst), len(seg)) + inst + seg + extra


def ring_layout(shape, n_slots):
    h, w, c = shape
    stride = shm_mod._round_up(h * w * c, shm_mod._PAGE)
    offset = shm_mod._round_up(shm_mod._SEG_HEADER.size, shm_mod._PAGE)
    return stride, offset, offset + stride * n_slots


def make_ring_file(instance: str, worker: int, generation: int, *, pid: int, n_slots: int = 2, shape=SHAPE,
                   header_slots: int | None = None, size: int | None = None) -> str:
    """A segment with a valid-looking header, as a dead producer leaves it (``pid`` = creator)."""
    h, w, c = shape
    stride, offset, full = ring_layout(shape, n_slots)
    name = segment_name(instance, worker, generation)
    seg = shared_memory.SharedMemory(name=name, create=True, size=size or full, track=False)
    try:
        shm_mod._SEG_HEADER.pack_into(seg.buf, 0, shm_mod._MAGIC, shm_mod._LAYOUT_VERSION, shm_mod.PROTOCOL_VERSION,
                                      instance.encode(), worker, generation, pid, header_slots or n_slots, h, w, c,
                                      stride, offset, 0)
    finally:
        seg.close()
    return name


def remove_shm(*names: str) -> None:
    for name in names:
        try:
            os.unlink(SHM_DIR / name)
        except FileNotFoundError:
            pass


class FakeProducer:
    """The test drives a producer's socket by hand, over a real segment with a real header.

    A ShmProducer pointed at a socket nobody listens on creates the segment and the HELLO; its own
    connection thread never gets through. The fake never reads RELEASE records."""

    def __init__(self, case: ShmCase, worker: int, n_slots: int = 4, shape=SHAPE) -> None:
        self.case = case
        self.p = ShmProducer(os.path.join(case.tmp.name, "nowhere.sock"), case.instance, worker, shape, n_slots,
                             lock_dir=case.tmp.name, reconnect_max_s=10.0)
        self.p._stop.set()  # its connection thread gives up at once: no sockets of its own come and go
        self.p._thread.join(2)
        case._objs.append(self)
        self.raw: socket.socket | None = None
        self.count = 0

    def fields(self, **overrides) -> dict:
        p = self.p
        stride, offset, size = p._layout
        kw = dict(worker=p.worker_id, generation=p.generation, pid=os.getpid(), n_slots=p.n_slots,
                  shape=p.frame_shape, stride=stride, offset=offset, size=size, instance=p.instance_id,
                  segment=p.segment_name)
        kw.update(overrides)
        return kw

    def connect(self, consumer: ShmConsumer, hello: bytes | None = None) -> bytes:
        if self.raw is not None:
            self.raw.close()
        self.raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.raw.connect(self.case.sock)
        self.raw.send(self.p._hello if hello is None else hello)
        self.count = 0
        return reply_of(self.raw, consumer)

    def publish(self, slot: int, channel_idx: int, seq: int) -> None:
        fill(self.p._pool[slot], channel_idx, seq)
        self.count += 1
        self.raw.send(self.p._codec.encode(slot, make_meta(channel_idx, seq), self.count, time.monotonic_ns()))

    def close(self) -> None:
        if self.raw is not None:
            self.raw.close()
            self.raw = None
        self.p.close()


class FakeConsumer:
    """A listening socket at the consumer's path that speaks the consumer's side by hand."""

    def __init__(self, case: ShmCase) -> None:
        self.path = case.sock
        self.lst = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.lst.bind(self.path)
        self.lst.listen(16)
        self.lst.settimeout(5.0)
        self.conns: list[socket.socket] = []
        case._objs.append(self)

    def accept(self) -> tuple[socket.socket, bytes]:
        conn, _ = self.lst.accept()
        conn.settimeout(5.0)
        self.conns.append(conn)
        return conn, conn.recv(65536)  # the HELLO

    @staticmethod
    def welcome(conn: socket.socket, conn_id: int = 1) -> None:
        conn.send(shm_mod._WELCOME_FMT.pack(shm_mod._T_WELCOME, shm_mod.PROTOCOL_VERSION, os.getpid(), conn_id))

    def close(self) -> None:
        for conn in self.conns:
            conn.close()
        self.lst.close()
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


def release_record(*slots: int, count: int | None = None) -> bytes:
    n = len(slots) if count is None else count
    return shm_mod._RELEASE_FMT.pack(shm_mod._T_RELEASE, n) + struct.pack(f"<{len(slots)}I", *slots)


# ---------------------------------------------------------------------------------- releases
class ReleaseTests(ShmCase):
    def test_second_release_after_the_slot_was_reused_frees_nothing(self):
        c = self.consumer()
        p = self.producer(n_slots=1)
        self.connect(c, p)
        self.send(p, 0, 0)
        a = c.receive(1.0)
        token_a = a.slot
        c.release(token_a)
        del a
        self.assertTrue(wait_until(lambda: p.free_slots() == 1))
        self.send(p, 0, 1)  # the same slot index, a new frame
        b = c.receive(1.0)
        self.assertEqual((b.slot & 0xFFFF, b.meta.seq), (token_a & 0xFFFF, 1))
        self.assertNotEqual(b.slot, token_a)
        c.release(token_a)  # a buggy caller releases A again while B is being read
        self.assertEqual((c.stats.bad_releases, c.stats.released), (1, 1))
        time.sleep(0.05)  # any RELEASE (there must be none) would have reached the producer by now
        self.assertEqual((p.in_flight(), p.free_slots()), (1, 0))
        self.assertIsNone(p.acquire())  # the producer cannot lease B's slot and overwrite it
        self.assertTrue(intact(b.array, 0, 1))
        c.release(b.slot)
        del b
        self.assertTrue(wait_until(lambda: p.free_slots() == 1))
        self.assertEqual((p.stats.bad_releases, p.stats.released), (0, 2))

    def test_tokens_never_handed_out_release_nothing(self):
        c = self.consumer()
        p0, p1 = self.producer(worker=0, n_slots=3), self.producer(worker=1, n_slots=3)
        self.connect(c, p0, p1)
        self.send(p0, 0, 0)
        self.send(p0, 0, 1)
        self.send(p1, 1, 0)
        f = c.receive(1.0)  # handed out; the other two are still queued
        forged = [f.slot + 1, f.slot ^ 1, f.slot + (1 << 16), f.slot - (1 << 16), (f.slot >> 16 << 16) | 1,
                  0, 1, 2, -1, -(1 << 40), 1 << 80, float(f.slot), str(f.slot), None, (f.slot,)]
        for token in forged:
            c.release(token)
        self.assertEqual((c.stats.bad_releases, c.stats.released), (len(forged), 0))
        time.sleep(0.05)
        self.assertEqual((p0.in_flight(), p1.in_flight()), (2, 1))  # no slot came back
        self.assertTrue(intact(f.array, 0, 0))
        c.release(np.int64(f.slot))  # the genuine token, as a numpy integer
        del f
        rest = [c.receive(1.0) for _ in range(2)]
        self.assertEqual(sorted((r.meta.channel_idx, r.meta.seq) for r in rest), [(0, 1), (1, 0)])
        for r in rest:
            self.assertTrue(intact(r.array, r.meta.channel_idx, r.meta.seq))
            c.release(r.slot)
        del rest, r
        self.assertTrue(wait_until(lambda: p0.free_slots() == 3 and p1.free_slots() == 3))
        self.assertEqual((p0.stats.bad_releases, p1.stats.bad_releases), (0, 0))

    def test_releases_from_other_threads_never_free_a_slot_early(self):
        c = self.consumer()
        p = self.producer(n_slots=8, wait_for_slot_s=None)  # video-clock mode: nothing is dropped
        self.connect(c, p)
        per_channel, channels = 250, 4
        errors: list[str] = []

        def channel(idx):
            try:
                for seq in range(per_channel):
                    self.assertIsNotNone(lease := p.acquire())
                    fill(lease.array, idx, seq)
                    p.publish(lease, make_meta(idx, seq))
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(repr(exc))

        bad: list[tuple] = []
        seen = defaultdict(list)
        work: list[queue.Queue] = [queue.Queue() for _ in range(4)]

        def releaser(q):
            rng = random.Random(id(q))
            while (f := q.get()) is not None:
                time.sleep(rng.random() * 0.0005)
                if not intact(f.array, f.meta.channel_idx, f.meta.seq):  # still the frame we were given
                    bad.append((f.meta.channel_idx, f.meta.seq))
                c.release(f.slot)

        threads = [threading.Thread(target=channel, args=(i,)) for i in range(channels)]
        releasers = [threading.Thread(target=releaser, args=(q,)) for q in work]
        for t in threads + releasers:
            t.start()
        total, end = channels * per_channel, time.monotonic() + 30
        got = 0
        while got < total and time.monotonic() < end:
            f = c.receive(0.01)
            if f is not None:
                seen[f.meta.channel_idx].append(f.meta.seq)
                work[got % len(work)].put(f)
                got += 1
                f = None
        for q in work:
            q.put(None)
        for t in threads + releasers:
            t.join(10)
        self.assertEqual((errors, bad), ([], []))
        self.assertEqual({k: v for k, v in seen.items()}, {i: list(range(per_channel)) for i in range(channels)})
        self.assertTrue(wait_until(lambda: p.free_slots() == 8))
        self.assertEqual((c.stats.bad_releases, c.stats.protocol_errors, p.stats.bad_releases), (0, 0, 0))
        self.assertEqual(p.stats.released, total)


# ---------------------------------------------------------------------------------- leftovers at start-up
class LeftoverTests(ShmCase):
    def test_stale_segments_of_every_kind(self):
        other = "o" + uuid.uuid4().hex[:12]
        empty, garbage = segment_name(self.instance, 0, 2), segment_name(self.instance, 0, 5)
        for name, data in ((empty, b""), (garbage, os.urandom(100))):
            with open(SHM_DIR / name, "wb") as fh:
                fh.write(data)
        dead_ring = make_ring_file(self.instance, 0, 7, pid=999_999)
        keep = [make_ring_file(self.instance, 1, 3, pid=999_999),  # another worker
                make_ring_file(other, 0, 9, pid=999_999),  # another instance
                f"qs_{self.instance}_w00_g4", f"qs_{self.instance}_w0_g04", f"qs_{self.instance}_w0_g٣"]
        for name in keep[2:]:  # not canonical names: never this worker's to remove
            with open(SHM_DIR / name, "wb") as fh:
                fh.write(b"x")
        try:
            p = self.producer(worker=0)
            self.assertEqual(p.generation, 8)
            self.assertEqual(sorted(p.stale_unlinked), sorted([empty, garbage, dead_ring]))
            present = set(os.listdir(SHM_DIR))
            self.assertTrue(set(keep) <= present, set(keep) - present)
            c = self.consumer()
            self.connect(c, p)  # the consumer attaches the new ring, not a stale one
            self.send(p, 0, 0)
            f = c.receive(1.0)
            self.assertTrue(intact(f.array, 0, 0))
            c.release(f.slot)
            del f
            # The supervisor's sweep removes the orphan of worker 1 only.
            self.assertEqual(sweep_segments(self.instance, self.tmp.name), [keep[0]])
            self.assertEqual([s.name for s in list_segments(self.instance)], [p.segment_name])
        finally:
            remove_shm(*keep)

    def test_segment_that_cannot_be_removed_does_not_stop_the_start(self):
        stale = make_ring_file(self.instance, 0, 4, pid=999_999)
        orphan = make_ring_file(self.instance, 3, 1, pid=999_999)  # no producer: the sweep tries it
        real_unlink = os.unlink

        def unlink(path, *args, **kw):  # another user's segments in the sticky /dev/shm
            if str(path).endswith((stale, orphan)):
                raise PermissionError(1, "Operation not permitted", str(path))
            return real_unlink(path, *args, **kw)

        try:
            with mock.patch.object(shm_mod.os, "unlink", unlink), self.assertLogs(shm_mod.log, "WARNING") as logs:
                p = self.producer(worker=0)
                self.assertEqual(sweep_segments(self.instance, self.tmp.name), [])
            self.assertEqual((p.generation, p.stale_unlinked), (5, []))
            self.assertEqual(sum("cannot remove segment" in line for line in logs.output), 2)
            c = self.consumer()
            self.connect(c, p)
            self.send(p, 0, 0)
            f = c.receive(1.0)
            self.assertTrue(intact(f.array, 0, 0))
            c.release(f.slot)
        finally:
            remove_shm(stale, orphan)

    def test_failed_attach_does_not_remove_the_producers_segment(self):
        c = self.consumer()
        p = self.producer(worker=0)
        real_mmap = shared_memory.mmap.mmap

        def mmap_fails(*args, **kw):  # e.g. ENOMEM in the consumer process
            raise OSError(12, "Cannot allocate memory")

        with mock.patch.object(shared_memory.mmap, "mmap", mmap_fails):
            self.assertTrue(wait_until(lambda: (c.receive(0.005), p.stats.rejects >= 1)[1]))
        self.assertIs(shared_memory.mmap.mmap, real_mmap)
        self.assertIn("cannot open segment", p.last_error)
        self.assertTrue((SHM_DIR / p.segment_name).exists())  # CPython would have unlinked it
        self.connect(c, p)  # the next attempt is served
        self.send(p, 0, 0)
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 0, 0))
        c.release(f.slot)

    def test_hello_for_a_segment_the_producer_did_not_create_is_rejected(self):
        c = self.consumer()
        dead = make_ring_file(self.instance, 3, 7, pid=999_999)
        try:
            stride, offset, size = ring_layout(SHAPE, 2)
            raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self.addCleanup(raw.close)
            raw.connect(self.sock)
            raw.send(hello_bytes(worker=3, generation=7, pid=os.getpid(), n_slots=2, shape=SHAPE, stride=stride,
                                 offset=offset, size=size, instance=self.instance, segment=dead))
            reply = reply_of(raw, c)
            self.assertEqual(reply[:1], bytes((shm_mod._T_REJECT,)))
            self.assertIn(b"created by pid 999999", reply)
            self.assertEqual((c.mapped_segments(), c.stats.producers_connected), (0, 0))
        finally:
            remove_shm(dead)


# ---------------------------------------------------------------------------------- start order
class StartOrderTests(ShmCase):
    def test_consumer_waits_without_spinning_until_a_producer_comes(self):
        c = self.consumer()
        cpu0, t0, calls = time.thread_time(), time.monotonic(), 0
        while time.monotonic() - t0 < 0.3:
            self.assertIsNone(c.receive(0.05))
            calls += 1
        self.assertLessEqual(calls, 8)
        self.assertLess(time.thread_time() - cpu0, 0.02)
        p = self.producer()
        self.connect(c, p)
        self.send(p, 0, 0)
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 0, 0))
        c.release(f.slot)

    def test_hello_before_the_segment_exists(self):
        c = self.consumer()
        name = segment_name(self.instance, 5, 1)
        stride, offset, size = ring_layout(SHAPE, 4)
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(raw.close)
        raw.connect(self.sock)
        raw.send(hello_bytes(worker=5, generation=1, pid=os.getpid(), n_slots=4, shape=SHAPE, stride=stride,
                             offset=offset, size=size, instance=self.instance, segment=name))
        reply = reply_of(raw, c)
        self.assertEqual(reply[:1], bytes((shm_mod._T_REJECT,)))
        self.assertIn(b"not found", reply)
        p = self.producer(worker=5)  # the real producer for that name comes later and is served
        self.assertEqual(p.segment_name, name)
        self.connect(c, p)
        self.send(p, 2, 0)
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 2, 0))
        c.release(f.slot)

    def test_receive_after_close_waits_instead_of_spinning(self):
        c = self.consumer()
        c.close()
        t0, calls = time.monotonic(), 0
        while time.monotonic() - t0 < 0.2:
            self.assertIsNone(c.receive(0.05))
            calls += 1
        self.assertLessEqual(calls, 5)


# ---------------------------------------------------------------------------------- restarts
class RestartTests(ShmCase):
    def test_same_worker_id_again_while_an_old_frame_is_held(self):
        events = []
        c = self.consumer(on_event=events.append)
        p1 = self.producer(worker=0, n_slots=3)
        self.connect(c, p1)
        for seq in range(3):
            self.send(p1, 0, seq)
        held = c.receive(1.0)
        old_name = p1.segment_name
        p1.close()  # clean close: the two queued frames are discarded, the held one stays valid
        p2 = self.producer(worker=0, n_slots=3)
        # p1 unlinked its name, so the generation (and the name) is used again for a new file.
        self.assertEqual(p2.segment_name, old_name)
        self.connect(c, p2)
        for seq in range(3):  # p2 writes slot 0 too, in its own file
            self.send(p2, 0, 100 + seq)
        self.assertTrue(intact(held.array, 0, 0))
        got = [c.receive(1.0) for _ in range(3)]
        self.assertEqual([g.meta.seq for g in got], [100, 101, 102])
        self.assertTrue(all(intact(g.array, 0, g.meta.seq) for g in got))
        self.assertTrue(intact(held.array, 0, 0))
        for g in got:
            c.release(g.slot)
        del got, g
        self.assertEqual(c.mapped_segments(), 2)
        c.release(held.slot)
        del held
        self.assertTrue(wait_until(lambda: c.receive(0.01) is None and c.mapped_segments() == 1))
        self.assertEqual([e.kind for e in events], ["connected", "closed", "connected"])
        self.assertEqual(c.stats.publish_gaps, 0)

    def test_reconnects_do_not_count_publish_gaps(self):
        c1 = self.consumer()
        p = self.producer(n_slots=2)
        self.connect(c1, p)
        for seq in range(2):
            self.send(p, 0, seq)
            f = c1.receive(1.0)
            c1.release(f.slot)
        del f
        c1.close()
        self.assertTrue(wait_until(lambda: not p.connected))
        c2 = self.consumer()  # a restarted consumer
        self.connect(c2, p)
        for seq in range(2, 4):
            self.send(p, 0, seq)
            f = c2.receive(1.0)
            c2.release(f.slot)
        del f
        p._sock.send(b"\x63")  # a protocol violation: the consumer drops the connection, p reconnects
        self.assertTrue(wait_until(lambda: (c2.receive(0.01), p.stats.disconnects == 2)[1]))
        self.connect(c2, p)
        self.send(p, 0, 4)
        f = c2.receive(1.0)
        c2.release(f.slot)
        self.assertEqual((c1.stats.publish_gaps, c2.stats.publish_gaps, c2.stats.protocol_errors), (0, 0, 1))

    def test_two_live_producers_claiming_one_worker_id(self):
        for d in ("a", "b"):
            os.mkdir(os.path.join(self.tmp.name, d))
            self.own_files.add(d)
        c = self.consumer()
        p1 = self.producer(worker=0, lock_dir=os.path.join(self.tmp.name, "a"))
        self.connect(c, p1)
        # Misconfigured: a second lock directory, so the lock does not stop p2. Its start-up sweep
        # even removes p1's name; p1 keeps working through the consumer's mapping.
        p2 = self.producer(worker=0, lock_dir=os.path.join(self.tmp.name, "b"))
        self.assertEqual(p2.stale_unlinked, [p1.segment_name])
        self.assertTrue(wait_until(lambda: (c.receive(0.01), p2.stats.rejects >= 2)[1]))
        self.assertTrue(p1.connected)
        self.assertFalse(p2.connected)
        self.assertIn("already connected", p2.last_error)
        self.send(p1, 0, 0)
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 0, 0))
        c.release(f.slot)
        del f
        self.assertEqual(sum(1 for i in c.producers() if i.state == "active"), 1)
        p1.close()
        self.assertTrue(wait_until(lambda: (c.receive(0.01), p2.connected)[1]))
        self.send(p2, 0, 0)
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 0, 0))
        c.release(f.slot)


# ---------------------------------------------------------------------------------- garbage
class GarbageTests(ShmCase):
    def test_garbage_instead_of_hello(self):
        c = self.consumer(hello_timeout_s=0.2)
        p = self.producer(worker=0, n_slots=4)  # a real producer keeps working throughout
        self.connect(c, p)
        fds = open_fds()
        valid = p._hello
        publish = p._codec.encode(0, make_meta(0, 0), 1, 0)
        payloads = [b"\x00", b"\xff" * 10, b"\x06{}", publish, release_record(0), b"\x07junk", b"\x01",
                    valid + b"x", b"", b"\x06" + b"r" * 70_000, valid[:10]]
        for seq, payload in enumerate(payloads):
            with self.subTest(payload=payload[:12]):
                raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                raw.connect(self.sock)
                raw.send(payload)
                reply = reply_of(raw, c)
                raw.close()
                self.assertTrue(reply == b"" or reply[0] == shm_mod._T_REJECT, reply[:40])
                self.send(p, 0, seq)  # the real producer is not disturbed
                f = c.receive(1.0)
                self.assertEqual(f.meta.seq, seq)
                self.assertTrue(intact(f.array, 0, seq))
                c.release(f.slot)
                del f
        pump_for(c, 0.05)
        self.assertEqual((c.stats.producers_connected, c.mapped_segments(), len(c._conns)), (1, 1, 1))
        self.assertEqual(open_fds(), fds)

    def test_malformed_hello_fields_are_rejected_with_a_reason(self):
        c = self.consumer()
        fake = FakeProducer(self, worker=2, n_slots=4)
        fds = open_fds()
        stride, offset, size = fake.p._layout
        no_magic = segment_name(self.instance, 8, 1)
        seg = shared_memory.SharedMemory(name=no_magic, create=True, size=8192, track=False)
        seg.close()
        tiny = segment_name(self.instance, 9, 1)
        with open(SHM_DIR / tiny, "wb") as fh:
            fh.write(b"\0" * (shm_mod._SEG_HEADER.size // 2))
        short = make_ring_file(self.instance, 10, 1, pid=os.getpid(), n_slots=1, header_slots=4)
        try:
            cases = [
                (fake.fields(version=shm_mod.PROTOCOL_VERSION + 1), b"protocol version"),
                (fake.fields(instance="zz"), b"instance"),
                (fake.fields(segment=segment_name(self.instance, 3, fake.p.generation)), b"segment name"),
                (fake.fields(shape=(16, 16, 3)), b"frame shape"),
                (fake.fields(n_slots=0), b"n_slots"),
                (fake.fields(n_slots=300), b"n_slots"),
                (fake.fields(segment=b"qs_\xff\xfe"), b"not ASCII"),
                (fake.fields(extra=b"x"), b"length does not match"),
                (fake.fields(worker=7, generation=1, segment=segment_name(self.instance, 7, 1)), b"not found"),
                (fake.fields(n_slots=2), b"header does not match"),
                (fake.fields(pid=os.getpid() + 1), b"created by pid"),
                (fake.fields(worker=8, generation=1, segment=no_magic), b"not a slot ring"),
                (fake.fields(worker=9, generation=1, segment=tiny), b"too small"),
                (fake.fields(worker=10, generation=1, segment=short, n_slots=4, stride=stride, offset=offset),
                 b"smaller than its layout"),
            ]
            for kw, reason in cases:
                with self.subTest(reason=reason):
                    reply = fake.connect(c, hello_bytes(**kw))
                    self.assertEqual(reply[:1], bytes((shm_mod._T_REJECT,)), reply[:80])
                    self.assertIn(reason, reply)
            self.assertEqual((c.stats.rejected, c.stats.producers_connected, c.mapped_segments()), (len(cases), 0, 0))
            fake.raw.close()
            fake.raw = None
            pump_for(c, 0.05)
            self.assertEqual(open_fds(), fds)
            self.assertEqual(fake.connect(c)[:1], bytes((shm_mod._T_WELCOME,)))  # the genuine HELLO
            fake.publish(1, 0, 0)
            f = c.receive(1.0)
            self.assertTrue(intact(f.array, 0, 0))
            c.release(f.slot)
        finally:
            remove_shm(no_magic, tiny, short)

    def test_malformed_records_quarantine_without_freeing_a_held_slot(self):
        events = []
        c = self.consumer(on_event=events.append)
        p = self.producer(worker=0, n_slots=4, reconnect_max_s=0.05)
        good = p._codec.encode(0, make_meta(0, 0, "cam00"), 1, 0)
        head = good[:shm_mod._PUBLISH_FMT.size]
        bad_records = {
            "truncated PUBLISH": good[:20],
            "PUBLISH longer than its strings": good + b"x",
            "channel id not UTF-8": head + b"\xff" * 5 + good[len(head) + 5:],
            "slot outside the ring": p._codec.encode(9, make_meta(0, 0), 1, 0),
            "unknown resize mode": good[:2] + bytes([9]) + good[3:],
            "unknown type": b"\x63",
            "HELLO again": p._hello,
            "RELEASE from a producer": release_record(0),
            "oversize record": b"\x06" + b"r" * 70_000,
        }
        seq = 0
        for what, bad in bad_records.items():
            with self.subTest(what=what):
                self.connect(c, p)
                n_events = len(events)
                self.send(p, 0, seq)
                held = c.receive(1.0)
                self.send(p, 0, seq + 1)  # queued behind the bad record
                p._sock.send(bad)
                self.assertIsNone(c.receive(0.05))
                self.assertEqual([e.kind for e in events[n_events:]], ["quarantined"])
                self.assertEqual(events[-1].info.discarded, 1)
                time.sleep(0.05)
                # The consumer keeps the socket open while `held` is out, so the producer keeps both
                # slots in flight and leases only the other two.
                self.assertTrue(p.connected)
                self.assertEqual(p.in_flight(), 2)
                leases = [p.acquire(), p.acquire()]
                self.assertNotIn(held.slot & 0xFFFF, [lease.slot for lease in leases])
                for lease in leases:
                    lease.array[...] = 255
                self.assertTrue(intact(held.array, 0, seq))
                for lease in leases:
                    p.abandon(lease)
                disconnects = p.stats.disconnects
                c.release(held.slot)  # now the consumer closes; the producer takes both slots back
                del held
                self.assertTrue(wait_until(lambda: (c.receive(0.005), p.stats.disconnects > disconnects)[1]))
                self.assertEqual(p.in_flight(), 0)
                seq += 2
        self.connect(c, p)
        self.send(p, 0, seq)
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 0, seq))
        c.release(f.slot)
        self.assertEqual(c.stats.protocol_errors, len(bad_records))
        self.assertEqual(p.stats.bad_releases, 0)

    def test_zero_length_record_does_not_hand_back_a_held_slot(self):
        events = []
        c = self.consumer(on_event=events.append)
        p = self.producer(n_slots=2, reconnect_max_s=0.05)
        self.connect(c, p)
        self.send(p, 0, 0)
        held = c.receive(1.0)
        p._sock.send(b"")  # reads like EOF, but the producer is alive
        self.assertIsNone(c.receive(0.05))
        self.assertEqual([e.kind for e in events], ["connected", "lost"])
        time.sleep(0.1)
        self.assertTrue(p.connected)  # the consumer did not close: nothing reclaimed
        self.assertEqual((p.stats.reclaimed, p.in_flight()), (0, 1))
        lease = p.acquire()
        self.assertNotEqual(lease.slot, held.slot & 0xFFFF)
        lease.array[...] = 255
        p.abandon(lease)
        self.assertTrue(intact(held.array, 0, 0))
        c.release(held.slot)  # now the consumer closes; the producer takes the slot back and returns
        del held
        self.assertTrue(wait_until(lambda: (c.receive(0.005), p.stats.reclaimed == 1 and p.connected)[1]))
        self.send(p, 0, 1)
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 0, 1))
        c.release(f.slot)

    def test_final_report_and_bye_survive_releases_left_unread(self):
        for say_bye in (True, False):
            with self.subTest(bye=say_bye):
                events = []
                c = ShmConsumer(self.sock, self.instance, SHAPE, on_event=events.append)
                fake = FakeProducer(self, worker=4 if say_bye else 5)
                try:
                    self.assertEqual(fake.connect(c)[:1], bytes((shm_mod._T_WELCOME,)))
                    for slot in range(2):
                        fake.publish(slot, 0, slot)
                    for _ in range(2):  # two RELEASE records end up unread in the fake's socket
                        f = c.receive(1.0)
                        c.release(f.slot)
                    del f
                    fake.raw.send(b"\x06final counters")
                    if say_bye:
                        fake.raw.send(b"\x07")
                    fake.raw.close()  # with unread data: the consumer's next read is ECONNRESET
                    fake.raw = None
                    self.assertTrue(wait_until(lambda: (c.receive(0.005), len(events) == 2)[1]))
                    self.assertEqual(events[-1].kind, "closed" if say_bye else "lost")
                    (info,) = c.producers()
                    self.assertEqual(info.report, b"final counters")
                    self.assertEqual(c.mapped_segments(), 0)
                finally:
                    c.close()
                    fake.close()
                    self._objs.remove(fake)

    def test_fake_consumer_cannot_free_a_slot_that_is_not_in_flight(self):
        fake = FakeConsumer(self)
        p = self.producer(n_slots=4)
        conn, hello = fake.accept()
        self.assertEqual(hello, p._hello)
        fake.welcome(conn)
        self.assertTrue(p.wait_connected(2))
        writing = p.acquire()  # slot 0: a channel thread is still writing it
        for seq in range(2):  # slots 1 and 2 in flight
            self.send(p, 0, seq)
        for _ in range(2):
            self.assertEqual(conn.recv(65536)[0], shm_mod._T_PUBLISH)
        for record in (release_record(writing.slot), release_record(1, count=2), release_record(count=0),
                       release_record(999), release_record(1, 1), b"\x2a", b"\x06report from a consumer"):
            conn.send(record)
        self.assertTrue(wait_until(lambda: p.stats.protocol_errors == 4 and p.stats.bad_releases == 3))
        self.assertEqual((p.stats.released, p.in_flight(), p.free_slots()), (1, 1, 2))
        more = [p.acquire(), p.acquire()]
        self.assertEqual(sorted(lease.slot for lease in more), [1, 3])  # never 0 (leased) or 2 (in flight)
        for lease in more:
            p.abandon(lease)
        fill(writing.array, 0, 2)
        p.publish(writing, make_meta(0, 2))
        conn.send(release_record(0, 2))
        self.assertTrue(p.drain(2.0))
        self.assertEqual((p.stats.released, p.free_slots()), (3, 4))

    def test_producer_survives_bad_replies_to_hello(self):
        fake = FakeConsumer(self)
        p = self.producer(n_slots=2, reconnect_max_s=0.05)
        replies = [b"\x09garbage", b"\x02\x01\x00", b"\x03go away", None]
        for reply in replies:
            conn, hello = fake.accept()
            self.assertEqual(hello, p._hello)
            if reply is not None:
                conn.send(reply)
            conn.close()
            fake.conns.remove(conn)
        self.assertTrue(wait_until(lambda: p.stats.rejects == 1 and p.stats.protocol_errors == 2))
        self.assertFalse(p.connected)
        conn, _ = fake.accept()
        fake.welcome(conn)
        self.assertTrue(p.wait_connected(2))
        self.assertEqual(p.stats.connects, 1)
        self.send(p, 0, 0)
        slot, meta, count, _ = shm_mod._PublishCodec().decode(conn.recv(65536))
        self.assertEqual((meta, count), (make_meta(0, 0), 1))
        self.assertTrue(intact(p._pool[slot], 0, 0))

    def test_forged_foreign_and_spent_leases_are_refused(self):
        c = self.consumer()
        p = self.producer(worker=0, n_slots=4)
        q = self.producer(worker=1, n_slots=4)
        self.connect(c, p, q)
        a, b = p.acquire(), p.acquire()
        with self.assertRaises(ValueError):  # another thread's slot, with a borrowed array
            p.publish(FrameLease(slot=b.slot, array=a.array), make_meta(0, 0))
        with self.assertRaises(ValueError):  # a copy is not the lease
            p.abandon(FrameLease(slot=b.slot, array=b.array))
        with self.assertRaises(ValueError):  # a lease of another producer
            q.publish(a, make_meta(0, 0))
        original, a.slot = a.slot, b.slot
        with self.assertRaises(ValueError):  # a lease whose slot was changed
            p.publish(a, make_meta(0, 0))
        a.slot = original
        fill(b.array, 0, 0)
        p.publish(b, make_meta(0, 0))
        with self.assertRaises(ValueError):  # published twice
            p.publish(b, make_meta(0, 1))
        with self.assertRaises(ValueError):  # the array of a spent lease is read-only
            b.array[0, 0, 0] = 1
        p.abandon(a)
        with self.assertRaises(ValueError):
            a.array[0, 0, 0] = 1
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 0, 0))
        self.assertIsNone(c.receive(0.05))
        c.release(f.slot)
        del f
        self.assertTrue(wait_until(lambda: p.free_slots() == 4))
        self.assertEqual((p.stats.published, q.stats.published), (1, 0))

    def test_malformed_metadata_drops_the_sample_and_frees_the_slot(self):
        c = self.consumer()
        p = self.producer(n_slots=2)
        self.connect(c, p)
        base = make_meta(0, 0)
        bad = [dataclasses.replace(base, capture_source=None), dataclasses.replace(base, resize=None),
               dataclasses.replace(base, channel_idx=-1), dataclasses.replace(base, channel_id="x" * 300),
               dataclasses.replace(base, pts="12"), dataclasses.replace(base, seq=2**64)]
        for meta in bad:
            lease = p.acquire()
            p.publish(lease, meta)  # counted, not raised: publish has no return value to report it
        self.assertEqual((p.stats.encode_errors, p.stats.published, p.free_slots()), (len(bad), 0, 2))
        self.send(p, 0, 1)
        f = c.receive(1.0)
        self.assertEqual(f.meta, make_meta(0, 1))
        c.release(f.slot)


# ---------------------------------------------------------------------------------- load
class LoadTests(ShmCase):
    def test_ring_full_for_a_long_time_in_live_mode(self):
        c = self.consumer()
        p = self.producer(n_slots=4)
        self.connect(c, p)
        stop = threading.Event()
        offered = [0] * 4
        errors: list[str] = []
        sent_reports: list[bytes] = []

        def channel(idx):
            seq = 0
            try:
                while not stop.is_set():
                    offered[idx] += 1
                    lease = p.acquire()
                    # This test producer gives a dropped sample no sequence number (ChannelRunner keeps
                    # the number and sends a drop record with publish_drop).
                    if lease is not None:
                        fill(lease.array, idx, seq)
                        p.publish(lease, make_meta(idx, seq))
                        seq += 1
                    time.sleep(0.001)
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(repr(exc))

        def reporter():
            n = 0
            while not stop.is_set():  # 2 MB/s of reports compete with PUBLISH for the socket buffer
                payload = json.dumps({"n": n, "pad": "x" * 20_000}).encode()
                if p.send_report(payload):
                    sent_reports.append(payload)
                n += 1
                time.sleep(0.01)

        seen = defaultdict(list)
        bad: list[tuple] = []

        def check(f, delay=0.0):
            m = f.meta
            if m != make_meta(m.channel_idx, m.seq) or not intact(f.array, m.channel_idx, m.seq):
                bad.append((m.channel_idx, m.seq))
            seen[m.channel_idx].append(m.seq)
            if delay:
                time.sleep(delay)
            c.release(f.slot)

        threads = [threading.Thread(target=channel, args=(i,)) for i in range(4)]
        threads.append(threading.Thread(target=reporter))
        for t in threads:
            t.start()
        time.sleep(0.4)  # stalled consumer: the ring and the socket buffer fill up
        pump_for(c, 0.3, lambda f: check(f, 0.002))  # slow consumer
        time.sleep(0.4)  # stalled again
        after_stall = pump_for(c, 0.4, check)
        stop.set()
        for t in threads:
            t.join(5)
        end = time.monotonic() + 5
        while (c.pending() or p.in_flight()) and time.monotonic() < end:
            pump_for(c, 0.01, check)
        pump_for(c, 0.05, check)
        st = p.stats
        self.assertEqual((errors, bad), ([], []))
        self.assertGreater(after_stall, 0)  # it recovered after the stall
        for ch, seqs in seen.items():
            self.assertEqual(seqs, sorted(set(seqs)), f"channel {ch}: out of order or repeated")
        dropped = st.dropped_no_slot + st.dropped_socket_full + st.dropped_disconnected + st.encode_errors
        self.assertEqual(sum(offered), st.published + dropped + st.dropped_no_consumer)
        self.assertEqual((c.stats.received, st.released), (st.published, st.published))
        self.assertGreater(st.dropped_no_slot, 0)
        self.assertEqual((st.bad_releases, c.stats.protocol_errors, c.stats.publish_gaps), (0, 0, 0))
        self.assertEqual(c.producers()[0].report, sent_reports[-1])
        logging.getLogger(__name__).info("full ring: offered %d, published %d, no slot %d, socket full %d, "
                                         "reports sent %d dropped %d", sum(offered), st.published,
                                         st.dropped_no_slot, st.dropped_socket_full, st.reports_sent,
                                         st.reports_dropped)

    def test_slow_consumer_in_video_clock_mode_loses_nothing(self):
        c = self.consumer()
        p = self.producer(n_slots=2, wait_for_slot_s=None)
        self.connect(c, p)
        per_channel = 150

        def channel(idx):
            for seq in range(per_channel):
                lease = p.acquire()
                fill(lease.array, idx, seq)
                p.publish(lease, make_meta(idx, seq))

        threads = [threading.Thread(target=channel, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        seen = defaultdict(list)
        end = time.monotonic() + 20
        while sum(len(v) for v in seen.values()) < 3 * per_channel and time.monotonic() < end:
            f = c.receive(0.01)
            if f is not None:
                self.assertTrue(intact(f.array, f.meta.channel_idx, f.meta.seq))
                seen[f.meta.channel_idx].append(f.meta.seq)
                time.sleep(0.0005)
                c.release(f.slot)
                f = None
        for t in threads:
            t.join(5)
        self.assertEqual(dict(seen), {i: list(range(per_channel)) for i in range(3)})
        st = p.stats
        self.assertEqual((st.published, st.dropped_no_slot, st.dropped_no_consumer, st.dropped_socket_full),
                         (3 * per_channel, 0, 0, 0))

    def test_close_wakes_a_producer_waiting_for_a_slot(self):
        c = self.consumer()
        p = self.producer(n_slots=1, wait_for_slot_s=None)
        self.connect(c, p)
        self.send(p, 0, 0)
        got = []
        waiter = threading.Thread(target=lambda: got.append(p.acquire()))
        waiter.start()
        time.sleep(0.1)
        self.assertTrue(waiter.is_alive())
        t0 = time.monotonic()
        p.close()
        waiter.join(2)
        self.assertFalse(waiter.is_alive())
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(got, [None])

    def test_sixteen_channels_on_one_producer(self):
        from qsentry.metrics.counters import CounterRegistry

        c = self.consumer()
        p = self.producer(n_slots=64, wait_for_slot_s=None)  # max(16, 4 x 16 channels)
        self.connect(c, p)
        per_channel, channels = 120, 16

        def channel(idx):
            for seq in range(per_channel):
                lease = p.acquire()
                fill(lease.array, idx, seq)
                p.publish(lease, make_meta(idx, seq, f"cam{idx:02d}"))

        threads = [threading.Thread(target=channel, args=(i,)) for i in range(channels)]
        t0 = time.monotonic()
        for t in threads:
            t.start()
        seen = defaultdict(list)
        bad = []
        end = time.monotonic() + 30
        while sum(len(v) for v in seen.values()) < channels * per_channel and time.monotonic() < end:
            f = c.receive(0.01)
            if f is not None:
                m = f.meta
                if m != make_meta(m.channel_idx, m.seq, f"cam{m.channel_idx:02d}") or not intact(f.array, m.channel_idx, m.seq):
                    bad.append((m.channel_idx, m.seq))
                seen[m.channel_idx].append(m.seq)
                c.release(f.slot)
                f = None
        elapsed = time.monotonic() - t0
        for t in threads:
            t.join(5)
        self.assertEqual(bad, [])
        self.assertEqual(dict(seen), {i: list(range(per_channel)) for i in range(channels)})
        self.assertEqual(c.producers()[0].last_seq, {i: per_channel - 1 for i in range(channels)})
        self.assertEqual((c.stats.publish_gaps, p.stats.dropped_no_slot, p.stats.max_queue_depth <= 64), (0, 0, True))
        # A REPORT with all 16 channels' counters, filled like a running worker's, fits in one record.
        registry = CounterRegistry()
        snaps = {}
        for i in range(channels):
            cc = registry.channel(f"cam{i:02d}")
            cc.packets = cc.frames_decoded = 2_160_000
            cc.samples = 432_000
            cc.status = "running"
            cc.last_error = "SourceError: read timeout on rtsp://user:***@10.0.0.1/stream " + "x" * 120
            cc.probe = {"codec": "h264", "profile": "High", "width": 1920, "height": 1080, "fps": 25.0,
                        "time_base": "1/90000", "bit_rate": 4_000_000, "pix_fmt": "yuv420p", "has_b_frames": True,
                        "reorder_depth": 2, "gop": 50, "url": "rtsp://user:***@10.0.0.1:554/Streaming/Channels/102"}
            cc.decoder_selftest = {"passed": True, "max_lag_frames": 2, "reorder_depth": 2, "packets": 100,
                                   "is_hwaccel": False, "threads": 1}
            snaps[str(i)] = {k: v for k, v in cc.snapshot().items() if k not in ("latency_ms", "kpi01")}
        payload = json.dumps({"worker": 0, "pid": os.getpid(), "generation": p.generation, "cpu_s": 1234.5,
                              "transport": p.stats.as_dict(), "channels": snaps}).encode()
        self.assertLess(len(payload), MAX_REPORT_BYTES // 2, len(payload))
        self.assertTrue(p.send_report(payload))
        pump_for(c, 0.05)
        self.assertEqual(c.producers()[0].report, payload)
        logging.getLogger(__name__).info("16 channels: %d frames in %.2f s; report %d bytes",
                                         channels * per_channel, elapsed, len(payload))

    def test_close_while_channel_threads_keep_publishing(self):
        events = []
        c = self.consumer(on_event=events.append)
        p = self.producer(n_slots=8)
        self.connect(c, p)
        stop = threading.Event()
        errors: list[str] = []
        counts = defaultdict(int)

        def channel(idx):
            seq = 0
            try:
                while not stop.is_set():
                    lease = p.acquire()
                    if lease is None:
                        counts["none"] += 1
                        time.sleep(0.0005)
                        continue
                    fill(lease.array, idx, seq)
                    if seq % 5 == 4:
                        p.abandon(lease)
                    else:
                        p.publish(lease, make_meta(idx, seq))
                    seq += 1
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(repr(exc))

        threads = [threading.Thread(target=channel, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        pump_for(c, 0.3)
        closer = threading.Thread(target=p.close)
        closer.start()
        pump_for(c, 0.2)  # the threads keep calling acquire/publish/abandon during and after close()
        stop.set()
        for t in threads + [closer]:
            t.join(5)
        pump_for(c, 0.05)
        self.assertEqual(errors, [])
        self.assertFalse(closer.is_alive())
        self.assertEqual([e.kind for e in events], ["connected", "closed"])
        self.assertFalse((SHM_DIR / p.segment_name).exists())
        self.assertFalse(p.lock_path.exists())
        self.assertGreater(c.stats.received, 0)
        self.assertEqual((c.stats.protocol_errors, c.stats.publish_gaps), (0, 0))
        self.assertIsNone(p.acquire())


class LifecycleTests(ShmCase):
    def test_close_between_socket_creation_and_connect_returns_promptly(self):
        fake = FakeConsumer(self)  # accepts nothing and never answers HELLO, like a consumer not polling
        entered, go = threading.Event(), threading.Event()
        real_grow = shm_mod._grow_buffers

        def grow(sock):  # runs in _connect() after the socket is registered, before connect()
            entered.set()
            go.wait(5)
            real_grow(sock)

        with mock.patch.object(shm_mod, "_grow_buffers", grow):
            p = ShmProducer(self.sock, self.instance, 0, SHAPE, 2, reconnect_max_s=0.1)
            self.assertTrue(entered.wait(5))
            closer = threading.Thread(target=p.close)
            closer.start()  # it shuts down a socket that is not connected yet
            time.sleep(0.1)
            go.set()  # connect() goes through, but on Linux that shutdown sticks: no wait for WELCOME
            t0 = time.monotonic()
            closer.join(5)
        self.assertFalse(closer.is_alive())
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertFalse(p._thread.is_alive())
        self.assertFalse((SHM_DIR / p.segment_name).exists())
        del fake

    def test_producer_that_fails_to_start_leaves_nothing_behind(self):
        with mock.patch.object(shm_mod.threading.Thread, "start", side_effect=RuntimeError("can't start new thread")):
            with self.assertRaises(RuntimeError):
                ShmProducer(self.sock, self.instance, 0, SHAPE, 2)
        self.assertEqual(list_segments(self.instance), [])
        p = self.producer(worker=0)  # the worker lock was released: the same worker id starts at once
        self.assertEqual(p.generation, 1)

    def test_consumer_that_fails_to_start_leaves_nothing_behind(self):
        with mock.patch.object(shm_mod.socket, "socketpair", side_effect=OSError(24, "Too many open files")):
            with self.assertRaises(OSError):
                ShmConsumer(self.sock, self.instance, SHAPE)
        self.assertEqual(os.listdir(self.tmp.name), [])  # no socket file, no lock file
        c = self.consumer()  # and the next consumer starts without "already running"
        p = self.producer()
        self.connect(c, p)

    def test_close_leaves_a_segment_that_replaced_ours_alone(self):
        for d in ("a", "b"):
            os.mkdir(os.path.join(self.tmp.name, d))
            self.own_files.add(d)
        p1 = self.producer(worker=0, lock_dir=os.path.join(self.tmp.name, "a"))
        # Misconfigured twin with the same worker id and generation: its sweep removes p1's name and
        # it creates a new file under that name.
        p2 = self.producer(worker=0, lock_dir=os.path.join(self.tmp.name, "b"), generation=p1.generation)
        self.assertEqual(p2.segment_name, p1.segment_name)
        p1.close()
        self.assertTrue((SHM_DIR / p2.segment_name).exists())  # p1 did not delete p2's live segment
        c = self.consumer()
        self.connect(c, p2)
        self.send(p2, 0, 0)
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 0, 0))
        c.release(f.slot)


# ---------------------------------------------------------------------------------- child roles
def _role_storm_producer(cfg, commands, emit):
    """Channel threads publishing as fast as the ring allows until the process is killed."""
    shape = tuple(cfg["shape"])
    producer = ShmProducer(cfg["socket"], cfg["instance"], cfg["worker"], shape, cfg["n_slots"], reconnect_max_s=0.1)
    emit({"ready": True, "pid": os.getpid(), "segment": producer.segment_name, "generation": producer.generation,
          "stale_unlinked": producer.stale_unlinked})
    stop = threading.Event()

    def run(idx, cid):
        seq = 0
        while not stop.is_set():
            lease = producer.acquire()
            if lease is None:
                time.sleep(0.0002)
                continue
            fill(lease.array, idx, seq)
            producer.publish(lease, make_meta(idx, seq, cid, shape))
            seq += 1

    threads = []
    try:
        while True:
            cmd = commands.get()
            if cmd["op"] == "go":
                threads = [threading.Thread(target=run, args=(int(i), str(c)), daemon=True) for i, c in cfg["channels"]]
                for t in threads:
                    t.start()
                emit({"started": True})
            elif cmd["op"] in ("close", "eof"):
                stop.set()
                for t in threads:
                    t.join(5)
                producer.close()
                emit({"closed": True})
                return
    finally:
        stop.set()
        producer.close()


def _role_half_write(cfg, commands, emit):
    """Publishes ``count`` frames, then stops in the middle of writing the next one."""
    shape = tuple(cfg["shape"])
    producer = ShmProducer(cfg["socket"], cfg["instance"], cfg["worker"], shape, cfg["n_slots"], reconnect_max_s=0.1)
    try:
        if not producer.wait_connected(10):
            raise RuntimeError(f"not connected: {producer.last_error}")
        for seq in range(cfg["count"]):
            lease = producer.acquire()
            fill(lease.array, 0, seq)
            producer.publish(lease, make_meta(0, seq, "cam00", shape))
        lease = producer.acquire()
        lease.array.reshape(-1)[: lease.array.size // 2] = 77  # half of the next frame
        emit({"mid_write": True, "slot": lease.slot, "pid": os.getpid(), "segment": producer.segment_name})
        while commands.get()["op"] not in ("close", "eof"):
            pass
        producer.abandon(lease)
    finally:
        producer.close()
    emit({"closed": True})


def _role_idle_producer(cfg, commands, emit):
    """A producer whose consumer never exists: only its segment matters."""
    producer = ShmProducer(cfg["socket"], cfg["instance"], cfg["worker"], tuple(cfg["shape"]), cfg["n_slots"],
                           lock_dir=cfg["lock_dir"], reconnect_max_s=5.0)
    try:
        stride, offset, size = producer._layout
        emit({"ready": True, "pid": os.getpid(), "segment": producer.segment_name, "generation": producer.generation,
              "layout": [stride, offset, size]})
        while commands.get()["op"] not in ("close", "eof"):
            pass
    finally:
        producer.close()
    emit({"closed": True})


class _Counter(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.n = 0

    def emit(self, record):
        self.n += 1


def _role_fd_starved_consumer(cfg, commands, emit):
    """A consumer whose process runs out of file descriptors while producers knock."""
    counter = _Counter()
    logging.getLogger("qsentry.transport.shm").addHandler(counter)
    consumer = ShmConsumer(cfg["socket"], cfg["instance"], tuple(cfg["shape"]))
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    highest = max(int(fd) for fd in os.listdir("/proc/self/fd"))
    resource.setrlimit(resource.RLIMIT_NOFILE, (highest + 3, hard))  # room for two more descriptors
    emit({"ready": True})
    try:
        commands.get()  # the test has opened its connections
        # CPU of this thread only: numpy's OpenBLAS threads spin for about a second after start-up.
        cpu0, t0 = time.thread_time(), time.monotonic()
        while time.monotonic() - t0 < 1.0:
            consumer.receive(0.2)
        cpu = time.thread_time() - cpu0
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        emit({"cpu_s": cpu, "warnings": counter.n, "accept_errors": consumer.stats.accept_errors})
        while True:
            try:
                cmd = commands.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd is not None and cmd["op"] in ("close", "eof"):
                break
            f = consumer.receive(0.01)
            if f is not None:
                consumer.release(f.slot)
                f = None
        stats = consumer.stats.as_dict()
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        consumer.close()
    emit({"closed": True, "stats": stats})


_ROLES = {"storm_producer": _role_storm_producer, "half_write": _role_half_write,
          "idle_producer": _role_idle_producer, "fd_starved_consumer": _role_fd_starved_consumer}


# ---------------------------------------------------------------------------------- multi-process
class AdversarialMultiProcessTests(MultiProcessCase):
    def big_consumer(self, events) -> ShmConsumer:
        c = ShmConsumer(self.sock, self.instance, BIG, on_event=events.append)
        self._objs.append(c)
        return c

    def test_sigkill_in_the_middle_of_a_publish_storm(self):
        events = []
        c = self.big_consumer(events)
        rng = random.Random(20261126)
        previous = None
        totals = defaultdict(int)
        for round_no in range(3):
            child = self.start("storm_producer", module=_MODULE, worker=0, n_slots=8, shape=list(BIG),
                               channels=[[i, f"cam{i:02d}"] for i in range(4)])
            ready = child.message(15)
            if previous is not None:  # the restarted worker removes the killed one's segment
                self.assertEqual(ready["stale_unlinked"], [previous["segment"]])
                self.assertEqual(ready["generation"], previous["generation"] + 1)
            self.pump_until(c, lambda: c.n_slots == 8, 10)
            child.call("go")
            seen = defaultdict(list)
            bad = []
            held = None

            def check(f):
                nonlocal held
                m = f.meta
                if m != make_meta(m.channel_idx, m.seq, m.channel_id, BIG) or not intact(f.array, m.channel_idx, m.seq):
                    bad.append((m.channel_idx, m.seq))
                seen[m.channel_idx].append(m.seq)
                if held is None and len(seen[m.channel_idx]) > 20:
                    held = f  # keep one frame across the kill
                else:
                    c.release(f.slot)

            pump_for(c, rng.uniform(0.15, 0.5), check)
            # Every channel takes part in the storm before the kill. On a single CPU the producer's
            # four channel threads share one core and one GIL, and one of them could go through a
            # whole window with 0 or 8 frames while another sent 1,800 (min(totals) 8-24 in 7 of 10
            # runs; 8 of 10 on the base tree): keep pumping, bounded, until each channel has sent
            # more than 10 frames in this round (up to 9 s on one CPU, 0 s on eight). The threads
            # are still publishing when it is killed.
            self.pump_until(c, lambda: all(len(seen[i]) > 10 for i in range(4)), 30, check)
            self.assertIsNotNone(held)
            child.kill()  # its threads are writing frames and sending PUBLISH records
            self.pump_until(c, lambda: events[-1].kind == "lost", 5, check)
            pump_for(c, 0.05, check)
            m = held.meta
            self.assertTrue(intact(held.array, m.channel_idx, m.seq))  # still mapped, untouched
            c.release(held.slot)
            held = None
            self.pump_until(c, lambda: c.mapped_segments() == 0, 2)
            self.assertEqual(bad, [])
            for ch, seqs in seen.items():
                self.assertEqual(seqs, sorted(set(seqs)), f"channel {ch} out of order")
                totals[ch] += len(seqs)
            self.assertTrue((SHM_DIR / ready["segment"]).exists())  # the killed producer could not unlink it
            previous = ready
        self.assertEqual([e.kind for e in events], ["connected", "lost"] * 3)
        self.assertEqual((c.stats.protocol_errors, c.stats.publish_gaps, c.stats.bad_releases), (0, 0, 0))
        self.assertGreater(min(totals.values()), 30)
        # Nobody restarts the last one: the supervisor's sweep removes its segment and lock file.
        self.assertEqual(sweep_segments(self.instance, self.tmp.name), [previous["segment"]])

    def test_held_frames_never_change_while_rings_are_reused(self):
        """Three producer processes reuse 4-slot rings as fast as they can while this consumer holds
        up to six frames and releases them in random order. Every frame is checked byte for byte
        when it arrives and again just before its release: a slot rewritten while held would show."""
        shape = (96, 128, 3)
        events = []
        c = ShmConsumer(self.sock, self.instance, shape, on_event=events.append)
        self._objs.append(c)
        children = [self.start("storm_producer", module=_MODULE, worker=w, n_slots=4, shape=list(shape),
                               channels=[[w * 4 + i, f"cam{w * 4 + i:02d}"] for i in range(4)]) for w in range(3)]
        for child in children:
            child.message(15)
        self.pump_until(c, lambda: c.n_slots == 12, 10)
        for child in children:
            child.call("go")
        rng = random.Random(11)
        held, bad, last = [], [], {}
        checked = 0
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            f = c.receive(0.005)
            if f is None:
                continue
            m = f.meta
            if m != make_meta(m.channel_idx, m.seq, m.channel_id, shape) or not intact(f.array, m.channel_idx, m.seq):
                bad.append(("on receive", m.channel_idx, m.seq))
            if last.get(m.channel_idx, -1) >= m.seq:
                bad.append(("order", m.channel_idx, m.seq))
            last[m.channel_idx] = m.seq
            held.append(f)
            f = None
            keep = rng.randint(0, 6)
            while len(held) > keep:
                g = held.pop(rng.randrange(len(held)))
                if not intact(g.array, g.meta.channel_idx, g.meta.seq):
                    bad.append(("before release", g.meta.channel_idx, g.meta.seq))
                c.release(g.slot)
                checked += 1
        for g in held:
            self.assertTrue(intact(g.array, g.meta.channel_idx, g.meta.seq))
            c.release(g.slot)
        held = g = None
        for child in children:
            self.assertTrue(child.call("close", pump=lambda: pump_for(c, 0.002))["closed"])
        self.pump_until(c, lambda: [e.kind for e in events].count("closed") == 3, 5, lambda f: c.release(f.slot))
        self.assertEqual(bad, [])
        self.assertGreater(checked, 1000)
        self.assertEqual(len(last), 12)
        self.assertEqual((c.stats.protocol_errors, c.stats.publish_gaps, c.stats.bad_releases), (0, 0, 0))
        logging.getLogger(__name__).info("slot reuse: %d frames checked twice, %d releases", checked,
                                         c.stats.released)

    def test_sigkill_in_the_middle_of_a_frame_write(self):
        events = []
        c = ShmConsumer(self.sock, self.instance, SHAPE_MP, on_event=events.append)
        self._objs.append(c)
        child = self.start("half_write", module=_MODULE, worker=0, n_slots=4, count=2)
        got = []

        def hold():  # keep every frame: nothing goes back to the producer before the kill
            f = c.receive(0.002)
            if f is not None:
                got.append(f)

        msg = child.message(15, pump=hold)
        self.assertTrue(msg["mid_write"])
        end = time.monotonic() + 5
        while len(got) < 2:  # both complete frames handed out (queued ones are discarded at the kill)
            hold()
            self.assertLess(time.monotonic(), end)
        child.kill()
        self.pump_until(c, lambda: events[-1].kind == "lost", 5, lambda f: got.append(f))
        self.assertEqual([f.meta.seq for f in got], [0, 1])  # the half-written frame never arrives
        for f in got:
            self.assertTrue(intact(f.array, 0, f.meta.seq))
            self.assertNotEqual(f.slot & 0xFFFF, msg["slot"])
            c.release(f.slot)
        del got, f
        self.pump_until(c, lambda: c.mapped_segments() == 0, 2)
        self.assertEqual(sweep_segments(self.instance, self.tmp.name), [msg["segment"]])

    def test_hello_for_another_process_segment_is_rejected(self):
        c = self.consumer()
        nowhere = os.path.join(self.tmp.name, "nowhere.sock")
        child = self.start("idle_producer", module=_MODULE, socket=nowhere, worker=6, n_slots=2,
                           lock_dir=self.tmp.name)
        ready = child.message(15)
        stride, offset, size = ready["layout"]
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(raw.close)
        raw.connect(self.sock)
        raw.send(hello_bytes(worker=6, generation=ready["generation"], pid=os.getpid(), n_slots=2, shape=SHAPE_MP,
                             stride=stride, offset=offset, size=size, instance=self.instance,
                             segment=ready["segment"]))
        reply = reply_of(raw, c)
        self.assertEqual(reply[:1], bytes((shm_mod._T_REJECT,)))
        self.assertIn(f"created by pid {ready['pid']}".encode(), reply)
        self.assertEqual((c.mapped_segments(), c.stats.producers_connected), (0, 0))

    def test_restarted_worker_while_frames_of_the_killed_one_are_held(self):
        events = []
        c = self.consumer(on_event=events.append)
        p1 = self.start("producer", module=_MULTIPROC, worker=0, n_slots=8, channels=[[0, "cam00"]])
        first = p1.message(15)
        self.pump_until(c, lambda: c.n_slots == 8, 10)
        self.assertEqual(p1.call("publish", count=5)["published"], {"0": 5})
        held = [c.receive(2.0), c.receive(2.0)]  # slots 0 and 1, kept across the restart
        self.assertEqual([f.meta.seq for f in held], [0, 1])
        p1.kill()
        # Restart before the consumer has polled again: the old EOF and the new HELLO are both waiting.
        p2 = self.start("producer", module=_MULTIPROC, worker=0, n_slots=8, channels=[[0, "cam00"]])
        second = p2.message(15)
        self.assertEqual(second["stale_unlinked"], [first["segment"]])
        time.sleep(0.2)
        self.assertEqual([e.kind for e in events], ["connected"])  # nothing polled since the kill
        self.pump_until(c, lambda: len(events) == 3, 10)
        self.assertTrue(wait_until(lambda: p2.call("stats")["connected"], 5))  # WELCOME processed
        st = p2.call("stats")
        self.assertEqual((st["stats"]["connects"], st["stats"]["rejects"]), (1, 0))  # served at once
        self.assertEqual([e.kind for e in events], ["connected", "lost", "connected"])
        self.assertEqual(events[1].info.discarded, 3)
        self.assertEqual(p2.call("publish", count=4)["published"], {"0": 4})  # p2 writes its slots 0..3
        fresh = []
        self.pump_until(c, lambda: len(fresh) == 4, 5, fresh.append)
        self.assertEqual([f.meta.seq for f in fresh], [0, 1, 2, 3])
        for f in fresh:
            self.assertTrue(intact(f.array, 0, f.meta.seq))
        for f in held:
            self.assertTrue(intact(f.array, 0, f.meta.seq))  # the killed worker's frames are untouched
        (latest,) = c.producers()
        self.assertEqual((latest.generation, latest.state), (second["generation"], "active"))
        self.assertEqual(c.mapped_segments(), 2)
        for f in fresh + held:
            c.release(f.slot)
        del fresh, held, f
        self.pump_until(c, lambda: c.mapped_segments() == 1, 2)
        self.assertTrue(p2.call("close", drain_s=5.0, pump=lambda: c.receive(0.002))["drained"])

    def test_consumer_killed_while_the_producer_waits_for_a_slot(self):
        c1 = self.start("consumer", module=_MULTIPROC, auto_release=False)
        c1.message(15)
        p = self.producer(n_slots=2, wait_for_slot_s=None)  # video-clock mode
        self.assertTrue(p.wait_connected(10))
        for seq in range(2):
            lease = p.acquire()
            fill(lease.array, 0, seq)
            p.publish(lease, make_meta(0, seq, "cam00", SHAPE_MP))
        self.assertEqual(self.collect(c1, 2), [[0, 0, True], [0, 1, True]])
        got = []
        waiter = threading.Thread(target=lambda: got.append(p.acquire()))
        waiter.start()
        time.sleep(0.1)
        self.assertTrue(waiter.is_alive())  # the ring is full and the consumer holds both frames
        c1.kill()
        waiter.join(3)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(got, [None])
        self.assertEqual((p.stats.reclaimed, p.stats.dropped_no_consumer, p.free_slots()), (2, 1, 2))
        c2 = self.start("consumer", module=_MULTIPROC, auto_release=True)
        c2.message(15)
        self.assertTrue(p.wait_connected(10))
        lease = p.acquire()
        fill(lease.array, 0, 2)
        p.publish(lease, make_meta(0, 2, "cam00", SHAPE_MP))
        self.assertEqual(self.collect(c2, 1), [[0, 2, True]])
        self.assertTrue(p.drain(5.0))
        p.close()
        c2.call("close")

    def test_accept_failing_for_lack_of_descriptors_does_not_spin(self):
        child = self.start("fd_starved_consumer", module=_MODULE)
        child.message(15)
        knocks = []
        for _ in range(10):
            raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            raw.connect(self.sock)  # completes in the listen backlog; accept() fails with EMFILE
            knocks.append(raw)
        result = child.call("flooded", timeout=20)
        for raw in knocks:
            raw.close()
        self.assertGreater(result["accept_errors"], 0)
        self.assertLessEqual(result["accept_errors"], 4)  # one per pause of 0.5 s, not a busy loop
        self.assertLess(result["cpu_s"], 0.05)
        self.assertLessEqual(result["warnings"], 2)
        p = self.producer(n_slots=2)  # once descriptors are available again, producers are served
        self.assertTrue(p.wait_connected(5))
        lease = p.acquire()
        fill(lease.array, 0, 0)
        p.publish(lease, make_meta(0, 0, "cam00", SHAPE_MP))
        self.assertTrue(p.drain(5.0))
        p.close()
        closed = child.call("close")
        self.assertEqual(closed["stats"]["received"], 1)


SHAPE_MP = (48, 64, 3)  # the frame shape of tests/integration/test_shm_multiproc.py


if __name__ == "__main__":
    _child_main(sys.argv[1:], _ROLES)
