"""Shared-memory transport, single process: wire format, naming, slot life cycle, failures.

Producer and consumer talk over a real Unix socket and real /dev/shm segments, as between
processes; the multi-process cases are in tests/integration/test_shm_multiproc.py. Every test
uses its own instance id and checks that it leaves nothing behind in /dev/shm.
"""

import dataclasses
import os
import socket
import stat
import struct
import tempfile
import threading
import time
import unittest
import uuid
from multiprocessing import shared_memory

import numpy as np

import tests  # noqa: F401  (sys.path, environment)
from qsentry.common.types import ResizeInfo, ResizeMode, SampleMeta
from qsentry.transport import shm as shm_mod
from qsentry.transport.base import FrameLease
from qsentry.transport.shm import (
    MAX_REPORT_BYTES, SHM_DIR, ShmConsumer, ShmProducer, ShmTransportError, list_segments, parse_segment_name,
    segment_name, sweep_segments,
)

SHAPE = (24, 32, 3)


def make_meta(channel_idx: int, seq: int, channel_id: str | None = None, shape=SHAPE) -> SampleMeta:
    h, w, _ = shape
    if channel_idx % 2:
        scale = w / 1920
        resize = ResizeInfo(ResizeMode.LETTERBOX, 1920, 1080, w, h, scale, scale, 0, (h - round(1080 * scale)) // 2)
    else:
        resize = ResizeInfo(ResizeMode.STRETCH, 1280, 720, w, h, w / 1280, h / 720)
    t = 1_700_000_000_000_000_000 + channel_idx * 1_000_000 + seq * 200_000_000
    return SampleMeta(
        channel_id=channel_id or f"cam{channel_idx:02d}", channel_idx=channel_idx, seq=seq, pts=seq * 3600 - 7,
        pts_s=seq * 0.2 + 1 / 3, t_recv_ns=t, t_capture_ns=t - 12_345,
        capture_source="recv" if seq % 3 else "rtcp_sr", t_sampled_ns=t + 777, resize=resize,
        keyframe=seq % 10 == 0, reorder_ns=seq % 4 * 40_000_000,
    )


def fill(arr: np.ndarray, channel_idx: int, seq: int) -> None:
    arr[...] = (channel_idx * 37 + seq * 11) % 251
    arr.reshape(-1)[:16] = np.frombuffer(struct.pack("<qq", channel_idx, seq), np.uint8)


def intact(arr: np.ndarray, channel_idx: int, seq: int) -> bool:
    flat = arr.reshape(-1)
    return (bytes(flat[:16]) == struct.pack("<qq", channel_idx, seq)
            and bool((flat[16:] == (channel_idx * 37 + seq * 11) % 251).all()))


def wait_until(pred, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.002)
    return pred()


class ShmCase(unittest.TestCase):
    def setUp(self):
        self.instance = "u" + uuid.uuid4().hex[:12]
        self.tmp = tempfile.TemporaryDirectory(prefix="qsshm")
        self.sock = os.path.join(self.tmp.name, "infer.sock")
        self.own_files: set[str] = set()  # files a test put into the run directory itself
        self._objs = []

    def tearDown(self):
        for obj in reversed(self._objs):
            obj.close()
        leftovers = sorted(n for n in os.listdir(SHM_DIR) if n.startswith(f"qs_{self.instance}_"))
        for name in leftovers:
            os.unlink(SHM_DIR / name)
        run_dir = sorted(set(os.listdir(self.tmp.name)) - self.own_files)
        self.tmp.cleanup()
        self.assertEqual(leftovers, [], "segments left in /dev/shm")
        self.assertEqual(run_dir, [], "socket or lock files left after a clean shutdown")

    def consumer(self, shape=SHAPE, **kw) -> ShmConsumer:
        c = ShmConsumer(self.sock, self.instance, shape, **kw)
        self._objs.append(c)
        return c

    def producer(self, worker=0, n_slots=4, shape=SHAPE, **kw) -> ShmProducer:
        kw.setdefault("reconnect_max_s", 0.1)
        p = ShmProducer(self.sock, self.instance, worker, shape, n_slots, **kw)
        self._objs.append(p)
        return p

    def connect(self, consumer, *producers, timeout=5.0):
        end = time.monotonic() + timeout
        while not all(p.connected for p in producers):
            self.assertIsNone(consumer.receive(0.005))
            self.assertLess(time.monotonic(), end, "producers did not connect")

    def send(self, producer, channel_idx, seq):
        lease = producer.acquire()
        self.assertIsNotNone(lease)
        fill(lease.array, channel_idx, seq)
        producer.publish(lease, make_meta(channel_idx, seq))


class NamingAndCodecTests(ShmCase):
    def test_segment_names(self):
        name = segment_name(self.instance, 12, 345)
        self.assertEqual(name, f"qs_{self.instance}_w12_g345")
        self.assertEqual(parse_segment_name(name), (name, self.instance, 12, 345))
        self.assertIsNone(parse_segment_name("psm_1234"))
        self.assertIsNone(parse_segment_name(f"qs_{self.instance}_w1_gx"))
        for bad in ("", "has_underscore", "a" * 33, "dash-ed", "üni"):
            with self.assertRaises(ValueError):
                segment_name(bad, 0, 1)
        with self.assertRaises(ValueError):
            segment_name(self.instance, -1, 1)

    def test_another_record_needs_another_protocol_number(self):
        self.assertEqual((shm_mod.PROTOCOL_VERSION, shm_mod._PUBLISH_FMT.size), (5, 125))

    def test_codec_round_trip_is_exact(self):
        codec = shm_mod._PublishCodec()
        cases = [make_meta(0, 0), make_meta(1, 7), make_meta(3, 123456, channel_id="카메라-1"),
                 dataclasses.replace(make_meta(2, 5), seq=2**62, pts=-(2**63), pts_s=-0.0, t_recv_ns=2**63 - 1,
                                     t_capture_ns=-(2**63), t_sampled_ns=0, reorder_ns=2**62)]
        for i, meta in enumerate(cases):
            msg = codec.encode(i, meta, 1000 + i, 42)
            slot, out, count, t_pub = codec.decode(msg)
            self.assertEqual((slot, count, t_pub), (i, 1000 + i, 42))
            self.assertEqual(out, meta)
            self.assertIs(out.resize.mode, meta.resize.mode)
            self.assertEqual(struct.pack("<d", out.pts_s), struct.pack("<d", meta.pts_s))  # bit-exact
        a = codec.decode(codec.encode(0, make_meta(0, 1), 1, 0))[1]
        b = codec.decode(codec.encode(1, make_meta(0, 2), 2, 0))[1]
        self.assertIs(a.resize, b.resize)  # repeated geometry is shared, not rebuilt

    def test_codec_rejects_malformed_records(self):
        codec = shm_mod._PublishCodec()
        msg = codec.encode(0, make_meta(0, 1), 1, 0)
        for bad in (msg[:10], msg[:-1], msg + b"x"):
            with self.assertRaises(shm_mod._ProtocolError):
                codec.decode(bad)
        size = shm_mod._PUBLISH_FMT.size
        bad_mode = msg[:2] + bytes([9]) + msg[3:]
        with self.assertRaises(shm_mod._ProtocolError):
            codec.decode(bad_mode)
        with self.assertRaises(ValueError):
            codec.encode(0, make_meta(0, 1, channel_id="x" * 300), 1, 0)
        self.assertGreater(len(msg), size)

    def test_codec_carries_every_field(self):
        self.assertEqual(tuple(f.name for f in dataclasses.fields(SampleMeta)), shm_mod.CODEC_FIELDS["SampleMeta"])
        self.assertEqual(tuple(f.name for f in dataclasses.fields(ResizeInfo)), shm_mod.CODEC_FIELDS["ResizeInfo"])


class SlotLifeCycleTests(ShmCase):
    def test_round_trip_metadata_content_and_release(self):
        c = self.consumer()
        p = self.producer(n_slots=4)
        self.connect(c, p)
        st = os.stat(SHM_DIR / p.segment_name)
        self.assertEqual(stat.S_IMODE(st.st_mode), 0o660)
        self.assertEqual(stat.S_IMODE(os.stat(self.sock).st_mode), 0o660)
        for seq in range(3):
            self.send(p, 0, seq)
        self.assertEqual((p.in_flight(), p.free_slots()), (3, 1))
        for seq in range(3):
            f = c.receive(1.0)
            self.assertEqual(f.meta, make_meta(0, seq))
            self.assertEqual(f.array.shape, SHAPE)
            self.assertFalse(f.array.flags.writeable)
            self.assertTrue(intact(f.array, 0, seq))
            c.release(f.slot)
        self.assertTrue(wait_until(lambda: p.free_slots() == 4))
        self.assertEqual((p.stats.published, p.stats.released, c.stats.received, c.stats.released), (3, 3, 3, 3))
        self.assertIsNone(c.receive(0.0))

    def test_full_ring_drops_and_held_frames_stay_intact(self):
        c = self.consumer()
        p = self.producer(n_slots=2)
        self.connect(c, p)
        self.send(p, 0, 0)
        self.send(p, 0, 1)
        self.assertIsNone(p.acquire())
        self.assertIsNone(p.acquire())
        self.assertEqual(p.stats.dropped_no_slot, 2)
        first, second = c.receive(1.0), c.receive(1.0)
        c.release(first.slot)
        self.assertTrue(wait_until(lambda: p.free_slots() == 1))
        self.send(p, 0, 2)  # reuses the released slot while `second` is still held
        self.assertTrue(intact(second.array, 0, 1))
        third = c.receive(1.0)
        self.assertEqual(third.meta.seq, 2)
        self.assertTrue(intact(third.array, 0, 2))
        self.assertEqual(p.stats.max_queue_depth, 2)
        c.release(second.slot)
        c.release(third.slot)
        self.assertTrue(wait_until(lambda: p.free_slots() == 2))

    def test_abandon_and_misuse(self):
        c = self.consumer()
        p = self.producer(n_slots=2)
        self.connect(c, p)
        lease = p.acquire()
        p.abandon(lease)
        self.assertEqual(p.free_slots(), 2)
        with self.assertRaises(ValueError):
            p.abandon(lease)
        with self.assertRaises(ValueError):
            p.publish(FrameLease(slot=1, array=lease.array), make_meta(0, 0))
        with self.assertRaises(NotImplementedError):
            p.receive(0.1)
        with self.assertRaises(NotImplementedError):
            c.acquire()

    def test_bad_and_stale_releases_are_counted_not_forwarded(self):
        c = self.consumer()
        p = self.producer(n_slots=2)
        self.connect(c, p)
        self.send(p, 0, 0)
        f = c.receive(1.0)
        c.release(f.slot)
        c.release(f.slot)  # double release
        c.release((999 << 16) | 0)  # a token never handed out
        self.assertEqual((c.stats.released, c.stats.bad_releases, c.stats.stale_releases), (1, 2, 0))
        self.assertTrue(wait_until(lambda: p.free_slots() == 2))
        self.assertEqual(p.stats.bad_releases, 0)
        c.close()
        c.release(f.slot)  # after close
        self.assertEqual((c.stats.bad_releases, c.stats.stale_releases), (2, 1))

    def test_two_producers_get_their_own_slots_back(self):
        c = self.consumer()
        p0, p1 = self.producer(worker=0, n_slots=3), self.producer(worker=1, n_slots=3)
        self.connect(c, p0, p1)
        for seq in range(3):
            self.send(p0, 0, seq)
            self.send(p1, 1, seq)
        seen = {0: [], 1: []}
        for _ in range(6):
            f = c.receive(1.0)
            self.assertTrue(intact(f.array, f.meta.channel_idx, f.meta.seq))
            seen[f.meta.channel_idx].append(f.meta.seq)
            c.release(f.slot)
        self.assertEqual(seen, {0: [0, 1, 2], 1: [0, 1, 2]})
        self.assertTrue(wait_until(lambda: p0.free_slots() == 3 and p1.free_slots() == 3))
        self.assertEqual((p0.stats.released, p1.stats.released), (3, 3))
        self.assertEqual(c.n_slots, 6)
        self.assertEqual(sorted(i.worker_id for i in c.producers()), [0, 1])

    def test_wait_for_slot_instead_of_dropping(self):
        c = self.consumer()
        p = self.producer(n_slots=1, wait_for_slot_s=None)  # video-clock mode
        self.connect(c, p)
        self.send(p, 0, 0)
        got = []
        waiter = threading.Thread(target=lambda: got.append(p.acquire()))
        waiter.start()
        time.sleep(0.1)
        self.assertTrue(waiter.is_alive())  # waiting, not dropping
        f = c.receive(1.0)
        c.release(f.slot)
        waiter.join(2)
        self.assertFalse(waiter.is_alive())
        self.assertIsNotNone(got[0])
        fill(got[0].array, 0, 1)
        p.publish(got[0], make_meta(0, 1))
        self.assertEqual(p.stats.dropped_no_slot, 0)
        waiter = threading.Thread(target=lambda: got.append(p.acquire()))
        waiter.start()
        time.sleep(0.05)
        c.close()  # a waiter gives up when the consumer goes away
        waiter.join(2)
        self.assertIsNone(got[-1])
        self.assertEqual((p.stats.dropped_no_consumer, p.stats.dropped_no_slot), (1, 0))

    def test_bounded_wait_for_slot(self):
        c = self.consumer()
        p = self.producer(n_slots=1, wait_for_slot_s=0.05)
        self.connect(c, p)
        self.send(p, 0, 0)
        t0 = time.monotonic()
        self.assertIsNone(p.acquire())
        self.assertGreaterEqual(time.monotonic() - t0, 0.045)
        self.assertEqual(p.stats.dropped_no_slot, 1)

    def test_drain_waits_for_the_consumer(self):
        c = self.consumer()
        p = self.producer(n_slots=2)
        self.connect(c, p)
        self.send(p, 0, 0)
        self.assertFalse(p.drain(0.05))
        f = c.receive(1.0)
        c.release(f.slot)
        self.assertTrue(p.drain(2.0))

    def test_full_size_frames_are_page_aligned(self):
        shape = (640, 640, 3)
        c = self.consumer(shape=shape)
        p = self.producer(n_slots=2, shape=shape)
        self.connect(c, p)
        self.assertEqual(os.stat(SHM_DIR / p.segment_name).st_size, 4096 + 2 * 640 * 640 * 3)
        lease = p.acquire()
        lease.array[...] = 200
        p.publish(lease, make_meta(0, 0, shape=shape))
        f = c.receive(1.0)
        self.assertEqual(f.array.ctypes.data % 4096, 0)
        self.assertTrue((f.array == 200).all())
        c.release(f.slot)


class ConnectionTests(ShmCase):
    def test_producer_started_before_consumer(self):
        p = self.producer()
        self.assertIsNone(p.acquire())
        self.assertEqual(p.stats.dropped_no_consumer, 1)
        self.assertTrue(wait_until(lambda: p.last_error is not None))
        self.assertIn("not reachable", p.last_error)
        c = self.consumer()
        self.connect(c, p)
        self.send(p, 0, 0)
        f = c.receive(1.0)
        self.assertEqual(f.meta.seq, 0)
        c.release(f.slot)

    def test_shape_mismatch_is_rejected(self):
        c = self.consumer()
        p = self.producer(shape=(16, 16, 3))
        end = time.monotonic() + 5
        while c.stats.rejected == 0 and time.monotonic() < end:
            c.receive(0.01)
        self.assertEqual(c.stats.rejected, 1)
        self.assertTrue(wait_until(lambda: p.stats.rejects >= 1))
        self.assertFalse(p.connected)
        self.assertIn("frame shape", p.last_error)
        self.assertEqual(c.mapped_segments(), 0)

    def test_consumer_close_reclaims_slots_and_producer_reconnects(self):
        c1 = self.consumer()
        p = self.producer(n_slots=3)
        self.connect(c1, p)
        self.send(p, 0, 0)
        self.send(p, 0, 1)
        held = c1.receive(1.0)  # handed out, never released
        self.assertIsNotNone(held)
        del held
        c1.close()
        self.assertTrue(wait_until(lambda: not p.connected and p.free_slots() == 3))
        self.assertEqual(p.stats.reclaimed, 2)
        self.assertIsNone(p.acquire())
        self.assertFalse(os.path.exists(self.sock))
        c2 = self.consumer()
        self.connect(c2, p)
        self.send(p, 0, 2)
        f = c2.receive(1.0)
        self.assertEqual(f.meta.seq, 2)
        self.assertTrue(intact(f.array, 0, 2))
        c2.release(f.slot)
        self.assertEqual(p.stats.connects, 2)

    def test_producer_close_with_frames_held_and_queued(self):
        events = []
        c = self.consumer(on_event=events.append)
        p = self.producer(n_slots=4)
        self.connect(c, p)
        for seq in range(3):
            self.send(p, 0, seq)
        held = c.receive(1.0)
        self.assertEqual(c.pending(), 2)
        segment = p.segment_name
        p.close()
        self.assertFalse((SHM_DIR / segment).exists())  # unlinked; the consumer keeps its mapping
        self.assertIsNone(c.receive(0.05))  # the queued two are discarded
        self.assertEqual([e.kind for e in events], ["connected", "closed"])
        info = events[-1].info
        self.assertEqual((info.state, info.discarded, info.last_seq), ("closed", 2, {0: 2}))
        self.assertTrue(intact(held.array, 0, 0))  # still mapped and unchanged
        self.assertEqual(c.mapped_segments(), 1)
        c.release(held.slot)
        del held
        self.assertTrue(wait_until(lambda: c.receive(0.01) is None and c.mapped_segments() == 0))
        self.assertEqual((c.stats.discarded, c.stats.producers_closed, c.stats.producers_lost), (2, 1, 0))

    def test_protocol_violation_quarantines_until_held_frames_are_released(self):
        events = []
        c = self.consumer(on_event=events.append)
        p = self.producer(n_slots=4)
        self.connect(c, p)
        self.send(p, 0, 0)
        held = c.receive(1.0)
        self.send(p, 0, 1)
        dup = p._codec.encode(held.slot & 0xFFFF, make_meta(0, 9), 99, 0)
        p._sock.send(dup)  # a buggy producer re-publishing a slot the consumer still reads
        self.assertIsNone(c.receive(0.05))
        self.assertEqual([e.kind for e in events], ["connected", "quarantined"])
        self.assertEqual((c.stats.protocol_errors, c.stats.discarded), (1, 1))
        # The socket stays open while `held` is out, so the producer cannot reuse that slot.
        self.assertTrue(p.connected)
        self.assertTrue(intact(held.array, 0, 0))
        c.release(held.slot)
        del held
        self.assertTrue(wait_until(lambda: p.stats.disconnects == 1))
        self.assertEqual(p.stats.reclaimed, 2)
        self.connect(c, p)  # it reconnects as a new connection
        self.assertEqual([e.kind for e in events][-1], "connected")
        self.send(p, 0, 2)
        f = c.receive(1.0)
        self.assertTrue(intact(f.array, 0, 2))
        c.release(f.slot)

    def test_connection_without_hello_is_closed(self):
        c = self.consumer(hello_timeout_s=0.1)
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.addCleanup(raw.close)
        raw.connect(self.sock)
        raw.setblocking(False)
        end = time.monotonic() + 5
        while True:
            self.assertIsNone(c.receive(0.02))
            try:
                data = raw.recv(100)
            except BlockingIOError:
                self.assertLess(time.monotonic(), end, "consumer kept a connection that sent no HELLO")
                continue
            self.assertEqual(data, b"")  # closed by the consumer
            break

    def test_reports_reach_the_consumer(self):
        c = self.consumer()
        p = self.producer()
        self.assertFalse(p.send_report(b"early"))
        self.connect(c, p)
        payload = b'{"channels": [{"channel_id": "cam00", "packets": 125}]}'
        self.assertTrue(p.send_report(payload))
        self.assertTrue(p.send_report(b"x" * MAX_REPORT_BYTES))
        # Larger than one record: compressed into REPORT_PART records (P2R-09; it used to raise).
        self.assertTrue(p.send_report(b"x" * (MAX_REPORT_BYTES + 1)))
        self.assertTrue(p.send_report(payload))
        with self.assertRaises(TypeError):
            p.send_report(5)
        c.receive(0.05)
        (info,) = c.producers()
        self.assertEqual(info.report, payload)
        self.assertGreater(info.report_ns, 0)
        self.assertEqual((p.stats.reports_sent, p.stats.reports_split, c.stats.reports_joined), (4, 1, 1))

    def test_second_consumer_is_refused_and_stale_socket_replaced(self):
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        stale.bind(self.sock)
        stale.close()  # leaves the socket file behind, as a killed consumer does
        c = self.consumer()
        with self.assertRaises(ShmTransportError):
            ShmConsumer(self.sock, self.instance, SHAPE)
        p = self.producer()
        self.connect(c, p)

    def test_socket_path_that_is_not_a_socket_is_refused(self):
        with open(self.sock, "w") as fh:
            fh.write("not a socket")
        self.own_files.add("infer.sock")
        with self.assertRaises(ShmTransportError):
            ShmConsumer(self.sock, self.instance, SHAPE)


class StaleSegmentTests(ShmCase):
    def make_stale(self, worker, generation, size=4096):
        seg = shared_memory.SharedMemory(name=segment_name(self.instance, worker, generation), create=True,
                                         size=size, track=False)
        seg.close()  # never unlinked, like a producer killed with SIGKILL
        return seg.name

    def test_producer_unlinks_older_generations_of_its_worker_only(self):
        old = [self.make_stale(3, 5), self.make_stale(3, 7)]
        other = self.make_stale(4, 2)
        p = self.producer(worker=3)
        self.assertEqual(p.generation, 8)
        self.assertEqual(sorted(p.stale_unlinked), sorted(old))
        names = os.listdir(SHM_DIR)
        self.assertNotIn(old[0], names)
        self.assertNotIn(old[1], names)
        self.assertIn(other, names)
        self.assertIn(p.segment_name, names)
        # The supervisor's sweep removes the orphan of worker 4 but not the live producer's segment.
        self.assertEqual(sweep_segments(self.instance, self.tmp.name), [other])
        self.assertEqual([s.name for s in list_segments(self.instance)], [p.segment_name])

    def test_second_producer_for_the_same_worker_is_refused(self):
        p = self.producer(worker=0)
        with self.assertRaises(ShmTransportError):
            ShmProducer(self.sock, self.instance, 0, SHAPE, 4, lock_wait_s=0.1)
        self.assertTrue((SHM_DIR / p.segment_name).exists())

    def test_explicit_generation(self):
        self.make_stale(0, 9)
        p = self.producer(worker=0, generation=3)
        self.assertEqual(p.segment_name, segment_name(self.instance, 0, 3))
        self.assertEqual([s.name for s in list_segments(self.instance)], [p.segment_name])

    def test_insufficient_space_is_reported_before_creating(self):
        free = shm_mod._free_shm_bytes()
        n_slots = 256
        frame_bytes = 2 * free // n_slots  # twice what /dev/shm holds, so the pre-check always fires
        shape = (frame_bytes // 3 // 1024 + 1, 1024, 3)
        with self.assertRaises(ShmTransportError) as ctx:
            ShmProducer(self.sock, self.instance, 0, shape, n_slots)
        self.assertIn("MiB free", str(ctx.exception))
        self.assertEqual(list_segments(self.instance), [])


class ContractTests(ShmCase):
    """The FrameTransport contract additions of the pipeline review (design 5장): timed acquire,
    drop records, ``closed``, LIFO reuse, transport losses reported by ``publish``, and FEEDBACK."""

    def test_timed_acquire_waits_without_counting_a_drop(self):
        c = self.consumer()
        p = self.producer(n_slots=1)  # wait_for_slot_s=0: a plain acquire() drops at once
        t0 = time.monotonic()
        self.assertIsNone(p.acquire(timeout_s=0.1))  # no consumer yet: waits, counts nothing
        self.assertGreaterEqual(time.monotonic() - t0, 0.09)
        self.assertEqual((p.stats.dropped_no_consumer, p.stats.dropped_no_slot), (0, 0))
        got = []
        waiter = threading.Thread(target=lambda: got.append(p.acquire(timeout_s=5.0)))
        waiter.start()  # a timed acquire also waits for the consumer to connect
        self.connect(c, p)
        waiter.join(5)
        self.assertIsNotNone(got[0])
        self.assertIsNone(p.acquire(timeout_s=0.05))  # ring full: an expired wait is not a drop
        self.assertEqual(p.stats.dropped_no_slot, 0)
        self.assertIsNone(p.acquire(timeout_s=0.0))  # the non-blocking form is
        self.assertEqual(p.stats.dropped_no_slot, 1)
        p.abandon(got[0])
        t0 = time.monotonic()
        lease = p.acquire(timeout_s=1.0)  # a free slot is handed out at once
        self.assertIsNotNone(lease)
        self.assertLess(time.monotonic() - t0, 0.5)
        p.abandon(lease)
        self.assertFalse(p.closed)

    def test_close_wakes_a_timed_acquire(self):
        c = self.consumer()
        p = self.producer(n_slots=1)
        self.connect(c, p)
        self.send(p, 0, 0)
        threading.Timer(0.05, p.close).start()
        t0 = time.monotonic()
        self.assertIsNone(p.acquire(timeout_s=5.0))
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertTrue(p.closed)

    def test_drop_record_reaches_the_consumer_without_a_slot(self):
        c = self.consumer()
        p = self.producer(n_slots=1)
        self.connect(c, p)
        self.send(p, 0, 0)
        self.assertIsNone(p.acquire())  # ring full
        self.assertTrue(p.publish_drop(make_meta(0, 1)))  # the sample keeps its number
        first, drop = c.receive(1.0), c.receive(1.0)
        self.assertEqual((first.meta.seq, drop.meta), (0, make_meta(0, 1)))
        self.assertEqual((drop.array, drop.slot), (None, None))
        c.release(first.slot)
        self.assertEqual((c.stats.published, c.stats.received, c.stats.drop_records, c.held()), (1, 1, 1, 0))
        self.assertEqual(c.producers()[0].last_seq, {0: 1})
        self.assertEqual((p.stats.drop_records, p.stats.published), (1, 1))
        c.close()
        self.assertTrue(wait_until(lambda: not p.connected))
        self.assertFalse(p.publish_drop(make_meta(0, 2)))
        self.assertEqual(p.stats.drop_records_lost, 1)

    def test_publish_reports_a_lost_sample(self):
        c = self.consumer()
        p = self.producer(n_slots=2)
        self.connect(c, p)
        lease = p.acquire()
        fill(lease.array, 0, 0)
        self.assertTrue(p.publish(lease, make_meta(0, 0)))
        lease = p.acquire()
        c.close()
        self.assertTrue(wait_until(lambda: not p.connected))
        self.assertFalse(p.publish(lease, make_meta(0, 1)))  # ChannelRunner counts dropped_transport
        self.assertEqual((p.stats.dropped_disconnected, p.free_slots()), (1, 2))

    def test_free_slots_are_reused_last_in_first_out(self):
        c = self.consumer()
        p = self.producer(n_slots=8)
        self.connect(c, p)
        used = set()
        for seq in range(50):
            lease = p.acquire()
            used.add(lease.slot)
            fill(lease.array, 0, seq)
            p.publish(lease, make_meta(0, seq))
            f = c.receive(1.0)
            self.assertTrue(intact(f.array, 0, seq))
            c.release(f.slot)
            self.assertTrue(wait_until(lambda: p.free_slots() == 8))
        self.assertEqual(used, {0})

    def test_feedback_reaches_the_producer(self):
        got = []
        c = self.consumer()
        p0 = self.producer(worker=0, on_feedback=got.append)
        p1 = self.producer(worker=1, on_feedback=lambda payload: 1 / 0)  # a broken callback
        self.connect(c, p0, p1)
        self.assertTrue(c.send_feedback(0, b'{"0":[1,2,3,4]}'))
        self.assertTrue(c.send_feedback(1, b"x"))
        self.assertFalse(c.send_feedback(7, b"x"))  # no such worker
        self.assertTrue(wait_until(lambda: got == [b'{"0":[1,2,3,4]}'] and p1.stats.feedback_errors == 1))
        self.assertEqual((p0.feedback, p0.stats.feedback_received, p1.stats.feedback_received), (got[0], 1, 1))
        self.assertTrue(p1.connected)  # the callback's exception did not end the connection
        self.send(p1, 3, 0)
        f = c.receive(1.0)
        self.assertEqual(f.meta.seq, 0)
        c.release(f.slot)
        self.assertEqual((c.stats.feedback_sent, c.stats.feedback_dropped), (2, 1))
        with self.assertRaises(ValueError):
            c.send_feedback(0, b"x" * (MAX_REPORT_BYTES + 1))

    def test_orphan_worker_lock_files_are_swept(self):
        p = self.producer(worker=0)
        orphan = os.path.join(self.tmp.name, f"qs_{self.instance}_w5.lock")
        foreign = os.path.join(self.tmp.name, "qs_other_w1.lock")
        for path in (orphan, foreign):
            with open(path, "w") as fh:
                fh.write("123\n")
        self.own_files.add("qs_other_w1.lock")
        self.assertEqual(shm_mod.sweep_locks(self.instance, self.tmp.name), [f"qs_{self.instance}_w5.lock"])
        self.assertTrue(os.path.exists(p.lock_path))  # a live producer's lock is kept
        self.assertTrue(os.path.exists(foreign))
        os.unlink(foreign)
        self.own_files.discard("qs_other_w1.lock")


if __name__ == "__main__":
    unittest.main()
