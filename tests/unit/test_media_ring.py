"""PacketRing additions for the media worker: params_version, the lock and copy_from (MUST-06)."""

import threading
import time
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.ingest.packet_ring import PacketRing, RingPacket


def push_stream(ring, seconds=30, fps=25, gop=50, t0=0.0, size=100):
    for i in range(int(seconds * fps)):
        ring.push(RingPacket(i, i, t0 + i / fps, i % gop == 0, b"x" * size, i))


class CopyFromTests(unittest.TestCase):
    def test_params_version_defaults_to_zero(self):
        p = RingPacket(1, 1, 0.04, False, b"x", 0)  # positional construction stays valid
        self.assertEqual(p.params_version, 0)
        self.assertEqual(RingPacket(1, 1, 0.04, False, b"x", 0, 3).params_version, 3)

    def test_copy_starts_at_newest_keyframe_at_or_before(self):
        ring = PacketRing(keep_s=10)
        push_stream(ring)  # 0..29.96 s, keyframes every 2 s; ring holds [18, 29.96]
        pkts = ring.copy_from(25.0)
        self.assertTrue(pkts[0].keyframe)
        self.assertAlmostEqual(pkts[0].pts_s, 24.0)
        self.assertAlmostEqual(pkts[-1].pts_s, 29.96)
        self.assertEqual(len(pkts), 150)
        self.assertAlmostEqual(ring.copy_from(24.0)[0].pts_s, 24.0)  # a keyframe exactly at from_s
        self.assertAlmostEqual(ring.copy_from(23.99)[0].pts_s, 22.0)

    def test_copy_before_the_ring_starts_at_oldest_keyframe(self):
        ring = PacketRing(keep_s=10)
        push_stream(ring)
        oldest = ring.copy_from(None)
        self.assertTrue(oldest[0].keyframe)
        self.assertEqual(ring.copy_from(5.0)[0].pts_s, oldest[0].pts_s)  # shortfall visible to the caller
        self.assertEqual(len(oldest), len(ring.snapshot()))

    def test_copy_skips_leading_packets_before_the_first_keyframe(self):
        ring = PacketRing(keep_s=10)
        for i in range(5):  # a segment that starts mid-GOP
            ring.push(RingPacket(i, i, i / 25, False, b"p", i))
        for i in range(5, 100):
            ring.push(RingPacket(i, i, i / 25, i == 10 or i == 60, b"p", i))
        pkts = ring.copy_from(0.0)
        self.assertEqual(pkts[0].pts, 10)
        self.assertEqual(ring.copy_from(3.0)[0].pts, 60)

    def test_empty_and_keyframeless_rings(self):
        ring = PacketRing(keep_s=10)
        self.assertEqual(ring.copy_from(1.0), [])
        for i in range(10):
            ring.push(RingPacket(i, i, i / 25, False, b"p", i))
        self.assertEqual(ring.copy_from(0.1), [])

    def test_untimed_head(self):
        # RTSP: the first packet (a keyframe) carries no timestamp
        ring = PacketRing(keep_s=10)
        ring.push(RingPacket(None, None, None, True, b"k", 0))
        ring.push(RingPacket(None, None, None, False, b"p", 0))
        self.assertEqual(len(ring.copy_from(5.0)), 2)
        ring.push(RingPacket(2, 2, 0.08, False, b"p", 0))
        pkts = ring.copy_from(0.0)
        self.assertIsNone(pkts[0].pts_s)
        self.assertEqual(len(pkts), 3)

    def test_copy_is_a_snapshot_not_a_view(self):
        ring = PacketRing(keep_s=10)
        push_stream(ring, seconds=5)
        pkts = ring.copy_from(0.0)
        n = len(pkts)
        push_stream(ring, seconds=5, t0=5.0)
        self.assertEqual(len(pkts), n)

    def test_concurrent_push_and_copy(self):
        ring = PacketRing(keep_s=4)
        stop = threading.Event()
        errors = []

        def reader():
            while not stop.is_set():
                try:
                    pkts = ring.copy_from(None)
                    if pkts:
                        assert pkts[0].keyframe
                        times = [p.pts_s for p in pkts]
                        assert times == sorted(times)
                except Exception as exc:  # pragma: no cover - reported below
                    errors.append(exc)
                    return

        t = threading.Thread(target=reader)
        t.start()
        try:
            push_stream(ring, seconds=120, size=10)
        finally:
            stop.set()
            t.join(10)
        self.assertEqual(errors, [])

    def test_copy_lock_hold_time(self):
        # The channel thread waits at most for one copy. 10 s and 60 s of a 25 fps stream.
        for keep_s in (10, 60):
            ring = PacketRing(keep_s=keep_s)
            push_stream(ring, seconds=keep_s + 3, size=10)
            n = 200
            t0 = time.perf_counter()
            for _ in range(n):
                ring.copy_from(1e9)  # worst case: from the newest keyframe scanning the whole index
                ring.copy_from(None)  # largest copy
            per_us = (time.perf_counter() - t0) / (2 * n) * 1e6
            print(f"\ncopy_from ({keep_s} s ring, {len(ring)} packets): {per_us:.1f} us per call")
            self.assertLess(per_us, 500.0)

    def test_push_cost_with_lock(self):
        ring = PacketRing(keep_s=10)
        n = 25 * 120
        t0 = time.perf_counter()
        push_stream(ring, seconds=120, size=10)
        per_us = (time.perf_counter() - t0) / n * 1e6
        print(f"\npush with lock: {per_us:.2f} us per packet (includes RingPacket creation)")
        self.assertLess(per_us, 50.0)


if __name__ == "__main__":
    unittest.main()
