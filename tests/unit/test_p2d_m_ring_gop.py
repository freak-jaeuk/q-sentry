"""Decision P2D-12 (c'), ring side: per ring generation (timeline) the packet ring
keeps the time of its first keyframe and a history of its longest keyframe interval, also after the
packets are evicted and after the timeline closed, so that a clip's ``gop_s`` and the evicted part of
its pre-roll shortfall depend on PTS only.

* ``PacketRing.first_key_time(generation)``: the first keyframe entered into the generation's
  keyframe index (not the first pushed timestamp: packets before it cannot start a clip).
* ``PacketRing.gop_until(generation, t_s)``: the longest interval between consecutive timed
  keyframes among those at or before ``t_s`` (None before the second one).
"""

import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.ingest.packet_ring import PacketRing, RingPacket


def pkt(t, key=False, size=10):
    """A packet at media time ``t`` (None: untimed) in ms ticks."""
    return RingPacket(None if t is None else int(round(t * 1000)), None, t, key, b"x" * size, 0)


def push_stream(ring, keys, step=0.5, end=None, start=None):
    """Packets every ``step`` s from ``start`` (default: the first keyframe) to ``end`` (default:
    the last keyframe); the ones at the times in ``keys`` are keyframes."""
    keys = [round(k, 6) for k in keys]
    t = keys[0] if start is None else start
    stop = keys[-1] if end is None else end
    marks = set(keys)
    times = sorted({round(t + i * step, 6) for i in range(int(round((stop - t) / step)) + 1)} | marks)
    for x in times:
        if x >= t - 1e-9:
            ring.push(pkt(x, key=x in marks))


class FirstKeyTimeTests(unittest.TestCase):
    def test_a_timeline_that_starts_mid_gop(self):
        ring = PacketRing(keep_s=60.0)
        push_stream(ring, [2.0, 4.0, 6.0], start=0.5)  # first packets 0.5, 1.0, 1.5 are not keyframes
        self.assertEqual(ring.first_key_time(None), 2.0)  # an accessor new with P2D-12
        self.assertEqual(ring.first_key_time(ring.generation), 2.0)
        self.assertEqual(ring.gop_until(ring.generation, 5.0), 2.0)
        self.assertIsNone(ring.gop_until(ring.generation, 3.0))  # one keyframe at or before 3.0

    def test_untimed_head_keyframe_is_dated_by_the_first_timestamp(self):
        ring = PacketRing(keep_s=60.0)
        ring.push(pkt(None, key=True))  # the first RTSP packet: a keyframe without a timestamp
        self.assertIsNone(ring.first_key_time(None))  # not dated yet
        ring.push(pkt(None))
        ring.push(pkt(1.04))
        self.assertEqual(ring.first_key_time(None), 1.04)
        self.assertIsNone(ring.gop_until(None, 100.0))  # untimed keyframes take part in no interval

    def test_nothing_pushed_or_unknown_generation(self):
        ring = PacketRing(keep_s=10.0)
        self.assertIsNone(ring.first_key_time(None))
        self.assertIsNone(ring.gop_until(None, 5.0))
        push_stream(ring, [0.0, 2.0, 4.0])
        self.assertIsNone(ring.first_key_time(99))
        self.assertIsNone(ring.gop_until(99, 5.0))
        self.assertIsNone(ring.first_key_time(-1))

    def test_an_untimed_head_without_a_keyframe_does_not_set_it(self):
        ring = PacketRing(keep_s=60.0)
        ring.push(pkt(None))  # an untimed non-keyframe first
        ring.push(pkt(0.5))  # the first timestamp dates it; still no keyframe
        self.assertIsNone(ring.first_key_time(None))
        ring.push(pkt(2.0, key=True))
        self.assertEqual(ring.first_key_time(None), 2.0)

    def test_an_untimed_keyframe_after_timed_packets_takes_the_newest_time(self):
        ring = PacketRing(keep_s=60.0)
        ring.push(pkt(0.5))
        ring.push(pkt(1.0))
        ring.push(pkt(None, key=True))  # the first keyframe, without a timestamp: dated with 1.0
        self.assertEqual(ring.first_key_time(None), 1.0)


class GopHistoryTests(unittest.TestCase):
    def test_running_maximum_up_to_t_s(self):
        ring = PacketRing(keep_s=60.0)
        push_stream(ring, [0.0, 2.0, 4.0, 7.0, 9.0, 13.0, 14.0])
        g = ring.generation
        self.assertIsNone(ring.gop_until(g, 1.9))
        self.assertEqual(ring.gop_until(g, 2.0), 2.0)
        self.assertEqual(ring.gop_until(g, 2.0 - 5e-7), 2.0)  # 1e-6 tolerance
        self.assertEqual(ring.gop_until(g, 6.9), 2.0)
        self.assertEqual(ring.gop_until(g, 7.0), 3.0)
        self.assertEqual(ring.gop_until(g, 12.9), 3.0)
        self.assertEqual(ring.gop_until(g, 13.0), 4.0)
        self.assertEqual(ring.gop_until(g, 100.0), 4.0)  # a shorter interval later never lowers it

    def test_evicted_keyframes_still_count(self):
        ring = PacketRing(keep_s=5.0)
        push_stream(ring, [0.0, 3.0] + [3.0 + 2 * i for i in range(1, 15)])  # 3 s, then 2 s GOPs to 31 s
        self.assertGreater(ring.copy_from(None)[0].pts_s, 20.0)  # the first GOPs are long gone
        self.assertEqual(ring.first_key_time(None), 0.0)
        self.assertEqual(ring.gop_until(None, 31.0), 3.0)
        self.assertIsNone(ring.gop_until(None, 2.0))

    def test_closed_timelines_keep_their_values(self):
        ring = PacketRing(keep_s=60.0)
        push_stream(ring, [0.5, 2.5, 5.5], start=0.0)  # gen 0: first keyframe 0.5, GOP 3.0 at 5.5
        ring.clear()  # a reconnect: gen 0 closes
        push_stream(ring, [1.0, 2.0, 3.0, 4.0])  # gen 1: GOP 1.0
        push_stream(ring, [100.0, 104.0])  # a forward jump: gen 1 closes, gen 2: GOP 4.0 at 104
        self.assertEqual((ring.generation, ring.timeline_resets), (2, 1))
        self.assertEqual([ring.first_key_time(g) for g in (0, 1, 2)], [0.5, 1.0, 100.0])
        self.assertEqual([ring.gop_until(g, 1000.0) for g in (0, 1, 2)], [3.0, 1.0, 4.0])
        self.assertEqual(ring.gop_until(0, 5.0), 2.0)
        self.assertEqual(ring.first_key_time(None), 100.0)

    def test_a_dropped_closed_timeline_is_unknown(self):
        ring = PacketRing(keep_s=10.0)
        push_stream(ring, [0.0, 2.0, 4.0])
        ring.clear()
        push_stream(ring, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])  # advanced keep_s since gen 0 closed
        self.assertEqual(ring.closed_dropped, 1)
        self.assertIsNone(ring.first_key_time(0))
        self.assertIsNone(ring.gop_until(0, 5.0))

    def test_history_is_bounded(self):
        ring = PacketRing(keep_s=1e6)
        t, keys = 0.0, [0.0]
        for k in range(1, 101):  # every interval longer than the one before: 100 growths
            t = round(t + 1.0 + k / 100, 6)
            keys.append(t)
        for x in keys:
            ring.push(pkt(x, key=True))
        self.assertAlmostEqual(ring.gop_until(None, keys[64]), 1.64, places=9)
        self.assertAlmostEqual(ring.gop_until(None, keys[-1]), 1.64, places=9)  # growth past 64 entries not kept
        self.assertAlmostEqual(ring.max_gop_s, 2.0, places=9)  # max_gop_s still measures every interval

    def test_max_gop_s_keeps_its_meaning(self):
        ring = PacketRing(keep_s=60.0)
        push_stream(ring, [0.0, 5.0])
        ring.clear()
        push_stream(ring, [0.0, 2.0])
        self.assertEqual(ring.max_gop_s, 5.0)  # across timelines (the forced-eviction bound)
        self.assertEqual(ring.gop_until(None, 10.0), 2.0)  # per timeline


if __name__ == "__main__":
    unittest.main()
