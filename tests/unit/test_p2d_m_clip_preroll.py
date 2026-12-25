"""Decision P2D-12 (c'), worker side: a clip keeps its state
(truncated = ended early), and its media lines say whether the pre-roll met MUST-06 AC2 (±1 GOP).

* ``detail.gop_s``: the timeline's longest keyframe interval among the keyframes at or before
  ``t_s`` (the ring's GOP history, so evicted keyframes still count); None in the timeline's first
  GOP.
* ``detail.preroll_within_gop``: True when nothing was evicted (also without a GOP); else None without a GOP, else
  evicted <= gop_s. Evicted part = max(0, first keyframe of the clip - max(t_s - pre_s, the
  timeline's first keyframe)): media before the timeline began cannot have been evicted.
* Counters: ``preroll_shortfalls`` counts evicted shortfalls only; ``preroll_shortfalls_stream_start``
  counts clips with a shortfall whose requested start lies before the timeline's first keyframe.

The scenarios follow the decision brief's probe (60 s H.264, 2 s GOP, keyframes at 0, 2, 4, ...;
ring keep_s 17 as the live pipeline sizes it; t_s 20, pre 10, post 20) and the check's mixed case.
Video-clock workers take their ring copy in ``request()``, so "handled at ingest X" is exact.
"""

import dataclasses
import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_media_helpers import H264_2M, H264_BF, FakeChannel, ring_packets, wait_results
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.ingest.packet_ring import PacketRing
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker

TB = 12800  # H264_2M time base 1/12800
KEYS = ("requested_start_t", "requested_end_t", "shortfall_s", "gop_s", "preroll_within_gop")


def clip_req(t_s, pre=10.0, post=20.0, seq=None, rid="ev:clip", rel="cam0/ev_clip.mp4"):
    return MediaRequest(rid, MediaKind.CLIP, "cam0", 0, "ev", t_s, round(t_s * TB), rel, pre_s=pre, post_s=post,
                        seq=seq)


def index_after(packets, t_s):
    return next((i for i, p in enumerate(packets) if p.pts_s is not None and p.pts_s > t_s), len(packets))


class NoGopRing(PacketRing):
    """A ring that cannot tell the GOP (preroll_within_gop None when something was evicted),
    neither alone nor with its copy."""

    def gop_until(self, generation, t_s):
        return None

    def copy_timeline_with_marks(self, generation, from_s, t_s):
        got = super().copy_timeline_with_marks(generation, from_s, t_s)
        return None if got is None else (*got[:3], None)


class DroppingRing(PacketRing):
    """A ring whose closed timelines are dropped (as the byte cap, more closings or keep_s can do)
    right after every copy for the media worker, so before any later, separate read of a timeline's
    first keyframe or GOP."""

    def _drop_closed(self):
        with self._lock:
            self._closed.clear()
            self._closed_bytes = 0

    def copy_timeline(self, generation, from_s=None):
        got = super().copy_timeline(generation, from_s)
        self._drop_closed()
        return got

    def copy_timeline_with_marks(self, generation, from_s, t_s):
        got = super().copy_timeline_with_marks(generation, from_s, t_s)
        self._drop_closed()
        return got


class StandInRing:
    """A ring stand-in that does not derive from PacketRing and has no first_key_time/gop_until
    (gop_s None, evicted = shortfall_s, no stream-start count)."""

    def __init__(self, keep_s):
        self._ring = PacketRing(keep_s=keep_s)
        self.keep_s = keep_s

    @property
    def generation(self):
        return self._ring.generation

    def push(self, packet):
        self._ring.push(packet)

    def copy_timeline(self, generation, from_s=None):
        return self._ring.copy_timeline(generation, from_s)

    def generation_of(self, seq):
        return self._ring.generation_of(seq)


class AccessorRing(StandInRing):
    """A stand-in with the separate accessors ``first_key_time``/``gop_until`` but without
    ``copy_timeline_with_marks``: the worker reads them right after the copy."""

    def first_key_time(self, generation):
        return self._ring.first_key_time(generation)

    def gop_until(self, generation, t_s):
        return self._ring.gop_until(generation, t_s)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "media"
        self.workers = []

    def tearDown(self):
        for w in self.workers:
            w.close(timeout_s=5)
        self._tmp.cleanup()

    def worker(self, live=False, root=None) -> MediaWorker:
        w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), root or self.root, live=live)
        self.workers.append(w)
        return w

    def video_clip(self, t_s, handled_at, pre=10.0, post=20.0, keep_s=17.0, packets=None, ring=None, root=None):
        """Video-clock worker: ingest reaches ``handled_at``, then the request takes its copy; the rest
        of the stream follows. Returns (worker, GENERATING result or None, final result)."""
        w = self.worker(root=root)
        ch = FakeChannel(w, keep_s=keep_s, ring=ring)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M) if packets is None else packets
        cut = index_after(packets, handled_at)
        ch.feed(packets[:cut])
        self.assertTrue(w.request(clip_req(t_s, pre, post)))
        ch.feed(packets[cut:])
        ch.end()
        w.close()
        return (w, *self.split(w.poll_results()))

    @staticmethod
    def split(results):
        gen = [r for r in results if r.state is MediaState.GENERATING]
        final = [r for r in results if r.state is not MediaState.GENERATING]
        assert len(final) == 1, results
        return (gen[0] if gen else None), final[0]

    def check(self, w, done, *, start_t, shortfall, gop, within, counters):
        self.assertIn(done.state, (MediaState.COMPLETE, MediaState.TRUNCATED), done)
        self.assertEqual(done.start_t, start_t)
        d = done.detail
        self.assertEqual(d["shortfall_s"], shortfall)
        self.assertIn("gop_s", d)  # absent before P2D-12
        self.assertIn("preroll_within_gop", d)
        if gop is None:
            self.assertIsNone(d["gop_s"])
        else:
            self.assertEqual(d["gop_s"], gop)
            self.assertIsInstance(d["gop_s"], float)
        self.assertIs(d["preroll_within_gop"], within)
        stats = w.stats()
        self.assertEqual((stats["preroll_shortfalls"], stats["preroll_shortfalls_stream_start"]), counters)


class EvictionTests(Base):
    def test_nothing_evicted(self):
        w, gen, done = self.video_clip(20.0, 28.0)  # ring from 10.0
        self.check(w, done, start_t=10.0, shortfall=0.0, gop=2.0, within=True, counters=(0, 0))
        self.assertEqual(done.state, MediaState.COMPLETE)

    def test_one_gop_evicted_is_within(self):
        w, gen, done = self.video_clip(20.0, 29.5)  # ring from 12.0
        self.check(w, done, start_t=12.0, shortfall=2.0, gop=2.0, within=True, counters=(1, 0))
        self.assertEqual(done.state, MediaState.COMPLETE)  # the state keeps its meaning (c')

    def test_two_gops_evicted_are_not_within(self):
        w, gen, done = self.video_clip(20.0, 31.5)  # ring from 14.0
        self.check(w, done, start_t=14.0, shortfall=4.0, gop=2.0, within=False, counters=(1, 0))
        self.assertEqual(done.state, MediaState.COMPLETE)

    def test_single_keyframe_copy_still_has_the_gop(self):
        # The ring kept one keyframe at or before t_s (20.0): the GOP comes from the timeline's history.
        w, gen, done = self.video_clip(20.0, 37.5)
        self.check(w, done, start_t=20.0, shortfall=10.0, gop=2.0, within=False, counters=(1, 0))

    def test_generating_and_final_lines_carry_the_same_values(self):
        w, gen, done = self.video_clip(20.0, 29.5)
        self.assertIsNotNone(gen)
        self.assertEqual({k: gen.detail[k] for k in KEYS}, {k: done.detail[k] for k in KEYS})
        self.assertEqual(gen.detail["preroll_within_gop"], True)

    def test_video_clock_reruns_are_equal(self):
        runs = []
        for n in range(2):
            w, gen, done = self.video_clip(8.0, 19.5, root=self.root / str(n))
            runs.append((gen.detail, done.detail, done.start_t, done.end_t, done.sha256))
        self.assertEqual(runs[0], runs[1])


class StreamStartTests(Base):
    def test_stream_start_is_counted_apart(self):
        w, gen, done = self.video_clip(3.0, 3.5)  # requested start -7.0, the timeline begins at 0.0
        self.check(w, done, start_t=0.0, shortfall=7.0, gop=2.0, within=True, counters=(0, 1))

    def test_mixed_case_counts_only_the_evicted_part(self):
        # The check's case: requested start -2.0 (2 s before the stream began) and the first 2 s evicted.
        w, gen, done = self.video_clip(8.0, 19.5, keep_s=17.0)
        self.check(w, done, start_t=2.0, shortfall=4.0, gop=2.0, within=True, counters=(1, 1))

    def test_alarm_in_the_first_gop(self):
        # One keyframe at or before t_s: no GOP yet; nothing evicted, so within (also without a GOP).
        w, gen, done = self.video_clip(1.0, 1.5)
        self.check(w, done, start_t=0.0, shortfall=9.0, gop=None, within=True, counters=(0, 1))

    def test_timeline_that_starts_mid_gop(self):
        # The first pushed packet is a non-keyframe at 0.5 s; keyframes from 2.0 s every 2 s.
        packets = [p for p in ring_packets(H264_2M) if p.pts_s >= 0.5 - 1e-9]
        self.assertFalse(packets[0].keyframe)
        ring = PacketRing(keep_s=17.0)
        w, gen, done = self.video_clip(5.0, 5.5, packets=packets, ring=ring)
        self.assertEqual(ring.first_key_time(ring.generation), 2.0)  # not the first pushed time 0.5
        self.check(w, done, start_t=2.0, shortfall=7.0, gop=2.0, within=True, counters=(0, 1))

    def test_a_request_from_the_first_keyframe_is_no_stream_start(self):
        # Boundary: t_s 10, pre 10, so the requested start 0.0 is the timeline's first keyframe itself.
        # Handled at 19.5 with keep_s 17 the ring starts at keyframe 2.0: the 2.0 s shortfall is all
        # evicted (within one GOP), and nothing was asked for from before the stream began.
        w, gen, done = self.video_clip(10.0, 19.5, keep_s=17.0)
        self.check(w, done, start_t=2.0, shortfall=2.0, gop=2.0, within=True, counters=(1, 0))


class GopUpToTheAlarmTests(Base):
    """``gop_s`` counts only keyframes at or before ``t_s``: in video-clock mode the copy is taken
    when ``request()`` is called, and ingest may already be past later keyframes. Reading the history
    past the alarm would make the values depend on how far ingest ran."""

    VALUE_KEYS = ("shortfall_s", "gop_s", "preroll_within_gop")

    def values(self, done):
        return {k: done.detail[k] for k in self.VALUE_KEYS}

    def test_first_gop_values_do_not_depend_on_how_far_ingest_ran(self):
        w, _, early = self.video_clip(1.0, 1.5, root=self.root / "a")  # ingest has keyframe 0.0 only
        w, _, late = self.video_clip(1.0, 9.5, root=self.root / "b")  # keyframes 0.0 .. 8.0 already in
        self.assertEqual(self.values(early), self.values(late))
        self.assertIsNone(late.detail["gop_s"])  # one keyframe at or before t_s: no GOP yet
        self.check(w, late, start_t=0.0, shortfall=9.0, gop=None, within=True, counters=(0, 1))

    def test_a_longer_gop_after_the_alarm_is_not_read(self):
        # Keyframes every 2 s up to 12.0, then every 4 s (16.0, 20.0, ...): the history records 2.0 at
        # 2.0 and 4.0 at 16.0. The alarm at 12.0 must see 2.0 even when ingest is already at 30.0.
        packets = [dataclasses.replace(p, keyframe=p.keyframe and (p.pts_s < 13.0 or round(p.pts_s) % 4 == 0))
                   for p in ring_packets(H264_2M)]
        self.assertEqual([round(p.pts_s, 6) for p in packets if p.keyframe][:9],
                         [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0])
        ring_a, ring_b = PacketRing(keep_s=40.0), PacketRing(keep_s=40.0)  # nothing evicted in either run
        w, _, early = self.video_clip(12.0, 12.5, packets=packets, ring=ring_a, root=self.root / "a")
        w, _, late = self.video_clip(12.0, 30.0, packets=packets, ring=ring_b, root=self.root / "b")
        self.assertEqual(ring_b.gop_until(ring_b.generation, 1000.0), 4.0)  # the longer GOP is in the history
        self.assertEqual(self.values(early), self.values(late))
        self.check(w, late, start_t=2.0, shortfall=0.0, gop=2.0, within=True, counters=(0, 0))


class UnknownGopTests(Base):
    def test_eviction_with_the_gop_unknown(self):
        w, gen, done = self.video_clip(20.0, 31.5, ring=NoGopRing(keep_s=17.0))
        self.check(w, done, start_t=14.0, shortfall=4.0, gop=None, within=None, counters=(1, 0))

    def test_stand_in_ring_without_the_accessors(self):
        # evicted = shortfall_s; no stream-start count; with a shortfall the GOP is unknown.
        w, gen, done = self.video_clip(3.0, 3.5, ring=StandInRing(keep_s=17.0))
        self.check(w, done, start_t=0.0, shortfall=7.0, gop=None, within=None, counters=(1, 0))
        w, gen, done = self.video_clip(20.0, 28.0, ring=StandInRing(keep_s=17.0), root=self.root / "b")
        self.check(w, done, start_t=10.0, shortfall=0.0, gop=None, within=True, counters=(0, 0))


class SeparateAccessorTests(Base):
    def test_a_ring_with_only_the_separate_accessors_gives_the_same_values(self):
        # Eviction within one GOP, a stream start, nothing evicted: the values read through
        # first_key_time/gop_until after the copy equal those that come with a PacketRing's copy.
        for t_s, handled_at in ((20.0, 31.5), (3.0, 3.5), (20.0, 28.0)):
            with self.subTest(t_s=t_s, handled_at=handled_at):
                root = self.root / f"{t_s}_{handled_at}"
                w1, _, plain = self.video_clip(t_s, handled_at, root=root / "plain")
                w2, _, alone = self.video_clip(t_s, handled_at, ring=AccessorRing(keep_s=17.0), root=root / "alone")
                self.assertEqual(plain.detail["gop_s"], 2.0)
                self.assertEqual({k: alone.detail[k] for k in KEYS}, {k: plain.detail[k] for k in KEYS})
                counters = ("preroll_shortfalls", "preroll_shortfalls_stream_start")
                self.assertEqual([w2.stats()[k] for k in counters], [w1.stats()[k] for k in counters])


class ClosedTimelineTests(Base):
    def test_closed_timeline_keeps_its_first_keyframe_and_gop(self):
        self.closed_timeline_clip()

    def closed_timeline_clip(self, ring_class=PacketRing):
        # Generation 0 (keep_s 9: evicted to 10.0 by ingest 19.5) closes at a reconnect; the request
        # names its evidence sample of generation 0 and is cut from the closed timeline. The new
        # timeline starts at 100 s and has 4 s GOPs: neither may leak into the clip's values.
        w = self.worker()
        ring = ring_class(keep_s=9.0)
        ch = FakeChannel(w, keep_s=9.0, ring=ring)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        ch.feed(packets[:index_after(packets, 19.5)])
        ring.mark_sample(1, ring.generation)  # the evidence sample at 18.0
        self.assertEqual(ch.ring.copy_from(None)[0].pts_s, 10.0)
        ring.clear()  # reconnect: generation 0 closes
        later = [dataclasses.replace(p, keyframe=p.keyframe and round(p.pts_s) % 4 == 0)
                 for p in ring_packets(H264_2M, offset_s=100.0)[:150]]  # 6 s: less than keep_s, gen 0 stays
        ch.feed(later)
        self.assertEqual((ring.first_key_time(None), ring.gop_until(None, 1000.0)), (100.0, 4.0))
        self.assertTrue(w.request(clip_req(18.0, seq=1)))  # requested start 8.0
        w.close()
        gen, done = self.split(w.poll_results())
        self.assertEqual((done.state, done.detail["reason"]), (MediaState.TRUNCATED, "stream ended"))
        self.check(w, done, start_t=10.0, shortfall=2.0, gop=2.0, within=True, counters=(1, 0))
        return done

    def test_a_timeline_dropped_right_after_the_copy_changes_nothing(self):
        # The first keyframe time and the GOP come with the copy, under the same ring lock
        # (PacketRing.copy_timeline_with_marks): a closed timeline dropped right after the copy cannot
        # turn them into unknowns (gop_s null, the whole shortfall counted as evicted).
        plain = self.closed_timeline_clip()
        dropped = self.closed_timeline_clip(ring_class=DroppingRing)
        self.assertEqual({k: dropped.detail[k] for k in KEYS}, {k: plain.detail[k] for k in KEYS})

    def test_the_marks_come_with_the_copy(self):
        ring = PacketRing(keep_s=60.0)
        ch = FakeChannel(None, ring=ring)
        packets = ring_packets(H264_2M)
        ch.feed(packets[:index_after(packets, 9.0)])
        ring.clear()  # generation 0 closes and stays readable
        ch.feed(ring_packets(H264_2M, offset_s=100.0)[:50])
        copy, ended_by, first_key, gop = ring.copy_timeline_with_marks(0, 5.0, 7.0)
        self.assertEqual((copy[0].pts_s, ended_by, first_key, gop), (4.0, "clear", 0.0, 2.0))
        self.assertEqual((copy, ended_by), ring.copy_timeline(0, 5.0))
        self.assertEqual(ring.copy_timeline_with_marks(None, 101.0, 101.0)[1:], (None, 100.0, None))
        self.assertIsNone(ring.copy_timeline_with_marks(7, 5.0, 7.0))


class UntimedHeadKeyframeTests(Base):
    """The first packet of an RTSP session, a keyframe, has no timestamp. The ring dates it with the
    next timestamp it sees (its first keyframe time); the clip starts with a copy of it dated one
    frame before the first picture shown after it (``_dated_keyframe``), which is earlier: one frame
    in IPPP, more with B-frames. A request starting between the two has no shortfall and is no
    stream start; one starting before the clip's keyframe is a stream start (nothing evicted)."""

    def untimed_head_clip(self, src, requested_start, root):
        packets = ring_packets(src)
        self.assertTrue(packets[0].keyframe)
        packets[0] = dataclasses.replace(packets[0], pts=None, dts=None, pts_s=None)
        w = self.worker(root=root)
        ch = FakeChannel(w, keep_s=40.0)
        ch.segment(src)
        w.start()
        t_s = requested_start + 10.0
        cut = index_after(packets, t_s + 0.5)
        ch.feed(packets[:cut])
        first_key = ch.ring.first_key_time(None)
        self.assertTrue(w.request(clip_req(t_s, pre=10.0, post=2.0)))
        ch.feed(packets[cut:cut + 200])
        ch.end()
        w.close()
        gen, done = self.split(w.poll_results())
        return w, first_key, done

    def test_ippp_and_b_frames(self):
        n = 0
        for src, ring_first_key, between in ((H264_2M, 0.04, (0.0, 0.02)), (H264_BF, 0.12, (0.0, 0.02, 0.06))):
            for start in between:  # after the clip's dated keyframe (0.0), before the ring's first key
                with self.subTest(src=src.name, requested_start=start):
                    n += 1
                    w, first_key, done = self.untimed_head_clip(src, start, self.root / str(n))
                    self.assertEqual(first_key, ring_first_key)
                    self.check(w, done, start_t=0.0, shortfall=0.0, gop=2.0, within=True, counters=(0, 0))
            with self.subTest(src=src.name, requested_start=-0.5):  # a real stream start
                n += 1
                w, first_key, done = self.untimed_head_clip(src, -0.5, self.root / str(n))
                self.check(w, done, start_t=0.0, shortfall=0.5, gop=2.0, within=True, counters=(0, 1))


class LiveTests(Base):
    def test_live_worker_reports_the_same_keys(self):
        # Live: the copy is taken when the media thread handles the request (here at ingest 31.5).
        w = self.worker(live=True)
        ch = FakeChannel(w, keep_s=17.0)
        ch.segment(H264_2M)
        packets = ring_packets(H264_2M)
        ch.feed(packets[:index_after(packets, 20.2)])
        self.assertTrue(w.request(clip_req(20.0)))
        ch.feed(packets[index_after(packets, 20.2):index_after(packets, 31.5)])
        w.start()
        results = []
        end = time.monotonic() + 20
        while not any(r.state is MediaState.GENERATING for r in results) and time.monotonic() < end:
            results += w.poll_results()
            time.sleep(0.01)
        ch.feed(packets[index_after(packets, 31.5):])
        results = wait_results(w, 1, results=results, timeout_s=30)
        gen, done = self.split(results)
        self.check(w, done, start_t=14.0, shortfall=4.0, gop=2.0, within=False, counters=(1, 0))
        self.assertEqual({k: gen.detail[k] for k in KEYS}, {k: done.detail[k] for k in KEYS})


class SnapshotTests(Base):
    def test_snapshots_carry_neither_key(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=17.0)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        ch.feed(packets[:index_after(packets, 5.0)])
        self.assertTrue(w.request(MediaRequest("ev:snapshot", MediaKind.SNAPSHOT, "cam0", 0, "ev", 3.0,
                                               round(3.0 * TB), "cam0/ev_snapshot.jpg")))
        w.close()
        (snap,) = w.poll_results()
        self.assertEqual(snap.state, MediaState.COMPLETE)
        self.assertNotIn("gop_s", snap.detail)
        self.assertNotIn("preroll_within_gop", snap.detail)
        self.assertEqual(w.stats()["preroll_shortfalls_stream_start"], 0)


if __name__ == "__main__":
    unittest.main()
