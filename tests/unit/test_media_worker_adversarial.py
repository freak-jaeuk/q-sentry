"""Adversarial tests of the media worker (MUST-06 AC1-AC3, MUST-13 AC2). Each test reproduces a
defect found in review:

* a snapshot or clip request queued before an RTSP reconnect (or a timeline jump) and handled
  after it was cut from the *new* session wherever its media times overlapped the old ones: wrong
  evidence, reported COMPLETE (the snapshot even ``exact``);
* the clip's frame step came from whatever packets happened to be in the ring copy when the
  request was handled, so with a variable frame rate the clip bytes and ``end_t`` changed with the
  processing timing in video-clock mode;
* ``request()`` raised on a malformed request instead of refusing it (contract: returns False);
* a stream whose probe left the frame size at 0 (RTSP without SDP parameter sets) failed every
  clip: the mp4 muxer refuses a video track without dimensions.
"""

import dataclasses
import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import (H264_2M, IBBP, IPPP, FakeChannel, demux, read_clip, ring_packets,
                                           wait_results, with_version)
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.ingest.packet_ring import PacketRing, RingPacket
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker


def cfg(**kw) -> MediaConfig:
    base = dict(min_free_mb=0.0, fsync=False)
    base.update(kw)
    return MediaConfig(**base)


def clip_req(t_s, rel="cam0/ev1_clip.mp4", pre=10.0, post=20.0, rid=None):
    return MediaRequest(request_id=rid or f"{rel}:clip", kind=MediaKind.CLIP, channel_id="cam0", channel_idx=0,
                        event_id="ev1", t_s=t_s, pts=None, rel_path=rel, pre_s=pre, post_s=post)


def snap_req(t_s, pts, rel="cam0/ev1_snapshot.jpg", rid=None):
    return MediaRequest(request_id=rid or f"{rel}:snap", kind=MediaKind.SNAPSHOT, channel_id="cam0", channel_idx=0,
                        event_id="ev1", t_s=t_s, pts=pts, rel_path=rel, boxes=((100.0, 80.0, 400.0, 600.0),),
                        labels=("person",))


def split_at(packets, t_s):
    return next(i for i, p in enumerate(packets) if p.pts_s is not None and p.pts_s > t_s)


class BlockingRing(PacketRing):
    """A ring whose copies for the media worker (copy_timeline) can be held, to keep the media thread
    busy in live mode (video-clock mode copies on the requesting thread)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hold = threading.Event()
        self.hold.set()
        self.entered = threading.Event()

    def copy_timeline(self, generation, from_s=None):
        self.entered.set()
        self.hold.wait(30)
        return super().copy_timeline(generation, from_s)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "media"
        self.workers = []

    def tearDown(self):
        for w in self.workers:
            w.close(timeout_s=5)
        self._tmp.cleanup()

    def worker(self, live=True, root=None, **kw) -> MediaWorker:
        w = MediaWorker(cfg(**kw), root or self.root, live=live)
        self.workers.append(w)
        return w


class StaleRequestTests(Base):
    """Requests queued behind a busy media thread while the camera reconnects."""

    def tearDown(self):
        # A test that is skipped or fails while the media thread is held must not leave it held: the thread
        # would write into the test's folder after that folder is removed.
        if hasattr(self, "busy_ring"):
            self.busy_ring.hold.set()
        super().tearDown()

    def setup_busy(self):
        w = self.worker()
        cam = FakeChannel(w, idx=0, channel_id="cam0", keep_s=30)
        cam.segment(IPPP)
        self.busy_ring = BlockingRing(keep_s=30)
        busy = FakeChannel(w, idx=1, channel_id="cam1", ring=self.busy_ring)
        busy.segment(IPPP)
        w.start()
        busy.feed(ring_packets(IPPP))
        return w, cam

    def hold_media_thread(self, w):
        self.busy_ring.hold.clear()
        self.busy_ring.entered.clear()
        self.assertTrue(w.request(MediaRequest("busy", MediaKind.SNAPSHOT, "cam1", 1, "evb", 3.0, 38400,
                                               "cam1/busy.jpg")))
        self.assertTrue(self.busy_ring.entered.wait(5))

    def cam0_results(self, w, n, busy=True):
        """Results of channel 0 once ``n`` of them (and the busy request, if any) are final."""
        results = [r for r in wait_results(w, n + int(busy), timeout_s=15) if r.channel_idx == 0]
        w.close(timeout_s=5)
        return results + [r for r in w.poll_results() if r.channel_idx == 0]

    def test_requests_from_before_a_reconnect_fail_instead_of_using_the_new_session(self):
        # The ring keeps the old session as a closed timeline until the new one has advanced keep_s
        # (30 s here); after that the old session's requests can only fail (the served case is in
        # test_media_p2fix_worker_generations).
        w, cam = self.setup_busy()
        old = ring_packets(IPPP)  # the old session: the people clip
        cam.feed(old[:split_at(old, 4.0)])
        self.hold_media_thread(w)
        self.assertTrue(w.request(snap_req(3.0, 38400)))  # alarm at 3.0 s of the old session
        self.assertTrue(w.request(clip_req(3.0, pre=2.0, post=1.0)))
        cam.end()  # the camera drops; the channel reconnects: ring cleared, new session from ~0
        cam.ring.clear()
        v1 = cam.segment(H264_2M)
        new = with_version(ring_packets(H264_2M), v1)
        cam.feed(new[:split_at(new, 31.0)])  # the new session passed 3.0 s and keep_s: old one dropped
        self.busy_ring.hold.set()
        results = self.cam0_results(w, 2)
        self.assertEqual({(r.kind, r.state) for r in results},
                         {(MediaKind.SNAPSHOT, MediaState.FAILED), (MediaKind.CLIP, MediaState.FAILED)}, results)
        for r in results:
            self.assertIn("stream restarted", r.error)
        self.assertEqual(sorted(p.name for p in self.root.rglob("*") if p.is_file() and "cam0" in p.parts), [],
                         "no evidence may be cut from the new session")
        self.assertEqual(w.counters.stale_requests, 2)
        self.assertEqual((w.counters.snapshots_failed, w.counters.clips_failed), (1, 1))

    def test_timeline_jump_within_a_segment_is_a_restart_too(self):
        w, cam = self.setup_busy()
        old = ring_packets(IPPP)
        cam.feed(old[:split_at(old, 6.0)])
        self.hold_media_thread(w)
        self.assertTrue(w.request(snap_req(5.0, 64000)))
        later = [RingPacket(p.pts, p.dts, p.pts_s, p.keyframe, p.data, 0, p.params_version)
                 for p in ring_packets(IPPP, loops=4)]
        # The camera's clock restarted at 0 without a reconnect: the ring resets itself, and the new
        # timeline advances past keep_s (32 s > 30 s), so the old one is no longer kept.
        cam.feed(later)
        self.assertGreaterEqual(cam.ring.timeline_resets, 1)
        self.busy_ring.hold.set()
        results = self.cam0_results(w, 1)
        self.assertEqual([(r.state, r.error) for r in results],
                         [(MediaState.FAILED, "stream restarted since the request (packet ring cleared)")])

    def test_requests_still_served_while_the_ring_holds_their_timeline(self):
        # end_stream without a new session yet: the ring still holds the old timeline.
        w, cam = self.setup_busy()
        old = ring_packets(IPPP)
        cam.feed(old[:split_at(old, 4.0)])
        self.hold_media_thread(w)
        self.assertTrue(w.request(snap_req(3.0, 38400)))
        self.assertTrue(w.request(clip_req(3.0, pre=2.0, post=2.0)))
        cam.end()
        self.busy_ring.hold.set()
        results = self.cam0_results(w, 2)
        by = {(r.kind, r.state): r for r in results}
        self.assertIn((MediaKind.SNAPSHOT, MediaState.COMPLETE), by)
        self.assertTrue(by[(MediaKind.SNAPSHOT, MediaState.COMPLETE)].detail["exact"])
        self.assertEqual(by[(MediaKind.CLIP, MediaState.TRUNCATED)].detail["reason"], "stream ended")
        self.assertEqual(w.counters.stale_requests, 0)

    def test_requests_of_the_new_session_work(self):
        w, cam = self.setup_busy()
        old = ring_packets(IPPP)
        cam.feed(old[:split_at(old, 4.0)])
        cam.end()
        cam.ring.clear()
        v1 = cam.segment(H264_2M)
        new = with_version(ring_packets(H264_2M), v1)
        cam.feed(new[:split_at(new, 6.0)])
        self.assertTrue(w.request(snap_req(3.0, 38400)))  # an alarm of the new session
        results = self.cam0_results(w, 1, busy=False)
        self.assertEqual([r.state for r in results], [MediaState.COMPLETE])
        self.assertEqual(w.counters.stale_requests, 0)

    def test_ring_generation_counts_every_emptying(self):
        ring = PacketRing(keep_s=10)
        self.assertEqual(ring.generation, 0)
        for p in ring_packets(IPPP)[:50]:
            ring.push(p)
        self.assertEqual(ring.generation, 0)
        ring.clear()
        self.assertEqual(ring.generation, 1)
        for p in ring_packets(IPPP)[:50]:
            ring.push(p)
        ring.push(RingPacket(1, 1, 100.0, True, b"k", 0))  # a forward jump: timeline reset
        self.assertEqual((ring.generation, ring.timeline_resets), (2, 1))


class VariableFrameRateTests(Base):
    """A camera that changes its frame rate (e.g. slow shutter at night) or jitters its clock."""

    @staticmethod
    def vfr_packets(step=lambda i, t_s: 512 if t_s < 20.0 else 520):
        """The 2 Mbps clip re-timed: ``step(i, t_s)`` ticks (1/12800 s) after packet ``i``."""
        params, pkts = demux(H264_2M)
        tb = float(params.time_base)
        out, t = [], 0
        for i, (_, _, key, data, _) in enumerate(pkts):
            out.append(RingPacket(t, t, t * tb, key, data, 0, 0))
            t += step(i, t * tb)
        return out

    def scenario(self, root, early, packets, t_s=20.0, pre=4.0, post=8.0):
        w = self.worker(live=False, root=root)
        ch = FakeChannel(w, keep_s=60)
        ch.segment(H264_2M)
        w.start()
        if early:  # handled while ingest is at t_s: the post-roll comes later through tap
            cut = split_at(packets, t_s)
            ch.feed(packets[:cut + 1])
            self.assertTrue(w.request(clip_req(t_s, pre=pre, post=post)))
            time.sleep(0.2)
            ch.feed(packets[cut + 1:])
        else:  # handled after the whole stream was read
            ch.feed(packets)
            self.assertTrue(w.request(clip_req(t_s, pre=pre, post=post)))
        ch.end()
        results = wait_results(w, 1)
        w.close()
        done = next(r for r in results if r.state is not MediaState.GENERATING)
        return (done.state, done.start_t, done.end_t, done.sha256, sorted(done.detail.items()),
                (root / "cam0/ev1_clip.mp4").read_bytes())

    def test_clip_bytes_do_not_depend_on_when_the_request_was_handled(self):
        packets = self.vfr_packets()
        a = self.scenario(self.root / "a", True, packets)
        b = self.scenario(self.root / "b", False, packets)
        self.assertEqual(a[0], MediaState.COMPLETE)
        self.assertEqual(a[:5], b[:5])
        self.assertEqual(a[5], b[5], "clip bytes differ between two timings (MUST-13 AC2)")
        info = read_clip(self.root / "a/cam0/ev1_clip.mp4")
        self.assertEqual(len(info["frames"]), len(info["packets"]))

    def test_zero_pre_roll_uses_the_stream_rate(self):
        # t_s at a keyframe and no pre-roll: no packet before t_s is in the clip. The post-roll's
        # steps (600 ticks at first, then 520) must not decide the step: they depend on timing.
        packets = self.vfr_packets(step=lambda i, t_s: 600 if 100 <= i < 110 else 520)
        self.assertTrue(packets[100].keyframe)
        t_s = float(packets[100].pts_s)
        a = self.scenario(self.root / "a", True, packets, t_s=t_s, pre=0.0, post=4.0)
        b = self.scenario(self.root / "b", False, packets, t_s=t_s, pre=0.0, post=4.0)
        self.assertEqual(a[0], MediaState.COMPLETE)
        self.assertEqual(a[:5], b[:5])
        self.assertEqual(a[5], b[5])


class UnknownFrameSizeTests(Base):
    """An RTSP probe that left width/height at 0: the mp4 muxer refused every clip (EINVAL)."""

    def test_clip_takes_the_frame_size_from_its_first_keyframe(self):
        for src in (IPPP, IBBP):
            with self.subTest(src=src.name):
                root = self.root / src.stem
                w = self.worker(root=root)
                ch = FakeChannel(w, keep_s=30)
                ch.registry.publish(dataclasses.replace(demux(src)[0], width=0, height=0))
                w.start()
                packets = ring_packets(src)
                ch.feed(packets)
                self.assertTrue(w.request(clip_req(5.0, pre=2.0, post=2.0)))
                done = next(r for r in wait_results(w, 1) if r.state is not MediaState.GENERATING)
                self.assertEqual(done.state, MediaState.COMPLETE, done)
                info = read_clip(root / "cam0/ev1_clip.mp4")
                self.assertEqual(info["size"], (1280, 720))
                self.assertEqual(len(info["frames"]), done.detail["packets"])


class MalformedRequestTests(Base):
    def test_request_refuses_instead_of_raising(self):
        w = self.worker()
        FakeChannel(w)
        bad_kind = MediaRequest("r", "movie", "cam0", 0, "ev", 1.0, None, "cam0/x.mp4")  # type: ignore[arg-type]
        self.assertFalse(w.request(bad_kind))
        self.assertFalse(w.request(None))  # type: ignore[arg-type]
        self.assertEqual(w.counters.refused_invalid, 2)
        self.assertTrue(w.request(clip_req(1.0)))  # a good request still goes through


class BFrameLoopTests(Base):
    def test_b_frame_clip_across_loop_boundaries_is_deterministic(self):
        # IBBP 8 s file looped: early and late handling give the same clip.
        def run(root, early):
            w = self.worker(live=False, root=root)
            ch = FakeChannel(w, keep_s=60)
            ch.segment(IBBP)
            w.start()
            packets = ring_packets(IBBP, loops=4)
            if early:
                cut = split_at(packets, 14.0)
                ch.feed(packets[:cut])
                w.request(clip_req(14.0, pre=7.0, post=9.0))
                time.sleep(0.2)
                ch.feed(packets[cut:])
            else:
                ch.feed(packets)
                w.request(clip_req(14.0, pre=7.0, post=9.0))
            ch.end()
            done = next(r for r in wait_results(w, 1) if r.state is not MediaState.GENERATING)
            w.close()
            return done.state, done.end_t, done.sha256, (root / "cam0/ev1_clip.mp4").read_bytes()

        a = run(self.root / "a", True)
        b = run(self.root / "b", False)
        self.assertEqual(a[0], MediaState.COMPLETE)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
