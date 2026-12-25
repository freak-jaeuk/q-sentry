"""P2R-20: the first keyframe of an RTSP session carries no pts/dts (FFmpeg's RTSP client gives the
session's first packet none), so a clip of an alarm in the first GOP of every session was FAILED
("no keyframe with a timestamp in the packet ring") and a later clip whose pre-roll reached that GOP
started one GOP late. The clip now starts with a copy of that keyframe dated one frame before the
first picture shown after it (MUST-06 AC2, AC3).

The rings are the test clips with packet 0 stripped of its timestamps the way the RTSP client
delivers it (for IBBP the next two packets also lack dts), against the same rings with packet 0
timed as the control.
"""

import dataclasses
import hashlib
import time
import unittest
from pathlib import Path

import av

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import IBBP, IPPP, FakeChannel, demux, read_clip, ring_packets, wait_results
from tests.unit.test_media_worker import WorkerTestBase, clip_req, snap_req, split_at, until
from qsentry.common.event_types import MediaState
from qsentry.ingest.packet_ring import RingPacket
from qsentry.media.params import StreamParams
from qsentry.media.worker import _dated_keyframe, _preroll_start

STEP = 512  # one frame at 25 fps in 1/12800


def rtsp_head(packets, b_frames: bool = False) -> list:
    """``packets`` as the RTSP client gives a session's start: packet 0 (the keyframe) without pts,
    dts and media time; with B-frames packets 1 and 2 without dts too."""
    out = list(packets)
    out[0] = dataclasses.replace(out[0], pts=None, dts=None, pts_s=None)
    if b_frames:
        for i in (1, 2):
            out[i] = dataclasses.replace(out[i], dts=None)
    return out


def frame_hashes(path: Path) -> list[tuple[int, str]]:
    """(pts relative to the first frame shown, sha1 of the Y plane) of every decoded frame."""
    with av.open(str(path)) as c:
        frames = [(f.pts, hashlib.sha1(f.to_ndarray(format="gray")).hexdigest()) for f in c.decode(video=0)]
    first = frames[0][0]
    return [(p - first, h) for p, h in frames]


class FirstGopClipTests(WorkerTestBase):
    def run_clip(self, packets, src, t_s, pre, post, name, lead_s=0.2):
        """Live worker, ingest just ahead of the alarm (the ring holds only what came before
        ``t_s + lead_s`` when the request is handled), then the rest of the stream."""
        root = self.root / name
        w = self.worker(root=root)
        ch = FakeChannel(w, keep_s=20.0)
        ch.segment(src)
        w.start()
        cut = split_at(packets, t_s + lead_s)
        ch.feed(packets[:cut])
        self.assertTrue(w.request(clip_req(t_s, pre=pre, post=post)))
        results = until(w, [], bool)  # handled while the ring holds packets[:cut]
        ch.feed(packets[cut:])
        ch.end()
        return wait_results(w, 1, results=results), root / "cam0/ev1_clip.mp4"

    def check_first_gop(self, src, b_frames, t_s, pre, post):
        timed = ring_packets(src)
        control, control_file = self.run_clip(timed, src, t_s, pre, post, "timed")
        got, got_file = self.run_clip(rtsp_head(timed, b_frames), src, t_s, pre, post, "rtsp")
        want = self.final(control)
        self.assertEqual(want.state, MediaState.COMPLETE, want)
        self.assertEqual([r.state for r in got], [MediaState.GENERATING, MediaState.COMPLETE], got)
        done = got[-1]
        self.assertEqual(done.start_t, 0.0)  # the session's first keyframe
        self.assertEqual(done.end_t, want.end_t)
        for key in ("packets", "keyframes", "shortfall_s", "requested_start_t", "requested_end_t"):
            self.assertEqual(done.detail[key], want.detail[key], key)
        self.assertNotIn("dropped_leading", done.detail)
        info = read_clip(got_file)
        self.assertEqual(len(info["frames"]), done.detail["packets"])
        self.assertEqual(info["corrupt_frames"], 0)
        self.assertTrue(info["frames"][0][1], "the clip starts with the keyframe")
        # The same pictures at the same presentation times as the timed control.
        self.assertEqual(frame_hashes(got_file), frame_hashes(control_file))
        return done, want, got_file, control_file

    def test_alarm_in_the_first_gop_ippp(self):
        done, want, got_file, control_file = self.check_first_gop(IPPP, False, 0.24, 10.0, 4.0)
        self.assertEqual(done.detail["packets"], 106)
        self.assertEqual(done.sha256, want.sha256)  # IPPP: dts = pts, so even the bytes are the same
        self.assertEqual(got_file.read_bytes(), control_file.read_bytes())

    def test_alarm_in_the_first_gop_ibbp(self):
        done, _, _, _ = self.check_first_gop(IBBP, True, 0.24, 10.0, 4.0)
        self.assertEqual(done.detail["packets"], 108)

    def test_later_clip_starts_at_the_sessions_first_keyframe(self):
        # Pre-roll reaching back into the first GOP: before the fix it started at the second
        # keyframe (2.0 s, shortfall 1.16 s).
        for src, b_frames, packets in ((IPPP, False, 146), (IBBP, True, 148)):
            with self.subTest(src=src.name):
                done, _, _, _ = self.check_first_gop(src, b_frames, 2.84, 2.0, 3.0)
                self.assertEqual((done.start_t, done.detail["shortfall_s"]), (0.0, 0.0))
                self.assertEqual(done.detail["packets"], packets)

    def test_snapshot_in_the_first_gop(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=20.0)
        ch.segment(IBBP)
        w.start()
        ch.feed(rtsp_head(ring_packets(IBBP), True)[:split_at(ring_packets(IBBP), 0.44)])
        self.assertTrue(w.request(snap_req(0.24, round(0.24 * 12800))))
        done = self.final(wait_results(w, 1))
        self.assertEqual((done.state, done.detail["exact"]), (MediaState.COMPLETE, True))

    def test_video_clock_results_do_not_depend_on_the_ingest_position(self):
        # The dated keyframe depends only on packets shown at or before t_s (MUST-13 AC2).
        def scenario(name, early):
            root = self.root / name
            w = self.worker(live=False, root=root)
            ch = FakeChannel(w, keep_s=60)
            ch.segment(IBBP)
            w.start()
            packets = rtsp_head(ring_packets(IBBP), True)
            fed = split_at(packets, 0.24) if early else len(packets)
            ch.feed(packets[:fed])
            w.request(clip_req(0.24, pre=10.0, post=4.0))
            w.request(snap_req(0.24, round(0.24 * 12800)))
            time.sleep(0.05)
            ch.feed(packets[fed:])
            ch.end()
            results = wait_results(w, 2)
            w.close()
            out = sorted((r.request_id, r.state.value, r.size_bytes, r.sha256, r.start_t, r.end_t,
                          sorted(r.detail.items())) for r in results)
            files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            return out, files

        early, late = scenario("early", True), scenario("late", False)
        self.assertEqual(early, late)
        states = {(r[0].rsplit(":", 1)[-1], r[1]) for r in early[0]}
        self.assertEqual(states, {("clip", "generating"), ("clip", "complete"), ("snap", "complete")})
        clip = next(r for r in early[0] if r[0].endswith(":clip") and r[1] == "complete")
        self.assertEqual(clip[4], 0.0)


def params_like(has_b_frames: bool) -> StreamParams:
    params, _ = demux(IPPP)  # avcC extradata: packets are length-prefixed
    return dataclasses.replace(params, has_b_frames=has_b_frames)


def nal(nal_type: int) -> bytes:
    """A length-prefixed packet holding one H.264 NAL unit of ``nal_type`` (5 IDR, 1 non-IDR slice)."""
    return (2).to_bytes(4, "big") + bytes([0x60 | nal_type, 0x80])


def gop(frames, key_type: int, base: int = 100, offset_s: float = 0.0) -> list:
    """An untimed keyframe followed by packets whose pts are ``base + f`` frames, in decode order,
    then the next keyframe (timed)."""
    out = [RingPacket(None, None, None, True, nal(key_type), 0)]
    for f in frames:
        pts = (base + f) * STEP
        out.append(RingPacket(pts, None, pts / 12800 + offset_s, False, nal(1), 0))
    nxt = (base + max(frames) + 1) * STEP
    out.append(RingPacket(nxt, None, nxt / 12800 + offset_s, True, nal(5), 0))
    return out


class DatedKeyframeTests(unittest.TestCase):
    def slot(self, packets, params, t_s=1e9):
        key = _dated_keyframe(packets, 0, params, STEP, t_s)
        self.assertIs(key.data, packets[0].data)
        self.assertLessEqual(key.dts, key.pts)
        return key.pts // STEP - 100, key

    def test_closed_gops_of_the_test_clips(self):
        for src, b_frames in ((IPPP, False), (IBBP, True)):
            with self.subTest(src=src.name):
                params, _ = demux(src)
                timed = ring_packets(src)
                key = _dated_keyframe(rtsp_head(timed, b_frames), 0, params, STEP, 0.24)
                self.assertEqual((key.pts, key.pts_s), (timed[0].pts, timed[0].pts_s))  # 0, 0.0
                # dts: = pts without B-frames; one frame before with them (decode order I P B B)
                self.assertEqual(key.dts, 0 if not b_frames else -STEP)
                # not the next packet's time: with B-frames that is the P-frame three frames later
                self.assertNotEqual(key.pts, timed[1].pts)

    def test_second_pass_of_a_looping_file(self):
        # Timeline offset of the pass: the copy's pts are stream ticks, its pts_s the media time.
        params, _ = demux(IBBP)
        timed = ring_packets(IBBP, loops=2)
        second = timed[200:]
        key = _dated_keyframe(rtsp_head(second, True), 0, params, STEP, 9.0)
        self.assertEqual((key.pts, key.pts_s), (second[0].pts, second[0].pts_s))
        self.assertAlmostEqual(key.pts_s, 8.0)

    def test_closed_gop_with_b_frames(self):
        # decode order I P B B P B B: pts 0 | 3 1 2 6 4 5; dts one frame before the slot
        n, key = self.slot(gop([3, 1, 2, 6, 4, 5], 1), params_like(True))
        self.assertEqual((n, key.dts), (0, 99 * STEP))

    def test_open_gop_leading_pictures(self):
        # A non-IDR keyframe whose GOP starts with leading pictures (decoded after it, shown before
        # it): the keyframe's slot is the free one between them and the rest of the GOP.
        b = params_like(True)
        self.assertEqual(self.slot(gop([-2, -1, 3, 1, 2, 6, 4, 5], 1), b)[0], 0)
        self.assertEqual(self.slot(gop([-2, -3, -1, 4, 2, 1, 3], 1), b)[0], 0)  # B-pyramid
        self.assertEqual(self.slot(gop([-1, 1, 2], 1), b)[0], 0)
        # An IDR keyframe has no leading pictures, nor has a stream without B-frames.
        self.assertEqual(self.slot(gop([-2, -1, 3, 1, 2], 5), b)[0], -3)
        self.assertEqual(self.slot(gop([-2, -1, 3, 1, 2], 1), params_like(False))[0], -3)

    def test_idr_gop_with_a_lost_picture_is_closed(self):
        # IDR keyframe, picture 4 lost: no leading pictures, the slot stays before the GOP.
        self.assertEqual(self.slot(gop([3, 1, 2, 7, 5, 6], 5), params_like(True))[0], 0)

    def test_packets_after_the_request_time_do_not_matter(self):
        # In video-clock mode the copy holds every packet shown at or before t_s, and more or fewer
        # later ones depending on how far ingest got (MUST-13 AC2): the slot must not change.
        b = params_like(True)
        for frames, t_frame in (([3, 1, 2, 6, 4, 5], 2), ([-2, -1, 3, 1, 2, 6, 4, 5], 1)):
            with self.subTest(frames=frames):
                packets = gop(frames, 1)
                last = max(i for i, f in enumerate(frames, 1) if f <= t_frame)  # last packet shown by t_s
                t_s = (100 + t_frame) * STEP / 12800
                slots = {self.slot(packets[:k], b, t_s=t_s)[0] for k in range(last + 1, len(packets) + 1)}
                self.assertEqual(slots, {0})

    def test_offset_and_media_time(self):
        packets = gop([1, 2, 3], 5, offset_s=8.0)
        n, key = self.slot(packets, params_like(False))
        self.assertEqual(n, 0)
        self.assertAlmostEqual(key.pts_s, 100 * STEP / 12800 + 8.0)

    def test_no_timed_packet_in_the_gop(self):
        packets = [RingPacket(None, None, None, True, nal(5), 0), RingPacket(None, None, None, False, nal(1), 0),
                   RingPacket(None, None, None, True, nal(5), 0)]
        self.assertIsNone(_dated_keyframe(packets, 0, params_like(False), STEP, 1.0))


def hevc_params(has_b_frames: bool = True) -> StreamParams:
    """H.265 parameters without extradata: the packets are Annex B."""
    return dataclasses.replace(params_like(has_b_frames), codec="hevc", extradata=b"")


def hevc_nal(nal_type: int) -> bytes:
    """An Annex B packet holding one H.265 NAL unit of ``nal_type`` (19 IDR_W_RADL, 20 IDR_N_LP,
    21 CRA, 1 TRAIL_R): the type sits in bits 1-6 of the first header byte."""
    return b"\x00\x00\x00\x01" + bytes([nal_type << 1, 0x01, 0xAF])


def hevc_gop(frames, key_type: int) -> list:
    """``gop`` with H.265 packets: an untimed keyframe of ``key_type``, then the timed pictures."""
    out = [RingPacket(None, None, None, True, hevc_nal(key_type), 0)]
    for f in frames:
        pts = (100 + f) * STEP
        out.append(RingPacket(pts, None, pts / 12800, False, hevc_nal(1), 0))
    nxt = (100 + max(frames) + 1) * STEP
    out.append(RingPacket(nxt, None, nxt / 12800, True, hevc_nal(21), 0))
    return out


class HevcKeyframeTests(unittest.TestCase):
    """Fix round 2, G08 (review point B:B-3): the H.265 branch of ``worker._is_idr``. Only IDR_N_LP (20)
    is an IDR that no picture can precede; IDR_W_RADL (19) may have RADL leading pictures and CRA
    (21) RASL ones, so both use the open-GOP gap rule on B-frame streams."""

    slot = DatedKeyframeTests.slot

    def test_is_idr_of_h265_nal_types(self):
        from qsentry.media.worker import _is_idr

        params = hevc_params()
        self.assertEqual([_is_idr(params, hevc_nal(t)) for t in (19, 20, 21, 1)], [False, True, False, False])
        h264 = params_like(True)
        self.assertEqual([_is_idr(h264, nal(t)) for t in (5, 1)], [True, False])
        self.assertFalse(_is_idr(params, nal(5)))  # an H.264 IDR read as H.265 is no IDR_N_LP

    def test_idr_n_lp_gop_is_closed(self):
        # the closed rule (slot one step before the smallest pts), also with a gap after the first
        # mini-GOP (a lost picture) that the gap rule would take for leading pictures
        b = hevc_params()
        self.assertEqual(self.slot(hevc_gop([-2, -1, 3, 1, 2], 20), b)[0], -3)
        self.assertEqual(self.slot(hevc_gop([3, 1, 2, 7, 5, 6], 20), b)[0], 0)

    def test_idr_w_radl_and_cra_use_the_gap_rule(self):
        b = hevc_params()
        for key_type in (19, 21):
            with self.subTest(key_type=key_type):
                self.assertEqual(self.slot(hevc_gop([-2, -1, 3, 1, 2, 6, 4, 5], key_type), b)[0], 0)
                self.assertEqual(self.slot(hevc_gop([3, 1, 2, 7, 5, 6], key_type), b)[0], 4)
        # without B-frames no keyframe has leading pictures
        self.assertEqual(self.slot(hevc_gop([-2, -1, 3, 1, 2], 19), hevc_params(False))[0], -3)


class PrerollStartTests(unittest.TestCase):
    def test_untimed_keyframe_that_leads_the_segment(self):
        packets = rtsp_head(ring_packets(IPPP))
        self.assertEqual(_preroll_start(packets, 0.24), 0)
        self.assertEqual(_preroll_start(packets[:3], 0.24), 0)

    def test_untimed_keyframe_after_a_timed_packet_is_not_dated(self):
        timed = ring_packets(IPPP)
        mid = dataclasses.replace(timed[50], pts=None, dts=None, pts_s=None)
        packets = [timed[49], mid, *timed[51:]]  # a timed packet of the segment before it
        self.assertEqual(_preroll_start(packets, 2.5), 51)  # the next keyframe: timed[100], 4.0 s
        self.assertEqual(packets[51].pts_s, 4.0)

    def test_untimed_keyframe_without_a_timed_packet_in_its_gop(self):
        timed = ring_packets(IPPP)
        head = [dataclasses.replace(p, pts=None, dts=None, pts_s=None) for p in timed[:50]]
        packets = head + timed[50:]
        self.assertEqual(_preroll_start(packets, 2.5), 50)  # the next keyframe: 2.0 s


if __name__ == "__main__":
    unittest.main()
