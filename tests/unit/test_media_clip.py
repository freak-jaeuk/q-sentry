"""Fragmented MP4 clips remuxed from ring packets without re-encoding (MUST-06 AC1, AC2)."""

import dataclasses
import hashlib
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import (H264_2M, H264_BF, H265, IBBP, IPPP, demux, read_clip, ring_packets,
                                           top_boxes, track_handlers)
from qsentry.media import bitstream
from qsentry.media.clip import ClipError, ClipWriter
from qsentry.media.params import StreamParams


def write_clip(path, params, packets, step=512):
    w = ClipWriter(path, params, step_ticks=step, fsync=False)
    for p in packets:
        w.write(p)
    size, sha = w.finish()
    return w, size, sha


def from_keyframe_at(packets, t_s, n):
    i = next(i for i, p in enumerate(packets) if p.keyframe and p.pts_s >= t_s - 1e-9)
    return packets[i:i + n]


def shown_pts(path):
    """Decoded pts in the decoder's output (picture) order, relative to the first picture."""
    pts = [p for p, _ in read_clip(path)["frames"]]
    return [p - pts[0] for p in pts]


def source_pts(packets):
    """The packets' pts in presentation order, relative to the first keyframe."""
    return [p - packets[0].pts for p in sorted(p.pts for p in packets)]


class BitstreamTests(unittest.TestCase):
    def test_avcc(self):
        params, _ = demux(IPPP)
        self.assertEqual(bitstream.nal_length_size("h264", params.extradata), 4)
        nals = bitstream.parameter_sets("h264", params.extradata)
        self.assertEqual([n[0] & 0x1F for n in nals], [7, 8])  # SPS, PPS

    def test_hvcc(self):
        params, _ = demux(H265)
        self.assertEqual(bitstream.nal_length_size("hevc", params.extradata), 4)
        types = [(n[0] >> 1) & 0x3F for n in bitstream.parameter_sets("hevc", params.extradata)]
        self.assertTrue({32, 33, 34} <= set(types), types)  # VPS, SPS, PPS (+ SEI)

    def test_annexb_and_unknown(self):
        self.assertIsNone(bitstream.nal_length_size("h264", b""))
        self.assertIsNone(bitstream.nal_length_size("h264", b"\x00\x00\x00\x01\x67"))
        self.assertIsNone(bitstream.nal_length_size("mjpeg", b"\x01" * 30))
        data = b"\x00\x00\x00\x01\x67\xaa\x00\x00\x01\x68\xbb\x00\x00\x00\x00\x01\x65\xcc\x00"
        self.assertEqual(bitstream.split_annexb(data), [b"\x67\xaa", b"\x68\xbb", b"\x65\xcc\x00"])
        self.assertEqual(bitstream.parameter_sets("h264", b"\x00\x00\x01\x67\x01\x00\x00\x01\x68\x02"),
                         [b"\x67\x01", b"\x68\x02"])

    def test_length_prefixed_to_annexb(self):
        pkt = (3).to_bytes(4, "big") + b"\x65\x01\x02" + (2).to_bytes(4, "big") + b"\x06\x05"
        self.assertEqual(bitstream.length_prefixed_to_annexb(pkt, 4),
                         b"\x00\x00\x00\x01\x65\x01\x02\x00\x00\x00\x01\x06\x05")
        with self.assertRaises(ValueError):
            bitstream.length_prefixed_to_annexb((9).to_bytes(4, "big") + b"\x65", 4)

    def test_truncated_extradata(self):
        params, _ = demux(IPPP)
        with self.assertRaises(ValueError):
            bitstream.parameter_sets("h264", params.extradata[:9])
        with self.assertRaises(ValueError):
            bitstream.parameter_sets("hevc", demux(H265)[0].extradata[:30])


class ClipWriterTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def check_clip(self, path, packets, params, n_frames, b_frames=False):
        data = path.read_bytes()
        info = read_clip(path)
        self.assertEqual((info["streams"], info["video_streams"], info["audio_streams"]), (1, 1, 0))
        self.assertEqual(info["codec"], params.codec)
        self.assertEqual(info["size"], (params.width, params.height))
        self.assertEqual(len(info["packets"]), n_frames)
        self.assertEqual(len(info["frames"]), n_frames)  # every packet decodes to a frame
        self.assertEqual(info["corrupt_frames"], 0)
        self.assertTrue(info["frames"][0][1], "first decoded frame is a keyframe")
        self.assertTrue(info["packets"][0][2])
        dts = [d for _, d, _ in info["packets"]]
        self.assertEqual(dts, sorted(set(dts)), "dts strictly increasing")
        self.assertTrue(all(p >= d for p, d, _ in info["packets"]), "pts >= dts")
        pts = [p for p, _ in info["frames"]]
        self.assertEqual(pts, sorted(pts))
        delay = pts[0]
        self.assertGreaterEqual(delay, 0)
        if not b_frames:
            self.assertEqual(delay, 0)
        else:
            self.assertLessEqual(delay * info["time_base"], 0.2)  # the reorder delay, a few frames
        boxes = [k for k, _ in top_boxes(data)]
        self.assertEqual(boxes[:2], ["ftyp", "moov"])
        self.assertEqual(boxes.count("moof"), boxes.count("mdat"))
        keys = sum(1 for p in packets if p.keyframe)
        self.assertEqual(boxes.count("moof"), keys)  # one fragment per GOP
        self.assertEqual(track_handlers(data), [b"vide"])  # one video track, no audio track
        return info

    def test_ippp_30s_from_looped_clip(self):
        params, _ = demux(IPPP)
        pkts = from_keyframe_at(ring_packets(IPPP, loops=5), 2.0, 750)  # crosses three loop boundaries
        path = self.dir / "ippp.mp4"
        w, size, sha = write_clip(path, params, pkts)
        self.assertEqual((w.packets, w.keyframes), (750, 15))
        self.assertAlmostEqual(w.covered_s(), 30.0)
        self.assertEqual(sha, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(size, path.stat().st_size)
        self.check_clip(path, pkts, params, 750)

    def test_ibbp_from_looped_clip(self):
        params, _ = demux(IBBP)
        pkts = from_keyframe_at(ring_packets(IBBP, loops=3), 2.0, 500)
        path = self.dir / "ibbp.mp4"
        write_clip(path, params, pkts)
        self.check_clip(path, pkts, params, 500, b_frames=True)

    def test_h265(self):
        params, _ = demux(H265)
        pkts = from_keyframe_at(ring_packets(H265), 10.0, 750)
        path = self.dir / "h265.mp4"
        write_clip(path, params, pkts)
        self.check_clip(path, pkts, params, 750)

    def test_bframe_2mbps(self):
        params, _ = demux(H264_BF)
        pkts = from_keyframe_at(ring_packets(H264_BF), 10.0, 750)
        path = self.dir / "bf.mp4"
        write_clip(path, params, pkts)
        self.check_clip(path, pkts, params, 750, b_frames=True)

    def test_same_input_same_bytes(self):
        for src in (IPPP, IBBP):
            params, _ = demux(src)
            pkts = from_keyframe_at(ring_packets(src, loops=2), 2.0, 300)
            a, b = self.dir / "a.mp4", self.dir / "b.mp4"
            write_clip(a, params, pkts)
            write_clip(b, params, pkts)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertNotIn(b"Lavf", a.read_bytes())  # no muxer version string (bitexact)

    def test_annexb_source_like_rtsp(self):
        # RTSP delivers Annex B packets; the extradata holds Annex B parameter sets (SDP) or nothing.
        params, _ = demux(IPPP)
        sets = bitstream.parameter_sets("h264", params.extradata)
        pkts = from_keyframe_at(ring_packets(IPPP), 2.0, 100)
        annexb = [dataclasses.replace(p, data=bitstream.length_prefixed_to_annexb(p.data, 4)) for p in pkts]
        sdp = dataclasses.replace(params, extradata=bitstream.annexb(sets))
        write_clip(self.dir / "sdp.mp4", sdp, annexb)
        self.check_clip(self.dir / "sdp.mp4", annexb, sdp, 100)
        inband = [dataclasses.replace(p, data=bitstream.annexb(sets) + p.data) if p.keyframe else p for p in annexb]
        bare = dataclasses.replace(params, extradata=b"")
        write_clip(self.dir / "inband.mp4", bare, inband)
        self.check_clip(self.dir / "inband.mp4", inband, bare, 100)
        with self.assertRaisesRegex(ClipError, "parameter sets"):
            write_clip(self.dir / "none.mp4", bare, annexb)

    def test_missing_timestamps_are_filled(self):
        params, _ = demux(IBBP)
        pkts = from_keyframe_at(ring_packets(IBBP), 2.0, 100)
        holes = []
        for i, p in enumerate(pkts):
            if i in (3, 4):
                p = dataclasses.replace(p, dts=None)
            elif i == 30:
                p = dataclasses.replace(p, dts=None, pts=None, pts_s=None)
            holes.append(p)
        path = self.dir / "holes.mp4"
        write_clip(path, params, holes)
        info = read_clip(path)
        dts = [d for _, d, _ in info["packets"]]
        self.assertEqual(len(dts), 100)
        self.assertEqual(dts, sorted(set(dts)))
        self.assertGreaterEqual(len(info["frames"]), 99)

    def check_b_frames_shown_in_order(self, packets, missing):
        """Write IBBP ``packets`` with the dts of the packets at ``missing`` (decode order) removed:
        the clip shows every picture in presentation order at its own pts (within one tick, the
        repair of a dts that collides with the previous one)."""
        params, _ = demux(IBBP)
        self.assertTrue(params.has_b_frames)
        holed = [dataclasses.replace(p, dts=None) if i in missing else p for i, p in enumerate(packets)]
        path = self.dir / f"missing_{len(missing)}.mp4"
        write_clip(path, params, holed)
        info = read_clip(path)
        self.assertEqual((len(info["packets"]), len(info["frames"])), (len(packets),) * 2)
        dts = [d for _, d, _ in info["packets"]]
        self.assertEqual(dts, sorted(set(dts)), "dts strictly increasing")
        self.assertTrue(all(p >= d for p, d, _ in info["packets"]), "pts >= dts")
        shown, want = shown_pts(path), source_pts(packets)
        self.assertEqual(shown, sorted(set(shown)), "pictures shown in order (no pts inversion)")
        self.assertEqual(len(shown), len(want))
        worst = max(abs(a - b) for a, b in zip(shown, want))
        self.assertLessEqual(worst, 1, f"pts moved by {worst} ticks: {list(zip(shown, want))[:8]}")

    def test_b_frame_stream_without_any_dts(self):
        # A source that gives no dts at all (the fill path: dts from the previous dts, below pts).
        pkts = ring_packets(IBBP)[:60]
        self.check_b_frames_shown_in_order(pkts, set(range(60)))

    def test_b_frame_stream_with_a_run_of_missing_dts(self):
        # RTSP B-frame cameras give dts None for some packets (the sim camera: the first ones).
        pkts = from_keyframe_at(ring_packets(IBBP), 2.0, 60)
        self.check_b_frames_shown_in_order(pkts, set(range(1, 3)) | set(range(10, 21)))

    def test_repeated_dts_is_repaired(self):
        # Packet 5 repeats the dts of packet 4 (a camera repeating a timestamp): dts = previous + 1.
        params, _ = demux(IPPP)
        pkts = ring_packets(IPPP)[:60]
        pkts[5] = dataclasses.replace(pkts[5], dts=pkts[4].dts)
        path = self.dir / "dup.mp4"
        w, _, _ = write_clip(path, params, pkts)
        self.assertEqual(w.packets, 60)
        info = read_clip(path)
        self.assertEqual(len(info["frames"]), 60)
        dts = [d for _, d, _ in info["packets"]]
        self.assertEqual(dts, sorted(set(dts)))
        self.assertEqual(dts[5], dts[4] + 1)
        self.assertTrue(all(p >= d for p, d, _ in info["packets"]))
        self.assertEqual(shown_pts(path), source_pts(pkts))  # no picture moved

    def test_pts_below_dts_is_repaired(self):
        # Packet 5 shown one frame before it is decoded (a broken pts): pts = dts.
        params, _ = demux(IPPP)
        pkts = ring_packets(IPPP)[:60]
        tb = float(params.time_base)
        bad = pkts[5].dts - 512
        pkts[5] = dataclasses.replace(pkts[5], pts=bad, pts_s=bad * tb)
        path = self.dir / "below.mp4"
        w, _, _ = write_clip(path, params, pkts)
        self.assertEqual(w.packets, 60)
        info = read_clip(path)
        self.assertEqual(len(info["frames"]), 60)
        dts = [d for _, d, _ in info["packets"]]
        self.assertEqual(dts, sorted(set(dts)))
        self.assertTrue(all(p >= d for p, d, _ in info["packets"]))
        self.assertEqual(info["packets"][5][0], info["packets"][5][1])  # its pts raised to its dts

    def test_first_packet_must_be_a_timed_keyframe(self):
        params, _ = demux(IPPP)
        pkts = from_keyframe_at(ring_packets(IPPP), 2.0, 10)
        path = self.dir / "bad.mp4"
        w = ClipWriter(path, params, step_ticks=512, fsync=False)
        with self.assertRaisesRegex(ClipError, "keyframe"):
            w.write(pkts[1])
        with self.assertRaisesRegex(ClipError, "keyframe"):
            w.write(dataclasses.replace(pkts[0], pts=None, pts_s=None))
        self.assertTrue(w.abort())
        self.assertFalse(path.exists())

    def test_leading_pictures_of_an_open_gop_are_dropped(self):
        params, _ = demux(IPPP)
        pkts = from_keyframe_at(ring_packets(IPPP), 2.0, 50)
        stray = dataclasses.replace(pkts[1], pts=pkts[0].pts - 512, dts=pkts[0].dts - 1, pts_s=pkts[0].pts_s - 0.04)
        path = self.dir / "lead.mp4"
        w = ClipWriter(path, params, step_ticks=512, fsync=False)
        written = [w.write(p) for p in [pkts[0], stray, *pkts[1:]]]
        w.finish()
        self.assertEqual(written.count(False), 1)
        self.assertEqual(w.dropped_leading, 1)
        self.assertEqual(len(read_clip(path)["frames"]), 50)

    def test_other_codec_params_from_stream(self):
        params, _ = demux(H264_2M)
        self.assertEqual((params.codec, params.width, params.height), ("h264", 1280, 720))
        self.assertEqual(params.frame_step_ticks(), 512)
        self.assertTrue(params.same_bitstream(dataclasses.replace(params, pix_fmt=None, has_b_frames=True)))
        self.assertFalse(params.same_bitstream(dataclasses.replace(params, width=640)))
        self.assertFalse(params.same_bitstream(None))
        self.assertIsInstance(params, StreamParams)


if __name__ == "__main__":
    unittest.main()
