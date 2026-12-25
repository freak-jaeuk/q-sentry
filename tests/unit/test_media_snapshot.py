"""Snapshots re-decoded from the packet ring (MUST-06 AC3, MUST-05 AC5; design 10장 7 option B)."""

import io
import unittest

import av
import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import H265, IBBP, IPPP, decode_rgb_at, demux, ring_packets
from qsentry.ingest.packet_ring import PacketRing
from qsentry.media import font
from qsentry.media.snapshot import (BOX_COLOR, SnapshotError, box_thickness, decode_frame, draw_boxes, encode_jpeg,
                                    make_snapshot, qscale_for_quality)

BOXES = ((100.0, 80.0, 400.0, 600.0), (700.4, 200.6, 1100.2, 650.9))


def ring_for(path, keep_s=100.0):
    ring = PacketRing(keep_s=keep_s)
    for p in ring_packets(path):
        ring.push(p)
    return ring


def gop_end_target(path):
    """The last frame (display order) of the GOP that starts at 2 s: the costliest target of that GOP."""
    params, pkts = demux(path)
    tb = params.time_base
    pts = max(p[0] for p in pkts if p[0] is not None and 2 <= p[0] * tb < 4)
    return params, pts, float(pts * tb)


class DecodeTargetTests(unittest.TestCase):
    def check_exact(self, path, max_decoded):
        params, target_pts, target_s = gop_end_target(path)
        ring = ring_for(path)
        packets = ring.copy_from(target_s)
        self.assertAlmostEqual(packets[0].pts_s, 2.0)
        frame = decode_frame(packets, params, target_pts=target_pts, target_s=target_s)
        self.assertTrue(frame.exact)
        self.assertEqual(frame.pts, target_pts)
        self.assertAlmostEqual(frame.t_s, target_s)
        self.assertLessEqual(frame.frames_decoded, max_decoded)
        self.assertEqual(frame.rgb.shape, (params.height, params.width, 3))
        reference = decode_rgb_at(path, target_pts)
        np.testing.assert_array_equal(frame.rgb, reference)  # bit-exact, before drawing
        mask = np.zeros(frame.rgb.shape[:2], bool)
        drawn = draw_boxes(frame.rgb, BOXES, ("person", "car"), mask=mask)
        self.assertEqual(drawn, 2)
        self.assertTrue(mask.any())
        np.testing.assert_array_equal(frame.rgb[~mask], reference[~mask])  # untouched outside the drawing
        return frame

    def test_ippp_exact_frame_at_gop_end(self):
        self.check_exact(IPPP, 50)

    def test_ibbp_exact_frame_at_gop_end(self):
        self.check_exact(IBBP, 50)

    def test_h265_exact_frame_at_gop_end(self):
        self.check_exact(H265, 50)

    def test_frames_after_the_target_are_not_needed(self):
        # The ring copy runs to the newest packet; decoding stops at the target.
        params, target_pts, target_s = gop_end_target(IPPP)
        frame = decode_frame(ring_for(IPPP).copy_from(2.5), params, target_pts=target_pts, target_s=target_s)
        self.assertEqual(frame.frames_decoded, 50)

    def test_target_without_pts_takes_last_frame_at_or_before(self):
        params, pkts = demux(IPPP)
        tb = float(params.time_base)
        ring = ring_for(IPPP)
        t = 3.0 + 0.5 / 25  # between two frames
        frame = decode_frame(ring.copy_from(t), params, target_pts=None, target_s=t)
        self.assertFalse(frame.exact)
        self.assertAlmostEqual(frame.t_s, 3.0)
        self.assertEqual(frame.pts, round(3.0 / tb))
        exact = decode_frame(ring.copy_from(3.0), params, target_pts=None, target_s=3.0)
        self.assertTrue(exact.exact)

    def test_missing_target_pts_falls_back(self):
        params, target_pts, target_s = gop_end_target(IPPP)
        frame = decode_frame(ring_for(IPPP).copy_from(target_s), params, target_pts=target_pts + 1, target_s=target_s)
        self.assertFalse(frame.exact)
        self.assertEqual(frame.pts, target_pts)

    def test_looped_file_offset(self):
        # Second pass of a looping file: ring pts restart, pts_s and SampleMeta.pts carry the offset.
        params, pkts = demux(IPPP)
        tb = params.time_base
        ring = PacketRing(keep_s=10)
        for p in ring_packets(IPPP, loops=2):
            ring.push(p)
        loop_ticks = 200 * 512  # 8 s at 1/12800
        target_raw = max(p[0] for p in pkts if 2 <= p[0] * tb < 4)
        target_s = float((target_raw + loop_ticks) * tb)
        frame = decode_frame(ring.copy_from(target_s), params, target_pts=target_raw + loop_ticks, target_s=target_s)
        self.assertTrue(frame.exact)
        np.testing.assert_array_equal(frame.rgb, decode_rgb_at(IPPP, target_raw))

    def test_copy_not_starting_at_a_keyframe_fails(self):
        params, target_pts, target_s = gop_end_target(IPPP)
        packets = ring_for(IPPP).copy_from(target_s)[1:]
        with self.assertRaisesRegex(SnapshotError, "keyframe"):
            decode_frame(packets, params, target_pts=target_pts, target_s=target_s)
        with self.assertRaises(SnapshotError):
            decode_frame([], params, target_pts=target_pts, target_s=target_s)

    def test_decode_budget(self):
        params, target_pts, target_s = gop_end_target(IPPP)
        with self.assertRaisesRegex(SnapshotError, "10 decoded frames"):
            decode_frame(ring_for(IPPP).copy_from(target_s), params, target_pts=target_pts, target_s=target_s,
                         max_frames=10)

    def test_target_before_every_frame(self):
        params, pkts = demux(IPPP)
        packets = ring_for(IPPP).copy_from(2.0)
        with self.assertRaisesRegex(SnapshotError, "no decodable frame"):
            decode_frame(packets, params, target_pts=None, target_s=1.0)

    def test_other_segment_packets_are_not_decoded(self):
        params, target_pts, target_s = gop_end_target(IPPP)
        packets = ring_for(IPPP).copy_from(2.0)
        import dataclasses
        cut = [p if i < 10 else dataclasses.replace(p, params_version=1) for i, p in enumerate(packets)]
        frame = decode_frame(cut, params, target_pts=target_pts, target_s=target_s)
        self.assertFalse(frame.exact)
        self.assertLessEqual(frame.frames_decoded, 10)


class DrawTests(unittest.TestCase):
    def test_outline_geometry_and_colour(self):
        img = np.zeros((720, 1280, 3), np.uint8)
        mask = np.zeros((720, 1280), bool)
        self.assertEqual(draw_boxes(img, [(100, 80, 400, 600)], mask=mask), 1)
        t = box_thickness(720)
        self.assertEqual(t, 2)
        yellow = np.array(BOX_COLOR, np.uint8)
        for y, x in ((80, 250), (81, 250), (599, 250), (598, 250), (300, 100), (300, 101), (300, 399), (300, 398)):
            np.testing.assert_array_equal(img[y, x], yellow, err_msg=f"edge pixel {(y, x)}")
        for y, x in ((79, 250), (82, 250), (600, 250), (300, 99), (300, 102), (300, 400), (300, 250)):
            np.testing.assert_array_equal(img[y, x], 0, err_msg=f"pixel {(y, x)} must stay")
        self.assertEqual(int(mask.sum()), int((img.sum(axis=2) > 0).sum()))

    def test_thickness_by_resolution(self):
        self.assertEqual(box_thickness(1080), 3)
        img = np.zeros((1080, 1920, 3), np.uint8)
        draw_boxes(img, [(10, 10, 100, 100)])
        self.assertTrue(img[12, 50].any() and not img[13, 50].any())

    def test_boxes_outside_or_invalid_are_skipped(self):
        img = np.zeros((100, 200, 3), np.uint8)
        boxes = [(float("nan"), 0, 10, 10), (300, 10, 400, 50), (-50, -50, -1, -1), (1, 2, 3), "x"]
        self.assertEqual(draw_boxes(img, boxes), 0)
        self.assertFalse(img.any())

    def test_partly_outside_box_draws_only_visible_edges(self):
        img = np.zeros((100, 200, 3), np.uint8)
        self.assertEqual(draw_boxes(img, [(-20, 10, 50, 300)]), 1)  # left and bottom edges are outside
        drawn = img.any(axis=2)
        self.assertFalse(drawn[50, 0:2].any())
        self.assertTrue(drawn[50, 48:50].all())  # right edge
        self.assertTrue(drawn[10:12, 0:50].all())  # top edge, clipped at x = 0
        self.assertFalse(drawn[98:100, 2:40].any())

    def test_swapped_corners(self):
        a = np.zeros((100, 200, 3), np.uint8)
        b = np.zeros((100, 200, 3), np.uint8)
        draw_boxes(a, [(10, 10, 60, 50)])
        draw_boxes(b, [(60, 50, 10, 10)])
        np.testing.assert_array_equal(a, b)

    def test_label_above_box_and_inside_at_the_top(self):
        img = np.zeros((720, 1280, 3), np.uint8)
        mask = np.zeros((720, 1280), bool)
        draw_boxes(img, [(300, 200, 500, 400)], ["person"], mask=mask)
        bits = font.render("person", scale=2)
        self.assertEqual(bits.shape, (14, 6 * 6 * 2 - 2))
        above = mask[200 - 18:200, 300:300 + bits.shape[1] + 4]
        self.assertTrue(above.all())  # dark background box with the text
        img2 = np.zeros((720, 1280, 3), np.uint8)
        mask2 = np.zeros((720, 1280), bool)
        draw_boxes(img2, [(300, 0, 500, 400)], ["car"], mask=mask2)
        self.assertTrue(mask2[2:2 + 18, 300:338].all())  # no room above: inside, below the top edge
        self.assertFalse(mask2[2:2 + 18, 338:340].any())
        self.assertEqual(font.render("", 2).size, 0)
        self.assertEqual(font.render("ab~", 1).shape, (7, 17))  # unknown character -> '?'


class JpegTests(unittest.TestCase):
    def test_snapshot_jpeg_decodes_at_source_resolution_with_boxes(self):
        params, target_pts, target_s = gop_end_target(IPPP)
        ring = ring_for(IPPP)
        jpeg, frame, drawn = make_snapshot(ring.copy_from(target_s), params, target_pts=target_pts, target_s=target_s,
                                           boxes=BOXES, labels=("person", "car"), quality=85)
        self.assertEqual(drawn, 2)
        self.assertEqual(jpeg[:2], b"\xff\xd8")
        self.assertNotIn(b"Lavc", jpeg)  # bit-exact: no encoder version string
        with av.open(io.BytesIO(jpeg)) as c:
            img = next(c.decode(video=0))
            self.assertEqual((img.width, img.height), (1280, 720))
            rgb = img.reformat(format="rgb24", threads=1).to_ndarray().astype(int)
        # Box edges survive the JPEG: the middle of each edge line is still yellow.
        for y, x in ((80, 250), (599, 250), (300, 100), (300, 399), (201, 900), (650, 900), (400, 701), (400, 1100)):
            r, g, b = rgb[y, x]
            self.assertTrue(r > 170 and g > 170 and b < 110, f"pixel {(y, x)} = {(r, g, b)}")
        # Away from the drawing the JPEG is close to the decoded frame.
        ref = frame.rgb.astype(int)
        self.assertLess(np.abs(rgb[300:500, 450:650] - ref[300:500, 450:650]).mean(), 6.0)

    def test_quality_and_determinism(self):
        params, target_pts, target_s = gop_end_target(IBBP)
        frame = decode_frame(ring_for(IBBP).copy_from(target_s), params, target_pts=target_pts, target_s=target_s)
        hi = encode_jpeg(frame.rgb, 95)
        lo = encode_jpeg(frame.rgb, 40)
        self.assertGreater(len(hi), len(lo) * 1.3)
        self.assertEqual(encode_jpeg(frame.rgb, 95), hi)

    def test_quality_mapping(self):
        self.assertEqual(qscale_for_quality(100), 2)
        self.assertEqual(qscale_for_quality(1), 31)
        self.assertEqual(qscale_for_quality(85), 6)
        qs = [qscale_for_quality(q) for q in range(1, 101)]
        self.assertEqual(qs, sorted(qs, reverse=True))
        self.assertEqual(qscale_for_quality(500), 2)


if __name__ == "__main__":
    unittest.main()
