"""Duplicate-box suppression within class groups (qsentry.track.dedup, design 10장 16)."""

from __future__ import annotations

import time
import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.types import Detections, ProductClass
from qsentry.track import ChannelTracker, TrackerConfig
from qsentry.track.dedup import dedup_mask, group_table

PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK = (int(c) for c in ProductClass)


def mask(boxes, scores, classes, **kw) -> list[bool]:
    return dedup_mask(np.array(boxes, float), np.array(scores, float), np.array(classes), **kw).tolist()


class DedupTests(unittest.TestCase):
    def test_car_and_truck_on_one_vehicle(self):
        car = (100, 100, 300, 220)
        truck = (102, 101, 301, 221)
        self.assertEqual(mask([car, truck], [0.6, 0.8], [CAR, TRUCK]), [False, True])
        self.assertEqual(mask([car, truck], [0.8, 0.6], [CAR, TRUCK]), [True, False])

    def test_same_class_duplicates(self):
        a = (10, 10, 60, 160)
        self.assertEqual(mask([a, (11, 10, 61, 161), (300, 10, 350, 160)], [0.7, 0.9, 0.8], [PERSON] * 3),
                         [False, True, True])

    def test_different_groups_never_suppress(self):
        a = (10, 10, 60, 160)
        self.assertEqual(mask([a, a, a], [0.9, 0.8, 0.7], [PERSON, BICYCLE, CAR]), [True, True, True])
        # per-class groups (every class alone): the car/truck pair is kept
        alone = tuple((c.label,) for c in ProductClass)
        self.assertEqual(mask([a, a], [0.9, 0.8], [CAR, TRUCK], groups=alone), [True, True])

    def test_threshold_edges(self):
        a = (0.0, 0.0, 10.0, 10.0)
        exact = (0.0, 0.0, 10.0, 9.0)        # IoU 90 / 100 = 0.9: suppressed (>=)
        below = (0.0, 0.0, 10.0, 8.99)       # IoU 0.899: kept
        self.assertEqual(mask([a, exact], [0.9, 0.8], [CAR, CAR]), [True, False])
        self.assertEqual(mask([a, below], [0.9, 0.8], [CAR, CAR]), [True, True])
        self.assertEqual(mask([a, below], [0.9, 0.8], [CAR, CAR], iou_thr=0.85), [True, False])
        self.assertEqual(mask([a, a], [0.9, 0.8], [CAR, CAR], iou_thr=1.0), [True, False])
        for bad in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                mask([a, a], [0.9, 0.8], [CAR, CAR], iou_thr=bad)

    def test_ties_and_chains(self):
        a = (0, 0, 100, 100)
        # equal scores: the lower class id stays, then the lower index
        self.assertEqual(mask([a, a], [0.8, 0.8], [TRUCK, CAR]), [False, True])
        self.assertEqual(mask([a, a, a], [0.8, 0.8, 0.8], [CAR, CAR, CAR]), [True, False, False])
        # A-B and B-C overlap, A-C do not: A is kept, B suppressed, C kept (suppressed boxes do not suppress)
        b1, b2, b3 = (0, 0, 100, 100), (5, 0, 105, 100), (10, 0, 110, 100)
        self.assertEqual(mask([b1, b2, b3], [0.9, 0.8, 0.7], [CAR] * 3), [True, False, True])

    def test_empty_single_and_malformed(self):
        self.assertEqual(mask(np.zeros((0, 4)), [], []), [])
        self.assertEqual(mask([(0, 0, 10, 10)], [0.5], [CAR]), [True])
        nan = (np.nan, 0, 10, 10)
        a = (0, 0, 10, 10)
        self.assertEqual(mask([nan, a, a], [0.99, 0.5, 0.4], [CAR, CAR, CAR]), [True, True, False])
        self.assertEqual(mask([a, a], [np.nan, 0.5], [CAR, CAR]), [True, True])
        # class ids outside the product classes form groups of their own
        self.assertEqual(mask([a, a, a], [0.9, 0.8, 0.7], [99, 99, -1]), [True, False, True])
        self.assertEqual(mask([a, a], [0.9, 0.8], np.array([CAR, np.nan])), [True, True])
        with self.assertRaises(ValueError):
            mask([a, a], [0.9], [CAR, CAR])

    def test_group_table(self):
        t = group_table()
        self.assertEqual(t[CAR], t[TRUCK])
        self.assertEqual(t[CAR], t[BUS])
        self.assertEqual(t[BICYCLE], t[MOTORCYCLE])
        self.assertNotEqual(t[PERSON], t[CAR])
        t2 = group_table((("car", "truck"),))
        self.assertEqual(t2[CAR], t2[TRUCK])
        self.assertEqual(len(set(t2.tolist())), 5)  # unlisted classes alone
        self.assertEqual(mask([(0, 0, 9, 9), (0, 0, 9, 9)], [0.9, 0.8], [CAR, TRUCK], groups=t2), [True, False])

    def test_three_hundred_boxes(self):
        rng = np.random.default_rng(0)
        xy = rng.uniform(0, 1800, (300, 2))
        wh = rng.uniform(20, 200, (300, 2))
        boxes = np.column_stack([xy, xy + wh])
        boxes[150:160] = boxes[:10] + rng.uniform(-0.2, 0.2, (10, 4))  # ten near-copies (IoU > 0.9)
        scores = rng.uniform(0.3, 1.0, 300)
        classes = rng.choice([CAR, TRUCK, BUS], 300)
        best = []
        for _ in range(5):
            t0 = time.perf_counter()
            keep = dedup_mask(boxes, scores, classes)
            best.append(time.perf_counter() - t0)
        self.assertGreaterEqual(int((~keep[:10] | ~keep[150:160]).sum()), 10)
        np.testing.assert_array_equal(keep, dedup_mask(boxes, scores, classes))  # deterministic
        print(f"\n[dedup bench] 300 boxes: best {min(best) * 1e3:.2f} ms")
        self.assertLess(min(best), 0.05)  # generous bound for a shared server

    def test_tracker_input_one_vehicle_one_track(self):
        # A car/truck pair on one vehicle in every sample: deduplicated input gives one confirmed track.
        # (The tracking stage now deduplicates by itself, see test_channel_tracker_deduplicates; this
        # test feeds it with that switched off.)
        cfg = TrackerConfig(dedup_iou=0.0)
        for dedup, want in ((False, 2), (True, 1)):
            trk = ChannelTracker(cfg)
            for k in range(10):
                x = 100 + 20 * k
                boxes = np.array([[x, 100, x + 200, 220], [x + 2, 101, x + 201, 221]], np.float32)
                scores = np.array([0.6, 0.7], np.float32)
                classes = np.array([CAR, TRUCK], np.int16)
                if dedup:
                    keep = dedup_mask(boxes, scores, classes, cfg.class_groups)
                    boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
                rep = trk.update(Detections(boxes, scores, classes), k * 0.2, k * 18000)
            self.assertEqual(len(rep.confirmed), want, dedup)

    def test_channel_tracker_deduplicates(self):
        # TrackerConfig.dedup_iou (default 0.9): the tracking stage suppresses the duplicate itself,
        # keeps det_track_ids aligned with every detection and counts what it suppressed.
        for cfg, want_tracks, want_suppressed in ((TrackerConfig(), 1, 10), (TrackerConfig(dedup_iou=0.0), 2, 0)):
            trk = ChannelTracker(cfg)
            for k in range(10):
                x = 100 + 20 * k
                boxes = np.array([[x, 100, x + 200, 220], [x + 2, 101, x + 201, 221], [900, 50, 960, 200]], np.float32)
                scores = np.array([0.6, 0.7, 0.8], np.float32)
                classes = np.array([CAR, TRUCK, PERSON], np.int16)
                rep = trk.update(Detections(boxes, scores, classes), k * 0.2, k * 18000)
                self.assertEqual(len(rep.det_track_ids), 3)
            self.assertEqual(len([o for o in rep.confirmed if o.cls != PERSON]), want_tracks)
            self.assertEqual(trk.dedup_suppressed, want_suppressed)
            if want_suppressed:
                self.assertIsNone(rep.det_track_ids[0])  # the lower-scoring car box was suppressed
                self.assertIsNotNone(rep.det_track_ids[1])
                self.assertIsNotNone(rep.det_track_ids[2])

    def test_dedup_iou_validation(self):
        self.assertEqual(TrackerConfig(dedup_iou=1).dedup_iou, 1.0)
        for bad in (-0.1, 1.5, True, "0.9", float("nan"), 10**400):
            with self.assertRaises(ValueError, msg=repr(bad)):
                TrackerConfig(dedup_iou=bad)


if __name__ == "__main__":
    unittest.main()
