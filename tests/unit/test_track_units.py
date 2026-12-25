"""Unit tests of the tracker building blocks: Kalman filter, matching, configuration, records."""

from __future__ import annotations

import json
import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.track import MultiObjectTracker, TrackerConfig, update_fields
from qsentry.track.kalman import BoxKalman, cxcywh_to_xyxy, xyxy_to_cxcywh
from qsentry.track.matching import assign, center_distance_matrix, iou_matrix, size_ratio_matrix


def make_kf(cfg: TrackerConfig | None = None) -> BoxKalman:
    c = cfg or TrackerConfig()
    return BoxKalman(c.meas_pos_std, c.meas_size_std, c.accel_pos_std, c.accel_size_std, c.init_vel_pos_std,
                     c.init_vel_size_std)


class KalmanTests(unittest.TestCase):
    def test_initiate(self):
        kf = make_kf()
        mean, cov = kf.initiate(np.array([[100.0, 200.0, 40.0, 90.0]]))
        np.testing.assert_array_equal(mean[0, :4], [100, 200, 40, 90])
        np.testing.assert_array_equal(mean[0, 4:], 0)
        self.assertTrue(np.all(np.diag(cov[0]) > 0))
        self.assertEqual(np.count_nonzero(cov[0] - np.diag(np.diag(cov[0]))), 0)
        # Noise scales with the box: a box twice as large has four times the variances.
        _, cov2 = kf.initiate(np.array([[100.0, 200.0, 80.0, 180.0]]))
        np.testing.assert_allclose(np.diag(cov2[0]), 4 * np.diag(cov[0]))

    def test_predict_moves_by_velocity_times_dt(self):
        kf = make_kf()
        mean, cov = kf.initiate(np.array([[100.0, 200.0, 40.0, 90.0]]))
        mean[0, 4:8] = [50.0, -20.0, 0.0, 0.0]
        kf.predict(mean, cov, 0.4)
        np.testing.assert_allclose(mean[0, :4], [120.0, 192.0, 40.0, 90.0])
        kf.predict(mean, cov, 0.0)  # no time: no change
        np.testing.assert_allclose(mean[0, :4], [120.0, 192.0, 40.0, 90.0])

    def test_prediction_depends_only_on_elapsed_time(self):
        # Two 0.2 s steps equal one 0.4 s step (exact CWNA discretisation, PTS-based dt).
        kf = make_kf()
        m1, c1 = kf.initiate(np.array([[100.0, 200.0, 40.0, 90.0], [500.0, 300.0, 60.0, 150.0]]))
        m1[:, 4:6] = [[30.0, 5.0], [-80.0, 12.0]]
        m2, c2 = m1.copy(), c1.copy()
        kf.predict(m1, c1, 0.2)
        kf.predict(m1, c1, 0.2)
        kf.predict(m2, c2, 0.4)
        np.testing.assert_allclose(m1, m2, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(c1, c2, rtol=1e-12, atol=1e-9)

    def test_update_shrinks_uncertainty_and_stays_symmetric(self):
        kf = make_kf()
        mean, cov = kf.initiate(np.array([[100.0, 200.0, 40.0, 90.0]]))
        kf.predict(mean, cov, 0.2)
        new_mean, new_cov = kf.update(mean, cov, np.array([[110.0, 205.0, 41.0, 92.0]]))
        np.testing.assert_allclose(new_cov, new_cov.transpose(0, 2, 1))
        self.assertTrue(np.all(np.linalg.eigvalsh(new_cov[0]) > 0))
        self.assertTrue(np.all(np.diag(new_cov[0]) <= np.diag(cov[0]) + 1e-12))
        self.assertTrue(100.0 < new_mean[0, 0] <= 110.0)

    def test_velocity_from_two_measurements(self):
        # With a wide velocity prior the second detection sets the velocity almost entirely.
        kf = make_kf()
        mean, cov = kf.initiate(np.array([[100.0, 300.0, 70.0, 180.0]]))
        kf.predict(mean, cov, 0.2)
        mean, cov = kf.update(mean, cov, np.array([[170.0, 300.0, 70.0, 180.0]]))  # +70 px in 0.2 s
        self.assertGreater(mean[0, 4], 0.95 * 350.0)
        self.assertLess(mean[0, 4], 1.01 * 350.0)

    def test_batched_update_equals_row_by_row(self):
        kf = make_kf()
        z0 = np.array([[100.0, 200.0, 40.0, 90.0], [600.0, 400.0, 80.0, 200.0], [50.0, 60.0, 10.0, 20.0]])
        mean, cov = kf.initiate(z0)
        kf.predict(mean, cov, 0.2)
        z = z0 + np.array([[5.0, -3.0, 1.0, 2.0], [-12.0, 8.0, -2.0, 3.0], [1.0, 1.0, 0.5, -0.5]])
        bm, bc = kf.update(mean, cov, z)
        for i in range(3):
            m, c = kf.update(mean[i:i + 1], cov[i:i + 1], z[i:i + 1])
            np.testing.assert_allclose(bm[i], m[0], rtol=1e-12)
            np.testing.assert_allclose(bc[i], c[0], rtol=1e-12)

    def test_box_conversions_round_trip(self):
        b = np.array([[10.0, 20.0, 50.0, 120.0], [0.5, 0.25, 3.5, 8.25]])
        np.testing.assert_allclose(cxcywh_to_xyxy(xyxy_to_cxcywh(b)), b)


class MatchingTests(unittest.TestCase):
    def test_iou(self):
        a = np.array([[0.0, 0.0, 10.0, 10.0]])
        b = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 0.0, 15.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
        np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1.0 / 3.0, 0.0]])
        self.assertEqual(iou_matrix(a, np.zeros((0, 4))).shape, (1, 0))

    def test_shift_of_d_widths_gives_iou_and_distance(self):
        # IoU of a box shifted sideways by d widths is (1 - d) / (1 + d) (analysis R-E3).
        a = np.array([[100.0, 100.0, 170.0, 280.0]])
        for d in (0.2, 0.5, 1.0):
            b = a + np.array([70.0 * d, 0, 70.0 * d, 0])
            self.assertAlmostEqual(float(iou_matrix(a, b)[0, 0]), max(0.0, (1 - d) / (1 + d)), places=9)
            self.assertAlmostEqual(float(center_distance_matrix(a, b)[0, 0]), d, places=9)
        down = a + np.array([0, 180.0, 0, 180.0])
        self.assertAlmostEqual(float(center_distance_matrix(a, down)[0, 0]), 1.0, places=9)

    def test_size_ratio(self):
        a = np.array([[0.0, 0.0, 10.0, 20.0]])
        b = np.array([[0.0, 0.0, 20.0, 20.0], [0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 20.0]])
        np.testing.assert_allclose(size_ratio_matrix(a, b), [[2.0, 2.0, 1.0]])

    def test_strong_pair_beats_two_weak_pairs(self):
        # Track 0 overlaps det 0 strongly; the only full matching uses two weak pairs instead.
        sim = np.array([[0.9, 0.3], [0.3, 0.1]])
        gate = 0.2
        r, c = assign(1 - sim, sim >= gate, 0.5 * (1 - gate))
        self.assertEqual(list(zip(r.tolist(), c.tolist())), [(0, 0)])

    def test_max_cardinality_with_large_unmatched_cost(self):
        cost = np.array([[0.3, 0.6], [0.2, 5.0]])
        valid = np.array([[True, True], [True, False]])
        r, c = assign(cost, valid, 100.0)
        self.assertEqual(list(zip(r.tolist(), c.tolist())), [(0, 1), (1, 0)])

    def test_gate_and_isolated_pairs(self):
        cost = np.array([[0.1, 0.9, 0.9], [0.9, 0.9, 0.2], [0.9, 0.9, 0.9]])
        valid = cost < 0.5
        r, c = assign(cost, valid, 0.4)
        self.assertEqual(list(zip(r.tolist(), c.tolist())), [(0, 0), (1, 2)])
        r, c = assign(np.zeros((0, 3)), np.zeros((0, 3), bool), 0.4)
        self.assertEqual(r.size, 0)

    def test_assignment_is_deterministic_with_ties(self):
        cost = np.full((4, 4), 0.5)
        valid = np.ones((4, 4), bool)
        first = assign(cost, valid, 0.4)
        for _ in range(5):
            again = assign(cost.copy(), valid.copy(), 0.4)
            np.testing.assert_array_equal(first[0], again[0])
            np.testing.assert_array_equal(first[1], again[1])
        self.assertEqual(sorted(first[1].tolist()), [0, 1, 2, 3])


class ConfigTests(unittest.TestCase):
    def test_defaults(self):
        cfg = TrackerConfig()
        self.assertEqual(cfg.lost_buffer_s, 1.5)
        self.assertIsNone(TrackerConfig(center_gate=None).center_gate)
        self.assertEqual(TrackerConfig.from_mapping(cfg.as_dict()), cfg)
        self.assertEqual(TrackerConfig.from_mapping(None), cfg)

    def test_lost_buffer_range(self):
        for ok in (1.0, 1.5, 2.0):
            TrackerConfig(lost_buffer_s=ok)
        for bad in (0.5, 0.99, 2.01, 30):
            with self.assertRaises(ValueError):
                TrackerConfig(lost_buffer_s=bad)

    def test_rejects_bad_values(self):
        bad = [
            {"low_score": 0.5, "high_score": 0.4},
            {"new_track_score": 0.3},
            {"high_score": 0.0},
            {"iou_gate": 1.5},
            {"center_gate": -1.0},
            {"center_gate": 5.0},
            {"size_ratio_gate": 0.5},
            {"min_hits": 0},
            {"min_hits": 2.0},
            {"fuse_score_first": 1},
            {"trajectory_s": 0.5},
            {"accel_pos_std": 0},
            {"direction_k": True},
        ]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                TrackerConfig(**kw)

    def test_from_mapping_rejects_unknown_keys(self):
        with self.assertRaises(ValueError):
            TrackerConfig.from_mapping({"track_buffer": 30})


class RecordTests(unittest.TestCase):
    def test_update_fields_are_compact_and_deterministic(self):
        trk = MultiObjectTracker()
        out = []
        for k in range(4):
            x = 100.0 + 20 * k
            boxes = np.array([[x, 100, x + 50, 220], [900, 500, 960, 650]], np.float32)
            upd = trk.update(boxes, np.array([0.91234567, 0.5], np.float32), np.array([0, 2], np.int16), k / 5,
                             pts=k * 18000)
            out.append(json.dumps(update_fields(upd), separators=(",", ":")))
        rec = json.loads(out[-1])
        self.assertEqual(set(rec), {"trk", "det_tid"})
        self.assertEqual(rec["det_tid"], [1, 2])
        row = rec["trk"][0]
        self.assertEqual(row[:3], [1, "person", "confirmed"])
        self.assertEqual(row[3], 0.9123)
        self.assertEqual(len(row), 13)
        self.assertEqual(row[8], 0.0)      # first_t
        self.assertEqual(row[9], 0.6)      # last_t
        self.assertEqual(row[10], 4)       # hits
        self.assertEqual(rec["trk"][1][1], "car")
        # Same input, same text.
        trk2 = MultiObjectTracker()
        out2 = []
        for k in range(4):
            x = 100.0 + 20 * k
            boxes = np.array([[x, 100, x + 50, 220], [900, 500, 960, 650]], np.float32)
            upd = trk2.update(boxes, np.array([0.91234567, 0.5], np.float32), np.array([0, 2], np.int16), k / 5,
                              pts=k * 18000)
            out2.append(json.dumps(update_fields(upd), separators=(",", ":")))
        self.assertEqual(out, out2)

    def test_removed_ids_field(self):
        trk = MultiObjectTracker()
        trk.update(np.array([[10, 10, 50, 100]], np.float32), [0.9], [0], 0.0)
        upd = trk.update(np.zeros((0, 4), np.float32), [], [], 0.2)  # tentative track survives one miss
        self.assertNotIn("trk_removed", update_fields(upd))
        upd = trk.update(np.zeros((0, 4), np.float32), [], [], 0.4)  # deleted at the second miss
        self.assertEqual(update_fields(upd)["trk_removed"], [1])
        # Without the miss tolerance (reference behaviour) the first miss deletes it.
        trk = MultiObjectTracker(TrackerConfig(tentative_max_misses=0))
        trk.update(np.array([[10, 10, 50, 100]], np.float32), [0.9], [0], 0.0)
        upd = trk.update(np.zeros((0, 4), np.float32), [], [], 0.2)
        self.assertEqual(update_fields(upd)["trk_removed"], [1])


if __name__ == "__main__":
    unittest.main()
