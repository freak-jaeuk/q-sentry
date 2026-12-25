"""Rule geometry: shape validation, point in polygon, overlap area (vectorized against the
Sutherland-Hodgman reference), step crossings and distances (qsentry.rules.geometry)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.rules import geometry as g


def star(rng: np.random.Generator, n: int, cx: float, cy: float, r0: float, r1: float) -> list[tuple[float, float]]:
    """A random star-shaped (generally concave, never self-intersecting) polygon."""
    ang = np.sort(rng.uniform(0, 2 * math.pi, n))
    ang += np.linspace(0, 1e-3, n)  # strictly increasing
    rad = rng.uniform(r0, r1, n)
    return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a, r in zip(ang, rad)]


class ValidationTests(unittest.TestCase):
    def test_valid_polygon_and_closing_vertex(self):
        sq = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]
        self.assertEqual(len(g.check_polygon(sq)), 4)
        self.assertEqual(len(g.check_polygon(sq + [[0.1, 0.1]])), 4)  # closed ring accepted

    def test_tolerance_is_clamped(self):
        p = g.check_polygon([[-0.0000005, 0.0], [1.0000005, 0.0], [1.0, 1.0]])
        self.assertEqual(p[0], (0.0, 0.0))
        self.assertEqual(p[1], (1.0, 0.0))

    def test_rejections(self):
        bad = {
            "two points": [[0.1, 0.1], [0.2, 0.2]],
            "out of range": [[0.1, 0.1], [1.2, 0.1], [0.5, 0.5]],
            "negative": [[-0.1, 0.1], [0.5, 0.1], [0.5, 0.5]],
            "nan": [[0.1, 0.1], [float("nan"), 0.1], [0.5, 0.5]],
            "inf": [[0.1, 0.1], [float("inf"), 0.1], [0.5, 0.5]],
            "bool": [[True, 0.1], [0.5, 0.1], [0.5, 0.5]],
            "string": [["0.1", 0.1], [0.5, 0.1], [0.5, 0.5]],
            "triple": [[0.1, 0.1, 0.0], [0.5, 0.1], [0.5, 0.5]],
            "repeated vertex": [[0.1, 0.1], [0.1, 0.1], [0.5, 0.1], [0.5, 0.5]],
            "zero area": [[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]],
            "bowtie": [[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]],
            "fold back": [[0.1, 0.1], [0.5, 0.1], [0.3, 0.1], [0.3, 0.5]],
            "vertex touches edge": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.3, 0.1], [0.1, 0.5]],
            "not a list": "0.1,0.1",
        }
        for name, poly in bad.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    g.check_polygon(poly)

    def test_polyline(self):
        self.assertEqual(len(g.check_polyline([[0.5, 0.2], [0.5, 0.9]])), 2)
        self.assertEqual(len(g.check_polyline([[0.1, 0.5], [0.5, 0.5], [0.5, 0.9]])), 3)
        for name, pts in {
            "one point": [[0.5, 0.5]],
            "zero length": [[0.5, 0.2], [0.5, 0.2]],
            "self-crossing": [[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]],
            "fold back": [[0.1, 0.5], [0.5, 0.5], [0.3, 0.5]],
        }.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    g.check_polyline(pts)


class ContainsTests(unittest.TestCase):
    def test_convex_and_concave(self):
        u_shape = [(0, 0), (30, 0), (30, 30), (20, 30), (20, 10), (10, 10), (10, 30), (0, 30)]
        es = g.EdgeSet([np.array(u_shape, float), np.array([(100, 100), (200, 100), (200, 200), (100, 200)], float)],
                       closed=True)
        pts = np.array([(5, 20), (15, 20), (15, 5), (25, 25), (150, 150), (99, 150), (50, 50)], float)
        inside = es.contains(pts[:, 0], pts[:, 1])
        self.assertEqual(inside[:, 0].tolist(), [True, False, True, True, False, False, False])
        self.assertEqual(inside[:, 1].tolist(), [False, False, False, False, True, False, False])

    def test_shared_edge_belongs_to_exactly_one(self):
        left = np.array([(0, 0), (10, 0), (10, 10), (0, 10)], float)
        right = np.array([(10, 0), (20, 0), (20, 10), (10, 10)], float)
        es = g.EdgeSet([left, right], closed=True)
        ys = np.linspace(0.5, 9.5, 19)
        res = es.contains(np.full(19, 10.0), ys)
        self.assertTrue(np.all(res.sum(axis=1) == 1))  # never both, never neither


class OverlapTests(unittest.TestCase):
    def test_matches_clipping_reference_on_concave_polygons(self):
        rng = np.random.default_rng(42)
        polys = [star(rng, int(rng.integers(5, 14)), rng.uniform(200, 800), rng.uniform(200, 800), 30, 250)
                 for _ in range(12)]
        polys.append([(100, 100), (400, 100), (400, 400), (300, 400), (300, 200), (200, 200), (200, 400),
                      (100, 400)])  # axis-aligned U: vertical and horizontal edges
        es = g.EdgeSet([np.array(p, float) for p in polys], closed=True)
        x1 = rng.uniform(0, 900, 300)
        y1 = rng.uniform(0, 900, 300)
        boxes = np.column_stack([x1, y1, x1 + rng.uniform(5, 300, 300), y1 + rng.uniform(5, 300, 300)])
        boxes[:3] = [(150, 150, 350, 350), (0, 0, 1000, 1000), (210, 210, 290, 390)]
        got = es.overlap_areas(boxes)
        for i, b in enumerate(boxes):
            for k, p in enumerate(polys):
                ref = g.polygon_area(g.clip_polygon_to_box(p, b))
                self.assertAlmostEqual(got[i, k], ref, delta=1e-6 * max(1.0, ref), msg=f"box {i} polygon {k}")
        # the U's notch box: no overlap; a box over the whole frame: the full polygon area
        self.assertAlmostEqual(got[2, -1], 0.0, places=6)
        self.assertAlmostEqual(got[1, -1], g.polygon_area(polys[-1]), places=6)
        # bar 200 x 50 + two arms 50 x 150 = 25000 of the box's 40000
        self.assertAlmostEqual(g.overlap_ratio((150, 150, 350, 350), polys[-1]), 0.625, places=9)

    def test_box_inside_and_outside(self):
        es = g.EdgeSet([np.array([(0, 0), (100, 0), (100, 100), (0, 100)], float)], closed=True)
        a = es.overlap_areas(np.array([(10, 10, 20, 30), (200, 200, 210, 210), (90, 90, 110, 110)], float))
        np.testing.assert_allclose(a[:, 0], [200.0, 0.0, 100.0])


class CrossingTests(unittest.TestCase):
    def cross(self, shape, closed, p, q):
        es = g.EdgeSet([np.array(shape, float)], closed=closed)
        return es.net_crossings(np.array([p[0]], float), np.array([p[1]], float), np.array([q[0]], float),
                                np.array([q[1]], float))[0, 0]

    def test_side_convention(self):
        # Line drawn left to right: side A (positive) is below it on the screen.
        self.assertEqual(self.cross([(0, 50), (100, 50)], False, (50, 80), (50, 20)), 1)   # A -> B
        self.assertEqual(self.cross([(0, 50), (100, 50)], False, (50, 20), (50, 80)), -1)  # B -> A
        # Line drawn top to bottom: side A is on the left.
        self.assertEqual(self.cross([(50, 0), (50, 100)], False, (20, 50), (80, 50)), 1)

    def test_vertex_counts_once_and_touch_counts_zero(self):
        poly = [(0, 0), (100, 0), (200, 100)]
        self.assertEqual(abs(self.cross(poly, False, (100, -50), (100, 50))), 1)  # through the shared vertex
        line = [(0, 0), (100, 0)]
        # touch the line exactly and go back: zero net crossings over the two steps
        a = self.cross(line, False, (50, 10), (50, 0))
        b = self.cross(line, False, (50, 0), (50, 10))
        self.assertEqual(a + b, 0)
        self.assertEqual(self.cross(line, False, (10, 0), (90, 0)), 0)  # along the line
        self.assertEqual(self.cross(line, False, (150, 10), (150, -10)), 0)  # past the end
        self.assertEqual(self.cross(line, False, (50, 10), (50, 10)), 0)  # no movement

    def test_polygon_pass_through(self):
        strip = [(500, 0), (520, 0), (520, 1000), (500, 1000)]
        es = g.EdgeSet([np.array(strip, float)], closed=True)
        hit = es.any_crossing(np.array([400.0, 400.0]), np.array([500.0, 500.0]), np.array([600.0, 450.0]),
                              np.array([520.0, 500.0]))
        self.assertEqual(hit[:, 0].tolist(), [True, False])

    def test_distances(self):
        es = g.EdgeSet([np.array([(0, 0), (100, 0)], float), np.array([(0, 0), (0, 10), (10, 10)], float)],
                       closed=False)
        d = np.sqrt(es.distances2(np.array([50.0, -30.0, 140.0]), np.array([40.0, 0.0, 30.0])))
        np.testing.assert_allclose(d[:, 0], [40.0, 30.0, 50.0])
        np.testing.assert_allclose(d[:, 1], [math.hypot(40, 30), 30.0, math.hypot(130, 20)])
        self.assertEqual(es.lengths.tolist(), [100.0, 20.0])


if __name__ == "__main__":
    unittest.main()
