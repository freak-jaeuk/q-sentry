"""Adversarial checks of the vectorized geometry (qsentry.rules.geometry) from the branch's tester:
point in polygon, step crossings and distances against exact rational-arithmetic references on
random concave polygons and polylines (points and steps near a boundary, where float rounding may
decide either way, are skipped), plus the half-open edge convention at the frame border that the
engine compensates for (test_rules_engine_adversarial.FrameBorderTests)."""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.rules import geometry as g


def star(rng: np.random.Generator, n: int, cx: float, cy: float, r0: float, r1: float) -> list[tuple[float, float]]:
    ang = np.sort(rng.uniform(0, 2 * math.pi, n)) + np.linspace(0, 1e-3, n)
    rad = rng.uniform(r0, r1, n)
    return [(cx + r * math.cos(a), cy + r * math.sin(a)) for a, r in zip(ang, rad)]


def exact_inside(poly, x: float, y: float) -> bool:
    """Crossing number with the same half-open rule, in exact arithmetic."""
    X, Y = Fraction(x), Fraction(y)
    inside = False
    n = len(poly)
    for i in range(n):
        ax, ay = map(Fraction, poly[i])
        bx, by = map(Fraction, poly[(i + 1) % n])
        if (ay > Y) != (by > Y) and X < ax + (Y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def seg_dist(px, py, ax, ay, bx, by) -> float:
    ex, ey = bx - ax, by - ay
    u = max(0.0, min(1.0, ((px - ax) * ex + (py - ay) * ey) / (ex * ex + ey * ey)))
    return math.hypot(px - ax - u * ex, py - ay - u * ey)


def orient(a, b, c) -> Fraction:
    return (Fraction(b[0]) - Fraction(a[0])) * (Fraction(c[1]) - Fraction(a[1])) - \
        (Fraction(b[1]) - Fraction(a[1])) * (Fraction(c[0]) - Fraction(a[0]))


class ExactReferenceTests(unittest.TestCase):
    def test_contains_matches_exact_crossing_number(self):
        rng = np.random.default_rng(11)
        polys = [star(rng, int(rng.integers(3, 16)), rng.uniform(150, 850), rng.uniform(150, 850), 20, 300)
                 for _ in range(10)]
        es = g.EdgeSet([np.array(p) for p in polys], closed=True)
        pts = rng.uniform(0, 1000, (600, 2))
        got = es.contains(pts[:, 0], pts[:, 1])
        checked = 0
        for k, p in enumerate(polys):
            for i, (x, y) in enumerate(pts.tolist()):
                if min(seg_dist(x, y, *p[j], *p[(j + 1) % len(p)]) for j in range(len(p))) < 1e-6:
                    continue
                self.assertEqual(bool(got[i, k]), exact_inside(p, x, y), (k, i))
                checked += 1
        self.assertGreater(checked, 5000)

    def test_crossings_match_exact_segment_intersection(self):
        rng = np.random.default_rng(12)
        shapes = [[tuple(v) for v in rng.uniform(0, 1000, (int(rng.integers(2, 6)), 2)).tolist()] for _ in range(6)]
        es = g.EdgeSet([np.array(s) for s in shapes], closed=False)
        p = rng.uniform(0, 1000, (300, 2))
        q = p + rng.normal(0, 150, (300, 2))
        got = es.net_crossings(p[:, 0], p[:, 1], q[:, 0], q[:, 1])
        checked = 0
        for i in range(300):
            P, Q = tuple(p[i]), tuple(q[i])
            for k, s in enumerate(shapes):
                net, degenerate = 0, False
                for a, b in zip(s[:-1], s[1:]):
                    o1, o2, o3, o4 = orient(a, b, P), orient(a, b, Q), orient(P, Q, a), orient(P, Q, b)
                    if min(abs(o1), abs(o2), abs(o3), abs(o4)) < 1e-3:
                        degenerate = True
                        break
                    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
                        net += 1 if o1 > 0 else -1  # from side A (positive cross product) to side B
                if degenerate:
                    continue
                self.assertEqual(int(got[i, k]), net, (i, k))
                checked += 1
        self.assertGreater(checked, 1500)

    def test_distances_match_brute_force(self):
        rng = np.random.default_rng(13)
        shapes = [rng.uniform(0, 1000, (int(rng.integers(2, 6)), 2)) for _ in range(5)]
        es = g.EdgeSet(shapes, closed=False)
        q = rng.uniform(-200, 1200, (200, 2))
        got = np.sqrt(es.distances2(q[:, 0], q[:, 1]))
        for i, (x, y) in enumerate(q.tolist()):
            for k, s in enumerate(shapes):
                want = min(seg_dist(x, y, *s[j], *s[j + 1]) for j in range(len(s) - 1))
                self.assertAlmostEqual(got[i, k], want, delta=1e-9 * max(1.0, want))


class FrameBorderConventionTests(unittest.TestCase):
    def test_bottom_and_right_edges_are_left_out(self):
        # The raw test leaves the frame's bottom and right borders out of a zone that reaches them;
        # ChannelRules moves anchors there just inside the frame before testing.
        es = g.EdgeSet([g.scale_shape([(0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)], 1000, 1000)], closed=True)
        x = np.array([500.0, 500.0, 1000.0, 999.999999, 0.0, 500.0])
        y = np.array([1000.0, 999.999999, 700.0, 700.0, 700.0, 500.0])
        self.assertEqual(es.contains(x, y)[:, 0].tolist(), [False, True, False, True, True, True])


if __name__ == "__main__":
    unittest.main()
