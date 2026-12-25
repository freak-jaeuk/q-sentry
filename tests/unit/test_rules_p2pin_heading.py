"""P2R-70 (C043): the direction condition (``heading``, MUST-03 AC6) on synthetic trajectories.

``heading`` fires only while the track's direction vector (pixels per second, image coordinates:
0 deg = +x, 90 deg = +y downwards) points within ``tol_deg`` of ``deg`` (inclusive) and its speed
is at least ``min_speed`` box heights per second. The earlier tests used only 0/90/180 deg with
axis-aligned motion and speeds far from ``min_speed``, so a heading test without the +-180 deg
wrap-around, one that ignored ``min_speed`` or one that excluded the tolerance edge passed them all.

Each case walks one track along its direction vector (the tracker's direction is scripted to that
vector) through a zone (intrusion with trigger ``track``, loitering) or across a line, and checks
that the rule fires exactly when the direction condition holds. Boxes are 120 px tall, so
``min_speed`` 1.0 is 120 px/s. 5 fps, 1000 x 1000 frames.
"""

from __future__ import annotations

import math
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.unit.test_rules_helpers import DT, Driver, ScriptedTracks, dets, foot_box, make_rules

ZONE = {"id": "z", "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]}  # x, y 100..900
FENCE = {"id": "fence", "points": [[0.5, 0.1], [0.5, 0.9]]}    # x = 500, 800 px long: band 16 px
FLOOR = {"id": "fence", "points": [[0.1, 0.5], [0.9, 0.5]]}    # y = 500, for vertical motion

# (name, heading, direction in px/s, fires)
CASES = [
    ("180 deg, slightly up", {"deg": 180, "tol_deg": 30, "min_speed": 0.0}, (-50.0, -5.0), True),
    ("180 deg, slightly down", {"deg": 180, "tol_deg": 30, "min_speed": 0.0}, (-50.0, 5.0), True),
    ("180 deg, the opposite way", {"deg": 180, "tol_deg": 30, "min_speed": 0.0}, (50.0, 5.0), False),
    ("-90 deg (up)", {"deg": -90, "tol_deg": 45, "min_speed": 0.0}, (0.0, -50.0), True),
    ("-90 deg, moving down", {"deg": -90, "tol_deg": 45, "min_speed": 0.0}, (0.0, 50.0), False),
    ("350 deg, moving +x", {"deg": 350, "tol_deg": 30, "min_speed": 0.0}, (50.0, 0.0), True),
    ("0 deg tol 45, exactly at the edge", {"deg": 0, "tol_deg": 45, "min_speed": 0.0}, (50.0, 50.0), True),
    ("0 deg tol 45, just past the edge", {"deg": 0, "tol_deg": 45, "min_speed": 0.0}, (50.0, 53.0), False),
    ("min_speed 1.0, 10 px/s", {"deg": 0, "tol_deg": 45, "min_speed": 1.0}, (10.0, 0.0), False),
    ("min_speed 1.0, exactly 120 px/s", {"deg": 0, "tol_deg": 45, "min_speed": 1.0}, (120.0, 0.0), True),
    ("min_speed 1.0, 200 px/s", {"deg": 0, "tol_deg": 45, "min_speed": 1.0}, (200.0, 0.0), True),
]


def walk(rules, start: tuple[float, float], v: tuple[float, float], samples: int) -> Driver:
    """One track starting at ``start`` (bottom centre) moving by ``v`` px/s; its reported direction
    is ``v`` in every sample."""
    d = Driver(rules)
    st = ScriptedTracks()
    for k in range(samples):
        x, y = start[0] + v[0] * DT * k, start[1] + v[1] * DT * k
        d.step(dets(), st.report(d.t, {1: foot_box(x, y)}, direction={1: v}))
    return d


class IntrusionHeadingTests(unittest.TestCase):
    def test_direction_cases(self):
        for name, heading, v, fires in CASES:
            with self.subTest(name):
                rules = make_rules({"zones": [ZONE], "rules": [
                    {"id": "h", "type": "intrusion", "zone": "z", "trigger": "track", "heading": heading}]})
                d = walk(rules, (500.0, 600.0), v, 6)
                want = [(0, "track:1", 0.0)] if fires else []
                self.assertEqual([(c.seq, c.subject, c.onset_s) for c in d.candidates], want)


class LoiteringHeadingTests(unittest.TestCase):
    def test_direction_cases(self):
        for name, heading, v, fires in CASES:
            with self.subTest(name):
                rules = make_rules({"zones": [ZONE], "rules": [
                    {"id": "l", "type": "loitering", "zone": "z", "dwell_s": 1.0, "heading": heading}]})
                d = walk(rules, (500.0, 600.0), v, 10)
                want = [(5, 0.0, 1.0)] if fires else []  # the first sample past T (t = 1.0)
                self.assertEqual([(c.seq, c.onset_s, round(c.dwell_s, 6)) for c in d.candidates], want)


class LineCrossingHeadingTests(unittest.TestCase):
    def test_direction_cases(self):
        for name, heading, v, fires in CASES:
            with self.subTest(name):
                vertical = abs(v[1]) > abs(v[0])
                line = FLOOR if vertical else FENCE
                # Start 40 px before the line on the side the track comes from, walk until 40 px beyond.
                along = v[1] if vertical else v[0]
                samples = math.ceil(80.0 / (abs(along) * DT)) + 1
                off = -40.0 if along > 0 else 40.0
                start = (500.0, 500.0 + off) if vertical else (500.0 + off, 600.0)
                rules = make_rules({"lines": [line], "rules": [
                    {"id": "x", "type": "line_crossing", "line": "fence", "heading": heading}]})
                d = walk(rules, start, v, samples)
                self.assertEqual(len(d.candidates), 1 if fires else 0, [(c.seq, c.direction) for c in d.candidates])
                # Control: without the heading the same walk is one crossing.
                plain = make_rules({"lines": [line], "rules": [
                    {"id": "x", "type": "line_crossing", "line": "fence"}]})
                self.assertEqual(len(walk(plain, start, v, samples).candidates), 1)


if __name__ == "__main__":
    unittest.main()
