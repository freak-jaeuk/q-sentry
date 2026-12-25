"""P2R-41 (C062): the height gate of one zone (or line) no longer depends on the other zones' gates.

``max_height`` 1.0 (the default, and the largest value the configuration accepts) means no upper
bound. Track boxes are the tracker's filtered (Kalman) boxes and are not clipped to the frame, so a
person walking up to the camera gets a track box taller than the frame. Before the fix the size gate
was skipped only while every zone kept the default [0, 1]; once any zone set ``min_height``, the
default zones rejected track boxes with height > H: a track intrusion re-fired after each gap, a
loiterer never reached T and a crossing was lost.

5 fps, 1000 x 1000 frames.
"""

from __future__ import annotations

import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.track import ChannelTracker, TrackerConfig
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules

ZONE_A = {"id": "a", "polygon": [[0.1, 0.5], [0.5, 0.5], [0.5, 1.0], [0.1, 1.0]]}   # x 100..500, to the bottom
ZONE_B = {"id": "b", "polygon": [[0.6, 0.1], [0.9, 0.1], [0.9, 0.4], [0.6, 0.4]]}   # elsewhere
TALL = (200.0, -40.0, 400.0, 990.0)  # filtered track box 1030 px tall, anchor (300, 990) inside a


def zone_rules(b_gate: dict, rule: dict) -> dict:
    return {"zones": [ZONE_A, dict(ZONE_B, **b_gate)], "rules": [dict({"id": "r", "zone": "a"}, **rule)]}


class ZoneSizeGateTests(unittest.TestCase):
    def run_tall(self, b_gate: dict, rule: dict, samples: int = 20) -> Driver:
        d = Driver(make_rules(zone_rules(b_gate, rule)))
        st = ScriptedTracks()
        for _ in range(samples):
            d.step(dets(), st.report(d.t, {1: TALL}))
        return d

    def test_track_intrusion_in_a_default_zone_next_to_a_gated_zone(self):
        for b_gate in ({}, {"min_height": 0.05}, {"max_height": 0.5}):
            with self.subTest(b_gate=b_gate):
                d = self.run_tall(b_gate, {"type": "intrusion", "trigger": "track"})
                self.assertEqual([(c.seq, c.subject) for c in d.candidates], [(0, "track:1")])

    def test_loitering_in_a_default_zone_next_to_a_gated_zone(self):
        d = self.run_tall({"min_height": 0.05}, {"type": "loitering", "dwell_s": 2.0})
        self.assertEqual([(c.seq, c.dwell_s) for c in d.candidates], [(10, 2.0)])

    def test_min_height_alone_sets_no_upper_bound(self):
        d = Driver(make_rules({"zones": [dict(ZONE_A, min_height=0.05)],
                               "rules": [{"id": "r", "type": "intrusion", "zone": "a", "trigger": "track"}]}))
        st = ScriptedTracks()
        d.step(dets(), st.report(d.t, {1: TALL}))
        self.assertEqual(len(d.candidates), 1)

    def test_an_explicit_max_height_still_rejects(self):
        # Controls: a max_height below 1 keeps rejecting taller boxes, and min_height smaller ones.
        d = self.run_tall({}, {"type": "intrusion", "trigger": "track"}, samples=3)
        self.assertEqual(len(d.candidates), 1)
        d = Driver(make_rules({"zones": [dict(ZONE_A, max_height=0.9), ZONE_B],
                               "rules": [{"id": "r", "type": "intrusion", "zone": "a", "trigger": "track"}]}))
        st = ScriptedTracks()
        for _ in range(3):
            d.step(dets(), st.report(d.t, {1: TALL, 2: foot_box(450, 900, 40, 100)}))
        self.assertEqual([c.subject for c in d.candidates], ["track:2"])
        d = Driver(make_rules({"zones": [dict(ZONE_A, min_height=0.2), ZONE_B],
                               "rules": [{"id": "r", "type": "intrusion", "zone": "a", "trigger": "track"}]}))
        st = ScriptedTracks()
        for _ in range(3):
            d.step(dets(), st.report(d.t, {1: TALL, 2: foot_box(450, 900, 40, 100)}))
        self.assertEqual([c.subject for c in d.candidates], ["track:1"])

    def test_real_tracker_person_walking_up_to_the_camera(self):
        # Clipped detections grow to the full frame height; the tracker's box overshoots it.
        for b_gate in ({}, {"min_height": 0.05}):
            with self.subTest(b_gate=b_gate):
                d = Driver(make_rules({"zones": [ZONE_A, dict(ZONE_B, **b_gate)], "rules": [
                    {"id": "t", "type": "intrusion", "zone": "a", "trigger": "track"},
                    {"id": "l", "type": "loitering", "zone": "a", "dwell_s": 3.0}]}))
                tracker = ChannelTracker(TrackerConfig())
                tallest = 0.0
                h = 650.0
                for k in range(30):
                    y2 = min(1000.0, 700.0 + 50.0 * k)  # walks towards the camera, then stops
                    det = dets((250.0 - 0.2 * h, max(0.0, y2 - h), 250.0 + 0.2 * h, y2))
                    h = h + 70.0 if k < 12 else h
                    rep = tracker.update(det, d.t, k * 18000)
                    tallest = max([tallest] + [o.box[3] - o.box[1] for o in rep.tracks])
                    d.step(det, rep)
                self.assertGreater(tallest, 1000.0)  # the scene does produce track boxes taller than H
                self.assertEqual([c.rule_id for c in d.by_rule("t")], ["t"])
                self.assertEqual(len(d.by_rule("l")), 1)


class LineSizeGateTests(unittest.TestCase):
    def test_crossing_of_a_default_line_next_to_a_gated_line(self):
        for lb_gate in ({}, {"min_height": 0.05}):
            with self.subTest(lb_gate=lb_gate):
                d = Driver(make_rules({"lines": [{"id": "la", "points": [[0.5, 0.1], [0.5, 0.9]]},
                                                 dict({"id": "lb", "points": [[0.1, 0.2], [0.3, 0.2]]}, **lb_gate)],
                                       "rules": [{"id": "x", "type": "line_crossing", "line": "la"}]}))
                st = ScriptedTracks()
                for x in (300, 400, 600, 700):
                    d.step(dets(), st.report(d.t, {1: (x - 100.0, -230.0, x + 100.0, 800.0)}))  # 1030 px
                self.assertEqual([c.direction for c in d.candidates], ["a_to_b"])


if __name__ == "__main__":
    unittest.main()
