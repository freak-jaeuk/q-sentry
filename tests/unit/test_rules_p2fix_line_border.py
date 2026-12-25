"""P2R-28 (C058): line steps use the same border rule as zones.

Detections are clipped to the frame, so the anchor (bottom centre) of a person cut off by the bottom
of the frame lies exactly on y = H, and the tracker's filtered box may overshoot it. Zones move such
anchors just inside the frame; line steps used the raw anchors, so on a line drawn down to the
bottom border a step along y = H counted in one direction only (the line's end vertex lies on the
step's own line, and a zero orientation counts as the positive side), and a step beyond y = H
passed below the line's end and counted in neither direction.

5 fps, 1000 x 1000 frames; a person 300 px tall walks 400 -> 600 -> 400 across x = 500.
"""

from __future__ import annotations

import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.track import ChannelTracker, TrackerConfig
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules

DOWN = [[0.5, 0.5], [0.5, 1.0]]      # drawn down to the bottom border
UP = [[0.5, 1.0], [0.5, 0.5]]        # the same line drawn the other way (sides swapped)
FULL = [[0.5, 0.0], [0.5, 1.0]]      # full frame height
WALK = [400, 450, 550, 600, 600, 550, 450, 400]


def crossings(points, y: float, xs=WALK) -> list[str]:
    d = Driver(make_rules({"lines": [{"id": "l", "points": points}],
                           "rules": [{"id": "x", "type": "line_crossing", "line": "l"}]}))
    st = ScriptedTracks()
    for x in xs:
        d.step(dets(), st.report(d.t, {1: foot_box(x, y, 80.0, 300.0)}))
    return [c.direction for c in d.candidates]


class LineToTheBottomBorderTests(unittest.TestCase):
    def test_anchor_on_the_bottom_border_counts_both_ways(self):
        self.assertEqual(crossings(DOWN, 1000.0), ["a_to_b", "b_to_a"])
        self.assertEqual(crossings(UP, 1000.0), ["b_to_a", "a_to_b"])
        self.assertEqual(crossings(FULL, 1000.0), ["a_to_b", "b_to_a"])

    def test_filtered_box_beyond_the_bottom_border_counts_both_ways(self):
        for y in (1000.4, 1003.0, 1030.0):
            with self.subTest(y=y):
                self.assertEqual(crossings(DOWN, y), ["a_to_b", "b_to_a"])
                self.assertEqual(crossings(FULL, y), ["a_to_b", "b_to_a"])

    def test_inside_the_frame_unchanged(self):
        # Controls: anchors above the border count as before; a line that stops short of the border
        # is not extended by the border rule (a walk below its end crosses nothing).
        self.assertEqual(crossings(DOWN, 999.5), ["a_to_b", "b_to_a"])
        self.assertEqual(crossings([[0.5, 0.5], [0.5, 0.95]], 1000.0), [])

    def test_jitter_at_the_lower_end_beyond_the_border(self):
        # Fix round 2, G05 (review point A:A-3): the hysteresis band test uses the anchors moved to the
        # border too. A person whose filtered box overshoots the bottom border jitters 5 px around
        # the line's lower end (inside the 10 px band) and then walks on: one crossing, as at y = H.
        # With the raw anchors the band test would see (495, 1012) 13 px from the line's end,
        # outside the band, and lose the crossing.
        xs = [400, 495, 505, 495, 505, 495, 505, 495, 505, 600]
        for y in (1000.0, 1012.0):
            with self.subTest(y=y):
                d = Driver(make_rules({"lines": [{"id": "l", "points": DOWN}],
                                       "rules": [{"id": "x", "type": "line_crossing", "line": "l"}]}))
                st = ScriptedTracks()
                for x in xs:
                    d.step(dets(), st.report(d.t, {1: foot_box(x, y, 80.0, 300.0)}))
                self.assertEqual([(round(c.t_s, 1), c.direction) for c in d.candidates], [(1.8, "a_to_b")])

    def test_born_in_the_band_beyond_the_border_settles_first(self):
        # G05: a track whose first (tentative) detection lies in the band at the line's lower end,
        # with its box beyond the border (495, 1012), and that then steps across and walks away has
        # to settle first: no crossing (as for a track born in the band inside the frame). The
        # previous anchor is moved to the border too; raw, it would lie 13 px from the line's end,
        # outside the band, and the step across would count.
        for y in (1000.0, 1012.0):
            with self.subTest(y=y):
                d = Driver(make_rules({"lines": [{"id": "l", "points": DOWN}],
                                       "rules": [{"id": "x", "type": "line_crossing", "line": "l"}]}))
                st = ScriptedTracks()
                d.step(dets(), st.report(d.t, {}))
                born = [(d.t - 0.2, foot_box(495.0, y, 80.0, 300.0))]
                d.step(dets(), st.report(d.t, {1: foot_box(505.0, y, 80.0, 300.0)}, tentative={1: born}))
                for x in (550, 600, 650):
                    d.step(dets(), st.report(d.t, {1: foot_box(x, y, 80.0, 300.0)}))
                self.assertEqual(d.candidates, [])
        # control: the same walk from a first detection outside the band counts
        d = Driver(make_rules({"lines": [{"id": "l", "points": DOWN}],
                               "rules": [{"id": "x", "type": "line_crossing", "line": "l"}]}))
        st = ScriptedTracks()
        d.step(dets(), st.report(d.t, {}))
        born = [(d.t - 0.2, foot_box(450.0, 1012.0, 80.0, 300.0))]
        d.step(dets(), st.report(d.t, {1: foot_box(505.0, 1012.0, 80.0, 300.0)}, tentative={1: born}))
        for x in (550, 600, 650):
            d.step(dets(), st.report(d.t, {1: foot_box(x, 1012.0, 80.0, 300.0)}))
        self.assertEqual([c.direction for c in d.candidates], ["a_to_b"])

    def test_line_ending_on_the_right_border(self):
        # A horizontal line drawn to the right border; a box overshooting the right border walks
        # down and up across it (anchor x beyond W).
        d = Driver(make_rules({"lines": [{"id": "l", "points": [[0.5, 0.5], [1.0, 0.5]]}],
                               "rules": [{"id": "x", "type": "line_crossing", "line": "l"}]}))
        st = ScriptedTracks()
        for y in (400, 450, 550, 600, 600, 550, 450, 400):
            d.step(dets(), st.report(d.t, {1: (990.0, y - 120.0, 1020.0, float(y))}))  # anchor x = 1005
        self.assertEqual(sorted(c.direction for c in d.candidates), ["a_to_b", "b_to_a"])

    def test_real_tracker_with_boxes_clipped_at_the_bottom(self):
        # The product path: clipped detections through ChannelTracker (its filtered y2 stays on, or
        # rounds just past, the border) into the rules.
        for points in (DOWN, UP, FULL):
            with self.subTest(points=points):
                d = Driver(make_rules({"lines": [{"id": "l", "points": points}],
                                       "rules": [{"id": "x", "type": "line_crossing", "line": "l"}]}))
                tracker = ChannelTracker(TrackerConfig())
                xs = [300 + 25 * k for k in range(17)] + [700 - 25 * k for k in range(1, 17)]
                for k, x in enumerate(xs):
                    det = dets((x - 40.0, 700.0, x + 40.0, 1000.0))
                    d.step(det, tracker.update(det, d.t, k * 18000))
                self.assertEqual(sorted(c.direction for c in d.candidates), ["a_to_b", "b_to_a"])


if __name__ == "__main__":
    unittest.main()
