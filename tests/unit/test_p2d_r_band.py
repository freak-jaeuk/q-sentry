"""P2D-05 (a): per-line band floor ``band_px = max(band x line length, band_min_h x the
track's box height at that sample)``, applied everywhere the band is used: the settled test of a
crossing, ``_Geometry.outside_band`` and ``_Sample.prev_outside`` (P2R-42, with the previous
observation's own box height). ``band_min_h`` defaults to 0.05 (proposal); 0 restores the
length-only band.

Before the decision the band scaled with the line length only, so a person standing on a line short
compared with their box counted their box jitter as crossings.

Scripted scenes: 1000 x 1000 frames, a vertical line at x = 500 from y 400 to 600 (200 px: the
length band is 4 px; a 200 px tall box puts the floor at 10 px), side A on the left
(tests/unit/test_rules_helpers.py). Real-tracker scenes: 1280 x 720, a 60 x 160 px person (floor
8 px) on a vertical line at x 640 centred at y 432.
"""

from __future__ import annotations

import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.types import Detections
from qsentry.rules import ChannelRules, parse_channel_rules
from qsentry.track import ChannelTracker, TrackerConfig
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules

SHORT = {"id": "door", "points": [[0.5, 0.4], [0.5, 0.6]]}  # 200 px, band 4 px
TALL = 200.0                                                  # floor 0.05 x 200 = 10 px


def door_rules(**line) -> dict:
    return {"lines": [dict(SHORT, **line)], "rules": [{"id": "x", "type": "line_crossing", "line": "door"}]}


def scripted(xs, line: dict | None = None, h: float = TALL) -> Driver:
    d = Driver(make_rules(door_rules(**(line or {}))))
    st = ScriptedTracks()
    for x in xs:
        d.step(dets(), st.report(d.t, {1: foot_box(x, 500, 60, h)}))
    return d


# ---------------------------------------------------------------------------------------------
# real tracker

W, H = 1280, 720


def real_standing(sigma: float, length: float, line: dict | None = None, n: int = 300, box_h: float = 160.0,
                  seed: int = 7) -> list:
    """A person standing with the foot point on the line for n samples (5 fps), i.i.d. box noise."""
    raw = {"lines": [{"id": "l", "points": [[0.5, 0.6 - length / 2], [0.5, 0.6 + length / 2]], **(line or {})}],
           "rules": [{"id": "x", "type": "line_crossing", "line": "l"}]}
    rules = ChannelRules("c", 0, parse_channel_rules(raw, {}, "channels[0]"))
    trk = ChannelTracker(TrackerConfig())
    rng = np.random.default_rng(seed)
    fx, fy = 0.5 * W, 0.6 * H
    out = []
    for k in range(n):
        t = round(k * 0.2, 6)
        j = rng.normal(0, sigma, 4)
        b = np.array([[fx - 30 + j[0], fy - box_h + j[1], fx + 30 + j[2], fy + j[3]]], np.float32)
        det = Detections(b, np.array([0.9], np.float32), np.array([0], np.int16))
        rep = trk.update(det, t, int(round(t * 90000)))
        o = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=W, src_h=H, detections=det,
                         tracks=rep, observed=True)
        out += [(c.t_s, c.onset_s, c.direction) for c in o.candidates]
    return out


def real_walker(speed: float, line: dict | None = None, length: float = 0.1, box_h: float = 160.0) -> list:
    """Walks right across the line at ``speed`` px/s, starting 320 px left of it, no noise."""
    raw = {"lines": [{"id": "l", "points": [[0.5, 0.6 - length / 2], [0.5, 0.6 + length / 2]], **(line or {})}],
           "rules": [{"id": "x", "type": "line_crossing", "line": "l"}]}
    rules = ChannelRules("c", 0, parse_channel_rules(raw, {}, "channels[0]"))
    trk = ChannelTracker(TrackerConfig())
    out = []
    for k in range(int(640.0 / speed / 0.2) + 10):
        t = round(k * 0.2, 6)
        fx, fy = 0.5 * W - 320.0 + speed * t, 0.6 * H
        det = Detections(np.array([[fx - 30, fy - box_h, fx + 30, fy]], np.float32), np.array([0.9], np.float32),
                         np.array([0], np.int16))
        rep = trk.update(det, t, int(round(t * 90000)))
        o = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=W, src_h=H, detections=det,
                         tracks=rep, observed=True)
        out += [(c.t_s, c.onset_s, c.direction) for c in o.candidates]
    return out


class StandingOnAShortLineTests(unittest.TestCase):
    def test_box_jitter_on_a_short_line_is_no_crossing(self):
        # 72 px line (band 1.44 px), 160 px person (floor 8 px), box noise 1, 2 and 4 px for 60 s.
        for sigma in (1.0, 2.0, 4.0):
            with self.subTest(sigma=sigma):
                self.assertEqual(real_standing(sigma, 0.1), [])

    def test_band_min_h_zero_restores_the_length_only_band(self):
        # The counts the length-only band gave before the decision (measured before P2D-05: 4, 32, 67).
        for sigma, want in ((1.0, 4), (2.0, 32), (4.0, 67)):
            with self.subTest(sigma=sigma):
                self.assertEqual(len(real_standing(sigma, 0.1, {"band_min_h": 0})), want)

    def test_long_line_control(self):
        self.assertEqual(real_standing(4.0, 0.8), [])
        self.assertEqual(real_standing(4.0, 0.8, {"band_min_h": 0}), [])

    def test_scripted_jitter_inside_the_floor(self):
        xs = [300, 460, 506, 494, 506, 494, 507, 460, 300]  # +-6/7 px: outside 4 px, inside the 10 px floor
        self.assertEqual(scripted(xs).candidates, [])
        self.assertGreater(len(scripted(xs, {"band_min_h": 0}).candidates), 0)

    def test_a_line_without_floor_does_not_remove_another_lines_floor(self):
        # band_min_h is per line. The jitter above, with a second (far) line in the same channel: the
        # door keeps its floor when the other line has band_min_h 0, and a door with band_min_h 0
        # counts as alone when the other line has the default floor.
        xs = [300, 460, 506, 494, 506, 494, 507, 460, 300]
        other = {"id": "other", "points": [[0.1, 0.1], [0.2, 0.1]]}

        def run(lines: list) -> list:
            d = Driver(make_rules({"lines": lines, "rules": [{"id": "x", "type": "line_crossing", "line": "door"}]}))
            st = ScriptedTracks()
            for x in xs:
                d.step(dets(), st.report(d.t, {1: foot_box(x, 500, 60, TALL)}))
            return [(c.seq, c.direction) for c in d.candidates]

        self.assertEqual(run([dict(other, band_min_h=0), SHORT]), [])
        alone = [(c.seq, c.direction) for c in scripted(xs, {"band_min_h": 0}).candidates]
        self.assertGreater(len(alone), 0)
        self.assertEqual(run([other, dict(SHORT, band_min_h=0)]), alone)


class RealCrossingTests(unittest.TestCase):
    def test_walker_keeps_its_onset(self):
        # Pin: at 0.5 box heights/s (80 px/s for 160 px) and faster nothing changes; slower walkers
        # keep their onset and may be counted a sample or two later (proposal value 0.05).
        for speed in (80.0, 160.0):
            with self.subTest(speed=speed):
                self.assertEqual(real_walker(speed), real_walker(speed, {"band_min_h": 0}))
        for speed in (16.0, 40.0):
            with self.subTest(speed=speed):
                ((t, onset, direction),) = real_walker(speed)
                ((t0, onset0, direction0),) = real_walker(speed, {"band_min_h": 0})
                self.assertEqual((onset, direction), (onset0, direction0))
                self.assertTrue(t0 <= t <= t0 + 0.4 + 1e-9, (t, t0))

    def test_scripted_crossing_beyond_the_floor_counts_at_once(self):
        d = scripted([300, 460, 520, 560])
        self.assertEqual([(c.seq, c.direction, c.onset_s) for c in d.candidates], [(2, "a_to_b", 0.4)])

    def test_stop_within_the_floor_counts_once_it_settles_with_the_same_onset(self):
        # Crosses and stops 7 px beyond (outside the 4 px length band, inside the 10 px floor): counted
        # only when it settles 15 px beyond; the onset stays the first sample beyond the line.
        d = scripted([300, 460, 507, 507, 507, 515])
        self.assertEqual([(c.seq, c.direction, c.onset_s) for c in d.candidates], [(5, "a_to_b", 0.4)])
        d = scripted([300, 460, 507, 507, 507, 515], {"band_min_h": 0})
        self.assertEqual([(c.seq, c.direction, c.onset_s) for c in d.candidates], [(2, "a_to_b", 0.4)])

    def test_floor_is_per_track_with_a_tall_person_elsewhere(self):
        # Each track's floor comes from its own box. A 60 px person (floor 3 px, below the 4 px length
        # band) stops 6 px beyond the line and counts at once while a 400 px person (floor 20 px)
        # stands far away ...
        d = Driver(make_rules(door_rules()))
        st = ScriptedTracks()
        for x in (300, 460, 506, 506):
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500, 30, 60.0), 2: foot_box(900, 950, 60, 400.0)}))
        self.assertEqual([(c.seq, c.subject, c.direction) for c in d.candidates], [(2, "track:1", "a_to_b")])
        # ... and a 200 px person (track 2) jittering +-6/7 px on the line, inside its own 10 px floor,
        # does not count while a 60 px person (track 1, first in the report) stands far away.
        d = Driver(make_rules(door_rules()))
        st = ScriptedTracks()
        for x in (300, 460, 506, 494, 506, 494, 507, 460, 300):
            d.step(dets(), st.report(d.t, {1: foot_box(900, 950, 30, 60.0), 2: foot_box(x, 500, 60, TALL)}))
        self.assertEqual(d.candidates, [])

    def test_floor_follows_the_box_height_at_each_sample(self):
        # A 60 px box (floor 3 px < the 4 px length band) settles 6 px beyond; a 200 px box does not.
        self.assertEqual(len(scripted([300, 460, 506], h=60.0).candidates), 1)
        self.assertEqual(len(scripted([300, 460, 506], h=TALL).candidates), 0)


class PrevOutsideFloorTests(unittest.TestCase):
    """P2R-42: a track the rule starts to follow counts as settled before only if its previous
    observation lay outside the band; that test uses the floor with the previous box's height."""

    def run_born(self, born_x: float, born_h: float, line: dict | None = None) -> list:
        d = Driver(make_rules(door_rules(**(line or {}))))
        st = ScriptedTracks()
        d.step(dets(), st.report(0.0, {}))  # armed before the track is born
        d.step(dets(), st.report(0.2, {1: foot_box(520, 500, 60, TALL)},
                                 tentative={1: [(0.1, foot_box(born_x, 500, 60, born_h))]}))
        for x in (540, 560, 600):
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500, 60, TALL)}))
        return [(c.seq, c.direction) for c in d.candidates]

    def test_previous_observation_within_the_floor_is_not_settled(self):
        # Born 7 px left of the line with a 200 px box: inside the 10 px floor, so the step to 520 px
        # is no crossing (it never settled on side A while followed).
        self.assertEqual(self.run_born(493, TALL), [])

    def test_band_min_h_zero_restores_the_length_only_test(self):
        self.assertEqual(self.run_born(493, TALL, {"band_min_h": 0}), [(1, "a_to_b")])

    def test_previous_observation_uses_its_own_box_height(self):
        # Pin: born 7 px left with a 100 px box (floor 5 px): outside the band at that observation.
        self.assertEqual(self.run_born(493, 100.0), [(1, "a_to_b")])

    def test_gate_starts_passing_within_the_floor(self):
        # The size gate (min_height 0.205: 205 px) fails while the 200 px box approaches and stands
        # 8 px left of the line (outside the 4 px length band, inside its 10 px floor); the box grows
        # to 210 px on the far side, so the rule starts to follow the track at the step across the
        # line, whose start never settled on side A.
        d = Driver(make_rules({"lines": [dict(SHORT, min_height=0.205)],
                               "rules": [{"id": "x", "type": "line_crossing", "line": "door"}]}))
        st = ScriptedTracks()
        for x, h in [(300, 200), (460, 200), (492, 200), (520, 210), (560, 210)]:
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500, 60, h)}))
        self.assertEqual(d.candidates, [])
        d = Driver(make_rules({"lines": [dict(SHORT, min_height=0.205, band_min_h=0)],
                               "rules": [{"id": "x", "type": "line_crossing", "line": "door"}]}))
        st = ScriptedTracks()
        for x, h in [(300, 200), (460, 200), (492, 200), (520, 210), (560, 210)]:
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500, 60, h)}))
        self.assertEqual([(c.seq, c.direction) for c in d.candidates], [(3, "a_to_b")])


class NonPositiveHeightTests(unittest.TestCase):
    """A box whose height is not a positive number (y2 <= y1, or NaN) gets no floor: its band is
    band x length only, in the settled test and for the previous observation (prev_outside)."""

    HEIGHTS = (0.0, -TALL, float("nan"))

    def test_settled_test_uses_the_length_band(self):
        xs = [300, 460, 506, 494, 506, 494, 507, 460, 300]  # +-6/7 px: outside 4 px, inside a 10 px floor
        length_only = [(c.seq, c.direction) for c in scripted(xs, {"band_min_h": 0}).candidates]
        self.assertEqual(len(length_only), 6)
        for h in self.HEIGHTS:
            with self.subTest(h=h):
                self.assertEqual([(c.seq, c.direction) for c in scripted(xs, h=h).candidates], length_only)
                self.assertEqual([(c.seq, c.direction) for c in scripted(xs, {"band_min_h": 0}, h=h).candidates],
                                 length_only)

    def test_previous_observation_uses_the_length_band(self):
        # Born 7 px left of the line: outside the 4 px length band; a 200 px box would be inside its
        # 10 px floor (test_previous_observation_within_the_floor_is_not_settled).
        for h in self.HEIGHTS:
            with self.subTest(h=h):
                self.assertEqual(PrevOutsideFloorTests.run_born(self, 493, h), [(1, "a_to_b")])
                self.assertEqual(PrevOutsideFloorTests.run_born(self, 493, h, {"band_min_h": 0}), [(1, "a_to_b")])


if __name__ == "__main__":
    unittest.main()
