"""P2R-44 (C083): a stay of a track that is born inside the zone starts at its first (tentative)
detection inside the zone, not at the first sample the track is reported.

The tracker reports a track only once it is confirmed (track/channel.py leaves tentative tracks out),
but the trajectory of a newly confirmed track keeps its tentative detections. Before the fix the stay
began at the first reported in-zone sample, so the dwell lost the confirmation delay: one sample
interval, two with a flicker (tentative_max_misses 1). At the 2 fps step-down rate that is a dwell
error of up to 1.47 s (MUST-03 AC4 allows 1 s).

The stay is back-dated over the track's unreported observations while they are inside the zone (zone
geometry and the zone's gates), never before the rule was armed (schedule, pause, new timeline).
"""

from __future__ import annotations

import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.types import Detections
from qsentry.rules import ChannelRules, parse_channel_rules
from qsentry.track import ChannelTracker, TrackerConfig
from tests.unit.test_rules_helpers import CAR, PERSON, Driver, ScriptedTracks, dets, foot_box, make_rules

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
IN = foot_box(250, 700)
OUT = foot_box(600, 700)


def loiter(**rule) -> dict:
    return {"zones": [GATE], "rules": [dict({"id": "l", "type": "loitering", "zone": "gate", "dwell_s": 2.0}, **rule)]}


class RealTrackerTests(unittest.TestCase):
    def test_appears_inside_at_2fps_with_flicker(self):
        # A person stands in a whole-frame zone from GT onset t = 0; samples at 0.47 + 0.5 k (2 fps, the
        # live step-down rate); the second detection is missed, so the track is confirmed at 1.47 s.
        raw = {"zones": [{"id": "z", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
               "rules": [{"id": "loit", "type": "loitering", "zone": "z", "dwell_s": 10}]}
        rules = ChannelRules("c", 0, parse_channel_rules(raw, {}, "channels[0]"))
        trk = ChannelTracker(TrackerConfig())
        box = Detections(np.array([[870, 300, 930, 480]], np.float32), np.array([0.9], np.float32),
                         np.array([0], np.int16))
        fired = []
        for k in range(30):
            t = round(0.47 + 0.5 * k, 6)
            det = Detections.empty() if k == 1 else box
            out = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=1280, src_h=720,
                               detections=det, tracks=trk.update(det, t, int(round(t * 90000))), observed=True)
            fired.extend(out.candidates)
        c = fired[0]
        self.assertEqual(c.onset_s, 0.47)  # the first (tentative) detection
        self.assertLessEqual(abs(c.dwell_s - (c.t_s - 0.0)), 1.0, (c.t_s, c.onset_s, c.dwell_s))

    def test_every_rate_and_phase(self):
        # The worst dwell error over sampling phases, with and without a flicker, stays within one
        # sample interval plus the phase (<= 1 s at 2 fps and above).
        raw = {"zones": [{"id": "z", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
               "rules": [{"id": "loit", "type": "loitering", "zone": "z", "dwell_s": 10}]}
        box = Detections(np.array([[870, 300, 930, 480]], np.float32), np.array([0.9], np.float32),
                         np.array([0], np.int16))
        for fps in (5.0, 3.0, 2.0):
            for flicker in (False, True):
                for phase in np.linspace(0.0, 0.95, 8):
                    with self.subTest(fps=fps, flicker=flicker, phase=float(phase)):
                        rules = ChannelRules("c", 0, parse_channel_rules(raw, {}, "channels[0]"))
                        trk = ChannelTracker(TrackerConfig())
                        fired = []
                        for k in range(int(14 * fps)):
                            t = round(float(phase) / fps + k / fps, 6)
                            det = Detections.empty() if (flicker and k == 1) else box
                            out = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=1280,
                                               src_h=720, detections=det,
                                               tracks=trk.update(det, t, int(round(t * 90000))), observed=True)
                            fired.extend(out.candidates)
                        c = fired[0]
                        self.assertLessEqual(abs(c.dwell_s - c.t_s), 1.0 / fps + 1e-6, (c.t_s, c.onset_s, c.dwell_s))


class ScriptedTests(unittest.TestCase):
    def test_loitering_stay_starts_at_the_tentative_detection(self):
        d = Driver(make_rules(loiter()))
        st = ScriptedTracks()
        d.step(dets(), st.report(d.t, {}))
        d.step(dets(), st.report(d.t, {1: IN}, tentative={1: [(0.0, IN)]}))  # confirmed at 0.2, born at 0.0
        for _ in range(12):
            d.step(dets(), st.report(d.t, {1: IN}))
        self.assertEqual([(c.seq, c.onset_s, c.dwell_s) for c in d.candidates], [(10, 0.0, 2.0)])

    def test_track_intrusion_onset_is_the_tentative_detection(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "t", "type": "intrusion", "zone": "gate",
                                                           "trigger": "track"}]}))
        st = ScriptedTracks()
        d.step(dets(), st.report(d.t, {}))
        d.step(dets(), st.report(0.4, {1: IN}, tentative={1: [(0.0, OUT), (0.2, IN)]}), t=0.4)
        self.assertEqual([(c.t_s, c.onset_s) for c in d.candidates], [(0.4, 0.2)])  # 0.0 was outside

    def test_ungated_tentative_detection_does_not_count(self):
        # The zone's gates apply to the tentative observations too (here the size gate).
        d = Driver(make_rules({"zones": [dict(GATE, min_height=0.1)],
                               "rules": [{"id": "l", "type": "loitering", "zone": "gate", "dwell_s": 2.0}]}))
        st = ScriptedTracks()
        d.step(dets(), st.report(d.t, {}))
        small = foot_box(250, 700, 20, 60)  # 60 px < 100 px
        d.step(dets(), st.report(0.4, {1: IN}, tentative={1: [(0.0, IN), (0.2, small)]}), t=0.4)
        for _ in range(12):
            d.step(dets(), st.report(d.t, {1: IN}))
        self.assertEqual([c.onset_s for c in d.candidates], [0.4])

    def test_never_before_the_rule_was_armed(self):
        # The stay is not back-dated across a pause (the rules start fresh after it).
        d = Driver(make_rules(loiter()))
        st = ScriptedTracks()
        d.rules.pause("ptz_moving")
        d.step(dets(), st.report(d.t, {}))      # t 0.0: paused
        d.rules.resume()
        d.step(dets(), st.report(d.t, {}))      # t 0.2: armed again from here
        d.step(dets(), st.report(d.t, {1: IN}, tentative={1: [(0.0, IN), (0.2, IN)]}))  # t 0.4
        for _ in range(12):
            d.step(dets(), st.report(d.t, {1: IN}))
        self.assertEqual([c.onset_s for c in d.candidates], [0.2])

    def test_known_track_is_not_back_dated(self):
        # A track that was already reported (outside the zone) enters normally: its earlier
        # observations were seen by the rules, and they were outside.
        d = Driver(make_rules(loiter()))
        st = ScriptedTracks()
        d.step(dets(), st.report(d.t, {1: OUT}, tentative={1: [(-0.2, IN)]}))
        for _ in range(14):
            d.step(dets(), st.report(d.t, {1: IN}))
        self.assertEqual([(c.onset_s, c.dwell_s) for c in d.candidates], [(0.2, 2.0)])

    def test_known_track_is_not_back_dated_after_a_class_change(self):
        # Fix round 2, G06 (review point A:A-4): only a track reported for the first time is back-dated.
        # This one is reported inside a person-only zone from t 0 but as a car until 3.0 s: the
        # rules saw it fail the class gate, so its stay starts at 3.0 (back-dated over its earlier
        # in-zone points it would start at 0.0 and fire at 5.0).
        d = Driver(make_rules(loiter(dwell_s=5.0) | {"zones": [dict(GATE, classes=["person"])]}))
        st = ScriptedTracks(trajectory_s=30.0)
        for _ in range(60):
            cls = CAR if d.t < 3.0 - 1e-9 else PERSON
            d.step(dets(), st.report(d.t, {1: IN}, cls={1: cls}))
        self.assertEqual([(round(c.t_s, 1), c.onset_s, c.dwell_s) for c in d.candidates], [(8.0, 3.0, 5.0)])


if __name__ == "__main__":
    unittest.main()
