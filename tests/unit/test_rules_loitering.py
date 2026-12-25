"""Loitering (analysis MUST-04 AC2, MUST-03 AC4, R-E4): dwell timer per track that survives the
tracker's lost state, exit and re-entry, the ID-free occupancy timer and track stitching. One scene
drives the real tracker (ChannelTracker) with synthetic detections and a 1.5 s occlusion. A track
fires only at a sample where it is observed with its anchor in the zone (decision P2D-01 (b2),
tests/unit/test_p2d_r_loitering.py)."""

from __future__ import annotations

import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import Trigger
from qsentry.track import ChannelTracker, TrackerConfig
from qsentry.track.channel import TrackReport
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules, state

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
IN = foot_box(250, 700)
OUT = foot_box(600, 700)
EMPTY = TrackReport((), (), ())


def loiter(**rule) -> dict:
    return {"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate", **rule}]}


class DwellTests(unittest.TestCase):
    def test_timer_survives_occlusion(self):
        d = Driver(make_rules(loiter()))
        st = ScriptedTracks()
        for k in range(101):  # 20 s; lost (occluded) for 1.6 s from t = 9.0, across the 10 s mark
            spec = {1: None} if 45 <= k <= 52 else {1: IN}
            d.step(dets(), st.report(d.t, spec))
        # The stay and its entry time survive the occlusion (MUST-04 AC2); the rule fires at the first
        # sample where the track is observed again in the zone, with the dwell measured there (P2D-01).
        (c,) = d.candidates
        self.assertEqual((c.seq, c.t_s, c.onset_s, c.dwell_s, c.trigger, c.subject),
                         (53, 10.6, 0.0, 10.6, Trigger.TRACK, "track:1"))
        self.assertEqual(c.boxes, (IN,))  # the box of the firing sample (observed)
        self.assertIsNone(c.evidence_t_s)
        self.assertEqual(c.zone_id, "gate")
        actives = [state(o, "l").active for o in d.outputs]
        self.assertEqual(actives.index(True), 53)  # the state lists the stay once it has fired
        self.assertTrue(all(actives[53:]))

    def test_dwell_per_zone_and_removal_stops_the_clock(self):
        d = Driver(make_rules(loiter(dwell_s=3.0)))
        st = ScriptedTracks()
        for k in range(14):  # removed at t = 2.8 (k = 14 is the first sample without it)
            d.step(dets(), st.report(d.t, {1: IN}))
        d.step(dets(), st.report(d.t, {}))
        for _ in range(10):
            d.step(dets(), st.report(d.t, {}))
        self.assertEqual(d.candidates, [])

    def test_exit_and_reentry_restart_the_timer(self):
        d = Driver(make_rules(loiter(dwell_s=5.0)))
        st = ScriptedTracks()
        script = [IN] * 20 + [OUT] * 3 + [IN] * 30  # leaves after 4 s (exit_m 3), back at t = 4.6
        for box in script:
            d.step(dets(), st.report(d.t, {1: box}))
        self.assertEqual([(c.seq, c.onset_s, c.dwell_s) for c in d.candidates], [(48, 4.6, 5.0)])

    def test_short_absence_keeps_the_stay(self):
        d = Driver(make_rules(loiter(dwell_s=5.0)))
        st = ScriptedTracks()
        script = [IN] * 20 + [OUT] * 2 + [IN] * 10  # two outs < exit_m 3: the same stay
        for box in script:
            d.step(dets(), st.report(d.t, {1: box}))
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(25, 0.0)])

    def test_heading_condition(self):
        # Loitering "while walking towards +y" (e.g. towards a gate): a person drifting down fires at
        # the first sample past T where the heading holds; a person standing still never fires.
        d = Driver(make_rules(loiter(dwell_s=2.0, heading={"deg": 90, "tol_deg": 45, "min_speed": 0.1})))
        st = ScriptedTracks()
        for k in range(25):
            drift = foot_box(200, 600 + (20 * (k - 15) if k > 15 else 0))  # starts moving at t = 3.2
            d.step(dets(), st.report(d.t, {1: drift, 2: foot_box(300, 700)}))
        self.assertEqual([(c.subject, c.seq, c.onset_s) for c in d.candidates], [("track:1", 16, 0.0)])

    def test_unobserved_samples_and_count(self):
        d = Driver(make_rules(loiter(dwell_s=1.0)))
        st = ScriptedTracks()
        d.step(dets(), st.report(d.t, {1: IN, 2: foot_box(300, 800)}))
        d.skip(4)  # samples not observed: nothing fires, the clock is media time
        out = d.step(dets(), st.report(d.t, {1: IN, 2: foot_box(300, 800)}))
        self.assertEqual([(c.subject, c.count) for c in out.candidates], [("track:1", 2), ("track:2", 2)])
        self.assertEqual(state(out, "l").count, 2)
        self.assertEqual(state(out, "l").track_ids, (1, 2))


class RealTrackerTests(unittest.TestCase):
    """MUST-03 AC4: dwell error within 1 s with a 1.5 s occlusion around the moment the timer
    reaches T (MUST-04 AC2: the timer runs while the tracker holds the track as lost; the rule fires
    when the track is observed again, P2D-01), and the exact firing sample when the occlusion ends
    before T."""

    W, H = 60.0, 160.0  # a person about 1.7 m tall walking at about 1.4 m/s: 125 px/s

    def scene(self, jitter: float, seed: int, hidden_s: tuple[float, float] = (10.8, 12.2)):
        """``hidden_s``: the occlusion, eight samples (1.4 s of misses); by default around entry + 10 s."""
        rng = np.random.default_rng(seed)
        rules = make_rules(loiter())
        tracker = ChannelTracker(TrackerConfig())
        d = Driver(rules)
        true_entry = None
        self.track_state = {}  # t -> state of track 1 in the tracker's report
        for k in range(100):
            t = round(k * 0.2, 6)
            x = max(250.0, 610.0 - 125.0 * t)  # walks in from the right, stands at x = 250 from t = 2.88
            if true_entry is None and x <= 400.0:
                true_entry = t
            hidden = hidden_s[0] - 1e-9 <= t <= hidden_s[1] + 1e-9
            if hidden:
                det = dets()
            else:
                n = rng.standard_normal(4) * jitter
                box = foot_box(x + n[0] * self.W, 700 + n[1] * self.H, self.W * (1 + n[2]), self.H * (1 + n[3]))
                det = dets(box)
            rep = tracker.update(det, t, k * 18000)
            self.track_state[t] = {o.id: o.state.value for o in rep.tracks}.get(1)
            d.step(det, rep)
        return d, true_entry

    @staticmethod
    def first_sample_at_or_past(t: float) -> float:
        return next(round(k * 0.2, 6) for k in range(1000) if round(k * 0.2, 6) >= t - 1e-6)

    def test_dwell_error_within_one_second(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                d, true_entry = self.scene(0.02, seed)
                self.assertEqual(true_entry, 1.8)
                cands = d.by_rule("l")
                self.assertEqual(len(cands), 1, [(c.t_s, c.subject) for c in cands])
                c = cands[0]
                self.assertLessEqual(abs(c.onset_s - true_entry), 1.0)
                true_dwell = c.t_s - true_entry
                self.assertLessEqual(abs(c.dwell_s - true_dwell), 1.0)
                self.assertGreaterEqual(c.dwell_s, 10.0 - 1e-6)
                # T falls in the occlusion (10.8-12.2 s): the rule does not fire while the track is lost
                # (P2D-01) but at the first sample after it, where the tracker observes the track again
                # in the zone, with the dwell measured to that sample and that sample as evidence.
                self.assertAlmostEqual(c.t_s, 12.4, places=9)
                self.assertEqual(self.track_state[c.t_s], "confirmed")  # fired when observed again
                self.assertAlmostEqual(c.dwell_s, c.t_s - c.onset_s, places=9)
                self.assertEqual((c.ev_t_s, c.ev_seq), (c.t_s, c.seq))
                # Late by at most the tracker's lost hold (8 samples, 1.6 s at 5 fps) past entry + T.
                self.assertLessEqual(c.t_s - (c.onset_s + 10.0), 1.6 + 1e-6)

    def test_fires_at_the_first_sample_at_or_past_t_when_observed(self):
        # P2R-77: the same scene with the occlusion before T (8.0-9.4 s, within the tracker's lost
        # buffer): the stay survives it, the track is observed again at entry + T, and the rule fires
        # at exactly the first sample at or past entry + T with the measured dwell.
        for seed in range(5):
            with self.subTest(seed=seed):
                d, true_entry = self.scene(0.02, seed, hidden_s=(8.0, 9.4))
                (c,) = d.by_rule("l")
                self.assertLessEqual(abs(c.onset_s - true_entry), 1.0)
                self.assertEqual(self.track_state[c.t_s], "confirmed")  # observed when it fires
                self.assertAlmostEqual(c.t_s, self.first_sample_at_or_past(c.onset_s + 10.0), places=9)
                self.assertAlmostEqual(c.dwell_s, c.t_s - c.onset_s, places=9)
                self.assertEqual((c.ev_t_s, c.ev_seq), (c.t_s, c.seq))  # the boxes are of the firing sample


class OccupancyTests(unittest.TestCase):
    def test_occupancy_timer_tolerates_short_gaps(self):
        d = Driver(make_rules(loiter(dwell_s=3.0, occupancy=True, occupancy_gap_s=1.0)))
        for k in range(25):
            hit = not (5 <= k <= 8)  # a 0.8 s gap since the last hit at most
            d.step(dets(IN) if hit else dets(OUT), EMPTY)
        (c,) = d.candidates
        self.assertEqual((c.trigger, c.subject, c.seq, c.onset_s, c.dwell_s, c.count),
                         (Trigger.OCCUPANCY, "occupancy", 15, 0.0, 3.0, 1))
        self.assertEqual(c.boxes, (IN,))

    def test_longer_gap_restarts_the_timer(self):
        d = Driver(make_rules(loiter(dwell_s=3.0, occupancy=True, occupancy_gap_s=1.0)))
        for k in range(40):
            hit = not (5 <= k <= 10)  # 1.4 s since the last hit at k = 10 (t = 2.0 - 0.8 = 1.2 > 1.0)
            d.step(dets(IN) if hit else dets(), EMPTY)
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(26, 2.2)])

    def test_occupancy_and_track_timer_both_fire(self):
        d = Driver(make_rules(loiter(dwell_s=2.0, occupancy=True)))
        st = ScriptedTracks()
        for _ in range(12):
            d.step(dets(IN), st.report(d.t, {1: IN}, det_ids=[1]))
        self.assertEqual(sorted((c.trigger.value, c.seq) for c in d.candidates), [("occupancy", 10), ("track", 10)])
        occ = next(c for c in d.candidates if c.trigger is Trigger.OCCUPANCY)
        self.assertEqual(occ.track_ids, (1,))


class StitchTests(unittest.TestCase):
    def drive(self, stitch: bool, crowd: bool = False) -> Driver:
        d = Driver(make_rules(loiter(stitch=stitch)))
        st = ScriptedTracks()
        for k in range(100):
            t = d.t
            spec = {}
            if t <= 6.0 + 1e-9:
                spec[1] = IN
            elif t <= 7.6 + 1e-9:
                spec[1] = None          # lost, then removed by the tracker at t = 7.8
            if t >= 8.0 - 1e-9:
                spec[2] = foot_box(270, 710)  # a new id where the old one was last seen
            if crowd and t >= 8.0 - 1e-9:
                spec[3] = foot_box(230, 690)  # someone else right there: ambiguous, no stitching
            d.step(dets(), st.report(t, spec))
        return d

    def test_new_track_inherits_the_entry_time(self):
        d = self.drive(stitch=True)
        self.assertEqual([(c.subject, c.seq, c.onset_s, c.dwell_s) for c in d.candidates], [("track:2", 50, 0.0, 10.0)])

    def test_no_stitching_by_default_or_with_another_person_near(self):
        self.assertEqual([(c.subject, c.onset_s) for c in self.drive(stitch=False).candidates],
                         [("track:2", 8.0)])
        self.assertEqual(sorted((c.subject, c.onset_s) for c in self.drive(stitch=True, crowd=True).candidates),
                         [("track:2", 8.0), ("track:3", 8.0)])

    def test_fired_flag_is_inherited(self):
        d = Driver(make_rules(loiter(dwell_s=2.0, stitch=True)))
        st = ScriptedTracks()
        for k in range(40):
            t = d.t
            spec = {}
            if t <= 3.0 + 1e-9:
                spec[1] = IN            # fires at t = 2.0
            elif t <= 4.0 + 1e-9:
                spec[1] = None
            if t >= 4.4 - 1e-9:
                spec[2] = foot_box(260, 705)
            d.step(dets(), st.report(t, spec))
        self.assertEqual([c.subject for c in d.candidates], ["track:1"])  # the same stay: no second alarm


if __name__ == "__main__":
    unittest.main()
