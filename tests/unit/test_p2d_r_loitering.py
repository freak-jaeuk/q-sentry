"""P2D-01 (b2): a track loitering rule keeps a stay and its entry time while the track is
lost (MUST-04 AC2) but fires only at a sample where the track is observed and its anchor is in the
zone; ``dwell_s`` is measured at that sample and the candidate's evidence is that sample (no
``evidence_t_s``). Its RuleState lists only the stays it has fired for.

Before the decision a stay whose dwell reached T while the track was lost fired at once with the
last observed box (an unseen leaver got a false alarm reporting dwell_s = T), and a stay kept by the
exit hysteresis (exit_m) fired with the anchor outside the zone; the rule state listed such stays.

Real ChannelTracker scenes (defaults: lost_buffer_s 1.5 s, held 8 samples at 5 fps), 1280 x 720,
T 10 s, constant boxes of score 0.8; scripted scenes on 1000 x 1000 frames
(tests/unit/test_rules_helpers.py).
"""

from __future__ import annotations

import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.types import Detections
from qsentry.rules import ChannelRules, parse_channel_rules
from qsentry.track import ChannelTracker, TrackerConfig
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules, state

W, H = 1280, 720
FRONT = {"id": "z", "polygon": [[0.55, 0.8], [0.95, 0.8], [0.95, 1.0], [0.55, 1.0]]}  # to the bottom border
MID = {"id": "z", "polygon": [[0.3, 0.4], [0.7, 0.4], [0.7, 0.9], [0.3, 0.9]]}        # x 384..896
BOX_FRONT = (860.0, 560.0, 940.0, 720.0)
EDGE_X = 896.0  # the right edge of MID

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
IN = foot_box(250, 700)
OUT = foot_box(600, 700)


def eps_in(t: float, a: float, b: float) -> bool:
    return a - 1e-9 <= t <= b + 1e-9


class RealScene:
    """ChannelTracker + ChannelRules with one loitering rule; ``foot(t)`` gives the bottom-centre x of
    an 80 x 160 box with its bottom at y 600 (MID), or None for a sample without a detection;
    ``box(t)`` gives a whole box instead."""

    def __init__(self, zone: dict, n: int, foot=None, box=None, **rule) -> None:
        cfg = parse_channel_rules({"zones": [zone], "rules": [{"id": "l", "type": "loitering", "zone": "z", **rule}]},
                                  {}, "channels[0]")
        rules = ChannelRules("cam01", 0, cfg)
        tracker = ChannelTracker(TrackerConfig())
        self.candidates = []
        self.states = {}     # t -> RuleState of 'l'
        self.track_state = {}  # t -> {track id: state}
        for k in range(n):
            t = round(k * 0.2, 6)
            if box is not None:
                b = box(t)
            else:
                x = foot(t)
                b = None if x is None else (x - 40.0, 440.0, x + 40.0, 600.0)
            det = (Detections(np.array([b], np.float32), np.array([0.8], np.float32), np.array([0], np.int16))
                   if b is not None else Detections.empty())
            rep = tracker.update(det, t, k * 18000)
            out = rules.update(seq=k, pts=k * 18000, t_s=t, wall_s=t, src_w=W, src_h=H, detections=det, tracks=rep,
                               observed=True)
            self.track_state[t] = {o.id: o.state.value for o in rep.tracks}
            self.states[t] = state(out, "l")
            self.candidates.extend(out.candidates)


def walk(t0: float, v: float):
    """Stands at x 640 (inside MID), walks right at ``v`` px/s from ``t0``."""
    return lambda t: 640.0 if t < t0 else 640.0 + v * (t - t0)


class UnseenLeaverTests(unittest.TestCase):
    """A person whose last detection is before T and who leaves unseen (out of the frame at the
    bottom border, through a door) never fires: the lost track is not an observation."""

    def test_leaver_at_the_border_gives_no_candidate(self):
        for last in (8.4, 8.6, 9.0, 9.8):
            with self.subTest(last_detection=last):
                sc = RealScene(FRONT, 80, box=lambda t, last=last: BOX_FRONT if t <= last + 1e-9 else None)
                self.assertEqual([(c.t_s, c.dwell_s) for c in sc.candidates], [])
                self.assertEqual(sc.track_state[10.0], {1: "lost"})  # the tracker still holds it at T

    def test_rule_state_lists_no_stay_that_never_fired(self):
        sc = RealScene(FRONT, 60, box=lambda t: BOX_FRONT if t <= 8.6 + 1e-9 else None)
        st = sc.states[10.0]
        self.assertEqual((st.active, st.count, st.track_ids), (False, 0, ()))
        self.assertFalse(any(s.active for s in sc.states.values()))


class OccludedLoitererTests(unittest.TestCase):
    def test_fires_at_the_first_observed_in_zone_sample_after_the_occlusion(self):
        sc = RealScene(MID, 110, foot=lambda t: None if eps_in(t, 9.0, 10.4) else 640.0)
        (c,) = sc.candidates
        self.assertEqual((c.t_s, c.onset_s, c.subject), (10.6, 0.0, "track:1"))
        self.assertAlmostEqual(c.dwell_s, 10.6, places=9)
        self.assertEqual(sc.track_state[10.6], {1: "confirmed"})  # observed when it fires
        self.assertEqual((c.evidence_t_s, c.evidence_pts, c.evidence_seq), (None, None, None))
        self.assertEqual((c.ev_t_s, c.ev_seq), (c.t_s, c.seq))
        for t in (10.0, 10.2, 10.4):  # T reached while lost: not in the state until it fires
            self.assertFalse(sc.states[t].active, t)
        st = sc.states[10.6]
        self.assertEqual((st.active, st.count, st.track_ids), (True, 1, (1,)))

    def test_scripted_lost_across_t_fires_when_observed_in_the_zone(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate"}]}))
        st = ScriptedTracks()
        for k in range(70):  # lost 9.0-10.4 s (k 45..52)
            d.step(dets(), st.report(d.t, {1: None} if 45 <= k <= 52 else {1: IN}))
        (c,) = d.candidates
        self.assertEqual((c.seq, c.t_s, c.onset_s, c.dwell_s, c.boxes), (53, 10.6, 0.0, 10.6, (IN,)))
        self.assertIsNone(c.evidence_t_s)
        actives = [state(o, "l").active for o in d.outputs]
        self.assertEqual(actives.index(True), 53)
        self.assertTrue(all(actives[53:]))

    def test_scripted_seen_outside_within_exit_m_waits_for_an_in_zone_sample(self):
        # Lost across T, then observed twice outside the zone (the stay survives: exit_m 3), then in
        # the zone again: fires at that in-zone sample with the dwell measured there.
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate"}]}))
        st = ScriptedTracks()
        script = [IN] * 45 + [None] * 8 + [OUT] * 2 + [IN] * 5
        for box in script:
            d.step(dets(), st.report(d.t, {1: box}))
        (c,) = d.candidates
        self.assertEqual((c.seq, c.t_s, c.dwell_s, c.boxes), (55, 11.0, 11.0, (IN,)))
        self.assertEqual(c.onset_s, 0.0)  # the same stay
        for o in d.outputs[:55]:
            self.assertFalse(state(o, "l").active)

    def test_tracks_none_is_no_observation(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate",
                                                           "dwell_s": 2.0}]}))
        st = ScriptedTracks()
        for _ in range(10):
            d.step(dets(), st.report(d.t, {1: IN}))
        out = d.step(dets(), None)  # t 2.0: the tracker gave no output for this sample
        self.assertEqual(out.candidates, ())
        self.assertFalse(state(out, "l").active)
        out = d.step(dets(), st.report(d.t, {1: IN}))
        self.assertEqual([(c.seq, c.dwell_s) for c in out.candidates], [(11, 2.2)])


class WalkOutTests(unittest.TestCase):
    """(b2): the stay survives exit_m out-of-zone samples, but the alarm needs an in-zone observation."""

    def test_walks_out_while_hidden_and_is_picked_up_outside(self):
        # 100 px/s from 6.6 s: crosses the edge at 9.16 s (true dwell 9.16 s), hidden 8.6-10.0 s,
        # re-associated outside the zone at 10.2 s and leaves after exit_m samples.
        w = walk(6.6, 100.0)
        sc = RealScene(MID, 70, foot=lambda t: None if eps_in(t, 8.6, 10.0) else w(t))
        self.assertEqual(sc.track_state[10.2], {1: "confirmed"})
        self.assertEqual(sc.candidates, [])
        self.assertFalse(any(s.active for s in sc.states.values()))

    def test_walks_out_in_view_shortly_before_t(self):
        # 125 px/s from 7.6 s: crosses the edge at 9.65 s; at 10.0 s the stay is still kept by exit_m.
        sc = RealScene(MID, 70, foot=walk(7.6, 125.0))
        self.assertEqual(sc.candidates, [])
        st = sc.states[10.0]
        self.assertEqual((st.active, st.count, st.track_ids), (False, 0, ()))

    def test_pass_through_step_outside_the_zone_does_not_fire(self):
        # T (2 s) passes while the track is lost (1.8-2.0 s); it is seen outside at x 50 (exit_m 3
        # keeps the stay), then its step to x 600 passes through the zone (x 100..400) with both end
        # points outside. The step keeps the stay (it resets the exit count) but the anchor is outside
        # at that sample, so it does not fire there; three samples outside end the stay.
        rules = {"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate", "dwell_s": 2.0}]}
        d = Driver(make_rules(rules))
        st = ScriptedTracks()
        for box in [IN] * 9 + [None] * 2 + [foot_box(50, 700), OUT] + [OUT] * 4:
            d.step(dets(), st.report(d.t, {1: box}))
        self.assertEqual(d.candidates, [])
        self.assertFalse(any(state(o, "l").active for o in d.outputs))
        # The same stay fires at the next observed in-zone sample, with its entry as onset.
        d = Driver(make_rules(rules))
        st = ScriptedTracks()
        for box in [IN] * 9 + [None] * 2 + [foot_box(50, 700), OUT, IN]:
            d.step(dets(), st.report(d.t, {1: box}))
        (c,) = d.candidates
        self.assertEqual((c.seq, c.t_s, c.onset_s, c.boxes), (13, 2.6, 0.0, (IN,)))
        self.assertAlmostEqual(c.dwell_s, 2.6, places=9)
        self.assertIsNone(c.evidence_t_s)

    def test_walk_out_after_t_still_fires_at_t(self):
        # Control: crossing the edge at 10.05 s (true dwell 10.05 s) fires at 10.0 s, anchor inside.
        sc = RealScene(MID, 70, foot=walk(8.0, 125.0))
        (c,) = sc.candidates
        self.assertEqual(c.t_s, 10.0)
        self.assertAlmostEqual(c.dwell_s, 10.0, places=9)
        self.assertLess((c.boxes[0][0] + c.boxes[0][2]) / 2, EDGE_X)
        self.assertIsNone(c.evidence_t_s)
        self.assertEqual(sc.states[10.0].track_ids, (1,))


class FiredStayStateTests(unittest.TestCase):
    """Pins: a stay that has fired stays in the state for as long as the stay lasts (lost, or kept by
    exit_m), as before."""

    def test_fired_then_hidden_stays_in_the_state(self):
        sc = RealScene(MID, 60, foot=lambda t: None if eps_in(t, 10.2, 10.4) else 640.0)
        (c,) = sc.candidates
        self.assertEqual(c.t_s, 10.0)
        for t in (10.2, 10.4):
            self.assertEqual(sc.track_state[t], {1: "lost"})
            st = sc.states[t]
            self.assertEqual((st.active, st.count, st.track_ids), (True, 1, (1,)), t)

    def test_fired_then_out_of_zone_within_exit_m_stays_in_the_state(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate",
                                                           "dwell_s": 2.0}]}))
        st = ScriptedTracks()
        for box in [IN] * 11 + [OUT] * 3:  # fires at 2.0 s (k 10); out at k 11, 12, 13 (exit_m 3)
            d.step(dets(), st.report(d.t, {1: box}))
        self.assertEqual([c.seq for c in d.candidates], [10])
        self.assertEqual([state(o, "l").track_ids for o in d.outputs[10:]], [(1,), (1,), (1,), ()])

    def test_count_lists_fired_stays_only(self):
        # Track 1 fires at 2.0 s; track 2 entered later and has not reached T: the state counts 1.
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate",
                                                           "dwell_s": 2.0}]}))
        st = ScriptedTracks()
        for k in range(14):
            spec = {1: IN}
            if k >= 5:
                spec[2] = foot_box(300, 800)
            d.step(dets(), st.report(d.t, spec))
        c1 = d.candidates[0]
        self.assertEqual((c1.subject, c1.seq, c1.count), ("track:1", 10, 2))  # the candidate counts every stay
        s = state(d.outputs[12], "l")
        self.assertEqual((s.active, s.count, s.track_ids), (True, 1, (1,)))


class ZoneGateAtFiringTests(unittest.TestCase):
    """"In the zone" at the firing sample is the engine's in-zone test, the one enter_n and exit_m use:
    the zone's anchor rule plus its class and height gates (as for entering and leaving the zone).
    A track that fails the zone's gates is out of the zone at that sample."""

    def test_class_gate_failing_at_t_waits_for_a_passing_sample(self):
        # The anchor stays inside; the class is 'car' at 2.0 and 2.2 s (T 2 s): fires at 2.4 s.
        d = Driver(make_rules({"zones": [dict(GATE, classes=["person"])],
                               "rules": [{"id": "l", "type": "loitering", "zone": "gate", "dwell_s": 2.0}]}))
        st = ScriptedTracks()
        for k in range(14):
            d.step(dets(), st.report(d.t, {1: IN}, cls={1: 2 if k in (10, 11) else 0}))
        (c,) = d.candidates
        self.assertEqual((c.seq, c.t_s, c.onset_s), (12, 2.4, 0.0))
        self.assertAlmostEqual(c.dwell_s, 2.4, places=9)
        self.assertEqual([state(o, "l").active for o in d.outputs[9:13]], [False, False, False, True])

    def test_height_gate_failing_at_t_waits_for_a_passing_sample(self):
        # min_height 0.1 (100 px): the box shrinks to 90 px at 2.0 and 2.2 s; fires at 2.4 s.
        d = Driver(make_rules({"zones": [dict(GATE, min_height=0.1)],
                               "rules": [{"id": "l", "type": "loitering", "zone": "gate", "dwell_s": 2.0}]}))
        st = ScriptedTracks()
        for k in range(14):
            d.step(dets(), st.report(d.t, {1: foot_box(250, 700, 40, 90.0) if k in (10, 11) else IN}))
        self.assertEqual([(c.seq, c.t_s) for c in d.candidates], [(12, 2.4)])


class HeadingLoiteringTests(unittest.TestCase):
    def test_lost_track_meeting_the_heading_does_not_fire_until_observed(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate",
                                                           "dwell_s": 2.0,
                                                           "heading": {"deg": 0, "tol_deg": 30, "min_speed": 0.0}}]}))
        st = ScriptedTracks()
        for k in range(10):  # until 1.8 s, moving up: no heading
            d.step(dets(), st.report(d.t, {1: IN}, direction={1: (0.0, -50.0)}))
        for k in range(3):   # lost 2.0-2.4 s, direction +x (the heading holds)
            d.step(dets(), st.report(d.t, {1: None}, direction={1: (60.0, 0.0)}))
        self.assertEqual(d.candidates, [])
        self.assertFalse(state(d.outputs[-1], "l").active)
        d.step(dets(), st.report(d.t, {1: IN}, direction={1: (60.0, 0.0)}))  # 2.6 s: observed, in the zone
        (c,) = d.candidates
        self.assertEqual((c.seq, c.t_s, c.dwell_s, c.boxes), (13, 2.6, 2.6, (IN,)))
        self.assertIsNone(c.evidence_t_s)


if __name__ == "__main__":
    unittest.main()
