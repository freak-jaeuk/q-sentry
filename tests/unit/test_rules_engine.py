"""Rule engine (qsentry.rules.ChannelRules): intrusion (ID-free and track), hysteresis, thin zones,
line crossing, heading, schedules, pause, overlap anchor, robustness and determinism.

All scenes are synthetic and deterministic, 5 fps, 1000 x 1000 frames (tests/unit/test_rules_helpers.py).
"""

from __future__ import annotations

import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import RuleType, Trigger
from qsentry.rules import ChannelRules, parse_channel_rules
from qsentry.rules.schedule import wall_seconds
from qsentry.track import ChannelTracker, TrackerConfig
from qsentry.track.channel import TrackReport
from tests.unit.test_rules_helpers import CAR, PERSON, TRUCK, Driver, ScriptedTracks, dets, foot_box, make_rules, state

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
IN = foot_box(250, 700)
OUT = foot_box(600, 700)
EMPTY = TrackReport((), (), ())


def zone(**kw) -> dict:
    return {**GATE, **kw}


class IdFreeIntrusionTests(unittest.TestCase):
    def rules(self, **rule):
        return make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate", **rule}]})

    def run_pattern(self, pattern: str, **rule) -> Driver:
        d = Driver(self.rules(**rule))
        for ch in pattern:
            if ch == "H":
                d.step(dets(IN))
            elif ch == "N":
                d.step(dets(OUT))
            else:  # "-": a sample that was not observed (dropped, failed, skipped)
                d.skip()
        return d

    def test_two_of_three_with_flicker(self):
        d = self.run_pattern("HNH")
        self.assertEqual([c.seq for c in d.candidates], [2])
        c = d.candidates[0]
        self.assertEqual((c.trigger, c.subject, c.onset_s, c.t_s, c.rule_type, c.zone_id),
                         (Trigger.ID_FREE, "zone", 0.0, 0.4, RuleType.INTRUSION, "gate"))
        self.assertEqual((c.count, c.boxes, c.classes), (1, (IN,), (PERSON,)))
        self.assertEqual(c.ruleset_id, d.rules.ruleset_id)
        self.assertEqual(c.t_capture_ns, int(0.4 * 1e9))
        self.assertTrue(state(d.outputs[2], "i").active)
        self.assertFalse(state(d.outputs[1], "i").active)

    def test_isolated_hits_never_fire(self):
        self.assertEqual(self.run_pattern("HNNHNNHNNH").candidates, [])

    def test_rearm_after_exit_m_no_hit_samples(self):
        # fires at 1; two misses do not re-arm (exit_m 3); three do; fires again at 11 with onset 10
        d = self.run_pattern("HHNNHHNNNHH")
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(1, 0.0), (10, 1.8)])
        self.assertTrue(state(d.outputs[7], "i").active)
        self.assertFalse(state(d.outputs[8], "i").active)

    def test_exit_m_from_zone(self):
        d = make_rules({"zones": [zone(exit_m=1)], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]})
        dr = Driver(d)
        for ch in "HHNHH":
            dr.step(dets(IN) if ch == "H" else dets())
        self.assertEqual([c.seq for c in dr.candidates], [1, 4])  # one miss re-arms; fresh 2-of-3 needed

    def test_dropped_samples_are_not_misses(self):
        d = self.run_pattern("H-H")
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(2, 0.0)])
        skipped = d.outputs[1]
        self.assertFalse(skipped.observed)
        self.assertEqual(skipped.candidates, ())
        self.assertIs(skipped.states, d.outputs[0].states)  # nothing changed while unobserved
        # unobserved samples never re-arm a firing rule either
        d = self.run_pattern("HH------H")
        self.assertEqual(len(d.candidates), 1)
        self.assertTrue(state(d.outputs[-2], "i").active)

    def test_window_does_not_span_long_gaps(self):
        d = self.run_pattern("H------HH")  # 1.4 s between the first two observed samples
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(8, 1.4)])
        d = self.run_pattern("H----H")  # exactly max_gap_s (1.0 s): still one window
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(5, 0.0)])
        d = self.run_pattern("H----H", max_gap_s=0.5)
        self.assertEqual(d.candidates, [])

    def test_subject_still_there_after_a_gap_fires_again(self):
        d = self.run_pattern("HHH----------HH")
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(1, 0.0), (14, 2.6)])

    def test_gates_count_and_track_ids(self):
        rules = make_rules({"zones": [zone(min_height=0.15)],
                            "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]})
        d = Driver(rules)
        tall = foot_box(200, 700, h=200)
        small = foot_box(300, 800, h=100)
        det = dets(tall, foot_box(320, 800, h=200), small, foot_box(600, 700, h=200), cls=[PERSON, CAR, PERSON, PERSON])
        rep = TrackReport((), (7, None, 8, 9), ())
        d.step(det, rep)
        out = d.step(det, rep)
        (c,) = out.candidates
        self.assertEqual((c.count, c.boxes, c.classes, c.track_ids), (1, (tall,), (PERSON,), (7,)))
        self.assertEqual(state(out, "i").count, 1)
        self.assertEqual(state(out, "i").track_ids, (7,))

    def test_min_score_gate(self):
        rules = make_rules({"zones": [zone(min_score=0.5)],
                            "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]})
        d = Driver(rules)
        for _ in range(3):
            d.step(dets(IN, scores=0.45))
        self.assertEqual(d.candidates, [])
        d.step(dets(IN, scores=0.6))
        d.step(dets(IN, scores=0.6))
        self.assertEqual(len(d.candidates), 1)

    def test_car_and_truck_on_one_vehicle_count_once(self):
        lot = {"id": "lot", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], "classes": ["car", "truck"]}
        car = (300.0, 400.0, 500.0, 520.0)
        truck = (302.0, 401.0, 501.0, 521.0)
        other = (700.0, 400.0, 900.0, 520.0)
        for dedup, want in ((0.9, 2), (None, 3)):
            cfg = parse_channel_rules({"zones": [lot], "rules": [{"id": "v", "type": "intrusion", "zone": "lot"}]},
                                      {}, "channels[0]", dedup_iou=dedup)
            d = Driver(ChannelRules("c", 0, cfg))
            det = dets(car, truck, other, cls=[CAR, TRUCK, CAR], scores=[0.6, 0.8, 0.7])
            d.step(det)
            d.step(det)
            (c,) = d.candidates
            self.assertEqual(c.count, want, dedup)
            if dedup:
                self.assertEqual(c.boxes, (truck, other))  # the higher-scoring box of the pair stays
                self.assertEqual(c.classes, (TRUCK, CAR))


class TrackIntrusionTests(unittest.TestCase):
    def setUp(self):
        self.st = ScriptedTracks()

    def drive(self, positions: list, zone_kw: dict | None = None, **rule) -> Driver:
        rules = make_rules({"zones": [zone(**(zone_kw or {}))],
                            "rules": [{"id": "t", "type": "intrusion", "zone": "gate", "trigger": "track", **rule}]})
        d = Driver(rules)
        for p in positions:
            spec = {} if p == "gone" else {1: p}
            d.step(dets(), self.st.report(d.t, spec))
        return d

    def test_enter_n_and_exit_m(self):
        seq = [OUT, IN, IN, OUT, IN, IN, IN, OUT, IN, OUT, OUT, IN, IN, IN]
        d = self.drive(seq, {"enter_n": 3, "exit_m": 2})
        self.assertEqual([(c.seq, c.onset_s, c.subject) for c in d.candidates],
                         [(6, 0.8, "track:1"), (13, 2.2, "track:1")])
        c = d.candidates[0]
        self.assertEqual((c.trigger, c.track_ids, c.boxes, c.count), (Trigger.TRACK, (1,), (IN,), 1))
        self.assertEqual([state(o, "t").active for o in d.outputs],
                         [False, False, False, False, False, False, True, True, True, True, False, False, False, True])

    def test_lost_samples_are_not_out(self):
        seq = [IN, None, None, None, None, None, None, IN, OUT, OUT, OUT]
        d = self.drive(seq)
        self.assertEqual([c.seq for c in d.candidates], [0])
        self.assertTrue(all(state(o, "t").active for o in d.outputs[:10]))
        self.assertFalse(state(d.outputs[10], "t").active)  # three observed outs

    def test_lost_track_stays_where_last_observed(self):
        # observed outside, then lost with the tracker's prediction inside the zone: no entry
        seq = [OUT, ("lost", IN), ("lost", IN), ("lost", IN)]
        d = self.drive(seq)
        self.assertEqual(d.candidates, [])
        # observed inside, then lost with the prediction outside: still inside
        d = self.drive([IN, ("lost", OUT), ("lost", OUT)])
        self.assertEqual(len(d.candidates), 1)
        self.assertTrue(state(d.outputs[-1], "t").active)

    def test_removed_track_ends_its_stay(self):
        d = self.drive([IN, IN, "gone"])
        self.assertFalse(state(d.outputs[-1], "t").active)
        d.step(dets(), self.st.report(d.t, {2: IN}))  # a new id is a new subject
        self.assertEqual([c.subject for c in d.candidates], ["track:1", "track:2"])

    def test_both_triggers_side_by_side(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "b", "type": "intrusion", "zone": "gate",
                                                         "trigger": "both"}]})
        d = Driver(rules)
        st = ScriptedTracks()
        for _ in range(3):
            d.step(dets(IN), st.report(d.t, {4: IN}, det_ids=[4]))
        self.assertEqual([(c.trigger, c.seq) for c in d.candidates], [(Trigger.TRACK, 0), (Trigger.ID_FREE, 1)])
        self.assertEqual(d.candidates[1].track_ids, (4,))

    def test_class_read_every_sample(self):
        rules = make_rules({"zones": [zone(classes=["car"])],
                            "rules": [{"id": "t", "type": "intrusion", "zone": "gate", "trigger": "track"}]})
        d = Driver(rules)
        st = ScriptedTracks()
        d.step(dets(), st.report(0.0, {1: IN}, cls={1: TRUCK}))
        d.step(dets(), st.report(0.2, {1: IN}, cls={1: TRUCK}))
        self.assertEqual(d.candidates, [])
        d.step(dets(), st.report(0.4, {1: IN}, cls={1: CAR}))
        self.assertEqual([c.classes for c in d.candidates], [(CAR,)])


class ThinZoneTests(unittest.TestCase):
    STRIP = {"id": "strip", "polygon": [[0.5, 0.0], [0.52, 0.0], [0.52, 1.0], [0.5, 1.0]]}

    def rules(self):
        return make_rules({"zones": [self.STRIP], "rules": [
            {"id": "t", "type": "intrusion", "zone": "strip", "trigger": "track"},
            {"id": "f", "type": "intrusion", "zone": "strip"}]})

    def test_fast_mover_crossing_between_samples(self):
        d = Driver(self.rules())
        st = ScriptedTracks()
        for x in (300, 450, 650, 800):  # 200 px per sample over a 20 px strip
            box = foot_box(x, 700)
            d.step(dets(box), st.report(d.t, {1: box}))
        self.assertEqual([(c.rule_id, c.seq, c.onset_s, c.subject) for c in d.candidates], [("t", 2, 0.4, "track:1")])
        self.assertEqual(d.candidates[0].boxes, (foot_box(650, 700),))  # evidence: where the track is now

    def test_no_pass_through_for_steps_from_before_arming(self):
        d = Driver(self.rules())
        st = ScriptedTracks()
        box = foot_box(450, 700)
        d.step(dets(box), st.report(d.t, {1: box}))
        d.rules.pause("ptz_moving")
        box = foot_box(470, 700)
        d.step(dets(box), st.report(d.t, {1: box}))
        d.rules.resume()
        box = foot_box(650, 700)  # this step began while the rules were paused
        d.step(dets(box), st.report(d.t, {1: box}))
        box = foot_box(400, 700)  # and this one counts
        d.step(dets(box), st.report(d.t, {1: box}))
        self.assertEqual([(c.seq, c.subject) for c in d.candidates], [(3, "track:1")])


class LineCrossingTests(unittest.TestCase):
    FENCE = {"id": "fence", "points": [[0.5, 0.1], [0.5, 0.9]]}  # x = 500, 800 px long: band 16 px

    def walk(self, xs, y: float = 500.0, lines=None, **rule) -> Driver:
        rules = make_rules({"lines": lines or [self.FENCE],
                            "rules": [{"id": "x", "type": "line_crossing", "line": "fence", **rule}]})
        d = Driver(rules)
        st = ScriptedTracks()
        for x in xs:
            spec = {1: None} if x is None else {1: foot_box(x, y)}
            d.step(dets(), st.report(d.t, spec))
        return d

    def test_both_ways_with_jitter_counts_once_each(self):
        xs = [300, 450, 495, 505, 495, 507, 498, 502, 600, 600, 520, 490, 480, 300]
        d = self.walk(xs)
        self.assertEqual([(c.seq, c.direction, c.onset_s) for c in d.candidates],
                         [(8, "a_to_b", 0.6), (12, "b_to_a", 2.2)])
        c = d.candidates[0]
        self.assertEqual((c.zone_id, c.trigger, c.subject, c.count, c.track_ids), ("fence", Trigger.TRACK, "track:1",
                                                                                   1, (1,)))
        self.assertTrue(state(d.outputs[8], "x").active)
        self.assertFalse(state(d.outputs[9], "x").active)

    def test_direction_filter(self):
        xs = [300, 450, 495, 505, 495, 507, 498, 502, 600, 600, 520, 490, 480, 300]
        self.assertEqual([c.direction for c in self.walk(xs, direction="a_to_b").candidates], ["a_to_b"])
        self.assertEqual([c.direction for c in self.walk(xs, direction="b_to_a").candidates], ["b_to_a"])

    def test_jitter_without_crossing(self):
        self.assertEqual(self.walk([300, 495, 505, 495, 505, 300]).candidates, [])
        self.assertEqual(self.walk([300, 490, 510, 490, 510, 490, 300]).candidates, [])

    def test_track_born_inside_the_band_needs_to_settle_first(self):
        self.assertEqual(self.walk([495, 505, 600]).candidates, [])
        self.assertEqual(len(self.walk([495, 300, 600]).candidates), 1)
        # The real tracker reports a newly confirmed track with its tentative first detection in the
        # trajectory, so its first reported step starts where it was born (P2R-42).
        for born, want in ((495, 0), (300, 1)):
            rules = make_rules({"lines": [self.FENCE],
                                "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]})
            d = Driver(rules)
            st = ScriptedTracks()
            d.step(dets(), st.report(d.t, {}))  # armed before the track is born
            d.step(dets(), st.report(d.t, {1: foot_box(505, 500)}, tentative={1: [(0.1, foot_box(born, 500))]}))
            d.step(dets(), st.report(d.t, {1: foot_box(600, 500)}))
            self.assertEqual(len(d.candidates), want, born)

    def test_around_the_end_of_the_line(self):
        self.assertEqual(self.walk([300, 450, 550, 700], y=960).candidates, [])

    def test_crossing_while_occluded(self):
        d = self.walk([300, 450, None, None, None, 600])
        self.assertEqual([(c.seq, c.direction, c.onset_s) for c in d.candidates], [(5, "a_to_b", 1.0)])

    def test_polyline_vertex_counts_once(self):
        ell = {"id": "fence", "points": [[0.2, 0.5], [0.5, 0.5], [0.5, 0.2]]}
        rules = make_rules({"lines": [ell], "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]})
        d = Driver(rules)
        st = ScriptedTracks()
        for p in ((450.0, 450.0), (550.0, 550.0), (600.0, 600.0)):  # through the corner (500, 500)
            d.step(dets(), st.report(d.t, {1: foot_box(*p)}))
        self.assertEqual([c.direction for c in d.candidates], ["b_to_a"])

    def test_heading_condition(self):
        xs = [300, 400, 600, 700]
        self.assertEqual(len(self.walk(xs, heading={"deg": 0, "tol_deg": 45}).candidates), 1)
        self.assertEqual(self.walk(xs, heading={"deg": 180, "tol_deg": 45}).candidates, [])

    def test_class_gate(self):
        rules = make_rules({"lines": [{**self.FENCE, "classes": ["car"]}],
                            "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]})
        d = Driver(rules)
        st = ScriptedTracks()
        for x in (300, 450, 600):
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500)}))
        self.assertEqual(d.candidates, [])


class HeadingTests(unittest.TestCase):
    def test_intrusion_heading(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "h", "type": "intrusion", "zone": "gate",
                                                         "trigger": "track", "heading": {"deg": 0, "tol_deg": 45}}]})
        d = Driver(rules)
        st = ScriptedTracks()
        for k in range(6):
            spec = {1: foot_box(50 + 60 * k, 700),    # moving +x into the zone: fires
                    2: foot_box(550 - 60 * k, 800),   # moving -x into the zone: never
                    3: foot_box(250, 600)}            # standing inside: never (no speed)
            d.step(dets(), st.report(d.t, spec))
        self.assertEqual([c.subject for c in d.candidates], ["track:1"])
        self.assertEqual(d.candidates[0].onset_s, d.candidates[0].t_s)  # fired on entry


class ScheduleTests(unittest.TestCase):
    SCHED = {"night": {"tz": "Asia/Seoul", "daily": ["22:00-06:00"]}}

    def rules(self):
        return make_rules({"zones": [GATE], "rules": [
            {"id": "f", "type": "intrusion", "zone": "gate", "schedule": "night"},
            {"id": "t", "type": "intrusion", "zone": "gate", "trigger": "track", "schedule": "night"},
            {"id": "l", "type": "loitering", "zone": "gate", "dwell_s": 2.0, "schedule": "night"},
            {"id": "always", "type": "intrusion", "zone": "gate"}]}, self.SCHED)

    def test_arming_at_22_and_fresh_onsets(self):
        wall0 = wall_seconds(2027, 1, 4, 21, 59, 59.0)
        d = Driver(self.rules(), wall0=wall0)
        st = ScriptedTracks()
        for _ in range(20):
            d.step(dets(IN), st.report(d.t, {1: IN}, det_ids=[1]))
        armed = [state(o, "f").armed for o in d.outputs]
        self.assertEqual(armed, [False] * 5 + [True] * 15)  # 22:00:00.0 is the sample at t = 1.0
        got = sorted((c.rule_id, c.seq, c.onset_s) for c in d.candidates)
        self.assertEqual(got, [("always", 1, 0.0), ("f", 6, 1.0), ("l", 15, 1.0), ("t", 5, 1.0)])
        self.assertTrue(all(not state(o, "t").active for o in d.outputs[:5]))

    def test_disarm_at_06_clears_and_rearms_fresh(self):
        wall0 = wall_seconds(2027, 1, 5, 5, 59, 59.0)
        d = Driver(self.rules(), wall0=wall0)
        st = ScriptedTracks()
        for _ in range(8):
            d.step(dets(IN), st.report(d.t, {1: IN}))
        self.assertEqual([state(o, "t").armed for o in d.outputs], [True] * 5 + [False] * 3)
        self.assertTrue(state(d.outputs[4], "t").active)
        self.assertFalse(state(d.outputs[5], "t").active)
        self.assertEqual(sorted(c.rule_id for c in d.candidates), ["always", "f", "t"])  # all before 06:00
        self.assertEqual(d.rules.stats()["disarms"], 3)
        self.assertEqual(d.rules.stats()["disarmed"], ["f", "l", "t"])


class PauseTests(unittest.TestCase):
    def test_pause_and_resume(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"},
                                                        {"id": "t", "type": "intrusion", "zone": "gate",
                                                         "trigger": "track"}]})
        d = Driver(rules)
        st = ScriptedTracks()

        def step():
            return d.step(dets(IN), st.report(d.t, {1: IN}))

        step()
        step()
        self.assertEqual(sorted(c.rule_id for c in d.candidates), ["i", "t"])
        rules.pause("ptz_moving")
        rules.pause("tamper")
        self.assertTrue(rules.paused)
        for _ in range(4):
            out = step()
            self.assertTrue(out.paused)
            self.assertEqual(out.candidates, ())
            self.assertFalse(any(s.active for s in out.states))
        rules.resume("ptz_moving")
        self.assertEqual(rules.pause_reasons, ("tamper",))
        self.assertTrue(step().paused)
        rules.resume("tamper")
        self.assertFalse(rules.paused)
        out = step()  # subjects start fresh: the track enters again, the ID-free window refills
        self.assertFalse(out.paused)
        self.assertEqual([(c.rule_id, c.onset_s) for c in out.candidates], [("t", out.t_s)])
        out2 = step()
        self.assertEqual([(c.rule_id, c.onset_s) for c in out2.candidates], [("i", out.t_s)])
        self.assertEqual(rules.stats()["paused_samples"], 5)


class OverlapAnchorTests(unittest.TestCase):
    U = {"id": "u", "anchor": "overlap", "overlap_ratio": 0.5,
         "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.3, 0.4], [0.3, 0.2], [0.2, 0.2], [0.2, 0.4], [0.1, 0.4]]}

    def fires(self, box) -> bool:
        rules = make_rules({"zones": [self.U], "rules": [{"id": "i", "type": "intrusion", "zone": "u"}]})
        d = Driver(rules)
        d.step(dets(box))
        d.step(dets(box))
        return bool(d.candidates)

    def test_concave_zone(self):
        self.assertFalse(self.fires((210, 250, 290, 390)))   # inside the notch: ratio 0
        self.assertTrue(self.fires((150, 250, 250, 390)))    # half on the left arm: ratio 0.5
        self.assertFalse(self.fires((190, 250, 290, 390)))   # mostly in the notch: ratio 0.1
        self.assertTrue(self.fires((150, 120, 350, 180)))    # over the bar: ratio 1
        self.assertFalse(self.fires((500, 500, 600, 600)))   # elsewhere

    def test_track_rules_use_the_overlap_too(self):
        rules = make_rules({"zones": [self.U], "rules": [{"id": "t", "type": "intrusion", "zone": "u",
                                                           "trigger": "track"}]})
        d = Driver(rules)
        st = ScriptedTracks()
        d.step(dets(), st.report(0.0, {1: (210, 250, 290, 390), 2: (150, 250, 250, 390)}))
        self.assertEqual([c.subject for c in d.candidates], ["track:2"])


class RobustnessTests(unittest.TestCase):
    def test_timeline_reset(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]}))
        d.step(dets(IN), t=50.0)
        d.step(dets(IN), t=50.2)
        d.step(dets(IN), t=0.0)  # a new timeline (camera restarted): starts over
        d.step(dets(IN), t=0.2)
        self.assertEqual([c.onset_s for c in d.candidates], [50.0, 0.0])
        self.assertEqual(d.rules.stats()["timeline_resets"], 1)

    def test_missing_tracks_warn_once_and_id_free_still_works(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"},
                                                        {"id": "l", "type": "loitering", "zone": "gate"}]})
        d = Driver(rules)
        with self.assertLogs("qsentry.rules.engine", level="WARNING") as logs:
            for _ in range(3):
                d.step(dets(IN), None)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual([c.rule_id for c in d.candidates], ["i"])

    def test_frame_size_change_keeps_normalized_zones(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]})
        d = Driver(rules, size=(1920, 1080))
        d.step(dets(foot_box(0.25 * 1920, 0.7 * 1080)))
        d.size = (np.int64(1280), np.int32(720))  # numpy integers are fine too
        d.step(dets(foot_box(0.25 * 1280, 0.7 * 720)))
        self.assertEqual(len(d.candidates), 1)

    def test_malformed_input_does_not_crash(self):
        rules = make_rules({"zones": [GATE], "lines": [{"id": "l", "points": [[0.5, 0.1], [0.5, 0.9]]}],
                            "rules": [{"id": "i", "type": "intrusion", "zone": "gate"},
                                      {"id": "x", "type": "line_crossing", "line": "l"}]})
        d = Driver(rules)
        bad = dets((np.nan, 1.0, 2.0, 3.0), IN, (1e9, 1e9, 2e9, 2e9), cls=[PERSON, 99, PERSON])
        with self.assertLogs("qsentry.rules.engine", level="WARNING") as logs:
            d.step(bad, EMPTY)
            out = rules.update(seq=1, pts=0, t_s=float("nan"), wall_s=0.0, src_w=1000, src_h=1000, detections=bad,
                               tracks=EMPTY, observed=True)
            self.assertEqual(out.candidates, ())
            d.size = (0, 0)
            d.step(bad, EMPTY)
            d.step(bad, EMPTY)
        self.assertEqual(len(logs.records), 2)  # one warning per kind of problem
        self.assertEqual(d.candidates, [])

    def test_disabled_rules_are_not_evaluated(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate",
                                                         "enabled": False}]})
        out = Driver(rules).step(dets(IN))
        self.assertEqual(out.states, ())


def walkers(seed: int, n: int, samples: int):
    """A deterministic crowd of walkers bouncing in the frame, as Detections per sample."""
    rng = np.random.default_rng(seed)
    pos = np.column_stack([rng.uniform(100, 900, n), rng.uniform(450, 980, n)])
    vel = rng.uniform(-90, 90, (n, 2)) * np.array([1.0, 0.3])
    frames = []
    for _ in range(samples):
        pos += vel * 0.2
        bad = (pos < [60, 430]) | (pos > [940, 990])
        vel[bad] *= -1
        pos = np.clip(pos, [60, 430], [940, 990])
        j = rng.standard_normal((n, 2)) * 3.0
        boxes = [foot_box(x + jx, y + jy) for (x, y), (jx, jy) in zip(pos.tolist(), j.tolist())]
        keep = rng.random(n) > 0.1  # 10% missed detections
        frames.append(dets(*[b for b, k in zip(boxes, keep) if k]))
    return frames


class DeterminismTests(unittest.TestCase):
    RAW = {"zones": [GATE, {"id": "east", "polygon": [[0.55, 0.45], [0.95, 0.45], [0.95, 0.99], [0.75, 0.7],
                                                       [0.55, 0.99]]}],
           "lines": [{"id": "mid", "points": [[0.48, 0.4], [0.5, 0.7], [0.52, 1.0]]}],
           "rules": [{"id": "i", "type": "intrusion", "zone": "gate", "trigger": "both"},
                     {"id": "l", "type": "loitering", "zone": "east", "dwell_s": 3.0, "occupancy": True,
                      "stitch": True},
                     {"id": "x", "type": "line_crossing", "line": "mid"}]}

    def run_once(self, frames):
        rules = make_rules(self.RAW)
        tracker = ChannelTracker(TrackerConfig())
        out = []
        for k, det in enumerate(frames):
            t = round(k * 0.2, 6)
            if k % 17 == 5:  # a dropped sample now and then
                out.append(rules.update(seq=k, pts=k * 18000, t_s=t, wall_s=t, src_w=1000, src_h=1000,
                                        detections=None, tracks=None, observed=False))
                continue
            rep = tracker.update(det, t, k * 18000)
            out.append(rules.update(seq=k, pts=k * 18000, t_s=t, wall_s=t, src_w=1000, src_h=1000, detections=det,
                                    tracks=rep, observed=True))
        return out

    def test_identical_inputs_identical_outputs(self):
        frames = walkers(5, 12, 300)
        a = self.run_once(frames)
        b = self.run_once(frames)
        self.assertEqual(a, b)
        self.assertEqual(repr(a), repr(b))
        kinds = {(c.rule_id, c.trigger) for o in a for c in o.candidates}
        self.assertTrue({("i", Trigger.ID_FREE), ("i", Trigger.TRACK), ("x", Trigger.TRACK)} <= kinds, kinds)
        self.assertTrue(any(c.rule_id == "l" for o in a for c in o.candidates))


if __name__ == "__main__":
    unittest.main()
