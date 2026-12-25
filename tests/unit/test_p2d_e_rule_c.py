"""Decision P2D-04 (2o): same-person rule (c) bounded by the subject's last OBSERVED box.

Rule (c) (an ID switch of a recently active subject the tracker does not observe now) takes a
newcomer only when its box centre lies within ``size x (0.5 + _SPEED_SIZES_PER_S x (now - t_obs))``
of the subject's last observed box (an observed track box, a candidate's evidence box or a
rule-state newcomer's box), ``t_obs`` the time of that observation. The Kalman-predicted box of a
lost track never sets it. Same-place ID switches still merge. The measured requirement of the
decision check: people who stop or turn while hidden are not double counted more than today (6 of
40 runs of the check's probe) and far newcomers are counted (15 of 15 in its real-stack probe)."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import RuleOutput, RuleState
from qsentry.common.types import Detections
from qsentry.events import EventLog, EventProcessor, EventsConfig, make_context
from qsentry.rules import ChannelRules, parse_channel_rules, parse_schedules
from qsentry.track import ChannelTracker, TrackerConfig
from tests.unit.test_events import LEFT, ORIGIN_NS, Harness, make_candidate, shifted
from tests.unit.test_events_adversarial import Feed, kinds
from tests.unit.test_events_p2fix_a_newcomers import IDFREE


class Case(unittest.TestCase):
    def feed(self, d, **kw) -> Feed:
        f = Feed(d, **kw)
        self.addCleanup(f.log.close)
        return f

    def a_then_lost(self, f, lost_boxes):
        """A (track 1) alarms at 0 and is observed at LEFT until 1.0; the tracker then holds it
        lost (not observed) with the predicted boxes ``lost_boxes`` (one per sample from 1.2)."""
        f.step(dict(tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
        f.run(5, active=True, ids=(1,), boxes={1: LEFT}, seen={1})
        for b in lost_boxes:
            f.step(active=False, boxes={1: b}, seen=set())


class SpatialBoundTests(Case):
    def test_far_newcomer_after_a_lost_track_is_a_new_person(self):
        # the check's C003RuleCSpatialBound: B 600 px (4 box sizes) away, 1 s after A's last observation
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d, renotify_new_person=True)
            self.a_then_lost(f, [LEFT] * 4)
            b = shifted(LEFT, 600.0)
            f.step(dict(tid=2, box=b), ids=(2,), boxes={1: LEFT, 2: b}, seen={2})  # t=2.0
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])
        self.assertEqual((ev[1]["count"], ev[1]["new_track_ids"], ev[2]["persons"]), (2, [2], 2))

    def test_same_place_id_switch_still_merges_although_the_prediction_moved_away(self):
        # A stopped while hidden: the tracker's lost-track prediction runs on to the right, the new
        # id appears where A was last seen (within reach of the observed box, far from the prediction)
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d, renotify_new_person=True)
            self.a_then_lost(f, [shifted(LEFT, 100.0 * k) for k in range(1, 5)])
            b = shifted(LEFT, 30.0)
            f.step(dict(tid=7, box=b), ids=(7,), boxes={1: shifted(LEFT, 500.0), 7: b}, seen={7})
            ev, ca = f.events(), f.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual([c["reason"] for c in ca], [None, "merged"])

    def test_newcomer_beyond_the_observed_box_and_the_prediction_is_a_new_person(self):
        # (a prediction within rule (b)'s reach of B would still merge it: rule (b) is unchanged)
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d, renotify_new_person=True)
            self.a_then_lost(f, [shifted(LEFT, 150.0 * k) for k in range(1, 5)])
            b = shifted(LEFT, 900.0)
            f.step(dict(tid=2, box=b), ids=(2,), boxes={1: shifted(LEFT, 750.0), 2: b}, seen={2})
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])

    def test_reach_grows_with_the_time_since_the_observation(self):
        # 450 px from A's last observed box (150 px boxes): out of reach 1 s later (225 px), within
        # reach 2.6 s later (465 px)
        for t_switch, merged in ((2.0, False), (3.6, True)):
            with self.subTest(t=t_switch), tempfile.TemporaryDirectory() as d:
                f = self.feed(d, renotify_new_person=True)
                n = int(round((t_switch - 1.2) / 0.2))
                self.a_then_lost(f, [LEFT] * n)
                b = shifted(LEFT, 450.0)
                f.step(dict(tid=2, box=b), ids=(2,), boxes={1: LEFT, 2: b}, seen={2})
                ev = f.events()
                want = [("alarm", "first")] + ([] if merged else [("update", "new_person"), ("alarm", "renotify")])
                self.assertEqual(kinds(ev), want)

    def test_rule_state_newcomer_far_from_a_lost_subject_is_counted(self):
        # ID-free incident: B comes only through the rule state (no candidate)
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d, renotify_new_person=True)
            f.step(dict(IDFREE, tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
            f.run(5, active=True, ids=(1,), boxes={1: LEFT}, seen={1})
            f.run(4, active=True, ids=(1,), boxes={1: LEFT}, seen=set())  # A lost, still listed
            b = shifted(LEFT, 600.0)
            f.step(active=True, ids=(2,), boxes={1: LEFT, 2: b}, seen={2})  # t=2.0
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])
        self.assertEqual(ev[1]["via"], "state")

    def test_without_the_tracker_view_the_candidate_box_bounds_rule_c(self):
        # no track_boxes / track_observed: the last observed box is the candidate's
        for dx, merged in ((900.0, False), (100.0, True)):
            with self.subTest(dx=dx), tempfile.TemporaryDirectory() as d:
                f = self.feed(d, renotify_new_person=True)
                f.step(dict(tid=1, box=LEFT))
                f.run(5, active=True, ids=(1,))
                f.run(4, active=False)
                f.step(dict(tid=2, box=shifted(LEFT, dx)), ids=(2,))  # t=2.0
                ev = f.events()
                want = [("alarm", "first")] + ([] if merged else [("update", "new_person"), ("alarm", "renotify")])
                self.assertEqual(kinds(ev), want)

    def test_newcomer_without_a_box_is_never_taken_by_rule_c(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            self.a_then_lost(f, [LEFT] * 4)
            f.step(dict(tid=2, box=None), ids=(2,), boxes={1: LEFT}, seen=set())
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person")])


class ObservationTests(Case):
    """Which observation bounds rule (c) and which subject it takes."""

    def harness(self, d, **kw) -> Harness:
        h = Harness(d, **kw)
        self.addCleanup(h.log.close)
        return h

    def test_a_candidates_observation_time_is_its_evidence_sample(self):
        # Track 1 fires again at 2.0 with lost-track evidence seen at 0.6 (box B1): A was observed at
        # B1 at 0.6, so at 3.0 rule (c) reaches 150 x (0.5 + 2.4) = 435 px from B1, and a newcomer
        # 300 px from B1 is A's ID switch (rule (b) from the box set at 2.0 reaches only 225 px).
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1, box=LEFT))
            h.run(9, active=True, ids=(1,))  # to 1.8
            b1 = shifted(LEFT, 200.0)
            c = dataclasses.replace(make_candidate("cam1", 0, h.seq[0], h.t[0], tid=1, box=b1),
                                    evidence_t_s=0.6, evidence_pts=54000, evidence_seq=3)
            out = RuleOutput("cam1", 0, h.seq[0], h.t[0], h.t[0], True, False, (c,),
                             (RuleState("r1", True, True, 1, (1,)),))
            h.proc.process(out, {"model_id": "m", "model_sha256": "a" * 64, "precision": "f32",
                                 "config_sha256": "b" * 64, "wall_of": lambda ns: ns + ORIGIN_NS})
            h.seq[0], h.t[0] = h.seq[0] + 1, round(h.t[0] + 0.2, 6)  # t=2.0 done
            h.run(4, active=False)  # 2.2 .. 2.8
            h.step(dict(tid=2, box=shifted(b1, 300.0)), ids=(2,))  # t=3.0
            ev, ca = h.events(), h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual([x["reason"] for x in ca], [None, "merged", "merged"])

    def test_a_subject_never_observed_with_a_box_is_never_taken_by_rule_c(self):
        # A's candidates carry its id but no box: A has no observed box, so the ID switch to track 2
        # 0.8 s after A was last active is a new person (contract section O 4)
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1, box=None))
            h.run(5, active=True, ids=(1,))
            h.run(4, active=False)
            h.step(dict(tid=2, box=LEFT), ids=(2,))  # t=2.0
            ev = h.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person")])
        self.assertEqual((ev[1]["count"], ev[1]["new_track_ids"]), (2, [2]))

    def test_rule_c_takes_the_most_recently_active_subject(self):
        # A (track 1) and B (track 2) are both lost and both within reach of the newcomer C (track 3)
        # at 2.0; B was active more recently (1.4 against 1.0), so C is B's ID switch. At 4.2 A is
        # out of the 3 s window and B's id 3 is active: newcomer D (track 4) is a new person. (Had C
        # been taken as A's switch, B would still be within the window at 4.2 and take D.)
        far = shifted(LEFT, 1500.0)  # where the tracker's predictions of lost tracks run off to (no rule (b))
        b0, c0, d0 = shifted(LEFT, 200.0), shifted(LEFT, 100.0), shifted(LEFT, 400.0)
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            f.step(dict(tid=1, box=LEFT), boxes={1: LEFT}, seen={1})  # t=0: A, the first alarm
            f.step(dict(tid=2, box=b0), ids=(1, 2), active=True, boxes={1: LEFT, 2: b0}, seen={1, 2})  # B
            f.run(4, active=True, ids=(1, 2), boxes={1: LEFT, 2: b0}, seen={1, 2})  # to 1.0
            f.run(2, active=True, ids=(2,), boxes={1: far, 2: b0}, seen={2})  # 1.2, 1.4: A lost
            f.run(2, active=False, boxes={1: far, 2: far}, seen=set())  # 1.6, 1.8: B lost too
            f.step(dict(tid=3, box=c0), boxes={1: far, 2: far, 3: c0}, seen={3})  # t=2.0
            f.run(10, active=True, ids=(3,), boxes={1: far, 2: far, 3: c0}, seen={3})  # to 4.0
            f.step(dict(tid=4, box=d0), ids=(3, 4), active=True, boxes={1: far, 2: far, 3: c0, 4: d0},
                   seen={3, 4})  # t=4.2
            ev, ca = f.events(), f.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("update", "new_person")])
        self.assertEqual([(e["t"], e["count"], e["new_track_ids"]) for e in ev[1:]], [(0.2, 2, [2]), (4.2, 3, [4])])
        self.assertEqual([x["reason"] for x in ca], [None, "merged", "merged", "merged"])

    def test_a_rule_state_newcomer_is_observed_when_it_is_counted(self):
        # ID-free incident: B (track 2) comes through the rule state at 1.2 and is lost right after
        # (its prediction runs off). Its box at 1.2 is its observation, so track 3 appearing next to
        # it at 2.0 is B's ID switch (no new person).
        far = shifted(LEFT, 1500.0)
        b0 = shifted(LEFT, 300.0)
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            f.step(dict(IDFREE, tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
            f.run(5, active=True, ids=(1,), boxes={1: LEFT}, seen={1})  # to 1.0
            f.step(active=True, ids=(1, 2), boxes={1: LEFT, 2: b0}, seen={1, 2})  # t=1.2: B counted
            f.run(3, active=True, ids=(1,), boxes={1: LEFT, 2: far}, seen={1})  # 1.4 .. 1.8: B lost
            f.step(active=True, ids=(1, 3), boxes={1: LEFT, 2: far, 3: shifted(b0, 30.0)}, seen={1, 3})  # 2.0
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person")])
        self.assertEqual((ev[1]["t"], ev[1]["new_track_ids"], ev[1]["via"]), (1.2, [2], "state"))

    def test_an_adopted_track_is_observed_when_it_is_adopted(self):
        # An ID-free candidate (box only, at LEFT) at 0; track 5 is confirmed 200 px away at 1.0 and the
        # box-only subject adopts it; track 5 is lost right after. Its box at 1.0 is the subject's last
        # observation, so track 6 150 px further at 1.6 is its ID switch (reach 165 px); from the
        # candidate's box at 0 (350 px away, reach 315 px) it would be a new person.
        far = shifted(LEFT, 1500.0)
        t5, t6 = shifted(LEFT, 200.0), shifted(LEFT, 350.0)
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            f.step(dict(IDFREE, tid=None, box=LEFT), active=True, ids=())
            f.run(4, active=True, ids=())  # to 0.8
            f.step(active=True, ids=(5,), boxes={5: t5}, seen={5})  # t=1.0: adopted
            f.run(2, active=False, boxes={5: far}, seen=set())  # 1.2, 1.4: lost
            f.step(active=True, ids=(6,), boxes={5: far, 6: t6}, seen={6})  # t=1.6
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual(ev[0]["track_ids"], [])


def _dets(*boxes):
    if not boxes:
        return Detections.empty()
    n = len(boxes)
    return Detections(np.array(boxes, np.float32).reshape(-1, 4), np.full(n, 0.9, np.float32), np.zeros(n, np.int16))


class _Res:
    model_id, model_sha256, precision, config_sha256 = "m@1", "a" * 64, "f32", "b" * 64

    def __init__(self, track):
        self.track = track


class _Clock:
    @staticmethod
    def wall_ns(ns):
        return int(ns)


def _run_stack(d, trigger, boxes_at):
    """The real tracker, rule engine (one intrusion rule over the whole frame, 1000 x 1000 px) and
    incident layer (renotify_new_person on) over 40 samples at 5 fps. ``boxes_at(t)`` gives the
    detections of the sample at ``t``. Returns the events.jsonl rows."""
    raw = {"zones": [{"id": "z", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}],
           "rules": [{"id": "r", "type": "intrusion", "zone": "z", "trigger": trigger}]}
    rules = ChannelRules("cam1", 0, parse_channel_rules(raw, parse_schedules({}), "channels[0]"))
    tracker = ChannelTracker(TrackerConfig())
    log = EventLog(Path(d), False)
    proc = EventProcessor(["cam1"], EventsConfig(renotify_new_person=True), log, None, live=False)
    try:
        for k in range(40):
            t = round(k * 0.2, 6)
            det = _dets(*boxes_at(t))
            rep = tracker.update(det, t, int(t * 90000))
            out = rules.update(seq=k, pts=int(t * 90000), t_s=t, wall_s=t, src_w=1000, src_h=1000, detections=det,
                               tracks=rep, observed=True, t_capture_ns=int(t * 1e9))
            proc.process(out, make_context(_Res(rep), _Clock()))
        proc.stop()
    finally:
        log.close()
    return [json.loads(x) for x in (Path(d) / "events.jsonl").read_text().splitlines()]


class MeasuredRequirementTests(unittest.TestCase):
    """The decision check's two probes as tests (real ChannelTracker, rules and EventProcessor)."""

    def test_stop_or_turn_while_hidden_is_not_double_counted_more_than_before(self):
        h, t_hide = 120.0, 1.0  # box height (px); hidden from t_hide for ``occ`` s
        runs, doubles = 0, []
        for motion in ("stop", "turn"):
            for trigger in ("track", "id_free"):
                for v in (0.5, 1.0):  # walking speeds, box heights per second
                    for occ in (0.6, 1.0, 1.4, 1.8, 2.2):
                        def boxes_at(t, motion=motion, v=v, occ=occ):
                            x_hide = 300.0 + v * h * t_hide
                            if t <= t_hide:
                                x = 300.0 + v * h * t
                            elif motion == "stop":
                                x = x_hide
                            else:
                                x = x_hide - v * h * (t - t_hide)
                            visible = not (t_hide < t <= t_hide + occ + 1e-9) and 0.0 <= x and x + 40.0 < 1000.0
                            return [(x, 480.0, x + 40.0, 600.0)] if visible else []

                        with tempfile.TemporaryDirectory() as d:
                            ev = _run_stack(d, trigger, boxes_at)
                        runs += 1
                        if max(e["count"] for e in ev if e["kind"] == "end") >= 2:
                            doubles.append((motion, trigger, v, occ))
        self.assertEqual(runs, 40)
        self.assertLessEqual(len(doubles), 6, doubles)

    def test_far_newcomers_are_counted(self):
        counted, runs = [], 0
        for trigger in ("track", "id_free", "both"):
            for t_b in (1.6, 2.0, 2.6, 3.4, 4.6):
                # A in the zone 0..1.0 s, then gone; B appears at t_b 600 px (5 box heights) away
                def boxes_at(t, t_b=t_b):
                    out = []
                    if t <= 1.0 + 1e-9:
                        out.append((180.0, 480.0, 220.0, 600.0))
                    if t >= t_b - 1e-9:
                        out.append((780.0, 480.0, 820.0, 600.0))
                    return out

                with tempfile.TemporaryDirectory() as d:
                    ev = _run_stack(d, trigger, boxes_at)
                runs += 1
                updates = [e for e in ev if e["kind"] == "update" and e.get("cause") == "new_person"]
                ends = [e["count"] for e in ev if e["kind"] == "end"]
                if updates and ends == [2]:
                    counted.append((trigger, t_b))
        self.assertEqual(runs, 15)
        self.assertEqual(len(counted), 15, counted)


if __name__ == "__main__":
    unittest.main()
