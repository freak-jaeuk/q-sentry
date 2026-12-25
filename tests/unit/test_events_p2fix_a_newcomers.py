"""New people in an open incident (MUST-05 AC2 '병합 창 안에 다른 사람이 새로 들어오면(트랙·위치가 겹치지
않음) incident의 인원 수를 갱신'), fix round P2 (P2R-05, P2R-06).

P2R-05: the default ID-free intrusion trigger fires once per occupancy episode, so a second person
entering an occupied zone brought no candidate and was never counted. The incident layer now
counts an observed track of the rule state that belongs to no subject and matches none (an
``update`` line with ``via: "state"``), and every ``update``/``new_person`` line carries the
newcomers' boxes, ``type`` and ``evidence_t``, which the evaluation reads as merge evidence.

P2R-06: same-person rule (b) (box within size x (0.5 + age) of a subject box) merged a track that
the tracker observes next to another observed track of the subject, so two people side by side
counted as one. Rule (b) now skips such a subject unless the boxes overlap heavily (a duplicate
track of one person)."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import RuleOutput, RuleState, Trigger
from qsentry.common.types import Detections
from qsentry.events import EventLog, EventProcessor, EventsConfig, make_context
from qsentry.events.records import iso_ms
from qsentry.rules import ChannelRules, parse_channel_rules, parse_schedules
from qsentry.track import ChannelTracker, TrackerConfig
from tests.unit.test_events import FAR_RIGHT, LEFT, ORIGIN_NS, make_candidate, shifted

IDFREE = dict(trigger=Trigger.ID_FREE, subject="zone")
UPDATE_CORE = ["kind", "event_id", "ch", "t", "count", "dup_count", "track_ids"]
NEW_PERSON_KEYS = UPDATE_CORE + ["seq", "cause", "new_persons", "zone_count", "zone", "rule", "type", "boxes",
                                 "new_track_ids", "evidence_t", "via"]


def kinds(rows):
    return [(r["kind"], r.get("notify") or r.get("cause") or r.get("reason") or r.get("state")) for r in rows]


class Feeder:
    """Samples of channel cam1 at 5 fps for rule r1 (zone z1). Each sample carries the rule state
    (``ids``; its count is ``len(ids)`` unless given), the tracker's view in the context (``boxes``:
    track_boxes, ``seen``: track_observed) and optionally the sample's capture time
    (``RuleOutput.t_capture_ns``/``capture_source``)."""

    def __init__(self, tmp, *, live=False, **cfg):
        self.dir = Path(tmp)
        self.log = EventLog(self.dir, live, flush_interval_s=3600.0)
        self.proc = EventProcessor(["cam1"], EventsConfig(**cfg), self.log, None, live=live,
                                   now_ns=lambda: 1_795_700_000_000_000_000)
        self.seq, self.t = 0, 0.0

    def step(self, *cands, active=None, ids=None, count=None, boxes=None, seen=None, capture_ns=None,
             capture_source=None, observed=True):
        cs = tuple(c if not isinstance(c, dict) else make_candidate("cam1", 0, self.seq, self.t, **c) for c in cands)
        if active is None:
            active = bool(cs)
        if ids is None:
            ids = tuple(i for c in cs for i in c.track_ids) if active else ()
        state = RuleState("r1", active, True, len(ids) if count is None else count, tuple(ids))
        out = RuleOutput("cam1", 0, self.seq, self.t, self.t, observed, False, cs, (state,), capture_ns,
                         capture_source)
        ctx = {"model_id": "m@1", "model_sha256": "a" * 64, "precision": "f32", "config_sha256": "b" * 64,
               "wall_of": lambda ns: ns + ORIGIN_NS, "track_boxes": boxes, "track_observed": seen}
        self.proc.process(out, ctx)
        self.seq += 1
        self.t = round(self.t + 0.2, 6)
        return out

    def run(self, n, **kw):
        for _ in range(n):
            self.step(**kw)

    def events(self, kind=None):
        self.log.flush()
        rows = [json.loads(x) for x in (self.dir / "events.jsonl").read_text().splitlines()]
        return [r for r in rows if kind is None or r["kind"] == kind]

    def candidates(self):
        self.log.flush()
        return [json.loads(x) for x in (self.dir / "candidates.jsonl").read_text().splitlines()]


class Case(unittest.TestCase):
    def feeder(self, d, **kw) -> Feeder:
        f = Feeder(d, **kw)
        self.addCleanup(f.log.close)
        return f

    def a_alone(self, f, n=4, **cand):
        """t=0: the ID-free trigger fires for A (track 1, LEFT) and alarms; A stays alone in the zone
        for ``n`` samples."""
        f.step(dict(IDFREE, tid=1, box=LEFT, **cand), boxes={1: LEFT}, seen={1})
        f.run(n, active=True, ids=(1,), boxes={1: LEFT}, seen={1})


class StateNewcomerTests(Case):
    """P2R-05 (C001): a newcomer that only the rule state lists (no candidate of its own)."""

    def test_observed_track_of_the_rule_state_is_a_new_person(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d)
            self.a_alone(f)
            both = dict(active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
            f.step(**both)  # t=1.0, seq 5: B (track 2) is in the zone; the ID-free rule does not fire again
            f.run(4, **both)
            f.run(26, active=False, boxes={}, seen=set())  # both leave: released
            ev, ca = f.events(), f.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("end", "released")])
        alarm, update, end = ev
        self.assertEqual(update, {
            "kind": "update", "event_id": alarm["event_id"], "ch": "cam1", "t": 1.0, "count": 2, "dup_count": 0,
            "track_ids": [1, 2], "seq": 5, "cause": "new_person", "new_persons": 1, "zone_count": 2, "zone": "z1",
            "rule": "r1", "type": "intrusion", "boxes": [list(FAR_RIGHT)], "new_track_ids": [2], "evidence_t": 1.0,
            "via": "state"})
        self.assertEqual((end["count"], end["track_ids"], end["dup_count"]), (2, [1, 2], 0))
        self.assertEqual(len(ca), 1)  # no candidate line for B: via 'state'
        s = f.proc.stats(0)
        self.assertEqual((s["updates"], s["candidates"], s["alarms"]), (1, 1, 1))

    def test_renotify_from_the_rule_state_carries_the_newcomers_box_and_its_samples_capture_time(self):
        capture = 1_000_000_000 + 400_000_000  # the sample was received 0.4 s after its PTS mapping
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            self.a_alone(f)
            f.step(active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2}, capture_ns=capture,
                   capture_source="pts")
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])
        re = ev[2]
        self.assertEqual((re["cause"], re["candidate_id"], re["t"], re["seq"]), ("new_person", None, 1.0, 5))
        self.assertEqual((re["boxes"], re["track_ids"], re["evidence_t"], re["evidence_seq"]),
                         ([list(FAR_RIGHT)], [2], 1.0, 5))
        self.assertEqual((re["persons"], re["count"], re["onset_t"], re["dup_count"]), (2, 2, 0.0, 0))
        self.assertEqual((re["dwell_s"], re["classes"], re["subject"]), (None, [], None))  # unknown for a state track
        self.assertEqual((re["frame_capture_at"], re["capture_clock"]), (iso_ms(capture + ORIGIN_NS), "pts"))
        self.assertEqual((re["type"], re["zone"], re["rule"], re["trigger"]), ("intrusion", "z1", "r1", "id_free"))

    def test_an_observed_newcomer_without_a_track_box_is_not_counted(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            self.a_alone(f)
            f.run(5, active=True, ids=(1, 2), boxes={1: LEFT}, seen={1, 2})
            self.assertEqual(kinds(f.events()), [("alarm", "first")])

    def test_a_track_the_tracker_does_not_observe_is_not_a_newcomer(self):
        # tentative or lost: listed by the rule, in track_boxes, but not observed in this sample
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            self.a_alone(f)
            f.run(5, active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1})
            self.assertEqual(kinds(f.events()), [("alarm", "first")])
            f.step(active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})  # now observed: counted
            self.assertEqual(kinds(f.events()), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])

    def test_without_the_tracker_view_the_rule_state_brings_nobody(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            f.step(dict(IDFREE, tid=1, box=LEFT))
            f.run(5, active=True, ids=(1, 2))
            f.run(5, active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT})  # boxes, but no track_observed
            self.assertEqual(kinds(f.events()), [("alarm", "first")])

    def test_a_track_rule_state_brings_nobody_without_a_candidate(self):
        # Track-based firings bring one candidate per person: a track the rule state lists without
        # one did not satisfy the rule (a heading condition), so it is no new person.
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            f.step(dict(tid=1, box=LEFT), boxes={1: LEFT}, seen={1})  # trigger track
            f.run(5, active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
            self.assertEqual(kinds(f.events()), [("alarm", "first")])
            f.step(dict(IDFREE, tid=1, box=LEFT), ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
            # 'both': an ID-free firing of the same rule joins; from now on the rule state counts
            self.assertEqual(kinds(f.events()), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])

    def test_two_newcomers_in_one_sample_make_one_update_line(self):
        third = shifted(FAR_RIGHT, -300.0)
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d)
            self.a_alone(f)
            f.step(active=True, ids=(1, 2, 3), boxes={1: LEFT, 2: FAR_RIGHT, 3: third}, seen={1, 2, 3})
            update = f.events("update")
        self.assertEqual(len(update), 1)
        self.assertEqual((update[0]["new_persons"], update[0]["count"], update[0]["new_track_ids"],
                          update[0]["boxes"], update[0]["zone_count"]),
                         (2, 3, [2, 3], [list(FAR_RIGHT), list(third)], 3))

    def test_the_new_id_of_a_lost_subject_at_its_place_is_an_id_switch(self):
        # A's track 1 is lost (not observed); track 7 appears where A was: the same person (rule (b))
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            self.a_alone(f)
            near = shifted(LEFT, 15.0)
            f.run(5, active=True, ids=(1, 7), boxes={1: LEFT, 7: near}, seen={7})
            f.run(5, active=True, ids=(7,), boxes={7: near}, seen={7})
            self.assertEqual(kinds(f.events()), [("alarm", "first")])
            f.run(26, active=False, boxes={}, seen=set())
            end = f.events("end")[0]
        self.assertEqual((end["count"], end["track_ids"]), (1, [1, 7]))

    def test_a_pending_incident_counts_state_newcomers_in_its_confirmed_alarm(self):
        # B is in the zone from 0.6 s while the incident is pending: the sample that confirms it
        # counts B before the alarm, so the alarm reports both; one update line (via 'state') then
        # carries B as merge evidence (fix round 2, G01), and no renotify follows.
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, confirm_s=1.0, renotify_new_person=True)
            self.a_alone(f, n=2)  # pending
            both = dict(active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
            f.run(2, **both)  # 0.6, 0.8: still pending: no line
            self.assertEqual(f.events(), [])
            f.run(8, **both)  # 1.0: confirmed with B; then both stay
            f.run(26, active=False, boxes={}, seen=set())
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("end", "released")])
        alarm, update, end = ev
        self.assertEqual((alarm["cause"], alarm["t"], alarm["persons"], alarm["count"], alarm["track_ids"]),
                         ("confirmed", 1.0, 2, 2, [1, 2]))
        self.assertEqual((update["t"], update["via"], update["new_track_ids"], update["boxes"], update["count"]),
                         (1.0, "state", [2], [list(FAR_RIGHT)], 2))
        self.assertEqual((end["count"], end["track_ids"]), (2, [1, 2]))
        self.assertEqual((f.proc.stats(0)["updates"], f.proc.stats(0)["alarms_renotify"]), (1, 0))

    def test_a_person_seen_only_while_pending_is_not_counted(self):
        # K07: the rule state brings newcomers into a non-pending incident only. B is in the zone at
        # 0.4-0.6 s while the incident is pending, and gone when it confirms at 1.0 s.
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, confirm_s=1.0)
            self.a_alone(f, n=1)  # 0.0, 0.2
            f.run(2, active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})  # 0.4, 0.6
            f.run(4, active=True, ids=(1,), boxes={1: LEFT}, seen={1})  # 0.8-1.4: confirmed at 1.0
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual((ev[0]["cause"], ev[0]["persons"], ev[0]["track_ids"]), ("confirmed", 1, [1]))

    def test_a_newcomer_after_the_confirmation_is_an_update(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, confirm_s=1.0)
            self.a_alone(f, n=6)  # pending, confirmed at 1.0 with A alone
            f.run(2, active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})  # 1.4: B
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person")])
        self.assertEqual((ev[0]["cause"], ev[0]["persons"]), ("confirmed", 1))
        self.assertEqual((ev[1]["via"], ev[1]["count"], ev[1]["t"]), ("state", 2, 1.4))

    def test_a_silent_incident_writes_no_state_update(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, max_alarms_per_hour=1, merge_window_s=0.0, release_s=0.0)
            f.step(dict(tid=9, box=LEFT))  # alarm 1 of 1
            f.step(active=False)  # released
            f.step(dict(IDFREE, tid=1, box=LEFT), boxes={1: LEFT}, seen={1})  # capped: silent incident
            f.run(3, active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), ("channel", "noisy")])
        self.assertEqual(f.proc.stats(0)["updates"], 0)


class UpdateLineTests(Case):
    """K07: every update/new_person line carries type, boxes, new_track_ids, evidence_t and via."""

    def test_line_of_a_candidate_that_brings_a_new_person(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d)
            self.a_alone(f)
            f.step(dict(tid=2, box=FAR_RIGHT, count=2), ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
            ev, ca = f.events(), f.candidates()
        update = ev[1]
        self.assertEqual(list(update), NEW_PERSON_KEYS)
        self.assertEqual({k: update[k] for k in NEW_PERSON_KEYS[7:]}, {
            "seq": 5, "cause": "new_person", "new_persons": 1, "zone_count": 2, "zone": "z1", "rule": "r1",
            "type": "intrusion", "boxes": [list(FAR_RIGHT)], "new_track_ids": [2], "evidence_t": 1.0,
            "via": "candidate"})
        self.assertEqual((ca[1]["reason"], ca[1]["t"]), ("merged", 1.0))  # the candidate is in candidates.jsonl

    def test_evidence_time_of_a_candidate_seen_in_an_older_sample(self):
        # a lost track fires with its last observed box (K02): the update's boxes are at evidence_t
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d)
            self.a_alone(f)
            c = make_candidate("cam1", 0, 5, 1.0, tid=2, box=FAR_RIGHT, count=2)
            c = dataclasses.replace(c, evidence_t_s=0.6, evidence_pts=54000, evidence_seq=3)
            f.step(c, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1})
            update = f.events("update")[0]
        self.assertEqual((update["t"], update["evidence_t"], update["boxes"], update["via"]),
                         (1.0, 0.6, [list(FAR_RIGHT)], "candidate"))

    def test_a_box_only_newcomer_has_no_track_ids(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d)
            f.step(dict(tid=None, box=LEFT, trigger=Trigger.ID_FREE, subject="zone"))
            f.step(dict(tid=None, boxes=(LEFT, FAR_RIGHT), trigger=Trigger.ID_FREE, subject="zone"), ids=())
            update = f.events("update")[0]
        self.assertEqual((update["new_persons"], update["new_track_ids"], update["boxes"], update["zone_count"]),
                         (1, [], [list(FAR_RIGHT)], 2))

    def test_reopened_lines_keep_their_keys(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d)
            f.step(dict(tid=1, box=LEFT))
            f.run(26, active=False)  # released at 5.2, cooldown to 30.0
            f.step(dict(tid=1, box=LEFT))  # reopened
            update = f.events("update")[0]
        self.assertEqual(update["cause"], "reopened")
        self.assertEqual(list(update), UPDATE_CORE + ["seq", "cause", "new_persons", "zone_count", "zone", "rule"])


class SameSampleTracksTests(Case):
    """P2R-06 (C002): rule (b) and two tracks the tracker observes in the same sample."""

    def run_b(self, d, dx):
        b = shifted(LEFT, dx)
        f = self.feeder(d, renotify_new_person=True)
        self.a_alone(f, n=5)
        f.step(dict(tid=2, box=b), ids=(1, 2), boxes={1: LEFT, 2: b}, seen={1, 2})  # t=1.2: B next to A
        f.run(5, active=True, ids=(1, 2), boxes={1: LEFT, 2: b}, seen={1, 2})
        return f.events()

    def test_two_observed_tracks_with_disjoint_boxes_are_two_people(self):
        for dx in (30.0, 70.0, 76.0, 100.0):  # LEFT is 60 x 150 px: IoU 0.33 at dx 30, disjoint from dx 60
            with self.subTest(dx=dx), tempfile.TemporaryDirectory() as d:
                ev = self.run_b(d, dx)
                self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])
                self.assertEqual((ev[1]["count"], ev[1]["via"]), (2, "candidate"))

    def test_a_duplicate_track_of_the_same_person_still_merges(self):
        for dx in (6.0, 15.0):  # IoU 0.82 and 0.6: a second track on one person
            with self.subTest(dx=dx), tempfile.TemporaryDirectory() as d:
                self.assertEqual(kinds(self.run_b(d, dx)), [("alarm", "first")])

    def test_a_newcomer_next_to_a_lost_subject_is_still_an_id_switch(self):
        # the guard needs the subject's own track observed: an id switch by position keeps merging
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            self.a_alone(f, n=5)
            b = shifted(LEFT, 70.0)
            f.step(dict(tid=2, box=b), ids=(2,), boxes={1: LEFT, 2: b}, seen={2})
            self.assertEqual(kinds(f.events()), [("alarm", "first")])

    def test_an_overlap_of_exactly_the_threshold_is_a_duplicate(self):
        # dx 20 on a 60 px wide box: intersection 40 x 150, union 80 x 150, IoU exactly 0.5
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(kinds(self.run_b(d, 20.0)), [("alarm", "first")])

    def test_the_guard_compares_with_the_subjects_track_box_of_this_sample(self):
        # Candidates come before the subjects are refreshed, so A's stored box is the one of the
        # previous sample (LEFT). In this sample A's track has moved on (70 px right) and B's track
        # appears where A was: B overlaps A's old box (IoU 0.6) but not A's box now: two people.
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            self.a_alone(f, n=5)
            a_now, b = shifted(LEFT, 70.0), shifted(LEFT, 15.0)
            f.step(dict(tid=2, box=b), ids=(1, 2), boxes={1: a_now, 2: b}, seen={1, 2})
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])
        self.assertEqual((ev[1]["count"], ev[1]["via"], ev[1]["new_track_ids"]), (2, "candidate", [2]))

    def test_a_lost_track_next_to_an_observed_subject_is_matched_by_position(self):
        # B's track is lost (not observed) and fires with its last box 30 px from A (IoU 0.33): the
        # guard is only for two observed tracks, so (b) merges by position as before.
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            self.a_alone(f, n=5)
            b = shifted(LEFT, 30.0)
            f.step(dict(tid=2, box=b), ids=(1, 2), boxes={1: LEFT, 2: b}, seen={1})
            self.assertEqual(kinds(f.events()), [("alarm", "first")])


def _dets(*boxes):
    return Detections(np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), 0.9, np.float32),
                      np.zeros(len(boxes), np.int16))


class _Result:
    model_id, model_sha256, precision, config_sha256 = "m@1", "a" * 64, "f32", "b" * 64

    def __init__(self, track):
        self.track = track


class _Clock:
    def wall_ns(self, ns):
        return int(ns) + ORIGIN_NS


def run_real(trigger, b_x, *, renotify=False, n=40):
    """The real tracker, rules and incidents at 5 fps: A (40 x 120 px, foot at y 600) from t=0, B the
    same size at x centre ``b_x`` from t=2.0, both in a full-frame zone until the end."""
    with tempfile.TemporaryDirectory() as d:
        raw = {"zones": [{"id": "z", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}],
               "rules": [{"id": "r", "type": "intrusion", "zone": "z", "trigger": trigger}]}
        rules = ChannelRules("cam1", 0, parse_channel_rules(raw, parse_schedules({}), "channels[0]"))
        tracker = ChannelTracker(TrackerConfig())
        log = EventLog(Path(d), False)
        proc = EventProcessor(["cam1"], EventsConfig(renotify_new_person=renotify, snapshot=False, clip=False), log,
                              None, live=False)
        for k in range(n):
            t = round(k * 0.2, 6)
            boxes = [(180.0, 480.0, 220.0, 600.0)]
            if t >= 2.0 - 1e-9:
                boxes.append((b_x - 20.0, 480.0, b_x + 20.0, 600.0))
            det = _dets(*boxes)
            report = tracker.update(det, t, int(round(t * 90000)))
            out = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=1000, src_h=1000,
                               detections=det, tracks=report, observed=True, t_capture_ns=int(round(t * 1e9)))
            proc.process(out, make_context(_Result(report), _Clock()))
        proc.stop()
        log.close()
        ev = [json.loads(x) for x in (Path(d) / "events.jsonl").read_text().splitlines()]
        ca = [json.loads(x) for x in (Path(d) / "candidates.jsonl").read_text().splitlines()]
    return ev, ca, out.states[0]


class RealStackTests(unittest.TestCase):
    """The real ChannelTracker, ChannelRules and EventProcessor (as the emit thread chains them)."""

    def test_id_free_trigger_counts_a_second_person_entering_an_occupied_zone(self):
        ev, ca, state = run_real("id_free", 800.0, renotify=True)
        self.assertEqual(state.count, 2)  # the rule engine sees both people
        self.assertEqual(len(ca), 1)  # one ID-free firing per occupancy episode
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify"),
                                     ("end", "stop")])
        update, renotify, end = ev[1], ev[2], ev[3]
        self.assertEqual((update["via"], update["count"], update["new_persons"]), ("state", 2, 1))
        self.assertTrue(2.0 <= update["t"] <= 3.0, update)
        self.assertEqual(update["evidence_t"], update["t"])
        (bx1, by1, bx2, by2), = update["boxes"]
        self.assertTrue(abs((bx1 + bx2) / 2 - 800.0) < 10 and abs(by2 - 600.0) < 10, update["boxes"])
        self.assertEqual(update["new_track_ids"], [t for t in end["track_ids"] if t not in ev[0]["track_ids"]])
        self.assertEqual((renotify["boxes"], renotify["evidence_t"], renotify["candidate_id"]),
                         (update["boxes"], update["t"], None))
        self.assertEqual(end["count"], 2)

    def test_a_person_the_heading_condition_rejects_is_not_counted(self):
        # trigger track with a heading (0 deg: walking right): A walks right and fires; B walks left
        # through the zone. The rule state lists B (it is inside) but the rule never fires for B.
        raw = {"zones": [{"id": "z", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}],
               "rules": [{"id": "r", "type": "intrusion", "zone": "z", "trigger": "track",
                          "heading": {"deg": 0, "tol_deg": 45, "min_speed": 0.2}}]}
        rules = ChannelRules("cam1", 0, parse_channel_rules(raw, parse_schedules({}), "channels[0]"))
        tracker = ChannelTracker(TrackerConfig())
        listed = set()
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(Path(d), False)
            proc = EventProcessor(["cam1"], EventsConfig(renotify_new_person=True, snapshot=False, clip=False), log,
                                  None, live=False)
            for k in range(40):
                t = round(k * 0.2, 6)
                boxes = [(100.0 + 30 * k, 480.0, 140.0 + 30 * k, 600.0)]
                if k >= 10:
                    boxes.append((900.0 - 30 * (k - 10), 480.0, 940.0 - 30 * (k - 10), 600.0))
                det = _dets(*boxes)
                report = tracker.update(det, t, int(round(t * 90000)))
                out = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=2000, src_h=1000,
                                   detections=det, tracks=report, observed=True, t_capture_ns=int(round(t * 1e9)))
                listed.update(out.states[0].track_ids)
                proc.process(out, make_context(_Result(report), _Clock()))
            proc.stop()
            log.close()
            ev = [json.loads(x) for x in (Path(d) / "events.jsonl").read_text().splitlines()]
            ca = [json.loads(x) for x in (Path(d) / "candidates.jsonl").read_text().splitlines()]
        # Since P2R-27 (rules) the rule state lists only stays that meet the heading, so B is not even
        # listed; the guard for a state that does list such a track (an ID-free incident only, K07) is
        # pinned by StateNewcomerTests.test_a_track_rule_state_brings_nobody_without_a_candidate.
        self.assertEqual(len(listed), 1)
        self.assertEqual([c["track_ids"] for c in ca], [[min(listed)]])
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "stop")])
        self.assertEqual(ev[-1]["count"], 1)

    def test_track_trigger_counts_two_people_side_by_side(self):
        ev, _, _ = run_real("track", 260.0, renotify=True)  # boxes 180-220 and 240-280: 20 px apart
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify"),
                                     ("end", "stop")])
        self.assertEqual((ev[1]["via"], ev[-1]["count"]), ("candidate", 2))


def grid(first_id, n, *, start=0, w=40.0, h=100.0, step_x=200.0, step_y=300.0, cols=10):
    """``n`` track boxes on a grid of cells ``start``, ``start + 1``, ...: far apart (no rule (b))."""
    return {first_id + k: (step_x * ((start + k) % cols), step_y * ((start + k) // cols),
                           step_x * ((start + k) % cols) + w, step_y * ((start + k) // cols) + h) for k in range(n)}


def run_crowd(n, *, newcomer_t=None, renotify=False, samples=40):
    """The real tracker, rules and incidents at 5 fps, ID-free intrusion in a full-frame zone: ``n``
    people (40 x 120 px, 100 px apart) stand still from t=0; one more enters at ``newcomer_t``."""
    raw = {"zones": [{"id": "z", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}],
           "rules": [{"id": "r", "type": "intrusion", "zone": "z", "trigger": "id_free"}]}
    rules = ChannelRules("cam1", 0, parse_channel_rules(raw, parse_schedules({}), "channels[0]"))
    tracker = ChannelTracker(TrackerConfig())
    cell = [(50.0 + 100 * (k % 18), 150.0 + 200 * (k // 18)) for k in range(n + 2)]
    with tempfile.TemporaryDirectory() as d:
        log = EventLog(Path(d), False)
        proc = EventProcessor(["cam1"], EventsConfig(renotify_new_person=renotify, snapshot=False, clip=False), log,
                              None, live=False)
        for k in range(samples):
            t = round(k * 0.2, 6)
            people = list(range(n)) + ([n + 1] if newcomer_t is not None and t >= newcomer_t - 1e-9 else [])
            det = _dets(*[(cell[p][0], cell[p][1], cell[p][0] + 40.0, cell[p][1] + 120.0) for p in people])
            report = tracker.update(det, t, int(round(t * 90000)))
            out = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=2000, src_h=2000,
                               detections=det, tracks=report, observed=True, t_capture_ns=int(round(t * 1e9)))
            proc.process(out, make_context(_Result(report), _Clock()))
        proc.stop()
        log.close()
        ev = [json.loads(x) for x in (Path(d) / "events.jsonl").read_text().splitlines()]
    return ev, out.states[0]


class CrowdTests(Case):
    """More people in one incident than the 64 subjects it keeps for matching: a person counted once
    is never counted again by its track id (review R1-1 of P2R-05: the pruned subjects' tracks came
    back as new people in every sample)."""

    def test_a_crowd_in_an_id_free_zone_is_counted_once(self):
        for n, newcomer_t, renotify in ((70, None, False), (70, 2.0, False), (70, 2.0, True), (100, 2.0, False)):
            with self.subTest(n=n, newcomer_t=newcomer_t, renotify=renotify):
                ev, state = run_crowd(n, newcomer_t=newcomer_t, renotify=renotify)
                total = n + (newcomer_t is not None)
                self.assertEqual(state.count, total)  # the rule engine sees everybody
                expected = [("alarm", "first")]
                if newcomer_t is not None:
                    expected.append(("update", "new_person"))
                    if renotify:
                        expected.append(("alarm", "renotify"))
                self.assertEqual(kinds(ev), expected + [("end", "stop")])
                self.assertEqual(ev[-1]["count"], total)
                if newcomer_t is not None:
                    update = ev[1]
                    self.assertEqual((update["via"], update["new_persons"], update["count"]), ("state", 1, total))
                    self.assertTrue(newcomer_t <= update["t"] <= newcomer_t + 1.0, update)
                    (x1, y1, x2, y2), = update["boxes"]
                    self.assertLess(abs((x1 + x2) / 2 - (70.0 + 100 * ((n + 1) % 18))), 10.0, update["boxes"])

    def test_a_track_of_a_subject_dropped_from_matching_is_no_new_person(self):
        # Trigger track: 70 people fire in one sample; the incident keeps 64 subjects for matching and
        # drops tracks 1-6. Track 1 fires again later (for example a line crossed back): the same person.
        people = grid(1, 70)
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d)
            ids = tuple(people)
            f.step(*[dict(tid=i, box=people[i], count=70) for i in ids], ids=ids, boxes=people, seen=set(ids))
            first = f.events()
            f.step(dict(tid=1, box=people[1], count=70), ids=ids, boxes=people, seen=set(ids))
            f.step(dict(tid=3, box=people[3], count=70), ids=ids, boxes=people, seen=set(ids))
            f.run(5, active=True, ids=ids, boxes=people, seen=set(ids))
            ev = f.events()
            ca = f.candidates()
        self.assertEqual(kinds(first), [("alarm", "first")] + [("update", "new_person")] * 69)
        self.assertEqual(ev, first)  # nothing after the re-firings
        self.assertEqual([(c["track_ids"], c["reason"]) for c in ca[-2:]], [([1], "merged"), ([3], "merged")])
        self.assertEqual(f.proc.stats(0)["updates"], 69)

    def test_dropped_ids_still_identify_a_candidate_without_the_tracker_view(self):
        # No tracker view: a candidate with several ids pairs none of them with its boxes (K07 'loose'
        # ids). Its ids are tracks 1 and 2, dropped from matching: the boxes are those people.
        people = grid(1, 70)
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d)
            ids = tuple(people)
            f.step(*[dict(tid=i, box=people[i], count=70) for i in ids], ids=ids)
            f.step(dict(tid=None, ids=(1, 2), boxes=(people[1], people[2]), count=70), ids=ids)
            f.run(26, active=False)
            end = f.events("end")
        self.assertEqual([e["count"] for e in end], [70])
        self.assertEqual(f.proc.stats(0)["updates"], 69)

    def test_a_box_only_subject_never_adopts_a_dropped_track(self):
        # ID-free, t=0: 70 people with tracks and one more without a track id yet (box only), 45 px
        # below person 1. The incident keeps 64 subjects and drops tracks 1-7; person 1 is still
        # there. The box-only person must not take track 1 (another person, counted already): it
        # takes its own track 71 when that appears at t=0.2. Person 72 enters at t=0.4: counted.
        people = grid(1, 70)
        b71 = (0.0, 45.0, 40.0, 145.0)  # person 1 is (0, 0, 40, 100): centres 45 px apart, IoU 0.38
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d)
            ids = tuple(people)
            f.step(dict(IDFREE, tid=None, ids=ids, boxes=[people[i] for i in ids] + [b71], count=71), ids=ids,
                   boxes=people, seen=set(ids))
            with71 = {**people, 71: b71}
            f.step(active=True, ids=tuple(with71), boxes=with71, seen=set(with71))
            with72 = {**with71, **grid(72, 1, start=75)}
            f.run(3, active=True, ids=tuple(with72), boxes=with72, seen=set(with72))
            f.run(26, active=False, boxes={}, seen=set())
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("end", "released")])
        self.assertEqual((ev[0]["persons"], ev[1]["new_track_ids"], ev[1]["t"], ev[1]["count"], ev[2]["count"]),
                         (71, [72], 0.4, 72, 72))

    def test_tracks_still_present_stay_known_while_thousands_pass(self):
        # ID-free: 70 people stay from t=0; 100 others pass in every sample (each seen once, new ids,
        # far apart; switch_window_s 0.1 s so that nobody is an ID switch of the last sample's). The
        # incident's memory of dropped track ids is bounded, and the 70 who stay are never forgotten.
        stay = grid(1, 70)
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, switch_window_s=0.1)
            ids = tuple(stay)
            f.step(dict(IDFREE, tid=None, ids=ids, boxes=[stay[i] for i in ids]), ids=ids, boxes=stay, seen=set(ids))
            for k in range(50):
                passing = grid(1000 + 100 * k, 100, start=70)
                boxes = {**stay, **passing}
                f.step(active=True, ids=tuple(boxes), boxes=boxes, seen=set(boxes))
            inc = next(iter(f.proc._channels[0].incidents.values()))
            dropped = len(inc.dropped_ids)
            f.proc.stop()
            ev = f.events()
        updates = [e for e in ev if e["kind"] == "update"]
        self.assertEqual(len(updates), 50)
        self.assertTrue(all(e["new_persons"] == 100 and min(e["new_track_ids"]) >= 1000 for e in updates))
        self.assertEqual([e["count"] for e in ev if e["kind"] == "end"], [70 + 50 * 100])
        self.assertEqual(dropped, EventProcessor._MAX_DROPPED_IDS)


class RandomStreamTests(unittest.TestCase):
    """Random streams (fixed seeds) with the tracker's view in every context: the rule-state path
    never fails, every new_person line has the K07 shape, and video-clock files are reproducible."""

    @staticmethod
    def stream(seed, n=600):
        import random

        from tests.unit.test_events_adversarial import _random_stream

        rng = random.Random(seed + 1000)
        out = []
        for o in _random_stream(seed, n):
            boxes = {}
            for tid in rng.sample(range(1, 15), rng.randrange(0, 6)):
                x, y = rng.uniform(0, 1200), rng.uniform(0, 600)
                boxes[tid] = (x, y, x + rng.uniform(20, 120), y + rng.uniform(40, 200))
            seen = frozenset(t for t in boxes if rng.random() < 0.7) | frozenset(rng.sample(range(1, 15), 1))
            out.append((o, boxes, seen))
        return out

    def run_stream(self, d, items, cfg):
        log = EventLog(d, False, flush_interval_s=3600.0)
        proc = EventProcessor(["c0", "c1"], EventsConfig(**cfg), log, None, live=False)
        for o, boxes, seen in items:
            proc.process(o, {"wall_of": lambda ns: ns + ORIGIN_NS, "track_boxes": boxes, "track_observed": seen})
        proc.stop()
        log.close()
        return proc, (Path(d) / "events.jsonl").read_bytes(), (Path(d) / "candidates.jsonl").read_bytes()

    def test_random_streams_with_the_tracker_view(self):
        via_state = 0
        for seed in range(4):
            items = self.stream(seed)
            for cfg in (dict(renotify_new_person=True, snapshot=False, clip=False),
                        dict(renotify_new_person=True, max_alarms_per_hour=4, confirm_s=0.6, snapshot=False,
                             clip=False)):
                with self.subTest(seed=seed, cfg=cfg), tempfile.TemporaryDirectory() as a, \
                        tempfile.TemporaryDirectory() as b:
                    pa, ev_a, ca_a = self.run_stream(a, items, cfg)
                    _, ev_b, ca_b = self.run_stream(b, items, cfg)
                    self.assertEqual((ev_a, ca_a), (ev_b, ca_b))
                    self.assertEqual(pa.errors, 0)
                    rows = [json.loads(x) for x in ev_a.splitlines()]
                    alarmed = set()
                    for e in rows:
                        if e["kind"] == "alarm":
                            alarmed.add(e["event_id"])
                        if e["kind"] != "update" or e["cause"] != "new_person":
                            continue
                        self.assertIn(e["event_id"], alarmed)
                        self.assertEqual(list(e), NEW_PERSON_KEYS, e)
                        self.assertIn(e["via"], ("candidate", "state"))
                        self.assertEqual(e["new_track_ids"], sorted(set(e["new_track_ids"])))
                        self.assertLessEqual(len(e["boxes"]), e["new_persons"])
                        if e["via"] == "state":
                            via_state += 1
                            self.assertEqual((len(e["boxes"]), len(e["new_track_ids"])),
                                             (e["new_persons"], e["new_persons"]), e)
                            self.assertEqual(e["evidence_t"], e["t"])
        self.assertGreater(via_state, 10)  # the streams do exercise the rule-state path


if __name__ == "__main__":
    unittest.main()
