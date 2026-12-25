"""Incident and event layer (qsentry.events.EventProcessor): the incident state machine per channel,
zone and rule (MUST-05 AC2, analysis R-E5), the candidate and event records (SHOULD-08, 7.3, 7.5 (3)),
media requests and results (MUST-06), and reproducibility in video-clock mode (MUST-13 AC2).

All inputs are synthetic RuleOutputs at 5 fps with a fake media service."""

import hashlib
import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import (Candidate, MediaKind, MediaResult, MediaState, RuleOutput, RuleState,
                                        RuleType, Trigger)
from qsentry.events import EventIdFactory, EventLog, EventProcessor, EventsConfig, make_context, uuid8_from

DT = 0.2
ORIGIN_NS = 1_795_651_200_000_000_000  # 2026-11-26T00:00:00Z: wall time of PTS 0 in these tests
LEFT = (100.0, 300.0, 160.0, 450.0)  # a person box (60 x 150 px)
FAR_RIGHT = (1000.0, 300.0, 1060.0, 450.0)
LIVE_NOW_NS = 1_795_700_000_123_456_789

# Core keys of the shared contract (common/event_types.py).
CANDIDATE_KEYS = ["ch", "seq", "t", "rule", "type", "zone", "trigger", "onset_t", "track_ids", "boxes", "count",
                  "dwell_s", "direction", "severity", "ruleset", "suppressed", "reason", "event_id"]
EVENT_KEYS = {
    "alarm": ["kind", "event_id", "notify", "type", "ch", "zone", "rule", "ruleset", "severity", "t", "onset_t", "seq",
              "track_ids", "boxes", "count", "dwell_s", "direction", "trigger", "dup_count", "frame_capture_at",
              "capture_clock"],
    "update": ["kind", "event_id", "ch", "t", "count", "dup_count", "track_ids"],
    "end": ["kind", "event_id", "ch", "t", "reason", "dup_count", "duration_s"],
    "media": ["kind", "event_id", "ch", "media", "state", "path", "sha256", "start_t", "end_t"],
    "channel": ["kind", "ch", "t", "state"],
}


def shifted(box, dx=0.0, dy=0.0):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


class FakeMedia:
    """Accepts requests (or refuses them per kind) and reports results after ``delay`` polls:
    a snapshot completes; a clip reports generating, then complete."""

    def __init__(self, refuse=(), delay=0):
        self.refuse = set(refuse)
        self.delay = delay
        self.requests = []
        self.polls = 0
        self._queue = []

    def request(self, req):
        self.requests.append(req)
        if req.kind in self.refuse:
            return False
        sha = hashlib.sha256(req.request_id.encode()).hexdigest()
        due = self.polls + 1 + self.delay
        if req.kind is MediaKind.SNAPSHOT:
            self._queue.append((due, MediaResult(req.request_id, req.kind, req.channel_idx, req.event_id,
                                                 MediaState.COMPLETE, req.rel_path, 1234, sha, req.t_s, req.t_s)))
        else:
            start, end = round(req.t_s - req.pre_s, 6), round(req.t_s + req.post_s, 6)
            self._queue.append((due, MediaResult(req.request_id, req.kind, req.channel_idx, req.event_id,
                                                 MediaState.GENERATING, req.rel_path, 0, "", start, None)))
            self._queue.append((due + 1, MediaResult(req.request_id, req.kind, req.channel_idx, req.event_id,
                                                     MediaState.COMPLETE, req.rel_path, 99999, sha, start, end)))
        return True

    def poll_results(self):
        self.polls += 1
        ready = [r for due, r in self._queue if due <= self.polls]
        self._queue = [(due, r) for due, r in self._queue if due > self.polls]
        return ready

    def close(self):
        pass


class Harness:
    """Feeds one RuleOutput per call at 5 fps per channel and reads the two files back."""

    def __init__(self, tmp, *, live=False, media=None, channels=("cam1",), ids=None, overrides=None, **cfg):
        self.dir = Path(tmp)
        self.log = EventLog(self.dir, live, flush_interval_s=3600.0)
        self.media = media
        self.proc = EventProcessor(list(channels), EventsConfig(**cfg), self.log, media, live=live, ids=ids,
                                   rule_overrides=overrides, now_ns=lambda: LIVE_NOW_NS)
        self.channels = list(channels)
        self.seq = [0] * len(channels)
        self.t = [0.0] * len(channels)

    def step(self, *cands, active=None, armed=True, observed=True, paused=False, ids=None, count=None, rule="r1",
             states=None, idx=0, dt=DT, t=None, wall=None, track_boxes=None):
        """One sample of channel ``idx``. ``cands`` are dicts of candidate fields (tid, box, ...)."""
        if t is not None:
            self.t[idx] = t
        seq, now = self.seq[idx], self.t[idx]
        cs = tuple(make_candidate(self.channels[idx], idx, seq, now, **c) for c in cands)
        if active is None:
            active = bool(cs)
        if ids is None:
            ids = tuple(i for c in cs if c.rule_id == rule for i in c.track_ids) if active else ()
        if count is None:
            count = len(ids)
        if states is None:
            states = (RuleState(rule, active, armed, count, tuple(ids)),)
        out = RuleOutput(self.channels[idx], idx, seq, now, now if wall is None else wall, observed, paused, cs,
                         states if observed else ())
        ctx = {"model_id": "dfine-n-coco@1.0.0", "model_sha256": "a" * 64, "precision": "f32",
               "config_sha256": "b" * 64, "wall_of": lambda ns: ns + ORIGIN_NS, "track_boxes": track_boxes}
        self.proc.process(out, ctx)
        self.seq[idx] += 1
        self.t[idx] = round(now + dt, 6)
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


def make_candidate(ch, idx, seq, t, tid=1, box=LEFT, *, rule="r1", zone="z1", ids=None, boxes=None, count=None,
                   subject=None, onset=None, dwell=None, trigger=Trigger.TRACK, cls=0, rule_type=RuleType.INTRUSION):
    ids = ((tid,) if tid is not None else ()) if ids is None else tuple(ids)
    boxes = ((box,) if box is not None else ()) if boxes is None else tuple(boxes)
    return Candidate(
        channel_id=ch, channel_idx=idx, seq=seq, pts=int(round(t * 90000)), t_s=t, rule_id=rule, rule_type=rule_type,
        zone_id=zone, trigger=trigger, subject=subject or (f"track:{ids[0]}" if ids else "zone"),
        onset_s=t if onset is None else onset, severity=3, ruleset_id="0123456789abcdef", track_ids=ids, boxes=boxes,
        classes=tuple(cls for _ in boxes), count=len(boxes) if count is None else count, dwell_s=dwell,
        t_capture_ns=int(round(t * 1e9)), capture_source="recv")


def kinds(rows):
    return [(r["kind"], r.get("notify") or r.get("cause") or r.get("reason") or r.get("state")) for r in rows]


class EventsTestCase(unittest.TestCase):
    def harness(self, d, **kw) -> Harness:
        h = Harness(d, **kw)
        self.addCleanup(h.log.close)
        return h


class MergeAndReleaseTests(EventsTestCase):
    def test_first_alarm_then_merges_with_dup_count(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))  # t=0: rising edge -> alarm
            h.run(5, active=True, ids=(1,))
            h.step(dict(tid=1))  # t=1.2: the same subject fires again (rule hysteresis) -> merged
            h.run(3, active=True, ids=(1,))
            h.step(dict(tid=1))  # t=2.0
            h.run(26, active=False)  # inactive from 2.2: span 5.0 s reached at 7.2
            ev, ca = h.events(), h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released")])
        alarm, end = ev
        self.assertEqual((alarm["t"], alarm["seq"], alarm["dup_count"], alarm["cause"]), (0.0, 0, 0, "candidate"))
        self.assertEqual(alarm["frame_capture_at"], "2026-11-26T00:00:00.000Z")
        self.assertEqual((end["dup_count"], end["t"], end["last_t"], end["duration_s"]), (2, 7.2, 2.0, 2.0))
        self.assertEqual([(c["suppressed"], c["reason"]) for c in ca], [(False, None), (True, "merged"), (True, "merged")])
        self.assertEqual({c["event_id"] for c in ca}, {alarm["event_id"]})
        self.assertEqual(h.proc.stats(0)["suppressed"], {"merged": 2})
        self.assertEqual(h.proc.stats(0)["alarms"], 1)

    def test_release_only_after_observed_inactive_samples_span_release_s(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))
            h.run(5, active=True, ids=(1,))  # active until t=1.0
            h.run(25, active=False)  # t=1.2 .. 6.0: span 4.8 s
            self.assertEqual(h.events("end"), [])
            self.assertEqual(h.proc.stats(0)["incidents_open"], 1)
            h.step(active=False)  # t=6.2: span 5.0 s
            end = h.events("end")
        self.assertEqual(len(end), 1)
        self.assertEqual((end[0]["t"], end[0]["last_t"], end[0]["reason"]), (6.2, 1.0, "released"))

    def test_activity_inside_the_span_restarts_it(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))
            h.run(20, active=False)  # 0.2 .. 4.0
            h.step(active=True, ids=(1,))  # 4.2: the condition holds again (no candidate)
            h.run(25, active=False)  # 4.4 .. 9.2: span 4.8
            self.assertEqual(h.events("end"), [])
            h.step(active=False)  # 9.4
            self.assertEqual(h.events("end")[0]["t"], 9.4)

    def test_gaps_alone_never_release(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))
            h.run(5, active=True, ids=(1,))  # active until 1.0
            h.run(200, observed=False)  # 40 s without observation (dropped, errors)
            self.assertEqual(h.events("end"), [])
            h.step(dict(tid=1))  # observation resumes, the condition holds: the same incident
            h.run(10, active=True, ids=(1,))
            ev = h.events()
            ca = h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual(ca[-1]["reason"], "merged")
        self.assertEqual(ca[-1]["event_id"], ev[0]["event_id"])

    def test_a_long_hole_between_observations_restarts_the_inactive_span(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))
            h.step(active=False)  # t=0.2: first inactive observation
            h.run(50, observed=False)  # 0.4 .. 10.2 unobserved: a hole longer than release_s
            h.step(active=False)  # 10.4: the span starts again here, no release yet
            self.assertEqual(h.events("end"), [])
            h.run(24, active=False)  # .. 15.2: span 4.8
            self.assertEqual(h.events("end"), [])
            h.step(active=False)  # 15.4
            self.assertEqual(h.events("end")[0]["t"], 15.4)

    def test_short_holes_are_bridged(self):
        # every other sample unobserved (heavy overload): the inactive span still completes in 5 s
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))
            for _ in range(13):
                h.step(active=False)
                h.step(observed=False)
            h.step(active=False)  # t=5.4; first inactive at 0.2
            end = h.events("end")
        self.assertEqual([e["t"] for e in end], [5.4])


class SubjectTests(EventsTestCase):
    def _walk(self, h, tid, box, n, dx=8.0, boxes=True):
        """The subject stays in the zone and walks right; returns its last box."""
        for _ in range(n):
            box = shifted(box, dx)
            h.step(active=True, ids=(tid,), track_boxes={tid: box} if boxes else None)
        return box

    def _switch_after_a_walk(self, d, dx, with_boxes):
        h = self.harness(d, renotify_new_person=True)
        h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})
        last = self._walk(h, 1, LEFT, 15, dx=dx, boxes=with_boxes)  # 3 s to the right
        h.run(2, active=False)  # the tracker lost id 1
        # Same person, new id 7, next to where id 1 was last seen (far from the first candidate box).
        h.step(dict(tid=7, box=shifted(last, 20.0)), track_boxes={7: shifted(last, 20.0)})
        self._walk(h, 7, shifted(last, 20.0), 5, boxes=with_boxes)
        return h

    def test_id_switch_inside_the_merge_window_raises_no_second_alarm(self):
        # With the tracker's boxes the subject box follows the walker (600 px in 3 s) and rule (b)
        # merges the switch. Without them (P2D-04 2o) rule (c) reaches only from the subject's last
        # observed box, the first candidate's: the walker here goes 150 px (dx 10), within reach.
        for with_boxes, dx in ((True, 40.0), (False, 10.0)):
            with self.subTest(track_boxes=with_boxes), tempfile.TemporaryDirectory() as d:
                h = self._switch_after_a_walk(d, dx, with_boxes)
                ev, ca = h.events(), h.candidates()
                self.assertEqual(kinds(ev), [("alarm", "first")])
                self.assertEqual([c["reason"] for c in ca], [None, "merged"])
                self.assertEqual(h.proc.stats(0)["updates"], 0)

    def test_id_switch_beyond_reach_without_the_tracker_view_is_a_new_person(self):
        # P2D-04 (2o), a documented consequence: without the tracker's boxes a walker who moved
        # 600 px from its candidate box is out of rule (c)'s reach 3.4 s later (585 px for a 150 px
        # box), so its new id counts as a new person (before P2D-04: merged by the unbounded rule (c)).
        with tempfile.TemporaryDirectory() as d:
            h = self._switch_after_a_walk(d, 40.0, False)
            ev, ca = h.events(), h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])
        self.assertEqual([c["reason"] for c in ca], [None, None])
        self.assertEqual(h.proc.stats(0)["updates"], 1)

    def test_id_switch_while_the_old_id_is_still_listed_merges_by_position(self):
        # the rule keeps the lost track 1 in its state while the tracker already confirmed track 7
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, renotify_new_person=True)
            h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})
            last = self._walk(h, 1, LEFT, 10, dx=40.0)
            box7 = shifted(last, 30.0)
            h.step(dict(tid=7, box=box7), ids=(1, 7), active=True, track_boxes={1: last, 7: box7})
            ev = h.events()
        self.assertEqual(kinds(ev), [("alarm", "first")])

    def test_new_person_updates_the_count_and_renotifies_only_when_set(self):
        for renotify in (False, True):
            with self.subTest(renotify_new_person=renotify), tempfile.TemporaryDirectory() as d:
                h = self.harness(d, renotify_new_person=renotify)
                h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})
                h.run(5, active=True, ids=(1,), track_boxes={1: LEFT})
                # t=1.2: another person enters far away while person 1 is still in the zone
                h.step(dict(tid=2, box=FAR_RIGHT, count=2), ids=(1, 2), track_boxes={1: LEFT, 2: FAR_RIGHT})
                h.run(5, active=True, ids=(1, 2), track_boxes={1: LEFT, 2: FAR_RIGHT})
                ev, ca = h.events(), h.candidates()
                update = h.events("update")
                self.assertEqual(len(update), 1)
                self.assertEqual((update[0]["count"], update[0]["track_ids"], update[0]["cause"], update[0]["t"]),
                                 (2, [1, 2], "new_person", 1.2))
                if renotify:
                    self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])
                    self.assertEqual(ev[2]["track_ids"], [2])
                    self.assertEqual(ev[2]["persons"], 2)
                    self.assertEqual([c["reason"] for c in ca], [None, None])
                else:
                    self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person")])
                    self.assertEqual([c["reason"] for c in ca], [None, "merged"])
                self.assertEqual(len({c["event_id"] for c in ca}), 1)

    def test_id_free_and_track_candidates_of_one_sample_make_one_alarm(self):
        # the zone becomes occupied (ID-free, two boxes) and both tracks fire in the same sample
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, renotify_new_person=True)
            h.step(dict(tid=None, boxes=(LEFT, FAR_RIGHT), trigger=Trigger.ID_FREE, subject="zone"),
                   dict(tid=2, box=shifted(LEFT, 2.0)), dict(tid=3, box=shifted(FAR_RIGHT, -3.0)),
                   ids=(2, 3), active=True)
            ev, ca = h.events(), h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual(ev[0]["persons"], 2)
        self.assertEqual([c["reason"] for c in ca], [None, "merged", "merged"])

    def test_person_count_goes_on_beyond_the_subjects_kept_for_matching(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1, box=LEFT))
            for k in range(2, 72):  # 70 more people, each far from the others
                box = shifted(LEFT, 200.0 * k)
                h.step(dict(tid=k, box=box), ids=tuple(range(1, k + 1)), active=True)
            h.run(26, active=False)
            end = h.events("end")[0]
            updates = h.events("update")
        self.assertEqual(end["count"], 71)
        self.assertEqual(len(updates), 70)
        self.assertEqual(len(end["track_ids"]), 64)  # the 64 most recently seen subjects

    def test_id_free_subject_adopts_its_track_and_later_candidates_merge(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, renotify_new_person=True)
            # ID-free trigger: a box, no track id yet (MUST-04 AC1)
            h.step(dict(tid=None, box=LEFT, trigger=Trigger.ID_FREE, subject="zone"))
            h.step(active=True, ids=(4,), track_boxes={4: shifted(LEFT, 5.0)})  # track 4 confirmed there
            h.run(20, active=True, ids=(4,), track_boxes={4: shifted(LEFT, 5.0)})
            h.step(dict(tid=4, box=shifted(LEFT, 5.0)), track_boxes={4: shifted(LEFT, 5.0)})  # 4.4 s later
            ev = h.events()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual(h.proc.stats(0)["updates"], 0)


class CooldownTests(EventsTestCase):
    def test_candidate_in_cooldown_reopens_then_a_new_incident_after_the_window(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))  # t=0 alarm; merge window runs to 30.0 from this candidate
            h.run(30, active=False)  # released at 5.2
            h.run(19, active=False)  # .. 10.0
            h.step(dict(tid=9, box=FAR_RIGHT))  # t=10.0 in cooldown: same incident, no alarm
            h.run(26, active=False)  # released again at 15.2; window now ends at 40.0
            h.run(125, active=False)  # .. 40.4: cooldown over
            h.step(dict(tid=1))  # new incident
            ev, ca = h.events(), h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), ("update", "reopened"),
                                     ("end", "released"), ("alarm", "first")])
        first, end1, reopen, end2, second = ev
        self.assertEqual((end1["t"], reopen["t"], end2["t"]), (5.2, 10.0, 15.2))
        self.assertEqual(reopen["event_id"], first["event_id"])
        self.assertEqual(reopen["count"], 2)  # the reopening candidate was a different person
        self.assertEqual(end2["dup_count"], 1)
        self.assertNotEqual(second["event_id"], first["event_id"])
        self.assertEqual([(c["reason"], c["event_id"]) for c in ca],
                         [(None, first["event_id"]), ("cooldown", first["event_id"]), (None, second["event_id"])])

    def test_cooldown_is_measured_from_the_last_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))  # t=0
            h.run(199, active=True, ids=(1,))  # active for 40 s, no new candidate
            h.run(26, active=False)  # released at 45.0; window (0 + 30 s) already over
            h.step(dict(tid=1))  # 45.2: a new incident
            self.assertEqual(kinds(h.events()), [("alarm", "first"), ("end", "released"), ("alarm", "first")])

    def test_zero_merge_window_means_no_cooldown(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, merge_window_s=0.0, release_s=0.0)
            h.step(dict(tid=1))
            h.step(active=False)  # released at once
            h.step(dict(tid=1))
            self.assertEqual(kinds(h.events()), [("alarm", "first"), ("end", "released"), ("alarm", "first")])


class RateCapTests(EventsTestCase):
    def test_rate_cap_suppresses_alarms_and_reports_noisy_then_normal(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, max_alarms_per_hour=3, merge_window_s=0.0, release_s=0.0)
            for _ in range(5):  # candidates at t = 0, 10, 20, 30, 40, each its own incident
                h.step(dict(tid=1))
                h.run(49, active=False)
            self.assertTrue(h.proc.stats(0)["noisy"])
            # the attempts at 0, 10, 20, 30, 40 leave the one-hour window one by one: 2 < 3 left at 3620
            h.run(723, active=False, dt=5.0)  # t = 50, 55, ... 3660
            h.step(dict(tid=1))  # t=3665: alarms flow again
            ev, ca = h.events(), h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released")] * 3
                         + [("channel", "noisy"), ("channel", "normal"), ("alarm", "first")])
        noisy, normal = [e for e in ev if e["kind"] == "channel"]
        self.assertEqual((noisy["t"], noisy["alarms_last_hour"], noisy["max_alarms_per_hour"]), (30.0, 3, 3))
        self.assertEqual((normal["t"], normal["attempts_last_hour"]), (3620.0, 2))
        self.assertEqual([c["reason"] for c in ca], [None, None, None, "rate_cap", "rate_cap", None])
        self.assertIsNotNone(ca[3]["event_id"])  # the capped candidate still names its (silent) incident
        s = h.proc.stats(0)
        self.assertEqual((s["rate_capped"], s["noisy_episodes"], s["noisy"]), (2, 1, False))

    def test_capped_incident_is_silent_but_merges(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, max_alarms_per_hour=1)
            h.step(dict(tid=1, zone="za", rule="ra"), rule="ra")  # alarm 1 of 1
            h.step(dict(tid=2, zone="zb", rule="rb"), rule="rb")  # capped: silent incident of rb
            h.step(dict(tid=2, zone="zb", rule="rb"), rule="rb")  # merged into the silent incident
            ca = h.candidates()
            ev = h.events()
        self.assertEqual([c["reason"] for c in ca], [None, "rate_cap", "merged"])
        self.assertEqual(ca[1]["event_id"], ca[2]["event_id"])
        self.assertEqual(kinds(ev), [("alarm", "first"), ("channel", "noisy")])
        self.assertEqual(h.proc.stats(0)["rate_capped"], 1)


class ScheduleAndPauseTests(EventsTestCase):
    def test_schedule_disarm_ends_the_incident_and_suppresses_candidates(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))
            h.run(4, active=True, ids=(1,))
            h.step(active=True, ids=(1,), armed=False)  # t=1.0: outside the schedule
            h.step(dict(tid=1), armed=False)  # a candidate anyway: suppressed, no incident
            ev, ca = h.events(), h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "schedule")])
        self.assertEqual(ev[1]["t"], 1.0)
        self.assertEqual([(c["reason"], c["event_id"]) for c in ca], [(None, ev[0]["event_id"]), ("schedule", None)])

    def test_pause_ends_every_incident_of_the_channel(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, channels=("cam1", "cam2"))
            h.step(dict(tid=1, zone="za", rule="ra"), rule="ra")
            h.step(dict(tid=2, zone="zb", rule="rb"), rule="rb")
            h.step(dict(tid=3), idx=1)  # another channel: not paused
            h.step(dict(tid=1, zone="za", rule="ra"), paused=True)  # PTZ moving (MUST-04 AC7)
            ev, ca = h.events(), h.candidates()
        ends = [e for e in ev if e["kind"] == "end"]
        self.assertEqual([(e["ch"], e["rule"], e["reason"], e["t"]) for e in ends],
                         [("cam1", "ra", "paused", 0.4), ("cam1", "rb", "paused", 0.4)])
        self.assertEqual(ca[-1]["reason"], "paused")
        self.assertEqual(h.proc.stats(1)["incidents_open"], 1)

    def test_stop_ends_open_incidents_at_the_last_sample(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, channels=("cam1", "cam2", "cam3"), overrides={"cam2/r1": {"confirm_s": 2.0}})
            h.step(dict(tid=1))
            h.run(3, active=True, ids=(1,))  # cam1 last t = 0.6
            h.step(dict(tid=5), idx=1)  # cam2: pending (confirm_s 2 s) at stop -> no line
            h.proc.stop()
            h.step(dict(tid=1))  # after stop: ignored
            ev = h.events()
        self.assertEqual(kinds([e for e in ev if e["kind"] != "media"]), [("alarm", "first"), ("end", "stop")])
        self.assertEqual((ev[1]["ch"], ev[1]["t"], ev[1]["seq"]), ("cam1", 0.6, 3))
        self.assertEqual(h.proc.after_stop, 1)
        self.assertEqual(h.proc.stats(1)["incidents_unconfirmed"], 1)


class TimingTests(EventsTestCase):
    def test_confirm_s_pending_then_confirmed(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, confirm_s=1.0)
            h.step(dict(tid=1))  # pending
            h.run(3, active=True, ids=(1,))
            h.step(dict(tid=1))  # t=0.8: merged while pending
            self.assertEqual(h.events(), [])
            h.step(active=True, ids=(1,))  # t=1.0: confirmed
            ev, ca = h.events(), h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        alarm = ev[0]
        self.assertEqual((alarm["cause"], alarm["t"], alarm["seq"], alarm["evidence_t"]), ("confirmed", 1.0, 5, 0.8))
        self.assertEqual(alarm["frame_capture_at"], "2026-11-26T00:00:01.000Z")  # evidence + 0.2 s of PTS
        self.assertEqual(alarm["dup_count"], 1)
        self.assertEqual([(c["reason"], c["event_id"]) for c in ca], [("pending", alarm["event_id"])] * 2)

    def test_confirm_s_cancelled_without_event_lines(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, confirm_s=1.0)
            h.step(dict(tid=1))
            h.step(active=True, ids=(1,))
            h.step(active=False)  # flicker: dropped
            h.run(10, active=True, ids=(1,))  # no new candidate, no incident
            h.step(dict(tid=1))  # a new rising edge: a new pending incident
            ev, ca = h.events(), h.candidates()
            s = h.proc.stats(0)
        self.assertEqual(ev, [])
        self.assertEqual([c["reason"] for c in ca], ["pending", "pending"])
        self.assertNotEqual(ca[0]["event_id"], ca[1]["event_id"])
        self.assertEqual((s["incidents_unconfirmed"], s["incidents_open"]), (1, 1))

    def test_periodic_renotify_only_while_the_condition_holds(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, renotify_s=10.0, release_s=30.0)
            h.step(dict(tid=1))
            h.run(60, active=True, ids=(1,))  # until 12.0: one renotify at 10.0
            h.run(75, active=False)  # 12.2 .. 27.0: releasing, no renotify
            h.step(active=True, ids=(1,))  # 27.2: active again and 17.2 s since the last alarm
            ev = h.events()
        self.assertEqual([(e["notify"], e["cause"], e["t"]) for e in ev],
                         [("first", "candidate", 0.0), ("renotify", "periodic", 10.0), ("renotify", "periodic", 27.2)])
        self.assertIsNone(ev[1]["candidate_id"])
        self.assertEqual(ev[1]["evidence_t"], 0.0)

    def test_timeline_reset_uses_wall_time(self):
        # A new RTSP session: PTS restarts at 0 after 20 s of wall time. The incident clock advances by
        # those 20 s (tau 0.8 -> 20.8; P2R-65: the outcome depends on the advance), so at the next
        # candidate (tau 26.0) the cooldown, merge_window_s after the last candidate (tau 0), is over
        # for 25 s and not for 27 s.
        for window, third in ((25.0, ("alarm", "first")), (27.0, ("update", "reopened"))):
            with self.subTest(merge_window_s=window), tempfile.TemporaryDirectory() as d:
                h = self.harness(d, merge_window_s=window)
                h.step(dict(tid=1), wall=100.0)
                for _ in range(4):  # PTS 0.2 .. 0.8, wall follows
                    h.step(active=True, ids=(1,), wall=round(100.0 + h.t[0], 6))
                h.step(active=False, t=0.0, wall=120.8)  # PTS back to 0: tau advances by the wall difference
                for _ in range(24):  # PTS 0.2 .. 4.8, wall follows (no further reset)
                    h.step(active=False, wall=round(120.8 + h.t[0], 6))
                self.assertEqual(h.events("end"), [])
                h.step(active=False, wall=125.8)  # PTS 5.0: span 5.0 s of observed inactivity
                h.step(dict(tid=2), wall=126.0)  # PTS 5.2, tau 26.0
                ev = h.events()
                self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), third])
                self.assertEqual((ev[1]["t"], ev[2]["t"]), (5.0, 5.2))
                self.assertEqual(h.proc.stats(0)["timeline_resets"], 1)

    def test_reconnect_after_a_long_outage_advances_by_the_wall_time(self):
        # Alarm at 0, released at 5.2; the cooldown runs to tau 30. The camera reconnects after 10
        # minutes (PTS back to 0, wall + 600 s): the cooldown is long over, so a new intruder right
        # after the reconnect raises a new alarm (P2R-65: not a reopened incident).
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1))
            h.run(30, active=False)  # released at 5.2; last PTS and wall 6.0
            h.step(active=False, t=0.0, wall=606.0)
            h.step(dict(tid=2), wall=606.2)
            ev = h.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), ("alarm", "first")])
        self.assertNotEqual(ev[2]["event_id"], ev[0]["event_id"])
        self.assertEqual(h.proc.stats(0)["timeline_resets"], 1)

    def test_forward_jump_over_5_s_advances_by_the_wall_time(self):
        # release_s 0.4, merge_window_s 5: released at 0.6, cooldown to tau 5.0. Then PTS jumps by J
        # while the wall advances 0.2 s. Up to 5 s a PTS step is continuous (tau + J: the cooldown is
        # over and the next candidate alarms); a larger step is a discontinuity (tau + 0.2: the next
        # candidate, at tau 1.0, reopens the incident).
        for jump, third, resets in ((5.0, ("alarm", "first"), 0), (5.4, ("update", "reopened"), 1),
                                    (7.0, ("update", "reopened"), 1), (600.0, ("update", "reopened"), 1)):
            with self.subTest(pts_jump_s=jump), tempfile.TemporaryDirectory() as d:
                h = self.harness(d, release_s=0.4, merge_window_s=5.0)
                h.step(dict(tid=1))
                h.run(3, active=False)  # 0.2 .. 0.6 (wall = PTS): released at 0.6
                h.step(active=False, t=round(0.6 + jump, 6), wall=0.8)
                h.step(dict(tid=2), wall=1.0)
                ev = h.events()
                self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), third])
                self.assertEqual(ev[2]["t"], round(0.8 + jump, 6))
                self.assertEqual(h.proc.stats(0)["timeline_resets"], resets)

    def test_hourly_cap_window_follows_the_wall_time_across_a_reconnect(self):
        # max_alarms_per_hour 1: the alarm at 0 holds the cap for 3600 s of incident clock. A reconnect
        # (PTS back to 0) after an hour of wall time frees it; one after 10 minutes does not.
        for gap, third in ((3600.0, ("alarm", "first")), (600.0, ("channel", "noisy"))):
            with self.subTest(wall_gap_s=gap), tempfile.TemporaryDirectory() as d:
                h = self.harness(d, max_alarms_per_hour=1, merge_window_s=0.0, release_s=0.0)
                h.step(dict(tid=1))
                h.step(active=False)  # 0.2: released (wall = PTS)
                h.step(active=False, t=0.0, wall=round(0.2 + gap, 6))
                h.step(dict(tid=2), wall=round(0.4 + gap, 6))
                ev = h.events()
                self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), third])
                self.assertEqual(h.proc.stats(0)["rate_capped"], 0 if gap >= 3600.0 else 1)


class RecordTests(EventsTestCase):
    def _all_kinds(self, d, live=False):
        media = FakeMedia(refuse={MediaKind.CLIP})
        h = self.harness(d, live=live, media=media, renotify_new_person=True, max_alarms_per_hour=3,
                    merge_window_s=0.0, release_s=0.0)
        h.step(dict(tid=1, box=LEFT, dwell=12.5), track_boxes={1: LEFT})
        h.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True, track_boxes={1: LEFT, 2: FAR_RIGHT})
        h.step(active=False)
        h.step(dict(tid=3))
        h.step(active=False)
        h.step(dict(tid=4))  # capped: noisy
        h.proc.stop()
        return h

    def test_contract_core_keys_are_present_in_every_line_kind(self):
        with tempfile.TemporaryDirectory() as d:
            h = self._all_kinds(d)
            ev, ca = h.events(), h.candidates()
        seen = {e["kind"] for e in ev}
        self.assertEqual(seen, set(EVENT_KEYS))
        for e in ev:
            missing = [k for k in EVENT_KEYS[e["kind"]] if k not in e]
            self.assertEqual(missing, [], e)
        for c in ca:
            self.assertEqual([k for k in CANDIDATE_KEYS if k not in c], [], c)
            self.assertIsInstance(c["suppressed"], bool)
        alarm = ev[0]
        self.assertEqual((alarm["type"], alarm["trigger"], alarm["severity"], alarm["ruleset"]),
                         ("intrusion", "track", 3, "0123456789abcdef"))
        self.assertEqual((alarm["model"], alarm["model_sha256"], alarm["precision"], alarm["cfg"]),
                         ("dfine-n-coco@1.0.0", "a" * 16, "f32", "b" * 16))
        self.assertEqual((alarm["dwell_s"], alarm["boxes"], alarm["classes"]), (12.5, [list(LEFT)], ["person"]))
        self.assertEqual(alarm["capture_clock"], "recv")
        self.assertNotIn("fired_at", alarm)  # video-clock mode: no wall clock in the records
        self.assertNotIn("fired_at", ca[0])
        self.assertEqual(ca[0]["frame_capture_at"], "2026-11-26T00:00:00.000Z")

    def test_live_mode_records_carry_fired_at_and_uuid7_ids(self):
        with tempfile.TemporaryDirectory() as d:
            h = self._all_kinds(d, live=True)
            ev, ca = h.events(), h.candidates()
        alarm = ev[0]
        self.assertEqual(alarm["fired_at"], "2026-11-26T13:33:20.123Z")
        self.assertEqual(ca[0]["fired_at"], "2026-11-26T13:33:20.123Z")
        self.assertEqual(uuid.UUID(alarm["event_id"]).version, 7)
        self.assertEqual(uuid.UUID(ca[0]["candidate_id"]).version, 7)

    def test_video_mode_ids_are_uuid8_of_the_identifying_fields(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1), t=12.4)
            ev, ca = h.events(), h.candidates()
        expected = uuid8_from("qsentry.event.v1", "cam1", "r1", "z1", 1, "12.400000")
        self.assertEqual(ev[0]["event_id"], expected)
        self.assertEqual(uuid.UUID(expected).version, 8)
        self.assertEqual(ca[0]["candidate_id"],
                         uuid8_from("qsentry.candidate.v1", "cam1", 0, 0, "r1", "z1", "track:1", "12.400000"))
        self.assertEqual(EventIdFactory(False).event_id("cam1", "r1", "z1", 1, 12.4), expected)

    def test_video_mode_files_are_byte_identical_across_runs(self):
        def scenario(d, delay):
            media = FakeMedia(delay=delay)
            h = self.harness(d, media=media, channels=("cam1", "cam2"), renotify_new_person=True, max_alarms_per_hour=6,
                             merge_window_s=10.0)
            for k in range(300):  # two channels interleaved, 60 s each
                for idx in (0, 1):
                    phase = (k + 7 * idx) % 100
                    if phase == 0:
                        h.step(dict(tid=k + idx), idx=idx, track_boxes={k + idx: LEFT})
                    elif phase == 10:
                        h.step(dict(tid=1000 + k, box=FAR_RIGHT), idx=idx, ids=(k - 10 + idx, 1000 + k),
                               active=True)
                    elif phase < 40:
                        h.step(idx=idx, active=True, ids=(k - phase + idx,))
                    elif phase % 9 == 0:
                        h.step(idx=idx, observed=False)
                    else:
                        h.step(idx=idx, active=False)
            h.proc.stop()
            h.log.close()
            return ((Path(d) / "events.jsonl").read_bytes(), (Path(d) / "candidates.jsonl").read_bytes(),
                    media.requests)

        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            ev_a, ca_a, req_a = scenario(a, delay=0)
            ev_b, ca_b, req_b = scenario(b, delay=5)  # media results arrive later in the second run
        self.assertEqual(ev_a, ev_b)
        self.assertEqual(ca_a, ca_b)
        self.assertEqual([r.request_id for r in req_a], [r.request_id for r in req_b])
        rows = [json.loads(x) for x in ev_a.splitlines()]
        self.assertGreaterEqual(sum(r["kind"] == "alarm" for r in rows), 6)
        self.assertGreaterEqual(sum(r["kind"] == "media" for r in rows), 9)
        self.assertTrue(all(uuid.UUID(r["event_id"]).version == 8 for r in rows if "event_id" in r))
        # media lines come last, sorted by channel and incident; lifecycle lines keep sample order per channel
        media_at = [i for i, r in enumerate(rows) if r["kind"] == "media"]
        self.assertEqual(media_at, list(range(len(rows) - len(media_at), len(rows))))
        for ch in ("cam1", "cam2"):
            ts = [r["t"] for r in rows if r["ch"] == ch and r["kind"] != "media"]
            self.assertEqual(ts, sorted(ts))


class MediaTests(EventsTestCase):
    def test_requests_on_the_first_alarm_and_result_lines_including_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia(refuse={MediaKind.CLIP})
            h = self.harness(d, live=True, media=media, channels=("../cam 1",), renotify_new_person=True)
            h.step(dict(tid=1, box=LEFT), t=7.0, track_boxes={1: LEFT})
            # renotify (P2D-03): a snapshot of its own evidence sample; no clip (inside the first clip)
            h.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True)
            h.step(active=True, ids=(1, 2))
            ev = h.events()
        self.assertEqual(len(media.requests), 3)
        snap, clip, renotify = media.requests
        eid = ev[0]["event_id"]
        self.assertEqual((snap.request_id, snap.kind, snap.t_s, snap.pts), (f"{eid}:snapshot", MediaKind.SNAPSHOT, 7.0, 630000))
        self.assertEqual(snap.rel_path, f"_._cam_1/20261126/{eid}_snapshot.jpg")
        self.assertEqual((snap.boxes, snap.labels), ((LEFT,), ("person",)))
        self.assertEqual((clip.request_id, clip.rel_path, clip.pre_s, clip.post_s),
                         (f"{eid}:clip", f"_._cam_1/20261126/{eid}_clip.mp4", 10.0, 20.0))
        self.assertEqual((renotify.request_id, renotify.kind, renotify.t_s, renotify.pts, renotify.seq),
                         (f"{eid}:snapshot:1", MediaKind.SNAPSHOT, 7.2, 648000, 1))
        self.assertEqual(renotify.rel_path, f"_._cam_1/20261126/{eid}_1_snapshot.jpg")
        self.assertEqual((renotify.boxes, renotify.labels), ((FAR_RIGHT,), ("person",)))
        lines = [e for e in ev if e["kind"] == "media"]
        self.assertEqual([(m["media"], m["state"]) for m in lines],
                         [("clip", "skipped"), ("snapshot", "complete"), ("snapshot", "complete")])
        skipped, done, done_renotify = lines
        self.assertEqual((skipped["path"], skipped["sha256"], skipped["reason"]), (None, None, "refused"))
        self.assertEqual(done["path"], snap.rel_path)
        self.assertEqual(done["sha256"], hashlib.sha256(snap.request_id.encode()).hexdigest())
        self.assertEqual((done["start_t"], done["end_t"], done["event_id"]), (7.0, 7.0, eid))
        self.assertEqual((done_renotify["request_id"], done_renotify["path"], done_renotify["start_t"]),
                         (renotify.request_id, renotify.rel_path, 7.2))
        s = h.proc.stats(0)
        self.assertEqual((s["media_requested"], s["media_refused"], s["media_results"]), (3, 1, {"complete": 2}))

    def test_clip_generating_then_complete_and_failed_results(self):
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, live=True, media=media)
            h.step(dict(tid=1))
            # The snapshot request actually made fails (its queued COMPLETE becomes FAILED, same due):
            # a result for a request never made is not written (K05).
            snap = media.requests[0]
            failure = MediaResult(snap.request_id, MediaKind.SNAPSHOT, 0, snap.event_id, MediaState.FAILED,
                                  snap.rel_path, error="decode failed rtsp://u:secret@h/p")
            media._queue = [(due, failure if r.request_id == snap.request_id else r) for due, r in media._queue]
            h.run(3, active=True, ids=(1,))
            h.step(active=True, ids=(1,))
            states = [(m["media"], m["state"], m["path"]) for m in h.events("media")]
            failed = [m for m in h.events("media") if m["state"] == "failed"][0]
        self.assertIn(("clip", "generating", media.requests[1].rel_path), states)
        self.assertIn(("clip", "complete", media.requests[1].rel_path), states)
        self.assertIn(("snapshot", "failed", None), states)
        self.assertNotIn("secret", failed["error"])  # masked (MUST-01 AC6)
        self.assertEqual(h.proc.stats_all()["media_outstanding"], 0)

    def test_requests_without_results_are_forgotten_beyond_the_cap(self):
        class Silent(FakeMedia):
            def poll_results(self):
                return []

        # Live mode (adversarial review): forgetting requests is a live-mode memory bound only. In
        # video-clock mode which requests get forgotten depends on when results arrive, which made
        # events.jsonl differ between runs (test_events_adversarial.MediaDeterminismTests).
        with tempfile.TemporaryDirectory() as d, mock.patch("qsentry.events.processor._MAX_OUTSTANDING", 3):
            h = self.harness(d, live=True, media=Silent(), merge_window_s=0.0, release_s=0.0, max_alarms_per_hour=0)
            for _ in range(3):
                h.step(dict(tid=1))
                h.step(active=False)
            with self.assertLogs("qsentry.events.processor", level="WARNING"):  # 3 unresolved at stop
                h.proc.stop(media_timeout_s=0.0)
            s = h.proc.stats_all()
        self.assertEqual((s["media_forgotten"], s["media_outstanding"], s["media_unresolved"]), (3, 3, 3))
        self.assertEqual(s["totals"]["alarms"], 3)  # no cap with max_alarms_per_hour 0

    def test_media_off_by_configuration_and_null_service(self):
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, snapshot=False, clip=False)
            h.step(dict(tid=1))
            self.assertEqual(media.requests, [])
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, live=True)  # NullMediaService: every request refused -> skipped lines
            h.step(dict(tid=1))
            self.assertEqual([(m["media"], m["state"]) for m in h.events("media")],
                             [("snapshot", "skipped"), ("clip", "skipped")])

    def test_confirmed_alarm_clip_covers_the_alarm(self):
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, confirm_s=2.0)
            h.step(dict(tid=1))
            h.run(10, active=True, ids=(1,))  # confirmed at 2.0
            snap, clip = media.requests
        self.assertEqual((snap.t_s, clip.t_s), (0.0, 0.0))  # the evidence frame (its boxes are valid there)
        self.assertEqual((clip.pre_s, clip.post_s), (10.0, 22.0))  # still 20 s after the alarm


class RobustnessTests(EventsTestCase):
    def test_io_failure_is_counted_without_raising(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("events.jsonl", "candidates.jsonl"):
                # a planted link: refused at open since P2D-10 (ENOSPC on write before); counted either way
                (Path(d) / name).symlink_to("/dev/full")
            ctx = {"wall_of": lambda ns: ns}
            with self.assertLogs("qsentry.events.log", level="WARNING") as logs:
                # built inside: the files are opened (and refused) on this thread at construction
                log = EventLog(d, live=True, flush_interval_s=0.0)
                proc = EventProcessor(["cam1"], EventsConfig(), log, live=True)
                for k in range(20):
                    c = make_candidate("cam1", 0, k, k * 10.0)
                    proc.process(RuleOutput("cam1", 0, k, k * 10.0, k * 10.0, True, False, (c,),
                                            (RuleState("r1", True),)), ctx)
                proc.stop()
                log.close()
        self.assertEqual(proc.errors, 0)
        self.assertEqual(log.events.lines + log.candidates.lines, 0)
        self.assertGreater(log.lines_lost, 20)
        self.assertGreaterEqual(log.write_errors, 2)
        self.assertEqual(len(logs.output), 1)  # rate-limited
        self.assertEqual(proc.stats_all()["files"]["lines_lost"], log.lines_lost)

    def test_bad_channel_index_and_odd_values_do_not_raise(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.proc.process(RuleOutput("camX", 5, 0, 0.0, 0.0, True), None)
            h.step(dict(tid=1, box=(float("nan"), 0.0, 10.0, 10.0)))
            h.step(dict(tid=1, box=None, ids=()), active=True)
            ca = h.candidates()
        self.assertEqual(h.proc.bad_channel, 1)
        self.assertEqual(h.proc.errors, 0)
        self.assertIsNone(ca[0]["boxes"][0][0])  # NaN is written as null, never as NaN

    def test_make_context_from_an_infer_result(self):
        class Track:
            def __init__(self, i, box):
                self.id, self.box = i, box

        class Report:
            tracks = (Track(3, (1.0, 2.0, 3.0, 4.0)),)

        class Result:
            model_id, model_sha256, precision, config_sha256 = "m@1", "c" * 64, "bf16", "d" * 64
            track = Report()

        class Clock:
            def wall_ns(self, ns):
                return ns + 5

        ctx = make_context(Result(), Clock())
        self.assertEqual(ctx["track_boxes"](), {3: (1.0, 2.0, 3.0, 4.0)})  # built only when needed
        self.assertEqual(ctx["wall_of"](10), 15)
        self.assertEqual((ctx["model_id"], ctx["precision"]), ("m@1", "bf16"))

    def test_track_boxes_are_built_only_for_channels_with_an_open_incident(self):
        calls = []

        def boxes():
            calls.append(1)
            return {1: LEFT}

        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.run(5, active=False, track_boxes=boxes)
            self.assertEqual(calls, [])
            h.step(dict(tid=1), track_boxes=boxes)
            h.run(3, active=True, ids=(1,), track_boxes=boxes)
        self.assertEqual(len(calls), 4)

    def test_stats_all_totals(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, channels=("cam1", "cam2"))
            h.step(dict(tid=1))
            h.step(dict(tid=1), idx=1)
            h.step(dict(tid=1), idx=1)
            s = h.proc.stats_all()
        self.assertEqual(sorted(s["channels"]), ["cam1", "cam2"])
        self.assertEqual((s["totals"]["alarms"], s["totals"]["candidates"], s["totals"]["incidents_open"]), (2, 3, 2))
        self.assertEqual(s["mode"], "video")
        self.assertIn("events", s["files"])

    def test_per_rule_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, overrides={"ra": {"renotify_new_person": True}})
            for rule in ("ra", "rb"):
                h.step(dict(tid=1, box=LEFT, rule=rule, zone=rule), rule=rule)
                h.step(dict(tid=2, box=FAR_RIGHT, rule=rule, zone=rule), rule=rule, ids=(1, 2), active=True)
            ev = h.events("alarm")
        self.assertEqual([(e["rule"], e["notify"]) for e in ev], [("ra", "first"), ("ra", "renotify"), ("rb", "first")])


if __name__ == "__main__":
    unittest.main()
