"""Pins of the incident layer's subject matching and of two boundaries (fix round P2, P2R-63, review
cluster C004). Each class names the mutant of src/qsentry/events/processor.py it kills (the ids of
the review: P07, P20, P23, P24, P30, P31, P49 kept every earlier events test green). Where a value
has a limit, both sides of it are pinned. The values are the documented ones (processor
docstring, 'New person or same person' and 'Incidents'; 15장).

Left out on purpose: which subject rule (c) takes and how far from it a newcomer may be (mutant
P28, '(c) picks the least recently active subject'). That is the spatial reach of rule (c),
decision P2D-04. Pinned instead is the (c) behaviour that every option of P2D-04
keeps: an ID switch at the subject's own place merges (``RuleCTests``), and a subject whose track
the tracker observes elsewhere is never taken
(test_events_adversarial.NewPersonTests.test_newcomer_is_a_new_person_while_the_old_track_is_observed_elsewhere)."""

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import RuleOutput, RuleState, RuleType, Trigger
from qsentry.events import EventLog, EventProcessor, EventsConfig
from tests.unit.test_events import FAR_RIGHT, LEFT, ORIGIN_NS, make_candidate, shifted

IDFREE = dict(tid=None, trigger=Trigger.ID_FREE, subject="zone")  # a box without a track id


def kinds(rows):
    return [(r["kind"], r.get("notify") or r.get("cause") or r.get("reason") or r.get("state")) for r in rows]


class Feeder:
    """Samples of channel cam1 (rule r1, zone z1) at 5 fps. Every sample carries the rule state
    (``ids``, active or not) and the tracker's view in the context: ``boxes`` (track_boxes) and
    ``seen`` (track_observed); None means the integration gives no such view. Media is off (no
    media lines)."""

    def __init__(self, tmp, **cfg):
        self.dir = Path(tmp)
        self.log = EventLog(self.dir, False, flush_interval_s=3600.0)
        self.proc = EventProcessor(["cam1"], EventsConfig(**{"snapshot": False, "clip": False, **cfg}), self.log,
                                   None, live=False)
        self.seq, self.t = 0, 0.0

    def step(self, *cands, active=None, ids=None, boxes=None, seen=None):
        cs = tuple(make_candidate("cam1", 0, self.seq, self.t, **c) for c in cands)
        if active is None:
            active = bool(cs)
        if ids is None:
            ids = tuple(i for c in cs for i in c.track_ids) if active else ()
        out = RuleOutput("cam1", 0, self.seq, self.t, self.t, True, False, cs,
                         (RuleState("r1", active, True, len(ids), tuple(ids)),))
        ctx = {"model_id": "m@1", "model_sha256": "a" * 64, "precision": "f32", "config_sha256": "b" * 64,
               "wall_of": lambda ns: ns + ORIGIN_NS, "track_boxes": boxes, "track_observed": seen}
        self.proc.process(out, ctx)
        self.seq += 1
        self.t = round(self.t + 0.2, 6)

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

    def stop(self):
        self.proc.stop()
        return self.events()


class Case(unittest.TestCase):
    def feeder(self, d, **cfg) -> Feeder:
        f = Feeder(d, **cfg)
        self.addCleanup(f.log.close)
        return f


class RadiusTests(Case):
    """Rule (b): a box is the subject when its centre lies within size x (0.5 + 1/s x age) of the
    subject's box (size: the largest side of the two boxes, 150 px here). Mutants P23 (3 sizes/s)
    and P24 (1 + age sizes) widen the radius; one pixel on either side of it is pinned at two ages."""

    def test_rule_b_radius_at_its_limit(self):
        # (samples from the first box to the second, centre distance px, same person); radius 105 px
        # after 0.2 s (150 x 0.7) and 225 px after 1.0 s (150 x 1.5)
        for gap, dx, same in ((1, 104.0, True), (1, 106.0, False), (5, 224.0, True), (5, 226.0, False)):
            with self.subTest(age_s=round(0.2 * gap, 1), dx=dx), tempfile.TemporaryDirectory() as d:
                f = self.feeder(d, renotify_new_person=True)
                f.step(dict(IDFREE, box=LEFT))  # t=0: a box-only subject at LEFT (60 x 150 px)
                f.run(gap - 1, active=True, ids=())  # no tracker view: the subject's box stays LEFT
                f.step(dict(IDFREE, box=shifted(LEFT, dx)), ids=())
                ev = f.stop()
                ca = f.candidates()
                if same:
                    self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "stop")])
                    self.assertEqual((ev[-1]["count"], ca[1]["reason"]), (1, "merged"))
                else:
                    self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify"),
                                                 ("end", "stop")])
                    self.assertEqual((ev[1]["count"], ev[1]["boxes"], ev[1]["via"]),
                                     (2, [list(shifted(LEFT, dx))], "candidate"))
                    self.assertEqual((ev[-1]["count"], ca[1]["reason"]), (2, None))


class LooseIdTests(Case):
    """A candidate with one box and several track ids that cannot be paired with it (no tracker
    view) is one object: its subject takes every id, so a later candidate of either id is that
    person (rule (a)). Mutant P20 left the ids out: the subject was known by its box only, and the
    second id's own candidate elsewhere counted a second person."""

    def test_one_box_candidate_gives_its_subject_every_id(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            f.step(dict(ids=(1, 2), boxes=(LEFT,)), ids=(1, 2))  # t=0: one box, two ids (rules sort the ids)
            f.run(2, active=True, ids=(1, 2))
            # t=0.6: id 2 fires far from the box while id 1 is still listed, so no ID-switch rule
            # ((b) by position, (c) by an id that is not active) can take it: only its id does
            f.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2))
            ev = f.stop()
            ca = f.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "stop")])
        self.assertEqual((ev[-1]["count"], ev[-1]["track_ids"]), (1, [1, 2]))
        self.assertEqual([c["reason"] for c in ca], [None, "merged"])


class AliasBoxTests(Case):
    """A subject with aliases (after an ID switch) takes its box from its newest track, the largest
    id the tracker reports (``track_boxes``), not from the lost old track that the tracker keeps
    where the person was. Mutant P30 took the oldest alias's box: the subject stayed at the old
    place and a box-only candidate where the person really is counted a second person."""

    def test_a_subject_with_aliases_follows_its_newest_track(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            f.step(dict(tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
            # t=0.2: ID switch next to it: track 5 confirmed, track 1 lost (still in the tracker's boxes)
            new = shifted(LEFT, 20.0)
            f.step(dict(tid=5, box=new), ids=(5,), boxes={1: LEFT, 5: new}, seen={5})
            for k in range(5):  # 0.4 .. 1.2: the person walks right with track 5; track 1 stays at LEFT
                f.step(active=True, ids=(5,), boxes={1: LEFT, 5: shifted(LEFT, 60.0 + 60.0 * k)}, seen={5})
            here = shifted(LEFT, 300.0)
            f.step(dict(IDFREE, box=here), ids=(5,), boxes={1: LEFT, 5: here}, seen={5})  # 1.4: box where track 5 is
            ev = f.stop()
            ca = f.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "stop")])
        self.assertEqual((ev[-1]["count"], ev[-1]["track_ids"]), (1, [1, 5]))
        self.assertEqual([c["reason"] for c in ca], [None, "merged", "merged"])


class BoxOnlyAgeTests(Case):
    """A subject known only by a box (an ID-free candidate) adopts the nearest active track only
    while its box is at most switch_window_s (3 s) old. Mutant P31 dropped the age limit: a track
    appearing at that place 3.2 s later was taken for the person of the old box, so a newcomer was
    never counted."""

    def test_box_only_subject_adopts_a_track_only_within_the_switch_window(self):
        # (samples until the track appears, tracker observed view given); 15 samples = 3.0 s
        for n, seen_view in ((15, False), (16, False), (15, True), (16, True)):
            adopted = n == 15
            with self.subTest(track_at_s=round(0.2 * n, 1), track_observed=seen_view), \
                    tempfile.TemporaryDirectory() as d:
                f = self.feeder(d)
                f.step(dict(IDFREE, box=LEFT))  # t=0: box-only subject at LEFT
                f.run(n - 1, active=True, ids=())  # no tracker view meanwhile
                at = shifted(LEFT, 10.0)
                f.step(active=True, ids=(7,), boxes={7: at}, seen={7} if seen_view else None)  # track 7 appears there
                far = shifted(LEFT, 400.0)  # then track 7 fires elsewhere: only its id can tell who it is
                f.step(dict(tid=7, box=far), ids=(7,), boxes={7: far}, seen={7} if seen_view else None)
                ev = f.stop()
                if adopted:
                    self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "stop")])
                    self.assertEqual((ev[-1]["count"], ev[-1]["track_ids"]), (1, [7]))
                else:  # track 7 is a new person: from the rule state when observed, else from its candidate
                    self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("end", "stop")])
                    update = ev[1]
                    self.assertEqual((update["count"], update["new_track_ids"], update["via"], update["t"]),
                                     (2, [7], "state", 3.2) if seen_view else (2, [7], "candidate", 3.4))
                    self.assertEqual(ev[-1]["count"], 2)


class RuleCTests(Case):
    """Rule (c): a new track id is the subject whose track ids are no longer active and that was
    active within switch_window_s (the tracker replaced its id). Pinned only where every option of
    decision P2D-04 (rule (c)'s spatial reach) agrees: the new id appears at the
    subject's own place. The subject's box is a 4 s old candidate box (no tracker view), so rule (b)
    cannot match it and the merge is (c)'s. A mutant without rule (c) counted a second person."""

    def test_an_id_switch_at_the_subjects_place_merges(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            f.step(dict(tid=1, box=LEFT))  # t=0: the subject's box (no tracker boxes: it is not refreshed)
            f.run(20, active=True, ids=(1,))  # 0.2 .. 4.0: id 1 active in place
            f.step(dict(tid=7, box=LEFT), ids=(7,))  # 4.2: id 1 gone, id 7 at the same place
            ev = f.stop()
            ca = f.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "stop")])
        self.assertEqual((ev[-1]["count"], ev[-1]["track_ids"]), (1, [1, 7]))
        self.assertEqual([c["reason"] for c in ca], [None, "merged"])
        self.assertEqual(f.proc.stats(0)["updates"], 0)


class CooldownBoundaryTests(Case):
    """Cooldown: the key stays in cooldown until merge_window_s after the incident's last candidate;
    a candidate before that reopens the incident, one at that time or later opens a new incident with
    a new alarm. Mutant P07 reopened the incident for a candidate exactly at the end of the cooldown.
    (The only candidate is also the last active sample, so the pin holds for the documented
    alternative base of the cooldown too, 15장 한계 3.)"""

    def test_cooldown_ends_exactly_merge_window_s_after_the_last_candidate(self):
        for at, new_incident in ((0.8, False), (1.0, True)):
            with self.subTest(candidate_t=at), tempfile.TemporaryDirectory() as d:
                f = self.feeder(d, release_s=0.2, merge_window_s=1.0)
                f.step(dict(tid=1))  # t=0: alarm; the cooldown runs to 1.0
                while f.t < at - 1e-9:
                    f.step(active=False)  # released at 0.4
                f.step(dict(tid=1, box=FAR_RIGHT))
                ev = f.events()
                ca = f.candidates()
                s = f.proc.stats(0)
                self.assertEqual(ev[1]["t"], 0.4)
                if new_incident:
                    self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), ("alarm", "first")])
                    self.assertNotEqual(ev[2]["event_id"], ev[0]["event_id"])
                    self.assertEqual([c["reason"] for c in ca], [None, None])
                    self.assertEqual(s["incidents_opened"], 2)
                else:
                    self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), ("update", "reopened")])
                    self.assertEqual(ev[2]["event_id"], ev[0]["event_id"])
                    self.assertEqual([c["reason"] for c in ca], [None, "cooldown"])
                    self.assertEqual(s["incidents_opened"], 1)
                self.assertEqual(ev[2]["t"], at)


class SampleAlarmDwellTests(Case):
    """An alarm raised by a sample (confirmed, periodic) has no candidate of its own: its dwell_s is
    the evidence candidate's dwell extrapolated by the incident clock since that candidate. Mutant
    P49 wrote the evidence's dwell unchanged (2.0 instead of 3.0 and 4.0)."""

    def test_confirmed_and_periodic_alarms_extrapolate_the_evidence_dwell(self):
        loiterer = dict(tid=1, dwell=2.0, rule_type=RuleType.LOITERING)
        for cfg, want in ((dict(confirm_s=1.0), [("first", "confirmed", 1.0, 3.0)]),
                          (dict(renotify_s=2.0),
                           [("first", "candidate", 0.0, 2.0), ("renotify", "periodic", 2.0, 4.0)])):
            with self.subTest(**cfg), tempfile.TemporaryDirectory() as d:
                f = self.feeder(d, **cfg)
                f.step(loiterer)  # t=0: a loitering candidate that has dwelt 2.0 s
                f.run(10, active=True, ids=(1,))  # 0.2 .. 2.0, no further candidate
                alarms = f.events("alarm")
                self.assertEqual([(a["notify"], a["cause"], a["t"], a["dwell_s"]) for a in alarms], want)
                self.assertTrue(all(a["type"] == "loitering" and a["evidence_t"] == 0.0 for a in alarms))


if __name__ == "__main__":
    unittest.main()
