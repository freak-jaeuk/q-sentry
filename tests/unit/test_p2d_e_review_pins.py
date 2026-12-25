"""Pins of four incident-layer details that the other P2D-03 and P2D-04 tests leave open.

* P2D-04: a candidate that matches an existing subject records its evidence box as that subject's
  last observation (rule (c) then measures its reach from that box, not from an older one).
* P2D-03: the snapshot dedup key and a clip's own-sample key are the pair (evidence_t, evidence
  seq): after a timeline reset that repeats a media time, a new evidence sample still gets its own
  snapshot and clip.
* P2D-03: a clip window has a start bound (``start <= evidence < end`` on the incident clock):
  evidence seen before the window's start (a lost-track candidate with clip_pre_s 0) lies outside
  it and gets its own clip.
* P2D-03: re-notification media are numbered per incident and per kind (``n`` = 1, 2, ... for the
  snapshots and, separately, for the clips): two re-notifications that each ask for both give
  snapshot:1, clip:1, snapshot:2, clip:2 and the matching file names, not one shared count.
"""

import dataclasses
import tempfile
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import RuleOutput, RuleState
from tests.unit.test_events import FAR_RIGHT, LEFT, ORIGIN_NS, FakeMedia, Harness, kinds, make_candidate, shifted

CTX = {"model_id": "m", "model_sha256": "a" * 64, "precision": "f32", "config_sha256": "b" * 64,
       "wall_of": lambda ns: ns + ORIGIN_NS}


class Case(unittest.TestCase):
    def harness(self, d, **kw) -> Harness:
        h = Harness(d, **kw)
        self.addCleanup(h.log.close)
        return h

    @staticmethod
    def suffixes(media):
        return [r.request_id.split(":", 1)[1] for r in media.requests]


class MatchedCandidateObservationTests(Case):
    def test_a_matched_candidate_records_its_evidence_box(self):
        # As test_p2d_e_rule_c's test_a_candidates_observation_time_is_its_evidence_sample, but with B1
        # 400 px from LEFT, so that a subject whose matched candidate is NOT recorded as an observation
        # (reach measured from LEFT at 0.0: 150 x 3.5 = 525 px < 700 px) counts the newcomer as new.
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d)
            h.step(dict(tid=1, box=LEFT))
            h.run(9, active=True, ids=(1,))  # to 1.8
            b1 = shifted(LEFT, 400.0)
            c = dataclasses.replace(make_candidate("cam1", 0, h.seq[0], h.t[0], tid=1, box=b1),
                                    evidence_t_s=0.6, evidence_pts=54000, evidence_seq=3)
            h.proc.process(RuleOutput("cam1", 0, h.seq[0], h.t[0], h.t[0], True, False, (c,),
                                      (RuleState("r1", True, True, 1, (1,)),)), CTX)
            h.seq[0], h.t[0] = h.seq[0] + 1, round(h.t[0] + 0.2, 6)  # t=2.0 done
            h.run(4, active=False)  # 2.2 .. 2.8
            h.step(dict(tid=2, box=shifted(b1, 300.0)), ids=(2,))  # t=3.0: 300 px from B1 (reach 435 px)
            ev, ca = h.events(), h.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual([x["reason"] for x in ca], [None, "merged", "merged"])


class SnapshotKeyTests(Case):
    def test_the_same_media_time_after_a_timeline_reset_is_a_new_evidence_sample(self):
        # First alarm at media time 0.2 (seq 0); the stream restarts and a newcomer's evidence is again
        # at media time 0.2, but seq 25 and 25 s later on the incident clock: a new sample (the key is
        # the pair (evidence_t, evidence_seq)).
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_new_person=True)
            h.step(dict(tid=1, box=LEFT), t=0.2, track_boxes={1: LEFT})
            h.run(24, active=True, ids=(1,), track_boxes={1: LEFT})  # to 5.0
            h.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True, t=0.2, wall=30.0,
                   track_boxes={1: LEFT, 2: FAR_RIGHT})
            alarms = h.events("alarm")
        self.assertEqual([(a["cause"], a["evidence_t"], a["evidence_seq"]) for a in alarms],
                         [("candidate", 0.2, 0), ("new_person", 0.2, 25)])
        self.assertEqual(self.suffixes(media), ["snapshot", "clip", "snapshot:1", "clip:1"])


class ClipWindowStartTests(Case):
    def test_evidence_before_the_window_start_lies_outside_it(self):
        # clip_pre_s 0: the first clip's window starts at its evidence (media time 1.0, seq 1); the
        # newcomer's candidate fires at 1.2 with lost-track evidence seen at 0.8 (seq 0), before the
        # window's start: outside the window, so it gets its own clip.
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_new_person=True, clip_pre_s=0.0)
            h.step(active=False, t=0.8)  # seq 0: track 2 seen (no candidate yet)
            h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})  # t=1.0, seq 1: first alarm
            c = dataclasses.replace(make_candidate("cam1", 0, h.seq[0], h.t[0], tid=2, box=FAR_RIGHT),
                                    evidence_t_s=0.8, evidence_pts=72000, evidence_seq=0)
            ctx = dict(CTX, track_boxes={1: LEFT, 2: FAR_RIGHT})
            h.proc.process(RuleOutput("cam1", 0, h.seq[0], h.t[0], h.t[0], True, False, (c,),
                                      (RuleState("r1", True, True, 2, (1, 2)),)), ctx)
            alarms = h.events("alarm")
        self.assertEqual([(a["cause"], a["evidence_t"]) for a in alarms], [("candidate", 1.0), ("new_person", 0.8)])
        self.assertEqual(self.suffixes(media), ["snapshot", "clip", "snapshot:1", "clip:1"])
        self.assertEqual((media.requests[3].t_s, media.requests[3].pre_s), (0.8, 0.0))


class PerKindNumberingTests(Case):
    def test_each_kind_counts_from_one(self):
        # clip_pre_s = clip_post_s = 0: every new evidence sample lies outside the earlier clips, so
        # each periodic alarm with new evidence asks for a snapshot and a clip.
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_s=2.0, release_s=30.0, clip_pre_s=0.0, clip_post_s=0.0)
            h.step(dict(tid=1, box=LEFT))  # t=0: first alarm
            h.run(19, active=True, ids=(1,))
            h.step(dict(tid=1, box=shifted(LEFT, 30.0)))  # t=4.0: merged, new evidence
            h.run(19, active=True, ids=(1,))
            h.step(dict(tid=1, box=shifted(LEFT, 60.0)))  # t=8.0: merged, new evidence
            h.run(3, active=True, ids=(1,))
            alarms = h.events("alarm")
        eid = alarms[0]["event_id"]
        self.assertLessEqual({4.0, 8.0}, {a["evidence_t"] for a in alarms if a["cause"] == "periodic"})
        got = [(r.request_id.split(":", 1)[1], r.rel_path.rsplit("/", 1)[1]) for r in media.requests]
        self.assertEqual(got, [("snapshot", f"{eid}_snapshot.jpg"), ("clip", f"{eid}_clip.mp4"),
                               ("snapshot:1", f"{eid}_1_snapshot.jpg"), ("clip:1", f"{eid}_1_clip.mp4"),
                               ("snapshot:2", f"{eid}_2_snapshot.jpg"), ("clip:2", f"{eid}_2_clip.mp4")])


if __name__ == "__main__":
    unittest.main()
