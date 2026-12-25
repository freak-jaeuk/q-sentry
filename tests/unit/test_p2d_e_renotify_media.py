"""Decision P2D-03 (B-dedup), processor side.

Every emitted re-notification alarm (new person via a candidate or via the rule state, or
periodic) asks for a snapshot at its evidence sample when the incident has no snapshot request yet
for that sample (the pair (evidence_t, evidence_seq) of the alarm line), and for a clip when that
sample lies outside every clip window already requested for the incident (incident clock). Ids
``<event_id>:snapshot:<n>`` / ``<event_id>:clip:<n>`` (n = 1, 2, ... per incident and kind) and files
``<channel>/<YYYYMMDD>/<event_id>_<n>_snapshot.jpg`` / ``_<n>_clip.mp4`` (the retention product layout).
First alarms are unchanged; an alarm the hourly cap holds back asks for nothing."""

import tempfile
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import MediaKind
from tests.unit.test_events import FAR_RIGHT, LEFT, FakeMedia, Harness, shifted
from tests.unit.test_events_adversarial import Feed
from tests.unit.test_events_p2fix_a_newcomers import IDFREE

DAY = "20261126"


class Case(unittest.TestCase):
    def harness(self, d, **kw) -> Harness:
        h = Harness(d, **kw)
        self.addCleanup(h.log.close)
        return h

    def feed(self, d, **kw) -> Feed:
        f = Feed(d, **kw)
        self.addCleanup(f.log.close)
        return f

    @staticmethod
    def ids(media):
        return [r.request_id for r in media.requests]


class NewPersonMediaTests(Case):
    def _newcomer_at(self, d, t_new, **cfg):
        """Person 1 (LEFT) alarms at 0 s and stays; person 2 (FAR_RIGHT) brings a candidate at ``t_new``."""
        media = FakeMedia()
        h = self.harness(d, media=media, renotify_new_person=True, **cfg)
        h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})
        n = int(round(t_new / 0.2)) - 1
        h.run(n, active=True, ids=(1,), track_boxes={1: LEFT})
        h.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True, track_boxes={1: LEFT, 2: FAR_RIGHT})
        return h, media

    def test_newcomer_outside_the_first_clip_gets_its_own_snapshot_and_clip(self):
        with tempfile.TemporaryDirectory() as d:
            h, media = self._newcomer_at(d, 25.0)
            alarms = h.events("alarm")
        eid = alarms[0]["event_id"]
        re = alarms[1]
        self.assertEqual((re["notify"], re["cause"], re["t"], re["evidence_t"], re["evidence_seq"]),
                         ("renotify", "new_person", 25.0, 25.0, 125))
        self.assertEqual(self.ids(media), [f"{eid}:snapshot", f"{eid}:clip", f"{eid}:snapshot:1", f"{eid}:clip:1"])
        snap, clip = media.requests[2:]
        self.assertEqual((snap.kind, snap.t_s, snap.pts, snap.seq), (MediaKind.SNAPSHOT, 25.0, 25 * 90000, 125))
        self.assertEqual((snap.boxes, snap.labels), ((FAR_RIGHT,), ("person",)))  # the newcomer, as on the line
        self.assertEqual(snap.rel_path, f"cam1/{DAY}/{eid}_1_snapshot.jpg")
        self.assertEqual((clip.kind, clip.t_s, clip.pts, clip.seq), (MediaKind.CLIP, 25.0, 25 * 90000, 125))
        self.assertEqual((clip.t_s - clip.pre_s, clip.t_s + clip.post_s), (15.0, 45.0))
        self.assertEqual(clip.rel_path, f"cam1/{DAY}/{eid}_1_clip.mp4")
        self.assertEqual(h.proc.stats(0)["media_requested"], 4)

    def test_newcomer_inside_the_first_clip_gets_a_snapshot_only(self):
        with tempfile.TemporaryDirectory() as d:
            h, media = self._newcomer_at(d, 5.0)
            eid = h.events("alarm")[0]["event_id"]
        self.assertEqual(self.ids(media), [f"{eid}:snapshot", f"{eid}:clip", f"{eid}:snapshot:1"])
        self.assertEqual(media.requests[2].t_s, 5.0)

    def test_a_capped_renotify_asks_for_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            h, media = self._newcomer_at(d, 25.0, max_alarms_per_hour=1)
            s = h.proc.stats(0)
            self.assertEqual(len(h.events("alarm")), 1)
        self.assertEqual(len(media.requests), 2)
        self.assertEqual((s["rate_capped"], s["media_requested"]), (1, 2))

    def test_two_candidates_of_one_sample_share_the_first_alarms_media(self):
        # A known consequence of P2D-03: the first opens and alarms, the second brings a new person in the
        # same sample: the same evidence sample, so the renotify asks for nothing of its own
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_new_person=True)
            h.step(dict(tid=1, box=LEFT), dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True,
                   track_boxes={1: LEFT, 2: FAR_RIGHT})
            alarms = h.events("alarm")
        self.assertEqual([(a["notify"], a["cause"]) for a in alarms], [("first", "candidate"),
                                                                       ("renotify", "new_person")])
        eid = alarms[0]["event_id"]
        self.assertEqual(self.ids(media), [f"{eid}:snapshot", f"{eid}:clip"])
        self.assertEqual(media.requests[0].boxes, (LEFT,))

    def test_rule_state_renotify_asks_for_a_snapshot_of_the_current_sample(self):
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            f = self.feed(d, media=media, renotify_new_person=True)
            f.step(dict(IDFREE, tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
            f.run(4, active=True, ids=(1,), boxes={1: LEFT}, seen={1})
            f.step(active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})  # t=1.0, seq 5
            alarms = f.events("alarm")
        eid = alarms[0]["event_id"]
        self.assertEqual((alarms[1]["cause"], alarms[1]["candidate_id"]), ("new_person", None))
        self.assertEqual(self.ids(media), [f"{eid}:snapshot", f"{eid}:clip", f"{eid}:snapshot:1"])
        snap = media.requests[2]
        self.assertEqual((snap.t_s, snap.pts, snap.seq), (1.0, None, 5))  # RuleOutput has no PTS
        self.assertEqual(snap.boxes, (FAR_RIGHT,))
        self.assertTrue(all(label == "" for label in snap.labels))  # no classes known for a state track
        self.assertEqual(snap.rel_path, f"cam1/{DAY}/{eid}_1_snapshot.jpg")

    def test_rule_state_renotify_outside_the_first_clip_gets_a_clip(self):
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            f = self.feed(d, media=media, renotify_new_person=True, clip_pre_s=2.0, clip_post_s=3.0)
            f.step(dict(IDFREE, tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
            f.run(24, active=True, ids=(1,), boxes={1: LEFT}, seen={1})
            f.step(active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})  # t=5.0, seq 25
            eid = f.events("alarm")[0]["event_id"]
        self.assertEqual(self.ids(media), [f"{eid}:snapshot", f"{eid}:clip", f"{eid}:snapshot:1", f"{eid}:clip:1"])
        clip = media.requests[3]
        self.assertEqual((clip.t_s, clip.pts, clip.seq, clip.pre_s, clip.post_s), (5.0, None, 25, 2.0, 3.0))


class PeriodicMediaTests(Case):
    def test_periodic_alarms_ask_only_for_new_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_s=10.0, release_s=30.0)
            h.step(dict(tid=1, box=LEFT))  # t=0: first alarm, clip window [-10, 20)
            h.run(19, active=True, ids=(1,))
            moved = shifted(LEFT, 30.0)
            h.step(dict(tid=1, box=moved))  # t=4.0 (seq 20): merged
            h.run(89, active=True, ids=(1,))  # periodic at 10.0 (evidence 4.0) and 20.0 (no candidate since)
            later = shifted(LEFT, 60.0)
            h.step(dict(tid=1, box=later))  # t=22.0 (seq 110): merged, outside the first clip
            h.run(40, active=True, ids=(1,))  # periodic at 30.0 (evidence 22.0)
            alarms = h.events("alarm")
        self.assertEqual([(a["cause"], a["t"], a["evidence_t"]) for a in alarms],
                         [("candidate", 0.0, 0.0), ("periodic", 10.0, 4.0), ("periodic", 20.0, 4.0),
                          ("periodic", 30.0, 22.0)])
        eid = alarms[0]["event_id"]
        self.assertEqual(self.ids(media), [f"{eid}:snapshot", f"{eid}:clip", f"{eid}:snapshot:1",
                                           f"{eid}:snapshot:2", f"{eid}:clip:1"])
        s1, s2, c1 = media.requests[2:]
        self.assertEqual((s1.t_s, s1.seq, s1.pts, s1.boxes, s1.labels), (4.0, 20, 4 * 90000, (moved,), ("person",)))
        self.assertEqual(s1.rel_path, f"cam1/{DAY}/{eid}_1_snapshot.jpg")
        self.assertEqual((s2.t_s, s2.seq, s2.boxes), (22.0, 110, (later,)))
        self.assertEqual(s2.rel_path, f"cam1/{DAY}/{eid}_2_snapshot.jpg")
        # the clip of the periodic alarm still ends clip_post_s after it (K02 lateness 8 s)
        self.assertEqual((c1.t_s, c1.seq, c1.pre_s, c1.post_s), (22.0, 110, 10.0, 28.0))
        self.assertEqual(c1.rel_path, f"cam1/{DAY}/{eid}_1_clip.mp4")

    def test_periodic_without_a_candidate_since_the_first_alarm_asks_for_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_s=10.0, release_s=30.0)
            h.step(dict(tid=1))
            h.run(150, active=True, ids=(1,))  # periodic at 10, 20, 30: evidence still the first sample
            self.assertEqual(len(h.events("alarm")), 4)
        self.assertEqual(len(media.requests), 2)

    def test_live_periodic_with_evidence_older_than_the_ring_is_still_requested(self):
        # A known consequence of P2D-03 (no guard): the request is made with the old evidence; a live media
        # worker whose ring no longer holds it answers FAILED.
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, live=True, media=media, renotify_s=30.0, release_s=60.0)
            h.step(dict(tid=1, box=LEFT))
            h.run(24, active=True, ids=(1,))
            h.step(dict(tid=1, box=shifted(LEFT, 20.0)))  # t=5.0: merged
            h.run(126, active=True, ids=(1,))  # periodic at 30.0: evidence 25 s old
            alarms = h.events("alarm")
        self.assertEqual([(a["cause"], a["t"]) for a in alarms], [("candidate", 0.0), ("periodic", 30.0)])
        eid = alarms[0]["event_id"]
        self.assertEqual(self.ids(media), [f"{eid}:snapshot", f"{eid}:clip", f"{eid}:snapshot:1"])
        self.assertEqual(media.requests[2].t_s, 5.0)


class ClipWindowTests(Case):
    """The clip-window details of P2D-03: windows on the incident clock, their end
    including the K02 lateness of their request, the end exclusive, and a clip always covering its
    own evidence sample (also with clip_pre_s = clip_post_s = 0)."""

    @staticmethod
    def suffixes(media):
        """Request ids without the event id: 'snapshot', 'clip', 'snapshot:1', ..."""
        return [r.request_id.split(":", 1)[1] for r in media.requests]

    def test_windows_are_on_the_incident_clock_across_a_timeline_reset(self):
        # first alarm at 0 (window [-10, 20) on the incident clock); the stream restarts 25.2 s later
        # by the wall clock (media time back to 0.2, incident clock 30.0): the newcomer's evidence lies
        # outside the window although its media time (0.2) lies inside [-10, 20)
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_new_person=True)
            h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})
            h.run(24, active=True, ids=(1,), track_boxes={1: LEFT})  # to 4.8
            h.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True, t=0.2, wall=30.0,
                   track_boxes={1: LEFT, 2: FAR_RIGHT})
            self.assertEqual(h.proc.stats(0)["timeline_resets"], 1)
            alarms = h.events("alarm")
        self.assertEqual([(a["cause"], a["t"]) for a in alarms], [("candidate", 0.0), ("new_person", 0.2)])
        self.assertEqual(self.suffixes(media), ["snapshot", "clip", "snapshot:1", "clip:1"])
        self.assertEqual(media.requests[3].t_s, 0.2)

    def test_the_window_end_includes_the_lateness_of_the_first_clip(self):
        # confirmed at 4.0 with evidence 0.0: the first clip's post_s is 20 + 4, its window [-10, 24);
        # a newcomer at 22 lies inside it: a snapshot only
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_new_person=True, confirm_s=4.0)
            h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})
            h.run(109, active=True, ids=(1,), track_boxes={1: LEFT})  # to 21.8
            h.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True, track_boxes={1: LEFT, 2: FAR_RIGHT})
            alarms = h.events("alarm")
        self.assertEqual([(a["cause"], a["t"], a["evidence_t"]) for a in alarms],
                         [("confirmed", 4.0, 0.0), ("new_person", 22.0, 22.0)])
        self.assertEqual((media.requests[1].pre_s, media.requests[1].post_s), (10.0, 24.0))
        self.assertEqual(self.suffixes(media), ["snapshot", "clip", "snapshot:1"])

    def test_the_window_end_is_exclusive(self):
        # a newcomer at exactly 20.0 lies outside [-10, 20): it gets a clip
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_new_person=True)
            h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})
            h.run(99, active=True, ids=(1,), track_boxes={1: LEFT})  # to 19.8
            h.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True, track_boxes={1: LEFT, 2: FAR_RIGHT})
        self.assertEqual(self.suffixes(media), ["snapshot", "clip", "snapshot:1", "clip:1"])
        self.assertEqual(media.requests[-1].t_s, 20.0)

    def test_a_zero_length_clip_still_covers_its_own_sample(self):
        # clip_pre_s = clip_post_s = 0 gives the empty window [0, 0); periodic alarms at 2, 4 and 6
        # whose evidence is still the first sample ask for nothing (a window always covers its own evidence sample)
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_s=2.0, release_s=30.0, clip_pre_s=0.0, clip_post_s=0.0)
            h.step(dict(tid=1, box=LEFT))
            h.run(30, active=True, ids=(1,))
            alarms = h.events("alarm")
        self.assertEqual([(a["cause"], a["evidence_t"]) for a in alarms],
                         [("candidate", 0.0), ("periodic", 0.0), ("periodic", 0.0), ("periodic", 0.0)])
        self.assertEqual(self.suffixes(media), ["snapshot", "clip"])
        self.assertEqual((media.requests[1].pre_s, media.requests[1].post_s), (0.0, 0.0))

    def test_a_zero_length_clip_does_not_cover_a_later_sample(self):
        # the own-sample clause covers only that sample: new evidence at 4.0 gets its own clip
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media, renotify_s=2.0, release_s=30.0, clip_pre_s=0.0, clip_post_s=0.0)
            h.step(dict(tid=1, box=LEFT))
            h.run(19, active=True, ids=(1,))
            h.step(dict(tid=1, box=shifted(LEFT, 30.0)))  # t=4.0: merged, the incident's new evidence
            h.run(10, active=True, ids=(1,))  # periodic at 4.0 (evidence 4.0) and 6.0 (the same)
            alarms = h.events("alarm")
        self.assertEqual([(a["cause"], a["t"], a["evidence_t"]) for a in alarms],
                         [("candidate", 0.0, 0.0), ("periodic", 2.0, 0.0), ("periodic", 4.0, 4.0),
                          ("periodic", 6.0, 4.0)])
        self.assertEqual(self.suffixes(media), ["snapshot", "clip", "snapshot:1", "clip:1"])
        self.assertEqual([r.t_s for r in media.requests[2:]], [4.0, 4.0])


class FirstAlarmUnchangedTests(Case):
    def test_first_alarm_requests_keep_their_ids_and_names(self):
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            h = self.harness(d, media=media)
            h.step(dict(tid=1, box=LEFT), t=7.0)
            eid = h.events("alarm")[0]["event_id"]
        snap, clip = media.requests
        self.assertEqual((snap.request_id, snap.rel_path), (f"{eid}:snapshot", f"cam1/{DAY}/{eid}_snapshot.jpg"))
        self.assertEqual((clip.request_id, clip.rel_path), (f"{eid}:clip", f"cam1/{DAY}/{eid}_clip.mp4"))

    def test_numbered_names_are_product_paths(self):
        from qsentry.media import storage

        with tempfile.TemporaryDirectory() as d:
            h, media = NewPersonMediaTests._newcomer_at(self, d, 25.0)
        for r in media.requests:
            self.assertTrue(storage.is_product_path(r.rel_path), r.rel_path)


if __name__ == "__main__":
    unittest.main()
