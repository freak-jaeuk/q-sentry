"""Fix round 2, G01 (P2R-05, review point A:A-1): an ID-free newcomer who joins a pending incident.

With ``confirm_s`` > 0 the sample that confirms an ID-free incident counts the people its rule
state lists (via 'state') before the alarm, so the alarm's ``persons`` has them. Before this fix no
line carried their boxes, so the evaluation read such a person as a plain FN (missed_suppressed 0;
the key was named missed_merging before P2D-15), while the track trigger in the same scene writes
the person's suppressed 'pending' candidate (missed_suppressed 1). Now the processor writes one ``update`` line (cause ``new_person``, via
``state``, K07 keys) for them right after the confirmed alarm, with no re-notification and no
second alarm. A confirmed alarm that the hourly cap holds back (a silent incident) still writes
nothing: that case stays a plain FN (how to count rate-capped incidents is an
open question)."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.integration.test_p2fix_merge import P_A, P_B, _Clock, _Result, lines
from tests.unit.test_events import FAR_RIGHT, LEFT
from tests.unit.test_events_p2fix_a_newcomers import IDFREE, NEW_PERSON_KEYS, Case, kinds
from qsentry.common.types import Detections
from qsentry.eval import build_report, evaluate, read_run
from qsentry.eval.gt import parse_gt
from qsentry.events import EventLog, EventProcessor, EventsConfig, make_context
from qsentry.rules import ChannelRules, parse_channel_rules, parse_schedules
from qsentry.track import ChannelTracker, TrackerConfig


def run_scene(d: Path, trigger: str, **cfg) -> tuple[Path, Path]:
    """Real tracker, rules and incident layer (video-clock mode): A enters at 10 s, B at 11 s, both
    leave at 20 s; ``confirm_s`` 3 by default, so B enters while the incident is pending."""
    raw = {"zones": [{"id": "z1", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}],
           "rules": [{"id": "r1", "type": "intrusion", "zone": "z1", "trigger": trigger}]}
    rules = ChannelRules("c1", 0, parse_channel_rules(raw, parse_schedules({}), "channels[0]"))
    tracker = ChannelTracker(TrackerConfig())
    cfg.setdefault("confirm_s", 3.0)
    log = EventLog(d, False)
    proc = EventProcessor(["c1"], EventsConfig(snapshot=False, clip=False, **cfg), log, None, live=False)
    for k in range(121):
        t = round(k * 0.2, 6)
        boxes = ([P_A] if 10.0 - 1e-9 <= t < 20.0 else []) + ([P_B] if 11.0 - 1e-9 <= t < 20.0 else [])
        det = Detections(np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), 0.9, np.float32),
                         np.zeros(len(boxes), np.int16))
        report = tracker.update(det, t, int(round(t * 90000)))
        out = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=1000, src_h=1000,
                           detections=det, tracks=report, observed=True, t_capture_ns=int(round(t * 1e9)))
        proc.process(out, make_context(_Result(report), _Clock()))
    proc.stop()
    log.close()
    return d / "events.jsonl", d / "candidates.jsonl"


def intrusion_block(ev_path: Path, c_path: Path) -> dict:
    gt = parse_gt({"version": 1, "clips": [{"channel": "c1", "duration_s": 24.0, "normal": False, "events": [
        {"id": "A", "type": "intrusion", "zone": "z1", "t_on": 10.0, "t_off": 20.0,
         "boxes": [{"t": 10.0, "box": list(P_A)}, {"t": 20.0, "box": list(P_A)}]},
        {"id": "B", "type": "intrusion", "zone": "z1", "t_on": 11.0, "t_off": 20.0,
         "boxes": [{"t": 11.0, "box": list(P_B)}, {"t": 20.0, "box": list(P_B)}]}]}]})
    return build_report(evaluate(gt, [read_run(ev_path, c_path)]))["summary"]["types"]["intrusion"]


class PendingNewcomerEvalTests(unittest.TestCase):
    """The review's scene: B joins while the incident is pending (confirm_s 3)."""

    def test_id_free_trigger_reads_the_pending_newcomer_as_missed_because_of_merging(self):
        with tempfile.TemporaryDirectory() as d:
            ev_path, c_path = run_scene(Path(d), "id_free")
            ev = lines(ev_path)
            block = intrusion_block(ev_path, c_path)
        self.assertEqual([(e["kind"], e.get("cause")) for e in ev if e["kind"] in ("alarm", "update")],
                         [("alarm", "confirmed"), ("update", "new_person")])
        alarm, update = [e for e in ev if e["kind"] in ("alarm", "update")]
        self.assertEqual((alarm["persons"], update["count"], update["via"], update["new_persons"]), (2, 2, "state", 1))
        self.assertEqual((update["t"], update["evidence_t"], update["seq"]), (alarm["t"], alarm["t"], alarm["seq"]))
        self.assertEqual(update["boxes"], [list(P_B)])
        self.assertEqual((block["tp"], block["fn"], block["missed_suppressed"]), (1, 1, 1))  # before the fix: 0
        self.assertEqual(block["missed_suppressed_by_reason"], {"merged": 1})
        self.assertEqual(block["missed_merged_into_alarm"], 1)  # the confirmed incident has the alarm line

    def test_track_trigger_twin_is_unchanged(self):
        # B's own candidate is suppressed 'pending' (candidates.jsonl): no update line at confirmation
        with tempfile.TemporaryDirectory() as d:
            ev_path, c_path = run_scene(Path(d), "track")
            ev = lines(ev_path)
            block = intrusion_block(ev_path, c_path)
        self.assertEqual([e["kind"] for e in ev], ["alarm", "end"])
        self.assertEqual((block["tp"], block["fn"], block["missed_suppressed"]), (1, 1, 1))
        self.assertEqual(block["missed_suppressed_by_reason"], {"pending": 1})
        self.assertEqual(block["missed_merged_into_alarm_by_reason"], {"pending": 1})  # merged, then confirmed

    def test_video_clock_output_is_byte_identical_across_reruns(self):
        digests = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as d:
                paths = run_scene(Path(d), "id_free")
                digests.append(tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths))
        self.assertEqual(digests[0], digests[1])


class PendingNewcomerLineTests(Case):
    """The line itself (K07 keys) from synthetic rule outputs (tests.unit.test_events_p2fix_a_newcomers)."""

    def confirm_with_b(self, f):
        """A alone at 0.0-0.4 s after the opening (pending, confirm_s 1), B (track 2) from 0.6 s;
        confirmed at 1.0 s."""
        self.a_alone(f, n=2)
        both = dict(active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
        before = len(f.events())
        f.run(2, **both)  # 0.6, 0.8: pending, no line
        self.assertEqual(len(f.events()), before)
        f.run(1, **both)  # 1.0: confirmed with B
        return both

    def test_the_confirming_sample_writes_one_state_update_after_the_alarm(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, confirm_s=1.0, renotify_new_person=True)
            both = self.confirm_with_b(f)
            f.run(5, **both)  # B stays: never counted again
            f.run(26, active=False, boxes={}, seen=set())
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("end", "released")])
        alarm, update, end = ev
        self.assertEqual((alarm["cause"], alarm["t"], alarm["persons"]), ("confirmed", 1.0, 2))
        self.assertEqual(list(update), NEW_PERSON_KEYS)
        self.assertEqual(update, {
            "kind": "update", "event_id": alarm["event_id"], "ch": "cam1", "t": 1.0, "count": 2, "dup_count": 0,
            "track_ids": [1, 2], "seq": 5, "cause": "new_person", "new_persons": 1, "zone_count": 2, "zone": "z1",
            "rule": "r1", "type": "intrusion", "boxes": [list(FAR_RIGHT)], "new_track_ids": [2], "evidence_t": 1.0,
            "via": "state"})
        self.assertEqual((end["count"], end["track_ids"]), (2, [1, 2]))
        s = f.proc.stats(0)
        # renotify_new_person is set, yet no re-notification: the confirmed alarm already counts B
        self.assertEqual((s["updates"], s["alarms"], s["alarms_first"], s["alarms_renotify"]), (1, 1, 1, 0))

    def test_several_newcomers_share_one_line(self):
        third = (600.0, 300.0, 660.0, 450.0)
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, confirm_s=1.0)
            self.a_alone(f, n=2)
            f.run(3, active=True, ids=(1, 2, 3), boxes={1: LEFT, 2: FAR_RIGHT, 3: third}, seen={1, 2, 3})
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person")])
        self.assertEqual((ev[0]["persons"], ev[1]["count"], ev[1]["new_persons"]), (3, 3, 2))
        self.assertEqual((ev[1]["new_track_ids"], ev[1]["boxes"]), ([2, 3], [list(FAR_RIGHT), list(third)]))

    def test_a_confirmation_without_newcomers_writes_no_update(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, confirm_s=1.0)
            self.a_alone(f, n=8)
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual(f.proc.stats(0)["updates"], 0)

    def test_a_capped_confirmation_writes_nothing_for_the_newcomers(self):
        # one alarm per hour, spent by an earlier incident: the confirmed alarm is capped (silent
        # incident), so B stays without a line (documented: a plain FN for the evaluation)
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, confirm_s=1.0, max_alarms_per_hour=1, merge_window_s=0.0, release_s=0.0)
            f.step(dict(tid=9, box=LEFT, rule="r1"), boxes={9: LEFT}, seen={9})  # pending
            f.run(5, active=True, ids=(9,), boxes={9: LEFT}, seen={9})  # confirmed at 1.0: alarm 1 of 1
            f.step(active=False)  # released
            self.confirm_with_b(f)  # the second incident is confirmed, capped
            f.run(3, active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
            ev = f.events()
        self.assertEqual(kinds(ev), [("alarm", "first"), ("end", "released"), ("channel", "noisy")])
        self.assertEqual(f.proc.stats(0)["updates"], 0)

    def test_a_pending_candidate_newcomer_needs_no_state_line(self):
        # the track trigger: B's candidate (suppressed 'pending') is its evidence, so the confirming
        # sample has no state newcomer and writes no update line
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, confirm_s=1.0)
            f.step(dict(tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
            f.run(2, active=True, ids=(1,), boxes={1: LEFT}, seen={1})
            f.step(dict(tid=2, box=FAR_RIGHT), active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
            f.run(3, active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
            ev, ca = f.events(), f.candidates()
        self.assertEqual(kinds(ev), [("alarm", "first")])
        self.assertEqual(ev[0]["persons"], 2)
        self.assertEqual([(c["track_ids"], c["reason"]) for c in ca], [([1], "pending"), ([2], "pending")])


if __name__ == "__main__":
    unittest.main()
