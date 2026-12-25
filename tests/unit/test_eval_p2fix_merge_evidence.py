"""P2 fix round, eval side of 'missed because of merging' (MUST-05 AC2).

* P2R-05 / K07: an ``update`` line with cause ``new_person``, a ``type`` and the newcomers' ``boxes``
  is merge evidence like a suppressed 'merged' candidate; without those keys it is none. A GT event
  is explained once, and a ``via: candidate`` line does not repeat its candidates.jsonl line.
* P2R-45 / K02: a suppressed candidate line's boxes are box-tested at its ``evidence_t``.
* P2R-50: ``missed_merged_into_alarm`` counts only the FNs whose record's incident has an alarm
  line; ``missed_suppressed`` keeps its documented meaning (every suppression reason).

The JSONL lines are written by hand from the contract text (K02, K07), not from the incident layer's
code; the P2R-50 cases run the real EventProcessor as test_eval_contract does.
"""

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import Candidate, RuleOutput, RuleState, RuleType, Trigger
from qsentry.eval import InputError, SuppressedRecord, build_report, evaluate, format_text, read_run
from tests.unit.test_eval_support import P1, P2, P3, alarm_line, cand_line, clip, ev, gt, person, write_jsonl

try:
    from qsentry.events import EventLog, EventProcessor, EventsConfig
except ImportError:  # pragma: no cover - only without the incident layer
    EventProcessor = None

# The keys K07 adds to update new_person lines; an older file has none of them.
NEW_KEYS = ("type", "boxes", "new_track_ids", "evidence_t", "via")


def update_line(t: float, *, boxes=(P2,), via: str = "state", evidence_t: float | None = None,
                event_id: str = "inc-A", ch: str = "c1", cause: str = "new_person", **extra) -> dict:
    """An update new_person line with the keys of K07 (newcomer track 2 joins incident inc-A)."""
    d = {"kind": "update", "event_id": event_id, "ch": ch, "t": t, "count": 2, "dup_count": 0, "track_ids": [1, 2],
         "seq": int(round(t * 5)), "cause": cause, "new_persons": len(boxes), "zone_count": 2, "zone": "z1",
         "rule": "r1", "type": "intrusion", "boxes": [list(b) for b in boxes], "new_track_ids": [2],
         "evidence_t": t if evidence_t is None else evidence_t, "via": via}
    d.update(extra)
    return d


def old_style(line: dict) -> dict:
    return {k: v for k, v in line.items() if k not in NEW_KEYS}


def end_line(t: float, event_id: str = "inc-A", ch: str = "c1") -> dict:
    return {"kind": "end", "event_id": event_id, "ch": ch, "t": t, "reason": "released", "dup_count": 1,
            "duration_s": t - 10.0}


def cand(t: float, *, suppressed: bool = True, reason: str | None = "merged", event_id: str = "inc-A", boxes=(P1,),
         **extra) -> dict:
    d = cand_line(t, boxes=boxes, suppressed=suppressed, reason=reason)
    d["event_id"] = event_id
    d.update(extra)
    return d


A_THEN_B = [ev("A", 10.0, 20.0, boxes=person(P1)), ev("B", 12.0, 20.0, boxes=person(P2))]


class _Files(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def report(self, events, cands=None, events_of_clip=A_THEN_B):
        ev_path = write_jsonl(self.d / "events.jsonl", events)
        c_path = None if cands is None else write_jsonl(self.d / "candidates.jsonl", cands)
        run = read_run(ev_path, c_path)
        report = build_report(evaluate(gt(clip("c1", events_of_clip)), [run]))
        return report, run

    @staticmethod
    def block(report) -> dict:
        return report["summary"]["types"]["intrusion"]

    @staticmethod
    def missed_by(report) -> dict:
        return {e["id"]: e.get("missed_by") for e in report["clips"][0]["events"]}


class UpdateLineMergeEvidenceTests(_Files):
    """K07: 'A at 10 s alarmed, B at 12 s only in an update new_person line gives missed_suppressed 1;
    the same file without boxes gives 0.'"""

    def lines(self, update: dict) -> list[dict]:
        return [alarm_line(10.0, boxes=[P1], event_id="inc-A"), update, end_line(25.0)]

    def test_newcomer_only_in_an_update_line_is_missed_because_of_merging(self):
        for cands in (None, [cand(10.0, suppressed=False)]):  # with and without the candidates file
            report, run = self.report(self.lines(update_line(12.0)), cands)
            b = self.block(report)
            self.assertEqual((b["tp"], b["fp"], b["fn"], b["duplicates"]), (1, 0, 1, 0), cands)
            self.assertEqual((b["missed_suppressed"], b["missed_suppressed_by_reason"]), (1, {"merged": 1}), cands)
            self.assertEqual((b["missed_merged_into_alarm"], b["missed_merged_into_alarm_by_reason"]),
                             (1, {"merged": 1}))
            self.assertEqual(self.missed_by(report)["B"],
                             {"run": 1, "line": 2, "t": 12.0, "reason": "merged", "iou": 1.0, "source": "events",
                              "event_id": "inc-A", "into_alarm": True})
            self.assertIsNone(self.missed_by(report)["A"])  # a TP has no missed_by
            self.assertEqual(len(run.merge_updates), 1)
            self.assertEqual(report["inputs"]["runs"][0]["merge_updates"], 1)
            self.assertEqual(report["inputs"]["runs"][0]["suppressed_candidates"], 0)

    def test_the_same_file_without_boxes_is_no_evidence(self):
        report, run = self.report(self.lines(old_style(update_line(12.0))), [cand(10.0, suppressed=False)])
        b = self.block(report)
        self.assertEqual((b["tp"], b["fn"], b["missed_suppressed"], b["missed_suppressed_by_reason"]), (1, 1, 0, {}))
        self.assertIsNone(self.missed_by(report)["B"])
        self.assertEqual(run.merge_updates, [])
        self.assertEqual(run.kinds, {"alarm": 1, "update": 1, "end": 1})

    def test_other_update_lines_are_no_evidence(self):
        cases = {
            "cause reopened": update_line(12.0, cause="reopened"),
            "no cause": {k: v for k, v in update_line(12.0).items() if k != "cause"},
            "no type": {k: v for k, v in update_line(12.0).items() if k != "type"},
            "type null": update_line(12.0, type=None),
            "empty boxes": update_line(12.0, boxes=()),
            "boxes null": dict(update_line(12.0), boxes=None),
        }
        for name, line in cases.items():
            report, run = self.report(self.lines(line))
            self.assertEqual(self.block(report)["missed_suppressed"], 0, name)
            self.assertEqual(run.merge_updates, [], name)

    def test_boxes_are_tested_at_evidence_t(self):
        # B ran from P2 (12.0 s) to P3 (12.4 s); the newcomer's box P2 was seen at 12.0
        runner = [{"t": 12.0, "box": list(P2)}, {"t": 12.4, "box": list(P3)}, {"t": 20.0, "box": list(P3)}]
        clip_events = [ev("A", 10.0, 20.0, boxes=person(P1)), ev("B", 12.0, 20.0, boxes=runner)]
        report, _ = self.report(self.lines(update_line(12.4, via="candidate", evidence_t=12.0)), None, clip_events)
        self.assertEqual(self.block(report)["missed_suppressed"], 1)
        report, _ = self.report(self.lines(update_line(12.4, via="candidate", evidence_t=12.4)), None, clip_events)
        self.assertEqual(self.block(report)["missed_suppressed"], 0)  # P2 against P3

    def test_a_via_candidate_line_does_not_repeat_its_candidate(self):
        # Two GT people stand together (B and B2, same box): one newcomer was merged, so one GT event
        # is explained. The via-candidate update line repeats the candidates.jsonl line of that
        # newcomer: with the candidates file it is not used a second time.
        clip_events = A_THEN_B + [ev("B2", 12.5, 20.0, boxes=person(P2, name="b2"))]
        events = self.lines(update_line(12.2, via="candidate"))
        cands = [cand(10.0, suppressed=False), cand(12.2, boxes=[P2], reason="merged")]
        report, run = self.report(events, cands, clip_events)
        b = self.block(report)
        self.assertEqual((b["fn"], b["missed_suppressed"], b["missed_suppressed_by_reason"]), (2, 1, {"merged": 1}))
        self.assertEqual(self.missed_by(report)["B"]["source"], "candidates")
        self.assertIsNone(self.missed_by(report)["B2"])
        self.assertEqual(run.merge_updates, [])
        report, run = self.report(events, None, clip_events)  # events.jsonl alone: the update line is the evidence
        self.assertEqual((self.block(report)["missed_suppressed"], self.missed_by(report)["B"]["source"]), (1, "events"))
        self.assertIsNone(self.missed_by(report)["B2"])

    def test_a_gt_event_explained_by_a_candidate_is_counted_once(self):
        events = self.lines(update_line(12.0, via="state"))
        cands = [cand(10.0, suppressed=False), cand(12.2, boxes=[P2], reason="merged")]
        report, run = self.report(events, cands)
        b = self.block(report)
        self.assertEqual((b["fn"], b["missed_suppressed"], b["missed_merged_into_alarm"]), (1, 1, 1))
        self.assertEqual(self.missed_by(report)["B"]["source"], "candidates")  # candidates first
        self.assertEqual(len(run.merge_updates), 1)  # read, but not needed for B

    def test_a_renotified_newcomer_is_a_true_positive(self):
        events = [alarm_line(10.0, boxes=[P1], event_id="inc-A"), update_line(12.0),
                  alarm_line(12.0, boxes=[P2], event_id="inc-A", notify="renotify", evidence_t=12.0), end_line(25.0)]
        b = self.block(self.report(events)[0])
        self.assertEqual((b["tp"], b["fn"], b["missed_suppressed"]), (2, 0, 0))

    def test_a_malformed_evidence_line_names_file_and_line(self):
        cases = [(dict(update_line(12.0), boxes="P2"), "'boxes' must be a list"),
                 (dict(update_line(12.0), ch=""), "'ch' must be a non-empty string"),
                 (dict(update_line(12.0), evidence_t="12"), "'evidence_t' must be a finite number"),
                 (dict(update_line(12.0), via=3), "'via' must be a string or null")]
        for line, needle in cases:
            path = write_jsonl(self.d / "events.jsonl", self.lines(line))
            with self.assertRaises(InputError, msg=needle) as cm:
                read_run(path)
            self.assertIn(f"{path}:2: {needle}", str(cm.exception))
            run = read_run(path, skip_bad_lines=True)
            self.assertEqual((len(run.alarms), run.merge_updates, run.bad_line_count), (1, [], 1))


class SuppressedCandidateBoxTimeTests(_Files):
    """K02: a suppressed candidate whose subject was not observed in the firing sample carries the
    boxes seen at ``evidence_t``; the window uses its firing time ``t``, the box test ``evidence_t``."""

    # B was at P2 at 8.8 s and ran to P3 by 10.2 s, when the lost track's candidate fired with P2
    RUNNER = [{"t": 8.8, "box": list(P2)}, {"t": 10.2, "box": list(P3)}, {"t": 20.0, "box": list(P3)}]
    CLIP = [ev("A", 8.0, 20.0, boxes=person(P1)), ev("B", 8.8, 20.0, boxes=RUNNER)]

    def files(self, **evidence):
        events = [alarm_line(8.4, boxes=[P1], event_id="inc-A"), end_line(25.0)]
        cands = [cand(8.4, suppressed=False), cand(10.2, boxes=[P2], reason="merged", **evidence)]
        return events, cands

    def test_box_test_at_evidence_t(self):
        report, run = self.report(*self.files(evidence_t=8.8), events_of_clip=self.CLIP)
        b = self.block(report)
        self.assertEqual((b["tp"], b["fn"], b["missed_suppressed"], b["missed_suppressed_by_reason"]),
                         (1, 1, 1, {"merged": 1}))
        missed = self.missed_by(report)["B"]
        self.assertEqual((missed["t"], missed["iou"], missed["source"]), (10.2, 1.0, "candidates"))
        (s,) = run.suppressed
        self.assertEqual((s.t, s.evidence_t, s.box_t, s.event_id, s.alarmed), (10.2, 8.8, 8.8, "inc-A", True))

    def test_without_evidence_t_the_boxes_are_at_t(self):
        report, run = self.report(*self.files(), events_of_clip=self.CLIP)
        self.assertEqual(self.block(report)["missed_suppressed"], 0)  # P2 against B's box P3 at 10.2
        self.assertEqual((run.suppressed[0].evidence_t, run.suppressed[0].box_t), (None, 10.2))

    def test_records_built_without_the_new_fields(self):
        s = SuppressedRecord(1, 3, "c1", "intrusion", "z1", 5.0)
        self.assertEqual((s.box_t, s.evidence_t, s.event_id, s.alarmed, s.source), (5.0, None, None, False, "candidates"))

    def test_a_bad_evidence_t_names_the_line(self):
        events, cands = self.files(evidence_t="8.8")
        ev_path = write_jsonl(self.d / "events.jsonl", events)
        c_path = write_jsonl(self.d / "candidates.jsonl", cands)
        with self.assertRaises(InputError) as cm:
            read_run(ev_path, c_path)
        self.assertIn(f"{c_path}:2: 'evidence_t' must be a finite number", str(cm.exception))


def _cand(seq: int, t: float, track: int, box) -> Candidate:
    return Candidate(channel_id="cam01", channel_idx=0, seq=seq, pts=int(round(t * 90000)), t_s=t, rule_id="r1",
                     rule_type=RuleType.INTRUSION, zone_id="z1", trigger=Trigger.TRACK, subject=f"track:{track}",
                     onset_s=t, severity=2, ruleset_id="0123456789abcdef", track_ids=(track,), boxes=(tuple(box),),
                     classes=(0,), count=1)


@unittest.skipIf(EventProcessor is None, "qsentry.events not available")
class MergedIntoAnAlarmTests(unittest.TestCase):
    """P2R-50 with the real incident layer (video-clock mode): a dropped pending confirmation and a
    rate-capped new incident are no merges into a notified incident; a newcomer merged into a
    pending incident that is confirmed later is one."""

    def run_layer(self, d: Path, config, candidates: dict, active, n: int = 301):
        log = EventLog(d, live=False)
        proc = EventProcessor(["cam01"], config, log, live=False)
        for seq in range(n):  # 5 fps
            t = round(seq * 0.2, 6)
            cands = tuple(_cand(seq, t, tr, box) for tr, box in candidates.get(seq, ()))
            ids = active(t)
            state = RuleState("r1", active=bool(ids), count=len(ids), track_ids=ids)
            proc.process(RuleOutput("cam01", 0, seq, t, wall_s=t, observed=True, candidates=cands, states=(state,)))
        proc.stop()
        log.close()
        run = read_run(d / "events.jsonl", d / "candidates.jsonl")
        kinds = [json.loads(x)["kind"] for x in (d / "events.jsonl").read_text().splitlines()]
        return run, kinds

    def block(self, run, events, duration_s=300.0):
        report = build_report(evaluate(gt(clip("cam01", events, duration_s=duration_s)), [run]))
        return report["summary"]["types"]["intrusion"], report

    def test_a_dropped_pending_confirmation_is_no_merge_into_an_alarm(self):
        # confirm_s 3 and a person in the zone for 2 s: the pending incident is never confirmed
        with tempfile.TemporaryDirectory() as d:
            run, kinds = self.run_layer(Path(d), EventsConfig(snapshot=False, clip=False, confirm_s=3.0),
                                        {51: [(1, P1)]}, lambda t: (1,) if 10.0 <= t <= 12.0 else (), n=150)
        self.assertNotIn("alarm", kinds)
        b, report = self.block(run, [ev("quick", 10.0, 12.0, boxes=person(P1))])
        self.assertEqual((b["tp"], b["fn"]), (0, 1))
        self.assertEqual((b["missed_suppressed"], b["missed_suppressed_by_reason"]), (1, {"pending": 1}))  # documented meaning
        self.assertEqual((b["missed_merged_into_alarm"], b["missed_merged_into_alarm_by_reason"]), (0, {}))
        self.assertEqual(b["missed_suppressed_without_alarm_by_reason"], {"pending": 1})
        self.assertFalse(report["clips"][0]["events"][0]["missed_by"]["into_alarm"])
        row = [x for x in format_text(report).splitlines() if x.startswith("intrusion")][1]
        self.assertIn("1 (pending 1)", row)
        self.assertIn("merged into alarm (AC2)", format_text(report))

    def test_a_rate_capped_new_incident_is_no_merge_into_an_alarm(self):
        # one alarm per hour: A at 10 s is notified, B at 200 s opens a new incident whose alarm is capped
        def active(t):
            if 10.0 <= t <= 15.0:
                return (1,)
            return (2,) if 200.0 <= t <= 210.0 else ()

        with tempfile.TemporaryDirectory() as d:
            run, _ = self.run_layer(Path(d), EventsConfig(snapshot=False, clip=False, max_alarms_per_hour=1),
                                    {50: [(1, P1)], 1000: [(2, P2)]}, active, n=1250)
        b, _ = self.block(run, [ev("a", 10.0, 15.0, boxes=person(P1)), ev("b", 200.0, 210.0, boxes=person(P2))])
        self.assertEqual((b["tp"], b["fn"]), (1, 1))
        self.assertEqual((b["missed_suppressed"], b["missed_suppressed_by_reason"]), (1, {"rate_cap": 1}))
        self.assertEqual(b["missed_merged_into_alarm"], 0)
        self.assertEqual(b["missed_suppressed_without_alarm_by_reason"], {"rate_cap": 1})

    def test_a_merge_into_a_pending_incident_that_confirms_counts(self):
        # A at 10 s opens a pending incident (confirm_s 3), B joins it at 11 s, it is confirmed at 13 s
        def active(t):
            if 11.0 <= t <= 20.0:
                return (1, 2)
            return (1,) if 10.0 <= t <= 20.0 else ()

        with tempfile.TemporaryDirectory() as d:
            run, kinds = self.run_layer(Path(d), EventsConfig(snapshot=False, clip=False, confirm_s=3.0),
                                        {50: [(1, P1)], 55: [(2, P2)]}, active)
        self.assertEqual(kinds.count("alarm"), 1)
        b, _ = self.block(run, [ev("a", 10.0, 20.0, boxes=person(P1)), ev("b", 11.0, 20.0, boxes=person(P2))])
        self.assertEqual((b["tp"], b["fn"]), (1, 1))
        self.assertEqual((b["missed_suppressed"], b["missed_suppressed_by_reason"]), (1, {"pending": 1}))
        self.assertEqual((b["missed_merged_into_alarm"], b["missed_merged_into_alarm_by_reason"]),
                         (1, {"pending": 1}))
        self.assertEqual(b["missed_suppressed_without_alarm_by_reason"], {})


if __name__ == "__main__":
    unittest.main()
