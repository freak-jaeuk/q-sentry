"""The evaluation reads what the real incident layer writes (qsentry.events, video-clock mode):
candidates merged into an open incident or into its cooldown are counted as 'missed because of
merging' (MUST-05 AC2), and a confirmed alarm is box-tested at its evidence time."""

import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import Candidate, RuleOutput, RuleState, RuleType, Trigger
from qsentry.eval import build_report, evaluate, read_run
from tests.unit.test_eval_support import P1, P2, clip, ev, gt, person

try:
    from qsentry.events import EventLog, EventProcessor, EventsConfig
except ImportError:  # pragma: no cover - only without the incident layer
    EventProcessor = None

# Suppression reasons named by the contract (common/event_types.py) and the incident layer.
KNOWN_REASONS = {"merged", "cooldown", "pending", "rate_cap", "schedule", "paused"}


def _cand(seq: int, t: float, track: int, box) -> Candidate:
    return Candidate(channel_id="cam01", channel_idx=0, seq=seq, pts=int(round(t * 90000)), t_s=t, rule_id="r1",
                     rule_type=RuleType.INTRUSION, zone_id="z1", trigger=Trigger.TRACK, subject=f"track:{track}",
                     onset_s=t, severity=2, ruleset_id="0123456789abcdef", track_ids=(track,), boxes=(tuple(box),),
                     classes=(0,), count=1)


@unittest.skipIf(EventProcessor is None, "qsentry.events not available")
class IncidentLayerContractTests(unittest.TestCase):
    def run_layer(self, d: Path, config, candidates: dict, active) -> Path:
        log = EventLog(d, live=False)
        proc = EventProcessor(["cam01"], config, log, live=False)
        for seq in range(0, 301):  # 60 s at 5 fps
            t = round(seq * 0.2, 6)
            cands = tuple(_cand(seq, t, tr, box) for tr, box in candidates.get(seq, ()))
            ids = active(t)
            state = RuleState("r1", active=bool(ids), count=len(ids), track_ids=ids)
            proc.process(RuleOutput("cam01", 0, seq, t, wall_s=t, observed=True, candidates=cands, states=(state,)))
        proc.stop()
        log.close()
        return d

    def test_merged_and_cooldown_candidates(self):
        # P1 enters at 10 s (alarm), P2 at 12 s (merged into the incident), both leave at 20 s; the
        # incident ends at about 25 s and P1 comes back at 40 s, inside the 30 s merge window of the
        # last candidate (12 s): the incident reopens without a new alarm.
        def active(t):
            if 12.0 <= t <= 20.0:
                return (1, 2)
            if 10.0 <= t <= 20.0:
                return (1,)
            return (3,) if 40.0 <= t <= 45.0 else ()

        with tempfile.TemporaryDirectory() as d:
            cfg = EventsConfig(snapshot=False, clip=False)
            self.run_layer(Path(d), cfg, {50: [(1, P1)], 60: [(2, P2)], 200: [(3, P1)]}, active)
            run = read_run(Path(d) / "events.jsonl", Path(d) / "candidates.jsonl")
            g = gt(clip("cam01", [ev("e1", 10.0, 20.0, boxes=person(P1)), ev("e2", 12.0, 20.0, boxes=person(P2)),
                                  ev("e3", 40.0, 45.0, boxes=person(P1))]))
            report = build_report(evaluate(g, [run]))
        self.assertEqual(len(run.alarms), 1)
        self.assertEqual(run.kinds.get("alarm"), 1)
        b = report["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["fp"], b["fn"], b["duplicates"]), (1, 0, 2, 0))
        self.assertEqual(b["missed_suppressed"], 2)
        self.assertEqual(b["missed_merged_into_alarm"], 2)  # both into the notified incident (MUST-05 AC2)
        self.assertLessEqual(set(b["missed_suppressed_by_reason"]), KNOWN_REASONS)
        self.assertEqual(b["latency_s"]["p50"], 0.0)
        events = {e["id"]: e for e in report["clips"][0]["events"]}
        self.assertEqual(events["e1"]["result"], "tp")
        self.assertEqual(events["e2"]["missed_by"]["t"], 12.0)
        self.assertEqual(events["e3"]["missed_by"]["t"], 40.0)

    def test_confirmed_alarm_is_box_tested_at_its_evidence_time(self):
        # with confirm_s = 1 the alarm comes at 11 s and carries the boxes seen at 10 s; the person
        # ran from P1 to P2 in that second, so only the evidence time gives an overlap
        runner = [{"t": 10.0, "box": list(P1)}, {"t": 11.0, "box": list(P2)}, {"t": 20.0, "box": list(P2)}]
        with tempfile.TemporaryDirectory() as d:
            cfg = EventsConfig(snapshot=False, clip=False, confirm_s=1.0)
            self.run_layer(Path(d), cfg, {50: [(1, P1)]}, lambda t: (1,) if 10.0 <= t <= 20.0 else ())
            run = read_run(Path(d) / "events.jsonl", Path(d) / "candidates.jsonl")
            report = build_report(evaluate(gt(clip("cam01", [ev("e1", 10.0, 20.0, boxes=runner)])), [run]))
        (a,) = run.alarms
        self.assertGreater(a.t, a.box_t)
        b = report["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["fp"], b["fn"]), (1, 0, 0))
        self.assertAlmostEqual(report["clips"][0]["events"][0]["iou"], 1.0)
        self.assertAlmostEqual(b["latency_s"]["p50"], a.t - 10.0)


if __name__ == "__main__":
    unittest.main()
