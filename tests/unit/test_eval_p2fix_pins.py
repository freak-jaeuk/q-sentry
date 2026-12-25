"""P2 fix round, test pins of the evaluation (the code was right; nothing caught these mutants):

* P2R-79 (C067, mutant V07): the duplicate intervals' running maximum of ends. A long matched
  event A with a short one B inside: an A-box alarm after B's interval is a duplicate of A.
* P2R-80 (C087): the FA/ch·h and specificity terms of ``any_fail`` and ``--gate``, each failing
  alone while AC5 passes.
* P2R-81 (C090): the precision half of the AC5 Wilson-bound clause: a point estimate at the target
  with a lower bound below target - margin fails.
"""

import json
import random
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import PROFILES, EvalConfig, build_report, match_clip, parse_gt
from tests.unit.test_eval_adversarial import BOXES, reference_match
from tests.unit.test_eval_cli import run_cli
from tests.unit.test_eval_report import positives
from tests.unit.test_eval_support import (FAR, P1, P2, alarm, alarm_line, clip, ev, evaluate_one, match_one, person,
                                          write_json, write_jsonl)
from qsentry.eval.inputs import AlarmRecord


class NestedDuplicateIntervalTests(unittest.TestCase):
    """GT A (0-100 s) and B (10-12 s), same type and zone. A's duplicate interval [-2, 110] holds
    B's [8, 22]; without the running maximum the alarms at 30, 60 and 105 s were FPs ('window')."""

    def test_alarms_of_the_long_event_after_the_short_one_are_duplicates(self):
        c = clip("c1", [ev("A", 0.0, 100.0, boxes=person(P1)), ev("B", 10.0, 12.0, boxes=person(P2))], duration_s=200.0)
        alarms = [alarm(0.4, boxes=[P1]), alarm(10.4, boxes=[P2])] + [alarm(t, boxes=[P1]) for t in (16.0, 30.0, 60.0, 105.0)]
        res = match_one(c, alarms)
        self.assertEqual(sorted((m.event.id, m.alarm.t) for m in res.matches), [("A", 0.4), ("B", 10.4)])
        self.assertEqual([(d.alarm.t, d.event.id) for d in res.duplicates],
                         [(16.0, "A"), (30.0, "A"), (60.0, "A"), (105.0, "A")])
        self.assertEqual(res.false_alarms, [])
        b = build_report(evaluate_one([c], alarms))["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["fp"], b["duplicates"], b["precision"]), (2, 0, 4, 1.0))

    def test_nested_intervals_match_the_brute_force(self):
        # random clips that nest short events inside long ones on purpose (the general random test of
        # test_eval_adversarial rarely does)
        rng = random.Random(20261128)
        nested = 0
        for case in range(300):
            events = []
            for k in range(rng.randint(2, 5)):
                long_one = k == 0 or rng.random() < 0.3
                t_on = round(rng.uniform(0.0, 20.0 if long_one else 60.0), 1)
                t_off = t_on + (rng.uniform(40.0, 90.0) if long_one else rng.choice([0.0, 1.0, 2.0]))
                box = rng.choice(BOXES)
                events.append({"id": f"e{k}", "type": "intrusion", "zone": "z1", "t_on": t_on, "t_off": round(t_off, 1),
                               "boxes": [{"t": t_on - 3.0, "box": box}, {"t": t_off + 3.0, "box": box}]})
            c = parse_gt({"clips": [{"channel": "c1", "duration_s": 200.0, "events": events}]}).clips[0]
            alarms = [AlarmRecord(1, i + 1, "c1", "intrusion", "z1", t, t, (tuple(rng.choice(BOXES)),))
                      for i, t in enumerate(sorted(round(rng.uniform(-5.0, 120.0), 1) for _ in range(rng.randint(1, 14))))]
            cfg = EvalConfig()
            res = match_clip(c, alarms, [], cfg)
            got = ({m.event.id: (m.alarm.line, m.iou) for m in res.matches},
                   {x.event.id: None for x in res.misses},
                   {d.alarm.line: d.event.id for d in res.duplicates},
                   {f.alarm.line: (f.reason, f.best_iou) for f in res.false_alarms},
                   [x.alarm.line for x in res.ignored])
            self.assertEqual(got, reference_match(c, alarms, [], cfg), case)
            nested += sum(1 for d in res.duplicates if d.alarm.t > min(e.t_off for e in c.events) + 10.0)
        self.assertGreater(nested, 20)  # duplicates past a shorter event's interval did occur


def _gate_files(d: Path, n_normal: int, normal_s: float, n_fa: int) -> tuple[Path, Path]:
    """100 positive clips (each matched; the first one night IR, so the AC5 sample clause of P2D-07
    passes) plus ``n_normal`` normal clips of ``normal_s`` seconds with ``n_fa`` false alarms (far
    boxes) on the first ones."""
    clips = [clip(f"p{i:03d}", [ev(f"p{i:03d}-e", 10.0, 12.0)], **({"conditions": {"time": "night_ir"}} if i == 0 else {}))
             for i in range(100)]
    clips += [clip(f"n{i:03d}", duration_s=normal_s) for i in range(n_normal)]
    lines = [alarm_line(10.5, ch=f"p{i:03d}", boxes=[P1]) for i in range(100)]
    lines += [alarm_line(30.0, ch=f"n{i:03d}", boxes=[FAR]) for i in range(n_fa)]
    return (write_json(d / "gt.json", {"version": 1, "clips": clips}), write_jsonl(d / "events.jsonl", lines))


class AnyFailTermTests(unittest.TestCase):
    """Each gate term on its own: AC5 passes (100/100 recall, precision 100/110 with a lower bound
    of 0.84 or 100/102), and only the FA or only the specificity gate fails."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def report(self, *argv: str) -> tuple[int, dict]:
        out = self.d / "report.json"
        code, _, err = run_cli(*argv, "--out", out, "--quiet", "--gate")
        self.assertNotEqual(code, 2, err)
        return code, json.loads(out.read_text())

    def test_fa_only_failure(self):
        gt, events = _gate_files(self.d, 100, 3600.0, 10)  # 10 FAs in 100 h: 0.1 > 0.0125
        code, r = self.report("--gt", gt, "--events", events)
        b = r["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["fp"], b["fn"]), (100, 10, 0))
        self.assertGreaterEqual(b["precision_ci"][0], 0.80)
        self.assertEqual(r["gates"], {"ac5": {"intrusion": "pass"}, "fa": {"intrusion": "fail", "all": "fail"},
                                      "specificity": {}, "any_fail": True, "strict": False, "strict_fail": False,
                                      "strict_reasons": []})
        self.assertEqual(code, 1)

    def test_specificity_only_failure(self):
        gt, events = _gate_files(self.d, 100, 60.0, 2)  # 98 of 100 one-minute units clean: 0.98 < 0.99
        code, r = self.report("--gt", gt, "--events", events, "--specificity-target", "0.99", "--fa-target", "none")
        self.assertEqual(r["summary"]["types"]["intrusion"]["normal"]["specificity"], 0.98)
        self.assertEqual(r["gates"], {"ac5": {"intrusion": "pass"}, "fa": {}, "specificity": {"intrusion": "fail"},
                                      "any_fail": True, "strict": False, "strict_fail": False, "strict_reasons": []})
        self.assertEqual(code, 1)
        code, r = self.report("--gt", gt, "--events", events, "--specificity-target", "0.98", "--fa-target", "none")
        self.assertEqual((code, r["gates"]["any_fail"]), (0, False))  # control: the same file passes at 0.98


class PrecisionBoundTests(unittest.TestCase):
    def test_point_estimate_at_the_target_with_a_low_bound_is_insufficient(self):
        # 40 TP, 4 FP: precision 40/44 = 0.909 >= 0.90, Wilson lower bound 0.788 < 0.90 - 0.10:
        # 'insufficient' since P2D-07 (it was 'fail'); 40 positive clips < 67 for the sample clause
        clips, alarms = positives(40, 40, n_fp=4)
        b = build_report(evaluate_one(clips, alarms))["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["fp"], b["fn"]), (40, 4, 0))
        self.assertGreaterEqual(b["precision"], 0.90)
        self.assertLess(b["precision_ci"][0], 0.80)
        self.assertEqual(b["gate"], {"recall": "pass", "precision": "insufficient", "f1": "pass",
                                     "sample": "insufficient", "hard_negatives": "unverified",
                                     "overall": "insufficient"})

    def test_basic_only_twin(self):
        # 20 TP, 4 FP: precision 0.833 >= 0.80, lower bound below 0.80 - 0.10 ('insufficient', P2D-07)
        clips, alarms = positives(20, 20, n_fp=4)
        b = build_report(evaluate_one(clips, alarms, config=EvalConfig(targets=PROFILES["basic_only"])))
        b = b["summary"]["types"]["intrusion"]
        self.assertGreaterEqual(b["precision"], 0.80)
        self.assertLess(b["precision_ci"][0], 0.70)
        self.assertEqual(b["gate"], {"recall": "pass", "precision": "insufficient", "f1": "pass",
                                     "sample": "insufficient", "hard_negatives": "unverified",
                                     "overall": "insufficient"})


if __name__ == "__main__":
    unittest.main()
