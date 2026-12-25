"""P2 fix round, P2R-52: a GT file of event-free footage only (the separate file report.py advises
for FA/ch·h) has no positives, so a single false alarm fails AC5 (precision 0). ``--ac5-gate none``
(``EvalConfig.ac5_gate`` False) mirrors ``--fa-target none``: the AC5 verdicts stay in the report,
but they are no gate, so ``--gate`` judges such a file on FA/ch·h (and specificity) alone. The
deliberate 'fail' for a type without positives in a mixed file is unchanged."""

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import EvalConfig, build_report, format_text
from tests.unit.test_eval_cli import run_cli
from tests.unit.test_eval_support import FAR, alarm, alarm_line, clip, evaluate_one, write_json, write_jsonl


def normal_hours(n: int) -> list[dict]:
    return [clip(f"n{i:03d}", duration_s=3600.0) for i in range(n)]


class EventFreeGtTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.gt = write_json(self.d / "gt.json", {"version": 1, "clips": normal_hours(400)})

    def tearDown(self):
        self._tmp.cleanup()

    def run_eval(self, n_fa: int, *extra: str) -> tuple[int, dict, str]:
        events = write_jsonl(self.d / "events.jsonl",
                             [alarm_line(100.0, ch=f"n{i:03d}", boxes=[FAR]) for i in range(n_fa)])
        out = self.d / "report.json"
        code, text, err = run_cli("--gt", self.gt, "--events", events, "--out", out, "--gate", *extra)
        self.assertNotEqual(code, 2, err)
        return code, json.loads(out.read_text()), text

    def test_one_false_alarm_in_400_hours_passes_the_fa_gate(self):
        # FA/ch·h 1/400 = 0.0025 with the upper bound 4.74/400 = 0.0119 <= 0.0125
        code, r, _ = self.run_eval(1)
        self.assertEqual(code, 1)  # by default AC5 fails for want of positives (deliberate)
        self.assertEqual(r["gates"]["ac5"], {"intrusion": "fail"})
        code, r, text = self.run_eval(1, "--ac5-gate", "none")
        self.assertEqual(code, 0)
        self.assertEqual(r["gates"], {"ac5": {}, "fa": {"intrusion": "pass", "all": "pass"}, "specificity": {},
                                      "any_fail": False, "strict": False, "strict_fail": False, "strict_reasons": []})
        self.assertEqual(r["summary"]["types"]["intrusion"]["gate"]["overall"], "fail")  # still reported
        self.assertIs(r["config"]["ac5_gate"], False)
        self.assertIn("gates: no failure | FA/ch-h intrusion pass", text)

    def test_the_fa_gate_still_fails(self):
        code, r, _ = self.run_eval(10, "--ac5-gate", "none")  # 10 / 400 h = 0.025 > 0.0125
        self.assertEqual(code, 1)
        self.assertEqual(r["gates"]["fa"], {"intrusion": "fail", "all": "fail"})
        self.assertTrue(r["gates"]["any_fail"])

    def test_default_and_explicit_on(self):
        code, r, _ = self.run_eval(1, "--ac5-gate", "on")
        self.assertEqual((code, r["config"]["ac5_gate"], r["gates"]["ac5"]), (1, True, {"intrusion": "fail"}))

    def test_invalid_value(self):
        code, _, err = run_cli("--gt", self.gt, "--events", write_jsonl(self.d / "e.jsonl", []), "--ac5-gate", "off")
        self.assertEqual(code, 2)
        self.assertIn("--ac5-gate", err)


class Ac5GateConfigTests(unittest.TestCase):
    def test_config_switch(self):
        clips = [clip("n1", duration_s=3600.0)]
        r = build_report(evaluate_one(clips, [alarm(10.0, ch="n1", boxes=[FAR])], config=EvalConfig(ac5_gate=False)))
        self.assertEqual(r["gates"]["ac5"], {})
        self.assertEqual(r["summary"]["types"]["intrusion"]["gate"]["overall"], "fail")
        self.assertNotIn("AC5", format_text(r).splitlines()[-1])
        for bad in (0, 1, "none", None):
            with self.assertRaises(ValueError, msg=bad):
                EvalConfig(ac5_gate=bad)


if __name__ == "__main__":
    unittest.main()
