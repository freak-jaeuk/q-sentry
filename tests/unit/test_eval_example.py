"""The example ground-truth file shipped with the harness (qsentry/eval/example_gt.json) is valid and
evaluates to hand-computed numbers against a small synthetic run."""

import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import EXAMPLE_GT, evaluate_files, load_gt
from tests.unit.test_eval_support import alarm_line, write_jsonl


class ExampleGtTests(unittest.TestCase):
    def test_example_is_valid(self):
        g = load_gt(EXAMPLE_GT)
        self.assertEqual([c.channel for c in g.clips], ["clip001", "clip002", "clip003"])
        self.assertEqual(g.event_count, 2)
        loiter = g.clips[0].events[1]
        self.assertEqual((loiter.onset_t, loiter.t_on), (30.0, 40.0))
        # intrusion person at 12.9 s: between the samples at 10.4 and 14.4 (f = 0.625)
        self.assertEqual(g.clips[0].events[0].boxes_at(12.9), [(225.0, 206.25, 286.25, 387.5)])

    def test_example_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            events = write_jsonl(Path(d) / "events.jsonl", [
                alarm_line(12.9, ch="clip001", zone="fence", boxes=[[225, 206, 286, 388]]),  # TP, latency 0.5
                alarm_line(20.0, ch="clip001", zone="fence", boxes=[], notify="renotify"),  # duplicate
                alarm_line(40.6, ch="clip001", type="loitering", zone="gate", boxes=[[808, 300, 868, 480]]),  # TP
                alarm_line(75.0, ch="clip002", zone="fence"),  # in the reviewed ignore span
                alarm_line(150.0, ch="clip002", zone="fence"),  # FP on event-free footage
            ])
            report = evaluate_files(EXAMPLE_GT, [events])
        s = report["summary"]
        it, lo = s["types"]["intrusion"], s["types"]["loitering"]
        self.assertEqual((it["tp"], it["fp"], it["fn"], it["duplicates"]), (1, 1, 0, 1))
        self.assertEqual((lo["tp"], lo["fp"], lo["fn"]), (1, 0, 0))
        self.assertAlmostEqual(it["latency_s"]["p50"], 0.5)
        self.assertAlmostEqual(lo["latency_s"]["p50"], 0.6)
        self.assertEqual(s["ignored_alarms"], 1)
        n = s["normal"]
        # clip002: 3 units, [60, 120) dropped (ignore span), [120, 180] has the FP; clip003: 1 clean unit
        self.assertEqual((n["clips"], n["units"], n["units_with_alarm"], n["fp"]), (2, 3, 1, 1))
        self.assertAlmostEqual(n["hours"], (170.0 + 60.0) / 3600.0, places=6)
        self.assertEqual(report["inputs"]["clips_without_lines"], ["clip003"])
        night = report["by_condition"]["time"]["night_ir"]
        self.assertEqual(night["types"]["intrusion"]["fp"], 1)
        self.assertEqual(report["by_condition"]["time"]["day"]["types"]["intrusion"]["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
