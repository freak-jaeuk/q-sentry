"""Command line of the evaluation (python -m qsentry.eval): exit codes 0 / 1 (--gate) / 2 (invalid
input with a clear message), the JSON report and tables, ``--window -2,10``, several runs with
``--map RUN:CHANNEL=CLIP``, and that the tool loads neither OpenVINO nor numpy."""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests import ROOT
from qsentry.eval.cli import main
from tests.unit.test_eval_support import FAR, P1, P2, alarm_line, cand_line, clip, ev, person, write_json, write_jsonl


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


class CliTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.gt = write_json(self.d / "gt.json", {"version": 1, "clips": [
            clip("cam01", [ev("e1", 10.0, 20.0, boxes=person(P1)), ev("e2", 12.0, 20.0, boxes=person(P2))],
                 conditions={"time": "day"}),
            clip("cam02", conditions={"time": "night_ir"}),
        ]})
        self.events = write_jsonl(self.d / "events.jsonl", [
            alarm_line(10.4, ch="cam01", boxes=[P1]),
            alarm_line(15.0, ch="cam01", boxes=[P1], notify="renotify"),
            {"kind": "end", "event_id": "x", "ch": "cam01", "t": 25.0, "reason": "released", "dup_count": 2,
             "duration_s": 14.6},
            alarm_line(30.0, ch="cam02", boxes=[FAR]),
        ])
        # both candidates belong to the incident of the alarm at 10.4 (event_id inc-10.4): B merged into it
        self.cands = write_jsonl(self.d / "candidates.jsonl", [
            dict(cand_line(10.4, ch="cam01", suppressed=False), event_id="inc-10.4"),
            dict(cand_line(12.2, ch="cam01", boxes=[P2], reason="merged"), event_id="inc-10.4")])

    def tearDown(self):
        self._tmp.cleanup()

    def test_report_and_tables(self):
        out = self.d / "report.json"
        code, text, err = run_cli("--gt", self.gt, "--events", self.events, "--candidates", self.cands, "--out", out)
        self.assertEqual((code, err), (0, ""))
        report = json.loads(out.read_text())
        it = report["summary"]["types"]["intrusion"]
        self.assertEqual((it["tp"], it["fp"], it["fn"], it["duplicates"], it["missed_suppressed"]), (1, 1, 1, 1, 1))
        self.assertEqual(it["missed_suppressed_by_reason"], {"merged": 1})
        self.assertEqual((it["missed_merged_into_alarm"], it["missed_merged_into_alarm_by_reason"]), (1, {"merged": 1}))
        self.assertEqual(it["missed_suppressed_without_alarm_by_reason"], {})
        self.assertEqual(report["summary"]["normal"]["units_with_alarm"], 1)
        self.assertEqual(report["inputs"]["runs"][0]["lines_by_kind"], {"alarm": 3, "end": 1})
        self.assertEqual(report["config"]["window_s"], [-2.0, 10.0])
        self.assertIn("intrusion", text)
        self.assertIn("merged into alarm (AC2)", text)  # P2D-15: 'missed (merging)' is gone
        self.assertIn("suppressed, no alarm", text)
        self.assertIn("time=night_ir", text)
        # rerun: byte-identical report
        code, _, _ = run_cli("--gt", self.gt, "--events", self.events, "--candidates", self.cands, "--out",
                             self.d / "again.json", "--quiet")
        self.assertEqual(code, 0)
        self.assertEqual(out.read_bytes(), (self.d / "again.json").read_bytes())

    def test_window_and_iou_options(self):
        out = self.d / "r.json"
        for argv in (["--window", "-2,10"], ["--window=-2,10"], ["--window", "-2.0,10.0"]):
            code, _, err = run_cli("--gt", self.gt, "--events", self.events, "--out", out, "--quiet", *argv)
            self.assertEqual((code, err), (0, ""), argv)
            self.assertEqual(json.loads(out.read_text())["config"]["window_s"], [-2.0, 10.0])
        code, _, _ = run_cli("--gt", self.gt, "--events", self.events, "--out", out, "--quiet", "--window", "0,10")
        self.assertEqual(json.loads(out.read_text())["summary"]["types"]["intrusion"]["tp"], 1)  # 10.4 >= 10
        code, _, _ = run_cli("--gt", self.gt, "--events", self.events, "--out", out, "--quiet", "--window", "1,10")
        e1 = json.loads(out.read_text())["clips"][0]["events"][0]
        self.assertEqual((e1["result"], e1["alarm"]["t"]), ("tp", 15.0))  # 10.4 < 11: the renotify at 15 matches
        code, _, _ = run_cli("--gt", self.gt, "--events", self.events, "--out", out, "--quiet", "--window", "6,10")
        self.assertEqual(json.loads(out.read_text())["summary"]["types"]["intrusion"]["tp"], 0)
        code, _, _ = run_cli("--gt", self.gt, "--events", self.events, "--out", out, "--quiet", "--iou", "1.0")
        self.assertEqual(json.loads(out.read_text())["summary"]["types"]["intrusion"]["tp"], 1)  # identical boxes

    def test_invalid_input_exits_2_with_a_message(self):
        bad_gt = write_json(self.d / "bad_gt.json", {"clips": [{"channel": "cam01", "normal": True}]})
        bad_events = self.d / "bad_events.jsonl"
        bad_events.write_text(json.dumps(alarm_line(1.0, ch="cam01")) + "\n{oops\n", encoding="utf-8")
        cases = [
            (["--gt", bad_gt, "--events", self.events], "clips[0]: missing 'duration_s'"),
            (["--gt", self.gt, "--events", bad_events], "bad_events.jsonl:2: not JSON"),
            (["--gt", self.gt, "--events", self.cands], "is this an events.jsonl file?"),
            (["--gt", self.gt, "--events", self.events, "--candidates", self.cands, self.cands],
             "1 events file(s) but 2"),
            (["--gt", self.gt, "--events", self.events, "--map", "cam01=nope"], "no GT clip has channel 'nope'"),
            (["--gt", self.gt, "--events", self.events, "--map", "cam01"], "expected [RUN:]CHANNEL=CLIP"),
            (["--gt", self.gt, "--events", self.events, "--window", "10,-2"], "before <= after"),
            (["--gt", self.gt, "--events", self.events, "--window", "a,b"], "--window"),
            (["--gt", self.gt, "--events", self.events, "--iou", "1.5"], "iou must be within"),
            (["--gt", self.gt, "--events", self.events, "--fa-target", "x"], "--fa-target"),
            (["--gt", self.gt, "--events", self.events, "--zone-only", "Crowd"], "zone-only type 'Crowd'"),
            (["--gt", self.d / "missing.json", "--events", self.events], "cannot read ground truth"),
            (["--gt", self.gt], "--events"),
            (["--gt", self.gt, "--events", self.events, "--bogus"], "unrecognized arguments"),
        ]
        for argv, needle in cases:
            code, text, err = run_cli(*argv)
            self.assertEqual(code, 2, argv)
            self.assertIn(needle, err, argv)
            self.assertEqual(text, "", argv)

    def test_skip_bad_lines(self):
        bad_events = self.d / "bad_events.jsonl"
        bad_events.write_text(json.dumps(alarm_line(10.4, ch="cam01")) + "\n{oops\n", encoding="utf-8")
        code, text, _ = run_cli("--gt", self.gt, "--events", bad_events, "--skip-bad-lines", "--out", self.d / "r.json")
        self.assertEqual(code, 0)
        self.assertIn("1 malformed line(s) skipped", text)
        self.assertEqual(len(json.loads((self.d / "r.json").read_text())["inputs"]["runs"][0]["bad_lines"]), 1)

    def test_unmapped_channels(self):
        events = write_jsonl(self.d / "e2.jsonl", [alarm_line(10.4, ch="cam01"), alarm_line(3.0, ch="cam77")])
        code, _, err = run_cli("--gt", self.gt, "--events", events)
        self.assertEqual(code, 2)
        self.assertIn("'cam77' has 1 alarm(s) but no GT clip", err)
        code, text, _ = run_cli("--gt", self.gt, "--events", events, "--allow-unmapped")
        self.assertEqual(code, 0)
        self.assertIn("run 1 channel cam77 has no GT clip", text)

    def test_several_runs_with_a_run_qualified_map(self):
        gt = write_json(self.d / "gt2.json", {"clips": [clip("A", [ev("a", 10.0)]), clip("B", [ev("b", 10.0)])]})
        r1 = write_jsonl(self.d / "r1.jsonl", [alarm_line(10.5, ch="cam01")])
        r2 = write_jsonl(self.d / "r2.jsonl", [alarm_line(10.6, ch="cam01")])
        out = self.d / "r.json"
        code, _, err = run_cli("--gt", gt, "--events", r1, r2, "--map", "1:cam01=A", "2:cam01=B", "--out", out,
                               "--quiet")
        self.assertEqual((code, err), (0, ""))
        report = json.loads(out.read_text())
        self.assertEqual(report["summary"]["types"]["intrusion"]["tp"], 2)
        self.assertEqual(report["inputs"]["mapping"], [{"run": 1, "channel": "cam01", "clip": "A"},
                                                       {"run": 2, "channel": "cam01", "clip": "B"}])
        code, _, err = run_cli("--gt", gt, "--events", r1, "--events", r2, "--map", "cam01=A")
        self.assertEqual(code, 2)
        self.assertIn("map them to different clips", err)

    def test_gate_exit_status(self):
        code, _, _ = run_cli("--gt", self.gt, "--events", self.events, "--quiet")
        self.assertEqual(code, 0)
        code, _, _ = run_cli("--gt", self.gt, "--events", self.events, "--quiet", "--gate")
        self.assertEqual(code, 1)  # recall 1/2

    def test_profiles_and_targets(self):
        out = self.d / "r.json"
        run_cli("--gt", self.gt, "--events", self.events, "--out", out, "--quiet", "--profile", "basic_only",
                "--fa-target", "none", "--target-recall", "0.5", "--margin", "0.2", "--unit-s", "0")
        cfg = json.loads(out.read_text())["config"]
        self.assertEqual(cfg["targets"], {"recall": 0.5, "precision": 0.8, "f1": 0.84, "margin": 0.2})
        self.assertIsNone(cfg["fa_target"])
        self.assertEqual(cfg["unit_s"], 0.0)


class ModuleEntryTests(unittest.TestCase):
    def test_python_m_and_light_imports(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="")
        probe = ("import sys, qsentry.eval, qsentry.eval.cli; "
                 "print(sorted(m for m in ('openvino', 'numpy', 'av', 'scipy') if m in sys.modules))")
        out = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.stdout.strip(), "[]", out.stderr)
        with tempfile.TemporaryDirectory() as d:
            gt = write_json(Path(d) / "gt.json", {"clips": [clip("c1", [ev("e1", 10.0)])]})
            events = write_jsonl(Path(d) / "events.jsonl", [alarm_line(10.5)])
            res = subprocess.run([sys.executable, "-m", "qsentry.eval", "--gt", str(gt), "--events", str(events),
                                  "--window", "-2,10", "--out", str(Path(d) / "r.json")],
                                 env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("intrusion", res.stdout)
            res = subprocess.run([sys.executable, "-m", "qsentry.eval", "--gt", str(Path(d) / "nope.json"),
                                  "--events", str(events)], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(res.returncode, 2)
            self.assertIn("cannot read ground truth", res.stderr)


if __name__ == "__main__":
    unittest.main()
