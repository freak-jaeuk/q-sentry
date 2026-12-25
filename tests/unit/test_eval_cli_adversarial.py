"""Adversarial tests of the evaluation command line (python -m qsentry.eval): exit statuses on hostile
input, credential masking that keeps the JSON report valid, and internal errors kept apart from
the --gate failure status."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import cli as eval_cli
from qsentry.eval.cli import main
from tests.unit.test_eval_support import P1, alarm_line, clip, ev, person, write_json, write_jsonl

BIG = "1" + "0" * 400  # a JSON integer beyond the float range


def run_cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main([str(a) for a in argv])
    return code, out.getvalue(), err.getvalue()


class HostileInputExitTests(unittest.TestCase):
    """OverflowError from a 400-digit JSON integer escaped main(): a traceback with status 1, which
    a CI script running with --gate reads as 'quality gate failed'."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.gt = write_json(self.d / "gt.json", {"clips": [clip("c1", [ev("e1", 10.0, boxes=person(P1))])]})
        self.events = write_jsonl(self.d / "events.jsonl", [alarm_line(10.5)])

    def tearDown(self):
        self._tmp.cleanup()

    def test_huge_integers_exit_2_with_the_place(self):
        gt = self.d / "gt_big.json"
        gt.write_text('{"clips": [{"channel": "c1", "normal": true, "duration_s": ' + BIG + "}]}", encoding="utf-8")
        events = self.d / "events_big.jsonl"
        events.write_text('{"kind": "alarm", "ch": "c1", "type": "intrusion", "zone": "z1", "t": ' + BIG
                          + ', "boxes": []}\n', encoding="utf-8")
        for argv, needle in (((("--gt", gt, "--events", self.events)), "clips[0].duration_s: expected a finite number"),
                             ((("--gt", self.gt, "--events", events)), "events_big.jsonl:1: 't' must be a finite number")):
            code, text, err = run_cli(*argv, "--gate")
            self.assertEqual((code, text), (2, ""), err)
            self.assertIn(needle, err)
            self.assertNotIn("Traceback", err)

    def test_other_hostile_options_exit_2(self):
        for argv, needle in ((["--unit-s", "0.001"], "unit_s must be 0"),
                             (["--window", "-2,1e300"], "within ±86400"),
                             (["--zone-only", "crowd\n"], "zone-only type"),
                             (["--map", "c1\n=c1"], "--map"),
                             (["--confidence", "nan"], "confidence")):
            code, _, err = run_cli("--gt", self.gt, "--events", self.events, "--quiet", *argv)
            self.assertEqual(code, 2, argv)
            self.assertIn(needle, err, argv)

    def test_internal_error_is_not_the_gate_status(self):
        with mock.patch.object(eval_cli, "build_report", side_effect=RuntimeError("boom rtsp://u:topsecret@cam/1")):
            code, text, err = run_cli("--gt", self.gt, "--events", self.events, "--gate")
        self.assertEqual(code, 3)
        self.assertIn("internal error: RuntimeError", err)
        self.assertIn("Traceback", err)
        self.assertNotIn("topsecret", err)


class MaskedReportTests(unittest.TestCase):
    """The report's JSON text was masked as a whole after serialisation; a value such as
    'pass=a"b' (JSON text 'pass=a\\"b') lost its escaping backslash to the mask and the report
    file was no longer JSON."""

    def test_report_stays_valid_json_and_masked(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            sources = ['cam pass=a"b', "rtsp://admin:hunter22@10.0.0.7/s1", 'token=x\\"y', "note pwd=q\\"]
            clips = [clip(f"c{i}", [ev(f"e{i}", 10.0, boxes=person(P1))], source=s) for i, s in enumerate(sources)]
            gt = write_json(d / "gt.json", {"clips": clips,})
            gt_text = json.loads(gt.read_text())
            gt_text["clips"][0]["ignore"] = [{"t0": 50.0, "t1": 55.0, "note": 'secret=zz"9 reviewed'}]
            gt.write_text(json.dumps(gt_text), encoding="utf-8")
            events = write_jsonl(d / "events.jsonl", [alarm_line(10.5, ch=f"c{i}") for i in range(len(sources))]
                                 + [alarm_line(52.0, ch="c0")])
            out = d / "r.json"
            code, text, err = run_cli("--gt", gt, "--events", events, "--out", out)
            self.assertEqual((code, err), (0, ""))
            raw = out.read_text(encoding="utf-8")
            report = json.loads(raw)  # was: "Expecting ',' delimiter"
            for secret in ("hunter22", "a\"b", "zz\"9", "x\\\"y"):
                self.assertNotIn(secret, json.dumps(report))
            self.assertEqual([c["source"] for c in report["clips"]],
                             ["cam pass=***\"b", "rtsp://***@10.0.0.7/s1", "token=***\"y", "note pwd=***"])
            self.assertEqual(report["clips"][0]["ignored"][0]["note"], "secret=***\"9 reviewed")
            self.assertEqual(report["summary"]["types"]["intrusion"]["tp"], 4)
            self.assertNotIn("hunter22", text)


if __name__ == "__main__":
    unittest.main()
