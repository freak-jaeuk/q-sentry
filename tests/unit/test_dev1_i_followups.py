"""Dev batch 1, integration step: the lanes' handoffs and review findings that the integration
applied. Seven of the nine tests failed on the merged tree before their change; the other two
(``test_targets_whose_hours_needed_fit_are_accepted`` and
``test_the_smallest_targets_that_fit_still_give_a_report``) are compatibility checks: the targets
whose ``hours_needed`` fits are still accepted and still give a report.

* Evaluation settings (``EvalConfig``; the CLI exits 2 on them): an FA/ch·h target whose zero-event
  exposure (``hours_needed`` = -ln(1 - confidence) / target) lies beyond the float range, and a
  confidence so close to 1 that the two-sided quantile's argument 0.5 + c / 2 rounds to 1 (of the
  values below 1 only the largest double), are input errors. Before, the first made the JSON report
  impossible to write (``allow_nan=False``: exit 3; without ``--out`` the table showed 'inf' and the
  run exited 0) and the second made the Wilson intervals raise (exit 3).
* Rejected worker reports (supervisor, decision P2D-13): the value a rejection reason shows is
  masked before it is quoted. Quoting escapes a backslash or a control character, so a registered
  password holding one reached the consumer's reason and the warning unmasked, in its escaped
  spelling. A value that is neither a string nor a number shows its type name only (its quoted
  form would escape the strings inside it the same way).
* Run folder of the ingest workers: when no temporary folder is usable for the fallback of an
  output folder too deep for a Unix socket path, the start ends with the run-folder configuration
  error (``RunDirError``, a ConfigError: ``config error: ...`` and exit 2) instead of an unexpected
  FileNotFoundError (exit 1).
"""

from __future__ import annotations

import errno
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
import qsentry.app  # noqa: E402,F401  (imported before any test patches a socket path limit)
from qsentry import supervisor  # noqa: E402
from qsentry.app import Pipeline, RunDirError  # noqa: E402
from qsentry.common.config import ConfigError, parse_config  # noqa: E402
from qsentry.eval import EvalConfig  # noqa: E402
from qsentry.eval.stats import exposure_needed, z_value  # noqa: E402
from tests.unit.test_eval_cli import run_cli  # noqa: E402
from tests.unit.test_eval_support import clip, write_json, write_jsonl  # noqa: E402
from tests.unit.test_p2d_s_supervisor import Case  # noqa: E402
from tests.unit.test_p2d_v_exposure import _Files  # noqa: E402
from tests.unit.test_p2fix2_masking import registered  # noqa: E402

ONE_BELOW = math.nextafter(1.0, 0.0)  # the largest double below 1: 0.5 + c / 2 rounds to 1.0
TOP_CONFIDENCE = math.nextafter(ONE_BELOW, 0.0)  # the highest confidence the intervals can use
CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")


class EvalSettingsTests(unittest.TestCase):
    def test_a_target_whose_hours_needed_overflow_is_refused(self):
        # 95 %: -ln(0.05) / 1e-308 = 3.0e308 > the largest double; at the highest confidence the
        # numerator is about 36, so 1e-307 overflows too
        for target, confidence in ((1e-308, 0.95), (1e-320, 0.95), (5e-324, 0.95), (1e-307, TOP_CONFIDENCE)):
            with self.subTest(target=target, confidence=confidence):
                with self.assertRaises(ValueError) as cm:
                    EvalConfig(fa_target=target, confidence=confidence)
                self.assertIn("FA/ch·h target", str(cm.exception))

    def test_targets_whose_hours_needed_fit_are_accepted(self):
        for target, confidence in ((1.7e-308, 0.95), (1e-307, 0.95), (2.1e-307, TOP_CONFIDENCE), (0.0125, 0.95),
                                   (1e300, 0.5), (3, 0.95)):
            with self.subTest(target=target, confidence=confidence):
                cfg = EvalConfig(fa_target=target, confidence=confidence)
                self.assertTrue(math.isfinite(exposure_needed(cfg.fa_target, cfg.confidence)))
        self.assertIsNone(EvalConfig(fa_target=None).fa_target)  # '--fa-target none' as before

    def test_a_confidence_whose_quantile_rounds_to_one_is_refused(self):
        self.assertEqual(0.5 + ONE_BELOW / 2.0, 1.0)
        with self.assertRaises(ValueError) as cm:
            EvalConfig(confidence=ONE_BELOW)
        self.assertIn("confidence", str(cm.exception))
        cfg = EvalConfig(confidence=TOP_CONFIDENCE)  # the next lower one is accepted and usable
        self.assertTrue(math.isfinite(z_value(cfg.confidence)))
        for bad in (1.0, 0.4999, math.nan, True):  # the earlier refusals stay
            with self.subTest(confidence=bad), self.assertRaises(ValueError):
                EvalConfig(confidence=bad)


class EvalCliSettingsTests(_Files):
    """``python -m qsentry.eval``: the two settings are input errors (2), with and without ``--out``."""

    CLIPS = [clip("n1", duration_s=60.0)]

    def test_a_target_whose_hours_needed_overflow_is_an_input_error(self):
        for target in ("1e-308", "1e-320"):
            with self.subTest(target=target):
                code, report, text, err = self.go(self.CLIPS, [], "--fa-target", target)
                self.assertEqual(code, 2, err[-2000:])
                self.assertIsNone(report)  # no report file
                self.assertIn("error:", err)
                self.assertIn("FA/ch·h target", err)
                self.assertNotIn("internal error", err)
        # without --out the table used to show 'inf' and the run exited 0
        g = write_json(self.d / "gt_plain.json", {"version": 1, "clips": self.CLIPS})
        ev = write_jsonl(self.d / "events_plain.jsonl", [])
        code, text, err = run_cli("--gt", g, "--events", ev, "--fa-target", "1e-308")
        self.assertEqual(code, 2, err[-2000:])
        self.assertNotIn("inf", text)

    def test_the_smallest_targets_that_fit_still_give_a_report(self):
        code, report, text, err = self.go(self.CLIPS, [], "--fa-target", "1.7e-308")
        self.assertEqual(code, 0, err[-2000:])
        needed = report["summary"]["normal"]["hours_needed"]
        self.assertTrue(math.isfinite(needed) and needed > 1e308, needed)

    def test_a_confidence_whose_quantile_rounds_to_one_is_an_input_error(self):
        code, report, text, err = self.go(self.CLIPS, [], "--confidence", repr(ONE_BELOW))
        self.assertEqual(code, 2, err[-2000:])
        self.assertIsNone(report)
        self.assertIn("confidence", err)
        self.assertNotIn("internal error", err)
        code, report, text, err = self.go(self.CLIPS, [], "--confidence", repr(TOP_CONFIDENCE))
        self.assertEqual(code, 0, err[-2000:])


# Registered passwords whose quoted (repr) or JSON spelling differs from the password itself
SECRETS = ("Se\\cr3t-pw", "Tab\tpw99", "nl\npw77", "bell\x07pw", "uni\u2028pw", "plain-Secr3t")


class RejectedReportMaskingTests(Case):
    def spellings(self, secret: str) -> set[str]:
        return {secret, repr(secret)[1:-1], json.dumps(secret)[1:-1], json.dumps(secret, ensure_ascii=False)[1:-1]}

    def test_a_secret_in_a_rejected_value_never_shows_in_the_reason_or_the_warning(self):
        iw, w = self.two_channels()
        with registered(*SECRETS):
            for secret in SECRETS:
                for key, value in (("status", "x" + secret), ("status", secret), ("analysis_fps", secret),
                                   ("status", [secret]), ("analysis_fps", {"fps": secret}), ("status", "y" * 30 + secret)):
                    with self.subTest(secret=secret, key=key, value=value):
                        before = len(self.rc.rejected)
                        self.advance(61.0)  # past the warning's rate limit
                        self.report(w, counters={"samples": 5, "packets": 25})  # not stale
                        iw.poll()
                        rep = self.good(w)
                        rep["channels"]["1"][key] = value
                        self.put(w, json.dumps(rep).encode())
                        with self.assertLogs("qsentry.supervisor", level="WARNING") as logs:
                            iw.poll()
                        self.assertEqual(len(self.rc.rejected), before + 1)
                        reason, warning = self.rc.rejected[-1][1], "\n".join(logs.output)
                        self.assertIn(f"channel 1: {key}", reason)
                        for shown in (reason, warning):
                            for spelling in self.spellings(secret):
                                self.assertNotIn(spelling, shown)

    def test_how_a_rejected_value_is_shown(self):
        self.assertEqual(supervisor._shown("bogus"), "'bogus'")
        self.assertEqual(supervisor._shown(""), "''")
        self.assertEqual(supervisor._shown(7), "7")
        self.assertEqual(supervisor._shown(-3), "-3")
        self.assertEqual(supervisor._shown(5e-324), "5e-324")
        self.assertEqual(supervisor._shown(None), "None")
        self.assertEqual(supervisor._shown(True), "True")
        self.assertEqual(supervisor._shown([5.0]), "list")
        self.assertEqual(supervisor._shown({"fps": 5.0}), "dict")
        self.assertLessEqual(len(supervisor._shown("x" * 100_000)), 26)
        with registered("Se\\cr3t-pw"):
            self.assertEqual(supervisor._shown("aSe\\cr3t-pw"), "'a***'")


class RunFolderWithoutTemporaryFolderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="qsi")
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name).resolve()

    def test_no_usable_temporary_folder_for_the_fallback_is_a_run_folder_error(self):
        out = self.d / ("o" * 120)  # <output.dir>/run/infer.sock is longer than 107 bytes: the fallback
        raw = {"pipeline": {"mode": "video", "ingest_workers": 1}, "output": {"dir": str(out)},
               "channels": [{"id": "c0", "url": CLIP, "pacing": "asap"}]}
        missing = FileNotFoundError(errno.ENOENT, f"No usable temporary directory found in ['{self.d / 'none'}']")
        with mock.patch.object(tempfile, "tempdir", None), \
                mock.patch.object(tempfile, "gettempdir", side_effect=missing):
            cfg = parse_config(raw, self.d)  # parsing never chooses the temporary folder
            ns = SimpleNamespace(cfg=cfg, out_dir=cfg.resolve(cfg.output.dir))
            with self.assertRaises(RunDirError) as cm:
                Pipeline._plan_run_dir(ns)
        self.assertIsInstance(cm.exception, ConfigError)  # 'config error: ...' and exit 2 in run and bench
        self.assertIn("No usable temporary directory", str(cm.exception))
        self.assertIn("pipeline.run_dir", str(cm.exception))
        self.assertFalse(hasattr(ns, "run_dir"))
        self.assertEqual(list(self.d.iterdir()), [])  # nothing made


if __name__ == "__main__":
    unittest.main()
