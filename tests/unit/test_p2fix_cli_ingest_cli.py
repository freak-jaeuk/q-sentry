"""The ``qsentry`` command line: the log level (P2R-55, C094) and the eval entry (P2R-56, C095).

* An unknown ``--log-level`` is a bad argument: exit 2 with a one-line message, no traceback, on the
  ``eval`` route (whose exit 1 means 'gate failed', 17장) as on the argparse route.
* ``python -m qsentry eval`` is the same stdlib-only tool as ``python -m qsentry.eval`` (17장): it runs
  on a machine without numpy, PyYAML, PyAV, scipy and OpenVINO.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests import ROOT

GT = ROOT / "src/qsentry/eval/example_gt.json"
HEAVY = ("numpy", "yaml", "av", "scipy", "openvino")
# Runs ``python -m qsentry <args>`` with the third-party packages made unimportable; prints the
# heavy modules that were loaded anyway (none can be) so the parent can check.
BLOCKED_MAIN = (
    "import sys; sys.modules.setdefault('openvino.tools.ovc', None)\n"
    f"for name in {HEAVY!r}:\n"
    "    sys.modules[name] = None\n"
    "import runpy\n"
    "runpy.run_module('qsentry', run_name='__main__', alter_sys=True)\n"
)


def env() -> dict:
    return dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")


def qsentry(*args: str, blocked: bool = False) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-c", BLOCKED_MAIN, *args] if blocked else [sys.executable, "-m", "qsentry", *args]
    return subprocess.run(cmd, cwd=ROOT, env=env(), capture_output=True, text=True, timeout=120)


class _EvalInputs(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.events = self.dir / "events.jsonl"
        self.events.write_text("")
        self.eval_args = ["--gt", str(GT), "--events", str(self.events), "--allow-unmapped", "--quiet"]


class LogLevelTests(_EvalInputs):
    def assert_bad_argument(self, res: subprocess.CompletedProcess) -> None:
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("--log-level", res.stderr)

    def test_unknown_level_before_eval_is_exit_2(self):
        for level_args in (["--log-level", "foo"], ["--log-level=FOO"], ["--log-level", "10"], ["--log-level="]):
            with self.subTest(level_args):
                self.assert_bad_argument(qsentry(*level_args, "eval", *self.eval_args, "--gate"))
                self.assert_bad_argument(qsentry(*level_args, "eval", *self.eval_args, "--gate", blocked=True))

    def test_unknown_level_before_another_command_is_exit_2(self):
        self.assert_bad_argument(qsentry("--log-level", "foo", "probe", str(self.dir / "missing.mp4")))

    def test_misspelt_option_is_not_taken_for_the_log_level(self):
        # '--log-levelX' is no spelling of --log-level: a bad argument, not an eval run at level INFO
        res = qsentry("--log-levelX", "eval", *self.eval_args)
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertNotIn("Traceback", res.stderr)

    def test_valid_levels_route_to_eval(self):
        for level_args in (["--log-level", "debug"], ["--log-level=WARNING"], ["--log", "ERROR"]):
            with self.subTest(level_args):
                res = qsentry(*level_args, "eval", *self.eval_args, "--out", str(self.dir / "r.json"))
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("summary", json.loads((self.dir / "r.json").read_text()))

    def test_gate_failure_keeps_exit_1(self):
        res = qsentry("--log-level", "INFO", "eval", *self.eval_args, "--gate")
        self.assertEqual(res.returncode, 1, res.stderr)


class EvalEntryTests(_EvalInputs):
    def test_python_m_qsentry_eval_needs_only_the_standard_library(self):
        out = self.dir / "r.json"
        for level_args in ([], ["--log-level", "DEBUG"]):
            with self.subTest(level_args):
                res = qsentry(*level_args, "eval", *self.eval_args, "--out", str(out), blocked=True)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertNotIn("Traceback", res.stderr)
                self.assertNotIn("FFmpeg", res.stderr)  # no attempt to route PyAV's logging
                self.assertIn("summary", json.loads(out.read_text()))

    def test_qsentry_eval_loads_no_third_party_module(self):
        probe = ("import sys; sys.modules.setdefault('openvino.tools.ovc', None)\n"
                 "import runpy\n"
                 "try:\n"
                 "    runpy.run_module('qsentry', run_name='__main__', alter_sys=True)\n"
                 "except SystemExit as e:\n"
                 f"    print(sorted(m for m in {HEAVY!r} if m in sys.modules), e.code)\n")
        res = subprocess.run([sys.executable, "-c", probe, "eval", *self.eval_args], cwd=ROOT, env=env(),
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(res.stdout.strip().splitlines()[-1], "[] 0", res.stderr)

    def test_other_commands_still_load_the_product(self):
        # only 'eval' takes the light route; 'run' still reports a config error as before (exit 2)
        res = qsentry("run", "-c", str(self.dir / "missing.yaml"))
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn("config error", res.stderr)


if __name__ == "__main__":
    unittest.main()
