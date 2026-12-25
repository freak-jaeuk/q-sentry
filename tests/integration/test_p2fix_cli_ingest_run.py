"""P2R-54 (C093): ``qsentry run`` exits non-zero when every channel ended ``failed``.

A batch script that runs one clip at a time (the evaluation workflow, 17장) must be able to tell a
clip that was never analysed (missing file, not a video) from a clip without alarms. The exit code
``cli.EXIT_ALL_CHANNELS_FAILED`` (3) for 'every channel ended failed' is final since P2D-16, which
added ``cli.EXIT_INCOMPLETE`` (4) for an otherwise incomplete video-clock run and 3 for any failed
channel in live mode: tests/integration/test_p2d_s_run.py and tests/unit/test_p2d_s_cli.py.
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
from qsentry import cli

MANIFEST = ROOT / "models/dfine-n-coco/manifest.json"


def run_cli(cfg: dict, d: Path) -> subprocess.CompletedProcess:
    path = d / "cfg.json"  # YAML is a superset of JSON
    path.write_text(json.dumps(cfg))
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-m", "qsentry", "--log-level", "WARNING", "run", "-c", str(path)],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)


class RunExitCodeTests(unittest.TestCase):
    def test_every_channel_failed_is_not_exit_0(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "notvideo.mp4").write_text("this is not a video\n")
            res = run_cli({"pipeline": {"mode": "video"}, "model": {"manifest": str(MANIFEST)},
                           "output": {"dir": str(d / "out"), "status_interval_s": 0},
                           "channels": [{"id": "cam01", "url": str(d / "missing.mp4"), "pacing": "asap"},
                                        {"id": "cam02", "url": str(d / "notvideo.mp4"), "pacing": "asap"}]}, d)
            status = json.loads((d / "out/status.json").read_text())
        self.assertEqual({c["channel_id"]: c["status"] for c in status["channels"]},
                         {"cam01": "failed", "cam02": "failed"})
        self.assertNotEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.returncode, cli.EXIT_ALL_CHANNELS_FAILED, res.stderr)
        self.assertEqual(cli.EXIT_ALL_CHANNELS_FAILED, 3)  # final (P2D-16)
        self.assertIn("channel cam01 failed: open failed", res.stderr)
        self.assertIn("channel cam02 failed: open failed", res.stderr)
        self.assertIn("every channel failed", res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assertIn("results:", res.stdout)  # the summary is still printed

    def test_finished_channel_is_exit_0(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            res = run_cli({"pipeline": {"mode": "video"}, "model": {"manifest": str(MANIFEST)},
                           "output": {"dir": str(d / "out"), "status_interval_s": 0},
                           "channels": [{"id": "cam01", "url": str(ROOT / "tests/data/clips/people_720p25_ippp.mp4"),
                                         "pacing": "asap"}]}, d)
            status = json.loads((d / "out/status.json").read_text())
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(status["channels"][0]["status"], "finished")
        self.assertNotIn("failed", res.stderr)


class FailedChannelsHelperTests(unittest.TestCase):
    def test_all_channels_failed(self):
        failed = {"channel_id": "a", "status": "failed"}
        self.assertEqual(cli.all_channels_failed({"channels": [failed, {**failed, "channel_id": "b"}]}),
                         [failed, {**failed, "channel_id": "b"}])
        for channels in ([], [{"channel_id": "a", "status": "stopped"}], [{"channel_id": "a", "status": "finished"}]):
            with self.subTest(channels):
                self.assertEqual(cli.all_channels_failed({"channels": channels}), [])
        self.assertEqual(cli.all_channels_failed({}), [])


if __name__ == "__main__":
    unittest.main()
