"""P2D-08: ``qsentry eval --status`` on the status.json of a real video-clock run.

configs/example_rules.yaml (the people test clip, 8 s at 5 fps; media off) runs to 'finished' with
40 observed samples, so the eval's evidence-based exposure of the clip is 40 / 5 = 8.0 s. The test
pins the status.json keys the eval reads (channels[].channel_id, status, analysis_fps,
rules.observed) end to end: a producer that renames one of them breaks it.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from tests import ROOT
from tests.integration.helpers import CLIPS, MANIFEST
from qsentry.app import Pipeline
from qsentry.cli import main as cli_main
from qsentry.common.config import parse_config

CONFIG = ROOT / "configs/example_rules.yaml"


class EvalStatusOfARealRunTests(unittest.TestCase):
    def test_exposure_of_the_example_run_is_8_s(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            raw = yaml.safe_load(CONFIG.read_text())
            raw["channels"][0]["url"] = str(CLIPS / "people_720p25_ippp.mp4")
            raw["output"] = {"dir": str(out), "status_interval_s": 0}
            raw["model"] = {"manifest": MANIFEST}
            raw["media"]["enabled"] = False
            p = Pipeline(parse_config(raw, base_dir=CONFIG.parent))
            p.start()
            try:
                p.wait()
            finally:
                p.stop()
            status_path = out / "status.json"
            status = json.loads(status_path.read_text())
            (ch,) = status["channels"]
            self.assertEqual((ch["channel_id"], ch["status"], ch["analysis_fps"], ch["rules"]["observed"]),
                             ("cam01", "finished", 5.0, 40))
            gt = Path(d) / "gt.json"
            gt.write_text(json.dumps({"version": 1, "clips": [{"channel": "cam01", "duration_s": 8.0, "normal": True,
                                                                "source": "people test clip as event-free footage"}]}))
            report_path = Path(d) / "report.json"
            code = cli_main(["eval", "--gt", str(gt), "--events", str(out / "events.jsonl"), "--candidates",
                             str(out / "candidates.jsonl"), "--status", str(status_path), "--out", str(report_path),
                             "--quiet"])
            self.assertEqual(code, 0)
            report = json.loads(report_path.read_text())
        (c,) = report["clips"]
        self.assertEqual((c["exposure_s"], c["analysed_s"], c["channel_status"]), (8.0, 8.0, "finished"))
        inputs = report["inputs"]
        self.assertEqual((inputs["exposure"], inputs["clips_short_analysis"], inputs["normal_channels_not_finished"]),
                         ("status", [], []))
        self.assertEqual(inputs["status_files"][0]["run"], 1)
        self.assertAlmostEqual(report["summary"]["normal"]["hours"], 8.0 / 3600.0, places=6)
        self.assertGreater(report["summary"]["normal"]["fp"], 0)  # the run's alarms are false alarms here


if __name__ == "__main__":
    unittest.main()
