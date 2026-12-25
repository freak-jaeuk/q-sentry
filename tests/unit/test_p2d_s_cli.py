"""The ``qsentry`` command line after P2D-16, P2D-10, P2D-13 and P2D-03.

* P2D-16: ``run``'s exit code depends on the mode. Video-clock: 3 when every channel ended
  'failed', 4 when the run is otherwise incomplete (a channel not 'finished', or lines lost, write
  errors or unemitted results in status.json's server block), else 0. Live: 3 when any channel
  ended 'failed', else 0. With 3 or 4, stderr lists each failed or incomplete channel with its
  masked last_error, then one summary line.
* P2D-10/P2D-13: a refused output, status or run folder is a ``ConfigError`` raised while the Pipeline is
  built: ``run`` and ``bench`` print ``config error: ...`` and exit 2.
* P2D-10: ``bench --json-out`` writes a new file 0640 and refuses a planted link (exit 2).
* P2D-03: the help of ``bench --media`` states the re-notification rule.

``_run_pipeline`` is replaced by a stub: no model runs here.
"""

from __future__ import annotations

import io
import json
import os
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests import ROOT
from qsentry import cli
from qsentry.common.config import ConfigError
from qsentry.metrics.counters import ChannelCounters

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")
MANIFEST = str(ROOT / "models/dfine-n-coco/manifest.json")


def status(mode: str, *channels: tuple[str, str, str | None], **server) -> dict:
    return {"mode": mode, "layout": "single", "elapsed_s": 1, "process_cpu_s": 1, "cpu_cores_avg": 1,
            "allowed_cpus": 8, "model": {"model_id": "m", "precision_effective": "f32"}, "tracker": None,
            "channels": [{**ChannelCounters(cid).snapshot(), "status": st, "last_error": err}
                         for cid, st, err in channels],
            "results": {"file": "results.jsonl"}, "output_dir": "/data/out", "server": server,
            "status_path": "/data/out/status.json"}


class RunExitTests(unittest.TestCase):
    def test_video_clock_all_failed_is_3(self):
        code, lines = cli.run_exit(status("video", ("cam01", "failed", "open failed: FileNotFoundError"),
                                          ("cam02", "failed", None)))
        self.assertEqual((code, cli.EXIT_ALL_CHANNELS_FAILED), (3, 3))
        self.assertEqual(lines, ["channel cam01 failed: open failed: FileNotFoundError",
                                 "channel cam02 failed: no error text",
                                 "run: every channel failed (exit 3); details in /data/out/status.json"])

    def test_video_clock_partly_failed_or_cut_is_4(self):
        code, lines = cli.run_exit(status("video", ("cam01", "failed", "open failed"), ("cam02", "finished", None)))
        self.assertEqual((code, cli.EXIT_INCOMPLETE), (4, 4))
        self.assertEqual(lines, ["channel cam01 failed: open failed",
                                 "run: incomplete (exit 4): 1 of 2 channel(s) not finished; details in "
                                 "/data/out/status.json"])
        code, lines = cli.run_exit(status("video", ("cam01", "stopped", None)))  # a signal or --duration
        self.assertEqual(code, 4)
        self.assertEqual(lines[0], "channel cam01 stopped: no error text")

    def test_video_clock_lost_lines_and_write_errors_are_4(self):
        code, lines = cli.run_exit(status("video", ("cam01", "finished", None), ("cam02", "stopped", None),
                                          results_lines_lost=3, results_write_errors=1, events_lines_lost=11,
                                          events_write_errors=2, results_unemitted=5))
        self.assertEqual(code, 4)
        self.assertEqual(lines, [
            "channel cam02 stopped: no error text",
            "run: incomplete (exit 4): 1 of 2 channel(s) not finished, results lines lost 3, results write errors 1, "
            "events lines lost 11, events write errors 2, results unemitted 5; details in /data/out/status.json"])
        for key in ("results_lines_lost", "results_write_errors", "events_lines_lost", "events_write_errors",
                    "results_unemitted"):
            with self.subTest(key):
                code, lines = cli.run_exit(status("video", ("cam01", "finished", None), **{key: 1}))
                self.assertEqual(code, 4)
                self.assertEqual(len(lines), 1)  # no channel line: every channel finished
                self.assertIn(key.replace("_", " ") + " 1", lines[0])

    def test_video_clock_complete_is_0(self):
        self.assertEqual(cli.run_exit(status("video", ("cam01", "finished", None), results_lines_lost=0)), (0, []))
        no_server = status("video", ("cam01", "finished", None))
        del no_server["server"]  # absent keys read 0
        self.assertEqual(cli.run_exit(no_server), (0, []))

    def test_live_any_failed_is_3_and_a_stop_is_0(self):
        code, lines = cli.run_exit(status("live", ("cam01", "failed", "open failed"), ("cam02", "stopped", None),
                                          events_lines_lost=4))
        self.assertEqual(code, 3)
        self.assertEqual(lines, ["channel cam01 failed: open failed",
                                 "run: 1 of 2 channel(s) failed (exit 3); details in /data/out/status.json"])
        code, lines = cli.run_exit(status("live", ("cam01", "failed", None), ("cam02", "failed", None)))
        self.assertEqual((code, lines[-1]), (3, "run: every channel failed (exit 3); details in /data/out/status.json"))
        self.assertEqual(cli.run_exit(status("live", ("cam01", "stopped", None), results_lines_lost=9)), (0, []))

    def test_last_error_is_masked(self):
        code, lines = cli.run_exit(status("video", ("cam01", "failed", "rtsp://admin:hunter2@10.0.0.1/s timed out")))
        self.assertEqual(code, 3)
        self.assertNotIn("hunter2", "\n".join(lines))


class RunCommandTests(unittest.TestCase):
    def run_cmd(self, result) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("qsentry.common.config.load_config", return_value=object()), \
                mock.patch.object(cli, "_run_pipeline", side_effect=[result]), redirect_stdout(out), \
                redirect_stderr(err):
            code = cli.cmd_run(SimpleNamespace(config="x.yaml", duration=None))
        return code, out.getvalue(), err.getvalue()

    def test_exit_code_and_stderr_lines(self):
        code, out, err = self.run_cmd(status("video", ("cam01", "failed", "open failed"), ("cam02", "finished", None)))
        self.assertEqual(code, 4)
        self.assertIn("results:", out)  # the summary is still printed
        self.assertEqual(err.splitlines(), ["channel cam01 failed: open failed",
                                            "run: incomplete (exit 4): 1 of 2 channel(s) not finished; details in "
                                            "/data/out/status.json"])

    def test_a_refused_folder_is_a_config_error(self):
        code, out, err = self.run_cmd(ConfigError("output folder /x is writable by others (mode 0777); use a "
                                                  "folder only the service user can write"))
        self.assertEqual(code, 2)
        self.assertEqual(err.strip(), "config error: output folder /x is writable by others (mode 0777); use a "
                                      "folder only the service user can write")
        self.assertEqual(out, "")


class BenchTests(unittest.TestCase):
    def args(self, d: Path, json_out: str | None) -> SimpleNamespace:
        return SimpleNamespace(channels=1, clip=CLIP, rules=0, rules_dwell=10.0, rules_stagger=0.0, mode="video",
                               manifest=MANIFEST, precision="auto", out=str(d / "out"), workers=0, no_track=False,
                               media=False, seconds=1.0, json_out=json_out)

    def bench(self, d: Path, json_out: str | None, result) -> tuple[int, str]:
        err = io.StringIO()
        with mock.patch.object(cli, "_run_pipeline", side_effect=[result]), redirect_stdout(io.StringIO()), \
                redirect_stderr(err):
            code = cli.cmd_bench(self.args(d, json_out))
        return code, err.getvalue()

    def test_json_out_is_0640_and_masked(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            st = status("video", ("bench00", "finished", "rtsp://admin:hunter2@h/s"))
            old = os.umask(0o022)
            try:
                code, err = self.bench(d, str(d / "bench.json"), st)
            finally:
                os.umask(old)
            self.assertEqual(code, 0, err)
            self.assertEqual(oct(stat.S_IMODE(os.lstat(d / "bench.json").st_mode)), oct(0o640))
            text = (d / "bench.json").read_text()
            self.assertNotIn("hunter2", text)
            self.assertEqual(json.loads(text)["channels"][0]["channel_id"], "bench00")

    def test_json_out_refuses_a_planted_link(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            victim = d / "victim.txt"
            victim.write_text("ORIGINAL")
            (d / "bench.json").symlink_to(victim)
            code, err = self.bench(d, str(d / "bench.json"), status("video", ("bench00", "finished", None)))
            self.assertEqual(code, 2)
            self.assertIn(f"cannot write --json-out {d / 'bench.json'}: ", err)
            self.assertEqual(victim.read_text(), "ORIGINAL")

    def test_a_refused_folder_is_a_config_error(self):
        with tempfile.TemporaryDirectory() as d:
            code, err = self.bench(Path(d), None, ConfigError("output folder /x is writable by others (mode 0777)"))
        self.assertEqual(code, 2)
        self.assertIn("config error: output folder /x is writable by others", err)


class HelpTests(unittest.TestCase):
    def test_bench_media_help_states_the_renotify_rule(self):
        parser = cli.build_parser()
        bench = parser._subparsers._group_actions[0].choices["bench"]
        (action,) = [a for a in bench._actions if "--media" in a.option_strings]
        self.assertEqual(action.help, "with --rules: a snapshot and a clip for the first alarm of each incident, and "
                                      "for a re-notification only new evidence (a snapshot of an evidence sample the "
                                      "incident has none of; a clip when it lies outside the incident's clips)")

    def test_docstring_no_longer_says_provisional(self):
        self.assertNotIn("provisional", cli.__doc__)
        self.assertIn("EXIT_INCOMPLETE", cli.__doc__)


if __name__ == "__main__":
    unittest.main()
