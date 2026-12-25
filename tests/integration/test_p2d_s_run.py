"""``qsentry run`` end to end after P2D-10, P2D-13 and P2D-16.

Every case runs ``python -m qsentry run`` in a child process on the test clip:

* P2D-16 exit codes: video-clock 3 when every channel failed (kept), 4 when the run is otherwise
  incomplete (a missing file next to a good clip, a run cut by --duration, a refused events or
  results file), 0 when complete; live mode 3 when any channel failed. stderr lines as specified.
* P2D-10 output files in a real run: under umask 022 the four files are 0640 and the product-made output folder
  0750; planted links at results.jsonl and events.jsonl leave their targets intact and are counted
  (the run goes on and exits 4); a FIFO without a reader at events.jsonl never blocks the start.
* P2D-10 folder check: an output or status folder that others can write is refused (exit 2, 'config error:', no
  file made); a group-writable one runs with one WARNING naming it.
* P2D-13: a configured run_dir that its group can write is refused before any socket or lock file
  exists (exit 2, 'config error:').
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests import ROOT

MANIFEST = str(ROOT / "models/dfine-n-coco/manifest.json")
CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")
# The entry zone and rule of configs/example_rules.yaml: candidates and alarms on the test clip.
RULES = {"zones": [{"id": "entry", "polygon": [[0.8, 0.35], [1.0, 0.35], [1.0, 0.6], [0.8, 0.6]],
                    "anchor": "bottom_center", "classes": ["person"]}],
         "rules": [{"id": "intr-entry", "type": "intrusion", "zone": "entry", "trigger": "id_free"}]}


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def run_cli(cfg: dict, d: Path, *extra: str, umask: int | None = None,
            timeout: float = 300) -> subprocess.CompletedProcess:
    path = d / "cfg.json"  # YAML is a superset of JSON
    path.write_text(json.dumps(cfg))
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    pre = (lambda: os.umask(umask)) if umask is not None else None
    return subprocess.run([sys.executable, "-m", "qsentry", "--log-level", "WARNING", "run", "-c", str(path), *extra],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout, preexec_fn=pre)


def config(out: Path, *channels: dict, mode_: str = "video", **output) -> dict:
    return {"pipeline": {"mode": mode_}, "model": {"manifest": MANIFEST},
            "output": {"dir": str(out), "status_interval_s": 0, **output}, "channels": list(channels)}


def good(cid: str = "cam01", **kw) -> dict:
    return {"id": cid, "url": CLIP, "pacing": "asap", **RULES, **kw}


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = Path(self._tmp.name)
        self.out = self.d / "out"

    def status(self) -> dict:
        return json.loads((self.out / "status.json").read_text())


class ExitCodeTests(Case):
    def test_complete_run_is_0_and_its_files_are_0640(self):
        res = run_cli(config(self.out, good()), self.d, umask=0o022)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotIn("run:", res.stderr)
        self.assertEqual(oct(mode(self.out)), oct(0o750))
        for name in ("results.jsonl", "events.jsonl", "candidates.jsonl", "status.json"):
            self.assertEqual(oct(mode(self.out / name)), oct(0o640), name)
        st = self.status()
        self.assertEqual(st["channels"][0]["status"], "finished")
        self.assertGreater(st["channels"][0]["events"]["alarms"], 0)

    def test_a_missing_file_next_to_a_good_clip_is_4(self):
        res = run_cli(config(self.out, {"id": "cam01", "url": str(self.d / "missing.mp4"), "pacing": "asap"},
                             good("cam02")), self.d)
        self.assertEqual(res.returncode, 4, res.stderr)
        lines = [x for x in res.stderr.splitlines() if x.startswith(("channel ", "run: "))]
        self.assertEqual(len(lines), 2, res.stderr)
        self.assertTrue(lines[0].startswith("channel cam01 failed: open failed"), lines[0])
        self.assertEqual(lines[1], f"run: incomplete (exit 4): 1 of 2 channel(s) not finished; details in "
                                   f"{self.out / 'status.json'}")
        self.assertEqual({c["channel_id"]: c["status"] for c in self.status()["channels"]},
                         {"cam01": "failed", "cam02": "finished"})
        self.assertIn("results:", res.stdout)

    def test_a_run_cut_by_duration_is_4(self):
        res = run_cli(config(self.out, {"id": "cam01", "url": CLIP}), self.d, "--duration", "1")  # realtime pacing
        self.assertEqual(res.returncode, 4, res.stderr)
        self.assertIn("channel cam01 stopped: no error text", res.stderr)
        self.assertIn("run: incomplete (exit 4): 1 of 1 channel(s) not finished; details in", res.stderr)
        self.assertEqual(self.status()["channels"][0]["status"], "stopped")

    def test_live_one_failed_channel_is_3(self):
        res = run_cli(config(self.out, {"id": "cam01", "url": str(self.d / "missing.mp4")},
                             {"id": "cam02", "url": CLIP, "loop": True}, mode_="live"), self.d, "--duration", "3")
        self.assertEqual(res.returncode, 3, res.stderr)
        lines = [x for x in res.stderr.splitlines() if x.startswith(("channel ", "run: "))]
        self.assertEqual(len(lines), 2, res.stderr)
        self.assertTrue(lines[0].startswith("channel cam01 failed: "), lines[0])
        self.assertEqual(lines[1], f"run: 1 of 2 channel(s) failed (exit 3); details in {self.out / 'status.json'}")


class PlantedEntryTests(Case):
    def test_links_at_results_and_events_are_refused_and_counted(self):
        self.out.mkdir(mode=0o750)
        victims = {}
        for name in ("results.jsonl", "events.jsonl"):
            victims[name] = self.d / f"victim-{name}"
            victims[name].write_text("ORIGINAL\n")
            (self.out / name).symlink_to(victims[name])
        res = run_cli(config(self.out, good()), self.d)
        self.assertEqual(res.returncode, 4, res.stderr)
        for name, victim in victims.items():
            self.assertEqual(victim.read_text(), "ORIGINAL\n", name)
            self.assertTrue((self.out / name).is_symlink(), name)
        st = self.status()
        self.assertEqual(st["channels"][0]["status"], "finished")  # the run went on
        server = st["server"]
        self.assertEqual(server["results_lines_lost"], 40)
        self.assertGreaterEqual(server["results_write_errors"], 1)
        self.assertGreater(server["events_lines_lost"], 0)
        self.assertGreaterEqual(server["events_write_errors"], 1)
        self.assertGreater(st["events"]["files"]["candidates"]["lines"], 0)  # the candidates file is written
        self.assertIn("run: incomplete (exit 4): results lines lost 40, results write errors ", res.stderr)

    def test_a_fifo_without_a_reader_at_events_never_blocks(self):
        self.out.mkdir(mode=0o750)
        os.mkfifo(self.out / "events.jsonl")
        try:
            res = run_cli(config(self.out, good()), self.d, timeout=180)
        except subprocess.TimeoutExpired:
            self.fail("qsentry run blocked on a FIFO without a reader at events.jsonl")
        self.assertEqual(res.returncode, 4, res.stderr)
        self.assertTrue(stat.S_ISFIFO(os.lstat(self.out / "events.jsonl").st_mode))
        self.assertGreaterEqual(self.status()["server"]["events_write_errors"], 1)


class FolderTests(Case):
    def test_an_output_folder_others_can_write_is_refused(self):
        self.out.mkdir()
        self.out.chmod(0o777)
        res = run_cli(config(self.out, good()), self.d)
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn(f"config error: output folder {self.out} is writable by others (mode 0777)", res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assertEqual(os.listdir(self.out), [])  # no file was made

    def test_a_group_writable_output_folder_runs_with_one_warning(self):
        self.out.mkdir()
        self.out.chmod(0o770)
        res = run_cli(config(self.out, good()), self.d)
        self.assertEqual(res.returncode, 0, res.stderr)
        warned = [x for x in res.stderr.splitlines() if "WARNING" in x and str(self.out) in x]
        self.assertEqual(len(warned), 1, res.stderr)
        self.assertIn("0770", warned[0])

    def test_a_status_folder_others_can_write_is_refused(self):
        shared = self.d / "shared"
        shared.mkdir()
        shared.chmod(0o777)
        res = run_cli(config(self.out, good(), status_path=str(shared / "status.json")), self.d)
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn(f"config error: status folder {shared} is writable by others (mode 0777)", res.stderr)
        self.assertEqual(os.listdir(shared), [])
        self.assertFalse((self.out / "results.jsonl").exists())

    def test_a_configured_run_dir_its_group_can_write_is_refused(self):
        run_dir = self.d / "rundir"
        run_dir.mkdir()
        run_dir.chmod(0o770)
        cfg = config(self.out, good(), good("cam02"))
        cfg["pipeline"].update({"ingest_workers": 1, "run_dir": str(run_dir)})
        res = run_cli(cfg, self.d)
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn(f"config error: run directory {run_dir} is writable by group or others (mode 0770)", res.stderr)
        self.assertIn("pipeline.run_dir", res.stderr)
        self.assertEqual(os.listdir(run_dir), [])  # no infer.sock.lock, no socket

    def test_a_run_dir_below_a_file_is_a_config_error(self):
        blocker = self.d / "blocker"
        blocker.write_text("x")
        cfg = config(self.out, good())
        cfg["pipeline"].update({"ingest_workers": 1, "run_dir": str(blocker / "run")})
        res = run_cli(cfg, self.d)
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn(f"config error: run directory {blocker / 'run'} cannot be created (", res.stderr)
        self.assertNotIn("Traceback", res.stderr)
        self.assertEqual(blocker.read_text(), "x")

    def test_a_refused_run_dir_leaves_the_previous_output_files_untouched(self):
        # The run folder is checked before any output file is opened: in video-clock mode the results,
        # candidates and events files of the previous run are not truncated by a run that is refused.
        self.out.mkdir(mode=0o750)
        previous = {name: f'{{"previous": "{name}"}}\n'.encode() * 3
                    for name in ("results.jsonl", "candidates.jsonl", "events.jsonl")}
        for name, data in previous.items():
            (self.out / name).write_bytes(data)
        run_dir = self.d / "rundir"
        run_dir.mkdir()
        run_dir.chmod(0o770)
        cfg = config(self.out, good())
        cfg["pipeline"].update({"ingest_workers": 1, "run_dir": str(run_dir)})
        res = run_cli(cfg, self.d)
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn(f"config error: run directory {run_dir} is writable by group or others (mode 0770)", res.stderr)
        for name, data in previous.items():
            self.assertEqual((self.out / name).read_bytes(), data, name)
        self.assertEqual(sorted(os.listdir(self.out)), sorted(previous))  # no status.json, nothing else
        self.assertEqual(os.listdir(run_dir), [])


if __name__ == "__main__":
    unittest.main()
