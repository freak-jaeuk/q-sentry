"""Multi-process layout (``pipeline.ingest_workers``): ingest worker processes over shared memory.

* Video-clock mode, 2 workers x 2 channels: per-channel results byte-identical to the
  single-process pipeline (MUST-13 AC2), tracker fields included.
* Live mode, 2 workers x 2 channels: KPI-01 accounting closes per channel, worker counters reach
  status.json, the inference side's outcomes reach the workers (feedback).
* A worker killed with SIGKILL (a process this test's pipeline started) is restarted; its channels'
  counters continue and still add up, sequence numbers stay in order, the other worker is not
  disturbed, and nothing is left in /dev/shm, the run directory or the process table.
* ``qsentry run`` stops cleanly on SIGINT and on SIGTERM; when it is killed, its workers stop by
  themselves and unlink their segments.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT
from tests.integration.helpers import CLIPS, MANIFEST, channel, read_results, run_pipeline, wait_until
from qsentry.app import Pipeline
from qsentry.common.config import parse_config
from qsentry.transport.shm import SHM_DIR, parse_segment_name

IPPP = str(CLIPS / "people_720p25_ippp.mp4")


def per_channel(text: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in text.splitlines():
        out.setdefault(json.loads(line)["ch"], []).append(line)
    return out


def outcomes(c: dict) -> int:
    """Every sample ends in exactly one bucket (KPI-01 accounting, design 7장)."""
    return (c["in_deadline"] + c["late"] + c["dropped_age"] + c["dropped_no_slot"] + c["dropped_rate"]
            + c["infer_errors"] + c["resize_errors"] + c["dropped_transport"])


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            return fh.read().rsplit(b")", 1)[1].split()[0] != b"Z"
    except OSError:
        return False


class MultiProcessCase(unittest.TestCase):
    def setUp(self) -> None:
        self.shm_before = set(os.listdir(SHM_DIR))
        self.tmp = tempfile.TemporaryDirectory(prefix="qsmp")
        self.out = Path(self.tmp.name)
        self.pids: list[int] = []
        self.instances: set[str] = set()  # instance ids of the pipelines this test started

    def register(self, p: Pipeline) -> None:
        """Remember a started pipeline's instance id (multi-process layout only)."""
        if getattr(p, "instance_id", None):
            self.instances.add(p.instance_id)

    def own_segments(self) -> list[str]:
        """New segments of this test's pipelines. Other pipelines on the host (a development run, a
        service) may create segments meanwhile; they are neither counted nor removed here."""
        new = set(os.listdir(SHM_DIR)) - self.shm_before
        return sorted(n for n in new if (s := parse_segment_name(n)) is not None and s.instance_id in self.instances)

    def tearDown(self) -> None:
        for pid in self.pids:  # only processes this test's pipeline started
            if alive(pid):
                os.kill(pid, signal.SIGKILL)
        leftover = self.own_segments()
        for name in leftover:
            os.unlink(SHM_DIR / name)
        self.tmp.cleanup()
        self.assertEqual(leftover, [], "segments left in /dev/shm")

    def assert_clean(self) -> None:
        self.assertTrue(self.instances, "no multi-process pipeline was registered")
        self.assertEqual(self.own_segments(), [], "segments left in /dev/shm")
        self.assertFalse((self.out / "run").exists(), "run directory left behind")
        self.assertEqual([pid for pid in self.pids if alive(pid)], [], "worker processes left behind")


class VideoClockTests(MultiProcessCase):
    def test_two_workers_match_the_single_process_pipeline(self):
        clips = {"ippp": "people_720p25_ippp.mp4", "ibbp": "people_720p25_ibbp.mp4",
                 "p30": "people_720p30_ippp.mp4", "ntsc": "people_720p2997_ippp.mp4"}
        lines, statuses = {}, {}
        for workers in (0, 2):
            out = self.out / f"w{workers}"
            raw = {"pipeline": {"mode": "video", "ingest_workers": workers},
                   "channels": [{"id": cid, "url": str(CLIPS / name), "pacing": "asap"} for cid, name in clips.items()]}
            statuses[workers], _ = run_pipeline(raw, out, during=self.register)
            lines[workers] = per_channel((out / "results.jsonl").read_text())
        multi, single = statuses[2], statuses[0]
        self.assertEqual(multi["layout"], "multiprocess")
        self.assertEqual([w["channels"] for w in multi["workers"]], [["ippp", "ibbp"], ["p30", "ntsc"]])
        self.assertEqual([w["state"] for w in multi["workers"]], ["finished", "finished"])
        self.assertEqual(multi["transport"]["kind"], "shm")
        for cid in clips:
            m, s = channel(multi, cid), channel(single, cid)
            for key in ("packets", "frames_decoded", "samples", "in_deadline", "dropped_no_slot", "seq_gaps", "status"):
                self.assertEqual(m[key], s[key], (cid, key))
            self.assertEqual(m["samples"], 40, cid)
            self.assertEqual(m["kpi01"], {"decode_complete": True, "samples_complete": True}, cid)
            self.assertEqual(len(lines[2][cid]), 40, cid)
            self.assertEqual(lines[2][cid], lines[0][cid], cid)  # byte-identical per channel, tracks included
            rows = [json.loads(x) for x in lines[2][cid]]
            self.assertTrue(any(r["trk"] for r in rows), cid)
            self.assertTrue(all(len(r["det_tid"]) == len(r["dets"]) for r in rows), cid)
        self.assertEqual(self.instances, {multi["transport"]["instance"]})
        self.assertEqual(self.own_segments(), [])
        self.assertFalse((self.out / "w2" / "run").exists())


class LiveTests(MultiProcessCase):
    def start(self, raw: dict) -> Pipeline:
        raw.setdefault("model", {"manifest": MANIFEST})
        raw["output"] = {"dir": str(self.out), "status_interval_s": 0.5, **raw.get("output", {})}
        p = Pipeline(parse_config(raw, base_dir=ROOT))
        p.start()
        self.register(p)
        self.assertTrue(wait_until(lambda: len(p.workers.alive_pids()) == len(p.workers.workers), 10))
        self.pids += p.workers.alive_pids()
        return p

    def test_two_workers_in_live_mode(self):
        raw = {"pipeline": {"mode": "live", "ingest_workers": 2},
               "channels": [{"id": f"cam{i}", "url": IPPP, "loop": True} for i in range(4)]}
        p = self.start(raw)
        try:
            time.sleep(6.0)
        finally:
            p.stop()
        status = p.status()
        rows = read_results(self.out)
        for i in range(4):
            cid = f"cam{i}"
            c = channel(status, cid)
            self.assertEqual(c["worker"], i // 2)
            self.assertEqual(c["frames_decoded"], c["packets"], cid)
            self.assertGreaterEqual(c["samples"], 25, cid)
            self.assertEqual(c["samples"], outcomes(c), cid)
            self.assertGreaterEqual(c["in_deadline"], 0.9 * c["samples"], cid)
            self.assertEqual(c["seq_gaps"], 0, cid)
            self.assertEqual(c["status"], "stopped", cid)
            self.assertEqual(c["tracker"]["updates"], c["in_deadline"] + c["late"], cid)
            mine = [r for r in rows if r["ch"] == cid]
            self.assertEqual([r["seq"] for r in mine], list(range(len(mine))), cid)
            ages = [r["perf"]["age_ms"] for r in mine if r["status"] == "ok"]
            self.assertTrue(ages and all(0 <= a < 300 for a in ages), (min(ages), max(ages)))
            self.assertTrue(all("track_ms" in r["perf"] for r in mine if r["status"] == "ok"))
        for w in status["workers"]:
            self.assertEqual((w["state"], w["restarts"], w["exit_codes"]), ("stopped", 0, [0]))
            self.assertGreater(w["cpu_s"], 0.0)
            self.assertGreater(w["transport"]["feedback_received"], 0)  # the rate control sees P/late/age
            self.assertEqual(w["transport"]["dropped_no_slot"], 0)
        t = status["transport"]
        frames = sum(c["samples"] - c["dropped_no_slot"] - c["dropped_rate"] - c["resize_errors"]
                     for c in status["channels"])
        self.assertEqual((t["published"], t["received"], t["producers_closed"], t["producers_lost"]),
                         (frames, frames, 2, 0))
        self.assertGreater(status["process_cpu_s"], sum(w["cpu_s"] for w in status["workers"]))
        self.assert_clean()

    def test_killed_worker_is_restarted_and_counters_continue(self):
        raw = {"pipeline": {"mode": "live", "ingest_workers": 2},
               "channels": [{"id": f"cam{i}", "url": IPPP, "loop": True} for i in range(4)]}
        p = self.start(raw)
        try:
            time.sleep(4.0)
            before = p.status()
            victim = before["workers"][0]["pid"]
            other = before["workers"][1]["pid"]
            self.assertIn(victim, self.pids)
            t_kill = time.monotonic()
            os.kill(victim, signal.SIGKILL)
            self.assertTrue(wait_until(lambda: channel(p.status(), "cam0")["status"] == "worker_lost", 5))
            self.assertTrue(wait_until(lambda: p.workers.workers[0].state == "running", 15))
            restart_s = time.monotonic() - t_kill
            self.pids += p.workers.alive_pids()
            time.sleep(4.0)
            during = p.status()
        finally:
            p.stop()
        status = p.status()
        w0, w1 = status["workers"]
        self.assertEqual((w0["starts"], w0["restarts"], w0["exit_codes"]), (2, 1, [-signal.SIGKILL, 0]))
        self.assertNotEqual(w0["pid"], victim)
        self.assertEqual(w0["generation"], 2)  # the new producer unlinked the dead one's segment
        self.assertEqual((w1["pid"], w1["restarts"], w1["exit_codes"]), (other, 0, [0]))
        self.assertLess(restart_s, 10.0)
        self.assertEqual(status["server"]["worker_restarts"], 1)
        self.assertEqual(status["transport"]["producers_lost"], 1)
        rows = read_results(self.out)
        for i in range(4):
            cid = f"cam{i}"
            c, b = channel(status, cid), channel(before, cid)
            for key in ("packets", "frames_decoded", "samples", "in_deadline", "connects"):
                self.assertGreater(c[key], b[key], (cid, key))  # counters continue across the restart
            self.assertGreater(channel(during, cid)["samples"], b["samples"], cid)
            self.assertEqual(c["samples"], outcomes(c), cid)  # still adds up after the kill
            seqs = [r["seq"] for r in rows if r["ch"] == cid]
            self.assertTrue(all(y > x for x, y in zip(seqs, seqs[1:])), cid)  # order kept across processes
            self.assertEqual(len(seqs) + c["seq_gaps"], seqs[-1] + 1, cid)
        for cid in ("cam2", "cam3"):  # the other worker was not disturbed
            c = channel(status, cid)
            self.assertEqual((c["seq_gaps"], c["dropped_transport"], c["crashes"], c["dropped_no_slot"]), (0, 0, 0, 0))
            seqs = [r["seq"] for r in rows if r["ch"] == cid]
            self.assertEqual(seqs, list(range(len(seqs))), cid)
            self.assertEqual(len(seqs), c["samples"], cid)
        self.assert_clean()


class CommandLineTests(MultiProcessCase):
    def run_cli(self, stop: signal.Signals | None, run_s: float = 6.0) -> tuple[subprocess.Popen, str, dict]:
        cfg = self.out / "cfg.json"
        cfg.write_text(json.dumps({
            "pipeline": {"mode": "live", "ingest_workers": 2}, "model": {"manifest": MANIFEST},
            "output": {"dir": str(self.out), "status_interval_s": 0.5},
            "channels": [{"id": f"c{i}", "url": IPPP, "loop": True} for i in range(3)],
        }))
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="")
        proc = subprocess.Popen([sys.executable, "-m", "qsentry", "--log-level", "WARNING", "run", "-c", str(cfg)],
                                cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            status_path = self.out / "status.json"
            self.assertTrue(wait_until(lambda: status_path.exists() and all(
                w.get("state") == "running" for w in json.loads(status_path.read_text())["workers"]), 30))
            first = json.loads(status_path.read_text())
            self.pids += [w["pid"] for w in first["workers"]]
            self.instances.add(first["transport"]["instance"])
            time.sleep(run_s)
            if stop is None:
                proc.kill()
                proc.communicate(timeout=30)  # EOF once the workers, which share its stderr, are gone too
                return proc, "", {}
            proc.send_signal(stop)
            out, _err = proc.communicate(timeout=60)
        finally:
            if proc.poll() is None:  # pragma: no cover - only after a failed assertion
                proc.kill()
                proc.communicate()
        return proc, out, json.loads((self.out / "status.json").read_text())

    def check_clean_stop(self, stop: signal.Signals) -> None:
        proc, out, status = self.run_cli(stop)
        self.assertEqual(proc.returncode, 0, out)
        self.assertIn("worker 0:", out)
        self.assertEqual([w["state"] for w in status["workers"]], ["stopped", "stopped"])
        for c in status["channels"]:
            self.assertEqual(c["samples"], outcomes(c), c["channel_id"])
            self.assertEqual(c["status"], "stopped")
        left = sorted(p.name for p in self.out.iterdir() if p.suffix != ".jsonl")
        self.assertEqual(left, ["cfg.json", "status.json"])
        self.assert_clean()

    def test_sigterm_stops_workers_and_cleans_up(self):
        self.check_clean_stop(signal.SIGTERM)

    def test_sigint_stops_workers_and_cleans_up(self):
        self.check_clean_stop(signal.SIGINT)

    def test_workers_stop_when_the_inference_process_is_killed(self):
        self.run_cli(None, run_s=2.0)
        self.assertTrue(wait_until(lambda: not any(alive(pid) for pid in self.pids), 10))
        # The workers closed their producers: segments and worker locks are gone. Only the dead
        # consumer's socket and lock stay; the next consumer on this run directory replaces them.
        self.assertTrue(self.instances)
        self.assertEqual(self.own_segments(), [])
        self.assertEqual(sorted(os.listdir(self.out / "run")), ["infer.sock", "infer.sock.lock"])


if __name__ == "__main__":
    unittest.main()
