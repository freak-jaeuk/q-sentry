"""End-to-end pipeline on files: counters (KPI-01), sampling, determinism (MUST-13 AC2)."""

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT
from tests.integration.helpers import CLIPS, MANIFEST, channel, run_pipeline
from qsentry.app import Pipeline
from qsentry.common.config import parse_config


def per_channel(data: bytes) -> dict[str, list[bytes]]:
    """Lines of each channel in file order (lines of different channels interleave freely)."""
    out: dict[str, list[bytes]] = {}
    for line in data.splitlines():
        out.setdefault(json.loads(line)["ch"], []).append(line)
    return out


class VideoClockTests(unittest.TestCase):
    def run_video(self, clips: dict[str, str], out: Path):
        raw = {"pipeline": {"mode": "video"},
               "channels": [{"id": cid, "url": str(CLIPS / name), "pacing": "asap"} for cid, name in clips.items()]}
        return run_pipeline(raw, out)

    def test_counters_and_people(self):
        with tempfile.TemporaryDirectory() as d:
            status, lines = self.run_video({"ippp": "people_720p25_ippp.mp4", "ibbp": "people_720p25_ibbp.mp4"}, Path(d))
        for cid in ("ippp", "ibbp"):
            c = channel(status, cid)
            self.assertEqual(c["packets"], 200, cid)
            self.assertEqual(c["frames_decoded"], 200, cid)  # D = E, including frames flushed at the end
            self.assertEqual(c["samples"], 40, cid)  # 8 s at 5 fps
            self.assertEqual(c["in_deadline"], 40, cid)
            self.assertEqual(c["dropped_age"] + c["dropped_no_slot"], 0, cid)
            rows = [r for r in lines if r["ch"] == cid]
            self.assertEqual([r["seq"] for r in rows], list(range(40)), cid)  # in order, none missing
            with_person = sum(1 for r in rows if any(d[0] == "person" for d in r["dets"]))
            self.assertGreaterEqual(with_person, 35, cid)
            self.assertTrue(all("t_recv" not in r and "perf" not in r for r in rows))

    def test_sampling_intervals_2997(self):
        with tempfile.TemporaryDirectory() as d:
            status, lines = self.run_video({"ntsc": "people_720p2997_ippp.mp4"}, Path(d))
        t = [r["t"] for r in lines]
        iv = [1000 * (b - a) for a, b in zip(t, t[1:])]
        self.assertTrue(all(160 <= x <= 240 for x in iv), (min(iv), max(iv)))
        self.assertEqual(channel(status, "ntsc")["samples"], len(lines))

    def test_deterministic_output(self):
        clips = {"a": "people_720p25_ippp.mp4", "b": "people_720p30_ippp.mp4"}
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            self.run_video(clips, Path(d1))
            self.run_video(clips, Path(d2))
            a = (Path(d1) / "results.jsonl").read_bytes()
            b = (Path(d2) / "results.jsonl").read_bytes()
        # C-12: lines of different channels interleave in completion order; each channel's line
        # sequence must be byte-identical.
        self.assertEqual(per_channel(a), per_channel(b))

    def test_many_channels_lose_no_sample_and_reproduce(self):
        # C-02 / R-02 (MUST-13 AC2): 8 asap channels decode faster than inference; ingest must wait
        # for slots instead of dropping, so two runs give the same per-channel results.
        clips = {f"v{i}": "people_720p25_ippp.mp4" for i in range(8)}
        runs = []
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            for d in (d1, d2):
                status, _ = self.run_video(clips, Path(d))
                runs.append((status, per_channel((Path(d) / "results.jsonl").read_bytes())))
        for status, lines in runs:
            self.assertEqual(status["transport"]["dropped_no_slot"], 0)
            for cid in clips:
                c = channel(status, cid)
                self.assertEqual((c["samples"], c["dropped_no_slot"], c["in_deadline"]), (40, 0, 40), cid)
                self.assertEqual(len(lines[cid]), 40, cid)
        self.assertEqual(runs[0][1], runs[1][1])

    def test_detector_configuration_is_recorded(self):
        # R-16: a threshold override changes detections, so it must show in status and results
        with tempfile.TemporaryDirectory() as d:
            raw = {"pipeline": {"mode": "video"}, "model": {"manifest": MANIFEST, "thresholds": {"person": 0.61}},
                   "channels": [{"id": "v", "url": str(CLIPS / "people_720p25_ippp.mp4"), "pacing": "asap"}]}
            status, lines = run_pipeline(raw, Path(d))
        model = status["model"]
        self.assertEqual(model["thresholds"]["person"], 0.61)
        self.assertEqual(model["class_map"]["0"], "person")
        self.assertEqual(model["max_detections"], 100)
        self.assertEqual(len(model["detector_config_sha256"]), 64)
        self.assertTrue(all(r["cfg"] == model["detector_config_sha256"][:16] for r in lines))
        self.assertTrue(all(det[1] >= 0.61 for r in lines for det in r["dets"] if det[0] == "person"))

    def test_full_results_volume(self):
        # P-04: a failing results file is counted, logged at a bounded rate, and stop() still writes
        # status.json. The link to /dev/full planted at results.jsonl is refused at open since P2D-10
        # (ELOOP; before, every write failed with ENOSPC); counted either way.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "results.jsonl").symlink_to("/dev/full")
            raw = {"pipeline": {"mode": "video"}, "model": {"manifest": MANIFEST},
                   "output": {"dir": str(out), "status_interval_s": 0},
                   "channels": [{"id": "v", "url": str(CLIPS / "people_720p25_ippp.mp4"), "pacing": "asap"}]}
            with self.assertLogs("qsentry.sink.jsonl", level="WARNING") as logs:
                p = Pipeline(parse_config(raw, base_dir=ROOT))  # the refused open warns here (P2D-10)
                p.start()
                p.wait(None)
                p.stop()  # must not raise
            status = json.loads((out / "status.json").read_text())
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(status["results"]["lines_lost"], 40)
        self.assertGreaterEqual(status["results_write_errors"], 1)
        self.assertEqual(status["server"]["results_lines_lost"], 40)


class LiveFileTests(unittest.TestCase):
    def test_realtime_pacing_latency(self):
        raw = {"pipeline": {"mode": "live"}, "output": {"status_interval_s": 0.5},
               "channels": [{"id": f"cam{i}", "url": str(CLIPS / "people_720p25_ippp.mp4")} for i in range(2)]}
        with tempfile.TemporaryDirectory() as d:
            status, lines = run_pipeline(raw, Path(d))
            files = sorted(p.name for p in Path(d).iterdir())
        for i in range(2):
            c = channel(status, f"cam{i}")
            self.assertEqual(c["frames_decoded"], c["packets"])
            self.assertEqual(c["samples"], 40)
            self.assertEqual(c["in_deadline"] + c["late"] + c["dropped_age"], 40)
            self.assertGreaterEqual(c["in_deadline"], 38)  # shared server: allow a little jitter
            self.assertLess(c["latency_ms"]["p50"], 200)
            self.assertEqual(c["age_ms"]["n"], c["in_deadline"] + c["late"])  # R-12
            self.assertIn(c["analysis_state"], ("stopped", "normal", "degraded"))
            self.assertEqual(c["kpi01"]["decode_complete"], True)
        self.assertTrue(all("t_recv" in r and "perf" in r for r in lines))
        self.assertEqual(status["model"]["precision_effective"], status["model"]["precision_requested"])
        # C-15: the status thread and stop() never share a temporary file; none is left behind
        self.assertIn("status.json", files)
        self.assertFalse([f for f in files if f.endswith(".tmp")], files)
        # P-03: live results go to a rotated file; R-12: server gauges
        self.assertTrue(any(f.startswith("results-") and f.endswith(".jsonl") for f in files), files)
        for key in ("process_cpu_cores", "rss_mb", "disk_free_mb", "queue_depth", "free_slots", "clock_steps"):
            self.assertIn(key, status["server"])


if __name__ == "__main__":
    unittest.main()
