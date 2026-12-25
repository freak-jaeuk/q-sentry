"""Rule engine CPU cost per sample: 8 zones x 3 rules (24 rules, plus a variant with 8 lines), 20
walking people (20 detections, about 20 tracks from the real tracker) at 5 fps in a 1920x1080 frame.

Design target: p95 <= 0.2 ms on one core. The scene is pre-computed (detections and tracker
reports) so only ``ChannelRules.update`` is timed, with the thread CPU clock. Run it pinned to one
core, e.g. ``QSENTRY_TEST_CPUS=3 tools/run_tests.sh tests.unit.test_rules_bench -v``; the measured
values are printed. The assertion is a loose guard for a shared server, not the target.
"""

from __future__ import annotations

import os
import time
import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.types import Detections
from qsentry.rules import ChannelRules, parse_channel_rules
from qsentry.track import ChannelTracker, TrackerConfig

W, H = 1920, 1080
N_PEOPLE = 20
N_SAMPLES = 450
WARMUP = 50
GUARD_P95_MS = 1.0


def crowd(n: int = N_PEOPLE, samples: int = N_SAMPLES, seed: int = 3) -> list[Detections]:
    """People bouncing in the lower part of the frame, sizes by image row, 2% box jitter."""
    rng = np.random.default_rng(seed)
    pos = np.column_stack([rng.uniform(100, W - 100, n), rng.uniform(300, H - 20, n)])
    vel = rng.uniform(-150, 150, (n, 2)) * np.array([1.0, 0.4])
    out = []
    for _ in range(samples):
        pos += vel * 0.2
        for axis, lo, hi in ((0, 60, W - 60), (1, 250, H - 5)):
            bad = (pos[:, axis] < lo) | (pos[:, axis] > hi)
            vel[bad, axis] *= -1
            pos[:, axis] = np.clip(pos[:, axis], lo, hi)
        h = 80 + 160 * pos[:, 1] / H
        w = 0.4 * h
        j = rng.standard_normal((n, 2)) * 0.02
        cx = pos[:, 0] + j[:, 0] * w
        y2 = pos[:, 1] + j[:, 1] * h
        boxes = np.column_stack([cx - w / 2, y2 - h, cx + w / 2, y2]).astype(np.float32)
        out.append(Detections(boxes, np.full(n, 0.8, np.float32), np.zeros(n, np.int16)))
    return out


def stress_config(with_lines: bool):
    """8 zones (half of them concave), each with 3 rules: intrusion (ID-free), and either a
    track-triggered intrusion and loitering (zones only) or loitering and a crossing of its own line."""
    zones, lines, rules = [], [], []
    for k in range(8):
        x0 = 0.03 + (k % 4) * 0.24
        y0 = 0.35 + (k // 4) * 0.32
        poly = [[x0, y0], [x0 + 0.2, y0], [x0 + 0.2, y0 + 0.28], [x0, y0 + 0.28]]
        if k % 2:
            poly.insert(3, [x0 + 0.1, y0 + 0.12])
        zones.append({"id": f"z{k}", "polygon": poly})
        rules.append({"id": f"i{k}", "type": "intrusion", "zone": f"z{k}"})
        rules.append({"id": f"o{k}", "type": "loitering", "zone": f"z{k}"})
        if with_lines:
            lines.append({"id": f"l{k}", "points": [[x0 + 0.1, y0 - 0.02], [x0 + 0.1, y0 + 0.3]]})
            rules.append({"id": f"c{k}", "type": "line_crossing", "line": f"l{k}"})
        else:
            rules.append({"id": f"t{k}", "type": "intrusion", "zone": f"z{k}", "trigger": "track"})
    return parse_channel_rules({"zones": zones, "lines": lines, "rules": rules}, {}, "bench")


def measure(cfg, frames, reports) -> dict:
    rules = ChannelRules("bench", 0, cfg)
    cpu = []
    n_cand = 0
    for k, (det, rep) in enumerate(zip(frames, reports)):
        t = k * 0.2
        c0 = time.thread_time_ns()
        out = rules.update(seq=k, pts=k * 18000, t_s=t, wall_s=t, src_w=W, src_h=H, detections=det, tracks=rep,
                           observed=True)
        c1 = time.thread_time_ns()
        n_cand += len(out.candidates)
        if k >= WARMUP:
            cpu.append((c1 - c0) / 1e6)
    a = np.array(cpu)
    return {"updates": a.size, "cpu_ms_p50": float(np.percentile(a, 50)), "cpu_ms_p95": float(np.percentile(a, 95)),
            "cpu_ms_mean": float(a.mean()), "cpu_ms_max": float(a.max()), "candidates": n_cand,
            "rules": len(cfg.rules), "allowed_cpus": len(os.sched_getaffinity(0))}


class RuleCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = crowd()
        tracker = ChannelTracker(TrackerConfig())
        cls.reports = [tracker.update(d, k * 0.2, k * 18000) for k, d in enumerate(cls.frames)]
        cls.tracks_mean = float(np.mean([len(r.tracks) for r in cls.reports[WARMUP:]]))

    def check(self, name: str, with_lines: bool) -> None:
        r = measure(stress_config(with_lines), self.frames, self.reports)
        print(f"\n[rules bench] {name}: tracks_mean={self.tracks_mean:.1f} "
              + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
        self.assertEqual(r["rules"], 24)
        self.assertGreater(r["candidates"], 0)  # the scene really triggers the rules
        self.assertLessEqual(r["cpu_ms_p95"], GUARD_P95_MS)

    def test_eight_zones_three_rules(self):
        self.check("8 zones x 3 rules", with_lines=False)

    def test_eight_zones_with_lines(self):
        self.check("8 zones + 8 lines, 3 rules each", with_lines=True)


if __name__ == "__main__":
    unittest.main()
