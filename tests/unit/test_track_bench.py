"""Tracker CPU cost with 60 objects per sample (analysis MUST-03 AC5: at most 3 ms per update).

The scene is pre-computed so only ``update`` is timed. CPU time is the process CPU time around
each call (``time.process_time_ns``), which a busy shared server inflates far less than wall
time. Run it pinned to one core, e.g. ``QSENTRY_TEST_CPUS=3 tools/run_tests.sh
tests.unit.test_track_bench -v``; the measured values are printed.
"""

from __future__ import annotations

import os
import time
import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.track import MultiObjectTracker, TrackState

N_OBJECTS = 60
N_SAMPLES = 400
WARMUP = 25
BUDGET_MS = 3.0


def crowd_scene(n_objects: int = N_OBJECTS, n_samples: int = N_SAMPLES, seed: int = 7):
    """Pedestrians bouncing inside a 1920x1080 frame at 5 fps, sizes by image row, 3% box jitter,
    plus a few low-score clutter boxes. Returns a list of (boxes, scores, classes) per sample."""
    rng = np.random.default_rng(seed)
    w_frame, h_frame = 1920.0, 1080.0
    pos = np.column_stack([rng.uniform(100, w_frame - 100, n_objects), rng.uniform(150, h_frame - 50, n_objects)])
    vel = rng.uniform(-120, 120, (n_objects, 2)) * np.array([1.0, 0.4])
    frames = []
    for _ in range(n_samples):
        pos += vel * 0.2
        for axis, hi in ((0, w_frame - 60), (1, h_frame - 40)):
            low_hit = pos[:, axis] < 60
            high_hit = pos[:, axis] > hi
            vel[low_hit | high_hit, axis] *= -1
            pos[:, axis] = np.clip(pos[:, axis], 60, hi)
        h = 60 + 180 * pos[:, 1] / h_frame
        w = 0.4 * h
        jit = rng.standard_normal((n_objects, 4)) * 0.03
        cx = pos[:, 0] + jit[:, 0] * w
        cy = pos[:, 1] + jit[:, 1] * h
        ww = w * (1 + jit[:, 2])
        hh = h * (1 + jit[:, 3])
        boxes = np.column_stack([cx - ww / 2, cy - hh, cx + ww / 2, cy]).astype(np.float32)
        scores = np.clip(0.55 + 0.4 * rng.random(n_objects), 0, 1).astype(np.float32)
        clutter = np.column_stack([rng.uniform(0, 1800, 5), rng.uniform(0, 900, 5)])
        cbox = np.column_stack([clutter, clutter + [40.0, 100.0]]).astype(np.float32)
        frames.append((np.concatenate([boxes, cbox]),
                       np.concatenate([scores, rng.uniform(0.1, 0.35, 5).astype(np.float32)]),
                       np.zeros(n_objects + 5, np.int16)))
    return frames


def measure(frames) -> dict:
    trk = MultiObjectTracker()
    cpu, wall, n_conf = [], [], []
    for k, (b, s, c) in enumerate(frames):
        c0 = time.process_time_ns()
        w0 = time.perf_counter_ns()
        upd = trk.update(b, s, c, k / 5)
        w1 = time.perf_counter_ns()
        c1 = time.process_time_ns()
        if k >= WARMUP:
            cpu.append((c1 - c0) / 1e6)
            wall.append((w1 - w0) / 1e6)
            n_conf.append(sum(1 for o in upd.tracks if o.state is TrackState.CONFIRMED))
    cpu_a, wall_a = np.array(cpu), np.array(wall)
    return {
        "updates": len(cpu),
        "cpu_ms_mean": float(cpu_a.mean()), "cpu_ms_p50": float(np.percentile(cpu_a, 50)),
        "cpu_ms_p95": float(np.percentile(cpu_a, 95)), "cpu_ms_max": float(cpu_a.max()),
        "wall_ms_p50": float(np.percentile(wall_a, 50)), "wall_ms_p95": float(np.percentile(wall_a, 95)),
        "confirmed_mean": float(np.mean(n_conf)), "tracks_created": trk.stats.created,
        "allowed_cpus": len(os.sched_getaffinity(0)),
    }


class TrackerCostTests(unittest.TestCase):
    def test_sixty_objects_within_budget(self):
        frames = crowd_scene()
        r = measure(frames)
        print("\n[track bench] " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                            for k, v in r.items()))
        self.assertGreaterEqual(r["confirmed_mean"], 0.9 * N_OBJECTS)  # the tracker really holds ~60 tracks
        self.assertLessEqual(r["cpu_ms_p50"], BUDGET_MS)
        self.assertLessEqual(r["cpu_ms_p95"], BUDGET_MS)


if __name__ == "__main__":
    unittest.main()
