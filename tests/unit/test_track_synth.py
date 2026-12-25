"""Deterministic synthetic scenes for the tracker tests, plus checks of the generator itself.

A scene is a list of :class:`SynthObject`. Each object has a ground-truth id, a class, a box
size, a presence interval, a centre path (a function of time) and optional hidden intervals
(occlusion: no detection). :func:`detections_at` renders the detections of one sample with
optional box jitter drawn from a seeded generator, so every run of a test sees identical input.
"""

from __future__ import annotations

import math
import unittest
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.track import MultiObjectTracker, TrackerConfig, TrackState, TrackUpdate

FRAME_W, FRAME_H = 1920.0, 1080.0
PathFn = Callable[[float], tuple[float, float]]


def linear(x0: float, y0: float, vx: float, vy: float, t0: float = 0.0) -> PathFn:
    """Constant velocity (pixels per second) from (x0, y0) at time t0."""
    return lambda t: (x0 + vx * (t - t0), y0 + vy * (t - t0))


def waypoints(points: list[tuple[float, float, float]]) -> PathFn:
    """Piecewise-linear path through (t, x, y) points; constant outside the range."""
    ts = [p[0] for p in points]

    def fn(t: float) -> tuple[float, float]:
        if t <= ts[0]:
            return points[0][1], points[0][2]
        for (ta, xa, ya), (tb, xb, yb) in zip(points, points[1:]):
            if t <= tb:
                f = (t - ta) / (tb - ta)
                return xa + f * (xb - xa), ya + f * (yb - ya)
        return points[-1][1], points[-1][2]

    return fn


@dataclass
class SynthObject:
    gid: int
    path: PathFn
    w: float = 70.0
    h: float = 180.0
    cls: int = 0
    t_in: float = 0.0
    t_out: float = math.inf
    score: float | Callable[[float], float] = 0.9
    hidden: list[tuple[float, float]] = field(default_factory=list)  # open intervals (a, b): no detection
    hide_fn: Callable[[float], bool] | None = None                    # extra occlusion rule

    def present(self, t: float) -> bool:
        return self.t_in - 1e-9 <= t <= self.t_out + 1e-9

    def visible(self, t: float) -> bool:
        if not self.present(t):
            return False
        if any(a + 1e-9 < t < b - 1e-9 for a, b in self.hidden):
            return False
        return not (self.hide_fn is not None and self.hide_fn(t))

    def box(self, t: float) -> tuple[float, float, float, float]:
        cx, cy = self.path(t)
        return cx - self.w / 2, cy - self.h / 2, cx + self.w / 2, cy + self.h / 2

    def score_at(self, t: float) -> float:
        return float(self.score(t)) if callable(self.score) else float(self.score)


def sample_times(t_end: float, fps: float = 5.0, t_start: float = 0.0) -> list[float]:
    n0 = int(round(t_start * fps))
    n1 = int(round(t_end * fps))
    return [k / fps for k in range(n0, n1 + 1)]


def detections_at(objs: list[SynthObject], t: float, rng: np.random.Generator | None = None,
                  jitter: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Boxes (clipped to the frame), scores, classes and ground-truth ids, highest score first.

    ``jitter`` is the standard deviation of centre and size noise as a fraction of the box size.
    The generator draws the same number of values for every object present, so the noise of one
    object does not depend on which others are visible.
    """
    rows = []
    for o in objs:
        if not o.present(t):
            continue
        x1, y1, x2, y2 = o.box(t)
        if rng is not None and jitter > 0:
            n = rng.standard_normal(4)
            cx = 0.5 * (x1 + x2) + jitter * o.w * n[0]
            cy = 0.5 * (y1 + y2) + jitter * o.h * n[1]
            w = o.w * (1 + jitter * n[2])
            h = o.h * (1 + jitter * n[3])
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        if not o.visible(t):
            continue
        cx1, cy1 = max(x1, 0.0), max(y1, 0.0)
        cx2, cy2 = min(x2, FRAME_W), min(y2, FRAME_H)
        if (cx2 - cx1) < 0.25 * (x2 - x1) or (cy2 - cy1) < 0.25 * (y2 - y1):
            continue  # mostly outside the frame: not detected
        rows.append((-o.score_at(t), o.gid, [cx1, cy1, cx2, cy2], o.score_at(t), o.cls))
    rows.sort(key=lambda r: (r[0], r[1]))
    if not rows:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int16), []
    boxes = np.array([r[2] for r in rows], np.float32)
    scores = np.array([r[3] for r in rows], np.float32)
    classes = np.array([r[4] for r in rows], np.int16)
    return boxes, scores, classes, [r[1] for r in rows]


@dataclass
class RunLog:
    times: list[float]
    updates: list[TrackUpdate]
    gids: list[list[int]]                 # ground-truth id of each detection, per sample

    def assignments(self, confirmed_only: bool = True) -> dict[int, list[tuple[float, int]]]:
        """gid -> [(t, track id)] for samples where the gid's detection fed a reported track."""
        out: dict[int, list[tuple[float, int]]] = {}
        for t, upd, gids in zip(self.times, self.updates, self.gids):
            for o in upd.tracks:
                if o.det_index < 0:
                    continue
                if confirmed_only and o.state is not TrackState.CONFIRMED:
                    continue
                out.setdefault(gids[o.det_index], []).append((t, o.id))
        return out

    def id_switches(self) -> int:
        """Changes of confirmed track id along each ground-truth object's matched samples."""
        n = 0
        for seq in self.assignments().values():
            ids = [tid for _, tid in seq]
            n += sum(1 for a, b in zip(ids, ids[1:]) if a != b)
        return n

    def ids_of(self, gid: int) -> list[int]:
        """Distinct confirmed track ids that carried ``gid``, in order of first use."""
        seen: list[int] = []
        for _, tid in self.assignments().get(gid, []):
            if tid not in seen:
                seen.append(tid)
        return seen

    def gids_of_track(self) -> dict[int, set[int]]:
        out: dict[int, set[int]] = {}
        for gid, seq in self.assignments().items():
            for _, tid in seq:
                out.setdefault(tid, set()).add(gid)
        return out

    def first_confirmed_sample(self, gid: int) -> int | None:
        """1-based index, among the samples where ``gid`` was detected, of its first confirmed match."""
        k = 0
        for upd, gids in zip(self.updates, self.gids):
            if gid not in gids:
                continue
            k += 1
            d = gids.index(gid)
            for o in upd.tracks:
                if o.det_index == d and o.state is TrackState.CONFIRMED:
                    return k
        return None

    def track_at(self, t: float, gid: int):
        for tt, upd, gids in zip(self.times, self.updates, self.gids):
            if abs(tt - t) < 1e-9 and gid in gids:
                d = gids.index(gid)
                return next((o for o in upd.tracks if o.det_index == d), None)
        return None


def run_scene(objs: list[SynthObject], times: list[float], config: TrackerConfig | None = None,
              jitter: float = 0.0, seed: int = 0, tracker: MultiObjectTracker | None = None) -> RunLog:
    trk = tracker or MultiObjectTracker(config or TrackerConfig())
    rng = np.random.default_rng(seed)
    updates, gids_all = [], []
    for k, t in enumerate(times):
        boxes, scores, classes, gids = detections_at(objs, t, rng, jitter)
        updates.append(trk.update(boxes, scores, classes, t_s=t, pts=int(round(t * 90000))))
        gids_all.append(gids)
    return RunLog(list(times), updates, gids_all)


class GeneratorTests(unittest.TestCase):
    def test_same_seed_same_detections(self):
        objs = [SynthObject(1, linear(100, 500, 120, 0)), SynthObject(2, linear(900, 500, -80, 10))]
        a = [detections_at(objs, t, np.random.default_rng(3), 0.05) for t in sample_times(2)]
        b = [detections_at(objs, t, np.random.default_rng(3), 0.05) for t in sample_times(2)]
        for (ba, sa, ca, ga), (bb, sb, cb, gb) in zip(a, b):
            np.testing.assert_array_equal(ba, bb)
            self.assertEqual(ga, gb)

    def test_hidden_interval_is_open_and_frame_clipping(self):
        o = SynthObject(1, linear(500, 500, 0, 0), hidden=[(1.0, 2.0)])
        self.assertTrue(o.visible(1.0))
        self.assertFalse(o.visible(1.2))
        self.assertTrue(o.visible(2.0))
        edge = SynthObject(2, linear(10, 500, 0, 0), w=100)
        boxes, _, _, _ = detections_at([edge], 0.0)
        self.assertEqual(float(boxes[0, 0]), 0.0)
        self.assertAlmostEqual(float(boxes[0, 2]), 60.0, places=4)

    def test_sample_times_are_exact_grid(self):
        ts = sample_times(3.0)
        self.assertEqual(len(ts), 16)
        self.assertEqual(ts[5], 1.0)
        self.assertEqual(ts[15], 3.0)


if __name__ == "__main__":
    unittest.main()
