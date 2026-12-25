"""Adversarial scenarios for the tracker (analysis MUST-03 AC1-AC6, R-E1, R-E3, R-E4, MUST-08 AC3).

Hostile inputs: box jitter, detections missing every other sample, score and class flicker, a
crowd of 60 with depth occlusion, two walkers crossing behind a pillar, PTS gaps, backward steps
and repeats, tiny, huge, edge-clipped and malformed boxes, 2-3 fps streams and a 5 -> 3 -> 2 fps
step-down, random hostile input, and a channel without detections for minutes (bounded memory).

Every scene is deterministic: fixed paths, box jitter from seeded generators. The bounds on ID
switches in the crowd are regression guards measured on this implementation (2026-11-26), not
targets; the analysis sets the real targets on the evaluation set (8.3).
"""

from __future__ import annotations

import json
import math
import time
import tracemalloc
import unittest
import warnings

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.types import ProductClass
from qsentry.track import MultiObjectTracker, TrackerConfig, TrackState, TrackUpdate, update_fields
from tests.unit.test_track_synth import RunLog, SynthObject, detections_at, linear, run_scene, sample_times, waypoints

PERSON = int(ProductClass.PERSON)
BICYCLE = int(ProductClass.BICYCLE)
CAR = int(ProductClass.CAR)
BUS = int(ProductClass.BUS)
TRUCK = int(ProductClass.TRUCK)
REFERENCE_CONFIRMATION = TrackerConfig(tentative_fuse_score=True, center_gate=None, tentative_max_misses=0)
EMPTY = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int16))


def every_other(t: float, phase: int = 1) -> bool:
    """Hide rule: True (hidden) on every other 5 fps sample."""
    return int(round(t * 5)) % 2 == phase


def check_invariants(tc: unittest.TestCase, upd: TrackUpdate, n_det: int, cfg: TrackerConfig) -> None:
    """Structural invariants every update must satisfy, whatever the input."""
    ids = [o.id for o in upd.tracks]
    tc.assertEqual(ids, sorted(set(ids)), "ids unique and sorted")
    tc.assertLessEqual(len(ids), cfg.max_tracks)
    tc.assertEqual(len(upd.det_track_ids), n_det)
    used = [i for i in upd.det_track_ids if i >= 0]
    tc.assertEqual(len(used), len(set(used)), "one detection per track")
    by_id = {o.id: o for o in upd.tracks}
    for d, tid in enumerate(upd.det_track_ids):
        if tid >= 0:
            tc.assertEqual(by_id[tid].det_index, d)
    tc.assertFalse(set(upd.removed_ids) & set(ids), "removed ids are not live")
    for o in upd.tracks:
        tc.assertTrue(all(math.isfinite(v) for v in o.box), o)
        tc.assertLessEqual(o.first_seen_s, o.last_seen_s)
        tc.assertLessEqual(o.last_seen_s, upd.t_s + 1e-9)
        tc.assertGreaterEqual(o.hits, 1)
        if o.det_index >= 0:
            tc.assertEqual(upd.det_track_ids[o.det_index], o.id)
        ts = [p[0] for p in o.trajectory]
        tc.assertEqual(ts, sorted(ts))
        if ts:
            tc.assertGreaterEqual(ts[0], upd.t_s - cfg.trajectory_s - 1e-6)
    json.dumps(update_fields(upd), allow_nan=False)  # strict JSON: no NaN or inf anywhere


def tracked_bytes(filters: list[tracemalloc.Filter]) -> int:
    """Bytes currently allocated from the files the filters select (tracemalloc must be running)."""
    return sum(s.size for s in tracemalloc.take_snapshot().filter_traces(filters).statistics("filename"))


def walkers() -> list[SynthObject]:
    return [SynthObject(1, linear(200, 300, 105, 10)),
            SynthObject(2, linear(1700, 500, -140, 0), w=64, h=165),
            SynthObject(3, linear(900, 1000, 20, -60), w=60, h=150),
            SynthObject(4, linear(600, 700, 0, 0), w=80, h=200),
            SynthObject(5, linear(1300, 200, -40, 30), w=50, h=130)]


class JitterTests(unittest.TestCase):
    def test_moderate_jitter_keeps_every_identity(self):
        # Box jitter as a fraction of box size (centre and size): 5 % keeps every identity in 20
        # seeds; 8 % may fragment a few tracks but never swaps two objects.
        for jitter, max_fragmented in ((0.05, 0), (0.08, 5)):
            fragmented = swapped = 0
            for seed in range(20):
                log = run_scene(walkers(), sample_times(12.0), jitter=jitter, seed=seed)
                fragmented += sum(1 for g in range(1, 6) if len(log.ids_of(g)) != 1)
                swapped += sum(1 for gids in log.gids_of_track().values() if len(gids) > 1)
            with self.subTest(jitter=jitter):
                self.assertEqual(swapped, 0)
                self.assertLessEqual(fragmented, max_fragmented)

    def test_heavy_jitter_keeps_invariants_and_never_mixes_separated_objects(self):
        # 15 % jitter fragments tracks, but objects that stay more than three box sizes apart (beyond
        # the widest gate, 2.4 box sizes after a missed sample) never share one.
        cfg = TrackerConfig()
        objs = [SynthObject(1, linear(100, 150, 60, 0)), SynthObject(2, linear(1800, 150, -60, 0)),
                SynthObject(3, linear(400, 750, 0, 0)), SynthObject(4, linear(1500, 750, -40, 0))]
        for seed in range(5):
            trk = MultiObjectTracker(cfg)
            rng = np.random.default_rng(seed)
            updates, gids = [], []
            for t in sample_times(12.0):
                b, s, c, g = detections_at(objs, t, rng, 0.15)
                upd = trk.update(b, s, c, t)
                check_invariants(self, upd, len(g), cfg)
                updates.append(upd)
                gids.append(g)
            log = RunLog(sample_times(12.0), updates, gids)
            with self.subTest(seed=seed):
                self.assertTrue(all(len(v) == 1 for v in log.gids_of_track().values()))


class FlickerTests(unittest.TestCase):
    """A detection missing every other sample (night, far, partly occluded objects)."""

    def test_new_object_missing_every_other_sample_is_confirmed(self):
        # Speeds in box sizes per sample; 1.6 s centred on the frame so the box stays inside.
        for d in (0.0, 0.2, 0.4, 0.6):
            for direction in ((1, 0), (0, 1), (-0.7071, 0.7071)):
                with self.subTest(d=d, direction=direction):
                    vx, vy = direction[0] * d * 70 * 5, direction[1] * d * 180 * 5
                    obj = SynthObject(1, linear(960 - 0.8 * vx, 540 - 0.8 * vy, vx, vy), hide_fn=every_other)
                    log = run_scene([obj], sample_times(1.6), jitter=0.02, seed=int(10 * d))
                    self.assertEqual(log.first_confirmed_sample(1), 2)  # its second detection
                    self.assertEqual(len(log.ids_of(1)), 1)
                    last = log.track_at(1.6, 1)
                    self.assertEqual(last.first_seen_s, 0.0)  # the dwell clock starts at the first detection
                    # The reference rule (every miss deletes the tentative track) never confirms it.
                    ref = run_scene([obj], sample_times(1.6), REFERENCE_CONFIRMATION, jitter=0.02, seed=int(10 * d))
                    self.assertIsNone(ref.first_confirmed_sample(1))

    def test_fast_flickering_mover_is_confirmed(self):
        # One box width per sample with every other detection missing: 2 widths between
        # detections, within the centre gate scaled by the elapsed time (0.4 s).
        obj = SynthObject(1, linear(500, 540, 350, 0), hide_fn=every_other)
        log = run_scene([obj], sample_times(2.4), jitter=0.01, seed=1)
        self.assertEqual(log.first_confirmed_sample(1), 2)
        self.assertEqual(len(log.ids_of(1)), 1)

    def test_confirmed_object_that_starts_flickering_keeps_its_id(self):
        obj = SynthObject(1, linear(300, 500, 80, 0), hide_fn=lambda t: t > 2.0 and every_other(t))
        log = run_scene([obj], sample_times(12.0), jitter=0.02, seed=4)
        self.assertEqual(len(log.ids_of(1)), 1)
        self.assertEqual([i for upd in log.updates for i in upd.removed_ids], [])
        states = [upd.tracks[0].state for upd in log.updates[12:]]
        self.assertIn(TrackState.LOST, states)
        self.assertTrue(all(s in (TrackState.LOST, TrackState.CONFIRMED) for s in states))

    def test_score_flicker_across_the_high_threshold_is_confirmed(self):
        obj = SynthObject(1, linear(400, 500, 60, 0), score=lambda t: 0.45 if int(round(t * 5)) % 2 == 0 else 0.35)
        log = run_scene([obj], sample_times(8.0), jitter=0.02, seed=5)
        self.assertEqual(len(log.ids_of(1)), 1)
        self.assertLessEqual(log.first_confirmed_sample(1), 3)  # the second high-score detection
        self.assertEqual(log.track_at(8.0, 1).first_seen_s, 0.0)
        ref = run_scene([obj], sample_times(8.0), REFERENCE_CONFIRMATION, jitter=0.02, seed=5)
        self.assertEqual(ref.ids_of(1), [])

    def test_isolated_spurious_detections_are_never_confirmed(self):
        # One false detection per sample, each far (> 3 box sizes) from the two before it.
        trk = MultiObjectTracker()
        spots = [(200 + 500 * (k % 3), 150 + 380 * ((k // 3) % 2)) for k in range(6)]
        removed = []
        for k in range(60):
            x, y = spots[k % 6]
            upd = trk.update(np.array([[x, y, x + 70, y + 180]], np.float32), [0.6], [PERSON], k / 5)
            self.assertTrue(all(o.state is TrackState.TENTATIVE for o in upd.tracks))
            self.assertLessEqual(len(upd.tracks), 2)  # a tentative track lives at most three samples
            removed.extend(upd.removed_ids)
        self.assertEqual(trk.stats.confirmed, 0)
        self.assertEqual(len(removed), 58)

    def test_random_clutter_cost_of_the_miss_tolerance(self):
        # R-E1: a recall device raises false confirmations. With one random false detection per
        # sample (uniform over the frame, far more clutter than a detector at score 0.4 gives),
        # the tolerance confirms about 3x more clutter tracks (measured 31 against 11 in 60 s),
        # but none lives long: far below the 10 s loitering threshold (MUST-04 AC2).
        rng = np.random.default_rng(21)
        frames = [rng.uniform([0, 0], [1850, 900], (1, 2)) for _ in range(300)]
        result = {}
        for tol in (0, 1):
            trk = MultiObjectTracker(TrackerConfig(tentative_max_misses=tol))
            confirmed, first, last = set(), {}, {}
            for k, xy in enumerate(frames):
                upd = trk.update(np.column_stack([xy, xy + [70, 180]]), [0.6], [PERSON], k / 5)
                for o in upd.tracks:
                    first.setdefault(o.id, o.first_seen_s)
                    last[o.id] = k / 5
                    if o.state is TrackState.CONFIRMED:
                        confirmed.add(o.id)
            result[tol] = (len(confirmed), max((last[i] - first[i] for i in confirmed), default=0.0))
        self.assertLessEqual(result[0][0], result[1][0])
        self.assertLessEqual(result[1][0], 4 * result[0][0] + 5)
        self.assertLess(result[1][1], 5.0)

    def test_fragment_next_to_its_track_does_not_take_a_newcomer(self):
        # The walker's detection jumps once (t = 2.0): its track misses and the stray detection
        # starts a tentative track. The track takes the walker back at 2.2. At 2.4 a newcomer
        # appears next to the walker; the stale tentative track overlaps the walker's track, so it
        # must not take the newcomer's detection (that would give the newcomer an id and a dwell
        # clock that started before it appeared).
        walker = SynthObject(1, linear(600, 540, 60, 0))
        newcomer = SynthObject(2, linear(683, 545, 0, 0), t_in=2.4)
        trk = MultiObjectTracker()
        updates, gids = [], []
        for t in sample_times(4.0):
            b, s, c, g = detections_at([walker, newcomer], t)
            if abs(t - 2.0) < 1e-9:
                b = b + np.array([[63.0, 0.0, 63.0, 0.0]], np.float32)  # 0.9 widths off: IoU < 0.2
            updates.append(trk.update(b, s, c, t))
            gids.append(g)
        log = RunLog(sample_times(4.0), updates, gids)
        self.assertEqual(len(log.ids_of(1)), 1)
        newcomer_track = log.track_at(4.0, 2)
        self.assertIsNotNone(newcomer_track)
        self.assertAlmostEqual(newcomer_track.first_seen_s, 2.4)
        self.assertEqual(len(log.ids_of(2)), 1)


class ClassFlickerTests(unittest.TestCase):
    """Detectors flip between similar classes; association runs within class groups."""

    def run_pattern(self, pattern, scores=None, n=40, cfg=None):
        obj = SynthObject(1, linear(300, 500, 80, 0), w=200, h=120, cls=CAR)
        trk = MultiObjectTracker(cfg or TrackerConfig())
        ups = []
        for k in range(n):
            b, s, _, _ = detections_at([obj], k / 5)
            if scores is not None:
                s = np.array([scores[k % len(scores)]], np.float32)
            ups.append(trk.update(b, s, np.array([pattern[k % len(pattern)]], np.int16), k / 5))
        return trk, ups

    def test_vehicle_class_flicker_keeps_one_track(self):
        for pattern in ([CAR, TRUCK], [CAR, TRUCK, TRUCK], [CAR, BUS, TRUCK, CAR], [TRUCK, CAR, CAR, CAR]):
            with self.subTest(pattern=pattern):
                trk, ups = self.run_pattern(pattern)
                self.assertEqual(trk.stats.created, 1)
                self.assertEqual({u.det_track_ids[0] for u in ups}, {1})
                self.assertIs(ups[1].tracks[0].state, TrackState.CONFIRMED)

    def test_reported_class_is_the_highest_summed_score(self):
        _, ups = self.run_pattern([CAR, TRUCK, TRUCK], scores=[0.9, 0.5, 0.5], n=3)
        self.assertEqual([u.tracks[0].label for u in ups], ["car", "car", "truck"])  # 0.9 < 0.5 + 0.5
        _, ups = self.run_pattern([CAR, TRUCK], scores=[0.8, 0.8], n=2)
        self.assertEqual(ups[-1].tracks[0].label, "car")  # tie: smaller class id
        _, ups = self.run_pattern([TRUCK, CAR], scores=[0.8, 0.8], n=2)
        self.assertEqual(ups[-1].tracks[0].label, "car")
        row = update_fields(ups[-1])["trk"][0]
        self.assertEqual(row[1], "car")

    def test_strict_class_groups_split_or_lose_the_vehicle(self):
        singletons = [[c.label] for c in ProductClass]
        # Reference behaviour (per-class association, every miss deletes): never confirmed.
        trk, _ = self.run_pattern([CAR, TRUCK], cfg=TrackerConfig(class_groups=singletons, tentative_max_misses=0))
        self.assertEqual(trk.stats.confirmed, 0)
        self.assertEqual(trk.stats.created, 40)
        # Per-class association with the miss tolerance: two confirmed tracks on one vehicle.
        trk, ups = self.run_pattern([CAR, TRUCK], cfg=TrackerConfig(class_groups=singletons))
        self.assertEqual(trk.stats.confirmed, 2)
        self.assertEqual(len(ups[-1].tracks), 2)

    def test_person_and_bicycle_of_a_cyclist_stay_separate(self):
        rider = SynthObject(1, linear(300, 480, 150, 0), w=60, h=170, cls=PERSON)
        bike = SynthObject(2, linear(300, 520, 150, 0), w=90, h=100, cls=BICYCLE)
        log = run_scene([rider, bike], sample_times(6.0), jitter=0.02, seed=7)
        self.assertEqual(len(log.ids_of(1)), 1)
        self.assertEqual(len(log.ids_of(2)), 1)
        self.assertNotEqual(log.ids_of(1), log.ids_of(2))
        labels = {o.id: o.label for o in log.updates[-1].tracks}
        self.assertEqual(labels[log.ids_of(1)[0]], "person")
        self.assertEqual(labels[log.ids_of(2)[0]], "bicycle")

    def test_three_vehicles_with_random_class_flicker(self):
        rng = np.random.default_rng(11)
        cars = [SynthObject(g, linear(200 + 150 * g, 250 + 260 * g, 120 - 30 * g, 5), w=220, h=130, cls=CAR)
                for g in (1, 2, 3)]
        flips = [CAR, TRUCK, BUS]
        trk = MultiObjectTracker()
        updates, gids = [], []
        for t in sample_times(10.0):
            b, s, c, g = detections_at(cars, t, rng, 0.02)
            c = np.array([flips[int(rng.integers(3))] for _ in g], np.int16)
            updates.append(trk.update(b, s, c, t))
            gids.append(g)
        log = RunLog(sample_times(10.0), updates, gids)
        for g in (1, 2, 3):
            self.assertEqual(len(log.ids_of(g)), 1, g)
        self.assertEqual(log.id_switches(), 0)
        self.assertTrue(all(o.label in ("car", "truck", "bus") for o in updates[-1].tracks))

    def test_class_group_validation(self):
        cfg = TrackerConfig(class_groups=[["person"], ["car", "truck"]])
        self.assertEqual(cfg.class_groups, (("person",), ("car", "truck")))
        self.assertEqual(TrackerConfig.from_mapping(cfg.as_dict()), cfg)
        table = cfg.class_group_table()
        self.assertEqual(table[CAR], table[TRUCK])
        self.assertNotEqual(table[BUS], table[CAR])          # unlisted: a group of its own
        self.assertNotEqual(table[BUS], table[BICYCLE])
        for bad in ("person", [["persn"]], [["car"], ["car"]], [[]], [["car", 2]], None):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TrackerConfig(class_groups=bad)
        for bad in (-1, 4, 1.0, True):
            with self.subTest(tentative_max_misses=bad), self.assertRaises(ValueError):
                TrackerConfig(tentative_max_misses=bad)


def crowd_frame(t: float, params, rng: np.random.Generator, jitter: float = 0.03):
    """60 pedestrians in depth order: a person more than half covered by a nearer one is not
    detected (the detector does not see through people). Returns boxes, scores, classes, gids."""
    x0, foot, w, h, vx, vy = params
    x = x0 + vx * t
    yb = foot + vy * t
    boxes = np.column_stack([x - w / 2, yb - h, x + w / 2, yb])
    iw = np.minimum(boxes[:, None, 2], boxes[None, :, 2]) - np.maximum(boxes[:, None, 0], boxes[None, :, 0])
    ih = np.minimum(boxes[:, None, 3], boxes[None, :, 3]) - np.maximum(boxes[:, None, 1], boxes[None, :, 1])
    covered = np.clip(iw, 0, None) * np.clip(ih, 0, None) / (w * h)[:, None]
    nearer = yb[None, :] > yb[:, None]
    hidden = ((covered > 0.5) & nearer).any(axis=1)
    noise = rng.standard_normal((len(x), 4)) * jitter
    cx = x + noise[:, 0] * w
    cy = yb - h / 2 + noise[:, 1] * h
    ww, hh = w * (1 + noise[:, 2]), h * (1 + noise[:, 3])
    det = np.column_stack([cx - ww / 2, cy - hh / 2, cx + ww / 2, cy + hh / 2])
    det[:, [0, 2]] = np.clip(det[:, [0, 2]], 0, 1920)
    keep = np.flatnonzero(~hidden & (det[:, 2] - det[:, 0] > 0.25 * ww))
    return (det[keep].astype(np.float32), np.full(keep.size, 0.85, np.float32), np.zeros(keep.size, np.int16),
            (keep + 1).tolist())


def crowd_params(seed: int, n: int = 60):
    rng = np.random.default_rng(seed)
    foot = rng.uniform(380, 1060, n)
    h = 60 + 170 * (foot - 300) / 780          # nearer (lower in the image) is larger
    vx = rng.choice([-1, 1], n) * rng.uniform(60, 150, n) * (h / 200)
    return rng.uniform(300, 1620, n), foot, 0.4 * h, h, vx, rng.uniform(-10, 10, n)


class CrowdTests(unittest.TestCase):
    def run_crowd(self, seed: int, cfg: TrackerConfig, check: bool = False):
        params = crowd_params(seed)
        rng = np.random.default_rng(seed + 7)
        trk = MultiObjectTracker(cfg)
        times = sample_times(8.0)
        updates, gids, cpu = [], [], []
        covered = detected = 0
        for t in times:
            b, s, c, g = crowd_frame(t, params, rng)
            c0 = time.process_time_ns()
            upd = trk.update(b, s, c, t)
            cpu.append((time.process_time_ns() - c0) / 1e6)
            if check:
                check_invariants(self, upd, len(g), cfg)
            if t >= 1.0:
                covered += sum(1 for o in upd.tracks if o.state is TrackState.CONFIRMED and o.det_index >= 0)
                detected += len(g)
            updates.append(upd)
            gids.append(g)
        return RunLog(times, updates, gids), covered / detected, cpu

    def test_crowd_of_sixty_with_depth_occlusion(self):
        cfg = TrackerConfig()
        total_sw = total_ref_sw = 0
        cpu_all = []
        for seed in range(5):
            log, coverage, cpu = self.run_crowd(seed, cfg, check=True)
            ref_log, _, _ = self.run_crowd(seed, REFERENCE_CONFIRMATION)
            with self.subTest(seed=seed):
                self.assertGreaterEqual(coverage, 0.97)  # detections fed into confirmed tracks after 1 s
            total_sw += log.id_switches()
            total_ref_sw += ref_log.id_switches()
            cpu_all.extend(cpu)
        # Regression guards (2026-11-26: 133 ID switches over the 5 seeds, 122 with the reference
        # confirmation rule, coverage 0.989-0.995). Motion-only association cannot keep every
        # identity when people overlap; the centre gate adds about 9 % here, below the 1.3-3.5x the
        # analysis measured for distance matching in crowds (R-E3).
        self.assertLessEqual(total_sw, 200)
        self.assertLessEqual(total_sw, 1.3 * total_ref_sw + 5)
        self.assertLessEqual(float(np.percentile(cpu_all, 95)), 3.0)  # MUST-03 AC5, loosely on a shared server

    def test_sixty_new_objects_at_once_are_confirmed_on_the_second_sample(self):
        objs = [SynthObject(g + 1, linear(80 + 150 * (g % 12), 150 + 190 * (g // 12), 30 - (g % 7) * 10, 5),
                            w=50, h=120, t_in=1.0) for g in range(60)]
        log = run_scene(objs, sample_times(3.0), jitter=0.02, seed=2)
        for g in range(1, 61):
            self.assertEqual(log.first_confirmed_sample(g), 2, g)
            self.assertEqual(len(log.ids_of(g)), 1, g)
        self.assertEqual(len({log.ids_of(g)[0] for g in range(1, 61)}), 60)


class OccludedCrossingTests(unittest.TestCase):
    """Two walkers cross while both are hidden behind a pillar (x 880-1040)."""

    PILLAR = (880.0, 1040.0)

    def scene(self, speed_a, speed_b, size_b):
        a = SynthObject(1, linear(300, 540, speed_a, 0), w=70, h=180)
        b = SynthObject(2, linear(1620, 545, -speed_b, 0), w=size_b[0], h=size_b[1])
        for o in (a, b):
            o.hide_fn = (lambda oo: lambda t: self.PILLAR[0] - oo.w / 2 < oo.path(t)[0] < self.PILLAR[1] + oo.w / 2)(o)
        return a, b

    def test_walkers_crossing_behind_a_pillar_keep_their_ids(self):
        cfg = TrackerConfig(lost_buffer_s=2.0)
        for fps in (5.0, 2.5):
            for speed_a, speed_b, size_b in ((150, 150, (70, 180)), (130, 170, (70, 180)), (170, 130, (60, 160)),
                                             (140, 160, (55, 140))):
                a, b = self.scene(speed_a, speed_b, size_b)
                t_meet = (1620 - 300) / (speed_a + speed_b)
                self.assertTrue(a.hide_fn(t_meet) and b.hide_fn(t_meet))  # they really meet behind it
                times = [round(k / fps, 6) for k in range(int(14 * fps) + 1)]
                for seed in range(10):
                    with self.subTest(fps=fps, speeds=(speed_a, speed_b), seed=seed):
                        log = run_scene([a, b], times, cfg, jitter=0.02, seed=seed)
                        self.assertEqual(len(log.ids_of(1)), 1)
                        self.assertEqual(len(log.ids_of(2)), 1)
                        self.assertTrue(all(len(v) == 1 for v in log.gids_of_track().values()))


class TimeTests(unittest.TestCase):
    def feed(self, trk, objs, times, rng=None, jitter=0.0):
        ups = []
        for t in times:
            b, s, c, _ = detections_at(objs, t, rng, jitter)
            ups.append(trk.update(b, s, c, t))
        return ups

    def test_dropped_samples_below_the_reset_threshold_keep_ids(self):
        # 7 dropped samples (1.6 s gap): the missing samples span 1.2 s < 1.5 s, like 7 misses.
        objs = [SynthObject(1, linear(900, 500, 0, 0)), SynthObject(2, linear(300, 700, 60, 0))]
        times = [k / 5 for k in range(20)] + [3.8 + 1.6 + k / 5 for k in range(10)]
        trk = MultiObjectTracker()
        log = run_scene(objs, [round(t, 6) for t in times], tracker=trk)
        self.assertEqual(trk.stats.gap_resets, 0)
        self.assertEqual(len(log.ids_of(1)), 1)
        self.assertEqual(len(log.ids_of(2)), 1)

    def test_gap_whose_missing_samples_span_the_buffer_resets(self):
        for buffer_s, gap_s in ((1.5, 2.0), (1.0, 1.4), (2.0, 2.4)):
            with self.subTest(buffer=buffer_s, gap=gap_s):
                obj = SynthObject(1, linear(900, 500, 0, 0))
                trk = MultiObjectTracker(TrackerConfig(lost_buffer_s=buffer_s))
                ups = self.feed(trk, [obj], sample_times(2.0))
                old_id = ups[-1].tracks[0].id
                upd = self.feed(trk, [obj], [2.0 + gap_s])[0]
                self.assertEqual(trk.stats.gap_resets, 1)
                self.assertEqual(upd.removed_ids, (old_id,))
                self.assertGreater(upd.tracks[0].id, old_id)
                # One interval less is not a reset.
                trk2 = MultiObjectTracker(TrackerConfig(lost_buffer_s=buffer_s))
                self.feed(trk2, [obj], sample_times(2.0))
                upd2 = self.feed(trk2, [obj], [round(2.0 + gap_s - 0.2, 6)])[0]
                self.assertEqual(trk2.stats.gap_resets, 0)
                self.assertEqual(upd2.tracks[0].id, old_id)

    def test_slow_sample_rates_never_reset(self):
        # 0.5 fps is the slowest rate the pipeline accepts; 1 fps with a 1 s buffer from a
        # 29.97 fps source gives intervals just over 1 s. Neither is a gap.
        objs = [SynthObject(1, linear(900, 500, 0, 0)), SynthObject(2, linear(300, 700, 8, 0))]
        for interval, buffer_s in ((2.0, 1.5), (2.0, 1.0), (1.001, 1.0), (0.5005, 1.0)):
            with self.subTest(interval=interval, buffer=buffer_s):
                trk = MultiObjectTracker(TrackerConfig(lost_buffer_s=buffer_s))
                times = [round(k * interval, 6) for k in range(30)]
                log = run_scene(objs, times, tracker=trk, jitter=0.01, seed=1)
                self.assertEqual(trk.stats.gap_resets, 0)
                for g in (1, 2):
                    self.assertEqual(log.first_confirmed_sample(g), 2)
                    self.assertEqual(len(log.ids_of(g)), 1)

    def test_irregular_intervals_with_drops_do_not_reset(self):
        rng = np.random.default_rng(9)
        for pattern in ((0.2002, 0.2002, 0.2002, 0.1668, 0.2336), (0.16, 0.24)):
            with self.subTest(pattern=pattern):
                times, t, k = [], 0.0, 0
                while t < 30.0:
                    times.append(round(t, 6))
                    step = 1 + (int(rng.integers(1, 7)) if rng.random() < 0.08 else 0)  # drop up to 6 samples
                    for _ in range(step):
                        t += pattern[k % len(pattern)]
                        k += 1
                trk = MultiObjectTracker()
                log = run_scene([SynthObject(1, linear(300, 500, 40, 0))], times, tracker=trk, jitter=0.02, seed=2)
                self.assertEqual(trk.stats.gap_resets, 0)
                self.assertEqual(len(log.ids_of(1)), 1)

    def test_backward_step_and_pts_wrap_reset_once(self):
        # A 33-bit 90 kHz PTS wraps after 95443.7 s: time jumps backwards once.
        wrap = 2 ** 33 / 90000.0
        obj = SynthObject(1, linear(900, 500, 0, 0))
        trk = MultiObjectTracker()
        before = [round(wrap - 1.0 + k / 5, 6) for k in range(5)]
        after = [k / 5 for k in range(6)]
        ups = []
        for t in before + after:
            b, s, c, _ = detections_at([obj], 0.0)
            ups.append(trk.update(b, s, c, t))
        self.assertEqual(trk.stats.backward_resets, 1)
        self.assertEqual(ups[len(before)].removed_ids, (1,))
        self.assertEqual(ups[-1].tracks[0].id, 2)
        self.assertIs(ups[len(before) + 1].tracks[0].state, TrackState.CONFIRMED)

    def test_repeated_and_slightly_earlier_timestamps(self):
        box = np.array([[100, 100, 170, 280.0]])
        trk = MultiObjectTracker()
        trk.update(box, [0.9], [0], 1.0)
        mean_before = trk._mean.copy()
        upd = trk.update(box, [0.9], [0], 1.0)  # the same sample again
        self.assertIs(upd.tracks[0].state, TrackState.TENTATIVE)  # no confirmation without elapsed time
        self.assertEqual(upd.tracks[0].hits, 1)
        np.testing.assert_array_equal(trk._mean, mean_before)  # no second measurement update
        upd = trk.update(box, [0.9], [0], 1.0 - 5e-7)  # float rounding, not a new timeline
        self.assertEqual(trk.stats.backward_resets, 0)
        self.assertEqual(trk.stats.repeated_time, 2)
        self.assertEqual(upd.t_s, 1.0)  # clamped: time never runs backwards in the output
        self.assertLessEqual(upd.tracks[0].last_seen_s, upd.t_s)
        upd = trk.update(box, [0.9], [0], 1.2)
        self.assertIs(upd.tracks[0].state, TrackState.CONFIRMED)
        self.assertEqual(upd.tracks[0].hits, 2)

    def test_large_absolute_pts_gives_the_same_tracks(self):
        objs = walkers()
        a = run_scene(objs, sample_times(8.0), jitter=0.03, seed=4)
        offset = 95000.0
        b = run_scene([SynthObject(o.gid, (lambda p: lambda t: p(t - offset))(o.path), o.w, o.h) for o in objs],
                      [t + offset for t in sample_times(8.0)], jitter=0.03, seed=4)
        for ua, ub in zip(a.updates, b.updates):
            self.assertEqual([(o.id, o.state, o.det_index) for o in ua.tracks],
                             [(o.id, o.state, o.det_index) for o in ub.tracks])
            for oa, ob in zip(ua.tracks, ub.tracks):
                np.testing.assert_allclose(oa.box, ob.box, atol=1e-4)

    def test_non_finite_time_is_rejected_without_side_effects(self):
        trk = MultiObjectTracker()
        trk.update(np.array([[10, 10, 60, 150]]), [0.9], [0], 0.0)
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                trk.update(np.array([[10, 10, 60, 150]]), [0.9], [0], bad)
        self.assertEqual(trk.stats.updates, 1)
        upd = trk.update(np.array([[10, 10, 60, 150]]), [0.9], [0], 0.2)
        self.assertIs(upd.tracks[0].state, TrackState.CONFIRMED)


class BoxGeometryTests(unittest.TestCase):
    def test_tiny_boxes_are_tracked(self):
        for w, h in ((8, 20), (5, 12), (3, 6)):
            with self.subTest(size=(w, h)):
                objs = [SynthObject(1, linear(500, 500, 2.0 * w, 0), w=w, h=h),
                        SynthObject(2, linear(1500, 300, -1.0 * w, 1.0 * h), w=w, h=h)]
                log = run_scene(objs, sample_times(10.0), jitter=0.05, seed=w)
                for g in (1, 2):
                    self.assertEqual(len(log.ids_of(g)), 1)
                    self.assertEqual(log.first_confirmed_sample(g), 2)

    def test_huge_boxes_and_boxes_beyond_the_frame(self):
        trk = MultiObjectTracker()
        for k in range(10):
            boxes = np.array([[0, 0, 1920, 1080], [-300 + k, -200, 2400 + k, 1500], [900, 100, 902, 500]], np.float32)
            upd = trk.update(boxes, [0.9, 0.8, 0.7], [CAR, BUS, PERSON], k / 5)
            check_invariants(self, upd, 3, trk.cfg)
        self.assertEqual(sorted(o.id for o in upd.tracks), [1, 2, 3])
        self.assertTrue(all(o.state is TrackState.CONFIRMED for o in upd.tracks))

    def test_boxes_clipped_at_the_frame_edges(self):
        # Along the top edge with half the box outside; entering from the right edge.
        top = SynthObject(1, linear(200, 30, 100, 0), w=70, h=180)
        entrant = SynthObject(2, linear(1950, 700, -120, 0, t0=2.0), t_in=2.0)
        log = run_scene([top, entrant], sample_times(12.0), jitter=0.02, seed=6)
        self.assertEqual(len(log.ids_of(1)), 1)
        self.assertEqual(len(log.ids_of(2)), 1)
        self.assertLessEqual(log.first_confirmed_sample(2), 3)

    def test_malformed_inputs_are_ignored(self):
        trk = MultiObjectTracker()
        good = [100, 100, 170, 280]
        rows = [good, [np.nan, 0, 10, 10], [0, 0, np.inf, 10], [50, 50, 40, 90], [10, 10, 10, 50], [5, 5, 5.5, 5.5],
                [0, 0, 1e200, 1e200], [0, 0, 1e160, 1e160], [-1e7, 0, 10, 10], [300, 300, 360, 450],
                [600, 300, 660, 450], [900, 300, 960, 450]]
        scores = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, np.nan, -0.5, 0.9]
        classes = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, np.nan])
        for k in range(5):
            upd = trk.update(np.array(rows, np.float64), scores, classes, k / 5)
            check_invariants(self, upd, len(rows), trk.cfg)
            self.assertEqual([o.det_index for o in upd.tracks], [0])
        self.assertEqual(upd.det_track_ids, (1,) + (-1,) * (len(rows) - 1))
        self.assertEqual(trk.stats.ignored_dets, 5 * 10)  # the negative score is merely below low_score
        # Unknown class ids are tracked in groups of their own.
        upd = trk.update(np.array([good, good]), [0.9, 0.9], [99, -3], 1.0)
        check_invariants(self, upd, 2, trk.cfg)
        self.assertIn("99", {o.label for o in upd.tracks})
        # Contract violations raise.
        with self.assertRaises(ValueError):
            trk.update(np.zeros((2, 4)), [0.9], [0, 0], 1.2)

    def test_extreme_aspect_ratios(self):
        pole = SynthObject(1, linear(800, 500, 10, 0), w=2, h=400)
        beam = SynthObject(2, linear(300, 900, 30, 0), w=500, h=3, cls=CAR)
        log = run_scene([pole, beam], sample_times(6.0), jitter=0.01, seed=3)
        self.assertEqual(len(log.ids_of(1)), 1)
        self.assertEqual(len(log.ids_of(2)), 1)


class LowFrameRateTests(unittest.TestCase):
    """2.5 fps streams and the overload step-down 5 -> 3 -> 2 fps (MUST-08 AC3)."""

    def test_movers_confirmed_on_the_second_sample_at_step_down_rates(self):
        # Speeds in box sizes per 0.2 s, as in MUST-03 AC2: the same speed in box sizes per second
        # is confirmed on the second sample at 2-3 fps.
        for fps in (3.0, 2.5, 2.0):
            for d, direction in ((0.2, (1, 0)), (0.6, (1, 0)), (1.0, (1, 0)), (0.2, (0, 1)), (0.6, (0, 1)),
                                 (0.5, (0.7071, 0.7071))):
                with self.subTest(fps=fps, d=d, direction=direction):
                    vx, vy = direction[0] * d * 70 * 5, direction[1] * d * 180 * 5
                    span = 2.0 / fps                     # three samples, centred, fully in the frame
                    obj = SynthObject(10, linear(960 - vx * span / 2, 540 - vy * span / 2, vx, vy, t0=3.0), t_in=3.0,
                                      t_out=3.0 + span)
                    times = [round(k / fps, 6) for k in range(int(6 * fps) + 1)]
                    log = run_scene([obj] + walkers(), times, jitter=0.01, seed=int(d * 10))
                    self.assertEqual(log.first_confirmed_sample(10), 2)
                    self.assertEqual(len(log.ids_of(10)), 1)

    def test_occlusion_bridged_and_dwell_kept_at_2_5_fps(self):
        for phase in (0.0, 0.1, 0.2, 0.3):
            with self.subTest(phase=phase):
                person = SynthObject(10, waypoints([(2, 700, 600), (8, 760, 620), (14, 730, 560), (22, 700, 600)]),
                                     t_in=2.0, t_out=22.0, hidden=[(10.0 + phase, 11.5 + phase)])
                times = [round(k / 2.5, 6) for k in range(int(24 * 2.5) + 1)]
                log = run_scene([person] + walkers()[:2], times, jitter=0.02, seed=3)
                self.assertEqual(len(log.ids_of(10)), 1)
                last = log.track_at(22.0, 10)
                self.assertLessEqual(abs((last.last_seen_s - last.first_seen_s) - 20.0), 1.0)

    def test_step_down_keeps_ids(self):
        objs = [SynthObject(1, linear(200, 500, 100, 0)), SynthObject(2, linear(1500, 600, -80, 5)),
                SynthObject(3, linear(900, 800, 0, 0))]
        times = [k / 5 for k in range(25)] + [5.0 + k / 3 for k in range(1, 16)] + [10.0 + k / 2 for k in range(1, 15)]
        trk = MultiObjectTracker()
        log = run_scene(objs, [round(t, 6) for t in times], tracker=trk, jitter=0.02, seed=3)
        self.assertEqual(trk.stats.gap_resets, 0)
        for g in (1, 2, 3):
            self.assertEqual(len(log.ids_of(g)), 1)
        self.assertAlmostEqual(trk.sample_interval_s, 0.5, places=6)


class LongRunTests(unittest.TestCase):
    def test_minutes_without_detections_keep_memory_bounded(self):
        trk = MultiObjectTracker()
        objs = [SynthObject(g, linear(100 + 150 * g, 300, 20, 0), t_out=5.0) for g in range(1, 8)]
        for t in sample_times(10.0):
            b, s, c, _ = detections_at(objs, t)
            trk.update(b, s, c, t)
        self.assertEqual(trk.num_tracks, 0)  # every track ended within the buffer after 5 s
        k0 = 51
        for k in range(k0, k0 + 100):
            trk.update(*EMPTY, k / 5)
        tracemalloc.start()
        try:
            m0 = tracemalloc.get_traced_memory()[0]
            for k in range(k0 + 100, k0 + 100 + 3000):  # 10 minutes at 5 fps
                upd = trk.update(*EMPTY, k / 5)
            growth = tracemalloc.get_traced_memory()[0] - m0
        finally:
            tracemalloc.stop()
        self.assertEqual(upd.tracks, ())
        self.assertEqual(trk._mean.shape, (0, 8))
        self.assertEqual(trk._cov.shape, (0, 8, 8))
        self.assertLessEqual(len(trk._intervals), 8)
        self.assertLess(growth, 16 * 1024)
        self.assertEqual(trk.stats.gap_resets + trk.stats.backward_resets, 0)

    def test_ten_minutes_of_churn_keep_state_bounded(self):
        # A new walker every second crossing the frame in about 10 s, plus a clutter box in half
        # of the samples, for 10 minutes at 5 fps.
        cfg = TrackerConfig()
        trk = MultiObjectTracker(cfg)
        rng = np.random.default_rng(12)
        live_prev: set[int] = set()
        max_id = max_live = 0
        tracker_files = [tracemalloc.Filter(True, "*qsentry/track/*")]
        tracemalloc.start()
        try:
            for k in range(3000):
                t = k / 5
                rows = []
                for i in range(max(0, int(t) - 10), int(t) + 1):
                    x = -40 + 196 * (t - i)
                    y = 200 + (i * 97) % 700
                    if -35 < x < 1955:
                        rows.append([x - 35, y, x + 35, y + 180])
                if rng.random() < 0.5:
                    cx, cy = rng.uniform(0, 1800), rng.uniform(0, 900)
                    rows.append([cx, cy, cx + 70, cy + 180])
                b = np.array(rows, np.float32).reshape(-1, 4)
                upd = trk.update(b, np.full(len(b), 0.8, np.float32), np.zeros(len(b), np.int16), t)
                live = {o.id for o in upd.tracks}
                # Ids are never reused: an id not live before must be newer than every earlier id.
                self.assertTrue(all(i > max_id for i in live - live_prev), (k, sorted(live - live_prev), max_id))
                max_id = max([max_id, *live])
                live_prev = live
                max_live = max(max_live, len(live))
                for o in upd.tracks:
                    self.assertLessEqual(len(o.trajectory), int(cfg.trajectory_s * 5) + 1)
                if k == 600:
                    m_start = tracked_bytes(tracker_files)
            m_end = tracked_bytes(tracker_files)
        finally:
            tracemalloc.stop()
        self.assertLessEqual(max_live, 30)
        self.assertLess(m_end - m_start, 64 * 1024)
        self.assertEqual(trk.stats.created, trk._next_id - 1)


class FuzzTests(unittest.TestCase):
    def hostile_run(self, seed: int) -> list[str]:
        rng = np.random.default_rng(seed)
        cfg = TrackerConfig(max_tracks=64)
        trk = MultiObjectTracker(cfg)
        t = 0.0
        out = []
        for _ in range(400):
            r = rng.random()
            if r < 0.03:
                t -= rng.uniform(0.5, 5.0)          # backward step
            elif r < 0.06:
                t += rng.uniform(1.5, 8.0)          # gap
            elif r < 0.08:
                pass                                # repeated sample
            elif r < 0.10:
                t -= 5e-7                           # float rounding
            else:
                t += 0.2
            n = int(rng.integers(0, 80))
            xy = rng.uniform(-100, 2000, (n, 2))
            wh = rng.uniform(-5, 300, (n, 2))
            boxes = np.column_stack([xy, xy + wh])
            bad = rng.random((n, 4)) < 0.02
            boxes[bad] = rng.choice([np.nan, np.inf, -np.inf, 1e200, -1e9], size=int(bad.sum()))
            scores = rng.uniform(-0.1, 1.2, n)
            scores[rng.random(n) < 0.02] = np.nan
            classes = rng.integers(-1, 8, n)
            upd = trk.update(boxes, scores, classes, t)
            check_invariants(self, upd, n, cfg)
            out.append(json.dumps(update_fields(upd), allow_nan=False))
        return out

    def test_random_hostile_input_keeps_invariants_and_is_deterministic(self):
        for seed in (1, 2):
            with self.subTest(seed=seed), warnings.catch_warnings():
                warnings.simplefilter("error")  # no floating-point warnings in production logs either
                self.assertEqual(self.hostile_run(seed), self.hostile_run(seed))


if __name__ == "__main__":
    unittest.main()
