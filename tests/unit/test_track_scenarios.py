"""Synthetic 5 fps scenarios for the tracker (analysis MUST-03 AC1-AC6, R-E3, R-E4).

All scenes are deterministic: fixed paths, box jitter from seeded generators.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.types import ProductClass
from qsentry.track import MultiObjectTracker, TrackerConfig, TrackState
from tests.unit.test_track_synth import (
    SynthObject,
    detections_at,
    linear,
    run_scene,
    sample_times,
    waypoints,
)

PERSON = int(ProductClass.PERSON)
CAR = int(ProductClass.CAR)
# The cascade off, the score factor on and no miss tolerance: the confirmation rule of the
# reference ByteTrack (IoU x score >= 0.3 on the next sample), kept only to show the R-E3
# failure it causes.
ORIGINAL_CONFIRMATION = TrackerConfig(tentative_fuse_score=True, center_gate=None, tentative_max_misses=0)


def angle_deg(v: tuple[float, float]) -> float:
    return math.degrees(math.atan2(v[1], v[0]))


def angle_diff(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


class CrossingTests(unittest.TestCase):
    def test_crossing_with_occlusion_keeps_ids(self):
        # A walks right in front; B walks left behind A and is not detected while they overlap.
        a = SynthObject(1, linear(300, 600, 160, 0), w=70, h=180)
        b = SynthObject(2, linear(1500, 590, -160, 0), w=64, h=165)
        b.hide_fn = lambda t: abs(a.path(t)[0] - b.path(t)[0]) < 0.7 * a.w
        log = run_scene([a, b], sample_times(7.0), jitter=0.02, seed=11)
        hidden = [t for t in log.times if b.hide_fn(t)]
        self.assertGreaterEqual(len(hidden), 2)  # the occlusion really happens
        self.assertEqual(log.id_switches(), 0)
        self.assertEqual(len(log.ids_of(1)), 1)
        self.assertEqual(len(log.ids_of(2)), 1)
        self.assertNotEqual(log.ids_of(1), log.ids_of(2))
        self.assertTrue(all(len(g) == 1 for g in log.gids_of_track().values()))

    def test_x_crossing_at_different_depths_keeps_ids(self):
        # A near walker (large box) and a far one (small box) cross on different headings. The far
        # one stays detected but drops into the low score band while it overlaps the near one.
        a = SynthObject(1, linear(300, 350, 160, 40), w=80, h=200)
        b = SynthObject(2, linear(1500, 450, -160, 10), w=55, h=140)

        def b_score(t: float) -> float:
            ax, ay = a.path(t)
            bx, by = b.path(t)
            return 0.3 if abs(ax - bx) < 60 and abs(ay - by) < 100 else 0.8

        b.score = b_score
        c = SynthObject(3, linear(1500, 800, -140, -20), w=72, h=185)
        log = run_scene([a, b, c], sample_times(7.5), jitter=0.02, seed=5)
        self.assertTrue(any(b_score(t) < 0.4 for t in log.times))  # the low-score phase happens
        self.assertEqual(log.id_switches(), 0)
        for gid in (1, 2, 3):
            self.assertEqual(len(log.ids_of(gid)), 1, gid)
        self.assertTrue(all(len(g) == 1 for g in log.gids_of_track().values()))


class OcclusionTests(unittest.TestCase):
    """The lost buffer bridges any occlusion of at most ``lost_buffer_s`` seconds (MUST-03 AC1)."""

    def run_occlusion(self, start: float, duration: float, buffer_s: float = 1.5, speed: float = 105.0):
        # Walks right (105 px/s = 0.3 box widths per sample); not detected inside (start, start + duration).
        obj = SynthObject(1, linear(200, 500, speed, 0), w=70, h=180, hidden=[(start, start + duration)])
        cfg = TrackerConfig(lost_buffer_s=buffer_s)
        return run_scene([obj], sample_times(start + duration + 3.0), cfg, jitter=0.02, seed=2), obj

    def missed_samples(self, log, obj) -> int:
        return sum(1 for t in log.times if obj.present(t) and not obj.visible(t))

    def test_occlusions_up_to_buffer_keep_id_at_every_phase(self):
        for buffer_s, durations in ((1.0, (0.6, 1.0)), (1.5, (0.4, 1.0, 1.4, 1.5)), (2.0, (1.5, 2.0))):
            for duration in durations:
                for phase in (0.0, 0.05, 0.1, 0.15):
                    with self.subTest(buffer=buffer_s, duration=duration, phase=phase):
                        log, obj = self.run_occlusion(4.0 + phase, duration, buffer_s)
                        self.assertGreater(self.missed_samples(log, obj), 0)
                        self.assertEqual(len(log.ids_of(1)), 1)
                        self.assertEqual(log.id_switches(), 0)

    def test_two_second_occlusion_keeps_id_with_two_second_buffer(self):
        log, obj = self.run_occlusion(3.95, 2.0, buffer_s=2.0)  # hides 10 samples, the most 2 s can
        self.assertEqual(self.missed_samples(log, obj), 10)
        self.assertEqual(len(log.ids_of(1)), 1)
        # While hidden, the track is reported as lost with a predicted box that keeps moving.
        lost = [o for upd in log.updates for o in upd.tracks if o.state is TrackState.LOST]
        self.assertEqual(len(lost), 10)
        xs = [0.5 * (o.box[0] + o.box[2]) for o in lost]
        self.assertTrue(all(x2 > x1 for x1, x2 in zip(xs, xs[1:])))
        true_x = 0.5 * (obj.box(5.8)[0] + obj.box(5.8)[2])
        self.assertLess(abs(xs[-1] - true_x), 0.5 * obj.w)

    def test_stationary_two_second_occlusion_keeps_id(self):
        obj = SynthObject(1, linear(900, 500, 0, 0), w=70, h=180, hidden=[(2.95, 4.95)])
        log = run_scene([obj], sample_times(8.0), TrackerConfig(lost_buffer_s=2.0), jitter=0.03, seed=8)
        self.assertEqual(len(log.ids_of(1)), 1)

    def test_occlusion_longer_than_buffer_ends_track(self):
        # Misses spanning the buffer (first to last missed sample) delete the track.
        for buffer_s, missed in ((1.0, 6), (1.5, 9), (2.0, 11)):
            with self.subTest(buffer=buffer_s):
                log, obj = self.run_occlusion(4.0, 0.2 * (missed + 1), buffer_s)
                self.assertEqual(self.missed_samples(log, obj), missed)
                ids = log.ids_of(1)
                self.assertEqual(len(ids), 2)
                removed = [i for upd in log.updates for i in upd.removed_ids]
                self.assertIn(ids[0], removed)
                lost_reports = sum(1 for upd in log.updates for o in upd.tracks if o.state is TrackState.LOST)
                self.assertEqual(lost_reports, missed - 1)


class ConfirmationTests(unittest.TestCase):
    """R-E3 / MUST-03 AC2: confirmation at 5 fps for fast movers and low scores."""

    SPEEDS = (0.2, 0.4, 0.6, 0.8, 1.0)          # box widths (or heights) per sample
    SCORES = (0.45, 0.6, 0.9)
    DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0.7071, 0.7071))

    def mover(self, d: float, score: float, direction: tuple[float, float], t_in: float) -> SynthObject:
        # Six samples in view, centred on the frame, so even 1.0 box height per sample stays inside.
        w, h = 70.0, 180.0
        vx = direction[0] * d * w * 5.0   # per second at 5 fps
        vy = direction[1] * d * h * 5.0
        x0 = 960.0 - vx * 0.5
        y0 = 540.0 - vy * 0.5
        return SynthObject(10, linear(x0, y0, vx, vy, t0=t_in), w=w, h=h, t_in=t_in, t_out=t_in + 1.0, score=score)

    def background(self) -> list[SynthObject]:
        return [SynthObject(1, linear(200, 200, 30, 0)), SynthObject(2, linear(1700, 900, -25, -10)),
                SynthObject(3, linear(300, 900, 0, 0), w=60, h=150)]

    def test_fast_and_low_score_movers_confirmed_on_second_sample(self):
        for d in self.SPEEDS:
            for s in self.SCORES:
                for direction in self.DIRECTIONS:
                    with self.subTest(d=d, score=s, direction=direction):
                        objs = self.background() + [self.mover(d, s, direction, t_in=3.0)]
                        log = run_scene(objs, sample_times(5.0), jitter=0.01, seed=int(d * 10 + s * 100))
                        self.assertEqual(log.first_confirmed_sample(10), 2)
                        self.assertEqual(len(log.ids_of(10)), 1)
                        self.assertEqual(log.id_switches(), 0)

    def test_original_confirmation_rule_fails_where_expected(self):
        # IoU x score >= 0.3 cannot confirm d > (s - 0.3) / (s + 0.3) (analysis R-E3).
        cases = [(0.6, 0.45), (0.8, 0.6), (1.0, 0.9)]
        for d, s in cases:
            with self.subTest(d=d, score=s):
                objs = [self.mover(d, s, (1, 0), t_in=3.0)]
                log = run_scene(objs, sample_times(5.0), ORIGINAL_CONFIRMATION)
                self.assertIsNone(log.first_confirmed_sample(10))
                log2 = run_scene(objs, sample_times(5.0))
                self.assertEqual(log2.first_confirmed_sample(10), 2)

    def test_low_score_walker_confirmed(self):
        objs = [SynthObject(1, linear(400, 500, 40, 5), score=0.45),
                SynthObject(2, linear(1200, 400, -100, 0), score=lambda t: 0.45 + 0.05 * math.sin(3 * t))]
        log = run_scene(objs, sample_times(6.0), jitter=0.02, seed=4)
        for gid in (1, 2):
            self.assertLessEqual(log.first_confirmed_sample(gid), 2)
            self.assertEqual(len(log.ids_of(gid)), 1)

    def test_scores_below_new_track_threshold_do_not_start_tracks(self):
        objs = [SynthObject(1, linear(400, 500, 40, 0), score=0.3)]
        log = run_scene(objs, sample_times(3.0))
        self.assertTrue(all(len(upd.tracks) == 0 for upd in log.updates))

    def test_low_score_detections_extend_confirmed_tracks(self):
        # Score drops into the low band (0.1-0.4) for one second: the track continues (BYTE).
        obj = SynthObject(1, linear(400, 500, 80, 0), score=lambda t: 0.25 if 2.0 <= t <= 3.0 else 0.8)
        log = run_scene([obj], sample_times(5.0), jitter=0.02, seed=9)
        self.assertEqual(len(log.ids_of(1)), 1)
        mid = log.track_at(2.4, 1)
        self.assertIsNotNone(mid)
        self.assertIs(mid.state, TrackState.CONFIRMED)
        self.assertAlmostEqual(mid.score, 0.25, places=5)

    def test_min_hits_three_confirms_on_third_sample(self):
        objs = [SynthObject(1, linear(400, 500, 60, 0))]
        log = run_scene(objs, sample_times(2.0), TrackerConfig(min_hits=3))
        self.assertEqual(log.first_confirmed_sample(1), 3)


class EntryAndGroupTests(unittest.TestCase):
    def test_mid_stream_entry_gets_new_id(self):
        walkers = [SynthObject(1, linear(500, 300, 60, 0)), SynthObject(2, linear(1400, 700, -70, 0)),
                   SynthObject(3, linear(900, 900, 0, -40), w=60, h=150)]
        # Enters from the left image border at t = 4 s (clipped box for the first samples).
        entrant = SynthObject(4, linear(-30, 500, 150, 0, t0=4.0), t_in=4.0)
        log = run_scene(walkers + [entrant], sample_times(9.0), jitter=0.02, seed=21)
        before = {gid: log.ids_of(gid) for gid in (1, 2, 3)}
        for gid, ids in before.items():
            self.assertEqual(len(ids), 1, gid)
        new_ids = log.ids_of(4)
        self.assertEqual(len(new_ids), 1)
        self.assertGreater(new_ids[0], max(ids[0] for ids in before.values()))
        self.assertLessEqual(log.first_confirmed_sample(4), 3)
        self.assertEqual(log.id_switches(), 0)

    def test_side_by_side_walkers_do_not_swap(self):
        for gap_px, speed in ((50.0, 105.0), (60.0, 210.0)):
            with self.subTest(gap=gap_px, speed=speed):
                a = SynthObject(1, linear(200, 520, speed, 8), w=70, h=180)
                b = SynthObject(2, linear(200 + gap_px, 530, speed, 8), w=68, h=176)
                log = run_scene([a, b], sample_times(20.0 if speed < 150 else 7.0), jitter=0.03, seed=31)
                self.assertEqual(log.id_switches(), 0)
                self.assertEqual(len(log.ids_of(1)), 1)
                self.assertEqual(len(log.ids_of(2)), 1)
                self.assertTrue(all(len(g) == 1 for g in log.gids_of_track().values()))

    def clean_scene(self) -> list[SynthObject]:
        # Ten objects, two classes, turns and partial overlaps (same-class box IoU up to 0.42)
        # but no object passing straight through another while both stay fully detected.
        return [
            SynthObject(1, linear(100, 200, 120, 10)),
            SynthObject(2, linear(1800, 250, -90, 0)),
            SynthObject(3, linear(600, 1000, 0, -60), w=60, h=150),
            SynthObject(4, linear(300, 600, 200, -20), w=80, h=200),
            SynthObject(5, linear(1600, 800, -150, -40), w=75, h=190),
            SynthObject(6, linear(1000, 150, 10, 70), w=40, h=100),
            SynthObject(7, linear(1500, 960, 0, 0), w=90, h=220),
            SynthObject(8, waypoints([(0, 200, 900), (5, 900, 950), (10, 900, 400)]), w=65, h=170),
            SynthObject(9, linear(400, 400, 60, 30), w=180, h=110, cls=CAR),
            SynthObject(10, linear(1700, 300, -60, 15), w=200, h=120, cls=CAR),
        ]

    def test_clean_scenes_have_zero_id_switches(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                objs = self.clean_scene()
                log = run_scene(objs, sample_times(10.0), jitter=0.03, seed=seed)
                self.assertEqual(log.id_switches(), 0)
                for o in objs:
                    self.assertEqual(len(log.ids_of(o.gid)), 1, o.gid)
                    self.assertEqual(log.first_confirmed_sample(o.gid), 2, o.gid)
                self.assertTrue(all(len(g) == 1 for g in log.gids_of_track().values()))


class DwellTests(unittest.TestCase):
    """MUST-03 AC4 / MUST-04 AC2: the dwell clock survives short losses (R-E4)."""

    def test_dwell_error_within_one_second_with_occlusion(self):
        t_enter, t_leave = 2.0, 22.0
        # Wanders slowly inside an area; occluded for 1.5 s (last seen 11.0 s, seen again 12.5 s).
        path = waypoints([(2, 700, 600), (6, 760, 620), (9, 730, 560), (13, 800, 600), (17, 760, 650), (22, 700, 600)])
        person = SynthObject(1, path, t_in=t_enter, t_out=t_leave, hidden=[(11.0, 12.5)])
        others = [SynthObject(2, linear(100, 300, 90, 0)), SynthObject(3, linear(1800, 800, -80, -5))]
        log = run_scene([person] + others, sample_times(25.0), jitter=0.02, seed=17)
        self.assertEqual(len(log.ids_of(1)), 1)
        last = log.track_at(22.0, 1)
        self.assertIsNotNone(last)
        dwell = last.last_seen_s - last.first_seen_s
        self.assertLessEqual(abs(dwell - (t_leave - t_enter)), 1.0, dwell)
        # The clock is right at every sample, including while the track is lost.
        tid = log.ids_of(1)[0]
        for t, upd in zip(log.times, log.updates):
            o = next((o for o in upd.tracks if o.id == tid), None)
            if t_enter + 0.4 <= t <= t_leave:
                self.assertIsNotNone(o, t)
                self.assertLessEqual(abs((t - o.first_seen_s) - (t - t_enter)), 1.0)
                if 11.0 < t < 12.5:
                    self.assertIs(o.state, TrackState.LOST)

    def test_first_seen_is_first_detection_not_confirmation(self):
        log = run_scene([SynthObject(1, linear(500, 500, 50, 0), t_in=1.0)], sample_times(3.0))
        o = log.track_at(3.0, 1)
        self.assertAlmostEqual(o.first_seen_s, 1.0)
        self.assertEqual(o.first_seen_pts, 90000)
        self.assertEqual(o.last_seen_pts, 270000)
        self.assertEqual(o.hits, 11)


class DirectionTests(unittest.TestCase):
    """MUST-03 AC6: direction vector over the last k samples and trajectory of the last N seconds."""

    def test_straight_line_directions(self):
        for deg in (0, 30, 90, 135, 200, 270, 315):
            with self.subTest(deg=deg):
                speed = 120.0
                vx, vy = speed * math.cos(math.radians(deg)), speed * math.sin(math.radians(deg))
                obj = SynthObject(1, linear(960 - 2 * vx, 540 - 2 * vy, vx, vy))
                log = run_scene([obj], sample_times(4.0), jitter=0.01, seed=deg)
                o = log.track_at(4.0, 1)
                self.assertLessEqual(angle_diff(angle_deg(o.direction), deg), 5.0)
                self.assertAlmostEqual(math.hypot(*o.direction), speed, delta=0.1 * speed)

    def test_turn_is_reflected_after_k_samples(self):
        path = waypoints([(0, 300, 500), (4, 780, 500), (8, 780, 980)])  # right, then down
        log = run_scene([SynthObject(1, path)], sample_times(8.0))
        before = log.track_at(3.8, 1).direction
        after = log.track_at(4.0 + 0.2 * 6, 1).direction
        self.assertLessEqual(angle_diff(angle_deg(before), 0.0), 3.0)
        self.assertLessEqual(angle_diff(angle_deg(after), 90.0), 3.0)

    def test_trajectory_covers_last_n_seconds(self):
        cfg = TrackerConfig(trajectory_s=2.0, direction_k=3)
        log = run_scene([SynthObject(1, linear(300, 500, 100, 0))], sample_times(6.0), cfg)
        o = log.track_at(6.0, 1)
        ts = [p[0] for p in o.trajectory]
        self.assertEqual(len(ts), 11)
        self.assertAlmostEqual(ts[0], 4.0)
        self.assertAlmostEqual(ts[-1], 6.0)
        self.assertEqual(ts, sorted(ts))
        x_last = 0.5 * (o.trajectory[-1][1] + o.trajectory[-1][3])
        self.assertAlmostEqual(x_last, 0.5 * (o.box[0] + o.box[2]), places=6)

    def test_first_sample_has_no_direction(self):
        log = run_scene([SynthObject(1, linear(300, 500, 100, 0))], sample_times(0.2))
        self.assertIsNone(log.updates[0].tracks[0].direction)
        self.assertIsNotNone(log.updates[1].tracks[0].direction)


class TimeTests(unittest.TestCase):
    def test_dt_comes_from_pts_not_sample_count(self):
        # 12.5 fps source: samples alternate 160 / 240 ms (design 4). Velocity must stay in px/s.
        times, t = [], 0.0
        for k in range(40):
            times.append(round(t, 6))
            t += 0.16 if k % 2 == 0 else 0.24
        obj = SynthObject(1, linear(200, 500, 150, 0))
        log = run_scene([obj], times)
        for upd in log.updates[5:]:
            vx, vy = upd.tracks[0].direction
            self.assertAlmostEqual(vx, 150.0, delta=1.0)
        # Same object at 5 fps with every third sample dropped: same velocity, one id.
        times = [k / 5 for k in range(40) if k % 3 != 2]
        log = run_scene([obj], times)
        self.assertEqual(len(log.ids_of(1)), 1)
        self.assertAlmostEqual(log.updates[-1].tracks[0].direction[0], 150.0, delta=1.0)

    def test_kalman_velocity_is_per_second(self):
        trk = MultiObjectTracker()
        obj = SynthObject(1, linear(200, 500, 100, 0))
        for t in sample_times(3.0):
            b, s, c, _ = detections_at([obj], t)
            trk.update(b, s, c, t)
        self.assertAlmostEqual(float(trk._mean[0, 4]), 100.0, delta=1.0)

    def test_time_going_backwards_resets(self):
        trk = MultiObjectTracker()
        obj = SynthObject(1, linear(200, 500, 100, 0))
        ids = set()
        for t in sample_times(2.0):
            b, s, c, _ = detections_at([obj], t)
            ids |= {o.id for o in trk.update(b, s, c, t).tracks}
        b, s, c, _ = detections_at([obj], 0.0)
        upd = trk.update(b, s, c, 0.0)  # new timeline (e.g. RTSP reconnect)
        self.assertEqual(trk.stats.backward_resets, 1)
        self.assertEqual(upd.removed_ids, tuple(sorted(ids)))
        self.assertEqual(len(upd.tracks), 1)
        self.assertGreater(upd.tracks[0].id, max(ids))
        self.assertIs(upd.tracks[0].state, TrackState.TENTATIVE)

    def test_forward_jump_beyond_buffer_expires_tracks(self):
        trk = MultiObjectTracker()
        obj = SynthObject(1, linear(200, 500, 0, 0))
        for t in sample_times(1.0):
            b, s, c, _ = detections_at([obj], t)
            trk.update(b, s, c, t)
        b, s, c, _ = detections_at([obj], 5.0)
        upd = trk.update(b, s, c, 5.0)
        self.assertEqual(upd.removed_ids, (1,))
        self.assertEqual([o.id for o in upd.tracks], [2])
        self.assertEqual(trk.stats.gap_resets, 1)
        # A gap equal to the buffer is not a reset.
        b, s, c, _ = detections_at([obj], 6.5)
        upd = trk.update(b, s, c, 6.5)
        self.assertEqual([o.id for o in upd.tracks], [2])
        self.assertEqual(trk.stats.gap_resets, 1)


class ClassAndOutputTests(unittest.TestCase):
    def test_association_only_within_class(self):
        person = SynthObject(1, linear(800, 500, 30, 0), w=90, h=200)
        car = SynthObject(2, linear(800, 500, 30, 0), w=90, h=200, cls=CAR, t_in=2.0)
        log = run_scene([person, car], sample_times(4.0), jitter=0.01, seed=3)
        self.assertEqual(len(log.ids_of(1)), 1)
        self.assertEqual(len(log.ids_of(2)), 1)
        self.assertNotEqual(log.ids_of(1), log.ids_of(2))
        for upd in log.updates:
            for o in upd.tracks:
                self.assertIn(o.cls, (PERSON, CAR))
        labels = {o.id: o.label for o in log.updates[-1].tracks}
        self.assertEqual(labels[log.ids_of(1)[0]], "person")
        self.assertEqual(labels[log.ids_of(2)[0]], "car")

    def test_class_change_starts_new_track(self):
        flip = SynthObject(1, linear(800, 500, 30, 0), cls=PERSON)
        trk = MultiObjectTracker()
        for t in sample_times(1.0):
            b, s, c, _ = detections_at([flip], t)
            trk.update(b, s, c, t)
        b, s, _, _ = detections_at([flip], 1.2)
        upd = trk.update(b, s, np.array([CAR], np.int16), 1.2)
        states = {o.id: o.state for o in upd.tracks}
        self.assertIs(states[1], TrackState.LOST)
        self.assertIs(states[2], TrackState.TENTATIVE)

    def test_outputs_are_sorted_and_complete(self):
        objs = [SynthObject(g, linear(150 * g, 300 + 40 * g, 20 * g, 0)) for g in range(1, 8)]
        log = run_scene(objs, sample_times(3.0), jitter=0.02, seed=6)
        for upd, gids in zip(log.updates, log.gids):
            ids = [o.id for o in upd.tracks]
            self.assertEqual(ids, sorted(ids))
            self.assertEqual(len(upd.det_track_ids), len(gids))
            for o in upd.tracks:
                if o.det_index >= 0:
                    self.assertEqual(upd.det_track_ids[o.det_index], o.id)
                self.assertLessEqual(o.first_seen_s, o.last_seen_s)
                self.assertLessEqual(o.last_seen_s, upd.t_s)
                self.assertGreaterEqual(o.hits, 1)

    def test_malformed_and_low_detections_are_ignored(self):
        trk = MultiObjectTracker()
        boxes = np.array([[10, 10, 5, 50], [np.nan, 0, 10, 10], [100, 100, 150, 220], [300, 300, 350, 420]], np.float32)
        upd = trk.update(boxes, [0.9, 0.9, 0.05, 0.9], [0, 0, 0, 0], 0.0)
        self.assertEqual([o.det_index for o in upd.tracks], [3])
        self.assertEqual(upd.det_track_ids, (-1, -1, -1, 1))
        self.assertEqual(trk.stats.ignored_dets, 2)

    def test_max_tracks_cap(self):
        trk = MultiObjectTracker(TrackerConfig(max_tracks=3))
        boxes = np.array([[100 * i, 100, 100 * i + 50, 220] for i in range(5)], np.float32)
        upd = trk.update(boxes, [0.9] * 5, [0] * 5, 0.0)
        self.assertEqual(len(upd.tracks), 3)
        self.assertEqual(trk.stats.refused_new, 2)


class DeterminismTests(unittest.TestCase):
    def scene(self) -> list[SynthObject]:
        objs = []
        for g in range(24):
            ang = 2 * math.pi * g / 24
            objs.append(SynthObject(g, linear(960 + 300 * math.cos(ang), 540 + 300 * math.sin(ang),
                                              -60 * math.cos(ang), -60 * math.sin(ang)),
                                    score=0.35 + 0.6 * ((g * 7) % 10) / 10, hidden=[(2.0 + 0.2 * (g % 5), 3.0)]))
        return objs

    def test_same_input_same_output(self):
        a = run_scene(self.scene(), sample_times(10.0), jitter=0.04, seed=99)
        b = run_scene(self.scene(), sample_times(10.0), jitter=0.04, seed=99)
        self.assertEqual(a.updates, b.updates)  # frozen dataclasses: exact float equality

    def test_detection_order_does_not_change_identity_by_gid(self):
        # Reversing the input order must not change which ground-truth object each id follows.
        objs = self.scene()
        trk_a, trk_b = MultiObjectTracker(), MultiObjectTracker()
        rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
        map_a: dict[int, set[int]] = {}
        map_b: dict[int, set[int]] = {}
        for t in sample_times(10.0):
            b1, s1, c1, g1 = detections_at(objs, t, rng_a, 0.02)
            b2, s2, c2, g2 = detections_at(objs, t, rng_b, 0.02)
            ua = trk_a.update(b1, s1, c1, t)
            ub = trk_b.update(b2[::-1], s2[::-1], c2[::-1], t)
            g2 = g2[::-1]
            for o in ua.tracks:
                if o.det_index >= 0 and o.state is TrackState.CONFIRMED:
                    map_a.setdefault(g1[o.det_index], set()).add(o.id)
            for o in ub.tracks:
                if o.det_index >= 0 and o.state is TrackState.CONFIRMED:
                    map_b.setdefault(g2[o.det_index], set()).add(o.id)
        self.assertEqual({g: len(v) for g, v in map_a.items()}, {g: len(v) for g, v in map_b.items()})


if __name__ == "__main__":
    unittest.main()
