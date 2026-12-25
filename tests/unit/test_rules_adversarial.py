"""Adversarial input for the rule engine: random scenes with malformed boxes, odd classes, dropped
samples, pauses, schedule switches, resolution changes and a timeline reset. Checks invariants of
every output (never a candidate while paused, unobserved or disarmed; well-formed candidates; one
state per enabled rule) and that reruns are identical."""

from __future__ import annotations

import math
import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import RuleType, Trigger
from qsentry.common.types import Detections
from qsentry.rules.schedule import wall_seconds
from qsentry.track import ChannelTracker, TrackerConfig
from tests.unit.test_rules_helpers import make_rules

RAW = {
    "zones": [
        {"id": "a", "polygon": [[0.05, 0.3], [0.45, 0.3], [0.45, 0.95], [0.05, 0.95]], "enter_n": 2, "exit_m": 2},
        {"id": "u", "anchor": "overlap", "overlap_ratio": 0.3, "classes": ["person", "car"],
         "polygon": [[0.5, 0.3], [0.95, 0.3], [0.95, 0.95], [0.8, 0.95], [0.8, 0.5], [0.65, 0.5], [0.65, 0.95],
                     [0.5, 0.95]]},
        {"id": "thin", "polygon": [[0.47, 0.0], [0.48, 0.0], [0.48, 1.0], [0.47, 1.0]], "min_height": 0.05},
    ],
    "lines": [{"id": "l", "points": [[0.2, 0.6], [0.5, 0.62], [0.9, 0.55]], "band": 0.01},
              {"id": "m", "points": [[0.3, 0.1], [0.3, 0.9]], "classes": ["person", "bicycle"]}],
    "rules": [
        {"id": "i-a", "type": "intrusion", "zone": "a", "trigger": "both", "schedule": "odd"},
        {"id": "i-u", "type": "intrusion", "zone": "u"},
        {"id": "t-thin", "type": "intrusion", "zone": "thin", "trigger": "track",
         "heading": {"deg": 0, "tol_deg": 90, "min_speed": 0.0}},
        {"id": "o-a", "type": "loitering", "zone": "a", "dwell_s": 2.0, "occupancy": True, "stitch": True},
        {"id": "o-u", "type": "loitering", "zone": "u", "dwell_s": 1.0, "schedule": "odd"},
        {"id": "x-l", "type": "line_crossing", "line": "l"},
        {"id": "x-m", "type": "line_crossing", "line": "m", "direction": "b_to_a", "severity": 5},
        {"id": "off", "type": "intrusion", "zone": "a", "enabled": False},
    ],
}
# armed during odd minutes of the hour only: many arm/disarm switches in a run
SCHEDULES = {"odd": {"tz": "Asia/Seoul", "daily": [f"{h:02d}:{m:02d}-{h + (m + 1) // 60:02d}:{(m + 1) % 60:02d}"
                                                    for h in (21, 22) for m in range(1, 60, 2)]}}
ENABLED = [r["id"] for r in RAW["rules"] if r.get("enabled", True)]


def garbage_scene(seed: int, samples: int):
    rng = np.random.default_rng(seed)
    n_obj = 14
    pos = np.column_stack([rng.uniform(0, 1, n_obj), rng.uniform(0.3, 1.0, n_obj)])
    vel = rng.uniform(-0.15, 0.15, (n_obj, 2))
    out = []
    for k in range(samples):
        pos = np.clip(pos + vel * 0.2 + rng.normal(0, 0.003, pos.shape), 0.0, 1.0)
        vel[rng.random(n_obj) < 0.05] *= -1
        h = rng.uniform(0.05, 0.3, n_obj)
        w = h * rng.uniform(0.2, 1.5, n_obj)
        boxes = np.column_stack([pos[:, 0] - w / 2, pos[:, 1] - h, pos[:, 0] + w / 2, pos[:, 1]])
        cls = rng.choice([0, 0, 0, 1, 2, 5, 9, -1], n_obj)
        scores = rng.uniform(0.2, 1.0, n_obj)
        keep = rng.random(n_obj) > 0.15
        boxes, cls, scores = boxes[keep], cls[keep], scores[keep]
        if k % 7 == 3 and len(boxes):
            boxes[0] = [np.nan, 0.5, np.inf, 0.6]
        if k % 11 == 5 and len(boxes):
            boxes[-1] = [0.6, 0.6, 0.4, 0.4]  # inverted box
        if k % 13 == 0 and len(boxes) > 1:
            boxes = np.vstack([boxes, boxes[1] + 0.001])  # a near duplicate
            cls = np.append(cls, cls[1])
            scores = np.append(scores, 0.5)
        out.append((boxes, cls, scores))
    return out


class FuzzTests(unittest.TestCase):
    def run_scene(self, seed: int, samples: int = 400):
        rng = np.random.default_rng(1000 + seed)
        rules = make_rules(RAW, SCHEDULES)
        tracker = ChannelTracker(TrackerConfig())
        wall0 = wall_seconds(2027, 1, 4, 21, 58, 30.0)
        size = (1280, 720)
        outs = []
        t_off = 0.0
        for k, (nb, cls, scores) in enumerate(garbage_scene(seed, samples)):
            if k == samples // 2:
                t_off = -50.0  # new timeline: PTS restart
                tracker = ChannelTracker(TrackerConfig())
            if k == samples // 3:
                size = (1920, 1080)
            if k % 50 == 20:
                rules.pause("ptz_moving")
            if k % 50 == 30:
                rules.resume()
            t = round(60.0 + k * 0.2 + t_off, 6)
            px = nb * np.array([size[0], size[1], size[0], size[1]])
            det = Detections(px.astype(np.float32), scores.astype(np.float32), cls.astype(np.int16))
            observed = rng.random() > 0.15
            rep = tracker.update(det, t, int(t * 90000)) if observed else None
            outs.append(rules.update(seq=k, pts=int(t * 90000), t_s=t, wall_s=wall0 + k * 0.2, src_w=size[0],
                                     src_h=size[1], detections=det if observed else None, tracks=rep,
                                     observed=observed, t_capture_ns=k))
        return rules, outs

    def check_invariants(self, outs):
        n_cand = 0
        for out in outs:
            self.assertEqual([s.rule_id for s in out.states], ENABLED)
            armed = {s.rule_id: s.armed for s in out.states}
            if out.paused or not out.observed:
                self.assertEqual(out.candidates, ())
            if out.paused:
                self.assertFalse(any(s.active for s in out.states))
            for s in out.states:
                if not s.armed:
                    self.assertFalse(s.active)
                self.assertGreaterEqual(s.count, 0)
                self.assertEqual(list(s.track_ids), sorted(set(s.track_ids)))
            for c in out.candidates:
                n_cand += 1
                self.assertTrue(armed[c.rule_id], c)
                self.assertEqual((c.seq, c.t_s, c.channel_id), (out.seq, out.t_s, "cam01"))
                self.assertLessEqual(c.onset_s, c.t_s + 1e-9)
                self.assertTrue(math.isfinite(c.onset_s))
                self.assertIn(c.severity, (3, 5))
                self.assertEqual(len(c.boxes), len(c.classes))
                for b in c.boxes:
                    self.assertTrue(all(math.isfinite(v) for v in b), c)
                if c.rule_type is RuleType.LINE_CROSSING:
                    self.assertIn(c.direction, ("a_to_b", "b_to_a"))
                    self.assertIsNone(c.dwell_s)
                    if c.rule_id == "x-m":
                        self.assertEqual(c.direction, "b_to_a")
                else:
                    self.assertIsNone(c.direction)
                if c.rule_type is RuleType.LOITERING:
                    self.assertGreaterEqual(c.dwell_s, 1.0 - 1e-6)
                if c.trigger is Trigger.ID_FREE:
                    self.assertEqual(c.subject, "zone")
                    self.assertGreaterEqual(c.count, 1)
                elif c.trigger is Trigger.OCCUPANCY:
                    self.assertEqual(c.subject, "occupancy")
                else:
                    self.assertEqual(c.subject, f"track:{c.track_ids[0]}")
                    self.assertEqual(len(c.track_ids), 1)
                self.assertNotEqual(c.rule_id, "off")
        return n_cand

    def test_invariants_and_reruns(self):
        for seed in range(3):
            with self.subTest(seed=seed):
                rules, a = self.run_scene(seed)
                n = self.check_invariants(a)
                self.assertGreater(n, 10)
                st = rules.stats()
                self.assertEqual(st["timeline_resets"], 1)
                self.assertGreater(st["disarms"], 0)
                self.assertGreater(st["paused_samples"], 0)
                _, b = self.run_scene(seed)
                self.assertEqual(a, b)

    def test_many_boxes_and_tracks(self):
        rng = np.random.default_rng(9)
        rules = make_rules(RAW, SCHEDULES)
        tracker = ChannelTracker(TrackerConfig(max_tracks=400))
        for k in range(20):
            xy = rng.uniform(0, 1800, (300, 2))
            boxes = np.column_stack([xy, xy + rng.uniform(10, 120, (300, 2))]).astype(np.float32)
            det = Detections(boxes, rng.uniform(0.4, 1, 300).astype(np.float32),
                             rng.choice([0, 2], 300).astype(np.int16))
            rep = tracker.update(det, k * 0.2, k * 18000)
            out = rules.update(seq=k, pts=k * 18000, t_s=k * 0.2, wall_s=0.0, src_w=1920, src_h=1080,
                               detections=det, tracks=rep, observed=True)
            self.assertEqual(len(out.states), len(ENABLED))


if __name__ == "__main__":
    unittest.main()
