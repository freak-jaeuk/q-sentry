"""P2R-48 (C076, contract K08): ``pause``/``resume`` take an optional boundary on the sample clock.

``ChannelRules.pause(reason, at_wall_s=None)`` and ``resume(reason=None, at_wall_s=None)``: ``at_wall_s``
is on the scale of ``update(wall_s=...)`` (the capture wall time in live mode, the channel origin +
PTS in video-clock mode). A reason holds over intervals [start, end): a sample is paused iff its
wall_s lies in one; the rules' state is cleared once, at the first sample at or past a start, also
when the interval lies between two samples. None keeps the old meaning: from the next sample
processed. Before the fix both calls acted in processing order, so with the emit thread running
behind capture a frame captured during a PTZ move but processed after resume() raised events, and a
pause + resume between two samples processed before the last pre-move sample let the step across
the move count as a crossing (14장 일시정지, MUST-04 AC7).

The signal source is simulated deterministically: before the rules process the sample captured at
t, every call whose wall time is <= t + lag has been made, with at_wall_s = that wall time.
5 fps, 1000 x 1000 frames, wall_s = t.
"""

from __future__ import annotations

import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules

FENCE = {"id": "fence", "points": [[0.5, 0.1], [0.5, 0.9]]}   # x = 500, band 16 px
GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}
GATE2 = {"id": "gate2", "polygon": [[0.70, 0.5], [0.79, 0.5], [0.79, 0.95], [0.70, 0.95]]}
CROSS = {"lines": [FENCE], "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]}
TRACK_IN_GATE2 = {"zones": [GATE2], "rules": [{"id": "t", "type": "intrusion", "zone": "gate2", "trigger": "track"}]}
ID_FREE = {"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]}


def lagged(raw: dict, positions, calls, lag: float, y: float = 500.0) -> Driver:
    """positions: foot x per sample (every 0.2 s); calls: [(wall_s, 'pause' | 'resume')]."""
    d = Driver(make_rules(raw))
    st = ScriptedTracks()
    pending = sorted(calls)
    for k, x in enumerate(positions):
        t = round(0.2 * k, 6)
        while pending and pending[0][0] <= t + lag + 1e-9:
            wall, what = pending.pop(0)
            if what == "pause":
                d.rules.pause("ptz_moving", at_wall_s=wall)
            else:
                d.rules.resume("ptz_moving", at_wall_s=wall)
        box = foot_box(x, y)
        d.step(dets(box), st.report(t, {1: box}), t=t)
    return d


def pan(t: float, t0: float, t1: float, x0: float, x1: float) -> float:
    if t <= t0:
        return x0
    if t >= t1:
        return x1
    return x0 + (x1 - x0) * (t - t0) / (t1 - t0)


def paused_at(d: Driver) -> dict:
    return {o.t_s: o.paused for o in d.outputs}


class LagTests(unittest.TestCase):
    def test_frame_captured_during_the_move_is_paused(self):
        # K08: pause 10.0 / resume 10.83 issued before the 10.8 update: no candidate for that sample.
        xs = [pan(round(0.2 * k, 6), 10.0, 10.83, 20.0, 800.0) for k in range(80)]  # 10.8: x 771, in gate2
        for lag in (0.0, 0.03, 0.05, 0.2):
            with self.subTest(lag=lag):
                d = lagged(TRACK_IN_GATE2, xs, [(10.0, "pause"), (10.83, "resume")], lag, y=700.0)
                self.assertEqual(d.candidates, [])
                p = paused_at(d)
                self.assertTrue(all(p[t] for t in (10.0, 10.2, 10.4, 10.6, 10.8)), p)
                self.assertFalse(p[9.8] or p[11.0], p)

    def test_move_between_two_samples_is_no_crossing(self):
        # K08: pause 1.05 / resume 1.15 lie between the samples 1.0 and 1.2; with a lag of 0.18 s or
        # more both calls come before the 1.0 sample is processed.
        xs = [300.0 if round(0.2 * k, 6) < 1.05 else 700.0 for k in range(12)]
        for lag in (0.03, 0.10, 0.18, 0.25):
            with self.subTest(lag=lag):
                d = lagged(CROSS, xs, [(1.05, "pause"), (1.15, "resume")], lag)
                self.assertEqual(d.candidates, [])
                self.assertFalse(any(o.paused for o in d.outputs))  # no sample lies inside the interval

    def test_one_second_pan(self):
        xs = [pan(round(0.2 * k, 6), 10.0, 11.0, 300.0, 525.0) for k in range(80)]
        for lag in (0.0, 0.1, 0.25):
            with self.subTest(lag=lag):
                d = lagged(CROSS, xs, [(10.0, "pause"), (11.0, "resume")], lag)
                self.assertEqual(d.candidates, [])
                p = paused_at(d)
                self.assertTrue(all(p[t] for t in (10.0, 10.2, 10.4, 10.6, 10.8)), p)
                self.assertFalse(p[11.0])

    def test_the_outputs_do_not_depend_on_when_the_calls_are_made(self):
        # Video-clock reproducibility: boundaries on the sample clock give the same outputs whether a
        # call comes long before or just before the first sample at or past its boundary.
        xs = [pan(round(0.2 * k, 6), 10.0, 10.83, 20.0, 800.0) for k in range(80)]

        def outputs(lag):
            d = lagged(TRACK_IN_GATE2, xs, [(10.0, "pause"), (10.83, "resume")], lag, y=700.0)
            return [(o.seq, o.paused, o.candidates, o.states) for o in d.outputs]

        ref = outputs(0.0)
        for lag in (20.0, 0.05, 0.19):
            self.assertEqual(outputs(lag), ref, lag)


class BoundaryTests(unittest.TestCase):
    def test_pause_that_starts_later(self):
        d = Driver(make_rules(ID_FREE))
        inside = foot_box(250, 700)
        d.rules.pause("ptz_moving", at_wall_s=1.0)
        self.assertTrue(d.rules.paused)  # a reason is set
        self.assertEqual(d.rules.pause_reasons, ("ptz_moving",))
        for _ in range(10):
            d.step(dets(inside))
        self.assertEqual([(o.t_s, o.paused) for o in d.outputs if o.paused][0], (1.0, True))
        self.assertTrue(all(not o.paused for o in d.outputs[:5]))
        self.assertEqual([c.seq for c in d.candidates], [1])  # fired before the pause began
        d.rules.resume(at_wall_s=2.5)
        self.assertFalse(d.rules.paused)  # no reason set any more ...
        for _ in range(6):
            d.step(dets(inside))
        self.assertEqual([o.paused for o in d.outputs[10:]], [True, True, True, False, False, False])  # ... until 2.5
        self.assertEqual([c.seq for c in d.candidates], [1, 14])  # fresh window from 2.6 (2 of 3)
        self.assertEqual(d.rules.stats()["paused_samples"], 8)

    def test_boundaries_older_than_the_last_sample_act_from_the_next_one(self):
        d = Driver(make_rules(ID_FREE))
        inside = foot_box(250, 700)
        for _ in range(5):
            d.step(dets(inside))          # 0.0 .. 0.8; fired at 0.2
        d.rules.pause("tamper", at_wall_s=0.3)
        self.assertTrue(d.step(dets(inside)).paused)       # 1.0
        d.rules.resume("tamper", at_wall_s=0.5)
        self.assertFalse(d.step(dets(inside)).paused)      # 1.2: one hit since the pause
        self.assertEqual([c.seq for c in d.candidates], [1])
        d.step(dets(inside))                                # 1.4: two of three
        self.assertEqual([c.seq for c in d.candidates], [1, 7])

    def test_interval_between_two_samples_clears_once(self):
        d = Driver(make_rules(ID_FREE))
        inside = foot_box(250, 700)
        d.step(dets(inside))                                # 0.0
        d.rules.pause("ptz_moving", at_wall_s=0.05)
        d.rules.resume("ptz_moving", at_wall_s=0.1)
        out = d.step(dets(inside))                          # 0.2: past the interval, cleared, not paused
        self.assertFalse(out.paused)
        self.assertEqual(d.candidates, [])                  # one hit since the move, not two of three
        d.step(dets(inside))
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(2, 0.2)])
        self.assertEqual(d.rules.stats()["paused_samples"], 0)

    def test_none_keeps_processing_order(self):
        d = Driver(make_rules(ID_FREE))
        inside = foot_box(250, 700)
        d.step(dets(inside))
        d.rules.pause("ptz_moving")
        self.assertTrue(d.step(dets(inside)).paused)
        d.rules.resume()
        self.assertFalse(d.step(dets(inside)).paused)
        self.assertEqual(d.candidates, [])
        d.step(dets(inside))
        self.assertEqual([c.seq for c in d.candidates], [3])

    def test_two_reasons_with_overlapping_intervals(self):
        d = Driver(make_rules(ID_FREE))
        inside = foot_box(250, 700)
        d.rules.pause("ptz_moving", at_wall_s=0.4)
        d.rules.pause("tamper", at_wall_s=0.8)
        d.rules.resume("ptz_moving", at_wall_s=1.0)
        self.assertEqual(d.rules.pause_reasons, ("tamper",))
        d.rules.resume("tamper", at_wall_s=1.4)
        for _ in range(10):
            d.step(dets(inside))
        self.assertEqual([o.t_s for o in d.outputs if o.paused], [0.4, 0.6, 0.8, 1.0, 1.2])
        self.assertEqual(d.rules.stats()["paused_samples"], 5)
        self.assertFalse(d.rules.paused)

    def test_many_calls_between_two_samples_stay_bounded(self):
        d = Driver(make_rules(ID_FREE))
        inside = foot_box(250, 700)
        d.step(dets(inside))
        for k in range(20000):
            d.rules.pause(f"r{k % 7}", at_wall_s=None if k % 2 else 0.1 + k * 1e-6)
            d.rules.resume(f"r{k % 7}", at_wall_s=None if k % 3 else 0.15 + k * 1e-6)
        self.assertLessEqual(len(d.rules._pause_spans), 256)  # bounded however many calls come in
        self.assertFalse(d.rules.paused)
        d.step(dets(inside))
        d.step(dets(inside))
        self.assertEqual(len(d.rules._pause_spans), 0)


if __name__ == "__main__":
    unittest.main()
