"""Adversarial tests of the rule engine (qsentry.rules.ChannelRules) from the branch's tester: each class
reproduces one defect found in review and pins the fixed behaviour.

* FrameBorderTests: a zone drawn down to the bottom (or right) border of the frame never held a
  person whose box reaches that border (boxes are clipped to the frame; the half-open
  point-in-polygon test leaves the polygon's bottom and right edges out).
* RepeatedInstantTests: a sample at the instant of the previous one (a repeated PTS, which the
  tracker treats as the same instant) counted again: a second line crossing, a second ID-free hit,
  a second in-zone sample for ``enter_n``.
* PauseBetweenSamplesTests: ``pause`` and ``resume`` between two samples left the state in place, so
  a step across a PTZ move counted as a crossing. The thread test hands control between its two
  threads explicitly (P2R-73: left to the scheduler, it checked nothing on one CPU); its free-running
  variant is a stress run that asserts consistency only.
* LostTrackEvidenceTests: a lost track whose trajectory the tracker had already pruned fired with a
  far-away sentinel box as evidence. (Since decision P2D-01 a loitering rule no longer fires while
  the track is lost; a loiterer whose trajectory was pruned fires when it is observed again, with
  the box of that sample.)
* MalformedDetectionTests: huge finite box coordinates raised floating-point warnings, and
  detections with arrays of different lengths crashed ``update``.
* LineGateFlickerTests: a track near a line that stopped passing the line's gates was "settled" at
  once, so a crossing counted while the track was still inside the hysteresis band (also when it
  then went back).
* MissingDetectionsTests: ``detections=None`` on an observed sample counted as an observed sample
  without hits (re-arming the ID-free trigger), unlike ``tracks=None``.

Synthetic, deterministic scenes at 5 fps on 1000 x 1000 frames (tests/unit/test_rules_helpers.py).
"""

from __future__ import annotations

import math
import threading
import time
import unittest
import warnings

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.event_types import Trigger
from qsentry.common.types import Detections
from qsentry.track import ChannelTracker, TrackerConfig
from qsentry.track.channel import TrackReport
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules, state

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}   # x 100..400, y 500..950
BOTTOM = {"id": "bottom", "polygon": [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]]}  # down to the frame border
FENCE = {"id": "fence", "points": [[0.5, 0.1], [0.5, 0.9]]}                              # x = 500, band 16 px
EMPTY = TrackReport((), (), ())


def seqs(d: Driver, rule_id: str | None = None) -> list[int]:
    return [c.seq for c in d.candidates if rule_id is None or c.rule_id == rule_id]


class FrameBorderTests(unittest.TestCase):
    def border_rules(self, zone=BOTTOM):
        zid = zone["id"]
        return make_rules({"zones": [zone], "rules": [
            {"id": "i", "type": "intrusion", "zone": zid},
            {"id": "t", "type": "intrusion", "zone": zid, "trigger": "track"},
            {"id": "l", "type": "loitering", "zone": zid, "dwell_s": 1.0}]})

    def test_box_clipped_at_the_bottom_border_is_inside(self):
        d = Driver(self.border_rules())
        st = ScriptedTracks()
        box = (480.0, 700.0, 520.0, 1000.0)  # a person cut off by the bottom of the frame: y2 == H
        for _ in range(8):
            d.step(dets(box), st.report(d.t, {1: box}, det_ids=[1]))
        self.assertEqual((seqs(d, "i"), seqs(d, "t"), seqs(d, "l")), ([1], [0], [5]))
        self.assertEqual(d.candidates[0].boxes, (box,))  # evidence keeps the real box (only the test point moves)

    def test_filtered_track_box_beyond_the_bottom_and_right_borders(self):
        # A Kalman-filtered track box may overshoot the frame although its detections are clipped.
        d = Driver(self.border_rules())
        st = ScriptedTracks()
        below = (480.0, 700.0, 520.0, 1003.0)
        right = (985.0, 600.0, 1019.0, 760.0)  # anchor x = 1002 > W
        d.step(dets(), st.report(d.t, {1: below, 2: right}))
        self.assertEqual(sorted(c.subject for c in d.candidates), ["track:1", "track:2"])

    def test_zones_off_the_border_and_far_boxes_stay_out(self):
        # The border rule must not widen zones that stop short of the border ...
        d = Driver(self.border_rules(GATE))
        st = ScriptedTracks()
        box = (230.0, 800.0, 270.0, 1000.0)  # below the gate's bottom edge (y 950)
        for _ in range(3):
            d.step(dets(box), st.report(d.t, {1: box}))
        self.assertEqual(d.candidates, [])
        # ... also next to a zone that does reach it (same anchors, one test pass for all zones)
        d = Driver(make_rules({"zones": [GATE, BOTTOM], "rules": [
            {"id": "g", "type": "intrusion", "zone": "gate"}, {"id": "b", "type": "intrusion", "zone": "bottom"}]}))
        for _ in range(3):
            d.step(dets(box), EMPTY)
        self.assertEqual([(c.rule_id, c.seq) for c in d.candidates], [("b", 1)])
        # ... nor pull malformed detections (replaced by a far-away box) into a zone over the whole frame.
        frame = {"id": "frame", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}
        d = Driver(make_rules({"zones": [frame], "rules": [{"id": "i", "type": "intrusion", "zone": "frame"}]}))
        for _ in range(3):
            d.step(dets((np.nan, 10.0, 20.0, 30.0), (np.inf, -np.inf, 5.0, 5.0)), EMPTY)
        self.assertEqual(d.candidates, [])

    def test_real_tracker_person_at_the_bottom_of_the_frame(self):
        d = Driver(self.border_rules())
        tracker = ChannelTracker(TrackerConfig())
        for k in range(10):
            x = 300.0 + 12.0 * k  # walking along the bottom of the frame, box clipped there
            det = dets((x - 30.0, 820.0, x + 30.0, 1000.0))
            d.step(det, tracker.update(det, d.t, k * 18000))
        self.assertEqual(sorted({c.rule_id for c in d.candidates}), ["i", "l", "t"])


class RepeatedInstantTests(unittest.TestCase):
    def test_real_tracker_repeated_pts_counts_one_crossing(self):
        rules = make_rules({"lines": [FENCE], "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]})
        tracker = ChannelTracker(TrackerConfig())
        samples = [(0.0, 400), (0.2, 430), (0.4, 460), (0.6, 490), (0.8, 540), (0.8, 540), (0.8 - 5e-7, 540),
                   (1.0, 570), (1.2, 600), (1.4, 630)]
        outs = []
        for k, (t, x) in enumerate(samples):
            det = dets(foot_box(x, 500, 60, 160))
            rep = tracker.update(det, t, int(round(t * 90000)))
            outs.append(rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=1000, src_h=1000,
                                     detections=det, tracks=rep, observed=True))
        got = [(c.seq, c.direction) for o in outs for c in o.candidates]
        self.assertEqual(got, [(4, "a_to_b")])
        st = rules.stats()
        self.assertEqual((st["repeated"], st["timeline_resets"]), (2, 0))
        self.assertIs(outs[5].states, outs[4].states)  # nothing changed at the repeated instant
        self.assertTrue(outs[5].observed)

    def test_repeated_instant_is_not_a_second_hit(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]}))
        inside, outside = foot_box(250, 700), foot_box(600, 700)
        d.step(dets(outside), t=0.0)
        d.step(dets(inside), t=0.2)
        d.step(dets(inside), t=0.2)  # the same instant again: one hit, not two of three
        d.step(dets(outside), t=0.4)
        self.assertEqual(d.candidates, [])
        d.step(dets(inside), t=0.6)  # a real second hit within the window fires
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(4, 0.2)])

    def test_repeated_instant_is_not_a_second_in_zone_sample(self):
        d = Driver(make_rules({"zones": [dict(GATE, enter_n=2)],
                               "rules": [{"id": "t", "type": "intrusion", "zone": "gate", "trigger": "track"}]}))
        st = ScriptedTracks()
        for t, box in ((0.0, foot_box(600, 700)), (0.2, foot_box(250, 700)), (0.2, foot_box(250, 700)),
                       (0.4, foot_box(600, 700)), (0.6, foot_box(600, 700))):
            d.step(dets(), st.report(t, {1: box}), t=t)
        self.assertEqual(d.candidates, [])


class PauseBetweenSamplesTests(unittest.TestCase):
    def test_step_across_an_unseen_pause_is_no_crossing(self):
        rules = make_rules({"lines": [FENCE], "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]})
        d = Driver(rules)
        st = ScriptedTracks()
        for x in (300, 320, 340):
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500)}))
        rules.pause("ptz_moving")  # the camera moves and stops before the next sample arrives
        rules.resume("ptz_moving")
        self.assertFalse(rules.paused)
        for x in (700, 720):  # the same person, now on the other side of the line in the new view
            out = d.step(dets(), st.report(d.t, {1: foot_box(x, 500)}))
            self.assertFalse(out.paused)
        self.assertEqual(d.candidates, [])
        for x in (500, 300):  # movement after the pause counts as usual (settled at 720)
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500)}))
        self.assertEqual([(c.seq, c.direction) for c in d.candidates], [(6, "b_to_a")])

    def test_id_free_window_starts_over(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]})
        d = Driver(rules)
        inside = foot_box(250, 700)
        d.step(dets(inside))
        rules.pause("tamper")
        rules.resume()
        d.step(dets(inside))
        self.assertEqual(d.candidates, [])  # one hit since the pause, not two of three
        d.step(dets(inside))
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(2, 0.2)])

    @staticmethod
    def thread_rules():
        return make_rules({"zones": [GATE], "lines": [FENCE], "rules": [
            {"id": "i", "type": "intrusion", "zone": "gate", "min_hits": 1, "window": 1},
            {"id": "x", "type": "line_crossing", "line": "fence"}]})

    @staticmethod
    def thread_update(rules, st: ScriptedTracks, k: int):
        x = 300 + (k % 40) * 10  # walks across the fence again and again
        return rules.update(seq=k, pts=k, t_s=k * 0.2, wall_s=0.0, src_w=1000, src_h=1000,
                            detections=dets(foot_box(250, 700) if k % 2 else foot_box(600, 700)),
                            tracks=st.report(k * 0.2, {1: foot_box(x, 500)}), observed=True)

    def test_pause_and_resume_from_another_thread(self):
        # The pause hook is called from other threads (PTZ, tamper). Control is handed over
        # explicitly (P2R-73): before every tenth sample the update loop asks the toggler thread for
        # its next action and waits until it is done, so the interleaving does not depend on how the
        # OS and the GIL schedule the two threads (on one CPU the toggler used to starve). Actions, in
        # turn: a pause that spans the next samples, its resume, and a pause and resume that come
        # and go between two samples. Every paused output is consistent: no candidate, no active state.
        rules = self.thread_rules()
        request, done, stop = threading.Event(), threading.Event(), threading.Event()
        errors: list[BaseException] = []

        def toggler():
            step = 0
            try:
                while not stop.is_set():
                    if not request.wait(0.05):
                        continue
                    request.clear()
                    m, phase = divmod(step, 3)
                    if phase == 0:
                        rules.pause(f"r{m % 3}")
                    elif phase == 1:
                        rules.resume(f"r{m % 3}" if m % 2 else None)
                    else:
                        rules.pause("between")
                        rules.resume("between")
                    step += 1
                    done.set()
            except BaseException as exc:  # reported by the main thread
                errors.append(exc)
                done.set()

        th = threading.Thread(target=toggler, daemon=True)
        th.start()
        paused = []
        fired = []
        try:
            st = ScriptedTracks()
            for k in range(600):
                if k % 10 == 0:
                    request.set()
                    self.assertTrue(done.wait(30.0), "the toggler thread did not answer")
                    done.clear()
                    self.assertEqual(errors, [])
                out = self.thread_update(rules, st, k)
                if out.paused:
                    paused.append(k)
                    self.assertEqual(out.candidates, ())
                    self.assertFalse(any(s.active for s in out.states))
                else:
                    fired.extend(c.seq for c in out.candidates if c.rule_id == "i")
        finally:
            stop.set()
            th.join(5.0)
        self.assertFalse(th.is_alive())
        self.assertEqual(errors, [])
        # Exactly the samples after a spanning pause and before its resume are paused.
        self.assertEqual(paused, [k for k in range(600) if (k // 10) % 3 == 0])
        self.assertEqual(rules.stats()["paused_samples"], 200)
        self.assertFalse(rules.paused)
        # The rules run between the pauses: the ID-free rule fires again at the first hit after
        # each pause (also one that came and went between two samples).
        self.assertEqual(fired, [k for k in range(600) if k % 30 in (11, 21)])

    def test_pause_and_resume_from_another_thread_free_running(self):
        # The same calls without any hand-over (a stress run): whatever the scheduling gives, every
        # sample sees a consistent snapshot. Nothing is asserted about how many samples were paused,
        # since on one CPU the toggler may not run at all during the loop.
        rules = self.thread_rules()
        stop = threading.Event()

        def toggler():
            k = 0
            while not stop.is_set():
                rules.pause(f"r{k % 3}")
                if k % 2:
                    time.sleep(0.0005)  # some pauses span samples, others come and go between two
                rules.resume(f"r{k % 3}" if k % 5 else None)
                time.sleep(0.0005)
                k += 1

        th = threading.Thread(target=toggler, daemon=True)
        th.start()
        try:
            st = ScriptedTracks()
            for k in range(3000):
                out = self.thread_update(rules, st, k)
                if out.paused:
                    self.assertEqual(out.candidates, ())
                    self.assertFalse(any(s.active for s in out.states))
        finally:
            stop.set()
            th.join(5.0)
        self.assertFalse(th.is_alive())
        self.assertEqual(rules.stats()["updates"], 3000)

    def test_pause_seen_by_a_sample_clears_once(self):
        # A pause that samples did see works as before; resuming does not clear a second time.
        rules = make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]})
        d = Driver(rules)
        inside = foot_box(250, 700)
        rules.pause("ptz_moving")
        self.assertTrue(d.step(dets(inside)).paused)
        rules.resume()
        d.step(dets(inside))
        d.step(dets(inside))
        self.assertEqual([(c.seq, c.onset_s) for c in d.candidates], [(2, 0.2)])
        self.assertEqual(rules.stats()["paused_samples"], 1)


class LostTrackEvidenceTests(unittest.TestCase):
    def test_loiterer_with_a_pruned_trajectory_fires_when_observed_again(self):
        # trajectory_s 1 s is a valid tracker setting: a track lost for longer has an empty trajectory.
        # Seen 0-0.6 s, lost 0.8-2.2 s (T 2 s passes while lost), seen again from 2.4 s.
        rules = make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate",
                                                         "dwell_s": 2.0}]})
        tracker = ChannelTracker(TrackerConfig(trajectory_s=1.0, lost_buffer_s=2.0))
        d = Driver(rules)
        pruned = False
        for k in range(14):
            det = dets(foot_box(250, 700, 60, 160)) if (k < 4 or k >= 12) else dets()
            rep = tracker.update(det, d.t, k * 18000)
            if 4 <= k < 12:
                self.assertEqual(rep.tracks[0].state.value, "lost")
                pruned = pruned or rep.tracks[0].trajectory == ()
            d.step(det, rep)
            if d.candidates:
                break
        self.assertTrue(pruned)
        (c,) = d.candidates
        self.assertEqual((c.subject, c.seq), ("track:1", 12))
        self.assertAlmostEqual(c.dwell_s, 2.4, places=9)
        self.assertEqual(rep.tracks[0].state.value, "confirmed")
        self.assertEqual(c.boxes, (rep.tracks[0].box,))  # the box of the firing sample, never a sentinel
        self.assertIsNone(c.evidence_t_s)
        self.assertTrue(all(0.0 <= v <= 1000.0 for v in c.boxes[0]), c.boxes)

    def test_track_intrusion_with_heading_fires_while_lost_at_the_last_observed_box(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "h", "type": "intrusion", "zone": "gate",
                                                         "trigger": "track",
                                                         "heading": {"deg": 0, "tol_deg": 30, "min_speed": 0.0}}]})
        d = Driver(rules)
        st = ScriptedTracks(trajectory_s=0.1)
        d.step(dets(), st.report(d.t, {1: foot_box(250, 700)}, direction={1: (0.0, -50.0)}))  # moving up: no
        out = d.step(dets(), st.report(d.t, {1: None}, direction={1: (60.0, 0.0)}))  # lost, now heading +x
        self.assertEqual(st.tracks[1].hist, [])  # pruned: the report has no last observation
        (c,) = out.candidates
        self.assertEqual(c.boxes, (foot_box(250, 700),))


class MalformedDetectionTests(unittest.TestCase):
    RAW = {"zones": [GATE, {"id": "ov", "anchor": "overlap",
                            "polygon": [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]]}],
           "lines": [FENCE],
           "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}, {"id": "o", "type": "intrusion", "zone": "ov"},
                     {"id": "x", "type": "line_crossing", "line": "fence"}]}

    def test_huge_coordinates_raise_no_float_warnings(self):
        d = Driver(make_rules(self.RAW))
        boxes = np.array([[1e308, 1e308, 1.7e308, 1.7e308], [-1e308, 0.0, 1e308, 1e308], foot_box(250, 700),
                          [-1e300, -1e300, 1e300, 1e300]], np.float64)
        det = Detections(boxes, np.full(4, 0.9, np.float32), np.zeros(4, np.int16))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            d.step(det, TrackReport((), (None,) * 4, ()))
            out = d.step(det, TrackReport((), (None,) * 4, ()))
        self.assertEqual([(c.rule_id, c.count, c.boxes) for c in out.candidates], [("i", 1, (foot_box(250, 700),))])

    def test_arrays_of_different_lengths_are_ignored(self):
        d = Driver(make_rules(self.RAW))
        inside = foot_box(250, 700)
        d.step(dets(inside), EMPTY)
        d.step(dets(inside), EMPTY)
        self.assertEqual(seqs(d), [1])
        bad = Detections(np.array([inside] * 3, np.float32), np.full(2, 0.9, np.float32), np.zeros(3, np.int16))
        with self.assertLogs("qsentry.rules.engine", level="WARNING") as logs:
            for _ in range(4):  # no observation for the ID-free trigger: it does not re-arm
                out = d.step(bad, EMPTY)
                self.assertEqual(out.candidates, ())
        self.assertEqual(len(logs.records), 1)
        d.step(dets(inside), EMPTY)
        d.step(dets(inside), EMPTY)
        self.assertEqual(seqs(d), [1])
        self.assertTrue(state(d.outputs[-1], "i").active)


class LineGateFlickerTests(unittest.TestCase):
    CAR_FENCE = dict(FENCE, classes=["car"])

    def walk(self, steps):
        d = Driver(make_rules({"lines": [self.CAR_FENCE], "rules": [{"id": "x", "type": "line_crossing",
                                                                       "line": "fence"}]}))
        st = ScriptedTracks()
        for x, cls in steps:
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500)}, cls={1: cls}))
        return d

    def test_no_count_inside_the_band(self):
        car, truck = 2, 5
        d = self.walk([(300, car), (450, car), (505, car), (505, truck), (510, truck)])
        self.assertEqual(d.candidates, [])  # still within the band (16 px) on the far side
        d = self.walk([(300, car), (450, car), (505, car), (505, truck), (600, truck)])
        self.assertEqual([(c.seq, c.direction, c.onset_s) for c in d.candidates], [(4, "a_to_b", 0.4)])

    def test_flicker_and_return_is_no_crossing(self):
        car, truck = 2, 5
        d = self.walk([(300, car), (450, car), (505, car), (495, truck), (300, truck), (300, car)])
        self.assertEqual(d.candidates, [])


class MissingDetectionsTests(unittest.TestCase):
    def test_detections_none_is_no_observation_for_the_id_free_trigger(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]}))
        inside = foot_box(250, 700)
        d.step(dets(inside), EMPTY)
        d.step(dets(inside), EMPTY)
        for _ in range(3):  # ok samples without detections (exit_m is 3): not three misses
            out = d.step(None, EMPTY)
            self.assertTrue(out.observed)
        d.step(dets(inside), EMPTY)
        d.step(dets(inside), EMPTY)
        self.assertEqual(seqs(d), [1])
        # the same samples with empty detections are three misses: the trigger re-arms and fires again
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]}))
        for det in [dets(inside)] * 2 + [dets()] * 3 + [dets(inside)] * 2:
            d.step(det, EMPTY)
        self.assertEqual(seqs(d), [1, 6])

    def test_occupancy_timer_does_not_fire_without_detections(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate",
                                                           "dwell_s": 1.0, "occupancy": True}]}))
        inside = foot_box(250, 700)
        for k in range(10):
            d.step(None if 4 <= k <= 6 else dets(inside), EMPTY)
        occ = [c for c in d.candidates if c.trigger is Trigger.OCCUPANCY]
        self.assertEqual([(c.seq, c.onset_s) for c in occ], [(7, 0.0)])
        self.assertTrue(math.isclose(occ[0].dwell_s, 1.4))


if __name__ == "__main__":
    unittest.main()
