"""P2R-72 (C063): the detection gates of a zone (MUST-04 AC3) at their limits, the gate on
pass-through steps and the deduplication of exactly two boxes.

A detection counts for a zone when its class is one of the zone's classes, its box height as a
fraction of the frame height lies in [min_height, max_height] (both ends inclusive; max_height 1 is
no upper bound) and its score is at least min_score. Same-group boxes of one object (car and truck
on one vehicle) count once when dedup_iou is set. A track step that crosses a thin zone between two
samples enters it only when the track passes the zone's gates. The earlier engine tests never set
max_height, kept heights and scores far from the limits, used person tracks in the thin zones only
and had three boxes in the dedup test, so these conditions were unpinned.

5 fps, 1000 x 1000 frames: a box h px tall has height fraction h / 1000.
"""

from __future__ import annotations

import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.rules import ChannelRules, parse_channel_rules
from tests.unit.test_rules_helpers import CAR, PERSON, TRUCK, Driver, ScriptedTracks, dets, foot_box, make_rules

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950


def id_free(zone: dict, boxes_per_sample, samples: int = 3, **det_kw) -> Driver:
    d = Driver(make_rules({"zones": [zone], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]}))
    for _ in range(samples):
        d.step(dets(*boxes_per_sample, **det_kw))
    return d


def fired(d: Driver) -> list[tuple[int, float]]:
    return [(c.seq, c.onset_s) for c in d.candidates]


class HeightGateTests(unittest.TestCase):
    def test_max_height_rejects_a_taller_box(self):
        d = id_free(dict(GATE, max_height=0.3), [foot_box(250, 700, h=500)])  # 0.5 > 0.3
        self.assertEqual(fired(d), [])
        d = id_free(dict(GATE, max_height=0.3), [foot_box(250, 700, h=300)])  # exactly 0.3: inclusive
        self.assertEqual(fired(d), [(1, 0.0)])
        d = id_free(GATE, [foot_box(250, 700, h=500)])                       # no max_height: counts
        self.assertEqual(fired(d), [(1, 0.0)])

    def test_min_height_edge_is_inclusive(self):
        d = id_free(dict(GATE, min_height=0.15), [foot_box(250, 700, h=150)])  # exactly 0.15
        self.assertEqual(fired(d), [(1, 0.0)])
        d = id_free(dict(GATE, min_height=0.15), [foot_box(250, 700, h=149)])
        self.assertEqual(fired(d), [])


class ScoreGateTests(unittest.TestCase):
    def test_min_score_edge_is_inclusive(self):
        d = id_free(dict(GATE, min_score=0.5), [foot_box(250, 700)], scores=0.5)  # exactly 0.5
        self.assertEqual(fired(d), [(1, 0.0)])
        d = id_free(dict(GATE, min_score=0.5), [foot_box(250, 700)], scores=0.49)
        self.assertEqual(fired(d), [])


class DedupTests(unittest.TestCase):
    def test_exactly_two_boxes_of_one_vehicle_count_once(self):
        lot = {"id": "lot", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], "classes": ["car", "truck"]}
        car = (300.0, 400.0, 500.0, 520.0)
        truck = (302.0, 401.0, 501.0, 521.0)  # IoU about 0.98 with the car box
        for dedup, want in ((0.9, (1, (truck,), (TRUCK,))), (None, (2, (car, truck), (CAR, TRUCK)))):
            with self.subTest(dedup=dedup):
                cfg = parse_channel_rules({"zones": [lot], "rules": [{"id": "v", "type": "intrusion", "zone": "lot"}]},
                                          {}, "channels[0]", dedup_iou=dedup)
                d = Driver(ChannelRules("c", 0, cfg))
                out = None
                for _ in range(2):
                    out = d.step(dets(car, truck, cls=[CAR, TRUCK], scores=[0.6, 0.8]))
                (c,) = d.candidates
                self.assertEqual((c.count, c.boxes, c.classes), want)  # the higher score of the pair stays
                self.assertEqual(out.states[0].count, want[0])


class PassThroughGateTests(unittest.TestCase):
    STRIP = {"id": "strip", "polygon": [[0.47, 0.0], [0.48, 0.0], [0.48, 1.0], [0.47, 1.0]]}  # x 470..480

    def jump_across(self, cls: int) -> Driver:
        d = Driver(make_rules({"zones": [self.STRIP], "rules": [
            {"id": "t", "type": "intrusion", "zone": "strip", "trigger": "track"}]}))
        st = ScriptedTracks()
        for x in (300, 450, 650, 800):  # 200 px per sample over a 10 px strip: never inside at a sample
            box = foot_box(x, 700)
            d.step(dets(box, cls=cls), st.report(d.t, {1: box}, cls={1: cls}))
        return d

    def test_a_step_across_a_person_only_zone_enters_only_for_a_person(self):
        self.assertEqual([(c.seq, c.subject, c.classes) for c in self.jump_across(PERSON).candidates],
                         [(2, "track:1", (PERSON,))])
        self.assertEqual(self.jump_across(CAR).candidates, [])  # the car fails the zone's class gate


if __name__ == "__main__":
    unittest.main()
