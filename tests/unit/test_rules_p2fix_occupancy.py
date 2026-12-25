"""P2R-43 (C080): the occupancy timer (loitering ``occupancy: true``) fires only at a hit sample, with
the measured dwell.

Before the fix the timer fired on any sample with detections once t - start reached T, also on a
sample without a hit while the zone had been empty for up to ``occupancy_gap_s``: a visit ending at
8.6 s (T 10 s, gap 1.5 s) got a 10 s loitering alarm with dwell_s 10.0 (MUST-04 AC2: shorter than T;
MUST-03 AC4: a dwell error above 1 s). Track loitering follows the same principle since decision
P2D-01: it fires only at an observed in-zone sample (tests/unit/test_p2d_r_loitering.py).

5 fps, 1000 x 1000 frames, an empty track report (the ID-free timer only).
"""

from __future__ import annotations

import math
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.event_types import Trigger
from qsentry.track.channel import TrackReport
from tests.unit.test_rules_helpers import Driver, dets, foot_box, make_rules, state

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}
IN = foot_box(250, 700)
OUT = foot_box(600, 700)
EMPTY = TrackReport((), (), ())


def occupancy(**rule):
    return make_rules({"zones": [GATE], "rules": [dict({"id": "o", "type": "loitering", "zone": "gate",
                                                        "occupancy": True}, **rule)]})


def occ(d: Driver) -> list:
    return [c for c in d.candidates if c.trigger is Trigger.OCCUPANCY]


class VisitShorterThanTTests(unittest.TestCase):
    def test_no_alarm_after_the_zone_emptied(self):
        # T 10 s and gap 1.5 s (defaults): the zone holds a person until 8.6 s, then is empty.
        for last in (8.6, 9.0, 9.8):
            with self.subTest(last=last):
                d = Driver(occupancy())
                for _ in range(70):
                    d.step(dets(IN) if d.t <= last + 1e-9 else dets(), EMPTY)
                self.assertEqual(occ(d), [])
                self.assertFalse(any(state(o, "o").active for o in d.outputs))

    def test_walking_out_of_the_zone_is_the_same(self):
        d = Driver(occupancy())
        for _ in range(70):
            d.step(dets(IN) if d.t <= 9.0 + 1e-9 else dets(OUT), EMPTY)
        self.assertEqual(occ(d), [])

    def test_visit_of_exactly_t_fires_at_its_last_hit(self):
        d = Driver(occupancy())
        for _ in range(70):
            d.step(dets(IN) if d.t <= 10.0 + 1e-9 else dets(), EMPTY)
        (c,) = occ(d)
        self.assertEqual((c.seq, c.t_s, c.onset_s, c.dwell_s), (50, 10.0, 0.0, 10.0))


class MissedAtTTests(unittest.TestCase):
    def test_missed_at_t_and_seen_again_within_the_gap_fires_at_that_hit(self):
        d = Driver(occupancy())
        for k in range(70):
            hit = not (48 <= k <= 52)  # missed from 9.6 to 10.4 s (0.8 s < gap 1.5 s), seen again at 10.6 s
            d.step(dets(IN) if hit else dets(), EMPTY)
        (c,) = occ(d)
        self.assertEqual((c.seq, c.onset_s, c.count), (53, 0.0, 1))
        self.assertTrue(math.isclose(c.t_s, 10.6) and math.isclose(c.dwell_s, 10.6), (c.t_s, c.dwell_s))
        self.assertEqual(c.boxes, (IN,))  # the boxes of this very sample: the evidence is the firing sample
        self.assertEqual((c.ev_t_s, c.ev_seq), (c.t_s, c.seq))
        actives = [state(o, "o").active for o in d.outputs]
        self.assertEqual(actives.index(True), 53)  # not active in the gap before it fired
        self.assertTrue(all(actives[53:]))

    def test_active_through_a_short_gap_after_firing(self):
        d = Driver(occupancy(dwell_s=2.0, occupancy_gap_s=1.0))
        pattern = [True] * 12 + [False] * 4 + [True] * 2 + [False] * 6  # fires at 2.0; 0.8 s gap; empty after
        for hit in pattern:
            d.step(dets(IN) if hit else dets(), EMPTY)
        self.assertEqual([c.seq for c in occ(d)], [10])
        actives = [state(o, "o").active for o in d.outputs]
        self.assertEqual(actives, [False] * 10 + [True] * 13 + [False])  # reset once the gap exceeds 1.0 s


if __name__ == "__main__":
    unittest.main()
