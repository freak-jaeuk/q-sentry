"""P2R-76 (C081): the conditions of the two loitering options, ``occupancy`` and ``stitch`` (both off
by default; design 14장 한계 7: tested synthetically only).

Occupancy (an ID-free timer for one-person zones): the timer starts at a hit and restarts at a hit
that comes more than ``occupancy_gap_s`` after the previous hit, also when the samples in between
were not observed (a camera outage); a zone observed empty for longer than the gap resets it, and
the rule state is active only from the firing until that reset.

Stitch: a track inherits the entry time (and fired flag) of an ended track only when it is the only
gated track within ``stitch_radius`` box heights of where the old one was last observed, it was first
seen after that last sighting, at most ``stitch_gap_s`` after the old track ended, and the old track
was inside the zone (ghosts expire after ``stitch_gap_s``).

Every subject here is observed when it fires, so these pins are unchanged by decision P2D-01 (a
track fires only at an observed in-zone sample). 5 fps, 1000 x 1000 frames.
"""

from __future__ import annotations

import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.track.channel import TrackReport
from tests.unit.test_rules_helpers import CAR, Driver, ScriptedTracks, dets, foot_box, make_rules, state

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
IN = foot_box(250, 700)
FAR = foot_box(800, 300)  # outside the zone, far from where anyone was in it
EMPTY = TrackReport((), (), ())


def cands(d: Driver) -> list[tuple]:
    return [(c.seq, round(c.t_s, 6), round(c.onset_s, 6), c.track_ids,
             None if c.dwell_s is None else round(c.dwell_s, 6)) for c in d.candidates]


def occupancy(**rule):
    return make_rules({"zones": [GATE], "rules": [dict({"id": "o", "type": "loitering", "zone": "gate",
                                                        "dwell_s": 3.0, "occupancy": True}, **rule)]})


def stitching(zone: dict = GATE):
    return make_rules({"zones": [zone], "rules": [{"id": "s", "type": "loitering", "zone": "gate", "dwell_s": 3.0,
                                                   "stitch": True}]})


class OccupancyConditionsTests(unittest.TestCase):
    def test_restart_after_an_outage_longer_than_the_gap(self):
        # Present 0-1.0 s, not observed 1.2-3.8 s, present again from 4.0 s: 3.0 s since the last hit
        # (gap 1.5 s), so the timer restarts at 4.0 and fires at 7.0 with dwell 3.0.
        d = Driver(occupancy())
        for k in range(40):
            if 6 <= k < 20:
                d.step(observed=False)
            else:
                d.step(dets(IN), EMPTY)
        self.assertEqual(cands(d), [(35, 7.0, 4.0, (), 3.0)])

    def test_outage_within_the_gap_keeps_the_timer(self):
        # Not observed 1.2-2.2 s (1.2 s since the last hit at 1.0 s, within the 1.5 s gap): one visit.
        d = Driver(occupancy())
        for k in range(20):
            if 6 <= k < 11:
                d.step(observed=False)
            else:
                d.step(dets(IN), EMPTY)
        self.assertEqual(cands(d), [(15, 3.0, 0.0, (), 3.0)])

    def test_reset_when_the_zone_stays_empty_beyond_the_gap(self):
        # Fires at 3.0 (visit 0-3.0 s); the zone is then observed empty: active until the gap is
        # exceeded, then reset. A second visit of 2.0 s does not fire; a third of 3.0 s does.
        d = Driver(occupancy())
        pattern = "H" * 16 + "N" * 10 + "H" * 11 + "N" * 10 + "H" * 16
        for ch in pattern:
            d.step(dets(IN) if ch == "H" else dets(), EMPTY)
        self.assertEqual(cands(d), [(15, 3.0, 0.0, (), 3.0), (62, 12.4, 9.4, (), 3.0)])
        actives = [state(o, "o").active for o in d.outputs]
        # Last hit of the first visit at 3.0 s (k 15): still active up to 4.4 s (k 22, 1.4 s), reset
        # at 4.6 s (k 23, 1.6 s > 1.5 s); inactive during the unfired second visit and after it.
        self.assertEqual(actives[:63], [False] * 15 + [True] * 8 + [False] * 39 + [True])
        self.assertEqual([state(o, "o").count for o in d.outputs[20:25]], [1, 1, 1, 0, 0])


class StitchConditionsTests(unittest.TestCase):
    def test_ghost_expires_after_the_stitch_gap(self):
        # Track 1 inside 0-1.8 s, ended at 2.0 s; track 2 (first seen at 2.4 s, far away) comes to
        # where track 1 was at 7.4 s, long after the 2 s stitch gap: no inheritance.
        d = Driver(stitching())
        st = ScriptedTracks()
        for k in range(60):
            spec = {1: IN} if k < 10 else {} if k < 12 else {2: FAR} if k < 37 else {2: foot_box(255, 700)}
            d.step(dets(), st.report(d.t, spec))
        self.assertEqual(cands(d), [(52, 10.4, 7.4, (2,), 3.0)])

    def test_track_seen_before_the_last_sighting_does_not_inherit(self):
        # Track 2 exists from 0 s (elsewhere) and walks in at 2.2 s, just after track 1 ended: it is
        # another person, not track 1 seen again.
        d = Driver(stitching())
        st = ScriptedTracks()
        for k in range(40):
            spec = {1: IN} if k < 10 else {}
            spec[2] = FAR if k < 11 else foot_box(255, 700)
            d.step(dets(), st.report(d.t, spec))
        self.assertEqual(cands(d), [(26, 5.2, 2.2, (2,), 3.0)])

    def test_ungated_track_does_not_use_up_the_ghost(self):
        # A car appears where the person was (one sample), then a new person track: the person
        # inherits the entry time 0.0; the car (not of the zone's classes) took nothing.
        d = Driver(stitching())
        st = ScriptedTracks()
        for k in range(40):
            if k < 10:
                spec, cls = {1: IN}, {}
            elif k < 11:
                spec, cls = {}, {}
            elif k < 12:
                spec, cls = {3: foot_box(260, 700)}, {3: CAR}
            else:
                spec, cls = {4: foot_box(255, 700)}, {}
            d.step(dets(), st.report(d.t, spec, cls=cls))
        self.assertEqual(cands(d), [(15, 3.0, 0.0, (4,), 3.0)])

    def test_track_that_never_entered_leaves_no_ghost(self):
        # enter_n 3: track 1 has two in-zone samples only, so it never entered and leaves no ghost;
        # track 2 at the same place starts its own stay at 100.6 s.
        d = Driver(stitching(dict(GATE, enter_n=3)))
        st = ScriptedTracks()
        d.k = 500  # t starts at 100 s
        for k in range(20):
            spec = {1: IN} if k < 2 else {} if k < 3 else {2: foot_box(255, 700)}
            d.step(dets(), st.report(d.t, spec))
        self.assertEqual(cands(d), [(518, 103.6, 100.6, (2,), 3.0)])

    def test_inherits_within_the_gap(self):
        # Control for the conditions above: first seen after the last sighting, within the gap, alone
        # and gated: the new track inherits the entry time.
        d = Driver(stitching())
        st = ScriptedTracks()
        for k in range(30):
            spec = {1: IN} if k < 10 else {} if k < 12 else {2: foot_box(255, 700)}
            d.step(dets(), st.report(d.t, spec))
        self.assertEqual(cands(d), [(15, 3.0, 0.0, (2,), 3.0)])


if __name__ == "__main__":
    unittest.main()
