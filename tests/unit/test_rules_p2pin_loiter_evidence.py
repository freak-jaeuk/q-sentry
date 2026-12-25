"""P2R-77 (C082): the evidence of a track loitering candidate and its rule state.

* ``dwell_s`` is the measured dwell t - entry at the firing sample (MUST-05 AC5 evidence; the
  evaluation derives the MUST-03 AC4 dwell error from it), not the configured T: with a heading the
  rule fires at the first sample past T where the heading holds, which may be long after T.
* The rule fires at exactly the first sample at or past entry + T (media time, with the engine's
  1e-6 s tolerance), at every phase of the entry against the sample grid.
* RuleState.count and track_ids hold the subjects that are loitering (the stays the rule has fired
  for, decision P2D-01), not everyone inside the zone; the incident layer uses the count for alarms
  raised without a candidate.

Every subject here is observed at the sample it fires (a lost track never fires since decision
P2D-01: tests/unit/test_p2d_r_loitering.py). 5 fps, 1000 x 1000 frames.
"""

from __future__ import annotations

import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules, state

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
IN = foot_box(250, 700)
OUT = foot_box(700, 700)


def loiter(**rule):
    return make_rules({"zones": [GATE], "rules": [dict({"id": "l", "type": "loitering", "zone": "gate",
                                                        "dwell_s": 2.0}, **rule)]})


class LoiteringEvidenceTests(unittest.TestCase):
    def test_dwell_is_measured_not_the_configured_t(self):
        # T 2 s; the heading (+x) first holds at 4.0 s: the candidate reports dwell 4.0.
        d = Driver(loiter(heading={"deg": 0, "tol_deg": 45, "min_speed": 0.0}))
        st = ScriptedTracks()
        for k in range(30):
            d.step(dets(), st.report(d.t, {1: IN}, direction={1: (0.0, 0.0) if k < 20 else (40.0, 0.0)}))
        self.assertEqual([(c.seq, c.t_s, c.onset_s, c.track_ids, round(c.dwell_s, 6)) for c in d.candidates],
                         [(20, 4.0, 0.0, (1,), 4.0)])

    def test_fires_exactly_at_entry_plus_t_at_every_phase(self):
        for k0 in range(12):
            with self.subTest(k0=k0):
                d = Driver(loiter())
                st = ScriptedTracks()
                for k in range(k0 + 14):
                    d.step(dets(), st.report(d.t, {1: IN if k >= k0 else OUT}))
                self.assertEqual([c.seq - k0 for c in d.candidates], [10])  # entry + 2.0 s, 10 samples
                c = d.candidates[0]
                self.assertAlmostEqual(c.onset_s, round(k0 * 0.2, 6), places=9)

    def test_state_counts_loiterers_only(self):
        d = Driver(loiter())
        st = ScriptedTracks()
        rows = []
        for k in range(14):
            spec = {1: foot_box(200, 700)}
            if k >= 8:
                spec[2] = foot_box(300, 700)  # inside from 1.6 s: not loitering before 3.6 s
            out = d.step(dets(), st.report(d.t, spec))
            s = state(out, "l")
            rows.append((s.active, s.count, s.track_ids))
        self.assertEqual(rows[9], (False, 0, ()))
        self.assertEqual(rows[10:], [(True, 1, (1,))] * 4)  # track 1 past T at 2.0 s; track 2 is not
        self.assertEqual([(c.subject, c.count) for c in d.candidates], [("track:1", 2)])  # count: everyone inside


if __name__ == "__main__":
    unittest.main()
