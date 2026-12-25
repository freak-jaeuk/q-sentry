"""P2R-42 (C059): a track new to a line rule counts as settled at its previous observation only when
that observation lay outside the line's hysteresis band.

The rule follows a track from the sample it first passes the line's gates near the line. Before the
fix it took the track's previous observation as settled outside the band without checking it, so a
crossing counted that never happened when (1) the track had been inside the band while failing the
gates (a size or class change near the line), or (2) the track was born in the band: the real
tracker keeps the tentative first detection in the trajectory of a newly confirmed track, so the
first reported step starts in the band (14장: a track that first appears in the band counts only
after it has settled once).

5 fps, 1000 x 1000 frames, line x = 500 from y 100 to 900 (800 px, band 16 px), side A on the left.
"""

from __future__ import annotations

import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.types import Detections
from qsentry.rules import ChannelRules, parse_channel_rules
from qsentry.track import ChannelTracker, TrackerConfig
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules

FENCE = {"id": "fence", "points": [[0.5, 0.1], [0.5, 0.9]]}


def real_run(path, min_height=None) -> list[str]:
    """ChannelTracker + ChannelRules; each (x, height) of ``path`` is detected for three samples,
    after two empty samples. Boxes 100 px wide, bottom at y = 500."""
    line = dict(FENCE) if min_height is None else dict(FENCE, min_height=min_height)
    rules = ChannelRules("c", 0, parse_channel_rules(
        {"lines": [line], "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]}, {}, "channels[0]"))
    trk = ChannelTracker(TrackerConfig())
    found = []
    for k, p in enumerate([None, None] + [p for p in path for _ in range(3)]):
        t = round(k * 0.2, 6)
        if p is None:
            det = Detections.empty()
        else:
            x, h = p
            det = Detections(np.array([[x - 50, 500 - h, x + 50, 500]], np.float32), np.array([0.9], np.float32),
                             np.array([0], np.int16))
        rep = trk.update(det, t, int(round(t * 90000)))
        out = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=1000, src_h=1000,
                           detections=det, tracks=rep, observed=True)
        found += [c.direction for c in out.candidates]
    return found


class GateStartsPassingInTheBandTests(unittest.TestCase):
    def test_scripted_size_gate_starts_passing_inside_the_band(self):
        # B, band B, band A (gate fails: 110 px < 120 px), band B (passes), B, B: never left side B.
        d = Driver(make_rules({"lines": [dict(FENCE, min_height=0.12)],
                               "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]}))
        st = ScriptedTracks()
        for x, h in [(540, 110), (510, 110), (495, 110), (505, 130), (540, 130), (560, 130)]:
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500, 40, h)}))
        self.assertEqual(d.candidates, [])

    def test_scripted_class_gate_starts_passing_inside_the_band(self):
        car, truck = 2, 5
        d = Driver(make_rules({"lines": [dict(FENCE, classes=["car"])],
                               "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]}))
        st = ScriptedTracks()
        for x, cls in [(540, truck), (510, truck), (495, truck), (505, car), (540, car), (560, car)]:
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500)}, cls={1: cls}))
        self.assertEqual(d.candidates, [])

    def test_real_tracker_gate_starts_passing_inside_the_band(self):
        path = [(540, 240), (525, 240), (510, 240), (494, 240), (506, 260), (525, 260), (540, 260)]
        self.assertEqual(real_run(path, min_height=0.25), [])

    def test_real_crossing_with_a_gate_change_still_counts(self):
        # Control: the track passes the gate while it is outside the band on side A, then crosses.
        d = Driver(make_rules({"lines": [dict(FENCE, min_height=0.12)],
                               "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]}))
        st = ScriptedTracks()
        for x, h in [(400, 110), (440, 130), (470, 130), (530, 130), (560, 130)]:
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500, 40, h)}))
        self.assertEqual([(c.seq, c.direction) for c in d.candidates], [(3, "a_to_b")])


class BornInTheBandTests(unittest.TestCase):
    def test_real_tracker_track_first_detected_in_the_band(self):
        self.assertEqual(real_run([(494, 250), (506, 250), (520, 250), (540, 250)]), [])
        self.assertEqual(real_run([(506, 250), (494, 250), (480, 250), (460, 250)]), [])

    def test_real_tracker_track_born_outside_the_band_counts(self):
        self.assertEqual(real_run([(470, 250), (494, 250), (506, 250), (520, 250), (540, 250)]), ["a_to_b"])

    def test_tentative_point_in_the_band(self):
        # The same with a scripted tentative observation (the trajectory a newly confirmed track has).
        d = Driver(make_rules({"lines": [FENCE], "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]}))
        st = ScriptedTracks()
        d.step(dets(), st.report(0.0, {}))
        d.step(dets(), st.report(0.2, {1: foot_box(506, 500)}, tentative={1: [(0.0, foot_box(494, 500))]}))
        for x in (520, 540, 600):
            d.step(dets(), st.report(d.t, {1: foot_box(x, 500)}))
        self.assertEqual(d.candidates, [])


if __name__ == "__main__":
    unittest.main()
