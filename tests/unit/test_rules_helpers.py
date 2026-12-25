"""Helpers for the rule engine tests: scripted track reports, detections and a driver, plus checks of
the helpers themselves.

Frames are 1000 x 1000 pixels so normalized zone coordinates read directly as pixels / 1000. Time
runs at 5 fps (0.2 s per sample) unless a test says otherwise.
"""

from __future__ import annotations

import unittest
from dataclasses import dataclass, field

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.types import Detections
from qsentry.rules import ChannelRules, parse_channel_rules, parse_schedules
from qsentry.track.channel import TrackReport
from qsentry.track.tracker import TrackOutput, TrackState

W = H = 1000
DT = 0.2
PERSON, CAR, TRUCK = 0, 2, 5


def foot_box(x: float, y: float, w: float = 40.0, h: float = 120.0) -> tuple[float, float, float, float]:
    """A box whose bottom centre (the default anchor) is at (x, y)."""
    return (x - w / 2, y - h, x + w / 2, y)


def dets(*boxes, cls: int | list[int] = PERSON, scores: float | list[float] = 0.9) -> Detections:
    n = len(boxes)
    if n == 0:
        return Detections.empty()
    c = cls if isinstance(cls, list) else [cls] * n
    s = scores if isinstance(scores, list) else [scores] * n
    return Detections(np.array(boxes, np.float32).reshape(-1, 4), np.array(s, np.float32), np.array(c, np.int16))


@dataclass
class _Trk:
    cls: int
    first_s: float
    hist: list = field(default_factory=list)   # (t, x1, y1, x2, y2) per observation


class ScriptedTracks:
    """Builds TrackReports from a script: per sample, {track id: box} for observed tracks and
    {track id: None} for lost ones, whose reported (predicted) box is then far away, or
    {track id: ("lost", box)} to give a lost track a particular predicted box. A rule that wrongly
    used the prediction would show it. Tracks left out of a sample are removed.

    ``tentative`` gives a track that is new in this report the observations the real tracker made
    while the track was still tentative (unreported): {track id: [(t, box), ...]}, oldest first. They
    open its trajectory and set its first_seen_s, as ChannelTracker does for a newly confirmed track."""

    def __init__(self, trajectory_s: float = 5.0) -> None:
        self.tracks: dict[int, _Trk] = {}
        self.trajectory_s = trajectory_s

    def report(self, t: float, spec: dict[int, tuple | None], cls: dict[int, int] | None = None,
               direction: dict[int, tuple[float, float] | None] | None = None,
               det_ids: list[int | None] | None = None,
               tentative: dict[int, list] | None = None) -> TrackReport:
        removed = sorted(tid for tid in self.tracks if tid not in spec)
        for tid in removed:
            del self.tracks[tid]
        outs = []
        for tid in sorted(spec):
            box = spec[tid]
            predicted = (5000.0, 5000.0, 5040.0, 5120.0)
            if isinstance(box, tuple) and len(box) == 2 and box[0] == "lost":
                box, predicted = None, tuple(map(float, box[1]))
            trk = self.tracks.get(tid)
            if trk is None:
                if box is None:
                    raise ValueError("a new track must be observed")
                early = [(float(tt), *map(float, b)) for tt, b in (tentative or {}).get(tid, ())]
                trk = self.tracks[tid] = _Trk((cls or {}).get(tid, PERSON), early[0][0] if early else t, early)
            elif tentative and tid in tentative:
                raise ValueError("tentative observations belong to a new track")
            if cls and tid in cls:
                trk.cls = cls[tid]
            if box is not None:
                trk.hist.append((t, *map(float, box)))
            trk.hist = [p for p in trk.hist if p[0] >= t - self.trajectory_s - 1e-9]
            if direction is not None and tid in direction:
                d = direction[tid]
            else:
                d = _velocity(trk.hist)
            observed = box is not None
            outs.append(TrackOutput(
                id=tid, cls=trk.cls, box=tuple(map(float, box)) if observed else predicted,
                score=0.9, state=TrackState.CONFIRMED if observed else TrackState.LOST, first_seen_s=trk.first_s,
                last_seen_s=trk.hist[-1][0] if trk.hist else trk.first_s, first_seen_pts=None, last_seen_pts=None,
                hits=len(trk.hist), det_index=0 if observed else -1, direction=d, trajectory=tuple(trk.hist)))
        dt = tuple(det_ids) if det_ids is not None else ()
        return TrackReport(tuple(outs), dt, tuple(removed))


def _velocity(hist: list) -> tuple[float, float] | None:
    if len(hist) < 2:
        return None
    p0, p1 = hist[max(0, len(hist) - 6)], hist[-1]
    span = p1[0] - p0[0]
    if span <= 0:
        return None
    return (0.5 * ((p1[1] + p1[3]) - (p0[1] + p0[3])) / span, 0.5 * ((p1[2] + p1[4]) - (p0[2] + p0[4])) / span)


def make_rules(raw: dict, schedules: dict | None = None, channel_id: str = "cam01") -> ChannelRules:
    cfg = parse_channel_rules(raw, parse_schedules(schedules), "channels[0]")
    return ChannelRules(channel_id, 0, cfg)


class Driver:
    """Feeds samples to a ChannelRules at 5 fps and collects candidates."""

    def __init__(self, rules: ChannelRules, wall0: float = 0.0, dt: float = DT, size: tuple[int, int] = (W, H)) -> None:
        self.rules = rules
        self.wall0 = wall0
        self.dt = dt
        self.k = 0
        self.size = size
        self.outputs = []
        self.candidates = []

    @property
    def t(self) -> float:
        return round(self.k * self.dt, 6)

    def step(self, detections: Detections | None = None, tracks: TrackReport | None = None, observed: bool = True,
             t: float | None = None):
        t = self.t if t is None else t
        out = self.rules.update(seq=self.k, pts=int(round(t * 90000)), t_s=t, wall_s=self.wall0 + t,
                                src_w=self.size[0], src_h=self.size[1], detections=detections, tracks=tracks,
                                observed=observed, t_capture_ns=int(t * 1e9))
        self.k += 1
        self.outputs.append(out)
        self.candidates.extend(out.candidates)
        return out

    def skip(self, n: int = 1):
        """Samples that were not observed (dropped, failed or skipped)."""
        for _ in range(n):
            self.step(observed=False)

    def by_rule(self, rule_id: str) -> list:
        return [c for c in self.candidates if c.rule_id == rule_id]


def state(out, rule_id: str):
    return next(s for s in out.states if s.rule_id == rule_id)


class HelperTests(unittest.TestCase):
    def test_scripted_tracks_trajectory_and_removal(self):
        st = ScriptedTracks()
        r1 = st.report(0.0, {1: foot_box(100, 500)})
        self.assertEqual(r1.tracks[0].state, TrackState.CONFIRMED)
        r2 = st.report(0.2, {1: None, 2: foot_box(300, 500)})
        lost = r2.tracks[0]
        self.assertEqual(lost.state, TrackState.LOST)
        self.assertEqual(lost.trajectory[-1][1:], foot_box(100, 500))  # last observation kept
        r3 = st.report(0.4, {2: foot_box(310, 500)})
        self.assertEqual(r3.removed_ids, (1,))
        self.assertAlmostEqual(r3.tracks[0].direction[0], 50.0)

    def test_tentative_observations_open_the_trajectory(self):
        st = ScriptedTracks()
        rep = st.report(0.4, {1: foot_box(100, 500)}, tentative={1: [(0.0, foot_box(90, 500))]})
        (o,) = rep.tracks
        self.assertEqual((o.first_seen_s, o.last_seen_s, o.hits), (0.0, 0.4, 2))
        self.assertEqual([p[0] for p in o.trajectory], [0.0, 0.4])
        with self.assertRaises(ValueError):
            st.report(0.6, {1: foot_box(100, 500)}, tentative={1: [(0.5, foot_box(90, 500))]})

    def test_foot_box_anchor(self):
        x1, y1, x2, y2 = foot_box(250, 600)
        self.assertEqual(((x1 + x2) / 2, y2), (250, 600))


if __name__ == "__main__":
    unittest.main()
