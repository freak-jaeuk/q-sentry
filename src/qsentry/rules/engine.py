"""Rule engine of one channel: intrusion, loitering and line crossing (MUST-04 AC1-AC4, AC7; MUST-03 AC6).

:class:`ChannelRules` runs on the inference engine's emit thread, after the tracker, once per sample
of its channel in sample order (``observed=False`` for samples that are not ``ok``: dropped, failed
or skipped), except the drop and error records the engine sheds in live mode for samples it held
back while its emit thread was behind (``InferEngine._shed``): those skip the rules, whose clocks,
schedules and pauses then move on at the channel's next sample that reaches them. It returns a
:class:`~qsentry.common.event_types.RuleOutput` with the candidates of that sample (rising edges,
not every sample a condition holds) and the state of every enabled rule.

Subjects and observations
    A detection is gated by the zone's (or line's) classes, box height as a fraction of the frame
    height and score, then tested by its anchor: the bottom centre of the box, or with ``anchor:
    overlap`` the ratio area(box ∩ zone) / area(box). Track rules use the confirmed and lost tracks
    of the tracker's report: a confirmed track is observed in this sample at its (filtered) box; a
    lost track is not observed and stays where it was last observed (never at its prediction), and a
    track intrusion candidate fired while it is lost (a heading condition met while lost) carries
    the box of that last observation (kept by the rule, so it does not depend on the tracker's
    trajectory length). Lost samples count neither as in nor as out. Samples that are not ``ok``
    change nothing; only media time moves on. Likewise ``detections=None`` on an ``ok`` sample is no
    observation for the detection-based triggers and ``tracks=None`` none for the track-based ones.
    A sample at the instant of the previous observed sample (a repeated PTS) is no new observation
    either: the tracker adds no hit and no trajectory point for it, and the rules return their
    states unchanged. Classes are read every sample (a track's class may change while it lives); the
    score gate applies to detections only. A ``max_height`` of 1 (the default and the largest value
    allowed) sets no upper bound: filtered track boxes are not clipped and may be taller than the
    frame. Detection boxes that are not finite or reach beyond 1e5 pixels are ignored.

Evidence
    Every box of a candidate was seen in one sample, its evidence sample: the firing sample, or,
    for a track intrusion rule firing while its track is lost, the track's last observation, whose
    media time, PTS and sequence number the candidate carries (``Candidate.evidence_t_s``/
    ``evidence_pts``/``evidence_seq``; contract K02). Loitering and line crossings fire only at
    samples where the track is observed, so their evidence is always the firing sample. Every
    output carries the capture time of its sample as given to ``update``
    (``RuleOutput.t_capture_ns``/``capture_source``; contract K03).

Zones, lines and the frame border
    The point-in-polygon test leaves the right and bottom edges of a polygon out (so a point on an
    edge shared by two zones belongs to exactly one). Boxes are clipped to the frame, so the
    anchor of a person cut off by the bottom of the frame lies exactly on the bottom border (and
    the tracker's filtered box may overshoot it); anchors on or beyond the right or bottom border
    are moved just inside the frame, so a zone drawn to the border holds them. Track steps are
    tested against zone boundaries and lines with the same moved anchors, so a line drawn to the
    border counts such a person in both directions.

Zone membership of a track (``enter_n``/``exit_m``)
    A track enters after ``enter_n`` consecutive observed in-zone samples and leaves after
    ``exit_m`` consecutive observed out-of-zone samples. The stay begins at the first of the
    in-zone samples; for a track that the tracker reports for the first time, at its earliest
    unreported (tentative) observation still in the zone and passing the zone's gates without a
    break, never before the rule was armed (the tracker reports a track only once it is confirmed,
    but its trajectory keeps the tentative detections). A step between two consecutive observed
    positions of a track that crosses the zone boundary while neither end point is inside (a fast
    mover through a thin zone) enters the zone at once (analysis MUST-04 AC1, last sentence;
    bottom-centre zones).

Intrusion (AC1)
    ``trigger: id_free`` (default): a sample is a hit when any gated detection's anchor is in the
    zone. The rule fires on a hit sample when at least ``min_hits`` of the last ``window`` observed
    samples are hits (default 2 of 3), with onset at the first hit of that window, and re-arms
    after ``exit_m`` consecutive observed samples without a hit (the next firing needs fresh hits).
    Observed samples more than ``max_gap_s`` apart start over: the window never spans a gap, and a
    subject still there after the gap fires again (the incident layer merges it). ``trigger: track``
    fires once per track and stay when a confirmed track enters (onset: the start of the stay),
    the fallback the analysis names if the ID-free trigger fails the false-alarm gates; ``both`` runs
    the two side by side (two candidates for one person, merged by the incident layer).

Loitering (AC2)
    Per track: dwell = t - entry; the stay and its entry time survive while the tracker keeps the
    track (lost included, MUST-04 AC2) and through fewer than ``exit_m`` observed out-of-zone
    samples. The rule fires once per stay, at the first sample where dwell >= ``dwell_s`` (default
    10 s) and the tracker observes the track with its anchor in the zone (decision P2D-01): a lost
    track never fires, nor does a track that the exit hysteresis keeps while its anchor is outside;
    they fire at their next observed in-zone sample, if any. ``dwell_s`` is measured at the firing
    sample, which is also the evidence; onset = entry. The rule state (active, count, track ids)
    lists only the stays the rule has fired for, for as long as they last (lost or kept by
    ``exit_m`` included), plus the occupancy timer once it has fired. Options, off by default
    because they trade precision for recall (analysis R-E1, R-E4):
    ``occupancy`` adds an ID-free timer for one-person zones (the zone holds a gated detection
    with gaps of at most ``occupancy_gap_s``; trigger ``occupancy``; it fires at the hit sample
    where the occupancy measured from its first to its latest hit reaches ``dwell_s``, so a visit
    shorter than that never fires, and it stays active through a gap only once it has fired);
    ``stitch`` lets a track that is within ``stitch_radius`` box heights of where an ended track
    (one inside the zone) was last observed, first seen after that last sighting and at most
    ``stitch_gap_s`` after the old track ended, inherit its entry time and fired flag, provided it
    is the only gated track within that radius.

Line crossing (MUST-03 AC6)
    Per confirmed track, a step between consecutive observed anchor positions that crosses the line
    counts with its direction (``a_to_b`` from the side where the cross product is positive). A
    crossing is reported when the track settles outside the hysteresis band after having been
    settled before, with a non-zero net count of crossings in between, so jitter that stays inside
    the band never counts twice. The band's half-width on each side is, per track sample, the larger
    of ``band`` times the line length and ``band_min_h`` times the track's box height in that sample
    (decision P2D-05: a band proportional to the line length alone let the box jitter of a person
    standing on a line short compared with their box leave it and count; ``band_min_h`` 0 restores
    it). A real crossing may therefore settle a sample or two later where the floor is the larger,
    never with another onset. One candidate per crossing; onset is the first observed sample beyond
    the line. The line's gates select the tracks that approach it; a track near the line is then
    followed until it settles even if it stops passing the gates on the way (a class or size flicker
    neither counts a crossing inside the band nor loses one). A track the rule starts to follow
    counts as settled before only if its previous observation lay outside the band (with the floor
    of that observation's own box height): a track that first passes the gates inside the band, or
    that was born there (its tentative first detection), counts only after it has settled once.

Direction condition (MUST-03 AC6): ``heading`` on a track-based rule fires only while the track's
direction vector (pixels per second) points within ``tol_deg`` of ``deg`` and its speed is at least
``min_speed`` box heights per second; intrusion and loitering fire at the first such sample of the
stay (onset stays the entry), a crossing is dropped if the condition fails when it settles. With a
heading the rule state (active, count, track ids) holds only the subjects that met it (fired) and
are still inside, so a person who never meets the heading neither keeps an incident open nor
confirms or re-notifies it; loitering rules list only the stays they fired for, with or without a
heading.

Schedules (AC4) and pause (AC7)
    Outside its schedule a rule is disarmed: no candidates, ``RuleState.armed`` False, its subject
    state cleared. After re-arming, subjects already present start fresh (onset = first armed
    observed sample; steps that began before it do not count). ``pause(reason, at_wall_s)`` stops
    every rule of the channel (PTZ moving, preset left, tamper): no candidates, states cleared,
    ``RuleOutput.paused`` True, until ``resume(reason, at_wall_s)`` (contract K08). The boundaries
    are on the sample clock, the ``wall_s`` given to ``update`` (the capture wall time in live mode,
    the channel origin + PTS in video-clock mode), so a frame captured during a move is paused also
    when it is processed after the call that ended the move, and video-clock reruns pause the same
    samples; ``at_wall_s=None`` means from the next sample processed. A
    reason holds over intervals [start, end): a sample is paused iff its ``wall_s`` lies in one; the
    states are cleared once, at the first sample at or past a start, also when the interval lies
    between two samples (the view may have moved in between). A boundary older than the last
    processed sample acts from the next sample.

Time and determinism: everything derives from ``t_s`` (PTS seconds), ``wall_s`` (schedules and pause
boundaries only) and the inputs; there is no randomness and every collection is processed in a fixed order (rules in
configuration order, subjects zone first and then by track id), so video-clock reruns give
identical outputs. A ``t_s`` that goes backwards (a new stream timeline) clears all state.

Threading: ``update`` belongs to one thread (the emit thread). ``pause``, ``resume``, ``paused``
and ``stats`` may be called from any thread.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any

import numpy as np

from ..common.event_types import Candidate, RuleOutput, RuleState, RuleType, Trigger
from ..common.types import ProductClass
from ..track.dedup import dedup_mask, group_table
from . import geometry
from .config import ChannelRulesConfig, HeadingConfig, RuleConfig, ruleset_id

if TYPE_CHECKING:
    from ..common.types import Detections
    from ..track.channel import TrackReport

log = logging.getLogger(__name__)

TIME_EPS_S = 1e-6
MAX_COORD_PX = 1.0e5  # detection boxes beyond this (or not finite) are malformed, as in the tracker
_BORDER_EPS = 1e-9    # anchors on the right or bottom frame border move inside by this fraction
_NC = len(ProductClass)
_FAR = -1.0e7  # a box here lies outside every zone and far from every line
_FAR_BOX = (_FAR, _FAR, _FAR + 1.0, _FAR + 1.0)
_EMPTY: tuple = ()


def _heading_ok(h: HeadingConfig, direction: tuple[float, float] | None, box_h: float) -> bool:
    if direction is None:
        return False
    vx, vy = direction
    speed = math.hypot(vx, vy)
    if not speed > 0.0 or speed < h.min_speed * box_h:
        return False
    diff = abs((math.degrees(math.atan2(vy, vx)) - h.deg + 180.0) % 360.0 - 180.0)
    return diff <= h.tol_deg + 1e-9


# ---------------------------------------------------------------------------------------------
# per-frame-size geometry and per-sample observations

class _Geometry:
    """Zones and lines in pixels for one frame size. ``cross`` holds the bottom-centre zones (closed)
    followed by the lines (open), so one pass tests every track step against both."""

    def __init__(self, cfg: ChannelRulesConfig, w: int, h: int) -> None:
        self.w, self.h = w, h
        zones, lines = cfg.zones, cfg.lines
        self.n_zones = len(zones)
        self.n_lines = len(lines)
        self.pt_idx = [k for k, z in enumerate(zones) if z.anchor == "bottom_center"]
        self.ov_idx = [k for k, z in enumerate(zones) if z.anchor == "overlap"]
        self.n_pt = len(self.pt_idx)
        self.pt_all = bool(zones) and self.n_pt == len(zones)
        pt_shapes = [geometry.scale_shape(zones[k].polygon, w, h) for k in self.pt_idx]
        line_shapes = [geometry.scale_shape(ln.points, w, h) for ln in lines]
        self.pt = geometry.EdgeSet(pt_shapes, closed=True) if pt_shapes else None
        self.ov = (geometry.EdgeSet([geometry.scale_shape(zones[k].polygon, w, h) for k in self.ov_idx], closed=True)
                   if self.ov_idx else None)
        self.ov_ratio = np.array([zones[k].overlap_ratio for k in self.ov_idx], np.float64)
        self.cross = (geometry.EdgeSet(pt_shapes + line_shapes, closed=[True] * len(pt_shapes) + [False] * len(lines))
                      if pt_shapes or line_shapes else None)
        # Per line, the length band (band x length)^2 and the floor in box heights (band_min_h): the
        # band of a track sample with box height h is max(band x length, band_min_h x h) (P2D-05).
        self.band2 = ((np.array([ln.band for ln in lines], np.float64) * self.cross.lengths[self.n_pt:]) ** 2
                      if lines else None)
        self.band_min_h = np.array([ln.band_min_h for ln in lines], np.float64) if lines else None
        self.floor = bool(lines) and bool(np.any(self.band_min_h > 0.0))
        # Per line, its segments (ax, ay, ex, ey, 1 / length^2), band^2 and floor as Python floats, for
        # the test of single points (``outside_band``) without the cost of an array call.
        self.line_segs: list[list[tuple[float, ...]]] = []
        self.line_band2: list[float] = []
        self.line_min_h: list[float] = []
        if lines:
            c = self.cross
            for ln_idx in range(self.n_lines):
                cols, _ = c.shape_slice(self.n_pt + ln_idx, self.n_pt + ln_idx + 1)
                self.line_segs.append(list(zip(c.ax[cols].tolist(), c.ay[cols].tolist(), c.ex[cols].tolist(),
                                               c.ey[cols].tolist(), c.inv_len2[cols].tolist())))
            self.line_band2 = self.band2.tolist()
            self.line_min_h = self.band_min_h.tolist()
        # Largest anchor coordinates for the containment test (see ``inside``) and the step tests
        # (``border``). Only zones and lines that reach the right or bottom border need them; for every
        # other shape the result is the same either way.
        self.x_in = w * (1.0 - _BORDER_EPS)
        self.y_in = h * (1.0 - _BORDER_EPS)
        edge = 1.0 - geometry.NORM_EPS
        self.clamp = any(max(v for p in zones[k].polygon for v in p) >= edge for k in self.pt_idx)
        self.clamp_steps = self.clamp or any(max(v for p in ln.points for v in p) >= edge for ln in lines)

    def outside_band(self, line: int, x: float, y: float, h: float) -> bool:
        """The point, the anchor of a track box ``h`` pixels high, lies outside the hysteresis band of
        ``line`` (half-width max(band x length, band_min_h x h)): the same arithmetic as
        ``EdgeSet.distances2`` (squared distance to the nearest segment) and ``settled_band2`` for
        one point."""
        best = math.inf
        for ax, ay, ex, ey, il in self.line_segs[line]:
            dxa = x - ax
            dya = y - ay
            u = (dxa * ex + dya * ey) * il
            u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
            dx = dxa - u * ex
            dy = dya - u * ey
            d = dx * dx + dy * dy
            if d < best:
                best = d
        band2 = self.line_band2[line]
        k = self.line_min_h[line]
        if k > 0.0 and h > 0.0:  # False for a NaN height: no floor, as in ``settled_band2``
            f = k * h
            if f * f > band2:
                band2 = f * f
        return best > band2

    def settled_band2(self, heights: np.ndarray) -> np.ndarray:
        """(M, L) squared band half-width per track (box ``heights``, source pixels) and line."""
        h = np.where(heights > 0.0, heights, 0.0)  # NaN or negative: no floor
        f = h[:, None] * self.band_min_h[None, :]
        return np.maximum(self.band2[None, :], f * f)

    def border(self, ax: np.ndarray, ay: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Anchors on or beyond the right or bottom border moved just inside the frame, for the step
        tests against zone boundaries and lines (as ``inside`` does for containment). A line drawn
        down to the border ends on the row y = H where the anchors of people cut off by the frame
        lie: a step along that row would cross it in one direction only (a zero orientation counts
        as one side), and a step below it (a filtered box overshooting the frame) in neither.
        Without a shape at the border nothing changes, and the anchors are returned as they are."""
        if not self.clamp_steps:
            return ax, ay
        return np.minimum(ax, self.x_in), np.minimum(ay, self.y_in)

    def inside(self, ax: np.ndarray, ay: np.ndarray, b: np.ndarray) -> np.ndarray:
        """(Z, K) bool: the anchor of each box is in each zone (bottom centre or overlap ratio).

        The crossing-number test leaves a polygon's right and bottom edges out (half-open edges).
        Detections are clipped to the frame, so a person whose box reaches the bottom of the frame
        has its anchor exactly on the frame's bottom border, and a zone drawn down to that border
        would never hold them. Anchors on or beyond the right or bottom border are therefore moved
        just inside the frame first (far-away sentinel boxes stay far away)."""
        px, py = ax, ay
        if self.clamp:
            px = np.minimum(ax, self.x_in)
            py = np.minimum(ay, self.y_in)
        if self.pt_all:
            return self.pt.contains(px, py).T
        out = np.zeros((self.n_zones, ax.shape[0]), bool)
        if self.pt is not None:
            out[self.pt_idx] = self.pt.contains(px, py).T
        if self.ov is not None:
            area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            valid = area > 0.0
            ratio = self.ov.overlap_areas(b) / np.where(valid, area, 1.0)[:, None]
            out[self.ov_idx] = ((ratio >= self.ov_ratio - 1e-9) & valid[:, None]).T
        return out


class _Gates:
    """Class, size and score gates of a list of zones or lines."""

    __slots__ = ("cls", "size", "score")

    def __init__(self, shapes) -> None:
        # Column c + 1 is class id c; the first and the last column (always False) take every id
        # outside the product classes through ``np.take(..., mode="clip")``.
        self.cls = np.zeros((len(shapes), _NC + 2), bool)
        for k, s in enumerate(shapes):
            for name in s.classes:
                self.cls[k, int(ProductClass.from_name(name)) + 1] = True
        size = np.array([[s.min_height, s.max_height] for s in shapes], np.float64).reshape(-1, 2)
        # max_height 1 (the default and the largest value allowed) is no upper bound: track boxes are
        # the tracker's filtered boxes, not clipped to the frame, and may be taller than it. Per row,
        # so a zone keeping the default is not narrowed by another zone's gate.
        size[:, 1] = np.where(size[:, 1] >= 1.0, np.inf, size[:, 1])
        self.size = None if (not size.size or (np.all(size[:, 0] <= 0.0) and np.all(np.isinf(size[:, 1])))) else size
        score = np.array([s.min_score for s in shapes], np.float64)
        self.score = None if (not score.size or np.all(score <= 0.0)) else score

    def __call__(self, b: np.ndarray, cls: np.ndarray, frame_h: int) -> np.ndarray:
        """(S, K) bool by class and box height (the score gate is applied by the caller to detections)."""
        ok = np.take(self.cls, cls + 1, axis=1, mode="clip")
        if self.size is not None:
            hf = (b[:, 3] - b[:, 1]) / float(frame_h)
            ok &= (hf >= self.size[:, 0:1]) & (hf <= self.size[:, 1:2])
        return ok


def _maybe_duplicates(boxes: list, groups: list, thr: float) -> bool:
    """Cheap necessary condition for a same-group pair with IoU >= thr: such a pair has
    |x1a - x1b| <= (1 - thr) * max(wa, wb) and |y2a - y2b| <= (1 - thr) * max(ha, hb). Boxes are
    scanned in x1 order, so only neighbours within that x1 window are compared."""
    slack = 1.0 - thr + 1e-9
    n = len(boxes)
    order = sorted(range(n), key=lambda k: boxes[k][0])
    lim = slack * max(bx[2] - bx[0] for bx in boxes)
    for ia in range(n - 1):
        a = boxes[order[ia]]
        ga = groups[order[ia]]
        wa, ha = a[2] - a[0], a[3] - a[1]
        for ic in range(ia + 1, n):
            c = boxes[order[ic]]
            if c[0] - a[0] > lim:
                break
            if (groups[order[ic]] == ga and c[0] - a[0] <= slack * max(wa, c[2] - c[0])
                    and abs(c[3] - a[3]) <= slack * max(ha, c[3] - c[1])):
                return True
    return False


class _Sample:
    """What the rules of one observed sample read (built once per sample, shared by all rules)."""

    __slots__ = ("t", "seq", "pts", "det_boxes", "det_cls", "det_tids", "zone_det", "has_dets", "has_tracks", "trk",
                 "trk_ids", "trk_pos", "trk_obs", "trk_box", "trk_cls", "trk_step_t0", "trk_x", "trk_y", "zone_rel",
                 "zone_gate", "zone_back", "line_rel", "line_net", "line_settled", "line_prev", "dead")

    def __init__(self, t: float, seq: int = 0, pts: int | None = None) -> None:
        self.t = t
        self.seq = seq                                 # the sample's sequence number and PTS (evidence of
        self.pts = pts                                 # observations: Candidate.evidence_seq/evidence_pts)
        self.det_boxes = None                          # (N, 4) float64 array of the sample's detections
        self.det_cls = None                            # (N,) int64 array
        self.det_tids: list | None = None
        self.zone_det: dict[int, list[int]] = {}       # zone -> indices of (deduplicated) detections in it
        self.has_dets = False                          # the sample came with detections (None: no observation)
        self.has_tracks = False
        self.trk_ids: list[int] = []
        self.trk_pos: dict[int, int] = {}
        self.trk_obs: list[bool] = []                  # observed in this sample (confirmed), else lost
        self.trk_box: list[tuple] = []                 # current box, or the last observed one when lost
        self.trk: tuple = ()                           # the report's TrackOutput objects (direction, first_seen_s)
        self.trk_cls: list[int] = []
        self.trk_step_t0: list[float | None] = []      # time of the previous observation (observed tracks)
        self.trk_x: list[float] = []                   # anchor (bottom centre) of trk_box
        self.trk_y: list[float] = []
        self.zone_rel: dict[int, list[tuple[int, bool]]] = {}  # zone -> [(observed track, anchor inside)]
        self.zone_gate = None                          # (Z, M) bool: track passes the zone's gates
        # (zone, track) -> times of the track's unreported (tentative) observations inside the zone
        # right before this sample, newest first (tracks reported for the first time only)
        self.zone_back: dict[tuple[int, int], tuple[float, ...]] = {}
        self.line_rel: dict[int, list[tuple[int, int, bool]]] = {}  # line -> [(track, net crossings, settled)]
        self.line_net = None                           # (L, M) int: signed crossings of every track step (or None)
        self.line_settled = None                       # (L, M) bool: every track outside each line's band
        self.line_prev = None                          # (geometry, step tracks, their previous anchors x, y)
        self.dead: list[int] = []

    def prev_outside(self, line: int, i: int) -> bool:
        """The previous observation of track ``i`` (one with a step in this sample) lay outside the
        hysteresis band of ``line``, with the band floor of that observation's own box height.
        Computed on demand: a line rule needs it only when it starts to follow a track, not every
        sample."""
        geom, step, spx, spy = self.line_prev
        j = step.index(i)
        x, y = spx[j], spy[j]
        if geom.clamp_steps:
            x, y = min(x, geom.x_in), min(y, geom.y_in)
        p = self.trk[i].trajectory[-2]  # the previous observation (t, x1, y1, x2, y2), as spx/spy
        return geom.outside_band(line, x, y, p[4] - p[2])


class _Emit:
    """Candidate factory for one sample."""

    __slots__ = ("channel_id", "channel_idx", "seq", "pts", "t", "t_capture_ns", "capture_source", "ruleset_id",
                 "out")

    def __init__(self, rules: "ChannelRules", seq: int, pts: int, t: float, t_capture_ns: int,
                 capture_source: str) -> None:
        self.channel_id = rules.channel_id
        self.channel_idx = rules.channel_idx
        self.ruleset_id = rules.ruleset_id
        self.seq, self.pts, self.t = seq, pts, t
        self.t_capture_ns, self.capture_source = t_capture_ns, capture_source
        self.out: list[Candidate] = []

    def __call__(self, rule: "_Rule", trigger: Trigger, subject: str, onset: float, track_ids: tuple[int, ...],
                 boxes: tuple, classes: tuple[int, ...], count: int, dwell: float | None = None,
                 direction: str | None = None, evidence: "_Stay | None" = None) -> None:
        """``evidence``: the stay whose last observation the boxes come from, when the subject is not
        observed in this sample (a lost track); None: the boxes were seen in this sample."""
        cfg = rule.cfg
        ev_t = ev_pts = ev_seq = None
        if evidence is not None:
            ev_t, ev_pts, ev_seq = evidence.last_t, evidence.last_pts, evidence.last_seq
        self.out.append(Candidate(
            channel_id=self.channel_id, channel_idx=self.channel_idx, seq=self.seq, pts=self.pts, t_s=self.t,
            rule_id=cfg.id, rule_type=cfg.type, zone_id=rule.ref_id, trigger=trigger, subject=subject,
            onset_s=onset, severity=cfg.severity, ruleset_id=self.ruleset_id, track_ids=track_ids, boxes=boxes,
            classes=classes, count=count, dwell_s=dwell, direction=direction, t_capture_ns=self.t_capture_ns,
            capture_source=self.capture_source, evidence_t_s=ev_t, evidence_pts=ev_pts, evidence_seq=ev_seq))
        rule.fired += 1


# ---------------------------------------------------------------------------------------------
# rules

class _Rule:
    __slots__ = ("cfg", "ref", "ref_id", "schedule", "armed", "armed_since", "state", "fired", "needs_dets",
                 "needs_tracks", "heading")

    def __init__(self, cfg: RuleConfig, ref: int, ref_id: str) -> None:
        self.cfg = cfg
        self.ref = ref              # zone or line index
        self.ref_id = ref_id
        self.schedule = cfg.schedule
        self.armed = True
        self.armed_since: float | None = None   # first observed armed sample (None: set at the next one)
        self.state = RuleState(cfg.id, False, True, 0, ())
        self.fired = 0
        self.needs_dets = False
        self.needs_tracks = False
        self.heading = cfg.heading

    def clear(self) -> None:
        """Forget every subject (schedule disarm, pause, new timeline)."""
        self.armed_since = None

    def set_state(self, active: bool, count: int, track_ids: tuple[int, ...]) -> None:
        st = self.state
        if (st.active is not active or st.count != count or st.track_ids != track_ids
                or st.armed is not self.armed):
            self.state = RuleState(self.cfg.id, active, self.armed, count, track_ids)

    def idle_state(self) -> None:
        self.set_state(False, 0, _EMPTY)

    def evaluate(self, s: _Sample, emit: _Emit) -> None:
        raise NotImplementedError

    def drop(self, dead: list[int], s: _Sample) -> None:
        pass


class _Stay:
    """Zone membership of one track for one rule."""

    __slots__ = ("inside", "run_in", "run_out", "first_in_t", "entry_t", "fired", "seen_t", "x", "y", "h", "box",
                 "last_t", "last_pts", "last_seq")

    def __init__(self) -> None:
        self.inside = False
        self.run_in = 0
        self.run_out = 0
        self.first_in_t = 0.0
        self.entry_t = 0.0
        self.fired = False
        self.seen_t = -math.inf
        self.x = self.y = self.h = 0.0
        self.box: tuple = _FAR_BOX   # box at the last observation (evidence of a track intrusion
        self.last_t = -math.inf      # firing while the track is lost); last observation of the track
        self.last_pts: int | None = None  # (in or out): media time, PTS and sequence number of that
        self.last_seq: int | None = None  # sample (the evidence sample of such a firing)


class _ZoneRule(_Rule):
    """Per-track zone membership (enter_n / exit_m, pass-through steps) for intrusion and loitering."""

    __slots__ = ("enter_n", "exit_m", "stays", "pass_through")

    def __init__(self, cfg: RuleConfig, ref: int, zone) -> None:
        super().__init__(cfg, ref, zone.id)
        self.enter_n = zone.enter_n
        self.exit_m = zone.exit_m
        self.stays: dict[int, _Stay] = {}
        self.pass_through = zone.anchor == "bottom_center"

    def clear(self) -> None:
        super().clear()
        self.stays.clear()

    def on_enter(self, tid: int, st: _Stay) -> None:
        pass

    def drop(self, dead: list[int], s: _Sample) -> None:
        for tid in dead:
            self.stays.pop(tid, None)

    def update_stays(self, s: _Sample) -> None:
        """Advance the hysteresis of every observed track: in-zone samples, pass-through steps and
        out-of-zone samples of tracks that have a stay. Lost tracks keep their state."""
        t = s.t
        stays = self.stays
        ids = s.trk_ids
        since = self.armed_since - TIME_EPS_S
        enter_n = self.enter_n
        for i, inside in s.zone_rel.get(self.ref, _EMPTY):
            if not inside:
                t0 = s.trk_step_t0[i]
                if not self.pass_through or t0 is None or t0 < since:
                    continue  # a step that began before the rule was armed does not count
            tid = ids[i]
            st = stays.get(tid)
            if st is None:
                st = stays[tid] = _Stay()
            box = s.trk_box[i]
            st.seen_t = st.last_t = t
            st.last_pts, st.last_seq = s.pts, s.seq
            st.x, st.y, st.h, st.box = s.trk_x[i], s.trk_y[i], box[3] - box[1], box
            if inside:
                if st.inside:
                    st.run_out = 0
                    continue
                if st.run_in == 0:
                    st.first_in_t = t
                    back = s.zone_back.get((self.ref, i)) if s.zone_back else None
                    if back:
                        # Reported for the first time: the stay began at its earliest tentative
                        # observation in the zone (newest first, without a break), not before arming.
                        for tt in back:
                            if tt < since:
                                break
                            st.first_in_t = tt
                st.run_in += 1
                if st.run_in >= enter_n:
                    st.inside, st.entry_t, st.run_out, st.fired = True, st.first_in_t, 0, False
                    self.on_enter(tid, st)
            elif st.inside:
                st.run_out = 0  # passed through the zone again while still inside
            else:
                # Neither end point inside but the step crossed the zone: entered between two samples.
                st.inside, st.entry_t, st.run_in, st.run_out, st.fired = True, t, 0, 0, False
                self.on_enter(tid, st)
        if not stays:
            return
        pos = s.trk_pos
        obs = s.trk_obs
        ended = None
        for tid, st in stays.items():
            if st.seen_t == t:
                continue
            i = pos.get(tid)
            if i is None or not obs[i]:
                continue  # dead (dropped separately) or lost: no observation, no change
            box = s.trk_box[i]
            st.last_t, st.last_pts, st.last_seq = t, s.pts, s.seq
            st.x, st.y, st.h, st.box = s.trk_x[i], s.trk_y[i], box[3] - box[1], box
            if st.inside:
                st.run_out += 1
                if st.run_out < self.exit_m:
                    continue
            if ended is None:
                ended = []
            ended.append(tid)
        if ended:
            for tid in ended:
                del stays[tid]

    def inside_stays(self) -> list[tuple[int, _Stay]]:
        return sorted((tid, st) for tid, st in self.stays.items() if st.inside)


class _Intrusion(_ZoneRule):
    __slots__ = ("id_free", "by_track", "window", "window_hits", "last_obs_t", "episode", "no_hit_run", "min_hits",
                 "max_gap")

    def __init__(self, cfg: RuleConfig, ref: int, zone) -> None:
        super().__init__(cfg, ref, zone)
        self.id_free = cfg.trigger in ("id_free", "both")
        self.by_track = cfg.trigger in ("track", "both")
        self.needs_dets = self.id_free
        self.needs_tracks = self.by_track
        self.window: deque[tuple[float, bool]] = deque(maxlen=cfg.window)
        self.window_hits = 0         # hit samples in ``window``
        self.last_obs_t: float | None = None
        self.episode = False
        self.no_hit_run = 0
        self.min_hits = cfg.min_hits
        self.max_gap = cfg.max_gap_s

    def clear(self) -> None:
        super().clear()
        self.window.clear()
        self.window_hits = 0
        self.last_obs_t = None
        self.episode = False
        self.no_hit_run = 0

    def _id_free(self, s: _Sample, emit: _Emit) -> int:
        """Advance the ID-free trigger by one observed sample; returns the hit count."""
        t = s.t
        hits = s.zone_det.get(self.ref, _EMPTY)
        if self.last_obs_t is not None and t - self.last_obs_t > self.max_gap + TIME_EPS_S:
            self.window.clear()  # the window never spans a gap
            self.window_hits = 0
            self.episode = False
            self.no_hit_run = 0
        self.last_obs_t = t
        window = self.window
        if not hits:
            self.no_hit_run += 1
            if self.episode and self.no_hit_run >= self.exit_m:
                self.episode = False  # re-armed: the next firing needs fresh hits
                window.clear()
                self.window_hits = 0
            elif self.window_hits:
                if len(window) == window.maxlen and window[0][1]:
                    self.window_hits -= 1
                window.append((t, False))
            # a window without hits only ever holds no-hit samples: nothing to record
            return 0
        self.no_hit_run = 0
        if len(window) == window.maxlen and window[0][1]:
            self.window_hits -= 1
        window.append((t, True))
        self.window_hits += 1
        if not self.episode and self.window_hits >= self.min_hits:
            boxes, cls, tids = s.det_boxes, s.det_cls, s.det_tids
            ids = tuple(sorted({tids[j] for j in hits if tids[j] is not None})) if tids is not None else _EMPTY
            onset = next(tt for tt, h in window if h)
            emit(self, Trigger.ID_FREE, "zone", onset, ids, tuple(tuple(boxes[j].tolist()) for j in hits),
                 tuple(int(cls[j]) for j in hits), len(hits))
            self.episode = True
        return len(hits)

    def evaluate(self, s: _Sample, emit: _Emit) -> None:
        count = 0
        active = False
        ids: tuple[int, ...] = _EMPTY
        if self.id_free:
            active = self.episode
            if s.has_dets:  # detections None: no observation for the ID-free trigger, its state stays
                count = self._id_free(s, emit)
                active = self.episode
                if count and s.det_tids is not None:
                    tids = s.det_tids
                    ids = tuple(sorted({tids[j] for j in s.zone_det[self.ref] if tids[j] is not None}))
        if self.by_track and (self.stays or self.ref in s.zone_rel):
            if s.has_tracks:
                self.update_stays(s)
            inside = self.inside_stays()
            if inside:
                if s.has_tracks:
                    n = len(inside)
                    for tid, st in inside:
                        if st.fired:
                            continue
                        i = s.trk_pos[tid]
                        observed = s.trk_obs[i]
                        box = s.trk_box[i] if observed else st.box  # lost: where it was last observed
                        if self.heading is not None and not _heading_ok(self.heading, s.trk[i].direction,
                                                                        box[3] - box[1]):
                            continue
                        st.fired = True
                        emit(self, Trigger.TRACK, f"track:{tid}", st.entry_t, (tid,), (box,), (s.trk_cls[i],), n,
                             evidence=None if observed else st)
                if self.heading is not None:
                    inside = [(tid, st) for tid, st in inside if st.fired]  # only subjects that met the heading
            if inside:
                active = True
                count = max(count, len(inside))
                ids = tuple(sorted(set(ids).union(tid for tid, _ in inside)))
        self.set_state(active, count, ids)


class _Ghost:
    """An ended track that was inside the zone (stitching)."""

    __slots__ = ("entry_t", "fired", "x", "y", "r", "t_last", "t_end")

    def __init__(self, entry_t: float, fired: bool, x: float, y: float, r: float, t_last: float, t_end: float) -> None:
        self.entry_t, self.fired, self.x, self.y, self.r = entry_t, fired, x, y, r
        self.t_last, self.t_end = t_last, t_end


class _Loitering(_ZoneRule):
    __slots__ = ("dwell", "occupancy", "occ_gap", "occ_start", "occ_last_hit", "occ_fired", "stitch",
                 "stitch_gap", "ghosts", "inherit")

    def __init__(self, cfg: RuleConfig, ref: int, zone) -> None:
        super().__init__(cfg, ref, zone)
        self.needs_tracks = True
        self.needs_dets = cfg.occupancy
        self.dwell = cfg.dwell_s
        self.occupancy = cfg.occupancy
        self.occ_gap = cfg.occupancy_gap_s
        self.occ_start: float | None = None   # first hit of the current occupancy (None: zone empty)
        self.occ_last_hit = -math.inf
        self.occ_fired = False
        self.stitch = cfg.stitch
        self.stitch_gap = cfg.stitch_gap_s
        self.ghosts: list[_Ghost] = []
        self.inherit: dict[int, tuple[float, bool]] = {}

    def clear(self) -> None:
        super().clear()
        self.occ_start = None
        self.occ_last_hit = -math.inf
        self.occ_fired = False
        self.ghosts.clear()
        self.inherit.clear()

    def on_enter(self, tid: int, st: _Stay) -> None:
        got = self.inherit.pop(tid, None)
        if got is not None:
            st.entry_t = min(st.entry_t, got[0])
            st.fired = st.fired or got[1]

    def drop(self, dead: list[int], s: _Sample) -> None:
        for tid in dead:
            self.inherit.pop(tid, None)
            st = self.stays.pop(tid, None)
            if self.stitch and st is not None and st.inside and st.h > 0.0:
                self.ghosts.append(_Ghost(st.entry_t, st.fired, st.x, st.y, self.cfg.stitch_radius * st.h,
                                          st.last_t, s.t))

    def _stitch(self, s: _Sample) -> None:
        t = s.t
        gap = self.stitch_gap + TIME_EPS_S
        ghosts = [g for g in self.ghosts if t - g.t_end <= gap]
        if not ghosts or not s.trk_ids:
            self.ghosts = ghosts
            return
        gate = s.zone_gate[self.ref].tolist()
        xs, ys, trk, ids = s.trk_x, s.trk_y, s.trk, s.trk_ids
        kept: list[_Ghost] = []
        for g in ghosts:
            r2 = g.r * g.r
            near = [i for i in range(len(ids))
                    if gate[i] and (xs[i] - g.x) ** 2 + (ys[i] - g.y) ** 2 <= r2]
            if len(near) == 1:
                i = near[0]
                tid = ids[i]
                if g.t_last + TIME_EPS_S < trk[i].first_seen_s <= g.t_end + gap and tid not in self.inherit:
                    st = self.stays.get(tid)
                    if st is not None and st.inside:
                        st.entry_t = min(st.entry_t, g.entry_t)
                        st.fired = st.fired or g.fired
                    else:
                        self.inherit[tid] = (g.entry_t, g.fired)
                    continue  # the ghost is used up
            kept.append(g)
        self.ghosts = kept

    def evaluate(self, s: _Sample, emit: _Emit) -> None:
        t = s.t
        dwell_t = self.dwell - TIME_EPS_S
        occ_active = False
        if self.occupancy and s.has_dets:  # detections None: no observation; the timer neither advances nor fires
            hits = s.zone_det.get(self.ref, _EMPTY)
            if hits:
                if self.occ_start is None or t - self.occ_last_hit > self.occ_gap + TIME_EPS_S:
                    self.occ_start = t
                    self.occ_fired = False
                self.occ_last_hit = t
                # Fires at a hit sample, with the occupancy measured up to this hit: a sample after the
                # zone emptied (within the gap) neither fires nor counts the gap as dwell.
                if not self.occ_fired and t - self.occ_start >= dwell_t:
                    self.occ_fired = True
                    boxes, cls, tids = s.det_boxes, s.det_cls, s.det_tids
                    ids = tuple(sorted({tids[j] for j in hits if tids[j] is not None})) if tids else _EMPTY
                    emit(self, Trigger.OCCUPANCY, "occupancy", self.occ_start, ids,
                         tuple(tuple(boxes[j].tolist()) for j in hits), tuple(int(cls[j]) for j in hits), len(hits),
                         dwell=t - self.occ_start)
            elif self.occ_start is not None and t - self.occ_last_hit > self.occ_gap + TIME_EPS_S:
                self.occ_start = None
                self.occ_fired = False
        if self.occupancy:
            occ_active = self.occ_fired and self.occ_start is not None  # through a gap only once it has fired
        if not (self.stays or self.ghosts or self.ref in s.zone_rel):
            self.set_state(occ_active, 1 if occ_active else 0, _EMPTY)
            return
        if s.has_tracks:
            if self.stitch and self.ghosts:
                self._stitch(s)
            self.update_stays(s)
        inside = self.inside_stays()
        loiter: list[int] = []
        heading = self.heading
        in_zone: set[int] | None = None  # tracks observed in this sample with the anchor in the zone
        for tid, st in inside:
            if not st.fired and s.has_tracks and t - st.entry_t >= dwell_t:
                # Fires only at an observed in-zone sample (P2D-01): a lost track, or one that exit_m
                # still keeps inside while its anchor is outside, waits; the dwell is measured here
                # and the evidence is this sample.
                i = s.trk_pos[tid]
                if s.trk_obs[i]:
                    if in_zone is None:
                        in_zone = {k for k, v in s.zone_rel.get(self.ref, _EMPTY) if v}
                    box = s.trk_box[i]
                    if i in in_zone and (heading is None or _heading_ok(heading, s.trk[i].direction,
                                                                        box[3] - box[1])):
                        st.fired = True
                        emit(self, Trigger.TRACK, f"track:{tid}", st.entry_t, (tid,), (box,), (s.trk_cls[i],),
                             len(inside), dwell=t - st.entry_t)
            if st.fired:  # the state lists only the stays the rule has fired for (P2D-01)
                loiter.append(tid)
        count = len(loiter) if loiter else (1 if occ_active else 0)
        self.set_state(bool(loiter) or occ_active, count, tuple(loiter))


class _Cross:
    """A track near a line: between leaving one side's settled area and settling again."""

    __slots__ = ("settled_t", "net", "cross_t")

    def __init__(self, settled_t: float | None) -> None:
        self.settled_t = settled_t   # last observation outside the band (None: none known while armed)
        self.net = 0                 # signed crossings since then (A -> B positive)
        self.cross_t: float | None = None


class _LineCrossing(_Rule):
    __slots__ = ("pending", "want")

    def __init__(self, cfg: RuleConfig, ref: int, line) -> None:
        super().__init__(cfg, ref, line.id)
        self.needs_tracks = True
        self.pending: dict[int, _Cross] = {}
        self.want = {"any": 0, "a_to_b": 1, "b_to_a": -1}[cfg.direction]

    def clear(self) -> None:
        super().clear()
        self.pending.clear()

    def drop(self, dead: list[int], s: _Sample) -> None:
        for tid in dead:
            self.pending.pop(tid, None)

    def _settle(self, s: _Sample, i: int, tid: int, st: _Cross, emit: _Emit, crossed: list[int]) -> None:
        del self.pending[tid]
        if st.net == 0 or st.settled_t is None:
            return  # back on the side it came from, or never settled before while armed
        sign = 1 if st.net > 0 else -1
        if self.want and self.want != sign:
            return
        box = s.trk_box[i]
        if self.heading is not None and not _heading_ok(self.heading, s.trk[i].direction, box[3] - box[1]):
            return
        emit(self, Trigger.TRACK, f"track:{tid}", st.cross_t, (tid,), (box,), (s.trk_cls[i],), 1,
             direction="a_to_b" if sign > 0 else "b_to_a")
        crossed.append(tid)

    def _advance(self, s: _Sample, i: int, tid: int, net: int, settled: bool, since: float, emit: _Emit,
                 crossed: list[int]) -> None:
        """One observed sample of a track near the line: add the crossings of its step, settle it
        when it is outside the band."""
        t0 = s.trk_step_t0[i]
        step_ok = t0 is not None and t0 >= since
        st = self.pending.get(tid)
        if st is None:
            # Not pending: new to the rule near the line. Its previous observation counts as settled
            # only if it lay outside the band: a track that was in the band while it failed the gates,
            # or whose first (tentative) detection was there, has to settle first.
            st = self.pending[tid] = _Cross(t0 if step_ok and s.prev_outside(self.ref, i) else None)
        if net and step_ok:
            if st.cross_t is None:
                st.cross_t = s.t
            st.net += net
        if settled:
            self._settle(s, i, tid, st, emit, crossed)

    def evaluate(self, s: _Sample, emit: _Emit) -> None:
        if not self.pending and self.ref not in s.line_rel:
            if self.state.active:
                self.set_state(False, 0, _EMPTY)
            return
        crossed: list[int] = []
        if s.has_tracks:
            since = self.armed_since - TIME_EPS_S
            ids = s.trk_ids
            seen: set[int] = set()
            for i, net, settled in s.line_rel.get(self.ref, _EMPTY):
                seen.add(ids[i])
                self._advance(s, i, ids[i], net, settled, since, emit, crossed)
            if self.pending:
                pos, obs, ref = s.trk_pos, s.trk_obs, self.ref
                for tid in [k for k in self.pending if k not in seen]:
                    i = pos.get(tid)
                    if i is None or not obs[i]:
                        continue  # lost: wait for the next observation
                    # Observed but not listed for this line: outside the band without a crossing, or
                    # no longer passing the line's gates. A pending track is followed until it
                    # settles either way, so a gate flicker near the line neither counts a crossing
                    # while the track is still inside the band nor loses the crossings of its steps.
                    net = int(s.line_net[ref, i]) if s.line_net is not None else 0
                    self._advance(s, i, tid, net, bool(s.line_settled[ref, i]), since, emit, crossed)
            crossed.sort()
        self.set_state(bool(crossed), len(crossed), tuple(crossed))


# ---------------------------------------------------------------------------------------------
# channel engine

_MAX_PAUSE_SPANS = 256  # pause intervals kept per channel; beyond, the two oldest closed ones are merged


class _PauseSpan:
    """One pause interval [start, end) of one reason on the sample clock (``update``'s wall_s).
    -inf stands for "from the next sample processed" (``at_wall_s=None``); end is +inf while the
    reason is not resumed. ``applied``: a sample at or past the start was processed (state cleared)."""

    __slots__ = ("reason", "start", "end", "applied")

    def __init__(self, reason: str, start: float) -> None:
        self.reason = reason
        self.start = start
        self.end = math.inf
        self.applied = False


def _boundary(at_wall_s: float | None) -> float:
    """A pause boundary on the sample clock. None (or NaN) is -inf: every sample processed from now
    on is at or past it, i.e. from the next sample processed."""
    if at_wall_s is None:
        return -math.inf
    v = float(at_wall_s)
    return -math.inf if math.isnan(v) else v


class ChannelRules:
    """The rules of one channel (see the module docstring)."""

    def __init__(self, channel_id: str, channel_idx: int, cfg: ChannelRulesConfig) -> None:
        self.channel_id = channel_id
        self.channel_idx = channel_idx
        self.cfg = cfg
        self.ruleset_id = ruleset_id(cfg)
        zones = {z.id: k for k, z in enumerate(cfg.zones)}
        lines = {ln.id: k for k, ln in enumerate(cfg.lines)}
        self._rules: list[_Rule] = []
        for rc in cfg.enabled_rules:
            if rc.type is RuleType.INTRUSION:
                self._rules.append(_Intrusion(rc, zones[rc.zone], cfg.zones[zones[rc.zone]]))
            elif rc.type is RuleType.LOITERING:
                self._rules.append(_Loitering(rc, zones[rc.zone], cfg.zones[zones[rc.zone]]))
            else:
                self._rules.append(_LineCrossing(rc, lines[rc.line], cfg.lines[lines[rc.line]]))
        self._schedules = {s.id: s.compile() for s in cfg.schedules}
        missing = {r.schedule for r in self._rules if r.schedule is not None} - set(self._schedules)
        if missing:
            raise ValueError(f"rules refer to schedules not in the configuration: {sorted(missing)}")
        self._zone_gates = _Gates(cfg.zones)
        self._line_gates = _Gates(cfg.lines)
        self._groups = group_table(cfg.class_groups)
        self._dedup_iou = cfg.dedup_iou
        self._geom: _Geometry | None = None
        self._states: tuple[RuleState, ...] = tuple(r.state for r in self._rules)
        self._armed = self._armed_rules()
        self._last_t: float | None = None
        self._last_obs_t: float | None = None   # time of the last observed sample the rules evaluated
        self._prev_ids: set[int] = set()
        self._pause_lock = threading.Lock()
        self._pause_spans: list[_PauseSpan] = []   # guarded by _pause_lock, in call order
        self._pause_reasons: tuple[str, ...] = ()  # reasons set and not resumed (replaced, never mutated)
        self._pause_w = -math.inf                  # sample clock of the last sample (for a non-finite wall_s)
        self._cur_capture: tuple[int, str] = (0, "recv")  # capture time and source of the current update
        self._warned: set[str] = set()
        # statistics (written by the update thread only)
        self.updates = 0
        self.observed = 0
        self.repeated = 0
        self.paused_samples = 0
        self.candidates = 0
        self.timeline_resets = 0
        self.disarms = 0
        self.cpu_ns = 0
        self.cpu_ns_max = 0

    # ------------------------------------------------------------------ pause (any thread)
    def pause(self, reason: str, at_wall_s: float | None = None) -> None:
        """Stop every rule of the channel (MUST-04 AC7: PTZ moving, preset left, tamper) until resumed.
        Every pause clears the rules' state once, also one that is resumed before the next sample.

        ``at_wall_s`` (contract K08): where the pause starts on the sample clock, the scale of
        ``update(wall_s=...)`` (capture wall time in live mode, channel origin + PTS in video-clock
        mode); samples at or past it are paused until the reason's resume boundary. None: from the
        next sample processed. A start older than the last processed sample acts from the next
        sample. Pausing a reason that is already paused keeps its interval (an earlier start that no
        sample has reached yet moves the start back)."""
        reason = str(reason) or "paused"
        start = _boundary(at_wall_s)
        with self._pause_lock:
            for sp in self._pause_spans:
                if sp.reason == reason and sp.end == math.inf:
                    if not sp.applied and start < sp.start:
                        sp.start = start
                    break
            else:
                self._pause_spans.append(_PauseSpan(reason, start))
                self._compact_spans()
            self._pause_reasons = self._open_reasons()

    def resume(self, reason: str | None = None, at_wall_s: float | None = None) -> None:
        """Lift one pause reason, or every reason with None. Subjects start fresh afterwards.

        ``at_wall_s`` (contract K08): where the pause ends on the sample clock (exclusive): samples
        before it stay paused. None: from the next sample processed. ``paused`` is False as soon as
        no reason is set, also while samples before a later end are still to come."""
        end = _boundary(at_wall_s)
        with self._pause_lock:
            closed = []
            for sp in self._pause_spans:
                if sp.end == math.inf and (reason is None or sp.reason == reason):
                    sp.end = end
                    closed.append(sp)
            if closed:
                self._compact_spans(closed)
            self._pause_reasons = self._open_reasons()

    def _open_reasons(self) -> tuple[str, ...]:
        return tuple(sp.reason for sp in self._pause_spans if sp.end == math.inf)

    def _compact_spans(self, closed: list[_PauseSpan] | None = None) -> None:
        """Bound the interval list (callers may pause and resume faster than samples arrive): drop a
        just ``closed`` interval that no sample has reached yet when an equal one is waiting already
        (the reason no longer matters once resumed), and beyond ``_MAX_PAUSE_SPANS`` merge the two
        oldest closed intervals into the one spanning both (it pauses at least every sample either
        would)."""
        spans = self._pause_spans
        if closed:
            new = {id(sp) for sp in closed if not sp.applied}
            seen = {(sp.start, sp.end) for sp in spans
                    if sp.end != math.inf and not sp.applied and id(sp) not in new}
            keep = []
            for sp in spans:
                if id(sp) in new:
                    key = (sp.start, sp.end)
                    if key in seen:
                        continue
                    seen.add(key)
                keep.append(sp)
            spans = self._pause_spans = keep
        while len(spans) > _MAX_PAUSE_SPANS:
            ended = [k for k, sp in enumerate(spans) if sp.end != math.inf]
            if len(ended) < 2:
                break  # only open intervals (one per reason) are left
            a, b = spans[ended[0]], spans[ended[1]]
            a.start, a.end, a.applied = min(a.start, b.start), max(a.end, b.end), a.applied and b.applied
            del spans[ended[1]]

    def _pause_step(self, w: float) -> tuple[bool, bool]:
        """Advance the intervals to a sample at ``w`` on the sample clock (update thread, under the
        lock): (paused, clear). An interval is applied at the first sample at or past its start
        (clear the state, once) and dropped at the first sample at or past its end."""
        paused = clear = False
        keep: list[_PauseSpan] = []
        for sp in self._pause_spans:
            if not sp.applied:
                if w < sp.start:
                    keep.append(sp)
                    continue
                sp.applied = True
                clear = True
            if w < sp.end:
                paused = True
                keep.append(sp)
        self._pause_spans = keep
        return paused, clear

    @property
    def paused(self) -> bool:
        """A pause reason is set and not resumed (status, Prometheus); ``RuleOutput.paused`` tells
        whether a given sample was paused."""
        return bool(self._pause_reasons)

    @property
    def pause_reasons(self) -> tuple[str, ...]:
        return self._pause_reasons

    def stats(self) -> dict[str, Any]:
        """Counters for status.json (read without locking; values may be one update old)."""
        rules = list(self._rules)
        return {
            "ruleset_id": self.ruleset_id, "rules": len(rules), "updates": self.updates,
            "observed": self.observed, "repeated": self.repeated, "paused": self.paused,
            "pause_reasons": list(self._pause_reasons),
            "paused_samples": self.paused_samples, "candidates": self.candidates,
            "by_rule": {r.cfg.id: r.fired for r in rules},
            "disarmed": sorted(r.cfg.id for r in rules if not r.armed),
            "timeline_resets": self.timeline_resets, "disarms": self.disarms,
            "cpu_ms_total": round(self.cpu_ns / 1e6, 3), "cpu_ms_max": round(self.cpu_ns_max / 1e6, 3),
        }

    # ------------------------------------------------------------------ update (emit thread)
    def update(self, *, seq: int, pts: int, t_s: float, wall_s: float, src_w: int, src_h: int,
               detections: "Detections | None", tracks: "TrackReport | None", observed: bool,
               t_capture_ns: int = 0, capture_source: str = "recv") -> RuleOutput:
        """Evaluate one sample (see the module docstring). ``detections`` and ``tracks`` are the
        ``ok`` result's detections and the tracker's report for them (``tracks.det_track_ids`` must
        be aligned with ``detections``; otherwise ID-free candidates carry no track ids)."""
        c0 = time.thread_time_ns()
        try:
            return self._update(seq, pts, float(t_s), wall_s, src_w, src_h, detections, tracks, bool(observed),
                                t_capture_ns, capture_source)
        finally:
            dt = time.thread_time_ns() - c0
            self.cpu_ns += dt
            if dt > self.cpu_ns_max:
                self.cpu_ns_max = dt

    def _warn_once(self, key: str, msg: str, *args: object) -> None:
        if key not in self._warned:
            self._warned.add(key)
            log.warning("channel %s: " + msg, self.channel_id, *args)

    def _clear_all(self) -> None:
        for r in self._rules:
            r.clear()
            r.idle_state()
        self._prev_ids = set()
        self._last_obs_t = None

    def _update(self, seq, pts, t, wall_s, src_w, src_h, detections, tracks, observed, t_capture_ns,
                capture_source) -> RuleOutput:
        self.updates += 1
        self._cur_capture = (t_capture_ns, capture_source)
        rules = self._rules
        try:
            w = float(wall_s)  # the sample clock of the pause boundaries
        except (TypeError, ValueError):
            w = math.nan
        if math.isfinite(w):
            self._pause_w = w
        else:
            w = self._pause_w  # no usable clock: as the previous sample
        with self._pause_lock:
            paused, clear = self._pause_step(w) if self._pause_spans else (False, False)
        if clear:
            # A pause began at or before this sample (also one that ended before it, between two
            # samples): what the rules knew is invalid (after a PTZ move a step from the old view
            # to the new one is not a movement).
            self._clear_all()
        if paused:
            self.paused_samples += 1
            if math.isfinite(t):
                self._last_t = t
            self._arm(wall_s)
            return self._output(seq, t, wall_s, observed, True, _EMPTY)
        if not math.isfinite(t):
            self._warn_once("t", "non-finite sample time; the rules skip such samples")
            return self._output(seq, t, wall_s, observed, False, _EMPTY)
        if self._last_t is not None and t < self._last_t - TIME_EPS_S:
            self.timeline_resets += 1
            self._clear_all()
        self._last_t = t
        self._arm(wall_s)
        if not observed or not rules:
            return self._output(seq, t, wall_s, observed, False, _EMPTY)
        if self._last_obs_t is not None and t <= self._last_obs_t + TIME_EPS_S:
            # The instant of the previous observed sample again (a repeated PTS): no new observation.
            # The tracker treats it the same way (no new hit, no new trajectory point); counting it
            # would advance windows and hysteresis twice and count the last step's crossing again.
            self.repeated += 1
            return self._output(seq, t, wall_s, observed, False, _EMPTY)
        try:
            src_w, src_h = int(src_w), int(src_h)
        except (TypeError, ValueError, OverflowError):
            src_w = src_h = 0
        if src_w <= 0 or src_h <= 0:
            self._warn_once("size", "frame size unusable; the rules skip such samples")
            return self._output(seq, t, wall_s, observed, False, _EMPTY)
        self._last_obs_t = t
        self.observed += 1
        armed, want_dets, want_zone_tracks, want_lines = self._armed
        want_tracks = want_zone_tracks or want_lines
        if not armed:
            return self._output(seq, t, wall_s, observed, False, _EMPTY)
        geom = self._geom
        if geom is None or geom.w != src_w or geom.h != src_h:
            geom = self._geom = _Geometry(self.cfg, src_w, src_h)
        s = _Sample(t, seq, pts)
        if want_tracks and tracks is None:
            self._warn_once("tracks", "track-based rules got no tracker output for a sample (tracking off or "
                            "failed); their subjects keep their state")
        self._observe(s, detections, tracks, geom, want_dets, want_zone_tracks, want_lines)
        if s.dead:
            for r in rules:
                r.drop(s.dead, s)
        emit = _Emit(self, seq, pts, t, t_capture_ns, capture_source)
        for r in armed:
            if r.armed_since is None:
                r.armed_since = t
            r.evaluate(s, emit)
        if emit.out:
            self.candidates += len(emit.out)
            return self._output(seq, t, wall_s, observed, False, tuple(emit.out))
        return self._output(seq, t, wall_s, observed, False, _EMPTY)

    def _arm(self, wall_s: float) -> None:
        if not self._schedules:
            return
        active = {sid: sch.active(wall_s) for sid, sch in self._schedules.items()}
        changed = False
        for r in self._rules:
            if r.schedule is None:
                continue
            armed = active[r.schedule]
            if armed is r.armed:
                continue
            changed = True
            r.armed = armed
            if not armed:
                self.disarms += 1
            r.clear()  # disarmed: subjects forgotten; re-armed: subjects start fresh
            r.idle_state()
        if changed:
            self._armed = self._armed_rules()

    def _armed_rules(self) -> tuple[list["_Rule"], bool, bool, bool]:
        """Armed rules and what they need: detections, tracks against zones, tracks against lines."""
        armed = [r for r in self._rules if r.armed]
        lines = [r for r in armed if isinstance(r, _LineCrossing)]
        return (armed, any(r.needs_dets for r in armed),
                any(r.needs_tracks and not isinstance(r, _LineCrossing) for r in armed), bool(lines))

    def _output(self, seq: int, t: float, wall_s: float, observed: bool, paused: bool,
                candidates: tuple) -> RuleOutput:
        states = self._states
        rules = self._rules
        for a, r in zip(states, rules):
            if a is not r.state:
                states = self._states = tuple(r.state for r in rules)
                break
        t_capture_ns, capture_source = self._cur_capture  # of the sample being updated (contract K03)
        return RuleOutput(channel_id=self.channel_id, channel_idx=self.channel_idx, seq=seq, t_s=t, wall_s=wall_s,
                          observed=observed, paused=paused, candidates=candidates, states=states,
                          t_capture_ns=t_capture_ns, capture_source=capture_source)

    # ------------------------------------------------------------------ observations
    def _observe(self, s: _Sample, det: "Detections | None", report: "TrackReport | None", geom: _Geometry,
                 want_dets: bool, want_zone_tracks: bool, want_lines: bool) -> None:
        """Gate and test every detection and track of the sample against every zone and line in one
        pass of array operations, then hand the rules short lists of what concerns them."""
        m = 0
        if (want_zone_tracks or want_lines) and report is not None:
            trs = report.tracks
            ids = [o.id for o in trs]
            cur = set(ids)
            dead = self._prev_ids - cur
            if report.removed_ids:
                dead.update(i for i in report.removed_ids if i not in cur)
            new_ids = cur - self._prev_ids if want_zone_tracks else _EMPTY  # reported for the first time
            self._prev_ids = cur
            if dead:
                s.dead = sorted(dead)
            s.has_tracks = True
            m = len(trs)
        n = 0
        s.has_dets = det is not None
        if want_dets and det is not None and len(det) and geom.n_zones:
            db = np.asarray(det.boxes, np.float64).reshape(-1, 4)
            sane = np.abs(db) <= MAX_COORD_PX  # False for NaN and inf too, without float warnings
            if not sane.all():
                db = np.where(sane.all(axis=1)[:, None], db, np.array(_FAR_BOX))
            dcls = np.asarray(det.classes).reshape(-1).astype(np.int64)
            n = db.shape[0]
            if dcls.shape[0] != n or np.asarray(det.scores).reshape(-1).shape[0] != n:
                self._warn_once("dets", "detections with boxes, scores and classes of different lengths; "
                                "the rules ignore them")
                n = 0
                s.has_dets = False  # no usable observation for the detection-based rules
        if not (m or n):
            return

        if m:
            obs: list[bool] = []
            boxes: list[tuple] = []
            step_t0: list[float | None] = []
            step: list[int] = []           # observed tracks with a previous observation
            spx: list[float] = []          # anchor of that previous observation
            spy: list[float] = []
            back: list[int] = []           # new tracks with unreported (tentative) observations
            for k, o in enumerate(trs):
                tr = o.trajectory
                if o.state == "confirmed":
                    obs.append(True)
                    boxes.append(o.box)
                    if len(tr) >= 2:
                        p = tr[-2]
                        step_t0.append(p[0])
                        step.append(k)
                        spx.append((p[1] + p[3]) * 0.5)
                        spy.append(p[4])
                        if new_ids and o.id in new_ids:
                            back.append(k)
                    else:
                        step_t0.append(None)
                else:  # lost: where it was last observed, not the prediction
                    obs.append(False)
                    boxes.append(tr[-1][1:] if tr else _FAR_BOX)
                    step_t0.append(None)
            s.trk_ids = ids
            s.trk_pos = {tid: k for k, tid in enumerate(ids)}
            s.trk_obs = obs
            s.trk_box = boxes
            s.trk = trs
            s.trk_cls = tcls = [o.cls for o in trs]
            s.trk_step_t0 = step_t0
            tb = np.array(boxes, np.float64)
            if n:
                b = np.concatenate([db, tb])
                cls = np.concatenate([dcls, np.array(tcls, np.int64)])
            else:
                b, cls = tb, np.array(tcls, np.int64)
        else:
            b, cls = db, dcls
        ax = (b[:, 0] + b[:, 2]) * 0.5
        ay = b[:, 3]

        zin = gate_t = None
        if geom.n_zones and (n or want_zone_tracks):
            gate = self._zone_gates(b, cls, geom.h)
            gate_t = gate[:, n:] if m else None
            zin = gate & geom.inside(ax, ay, b)
            if n:
                self._detection_hits(s, det, db, dcls, zin[:, :n], report)
        if not m:
            return

        tx = ax[n:] if n else ax
        ty = ay[n:] if n else ay
        s.trk_x = tx.tolist()
        s.trk_y = ty.tolist()
        obs_a = np.array(obs, bool)
        cr = None
        steps = bool(step) and geom.cross is not None and ((want_zone_tracks and geom.n_pt)
                                                           or (want_lines and geom.n_lines))
        if steps or (want_lines and geom.n_lines):
            cx, cy = geom.border(tx, ty)  # step and band tests: anchors moved inside the border, as zones do
        if steps:
            sk = np.array(step, np.intp)
            px, py = geom.border(np.array(spx), np.array(spy))
            cr = geom.cross.crossings(px, py, cx[sk], cy[sk])  # (M', E)
            if not cr.any():
                cr = None

        if zin is not None and want_zone_tracks:
            s.zone_gate = gate_t
            zt = zin[:, n:] if n else zin
            cand = zt & obs_a
            if cr is not None and geom.n_pt:
                passing = np.zeros((geom.n_zones, m), bool)
                crossed = geom.cross.passes_through(cr, 0, geom.n_pt).T  # (Zpt, M'): neither end inside
                if geom.pt_all:
                    passing[:, sk] = crossed
                else:
                    passing[np.ix_(geom.pt_idx, sk)] = crossed
                passing &= gate_t
                cand |= passing
            zs, ks = np.nonzero(cand)
            if zs.size:
                rel: dict[int, list[tuple[int, bool]]] = {}
                for z, k, v in zip(zs.tolist(), ks.tolist(), zt[zs, ks].tolist()):
                    rel.setdefault(z, []).append((k, v))
                s.zone_rel = rel
                if back:
                    s.zone_back = self._tentative_runs(geom, trs, back, zt)

        if geom.n_lines and want_lines:
            att = self._line_gates(b[n:] if n else b, cls[n:] if n else cls, geom.h)
            att &= obs_a
            d2 = geom.cross.distances2(cx, cy, geom.n_pt)  # (M, L)
            if geom.floor:  # band half-width max(band x length, band_min_h x box height), per track
                settled = (d2 > geom.settled_band2(tb[:, 3] - tb[:, 1])).T  # (L, M)
            else:
                settled = (d2 > geom.band2).T
            s.line_settled = settled
            if step:
                s.line_prev = (geom, step, spx, spy)  # for _Sample.prev_outside
            if cr is not None:
                net = np.zeros((geom.n_lines, m), np.int32)
                net[:, sk] = geom.cross.net_per_shape(cr, geom.n_pt).T
                s.line_net = net
                att &= (net != 0) | ~settled
            else:
                net = None
                att &= ~settled
            ls, ks = np.nonzero(att)
            if ls.size:
                nets = net[ls, ks].tolist() if net is not None else [0] * ls.size
                rel_l: dict[int, list[tuple[int, int, bool]]] = {}
                for ln, k, n_, st_ in zip(ls.tolist(), ks.tolist(), nets, settled[ls, ks].tolist()):
                    rel_l.setdefault(ln, []).append((k, n_, st_))
                s.line_rel = rel_l

    def _tentative_runs(self, geom: _Geometry, trs: tuple, ks: list[int], zt: np.ndarray) -> dict:
        """For tracks reported for the first time (``ks``): per zone the current sample holds them in,
        the times of their earlier trajectory points (observations made while the track was still
        tentative, so the rules never saw them) that are in the zone and pass its gates, walking back
        from the newest without a break; newest first. The rules start such a stay at the earliest."""
        pts: list = []
        cls: list[int] = []
        spans: list[tuple[int, int, int]] = []  # (track index, first point, number of points)
        for k in ks:
            tr = trs[k].trajectory
            spans.append((k, len(pts), len(tr) - 1))
            pts.extend(tr[:-1])
            cls.extend([trs[k].cls] * (len(tr) - 1))
        b = np.array([p[1:] for p in pts], np.float64).reshape(-1, 4)
        ok = self._zone_gates(b, np.array(cls, np.int64), geom.h) & geom.inside((b[:, 0] + b[:, 2]) * 0.5, b[:, 3], b)
        out: dict[tuple[int, int], tuple[float, ...]] = {}
        for k, j0, cnt in spans:
            for z in np.flatnonzero(zt[:, k]).tolist():
                run = []
                for j in range(j0 + cnt - 1, j0 - 1, -1):
                    if not ok[z, j]:
                        break
                    run.append(float(pts[j][0]))
                if run:
                    out[(z, k)] = tuple(run)
        return out

    def _detection_hits(self, s: _Sample, det: "Detections", b: np.ndarray, cls: np.ndarray, hit: np.ndarray,
                        report: "TrackReport | None") -> None:
        """Detections in each zone (gated), with same-group duplicates removed (track.dedup)."""
        if self._zone_gates.score is not None:
            hit &= np.asarray(det.scores, np.float64).reshape(-1) >= self._zone_gates.score[:, None]
        cols = hit.any(axis=0)
        any_hit = np.flatnonzero(cols)
        if any_hit.size == 0:
            return
        if self._dedup_iou is not None and any_hit.size > 1:
            sel = b[any_hit]
            if _maybe_duplicates(sel.tolist(), self._groups_of(cls[any_hit]), self._dedup_iou):
                scores = np.asarray(det.scores, np.float64).reshape(-1)[any_hit]
                keep = dedup_mask(sel, scores, cls[any_hit], self._groups, self._dedup_iou)
                if not keep.all():
                    hit[:, any_hit[~keep]] = False
        s.det_boxes = b
        s.det_cls = cls
        if report is not None and len(report.det_track_ids) == b.shape[0]:
            s.det_tids = list(report.det_track_ids)
        zd: dict[int, list[int]] = {}
        zs, ks = np.nonzero(hit)
        for z, k in zip(zs.tolist(), ks.tolist()):
            zd.setdefault(z, []).append(k)
        s.zone_det = zd

    def _groups_of(self, cls: np.ndarray) -> list[int]:
        table = self._groups
        return [int(table[c]) if 0 <= c < table.size else (1 << 40) + int(c) for c in cls.tolist()]
