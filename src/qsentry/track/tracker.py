"""Multi-object tracker: BYTE two-stage association, PTS-timed Kalman filter, 5 fps confirmation.

One :class:`MultiObjectTracker` serves one channel and must be fed that channel's samples in
PTS order (after the inference engine's per-channel reorder). It is not thread-safe.

Per update, at time ``t`` (seconds of PTS):

1. Time. The tracker keeps the sample interval of recent updates (the smallest of the last
   few, so dropped samples do not inflate it). If ``t`` went backwards (a new RTSP timeline),
   or the samples missing between the previous update and this one would alone span
   ``lost_buffer_s`` (a stall or sustained drops: gap >= buffer + 2 intervals, 1.9 s at 5 fps
   with 1.5 s), every track is dropped and track ids keep increasing. A slow sample rate is not
   a gap: at 0.5 fps every update is 2 s apart and tracking goes on. Otherwise every track is
   predicted by the PTS gap ``dt``. A repeated PTS (or one less than a microsecond earlier, float
   rounding) is the same instant: a match then adds no hit and no second measurement update.
2. Detections are split by score: high (``>= high_score``) and low (``[low_score,
   high_score)``); lower scores and malformed boxes (non-finite values, under 1 px, coordinates
   beyond 1e5 px) are ignored.
3. First association: confirmed and lost tracks against high detections, cost ``1 - IoU``
   (optionally ``1 - IoU * score``), gate ``IoU >= iou_gate``.
4. Second association: confirmed and lost tracks left over against low detections, cost
   ``1 - IoU``, gate ``low_iou_gate``. Low detections never start or confirm tracks.
5. Tentative tracks against the high detections left over (analysis R-E3, MUST-03 AC2). A pair
   is admitted by IoU without the score factor (gate ``tentative_iou_gate``) or by the second
   gate, the centre distance in box sizes (``center_gate``, scaled with the time since the
   track's last detection) with a size-ratio limit. Tentative tracks have no velocity yet, so
   one assignment picks the pairs: as many confirmations as possible, then the smallest summed
   normalised displacement. Tentative tracks detected in the previous sample go first; those
   that missed samples (``tentative_max_misses``) only take detections left after that, and
   only when they overlap no confirmed or lost track matched in this sample (otherwise they are
   most likely a fragment of that track). At 5 fps a new object moving 0.2-1.0 box widths per
   sample, or detected with a score of 0.45, is confirmed on its second sample, and one whose
   detection flickers on its second detection within three samples.
6. High detections still unmatched with ``score >= new_track_score`` start tentative tracks.
   Tentative tracks that missed more than ``tentative_max_misses`` samples in a row are
   deleted. A confirmed track that missed this sample becomes lost: it keeps its id,
   ``first_seen`` (the dwell clock, MUST-03 AC4, MUST-04 AC2) and its predicted box, and it is
   deleted once its consecutive misses span ``lost_buffer_s`` (first to last missed sample).
   Any occlusion of at most ``lost_buffer_s`` is therefore bridged whatever the sampling phase:
   at 5 fps up to 5 missed samples for 1 s, 8 for 1.5 s and 10 for 2 s.

Associations are restricted to pairs within one class group (``class_groups``: person;
bicycle and motorcycle; car, bus and truck), and a track reports the class with the highest
summed detection score among its matches. The result lists every live track (tentative,
confirmed, lost) in id order with its box, score, PTS of first and last detection, hit count,
direction vector over the last ``direction_k`` observations and the trajectory of the last
``trajectory_s`` seconds (MUST-03 AC6).

Nothing here is random and every collection is processed in a fixed order (tracks by id,
detections by input index), so the same input gives the same output, as video-clock runs
require (MUST-13 AC2).
"""

from __future__ import annotations

import enum
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..common.types import ProductClass
from .config import TrackerConfig
from .kalman import MIN_SIZE_PX, BoxKalman, cxcywh_to_xyxy, xyxy_to_cxcywh
from .matching import assign, center_distance_matrix, iou_matrix, size_ratio_matrix

# Tolerance for comparing PTS-derived seconds (float rounding of tick * time_base).
TIME_EPS_S = 1e-6
# Box coordinates beyond this many pixels are malformed (adapters clip boxes to the frame).
MAX_COORD_PX = 1.0e5
# The tentative centre gate is given for this elapsed time (one 5 fps sample interval) and grows
# with the elapsed time up to MAX_GATE_SCALE times.
GATE_REF_INTERVAL_S = 0.2
MAX_GATE_SCALE = 2.5
# Sample-interval estimate: the smallest of the last N update intervals.
_RECENT_INTERVALS = 8

_TENTATIVE, _CONFIRMED, _LOST = 0, 1, 2
# Unmatched cost that makes every admitted pair worth taking (costs are distances below ~10).
_MAX_CARDINALITY = 100.0
_CLASS_LABELS = {int(c): c.label for c in ProductClass}
# Group offset for class ids outside the product classes: each such id is a group of its own.
_UNKNOWN_CLASS_GROUP = 1 << 40


class TrackState(str, enum.Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"


_STATE_ENUM = {_TENTATIVE: TrackState.TENTATIVE, _CONFIRMED: TrackState.CONFIRMED, _LOST: TrackState.LOST}

Point = tuple[float, float, float, float, float]  # (t_s, x1, y1, x2, y2)


@dataclass(frozen=True, slots=True)
class TrackOutput:
    """One track after an update.

    ``cls`` is the class with the highest summed detection score among the track's matches
    (detections of any class of the track's class group can match). ``box`` is the filtered
    box (Kalman estimate) in source pixels; for a lost or unmatched tentative track it is the
    prediction for this update's time. ``score`` is the score of the last matched detection.
    ``det_index`` is the index of the detection matched in this update (input order), or -1.
    ``direction`` is the centre displacement over the last ``direction_k`` observed samples
    divided by their PTS difference, in pixels per second (None until two observations).
    ``trajectory`` holds (t_s, x1, y1, x2, y2) of the filtered box at each observed sample of
    the last ``trajectory_s`` seconds, oldest first.
    """

    id: int
    cls: int
    box: tuple[float, float, float, float]
    score: float
    state: TrackState
    first_seen_s: float
    last_seen_s: float
    first_seen_pts: int | None
    last_seen_pts: int | None
    hits: int
    det_index: int
    direction: tuple[float, float] | None
    trajectory: tuple[Point, ...]

    @property
    def label(self) -> str:
        return _CLASS_LABELS.get(self.cls, str(self.cls))

    @property
    def seen_s(self) -> float:
        """Time between first and last detection (the dwell estimate up to the last sighting)."""
        return self.last_seen_s - self.first_seen_s


@dataclass(frozen=True, slots=True)
class TrackUpdate:
    """Result of one :meth:`MultiObjectTracker.update` call."""

    t_s: float
    pts: int | None
    tracks: tuple[TrackOutput, ...]          # every live track, by id
    removed_ids: tuple[int, ...]             # tracks that ended in this update (sorted)
    det_track_ids: tuple[int, ...]           # per input detection: matched or new track id, else -1

    def confirmed_matched(self) -> list[TrackOutput]:
        """Confirmed tracks matched to a detection in this update (what MOT evaluation scores)."""
        return [o for o in self.tracks if o.state is TrackState.CONFIRMED and o.det_index >= 0]


@dataclass(slots=True)
class TrackerStats:
    updates: int = 0
    created: int = 0
    confirmed: int = 0
    removed: int = 0
    backward_resets: int = 0    # PTS went backwards: new timeline
    gap_resets: int = 0         # samples missing since the previous update span the lost buffer
    repeated_time: int = 0      # updates whose PTS did not advance (a repeated sample)
    refused_new: int = 0        # new tracks refused because max_tracks was reached
    ignored_dets: int = 0       # malformed boxes, non-finite values or absurd coordinates

    def as_dict(self) -> dict[str, int]:
        return {k: getattr(self, k) for k in self.__slots__}


class _Track:
    __slots__ = ("id", "cls", "group", "votes", "state", "hits", "misses", "first_s", "last_s", "first_pts",
                 "last_pts", "lost_s", "score", "det_index", "history")

    def __init__(self, track_id: int, cls: int, group: int, state: int, t_s: float, pts: int | None, score: float,
                 det_index: int, maxlen: int, multi_class: bool) -> None:
        self.id = track_id
        self.cls = cls              # reported class: highest summed score in ``votes``
        self.group = group          # class group; fixed for the life of the track
        # Summed detection score per class; None when the group has one class (nothing to vote on).
        self.votes: dict[int, float] | None = {cls: score} if multi_class else None
        self.state = state
        self.hits = 1
        self.misses = 0             # consecutive missed samples while tentative
        self.first_s = t_s
        self.last_s = t_s
        self.first_pts = pts
        self.last_pts = pts
        self.lost_s = t_s           # time of the first missed sample (meaningful while lost)
        self.score = score
        self.det_index = det_index
        self.history: deque[Point] = deque(maxlen=maxlen)

    def vote(self, cls: int, score: float) -> None:
        self.votes[cls] = self.votes.get(cls, 0.0) + score
        if cls != self.cls:
            # Highest summed score; ties go to the smaller class id (deterministic).
            self.cls = max(self.votes.items(), key=lambda kv: (kv[1], -kv[0]))[0]


class MultiObjectTracker:
    """Per-channel multi-object tracker (see module docstring)."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.cfg = config or TrackerConfig()
        c = self.cfg
        self._kf = BoxKalman(c.meas_pos_std, c.meas_size_std, c.accel_pos_std, c.accel_size_std,
                             c.init_vel_pos_std, c.init_vel_size_std)
        self._group_table = np.array(c.class_group_table(), np.int64)
        self._multi_class_groups = frozenset(g for g, names in enumerate(c.class_groups) if len(names) > 1)
        self._tracks: list[_Track] = []
        self._mean = np.zeros((0, 8), np.float64)
        self._cov = np.zeros((0, 8, 8), np.float64)
        self._next_id = 1
        self._last_t: float | None = None
        self._intervals: deque[float] = deque(maxlen=_RECENT_INTERVALS)
        # Memory cap only (30 samples per second of trajectory); time-based pruning sets the window.
        self._history_len = max(c.direction_k + 1, int(math.ceil(c.trajectory_s * 30.0)) + 1)
        self.stats = TrackerStats()

    # ------------------------------------------------------------------ public API
    @property
    def num_tracks(self) -> int:
        return len(self._tracks)

    @property
    def sample_interval_s(self) -> float | None:
        """Current estimate of the sample interval (smallest of the recent update intervals)."""
        return min(self._intervals) if self._intervals else None

    def reset(self) -> list[int]:
        """Drop every track (for a new stream timeline). Ids keep increasing. Returns the dropped ids."""
        ids = self._clear()
        self.stats.removed += len(ids)
        return ids

    def update(self, boxes, scores, classes, t_s: float, pts: int | None = None) -> TrackUpdate:
        """Feed the detections of one sample (source-pixel xyxy boxes) taken at PTS ``t_s`` seconds."""
        cfg = self.cfg
        t = float(t_s)
        if not math.isfinite(t):
            raise ValueError("t_s must be finite")
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        raw_cls = np.asarray(classes).reshape(-1)
        n_det = scores.shape[0]
        if boxes.shape[0] != n_det or raw_cls.shape[0] != n_det:
            raise ValueError("boxes, scores and classes must have the same length")
        cls_ok = (np.abs(raw_cls) < 2.0 ** 31) if raw_cls.dtype.kind == "f" else np.ones(n_det, bool)  # NaN fails
        classes = np.where(cls_ok, raw_cls, -1).astype(np.int64)
        self.stats.updates += 1
        removed: list[int] = []

        # 1. Time. The sample interval is the smallest recent update interval. A gap whose missing
        #    samples alone span the lost buffer (they lie strictly between the two updates, so
        #    they span gap - 2 intervals) ends every track, as that many missed samples would;
        #    ids keep increasing. Without an estimate yet (second update) there is no gap reset.
        interval = self.sample_interval_s
        prev_t = self._last_t
        repeated = False
        if prev_t is not None and prev_t - TIME_EPS_S <= t < prev_t:
            t = prev_t  # float rounding of the same PTS: the same instant, so time never runs backwards
        if prev_t is not None:
            if t < prev_t - TIME_EPS_S:
                removed.extend(self._clear())
                self.stats.backward_resets += 1
            elif interval is not None and t - prev_t >= cfg.lost_buffer_s + 2.0 * interval - TIME_EPS_S:
                removed.extend(self._clear())
                self.stats.gap_resets += 1
            elif t - prev_t <= TIME_EPS_S:
                repeated = True
                self.stats.repeated_time += 1
        first_update = self._last_t is None
        dt = 0.0 if first_update else max(0.0, t - self._last_t)
        if prev_t is not None and t - prev_t > TIME_EPS_S:
            self._intervals.append(t - prev_t)
        self._last_t = t
        self._kf.predict(self._mean, self._cov, dt)

        # 2. Detection bands.
        sane = np.isfinite(boxes).all(axis=1) & np.isfinite(scores) & cls_ok
        sane &= (np.abs(boxes) <= MAX_COORD_PX).all(axis=1)
        # Boxes under one pixel are malformed: the filter floors sizes at MIN_SIZE_PX, so such a
        # box could never be matched again and would start a new track every sample. (Sizes are
        # taken on finite values only, so hostile input raises no floating-point warnings.)
        safe = np.where(sane[:, None], boxes, 0.0)
        usable = sane & (safe[:, 2] - safe[:, 0] >= MIN_SIZE_PX) & (safe[:, 3] - safe[:, 1] >= MIN_SIZE_PX)
        self.stats.ignored_dets += int(n_det - np.count_nonzero(usable))
        usable &= scores >= cfg.low_score
        high = usable & (scores >= cfg.high_score)
        low = usable & ~high
        d_grp = self._groups_of(classes)

        n_trk = len(self._tracks)
        state = np.fromiter((trk.state for trk in self._tracks), np.int8, n_trk)
        t_grp = np.fromiter((trk.group for trk in self._tracks), np.int64, n_trk)
        pred = cxcywh_to_xyxy(self._mean)
        trk_match = np.full(n_trk, -1, np.int64)
        det_match = np.full(n_det, -1, np.int64)

        def stage(trk_idx: np.ndarray, det_idx: np.ndarray, sim: np.ndarray, gate: float) -> None:
            valid = (sim >= gate) & (t_grp[trk_idx][:, None] == d_grp[det_idx][None, :])
            r, c = assign(1.0 - sim, valid, 0.5 * (1.0 - gate) + 1e-9)
            trk_match[trk_idx[r]] = det_idx[c]
            det_match[det_idx[c]] = trk_idx[r]

        # 3. First association: confirmed + lost tracks vs high detections.
        pool = np.flatnonzero(state != _TENTATIVE)
        dets = np.flatnonzero(high)
        if pool.size and dets.size:
            sim = iou_matrix(pred[pool], boxes[dets])
            if cfg.fuse_score_first:
                sim = sim * scores[dets][None, :]
            stage(pool, dets, sim, cfg.iou_gate)

        # 4. Second association: remaining confirmed + lost tracks vs low detections.
        pool = np.flatnonzero((state != _TENTATIVE) & (trk_match < 0))
        dets = np.flatnonzero(low)
        if pool.size and dets.size:
            stage(pool, dets, iou_matrix(pred[pool], boxes[dets]), cfg.low_iou_gate)

        # 5. Tentative tracks vs remaining high detections (R-E3). Admitted by the IoU gate (no
        #    score factor) or by the second gate (centre distance in box sizes, scaled with the
        #    time since the track's last detection, plus a size-ratio limit). Tentative tracks
        #    have no velocity yet, so one assignment picks the pairs: as many confirmations as
        #    possible, then the smallest summed normalised displacement. Committing IoU pairs
        #    first would let a walker take the box of the neighbour ahead of it when two people
        #    move side by side faster than the gap between them. Tracks detected in the previous
        #    sample go first. Tracks that missed samples only take what is left, and only if they
        #    overlap no confirmed or lost track of their group matched in this sample: such a
        #    tentative track is most likely a fragment of that track (a detection the track failed
        #    to claim once), and letting it survive would add an ID switch.
        tentative = np.flatnonzero(state == _TENTATIVE)
        if tentative.size:
            tracks = self._tracks
            missed = np.fromiter((tracks[i].misses > 0 for i in tentative.tolist()), bool, tentative.size)
            last_s = np.zeros(n_trk, np.float64)
            last_s[tentative] = [tracks[i].last_s for i in tentative.tolist()]
            stale = tentative[missed]
            if stale.size:
                anchors = np.flatnonzero((state != _TENTATIVE) & (trk_match >= 0))
                if anchors.size:
                    overlap = (iou_matrix(pred[stale], pred[anchors]) > 0.0) & (
                        t_grp[stale][:, None] == t_grp[anchors][None, :])
                    stale = stale[~overlap.any(axis=1)]
            for pool in (tentative[~missed], stale):
                dets = np.flatnonzero(high & (det_match < 0))
                if not (pool.size and dets.size):
                    continue
                tb, db = pred[pool], boxes[dets]
                sim = iou_matrix(tb, db)
                if cfg.tentative_fuse_score:
                    sim = sim * scores[dets][None, :]
                if cfg.center_gate is None:
                    stage(pool, dets, sim, cfg.tentative_iou_gate)  # reference rule, for comparison runs
                    continue
                scale = np.clip((t - last_s[pool]) / GATE_REF_INTERVAL_S, 1.0, MAX_GATE_SCALE)[:, None]
                dist = center_distance_matrix(tb, db) / scale
                second = (dist <= cfg.center_gate) & (size_ratio_matrix(tb, db) <= cfg.size_ratio_gate)
                valid = (((sim >= cfg.tentative_iou_gate) | second)
                         & (t_grp[pool][:, None] == d_grp[dets][None, :]))
                r, c = assign(dist, valid, _MAX_CARDINALITY)
                trk_match[pool[r]] = dets[c]
                det_match[dets[c]] = pool[r]

        # 6. Kalman update of matched tracks (one batched call), then bookkeeping. A match at the
        #    instant of the track's last detection (a repeated sample) changes only the reported
        #    score and detection index: no second measurement update, no extra hit.
        matched = np.flatnonzero(trk_match >= 0)
        if matched.size:
            fresh = matched
            if repeated:  # only a repeated PTS can meet a track already detected at this instant
                fresh = matched[np.fromiter((self._tracks[i].last_s < t - TIME_EPS_S for i in matched.tolist()),
                                            bool, matched.size)]
            if fresh.size:
                z = xyxy_to_cxcywh(boxes[trk_match[fresh]])
                self._mean[fresh], self._cov[fresh] = self._kf.update(self._mean[fresh], self._cov[fresh], z)
            post = cxcywh_to_xyxy(self._mean[matched]).tolist()
            fresh_set = set(fresh.tolist())
            for i, d, box in zip(matched.tolist(), trk_match[matched].tolist(), post):
                trk = self._tracks[i]
                trk.score = float(scores[d])
                trk.det_index = d
                trk.misses = 0
                if trk.state == _LOST:
                    trk.state = _CONFIRMED
                if i not in fresh_set:
                    continue
                trk.hits += 1
                trk.last_s = t
                trk.last_pts = pts
                if trk.votes is not None:
                    trk.vote(int(classes[d]), trk.score)
                if trk.state == _TENTATIVE and trk.hits >= cfg.min_hits:
                    trk.state = _CONFIRMED
                    self.stats.confirmed += 1
                trk.history.append((t, box[0], box[1], box[2], box[3]))

        keep = np.ones(n_trk, bool)
        expire_at = cfg.lost_buffer_s - TIME_EPS_S
        for i in np.flatnonzero(trk_match < 0).tolist():
            trk = self._tracks[i]
            trk.det_index = -1
            if trk.state == _TENTATIVE:
                trk.misses += 1
                if trk.misses > cfg.tentative_max_misses:
                    keep[i] = False
                    removed.append(trk.id)
                continue
            if trk.state == _CONFIRMED:
                trk.state = _LOST
                trk.lost_s = t
                # Extrapolate with the mean velocity of the last observations: the one-step Kalman
                # velocity carries the latest box jitter, which 1-2 s of prediction would amplify
                # (a standing person would drift away from where they reappear). Keep the size.
                v = _mean_velocity(trk.history, cfg.lost_velocity_k)
                if v is not None:
                    self._mean[i, 4:6] = v
                self._mean[i, 6:8] = 0.0
            elif t - trk.lost_s >= expire_at:
                keep[i] = False
                removed.append(trk.id)
        if not keep.all():
            self._compress(keep)

        # 7. New tentative tracks from unmatched high detections.
        new = np.flatnonzero(high & (det_match < 0) & (scores >= cfg.new_track_score))
        if new.size:
            room = max(cfg.max_tracks - len(self._tracks), 0)
            if room < new.size:
                self.stats.refused_new += int(new.size - room)
                new = new[:room]
        if new.size:
            mean, cov = self._kf.initiate(xyxy_to_cxcywh(boxes[new]))
            confirm_now = cfg.min_hits <= 1 or (cfg.activate_first_update and first_update)
            st = _CONFIRMED if confirm_now else _TENTATIVE
            for d, box in zip(new.tolist(), cxcywh_to_xyxy(mean).tolist()):
                grp = int(d_grp[d])
                trk = _Track(self._next_id, int(classes[d]), grp, st, t, pts, float(scores[d]), d, self._history_len,
                             grp in self._multi_class_groups)
                trk.history.append((t, box[0], box[1], box[2], box[3]))
                self._next_id += 1
                self._tracks.append(trk)
                self.stats.created += 1
                if confirm_now:
                    self.stats.confirmed += 1
            self._mean = np.concatenate([self._mean, mean])
            self._cov = np.concatenate([self._cov, cov])

        self.stats.removed += len(removed)
        return self._outputs(t, pts, removed, n_det)

    # ------------------------------------------------------------------ internals
    def _groups_of(self, classes: np.ndarray) -> np.ndarray:
        table = self._group_table
        known = (classes >= 0) & (classes < table.size)
        return np.where(known, table[np.where(known, classes, 0)], _UNKNOWN_CLASS_GROUP + classes)

    def _clear(self) -> list[int]:
        ids = [trk.id for trk in self._tracks]
        self._tracks = []
        self._mean = np.zeros((0, 8), np.float64)
        self._cov = np.zeros((0, 8, 8), np.float64)
        self._last_t = None
        return ids

    def _compress(self, keep: np.ndarray) -> None:
        self._tracks = [trk for trk, k in zip(self._tracks, keep.tolist()) if k]
        self._mean = self._mean[keep]
        self._cov = self._cov[keep]

    def _outputs(self, t: float, pts: int | None, removed: list[int], n_det: int) -> TrackUpdate:
        cfg = self.cfg
        boxes = cxcywh_to_xyxy(self._mean).tolist()
        horizon = t - cfg.trajectory_s - TIME_EPS_S
        k = cfg.direction_k
        det_ids = [-1] * n_det
        outs = []
        for trk, box in zip(self._tracks, boxes):
            hist = trk.history
            while hist and hist[0][0] < horizon:
                hist.popleft()
            direction = _mean_velocity(hist, k)
            if trk.det_index >= 0:
                det_ids[trk.det_index] = trk.id
            outs.append(TrackOutput(
                id=trk.id, cls=trk.cls, box=(box[0], box[1], box[2], box[3]), score=trk.score,
                state=_STATE_ENUM[trk.state], first_seen_s=trk.first_s, last_seen_s=trk.last_s,
                first_seen_pts=trk.first_pts, last_seen_pts=trk.last_pts, hits=trk.hits,
                det_index=trk.det_index, direction=direction, trajectory=tuple(hist),
            ))
        return TrackUpdate(t_s=t, pts=pts, tracks=tuple(outs), removed_ids=tuple(sorted(removed)),
                           det_track_ids=tuple(det_ids))


def _mean_velocity(hist: deque[Point], k: int) -> tuple[float, float] | None:
    """Centre displacement over the last ``k`` observations divided by their PTS span (px/s)."""
    n = len(hist)
    if n < 2:
        return None
    p1 = hist[-1]
    p0 = hist[max(0, n - 1 - k)]
    span = p1[0] - p0[0]
    if span <= 0.0:
        return None
    return (0.5 * ((p1[1] + p1[3]) - (p0[1] + p0[3])) / span,
            0.5 * ((p1[2] + p1[4]) - (p0[2] + p0[4])) / span)
