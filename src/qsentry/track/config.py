"""Tracker configuration with validation.

All score thresholds and gates are proposals, in the sense the requirements analysis uses for
its numbers. The score bands in particular were chosen for D-FINE-N score levels and must be
re-tuned on the validation set (MUST-02 AC8), including night infrared footage, whose
score distribution has not been measured (analysis R-E3).

Provenance of the association gates: ``iou_gate`` 0.2, ``low_iou_gate`` 0.5,
``tentative_iou_gate`` 0.3 and ``low_score`` 0.1 are the values of the reference ByteTrack
configuration that the analysis measured (8.8 #24) and quotes (R-E3: IoU x score >= 0.3 for
unconfirmed tracks). They are kept so that the MUST-03 AC2/AC3 comparison with the original
setting changes only what the requirements ask to change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping

from ..common.types import ProductClass

LOST_BUFFER_MIN_S = 1.0
LOST_BUFFER_MAX_S = 2.0

# Detector classes that are confused with one another; a track may take a detection of any class
# of its group. Person stays alone: a cyclist yields a person box and a bicycle box at once.
DEFAULT_CLASS_GROUPS: tuple[tuple[str, ...], ...] = (("person",), ("bicycle", "motorcycle"), ("car", "bus", "truck"))


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    """Parameters of :class:`qsentry.track.MultiObjectTracker` (one tracker per channel).

    Detection score bands (BYTE association):

    * ``high_score``: detections at or above it take part in the first association and may
      start new tracks.
    * ``low_score``: detections in ``[low_score, high_score)`` are only used to extend
      existing confirmed or lost tracks (second association). Lower scores are ignored.
    * ``new_track_score``: minimum score for an unmatched detection to start a track. It must
      be at least ``high_score``.

    Association gates:

    * ``iou_gate``: minimum IoU in the first association (confirmed and lost tracks against
      high detections).
    * ``low_iou_gate``: minimum IoU in the second association (low detections).
    * ``tentative_iou_gate``: IoU gate when a tentative track meets a high detection. The
      detection score is not multiplied in unless ``tentative_fuse_score`` is set (R-E3).
    * ``center_gate``: second gate for tentative tracks: a pair that fails the IoU gate is still
      admitted when the centre distance in box sizes (dx / mean width, dy / mean height) is at
      most this and the size ratio passes ``size_ratio_gate``. The value is for one 5 fps
      sample interval (0.2 s); it grows in proportion to the time since the tentative track's
      last detection, up to 2.5 times, so that the same speed in box sizes per second is
      confirmed after a missed sample and at step-down rates of 2-3 fps (MUST-08 AC3). With 1.2
      an object moving one box width per 0.2 s is confirmed on its second sample (MUST-03 AC2).
      ``None`` disables the second gate and restores the reference rule (IoU, or IoU x score,
      with gate cost).
    * ``size_ratio_gate``: for the second gate, the larger of the width and height ratios
      between track and detection must not exceed this.
    * ``fuse_score_first``: multiply IoU by the detection score in the first association.
      Off by default so that low but valid scores (0.4-0.5) do not shrink the gate.
    * ``class_groups``: groups of product class names that may be associated with each other
      (default: person; bicycle and motorcycle; car, bus and truck). Detectors flip between
      similar classes from one sample to the next; strict per-class association would end the
      track at every flip. A track reports the class with the highest summed detection score
      among its matches. Classes not listed form groups of their own, so listing every class
      alone restores strict per-class association.

    Life cycle:

    * ``min_hits``: matched samples needed to confirm a track (2: confirmed on its second
      sample, 0.2 s at 5 fps, analysis 6.5).
    * ``tentative_max_misses``: processed samples a tentative track may miss in a row before
      it is deleted. With 1, ``min_hits`` 2 means "two detections within three samples", so an
      object whose detection or score flickers (night, far, partly occluded) is still
      confirmed; with 0 every miss deletes the tentative track, as in the reference ByteTrack.
      A tentative track that missed a sample is only matched after the others, and not while
      it overlaps a confirmed or lost track matched in the same sample (it is then most likely a
      fragment of that track).
    * ``lost_buffer_s``: how long a confirmed track may go unobserved, in seconds of PTS
      (1-2 s, MUST-03 AC1). A track that misses its detection becomes lost and is deleted once
      its consecutive misses span this long (first to last missed sample), so any occlusion of
      at most this length is bridged at any sampling phase (5 fps: 8 missed samples for 1.5 s,
      10 for 2 s). For gaps between updates (samples dropped before inference, a stall), the
      tracker estimates the sample interval from recent updates; a gap whose missing samples
      alone span the buffer (gap >= buffer + 2 intervals) resets the tracker. A slow sample rate
      (down to the 0.5 fps the pipeline allows) is not a gap.
    * ``lost_velocity_k``: when a track becomes lost, its velocity is reset to the mean velocity
      of its last ``k`` observations before it is extrapolated (the one-step Kalman velocity
      carries the latest box jitter, which 1-2 s of prediction would amplify).
    * ``activate_first_update``: confirm every track started on the first update after
      construction or a reset (as the reference ByteTrack does on its first frame). Off by
      default: a restart must not confirm clutter.
    * ``max_tracks``: hard cap per channel; further new tracks are refused and counted.

    Outputs:

    * ``direction_k``: the direction vector spans the last ``k`` observed samples.
    * ``trajectory_s``: the trajectory covers the last ``N`` seconds of observations.

    Input:

    * ``dedup_iou``: duplicate boxes within a class group (IoU at or above this; D-FINE-N has no
      NMS and puts a car and a truck box on one vehicle) are suppressed before the tracker sees
      them, keeping the highest-scoring box (``track.dedup``, design 10장 16). The tracking stage
      (``ChannelTracker``) applies it; the result lines keep every detection and give a suppressed
      one ``det_tid`` null. 0 turns it off. The rule engine counts with the same threshold.

    Kalman filter noise, as fractions of the box scale ``s = sqrt(w * h)``:

    * ``meas_pos_std``, ``meas_size_std``: detection noise of centre and size.
    * ``accel_pos_std``, ``accel_size_std``: white-noise acceleration intensity (per s^1.5).
    * ``init_vel_pos_std``, ``init_vel_size_std``: velocity uncertainty of a new track (per s).
    """

    high_score: float = 0.40
    low_score: float = 0.10
    new_track_score: float = 0.40

    iou_gate: float = 0.20
    low_iou_gate: float = 0.50
    tentative_iou_gate: float = 0.30
    center_gate: float | None = 1.2
    size_ratio_gate: float = 2.0
    fuse_score_first: bool = False
    tentative_fuse_score: bool = False
    class_groups: tuple[tuple[str, ...], ...] = DEFAULT_CLASS_GROUPS

    min_hits: int = 2
    tentative_max_misses: int = 1
    lost_buffer_s: float = 1.5
    lost_velocity_k: int = 5
    activate_first_update: bool = False
    max_tracks: int = 256

    direction_k: int = 5
    trajectory_s: float = 5.0

    meas_pos_std: float = 0.06
    meas_size_std: float = 0.08
    accel_pos_std: float = 1.5
    accel_size_std: float = 0.3
    init_vel_pos_std: float = 2.5
    init_vel_size_std: float = 0.5

    dedup_iou: float = 0.9  # 0 = off (a proposal, decision of this integration; design 10장 16)

    def __post_init__(self) -> None:
        def unit(name: str) -> None:
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not _finite(v):
                raise ValueError(f"tracker.{name} must be a number")
            if not 0.0 < v <= 1.0:
                raise ValueError(f"tracker.{name} must be within (0, 1]")

        def positive(name: str) -> None:
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not _finite(v) or v <= 0:
                raise ValueError(f"tracker.{name} must be a positive number")

        for name in ("high_score", "low_score", "new_track_score", "iou_gate", "low_iou_gate",
                     "tentative_iou_gate"):
            unit(name)
        if self.low_score > self.high_score:
            raise ValueError("tracker.low_score must not exceed tracker.high_score")
        if self.new_track_score < self.high_score:
            raise ValueError("tracker.new_track_score must be at least tracker.high_score")
        if self.center_gate is not None:
            positive("center_gate")
            if self.center_gate > 3.0:
                raise ValueError("tracker.center_gate must be at most 3 box sizes")
        positive("size_ratio_gate")
        if self.size_ratio_gate < 1.0:
            raise ValueError("tracker.size_ratio_gate must be at least 1")
        for name in ("fuse_score_first", "tentative_fuse_score", "activate_first_update"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"tracker.{name} must be true or false")
        for name, lo, hi in (("min_hits", 1, 5), ("tentative_max_misses", 0, 3), ("max_tracks", 1, 4096),
                             ("direction_k", 1, 50), ("lost_velocity_k", 1, 50)):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
                raise ValueError(f"tracker.{name} must be an integer within {lo}..{hi}")
        positive("lost_buffer_s")
        if not LOST_BUFFER_MIN_S <= self.lost_buffer_s <= LOST_BUFFER_MAX_S:
            raise ValueError(f"tracker.lost_buffer_s must be within {LOST_BUFFER_MIN_S:g}..{LOST_BUFFER_MAX_S:g} s")
        positive("trajectory_s")
        if not 1.0 <= self.trajectory_s <= 60.0:
            raise ValueError("tracker.trajectory_s must be within 1..60 s")
        for name in ("meas_pos_std", "meas_size_std", "accel_pos_std", "accel_size_std", "init_vel_pos_std",
                     "init_vel_size_std"):
            positive(name)
        v = self.dedup_iou
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not _finite(v) or not 0.0 <= v <= 1.0:
            raise ValueError("tracker.dedup_iou must be 0 (off) or an IoU within (0, 1]")
        object.__setattr__(self, "dedup_iou", float(v))
        # YAML gives lists; store tuples so the frozen config stays hashable and comparable.
        object.__setattr__(self, "class_groups", _normalise_groups(self.class_groups))

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "TrackerConfig":
        """Build from a YAML/JSON mapping, rejecting unknown keys (like ``common.config``)."""
        values = dict(values or {})
        allowed = {f.name for f in fields(cls)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown key(s) in tracker: {sorted(map(str, unknown))}")
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def class_group_table(self) -> tuple[int, ...]:
        """Group index of every product class id (classes not listed get groups of their own)."""
        table = list(range(len(self.class_groups), len(self.class_groups) + len(ProductClass)))
        for g, names in enumerate(self.class_groups):
            for name in names:
                table[int(ProductClass.from_name(name))] = g
        return tuple(table)


def _finite(v: int | float) -> bool:
    """A finite number that fits a float (a huge YAML integer would raise OverflowError)."""
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _normalise_groups(groups: Any) -> tuple[tuple[str, ...], ...]:
    if isinstance(groups, (str, bytes)) or not isinstance(groups, (list, tuple)):
        raise ValueError("tracker.class_groups must be a list of lists of class names")
    labels = {c.label for c in ProductClass}
    seen: set[str] = set()
    out = []
    for group in groups:
        if isinstance(group, (str, bytes)) or not isinstance(group, (list, tuple)) or not group:
            raise ValueError("tracker.class_groups must be a list of non-empty lists of class names")
        names = []
        for name in group:
            if not isinstance(name, str) or name.strip().lower() not in labels:
                raise ValueError(f"tracker.class_groups: unknown class {name!r} (known: {sorted(labels)})")
            name = name.strip().lower()
            if name in seen:
                raise ValueError(f"tracker.class_groups: class {name!r} is listed twice")
            seen.add(name)
            names.append(name)
        out.append(tuple(names))
    return tuple(out)
