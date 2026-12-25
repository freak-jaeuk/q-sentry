"""Tracking stage of the inference process: one :class:`ChannelTracker` per channel.

The inference engine's emit thread calls :meth:`ChannelTracker.update` with every ``ok`` result
of a channel, in sample order (after the per-channel reorder). Results that are not ``ok``
(dropped for age, dropped for lack of a slot, inference errors) and skipped sequence numbers are
"no observation" and never reach the tracker: time is PTS-based, so a missing sample only widens
the next interval, and the tracker bridges it like a missed detection (analysis 7.5 (1)).

:class:`TrackReport` is what downstream (results.jsonl, the rule engine) sees of one update:

* ``tracks``: confirmed and lost tracks, by id. Tentative tracks stay internal: they are not
  objects yet (most are confirmed on their second sample, analysis 6.5) and many never become
  one (clutter, fragments).
* ``det_track_ids``: per detection, the id of the confirmed track it updated in this sample, or
  ``None``.
* ``removed_ids``: published tracks (ones that appeared in ``tracks`` at least once) that ended
  with this sample. A dwell rule stops its clock for these ids (MUST-04 AC2).

Duplicate boxes (``TrackerConfig.dedup_iou``, design 10장 16): before the tracker sees a sample's
detections, boxes of one class group that overlap a higher-scoring box of the group at IoU >=
``dedup_iou`` are suppressed (``track.dedup.dedup_mask``; D-FINE-N has no NMS and puts a car and a
truck box on one vehicle, which would otherwise feed two tracks). ``det_track_ids`` stays aligned
with all detections: a suppressed one gets ``None``. ``dedup_suppressed`` counts them.

Everything in a report derives from detections and PTS only, so video-clock runs stay
reproducible (MUST-13 AC2). ``cpu_ms`` is the thread CPU time of the update (duplicate suppression
included) and is reported only as a performance figure.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ..common.types import Detections
from .config import TrackerConfig
from .dedup import dedup_mask, group_table
from .tracker import MultiObjectTracker, TrackOutput, TrackState


@dataclass(frozen=True, slots=True)
class TrackReport:
    tracks: tuple[TrackOutput, ...]          # confirmed and lost tracks, by id
    det_track_ids: tuple[int | None, ...]    # per detection: confirmed track it updated, else None
    removed_ids: tuple[int, ...]             # published tracks that ended with this sample (sorted)
    cpu_ms: float = 0.0                      # thread CPU time of the update (performance only)

    @property
    def confirmed(self) -> list[TrackOutput]:
        return [o for o in self.tracks if o.state is TrackState.CONFIRMED]


class ChannelTracker:
    """One channel's tracker plus the bookkeeping of which ids were published. Not thread-safe:
    keep it on the thread that sees the channel's results in order (the emit thread)."""

    def __init__(self, config: TrackerConfig) -> None:
        self.tracker = MultiObjectTracker(config)
        self._published: set[int] = set()
        self._dedup_iou = config.dedup_iou if config.dedup_iou > 0.0 else None
        self._groups = group_table(config.class_groups)
        self.dedup_suppressed = 0  # detections kept from the tracker as duplicates

    @property
    def stats(self):
        return self.tracker.stats

    @property
    def live_tracks(self) -> int:
        """Published tracks alive after the last update (confirmed or lost)."""
        return len(self._published)

    def update(self, detections: Detections, t_s: float, pts: int | None) -> TrackReport:
        t0 = time.thread_time_ns()
        boxes, scores, classes = detections.boxes, detections.scores, detections.classes
        n = int(scores.shape[0])
        keep = None
        if self._dedup_iou is not None and n > 1 and boxes.shape[0] == n and classes.shape[0] == n:
            keep = dedup_mask(boxes, scores, classes, self._groups, self._dedup_iou)
            if keep.all():
                keep = None
        if keep is None:
            upd = self.tracker.update(boxes, scores, classes, t_s=t_s, pts=pts)
            raw_ids = upd.det_track_ids
        else:
            kept = np.flatnonzero(keep)
            self.dedup_suppressed += n - int(kept.size)
            upd = self.tracker.update(boxes[keep], scores[keep], classes[keep], t_s=t_s, pts=pts)
            full = [-1] * n
            for j, i in enumerate(kept.tolist()):
                full[i] = upd.det_track_ids[j]
            raw_ids = tuple(full)
        tracks = tuple(o for o in upd.tracks if o.state is not TrackState.TENTATIVE)
        confirmed = {o.id for o in tracks if o.state is TrackState.CONFIRMED}
        det_ids = tuple(tid if tid in confirmed else None for tid in raw_ids)
        published = self._published
        removed = tuple(i for i in upd.removed_ids if i in published)
        published.difference_update(removed)
        published.update(o.id for o in tracks)
        return TrackReport(tracks, det_ids, removed, (time.thread_time_ns() - t0) / 1e6)
