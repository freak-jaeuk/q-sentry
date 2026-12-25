"""Compact, deterministic JSON fields for tracker results (results.jsonl).

Fields the sink adds to an ``ok`` line when tracking is on (``report_fields``)::

    "det_tid": [id or null, ...]   aligned with "dets": the confirmed track each detection updated
    "trk":  [[id, class, state, score, x1, y1, x2, y2, first_t, last_t, hits, vx, vy], ...]
    "trk_removed": [id, ...]       published tracks that ended with this sample (only when not empty)

``trk`` lists the confirmed and lost tracks (tentative tracks stay internal), by id. ``state`` is
"confirmed" or "lost"; ``class`` is the track's voted class; boxes are filtered source pixels (1
decimal; a lost track's box is its prediction); ``score`` is the last matched detection's score;
``first_t``/``last_t`` are PTS seconds of the first and last detection (6 decimals, like "t"), so
dwell = t - first_t while the id lives (MUST-03 AC4, MUST-04 AC2); ``hits`` is the number of matched
samples; ``vx``/``vy`` are the direction vector in pixels per second (1 decimal) or null (MUST-03
AC6). Every value is rounded and derived from PTS only, so video-clock runs stay byte-identical.

``update_fields`` formats a raw ``TrackUpdate`` (all tracks, -1 for unmatched detections) for tools.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .tracker import TrackOutput, TrackUpdate

if TYPE_CHECKING:
    from .channel import TrackReport


def track_row(o: TrackOutput) -> list:
    x1, y1, x2, y2 = o.box
    if o.direction is None:
        vx = vy = None
    else:
        vx, vy = round(o.direction[0], 1), round(o.direction[1], 1)
    return [o.id, o.label, o.state.value, round(o.score, 4), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1),
            round(o.first_seen_s, 6), round(o.last_seen_s, 6), o.hits, vx, vy]


def update_fields(update: TrackUpdate, include_det_tid: bool = True) -> dict:
    """Fields to merge into one results.jsonl record."""
    out: dict = {"trk": [track_row(o) for o in update.tracks]}
    if update.removed_ids:
        out["trk_removed"] = list(update.removed_ids)
    if include_det_tid:
        out["det_tid"] = list(update.det_track_ids)
    return out


def report_fields(report: "TrackReport") -> dict:
    """Fields to merge into one results.jsonl record (see the module docstring)."""
    out: dict = {"det_tid": list(report.det_track_ids), "trk": [track_row(o) for o in report.tracks]}
    if report.removed_ids:
        out["trk_removed"] = list(report.removed_ids)
    return out
