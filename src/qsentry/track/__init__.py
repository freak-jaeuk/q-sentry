"""Multi-object tracker (analysis MUST-03, 6.2 tracker row, R-E3, R-E4).

Written from scratch, no code copied (decision D1). The association gates take the values of the
reference ByteTrack configuration (MIT licence, ``config.py``). The published descriptions used:

* BYTE association: Y. Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every
  Detection Box", ECCV 2022 - detections split by score, high-score boxes associated first,
  low-score boxes then used to extend the remaining tracks, unmatched tracks kept for a while.
* Constant-velocity Kalman filtering with continuous white-noise acceleration: Y. Bar-Shalom,
  X. R. Li, T. Kirubarajan, "Estimation with Applications to Tracking and Navigation", 2001.
* Linear assignment with a cost for leaving an item unmatched (padded square problem).

Changes for 5 fps CCTV (analysis R-E3, MUST-03 AC1-AC6):

* Kalman ``dt`` is the PTS difference in seconds; the lost-track buffer is in seconds (1-2 s)
  and bridges any occlusion up to its length. A gap between updates resets the tracker only
  when its missing samples alone span the buffer, so slow sample rates keep tracking.
* A tentative track and a detection may pair through the IoU gate without the score factor or
  through a second gate on box-size-normalised centre distance (scaled with the time since the
  track's last detection), chosen in one assignment, so fast movers (up to one box width per
  0.2 s) and low scores (0.45) are confirmed on their second sample, also at 2-3 fps.
* A tentative track survives one missed sample (two detections within three samples), so an
  object whose detection or score flickers is still confirmed.
* Association within class groups (person; bicycle and motorcycle; car, bus and truck), so a
  detector flipping between car and truck does not end the track; the track reports the class
  with the highest summed detection score.
* Each output track carries id, class, box, score, state, first/last seen PTS, hits, a
  direction vector over the last k samples and the trajectory of the last N seconds.
* A lost track keeps ``first_seen`` (dwell clock) while it is within the buffer (AC4).
* Deterministic: no randomness, fixed processing order.

Dependencies: numpy (BSD-3-Clause), scipy (BSD-3-Clause, ``scipy.optimize.linear_sum_assignment``).

Usage (one tracker per channel, fed in per-channel sample order)::

    tracker = MultiObjectTracker(TrackerConfig())
    upd = tracker.update(det.boxes, det.scores, det.classes, t_s=meta.pts_s, pts=meta.pts)
    for trk in upd.tracks: ...

In the pipeline the inference engine's emit thread runs one :class:`ChannelTracker` per channel
on the ``ok`` results (``channel.py``); its :class:`TrackReport` goes into ``InferResult.track``
and results.jsonl (``records.report_fields``).
"""

import importlib

# Names are loaded on first use (PEP 562): ``qsentry.common.config`` needs only ``TrackerConfig``, and
# an ingest worker process must not pay for scipy, which the tracker itself imports.
_EXPORTS = {
    "ChannelTracker": ".channel",
    "TrackReport": ".channel",
    "TrackerConfig": ".config",
    "report_fields": ".records",
    "track_row": ".records",
    "update_fields": ".records",
    "MultiObjectTracker": ".tracker",
    "TrackerStats": ".tracker",
    "TrackOutput": ".tracker",
    "TrackState": ".tracker",
    "TrackUpdate": ".tracker",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
