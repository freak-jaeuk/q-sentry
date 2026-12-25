"""``media:`` configuration section (MUST-06). Values are proposals (제안값) unless noted.

Example::

    media:
      enabled: true
      dir: ""                    # "" = <output.dir>/media; relative paths: relative to the config file
      snapshot: true
      clip: true
      jpeg_quality: 85           # 1..100, higher is better (mapped to the mjpeg quantiser 31..2)
      retention_days: 30         # MUST-06 AC4 default; the site policy takes precedence
      legal_hold_file: legal_hold.json          # relative to the media dir; must exist (see below)
      destruction_log: destruction_log.jsonl    # relative to the media dir
      min_free_mb: 1024          # below this free space new media is skipped
      queue_size: 64             # pending requests per media worker
      max_active_clips_per_channel: 4
      snapshot_max_frames: 300   # decode budget per snapshot
      clip_buffer_packets: 2048  # live packets buffered per clip writer (about 80 s at 25 fps)
      fsync: true                # fsync media files before reporting them
      sweep_interval_s: 3600     # retention sweep period of the pipeline (0: only at start)

The clip window of a request (MUST-06 AC1: 10 s before, 20 s after) comes from the incident layer,
``events.clip_pre_s`` / ``clip_post_s`` and their rule overrides; every request carries its own
window. The former keys ``media.pre_s`` and ``media.post_s`` never set it and were removed (decision
P2D-14): the parser rejects them with a message naming ``events.clip_pre_s`` / ``clip_post_s`` (a
longer packet ring: ``channels[].ring_seconds``).

The packet ring must hold the oldest packet a request can ask for. A confirmed alarm asks for its
snapshot and clip at the evidence time, up to ``confirm_s`` before the sample that raises it, and the
clip starts ``clip_pre_s`` before that. The pipeline therefore raises each channel's ``ring_seconds``
to ``max(events.clip_pre_s + events.confirm_s, and for every rule override its merged clip_pre_s +
confirm_s)`` plus a handling margin (5 s live, 30 s video-clock) plus the longest GOP measured
(design 12장, 16장; ``app.media_ring_min_s``).

Legal hold file (decision P2D-11): a media root the product creates gets an empty
``legal_hold.json`` (``{"event_ids": [], "paths": []}``) with it. An absent hold file, at the default
or a configured path, stops all deletion (``hold_error`` in status.json ``media.retention``) until it
exists: an existing media root without the file, or a configured path elsewhere, needs one created.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from ..common.config import ConfigError


@dataclass(slots=True)
class MediaConfig:
    enabled: bool = True
    dir: str = ""
    snapshot: bool = True
    clip: bool = True
    jpeg_quality: int = 85
    retention_days: float = 30.0
    legal_hold_file: str = "legal_hold.json"  # storage.DEFAULT_HOLD_NAME: made with a new media root
    destruction_log: str = "destruction_log.jsonl"
    min_free_mb: float = 1024.0
    queue_size: int = 64
    max_active_clips_per_channel: int = 4
    snapshot_max_frames: int = 300
    clip_buffer_packets: int = 2048
    fsync: bool = True
    sweep_interval_s: float = 3600.0  # the pipeline's retention sweep period (0: only once at start)

    def root(self, output_dir: Path | str) -> Path:
        """Media root: ``dir`` (absolute after parsing) or ``<output_dir>/media``."""
        return Path(self.dir) if self.dir else Path(output_dir) / "media"

    def legal_hold_path(self, root: Path | str) -> Path:
        return _under(root, self.legal_hold_file)

    def destruction_log_path(self, root: Path | str) -> Path:
        return _under(root, self.destruction_log)

    def retention_policy(self) -> str:
        days = self.retention_days
        return f"retention {int(days)}d" if float(days).is_integer() else f"retention {days:g}d"


def _under(root: Path | str, name: str) -> Path:
    p = Path(os.path.expanduser(name))
    return p if p.is_absolute() else Path(root) / p


_BOOL = {"enabled", "snapshot", "clip", "fsync"}
_STR = {"dir", "legal_hold_file", "destruction_log"}
_INT_RANGES = {
    "jpeg_quality": (1, 100),
    "queue_size": (1, 4096),
    "max_active_clips_per_channel": (1, 64),
    "snapshot_max_frames": (1, 10_000),
    "clip_buffer_packets": (16, 1_000_000),
}
_FLOAT_RANGES = {
    "retention_days": (1.0 / 24, 3650.0),  # at least one hour
    "min_free_mb": (0.0, 1e9),
    "sweep_interval_s": (0.0, 86400.0),
}


# Keys removed by decision P2D-14: what to set instead (the parser rejects them with this text).
_REMOVED = {
    "pre_s": ("media.pre_s was removed: the clip pre-roll is events.clip_pre_s (and its rule overrides); "
              "for a longer packet ring set channels[].ring_seconds"),
    "post_s": "media.post_s was removed: the clip post-roll is events.clip_post_s (and its rule overrides)",
}


def parse_media_config(section: Any, base_dir: Path | str = ".") -> MediaConfig:
    """Strict parse of the ``media:`` section (None = defaults). Raises ConfigError for unknown
    keys, the removed keys ``pre_s``/``post_s`` (with a message naming ``events.clip_pre_s`` /
    ``clip_post_s``), wrong types (quoted booleans, numbers as strings, booleans as numbers) and
    out-of-range values. A relative ``dir`` is resolved against ``base_dir`` (the configuration
    file's folder)."""
    if section is None:
        return MediaConfig()
    if not isinstance(section, dict):
        raise ConfigError("'media' must be a mapping")
    removed = [_REMOVED[k] for k in _REMOVED if k in section]
    if removed:
        raise ConfigError("; ".join(removed))
    known = {f.name for f in fields(MediaConfig)}
    unknown = set(section) - known
    if unknown:
        raise ConfigError(f"unknown key(s) in media: {sorted(map(str, unknown))}")
    values: dict[str, Any] = {}
    for key, value in section.items():
        where = f"media.{key}"
        if key in _BOOL:
            if not isinstance(value, bool):
                raise ConfigError(f"{where}: expected bool, got {_shown(value)}")
        elif key in _STR:
            if not isinstance(value, str):
                raise ConfigError(f"{where}: expected str, got {_shown(value)}")
            if key != "dir" and not value.strip():
                raise ConfigError(f"{where}: must not be empty")
        elif key in _INT_RANGES:
            if isinstance(value, bool) or not isinstance(value, int):
                raise ConfigError(f"{where}: expected int, got {_shown(value)}")
            lo, hi = _INT_RANGES[key]
            if not lo <= value <= hi:
                raise ConfigError(f"{where}: must be within {lo}..{hi}")
        elif key in _FLOAT_RANGES:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not _finite(value):
                raise ConfigError(f"{where}: expected a number, got {_shown(value)}")
            lo, hi = _FLOAT_RANGES[key]
            if not lo <= float(value) <= hi:
                raise ConfigError(f"{where}: must be within {lo:g}..{hi:g}")
            value = float(value)
        values[key] = value
    cfg = MediaConfig(**values)
    if cfg.dir:
        d = Path(os.path.expanduser(cfg.dir))
        cfg.dir = str(d if d.is_absolute() else (Path(base_dir) / d).resolve())
    return cfg


def _finite(value: int | float) -> bool:
    """A finite number that fits a float (a huge YAML integer would raise OverflowError)."""
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _shown(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 10**15:
        return "a too large integer"
    return repr(value) if isinstance(value, (bool, int, float)) else type(value).__name__
