"""Configuration of the incident and event layer (``events:`` section).

Example::

    events:
      enabled: true
      merge_window_s: 30          # after an incident ends, a candidate of the same key within this
                                  # time of the incident's last candidate reopens it (cooldown)
      release_s: 5                # the rule condition observed false this long ends an incident
      confirm_s: 0                # > 0: the condition must hold this long before the first alarm
      renotify_s: 0               # > 0: re-notify an incident whose condition still holds after this long
      renotify_new_person: false  # re-notify when a new person joins an active incident
      max_alarms_per_hour: 60     # per channel (0 = no cap); further alarms are suppressed ('rate_cap')
      snapshot: true              # request a snapshot with the first alarm of an incident, and with a
                                  # re-notification whose evidence sample has none yet (P2D-03)
      clip: true                  # request a clip with the first alarm of an incident, and with a
                                  # re-notification whose evidence lies outside the incident's clips
      clip_pre_s: 10
      clip_post_s: 20
      switch_window_s: 3          # ID-switch matching window (see processor docs)

Re-notification media files are numbered per incident and kind (``<event_id>_<n>_snapshot.jpg``,
``<event_id>_<n>_clip.mp4``; ``processor.EventProcessor._request_media``).

All values are proposals (analysis R-E5 '병합 창 30초', MUST-05 AC2, MUST-06 AC1 '사전 10초·사후 20초').
Validation is strict like ``common.config``: booleans only as YAML
booleans, numbers never as strings or booleans, unknown keys rejected.

Per-rule overrides (``EventsConfig.override``) accept every key except ``enabled`` and
``max_alarms_per_hour`` (a channel-level cap). They are meant to come from the rule parameters of
the ruleset (for example ``rule.params["events"]``), passed to ``EventProcessor(rule_overrides=...)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Any, Mapping

from ..common.config import ConfigError

# Keys a rule may override; the others are per process (enabled) or per channel (the hourly cap).
RULE_KEYS = frozenset({
    "merge_window_s", "release_s", "confirm_s", "renotify_s", "renotify_new_person", "snapshot", "clip",
    "clip_pre_s", "clip_post_s", "switch_window_s",
})

# (low, high) inclusive ranges of the numeric keys.
_RANGES: dict[str, tuple[float, float]] = {
    "merge_window_s": (0.0, 3600.0),
    "release_s": (0.0, 600.0),
    "confirm_s": (0.0, 60.0),
    "renotify_s": (0.0, 86400.0),
    "max_alarms_per_hour": (0, 100000),
    "clip_pre_s": (0.0, 120.0),
    "clip_post_s": (0.0, 600.0),
    "switch_window_s": (0.0, 10.0),
}


@dataclass(frozen=True, slots=True)
class EventsConfig:
    """Parameters of :class:`qsentry.events.EventProcessor` (semantics in ``processor.py``)."""

    enabled: bool = True
    merge_window_s: float = 30.0
    release_s: float = 5.0
    confirm_s: float = 0.0
    renotify_s: float = 0.0  # 0 = off; otherwise at least 1 s
    renotify_new_person: bool = False
    max_alarms_per_hour: int = 60  # per channel; 0 = no cap
    snapshot: bool = True
    clip: bool = True
    clip_pre_s: float = 10.0
    clip_post_s: float = 20.0
    switch_window_s: float = 3.0

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            kind = _KINDS[f.name]
            if kind is bool:
                if not isinstance(value, bool):
                    raise ConfigError(f"events.{f.name}: expected true or false, got {_shown(value)}")
                continue
            if kind is int:
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ConfigError(f"events.{f.name}: expected an integer, got {_shown(value)}")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or not _finite(value):
                raise ConfigError(f"events.{f.name}: expected a number, got {_shown(value)}")
            else:
                object.__setattr__(self, f.name, float(value))
                value = float(value)
            lo, hi = _RANGES[f.name]
            if not lo <= value <= hi:
                raise ConfigError(f"events.{f.name} must be within {lo:g}..{hi:g}")
        if 0.0 < self.renotify_s < 1.0:
            raise ConfigError("events.renotify_s must be 0 (off) or at least 1 s")

    def override(self, values: Mapping[str, Any] | None) -> "EventsConfig":
        """A copy with per-rule overrides applied (keys of ``RULE_KEYS`` only)."""
        if not values:
            return self
        if not isinstance(values, Mapping):
            raise ConfigError("events rule overrides must be a mapping")
        unknown = set(values) - RULE_KEYS
        if unknown:
            raise ConfigError(f"events rule overrides: key(s) not overridable per rule: {sorted(map(str, unknown))}")
        return replace(self, **dict(values))

    def as_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


# Field name -> bool, int or float (annotations are strings under postponed evaluation).
_KINDS: dict[str, type] = {f.name: {"bool": bool, "int": int, "float": float}[str(f.type)] for f in fields(EventsConfig)}


def _shown(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 10**15:
        return "a too large integer"
    return repr(value) if isinstance(value, (bool, int, float)) or value is None else type(value).__name__


def _finite(value: int | float) -> bool:
    """A finite number that fits a float (a huge YAML integer would raise OverflowError)."""
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def parse_events_config(section: Any) -> EventsConfig:
    """Parse the ``events:`` section of the YAML configuration (``None`` gives the defaults)."""
    if section is None:
        return EventsConfig()
    if not isinstance(section, Mapping):
        raise ConfigError("'events' must be a mapping")
    allowed = {f.name for f in fields(EventsConfig)}
    unknown = set(section) - allowed
    if unknown:
        raise ConfigError(f"unknown key(s) in events: {sorted(map(str, unknown))}")
    try:
        return EventsConfig(**dict(section))
    except TypeError as exc:  # pragma: no cover - keys were checked above
        raise ConfigError(f"events: {exc}") from None
