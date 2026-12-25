"""Rule configuration: zones, lines, rules and schedules (MUST-04 AC1-AC4, MUST-03 AC6), with strict
validation. Every number here is a proposal (제안값) to be re-tuned on the evaluation set (MUST-04
AC5/AC6, analysis R-E1, R-E4).

YAML (``schedules`` at the top level, the rest per channel)::

    schedules:
      night:
        tz: Asia/Seoul              # IANA zone (default Asia/Seoul)
        daily: ["22:00-06:00"]      # every day; an end at or before the start crosses midnight
        weekly: {sat: ["00:00-24:00"]}   # extra ranges per weekday: mon tue wed thu fri sat sun
        holidays: ["2027-01-01"]    # ISO dates: holiday_ranges replace daily + weekly that day
        holiday_ranges: ["00:00-24:00"]

    channels:
      - id: cam01
        url: rtsp://...
        zones:
          - id: gate
            polygon: [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]  # normalized x, y
            anchor: bottom_center   # bottom_center (box bottom centre) | overlap
            overlap_ratio: 0.5      # anchor overlap only: area(box ∩ zone) / area(box) >= this
            enter_n: 1              # consecutive observed in-zone samples to enter (track subjects)
            exit_m: 3               # consecutive observed out-of-zone samples to leave
            classes: [person]       # product class labels
            min_height: 0.0         # size gate: box height / frame height within [min, max]
            max_height: 1.0
            min_score: 0.0          # detection score gate for ID-free hits (0: all the adapter reports)
            preset: null            # PTZ preset id (stored; not used yet)
        lines:
          - id: fence
            points: [[0.5, 0.2], [0.5, 0.9]]   # two points or a polyline, normalized
            band: 0.02              # hysteresis half-width, fraction of the line length
            band_min_h: 0.05        # floor of that half-width per track and sample, in box heights:
                                    #   max(band x line length, band_min_h x box height); 0: length only
            classes: [person]       # plus min_height, max_height, preset as for zones (no min_score:
                                    #   lines are crossed by tracks, which have no score gate)
        rules:
          - id: intr-gate
            type: intrusion
            zone: gate
            severity: 3             # 1..5
            schedule: night         # omitted: always armed
            trigger: id_free        # id_free | track | both
            window: 3               # id_free: fire when min_hits of the last window observed
            min_hits: 2             #   samples have a gated detection in the zone
            max_gap_s: 1.0          # id_free: observed samples further apart restart the window
          - id: loit-gate
            type: loitering
            zone: gate
            dwell_s: 10             # T
            occupancy: false        # also run the ID-free occupancy timer (one-person zones)
            occupancy_gap_s: 1.5    #   gaps in occupancy it tolerates
            stitch: false           # let a new track inherit the entry time of an ended one
            stitch_radius: 1.0      #   within this many box heights of where the old one was last seen
            stitch_gap_s: 2.0       #   appearing at most this long after the old one ended
          - id: cross-fence
            type: line_crossing
            line: fence
            direction: a_to_b       # any | a_to_b | b_to_a
            heading: {deg: 0, tol_deg: 45, min_speed: 0.2}   # optional, track-based rules only

Keys valid for every rule: ``id``, ``type``, ``severity``, ``schedule``, ``enabled`` and the zone or
line reference. ``heading`` (MUST-03 AC6) is the track direction condition in image coordinates
(0 deg = +x, 90 deg = +y, downwards), with ``min_speed`` in box heights per second; it is allowed on
intrusion rules with ``trigger: track``, loitering rules without ``occupancy`` and line-crossing
rules. Keys of another rule type are errors, as are unknown keys, wrong types (a boolean where a
number belongs, a quoted number, a quoted boolean), duplicate ids (zones and lines share one id
space, rules have their own) and references to missing zones, lines or schedules.

Gates: ``classes`` and the height range apply to detections and tracks (a track's class is read
every sample); ``min_score`` applies to detections only (ID-free intrusion, occupancy timer), so
lines do not take it. Numbers must be finite (an integer too large for a float is an error too),
ids are 1-64 ASCII letters, digits, ``_``, ``.`` or ``-`` (nothing else, no trailing newline), and
a schedule must be able to arm: ``holiday_ranges`` alone, without ``holidays``, never would.

Side A of a line is where the cross product (last - first) x (point - first) is positive: on the
right of the arrow from the first point to the last as drawn on the image (geometry.py).

A crossing counts once the track settles outside the line's hysteresis band on the other side. The
band's half-width, in source pixels, is ``max(band x L, band_min_h x h)`` for a track sample with box
height ``h`` (y2 - y1 of the track's box in that sample) and the line's length ``L`` (the sum of its
segments): a band proportional to the length alone lets the box jitter of a person standing on a
line that is short compared with their box leave it and count (decision P2D-05). ``band_min_h``
0 restores the length-only band. ``ENGINE_VERSION`` is part of every ruleset_id; "rules-2" covers
the observed in-zone firing of loitering (P2D-01), the band floor (P2D-05) and the rule changes of
the P2 review fixes (P2R items, 2026-11-28), which had kept "rules-1".
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from ..common.event_types import RuleType
from ..common.types import ProductClass
from ..track.config import DEFAULT_CLASS_GROUPS
from . import geometry
from .schedule import DEFAULT_TZ, WEEKDAYS, Schedule, parse_date, parse_range

ENGINE_VERSION = "rules-2"  # part of every ruleset_id; bump when rule semantics change

_ID_RE = re.compile(r"[A-Za-z0-9_.\-]{1,64}")  # whole string (fullmatch: '$' would accept a trailing newline)
ANCHORS = ("bottom_center", "overlap")
TRIGGERS = ("id_free", "track", "both")
DIRECTIONS = ("any", "a_to_b", "b_to_a")
MAX_ENTER_EXIT = 50
MAX_WINDOW = 20


def _error(msg: str) -> Exception:
    # Imported here: qsentry.common.config may import this module while it is being initialised.
    from ..common.config import ConfigError

    return ConfigError(msg)


@dataclass(frozen=True, slots=True)
class HeadingConfig:
    deg: float               # wanted direction, image coordinates (0 = +x, 90 = +y downwards)
    tol_deg: float           # allowed deviation, (0, 180]
    min_speed: float = 0.2   # box heights per second; slower tracks have no reliable heading


@dataclass(frozen=True, slots=True)
class ZoneConfig:
    id: str
    polygon: tuple[tuple[float, float], ...]
    anchor: str = "bottom_center"
    overlap_ratio: float | None = None       # anchor overlap only (default 0.5 there)
    enter_n: int = 1
    exit_m: int = 3
    classes: tuple[str, ...] = ("person",)
    min_height: float = 0.0
    max_height: float = 1.0
    min_score: float = 0.0
    preset: str | int | None = None


@dataclass(frozen=True, slots=True)
class LineConfig:
    id: str
    points: tuple[tuple[float, float], ...]
    band: float = 0.02
    classes: tuple[str, ...] = ("person",)
    min_height: float = 0.0
    max_height: float = 1.0
    min_score: float = 0.0
    preset: str | int | None = None
    band_min_h: float = 0.05   # band floor in box heights (proposal); 0: the length-only band


@dataclass(frozen=True, slots=True)
class RuleConfig:
    id: str
    type: RuleType
    zone: str | None = None                 # intrusion, loitering
    line: str | None = None                 # line_crossing
    severity: int = 3
    schedule: str | None = None
    enabled: bool = True
    # intrusion
    trigger: str = "id_free"
    window: int = 3
    min_hits: int = 2
    max_gap_s: float = 1.0
    # loitering
    dwell_s: float = 10.0
    occupancy: bool = False
    occupancy_gap_s: float = 1.5
    stitch: bool = False
    stitch_radius: float = 1.0
    stitch_gap_s: float = 2.0
    # line crossing
    direction: str = "any"
    # track-based triggers
    heading: HeadingConfig | None = None


@dataclass(frozen=True, slots=True)
class ScheduleConfig:
    id: str
    tz: str = DEFAULT_TZ
    daily: tuple[str, ...] = ()
    weekly: tuple[tuple[str, tuple[str, ...]], ...] = ()   # (weekday, ranges), weekday order
    holidays: tuple[str, ...] = ()                          # ISO dates, sorted
    holiday_ranges: tuple[str, ...] = ()

    def compile(self) -> Schedule:
        return Schedule(self.id, self.tz, self.daily, dict(self.weekly), self.holidays, self.holiday_ranges)


@dataclass(frozen=True, slots=True)
class ChannelRulesConfig:
    """Everything the rule engine of one channel needs. ``schedules`` holds the schedules its rules
    use. ``class_groups`` (same meaning as ``TrackerConfig.class_groups``) and ``dedup_iou`` drive
    the duplicate-box suppression applied before ID-free hits are counted (None: off)."""

    zones: tuple[ZoneConfig, ...] = ()
    lines: tuple[LineConfig, ...] = ()
    rules: tuple[RuleConfig, ...] = ()
    schedules: tuple[ScheduleConfig, ...] = ()
    class_groups: tuple[tuple[str, ...], ...] = DEFAULT_CLASS_GROUPS
    dedup_iou: float | None = 0.9

    @property
    def enabled_rules(self) -> tuple[RuleConfig, ...]:
        return tuple(r for r in self.rules if r.enabled)


_COMMON_RULE_KEYS = {"id", "type", "severity", "schedule", "enabled"}
_RULE_KEYS = {
    RuleType.INTRUSION: _COMMON_RULE_KEYS | {"zone", "trigger", "window", "min_hits", "max_gap_s", "heading"},
    RuleType.LOITERING: _COMMON_RULE_KEYS | {"zone", "dwell_s", "occupancy", "occupancy_gap_s", "stitch",
                                             "stitch_radius", "stitch_gap_s", "heading"},
    RuleType.LINE_CROSSING: _COMMON_RULE_KEYS | {"line", "direction", "heading"},
}
_GATE_KEYS = {"classes", "min_height", "max_height", "min_score", "preset"}
_ZONE_KEYS = {"id", "polygon", "anchor", "overlap_ratio", "enter_n", "exit_m"} | _GATE_KEYS
_LINE_KEYS = {"id", "points", "band", "band_min_h"} | (_GATE_KEYS - {"min_score"})
_SCHEDULE_KEYS = {"tz", "daily", "weekly", "holidays", "holiday_ranges"}
_HEADING_KEYS = {"deg", "tol_deg", "min_speed"}


# ---------------------------------------------------------------------------------------------
# strict value checks (same rules as qsentry.common.config: no bool for numbers, no quoted values)

def _mapping(v: Any, where: str) -> dict:
    if not isinstance(v, dict):
        raise _error(f"{where} must be a mapping")
    return v


def _keys(d: dict, allowed: set[str], where: str) -> None:
    unknown = set(d) - allowed
    if unknown:
        raise _error(f"unknown key(s) in {where}: {sorted(map(str, unknown))}")


def _number(v: Any, where: str, lo: float | None = None, hi: float | None = None, lo_open: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise _error(f"{where}: expected a number, got {v!r}" if isinstance(v, bool)
                     else f"{where}: expected a number, got {type(v).__name__}")
    try:
        v = float(v)  # an integer too large for a float raises OverflowError
    except OverflowError:
        raise _error(f"{where}: number out of range") from None
    if not math.isfinite(v):
        raise _error(f"{where}: expected a finite number, got {v!r}")
    if lo is not None and (v <= lo if lo_open else v < lo):
        raise _error(f"{where} must be {'>' if lo_open else '>='} {lo:g}")
    if hi is not None and v > hi:
        raise _error(f"{where} must be <= {hi:g}")
    return v


def _integer(v: Any, where: str, lo: int, hi: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise _error(f"{where}: expected an integer, got {v!r}" if isinstance(v, (bool, float))
                     else f"{where}: expected an integer, got {type(v).__name__}")
    if not lo <= v <= hi:
        raise _error(f"{where} must be within {lo}..{hi}")
    return v


def _boolean(v: Any, where: str) -> bool:
    if not isinstance(v, bool):
        raise _error(f"{where}: expected true or false, got {v!r}" if isinstance(v, (int, float))
                     else f"{where}: expected true or false, got {type(v).__name__}")
    return v


def _choice(v: Any, where: str, choices: tuple[str, ...]) -> str:
    if not isinstance(v, str) or v not in choices:
        raise _error(f"{where} must be one of {', '.join(choices)}")
    return v


def _ident(v: Any, where: str) -> str:
    if not isinstance(v, str) or not _ID_RE.fullmatch(v):
        raise _error(f"{where} must match {_ID_RE.pattern}")
    return v


def _list(v: Any, where: str) -> list:
    if not isinstance(v, list):
        raise _error(f"{where} must be a list")
    return v


def _classes(v: Any, where: str) -> tuple[str, ...]:
    labels = {c.label for c in ProductClass}
    items = _list(v, where)
    if not items:
        raise _error(f"{where} must name at least one class")
    out: list[str] = []
    for name in items:
        if not isinstance(name, str) or name.strip().lower() not in labels:
            raise _error(f"{where}: unknown class {name!r} (known: {sorted(labels)})")
        name = name.strip().lower()
        if name in out:
            raise _error(f"{where}: class {name!r} is listed twice")
        out.append(name)
    return tuple(out)


def _gates(d: dict, where: str) -> dict:
    out: dict[str, Any] = {}
    if "classes" in d:
        out["classes"] = _classes(d["classes"], f"{where}.classes")
    lo = _number(d["min_height"], f"{where}.min_height", 0.0, 1.0) if "min_height" in d else 0.0
    hi = _number(d["max_height"], f"{where}.max_height", 0.0, 1.0) if "max_height" in d else 1.0
    if hi <= lo:
        raise _error(f"{where}: max_height must be greater than min_height")
    out["min_height"], out["max_height"] = lo, hi
    if "min_score" in d:
        out["min_score"] = _number(d["min_score"], f"{where}.min_score", 0.0, 1.0)
    if "preset" in d:
        p = d["preset"]
        if p is not None and (isinstance(p, bool) or not isinstance(p, (str, int))):
            raise _error(f"{where}.preset must be a string, an integer or null")
        out["preset"] = p
    return out


# ---------------------------------------------------------------------------------------------
# parsing

def parse_schedules(raw: Any) -> dict[str, ScheduleConfig]:
    """Top-level ``schedules:`` mapping (or None) -> {id: ScheduleConfig}. Raises ConfigError."""
    if raw is None:
        return {}
    raw = _mapping(raw, "schedules")
    out: dict[str, ScheduleConfig] = {}
    for sid, body in raw.items():
        where = f"schedules.{sid}"
        _ident(sid, f"schedules: id {sid!r}")
        body = _mapping(body, where)
        _keys(body, _SCHEDULE_KEYS, where)
        tz = body.get("tz", DEFAULT_TZ)
        if not isinstance(tz, str):
            raise _error(f"{where}.tz must be a time zone name")
        daily = _ranges(body.get("daily", []), f"{where}.daily")
        weekly_raw = _mapping(body.get("weekly", {}) or {}, f"{where}.weekly")
        weekly = []
        for day in WEEKDAYS:
            if day in weekly_raw:
                weekly.append((day, _ranges(weekly_raw[day], f"{where}.weekly.{day}")))
        extra = set(weekly_raw) - set(WEEKDAYS)
        if extra:
            raise _error(f"{where}.weekly: unknown weekday(s) {sorted(map(str, extra))} (use {', '.join(WEEKDAYS)})")
        holidays = []
        for k, d in enumerate(_list(body.get("holidays", []), f"{where}.holidays")):
            try:
                holidays.append(parse_date(d).isoformat())
            except ValueError as exc:
                raise _error(f"{where}.holidays[{k}]: {exc}") from None
        holiday_ranges = _ranges(body.get("holiday_ranges", []), f"{where}.holiday_ranges")
        if not daily and not any(r for _, r in weekly) and not (holidays and holiday_ranges):
            # holiday_ranges apply on the listed holidays only: without holidays they never arm
            raise _error(f"{where} has no time ranges (it would never arm its rules)")
        cfg = ScheduleConfig(sid, tz, daily, tuple(weekly), tuple(sorted(set(holidays))), holiday_ranges)
        try:
            cfg.compile()  # resolves the time zone
        except ValueError as exc:
            raise _error(f"{where}: {exc}") from None
        out[sid] = cfg
    return out


def _ranges(v: Any, where: str) -> tuple[str, ...]:
    out = []
    for k, r in enumerate(_list(v, where)):
        try:
            parse_range(r)
        except ValueError as exc:
            raise _error(f"{where}[{k}]: {exc}") from None
        out.append(r.strip())
    return tuple(out)


def _parse_zone(d: Any, where: str) -> ZoneConfig:
    d = _mapping(d, where)
    _keys(d, _ZONE_KEYS, where)
    if "id" not in d or "polygon" not in d:
        raise _error(f"{where} needs 'id' and 'polygon'")
    zid = _ident(d["id"], f"{where}.id")
    try:
        polygon = geometry.check_polygon(d["polygon"], f"{where}.polygon")
    except ValueError as exc:
        raise _error(str(exc)) from None
    anchor = _choice(d.get("anchor", "bottom_center"), f"{where}.anchor", ANCHORS)
    ratio = None
    if anchor == "overlap":
        ratio = _number(d.get("overlap_ratio", 0.5), f"{where}.overlap_ratio", 0.0, 1.0, lo_open=True)
    elif "overlap_ratio" in d:
        raise _error(f"{where}.overlap_ratio applies to anchor 'overlap' only")
    return ZoneConfig(
        id=zid, polygon=polygon, anchor=anchor, overlap_ratio=ratio,
        enter_n=_integer(d.get("enter_n", 1), f"{where}.enter_n", 1, MAX_ENTER_EXIT),
        exit_m=_integer(d.get("exit_m", 3), f"{where}.exit_m", 1, MAX_ENTER_EXIT),
        **_gates(d, where))


def _parse_line(d: Any, where: str) -> LineConfig:
    d = _mapping(d, where)
    if "min_score" in d:  # it would be silently ignored
        raise _error(f"{where}.min_score applies to zones only (lines are crossed by tracks, which have no score "
                     f"gate)")
    _keys(d, _LINE_KEYS, where)
    if "id" not in d or "points" not in d:
        raise _error(f"{where} needs 'id' and 'points'")
    lid = _ident(d["id"], f"{where}.id")
    try:
        points = geometry.check_polyline(d["points"], f"{where}.points")
    except ValueError as exc:
        raise _error(str(exc)) from None
    band = _number(d.get("band", 0.02), f"{where}.band", 0.0, 0.5)
    band_min_h = _number(d.get("band_min_h", 0.05), f"{where}.band_min_h", 0.0, 1.0)
    return LineConfig(id=lid, points=points, band=band, band_min_h=band_min_h, **_gates(d, where))


def _parse_heading(v: Any, where: str) -> HeadingConfig:
    d = _mapping(v, where)
    _keys(d, _HEADING_KEYS, where)
    if "deg" not in d or "tol_deg" not in d:
        raise _error(f"{where} needs 'deg' and 'tol_deg'")
    deg = _number(d["deg"], f"{where}.deg", -360.0, 360.0) % 360.0
    tol = _number(d["tol_deg"], f"{where}.tol_deg", 0.0, 180.0, lo_open=True)
    speed = _number(d.get("min_speed", 0.2), f"{where}.min_speed", 0.0, 100.0)
    return HeadingConfig(deg, tol, speed)


def _parse_rule(d: Any, where: str, zones: dict[str, ZoneConfig], lines: dict[str, LineConfig],
                schedules: Mapping[str, ScheduleConfig]) -> RuleConfig:
    d = _mapping(d, where)
    if "id" not in d or "type" not in d:
        raise _error(f"{where} needs 'id' and 'type'")
    rid = _ident(d["id"], f"{where}.id")
    rtype = RuleType(_choice(d["type"], f"{where}.type", tuple(t.value for t in RuleType)))
    allowed = _RULE_KEYS[rtype]
    wrong = set(d) - allowed
    if wrong:
        others = [k for k in wrong if any(k in keys for keys in _RULE_KEYS.values())]
        if others:
            raise _error(f"{where}: key(s) {sorted(others)} do not apply to {rtype.value} rules")
        raise _error(f"unknown key(s) in {where}: {sorted(map(str, wrong))}")
    kw: dict[str, Any] = {"id": rid, "type": rtype}
    if rtype is RuleType.LINE_CROSSING:
        if "line" not in d:
            raise _error(f"{where} needs 'line'")
        if not isinstance(d["line"], str) or d["line"] not in lines:
            raise _error(f"{where}.line: no line {d['line']!r} on this channel")
        kw["line"] = d["line"]
    else:
        if "zone" not in d:
            raise _error(f"{where} needs 'zone'")
        if not isinstance(d["zone"], str) or d["zone"] not in zones:
            raise _error(f"{where}.zone: no zone {d['zone']!r} on this channel")
        kw["zone"] = d["zone"]
    if "severity" in d:
        kw["severity"] = _integer(d["severity"], f"{where}.severity", 1, 5)
    if "schedule" in d and d["schedule"] is not None:
        if not isinstance(d["schedule"], str) or d["schedule"] not in schedules:
            raise _error(f"{where}.schedule: no schedule {d['schedule']!r} (define it under 'schedules')")
        kw["schedule"] = d["schedule"]
    if "enabled" in d:
        kw["enabled"] = _boolean(d["enabled"], f"{where}.enabled")
    if "trigger" in d:
        kw["trigger"] = _choice(d["trigger"], f"{where}.trigger", TRIGGERS)
    if "window" in d:
        kw["window"] = _integer(d["window"], f"{where}.window", 1, MAX_WINDOW)
    if "min_hits" in d:
        kw["min_hits"] = _integer(d["min_hits"], f"{where}.min_hits", 1, MAX_WINDOW)
    if kw.get("min_hits", 2) > kw.get("window", 3):
        raise _error(f"{where}: min_hits must not exceed window")
    if "max_gap_s" in d:
        kw["max_gap_s"] = _number(d["max_gap_s"], f"{where}.max_gap_s", 0.0, 60.0, lo_open=True)
    if "dwell_s" in d:
        kw["dwell_s"] = _number(d["dwell_s"], f"{where}.dwell_s", 0.0, 86400.0, lo_open=True)
    for key in ("occupancy", "stitch"):
        if key in d:
            kw[key] = _boolean(d[key], f"{where}.{key}")
    if "occupancy_gap_s" in d:
        kw["occupancy_gap_s"] = _number(d["occupancy_gap_s"], f"{where}.occupancy_gap_s", 0.0, 60.0, lo_open=True)
    if "stitch_radius" in d:
        kw["stitch_radius"] = _number(d["stitch_radius"], f"{where}.stitch_radius", 0.0, 10.0, lo_open=True)
    if "stitch_gap_s" in d:
        kw["stitch_gap_s"] = _number(d["stitch_gap_s"], f"{where}.stitch_gap_s", 0.0, 60.0, lo_open=True)
    if "direction" in d:
        kw["direction"] = _choice(d["direction"], f"{where}.direction", DIRECTIONS)
    if "heading" in d and d["heading"] is not None:
        kw["heading"] = _parse_heading(d["heading"], f"{where}.heading")
        if rtype is RuleType.INTRUSION and kw.get("trigger", "id_free") != "track":
            raise _error(f"{where}.heading needs trigger 'track' (ID-free hits have no direction)")
        if rtype is RuleType.LOITERING and kw.get("occupancy", False):
            raise _error(f"{where}.heading cannot be combined with occupancy (the occupancy timer has no direction)")
    return RuleConfig(**kw)


def parse_channel_rules(raw_channel: Mapping[str, Any], schedules: Mapping[str, ScheduleConfig], where: str, *,
                        class_groups: tuple[tuple[str, ...], ...] = DEFAULT_CLASS_GROUPS,
                        dedup_iou: float | None = 0.9) -> ChannelRulesConfig:
    """The ``zones``, ``lines`` and ``rules`` keys of one channel mapping (other keys are ignored;
    ``qsentry.common.config`` validates them) -> ChannelRulesConfig. ``where`` prefixes error
    messages (e.g. ``"channels[0]"``). ``class_groups`` and ``dedup_iou`` should come from the
    tracker configuration so that rules and tracker see the same groups. Raises ConfigError."""
    raw_channel = _mapping(raw_channel, where)
    zones: dict[str, ZoneConfig] = {}
    for k, z in enumerate(_list(raw_channel.get("zones") or [], f"{where}.zones")):
        zc = _parse_zone(z, f"{where}.zones[{k}]")
        if zc.id in zones:
            raise _error(f"{where}.zones[{k}]: duplicate zone id {zc.id!r}")
        zones[zc.id] = zc
    lines: dict[str, LineConfig] = {}
    for k, ln in enumerate(_list(raw_channel.get("lines") or [], f"{where}.lines")):
        lc = _parse_line(ln, f"{where}.lines[{k}]")
        if lc.id in lines or lc.id in zones:
            raise _error(f"{where}.lines[{k}]: duplicate id {lc.id!r} (zones and lines share ids)")
        lines[lc.id] = lc
    rules: list[RuleConfig] = []
    seen: set[str] = set()
    for k, r in enumerate(_list(raw_channel.get("rules") or [], f"{where}.rules")):
        rc = _parse_rule(r, f"{where}.rules[{k}]", zones, lines, schedules)
        if rc.id in seen:
            raise _error(f"{where}.rules[{k}]: duplicate rule id {rc.id!r}")
        seen.add(rc.id)
        rules.append(rc)
    used = sorted({r.schedule for r in rules if r.schedule is not None})
    if dedup_iou is not None:
        dedup_iou = _number(dedup_iou, f"{where}: dedup_iou", 0.0, 1.0, lo_open=True)
    return ChannelRulesConfig(zones=tuple(zones.values()), lines=tuple(lines.values()), rules=tuple(rules),
                              schedules=tuple(schedules[s] for s in used), class_groups=tuple(map(tuple, class_groups)),
                              dedup_iou=dedup_iou)


def _canonical(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, RuleType):
        return obj.value
    return obj


def ruleset_id(cfg: ChannelRulesConfig) -> str:
    """First 16 hex digits of sha256 over the canonical JSON of the channel's zones, lines, rules,
    the schedules they use, the duplicate suppression settings and ``ENGINE_VERSION``."""
    doc = {
        "engine": ENGINE_VERSION,
        "zones": [asdict(z) for z in cfg.zones],
        "lines": [asdict(ln) for ln in cfg.lines],
        "rules": [asdict(r) for r in cfg.rules],
        "schedules": [asdict(s) for s in cfg.schedules],
        "dedup": {"iou": cfg.dedup_iou, "class_groups": cfg.class_groups},
    }
    text = json.dumps(_canonical(doc), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


__all__ = [
    "ANCHORS", "DIRECTIONS", "ENGINE_VERSION", "TRIGGERS", "ChannelRulesConfig", "HeadingConfig", "LineConfig",
    "RuleConfig", "ScheduleConfig", "ZoneConfig", "parse_channel_rules", "parse_schedules", "ruleset_id",
]
