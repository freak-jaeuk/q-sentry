"""Weekly arming schedules with midnight-crossing ranges and holidays (MUST-04 AC4).

A schedule is evaluated on the wall time of each sample (``wall_s``, Unix seconds UTC) in its time
zone (default ``Asia/Seoul``). For a local date D the ranges of D are ``holiday_ranges`` when D is
listed in ``holidays``, otherwise ``daily`` plus ``weekly[weekday of D]``. Every range is half-open,
``[start, end)``. A range whose end is at or before its start crosses midnight and belongs to its
start day: ``mon: 22:00-06:00`` covers Monday 22:00 up to Tuesday 06:00, whatever Tuesday's own
ranges are (also when Tuesday is a holiday). ``00:00-24:00`` is the whole day. So at time t on
date D the schedule is active when t lies in a range of D, or before the end of a midnight-crossing
range of D - 1.

Times are local wall-clock times (``HH:MM`` or ``HH:MM:SS``; ``24:00`` only as an end). With a
daylight-saving zone the ranges follow the local clock. When the zone database (tzdata) is
missing, ``Asia/Seoul`` falls back to a fixed UTC+09:00 (Korea has no daylight saving time) and a
warning is logged once; other zone names are then rejected.
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
import re
import threading
import zoneinfo
from collections.abc import Iterable

log = logging.getLogger(__name__)

WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
DEFAULT_TZ = "Asia/Seoul"
DAY_S = 86400

# ASCII digits only (``\d`` would take other scripts' digits) and the whole string (fullmatch).
_RANGE_RE = re.compile(r"([0-9]{2}):([0-9]{2})(?::([0-9]{2}))?\s*-\s*([0-9]{2}):([0-9]{2})(?::([0-9]{2}))?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_FALLBACK_TZ = {
    "Asia/Seoul": _dt.timezone(_dt.timedelta(hours=9), "KST"),
    "UTC": _dt.timezone.utc,
}
_warned: set[str] = set()
_warn_lock = threading.Lock()


def _warn_once(key: str, msg: str, *args: object) -> None:
    with _warn_lock:
        if key in _warned:
            return
        _warned.add(key)
    log.warning(msg, *args)


def resolve_tz(name: str) -> _dt.tzinfo:
    """IANA zone by name; fixed-offset fallback for Asia/Seoul and UTC when tzdata is missing."""
    if not isinstance(name, str) or not name:
        raise ValueError("time zone must be a non-empty string")
    try:
        return zoneinfo.ZoneInfo(name)
    except zoneinfo.ZoneInfoNotFoundError:
        fallback = _FALLBACK_TZ.get(name)
        if fallback is None:
            raise ValueError(f"unknown time zone {name!r}") from None
        _warn_once(f"tz:{name}", "time zone database has no %r (tzdata missing?); using fixed %s", name, fallback)
        return fallback
    except (ValueError, OSError) as exc:  # malformed key (e.g. a path)
        raise ValueError(f"invalid time zone {name!r}: {type(exc).__name__}") from None


def parse_range(text: object) -> tuple[int, int]:
    """'HH:MM-HH:MM' or with seconds -> (start_s, end_s) seconds of the day. An end at or before the
    start means the range crosses midnight. Raises ValueError."""
    if not isinstance(text, str):
        raise ValueError(f"time range must be a string like '22:00-06:00', got {type(text).__name__}")
    m = _RANGE_RE.fullmatch(text.strip())
    if not m:
        raise ValueError(f"time range {text!r} must look like 'HH:MM-HH:MM' or 'HH:MM:SS-HH:MM:SS'")
    h0, m0, s0, h1, m1, s1 = (int(g) if g is not None else 0 for g in m.groups())
    for h, mi, s, end in ((h0, m0, s0, False), (h1, m1, s1, True)):
        if mi > 59 or s > 59 or h > 24 or (h == 24 and (mi or s)) or (h == 24 and not end):
            raise ValueError(f"time range {text!r}: invalid time of day (24:00 is allowed only as an end)")
    start = h0 * 3600 + m0 * 60 + s0
    end = h1 * 3600 + m1 * 60 + s1
    if start == end:
        raise ValueError(f"time range {text!r} is empty (start equals end; use 00:00-24:00 for a whole day)")
    return start, end


def parse_date(text: object) -> _dt.date:
    if not isinstance(text, str) or not _DATE_RE.fullmatch(text.strip()):
        raise ValueError(f"holiday {text!r} must be an ISO date like '2027-01-01'")
    try:
        return _dt.date.fromisoformat(text.strip())
    except ValueError:
        raise ValueError(f"holiday {text!r} is not a valid date") from None


def _split(ranges: Iterable[tuple[int, int]]) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
    """Ranges of one day -> (same-day parts [start, end), next-day spill-over ends [0, end))."""
    same: list[tuple[int, int]] = []
    spill: list[int] = []
    for start, end in ranges:
        if end > start:
            same.append((start, end))
        else:
            same.append((start, DAY_S))
            if end > 0:
                spill.append(end)
    return tuple(sorted(same)), tuple(sorted(spill))


class Schedule:
    """A compiled schedule (see the module docstring). Immutable after construction; ``active``
    is safe to call from any thread."""

    __slots__ = ("id", "tz", "_days", "_holiday", "_holidays")

    def __init__(self, schedule_id: str, tz: str = DEFAULT_TZ, daily: Iterable[str] = (),
                 weekly: dict[str, Iterable[str]] | None = None, holidays: Iterable[str] = (),
                 holiday_ranges: Iterable[str] = ()) -> None:
        self.id = schedule_id
        self.tz = resolve_tz(tz)
        base = [parse_range(r) for r in daily]
        weekly = weekly or {}
        for day in weekly:
            if day not in WEEKDAYS:
                raise ValueError(f"weekly: unknown weekday {day!r} (use {', '.join(WEEKDAYS)})")
        self._days = tuple(_split(base + [parse_range(r) for r in weekly.get(day, ())]) for day in WEEKDAYS)
        self._holiday = _split(parse_range(r) for r in holiday_ranges)
        self._holidays = frozenset(parse_date(d) for d in holidays)

    def _parts(self, day: _dt.date) -> tuple[tuple[tuple[int, int], ...], tuple[int, ...]]:
        return self._holiday if day in self._holidays else self._days[day.weekday()]

    def active(self, wall_s: float) -> bool:
        """Is the schedule active at ``wall_s`` (Unix seconds)? An invalid time (NaN, out of range)
        counts as active: a broken clock must not silently disarm detection (logged once)."""
        try:
            local = _dt.datetime.fromtimestamp(wall_s, self.tz)
        except (OverflowError, OSError, ValueError, TypeError):
            _warn_once(f"wall:{self.id}", "schedule %s: invalid wall time %r; treating the rule as armed", self.id,
                       wall_s)
            return True
        day = local.date()
        sod = local.hour * 3600 + local.minute * 60 + local.second + local.microsecond * 1e-6
        same, _ = self._parts(day)
        for start, end in same:
            if start <= sod < end:
                return True
        _, spill = self._parts(day - _dt.timedelta(days=1))
        for end in spill:
            if sod < end:
                return True
        return False


def wall_seconds(year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: float = 0.0,
                 tz: str = DEFAULT_TZ) -> float:
    """Unix seconds of a local wall time (helper for tests and tools)."""
    whole = int(math.floor(second))
    local = _dt.datetime(year, month, day, hour, minute, whole, int(round((second - whole) * 1e6)),
                         tzinfo=resolve_tz(tz))
    return local.timestamp()
