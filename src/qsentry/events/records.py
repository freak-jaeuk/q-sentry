"""Field formatting for candidates.jsonl and events.jsonl.

Every function is deterministic: times are formatted with integer arithmetic, floats are rounded
the same way as results.jsonl (media times 6 decimals, boxes 1 decimal), and values that are not
finite numbers become ``null`` so that the writer never emits ``NaN`` (which is not JSON).
"""

from __future__ import annotations

import datetime as _dt
import math
import re
from typing import Any, Iterable, Sequence

from ..common.types import ProductClass

_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
_CLASS_LABELS = {int(c): c.label for c in ProductClass}
_UNSAFE = re.compile(r"[^A-Za-z0-9_.\-]")


def iso_ms(ns: int | None) -> str | None:
    """UTC ISO 8601 with milliseconds and 'Z' (``2026-11-26T07:19:33.248Z``) from Unix ns."""
    if ns is None:
        return None
    try:
        sec, rem = divmod(int(ns), 1_000_000_000)
        t = _EPOCH + _dt.timedelta(seconds=sec)
    except (OverflowError, ValueError, TypeError):
        return None
    return f"{t:%Y-%m-%dT%H:%M:%S}.{rem // 1_000_000:03d}Z"


def utc_day(ns: int | None) -> str:
    """``YYYYMMDD`` (UTC) of Unix ns; the epoch day when the time is unknown or out of range."""
    try:
        t = _EPOCH + _dt.timedelta(seconds=int(ns) // 1_000_000_000)
    except (OverflowError, ValueError, TypeError):
        t = _EPOCH
    return f"{t:%Y%m%d}"


def num(value: Any, digits: int) -> float | None:
    """Rounded float, or None for None and values that are not finite numbers."""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def box_list(boxes: Iterable[Sequence[float]]) -> list[list[float | None]]:
    return [[num(v, 1) for v in b] for b in boxes]


def class_labels(classes: Iterable[int]) -> list[str]:
    out = []
    for c in classes:
        try:
            out.append(_CLASS_LABELS.get(int(c), str(int(c))))
        except (TypeError, ValueError):
            out.append(str(c))
    return out


def box_labels(boxes: Sequence, classes: Sequence) -> tuple[str, ...]:
    """Labels aligned with the boxes (empty strings when the classes do not line up)."""
    if len(classes) == len(boxes):
        return tuple(class_labels(classes))
    return tuple("" for _ in boxes)


def enum_text(value: Any) -> Any:
    """``Enum.value`` for enums, the value itself otherwise (tolerates plain strings)."""
    return getattr(value, "value", value)


def safe_component(text: str, max_len: int = 64) -> str:
    """A single file-name component: ASCII letters, digits, '_', '.', '-' only, no leading dot
    (so never '.' or '..'), at most ``max_len`` characters, never empty."""
    s = _UNSAFE.sub("_", str(text))[:max_len]
    if not s:
        return "_"
    if s.startswith("."):
        s = "_" + s[1:]
    return s
