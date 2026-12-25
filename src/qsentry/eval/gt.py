"""Ground truth of the event-level evaluation (analysis 8.3, MUST-13 AC3, MUST-04 AC5/AC6).

File format: one JSON object, UTF-8. Times are media seconds on the channel's timeline, the same
values as ``t`` in results.jsonl and events.jsonl (PTS seconds; 0 at the first frame of a typical
MP4 file). Boxes are source-frame pixels ``[x1, y1, x2, y2]``, like the alarm boxes. Example
(comments are not JSON)::

    {
      "version": 1,
      "clips": [
        {
          "channel": "clip001",             # channel id of the clip in the runs (or use --map)
          "source": "example/clip001.mp4",  # optional, free text, shown in the report
          "duration_s": 60.0,               # clip length (hours and specificity units of normal clips)
          "start_s": 0.0,                   # optional: media time of the first frame (default 0)
          "normal": false,                  # true: an event-free clip; it must not have events
          "conditions": {"time": "night_ir", "weather": "rain", "distance": "far"},
          "events": [
            {
              "id": "clip001-1",            # unique in the file
              "type": "intrusion",          # event type key, as in events.jsonl
              "zone": "fence",              # zone or line id of the rule, as in events.jsonl
              "t_on": 12.4,                 # when the rule condition holds (below)
              "t_off": 18.0,                # when it stops holding (>= t_on)
              "onset_t": 2.4,               # optional; loitering: the zone entry
              "boxes": [                    # samples of the person's box
                {"t": 10.4, "box": [100, 200, 160, 380]},
                {"t": 14.4, "box": [300, 210, 362, 392]}
              ]
            }
          ],
          "ignore": [{"t0": 100.0, "t1": 160.0, "note": "review: a real intrusion",
                      "type": "intrusion"}]              # optional scope: type, zone, event_id
        }
      ]
    }

``conditions`` (each key optional): time ``day`` | ``night_ir``; weather ``clear`` | ``rain`` |
``fog``; distance ``near`` | ``mid`` | ``far`` (MUST-13 AC3 breakdowns).

``t_on`` is the time the rule condition holds (8.3): intrusion, the first frame whose reference
point is inside the zone; loitering, zone entry + T (the zone's dwell threshold, default 10 s) with
the entry in ``onset_t``; line crossing, the crossing frame. ``t_off`` is when the condition ends
(the person leaves the zone); it bounds the duplicate interval of the event.

``direction`` (line_crossing events only, optional): the crossing direction, ``a_to_b`` or
``b_to_a``, as the product names the sides of a line (decision P2D-09; annotators record it). The
matching never tests it; ``EvalConfig.directions`` (``--direction LINE=DIR``) keeps, per line,
only the events of one direction for a run of a one-direction rule, and then every line_crossing
event on that line must record its direction. Any other type or value is an error.

Person boxes: ``{t, box}`` samples, linearly interpolated between samples. Before the first or
after the last sample the nearest sample is used up to ``hold_s`` (0.5 s) away; beyond that the
person has no box. Sample the person over the whole matching window (t_on - 2 s to t_on + 10 s)
or while visible. Several people in one event: give each sample a ``"person"`` key; samples are
grouped by it and an alarm box may overlap any of them. Zone-only types (matched by zone and time
alone, e.g. crowd; ``EvalConfig.zone_only_types``) need no boxes; every other event needs at
least one sample (checked by :func:`check_boxes`).

``ignore``: reviewed spans whose alarms are not counted at all (MUST-04 AC6: an alarm on
event-free footage that review found to be a real event is removed; ``note`` is the review
record). Only alarms that match no GT event are removed, so on a clip with events a span never
turns a true positive into a miss. A span may be scoped to the reviewed alarm: ``type`` (an event
type key) limits it to alarms of that type, and ``zone`` and ``event_id`` (the reviewed alarm's
incident) narrow a typed span further (they need ``type``). A span without ``type`` applies to
every alarm, as before. On normal clips a span's time is taken out of the channel-hours, and
specificity units overlapping it are dropped, for the types it applies to: a typed span only for
its type (hours and units are per channel and type, so also when it names a zone or event_id), a
span without type for every type and for the all-types block, which uses only spans without type.
A span narrowed by ``zone`` or ``event_id`` sets aside only the reviewed alarms, so it keeps the
units (and their time) that hold a false alarm of its type it did not set aside
(``report._exposure_spans``).

Validation is strict: unknown keys are rejected (a typo would silently change the evaluation),
except keys starting with ``x_`` (free annotations, ignored); so are JSON NaN/Infinity, numbers
beyond the float range, repeated keys, booleans or strings in number fields, ids that the product
would not accept (the whole string must match: ``"fence\\n"`` is not ``"fence"``), the type key
``"all"`` (it names the all-types total of the report, ``gates.fa["all"]``; events and ignore
spans alike) and a ``duration_s`` below 1 ms (``MIN_DURATION_S``: one false alarm on a shorter
clip could make the FA rate infinite) or above 1e9 s.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..common.masking import mask_text, safe_exc

Box = tuple[float, float, float, float]

GT_VERSION = 1
HOLD_S = 0.5  # nearest-sample hold outside the sampled range
CONDITIONS: dict[str, tuple[str, ...]] = {
    "time": ("day", "night_ir"),
    "weather": ("clear", "rain", "fog"),
    "distance": ("near", "mid", "far"),
}
# Use fullmatch with these: with match, '$' also matches before a trailing newline.
ID_RE = re.compile(r"[A-Za-z0-9_.\-]{1,64}")  # channel and zone ids (as in common/config, rules/config)
TYPE_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")  # event type keys (see is_type_key)
TOTAL_KEY = "all"  # the all-types total in gates.fa (decision P2D-06): no event type may use it
TYPE_KEY_TEXT = f"an event type key matching {TYPE_RE.pattern}, other than '{TOTAL_KEY}' (the all-types total)"
_EVENT_ID_RE = re.compile(r"[^\x00-\x1f\x7f]{1,128}")  # printable, one line
_EPS_T = 1e-6  # media times are written with 6 decimals
LINE_CROSSING = "line_crossing"  # the only event type that records a direction
DIRECTIONS = ("a_to_b", "b_to_a")  # crossing directions (as rules/config names the sides of a line)
MAX_DURATION_S = 1e9  # about 31.7 years: keeps channel-hour sums and unit counts finite
MIN_DURATION_S = 0.001  # 1 ms: a shorter clip is a typo, and its FA rate could overflow to infinity


class GtError(ValueError):
    """Invalid ground truth; the message names the JSON path."""


def is_type_key(value: Any) -> bool:
    """An event type key: a string matching ``TYPE_RE`` that is not ``TOTAL_KEY`` ("all" names the
    all-types total of the report, ``gates.fa["all"]``, so a type of that name would collide)."""
    return isinstance(value, str) and TYPE_RE.fullmatch(value) is not None and value != TOTAL_KEY


@dataclass(frozen=True, slots=True)
class PersonTrack:
    """Box samples of one person, sorted by time."""

    name: str
    times: tuple[float, ...]
    boxes: tuple[Box, ...]

    def box_at(self, t: float, hold_s: float = HOLD_S) -> Box | None:
        ts = self.times
        if t <= ts[0]:
            return self.boxes[0] if ts[0] - t <= hold_s + _EPS_T else None
        if t >= ts[-1]:
            return self.boxes[-1] if t - ts[-1] <= hold_s + _EPS_T else None
        i = bisect_right(ts, t)  # ts[i - 1] <= t < ts[i]
        a, b = self.boxes[i - 1], self.boxes[i]
        if ts[i - 1] == t:
            return a
        f = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
        return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2]),
                a[3] + f * (b[3] - a[3]))


@dataclass(frozen=True, slots=True)
class GtEvent:
    id: str
    type: str
    zone: str
    t_on: float
    t_off: float
    onset_t: float | None = None
    persons: tuple[PersonTrack, ...] = ()
    direction: str | None = None  # line_crossing only: a_to_b | b_to_a (None: not recorded)

    @property
    def has_boxes(self) -> bool:
        return bool(self.persons)

    def boxes_at(self, t: float, hold_s: float = HOLD_S) -> list[Box]:
        """Boxes of the event's people at media time ``t`` (people without a box then are left out)."""
        out = []
        for p in self.persons:
            b = p.box_at(t, hold_s)
            if b is not None:
                out.append(b)
        return out


@dataclass(frozen=True, slots=True)
class IgnoreSpan:
    t0: float
    t1: float
    note: str
    type: str | None = None  # None: every type (and then zone and event_id are None too)
    zone: str | None = None
    event_id: str | None = None  # the reviewed alarm's incident

    def contains(self, t: float) -> bool:
        return self.t0 - _EPS_T <= t <= self.t1 + _EPS_T

    def applies(self, type: str | None, zone: str | None = None, event_id: str | None = None) -> bool:
        """Does the span cover an alarm of this type, zone and event id (every key it sets is equal)?"""
        return ((self.type is None or self.type == type) and (self.zone is None or self.zone == zone)
                and (self.event_id is None or self.event_id == event_id))

    def counts_for(self, type: str | None) -> bool:
        """Does the span remove normal-footage time and units of ``type`` (None: the all-types block)?
        A span narrowed by zone or event_id keeps the units that hold a false alarm of the type
        (``report._exposure_spans``)."""
        return self.type is None or self.type == type


@dataclass(frozen=True, slots=True)
class GtClip:
    channel: str
    duration_s: float
    normal: bool
    conditions: tuple[tuple[str, str], ...] = ()  # (key, value) in CONDITIONS order
    events: tuple[GtEvent, ...] = ()
    ignore: tuple[IgnoreSpan, ...] = ()
    start_s: float = 0.0
    source: str | None = None

    def condition(self, key: str) -> str | None:
        for k, v in self.conditions:
            if k == key:
                return v
        return None

    def ignored(self, t: float, type: str | None = None, zone: str | None = None,
                event_id: str | None = None) -> IgnoreSpan | None:
        """The first span that holds ``t`` and applies to an alarm of this type, zone and event id
        (spans without type apply to every alarm)."""
        for s in self.ignore:
            if s.contains(t) and s.applies(type, zone, event_id):
                return s
        return None


@dataclass(frozen=True, slots=True)
class GroundTruth:
    clips: tuple[GtClip, ...]
    path: str | None = None  # file it was read from (report provenance)
    sha256: str | None = None  # of the file bytes

    @property
    def event_count(self) -> int:
        return sum(len(c.events) for c in self.clips)


# ---------------------------------------------------------------------- loading
def load_gt(path: str | Path) -> GroundTruth:
    """Read and validate a ground-truth file (``GtError`` on any problem)."""
    try:
        raw = Path(path).read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise GtError(f"cannot read ground truth {path}: {safe_exc(exc)}") from None
    try:
        data = json.loads(text, object_pairs_hook=_no_repeated_keys, parse_constant=_no_constant)
    except (ValueError, RecursionError) as exc:
        raise GtError(f"ground truth {path} is not valid JSON: {mask_text(str(exc))}") from None
    gt = parse_gt(data)
    return GroundTruth(gt.clips, path=str(path), sha256=hashlib.sha256(raw).hexdigest())


class _JsonValueError(ValueError):
    pass


def _no_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _JsonValueError(f"repeated key {k!r}")
        out[k] = v
    return out


def _no_constant(name: str) -> Any:
    raise _JsonValueError(f"{name} is not a number")


def parse_gt(data: Any) -> GroundTruth:
    """Validate a decoded ground-truth document (``GtError`` naming the JSON path)."""
    _obj(data, "ground truth", required=("clips",), optional=("version",))
    if "version" in data and (_is_bool(data["version"]) or data["version"] != GT_VERSION):
        raise GtError(f"version: only {GT_VERSION} is supported")
    clips_raw = data["clips"]
    if not isinstance(clips_raw, list) or not clips_raw:
        raise GtError("clips: expected a non-empty list")
    clips = []
    channels: set[str] = set()
    event_ids: set[str] = set()
    for i, raw in enumerate(clips_raw):
        clip = _clip(raw, f"clips[{i}]", event_ids)
        if clip.channel in channels:
            raise GtError(f"clips[{i}].channel: {clip.channel!r} is used by another clip")
        channels.add(clip.channel)
        clips.append(clip)
    return GroundTruth(tuple(clips))


def check_boxes(gt: GroundTruth, zone_only_types: Iterable[str]) -> None:
    """Every event of a box-matched type must have person boxes (``GtError`` otherwise)."""
    zone_only = set(zone_only_types)
    for i, clip in enumerate(gt.clips):
        for j, ev in enumerate(clip.events):
            if ev.type not in zone_only and not ev.has_boxes:
                raise GtError(f"clips[{i}].events[{j}] ({ev.id}): type {ev.type!r} is matched by person box, "
                              f"but the event has no boxes (add boxes or treat the type as zone-only)")


def _clip(raw: Any, where: str, event_ids: set[str]) -> GtClip:
    _obj(raw, where, required=("channel", "duration_s"),
         optional=("source", "start_s", "normal", "conditions", "events", "ignore"))
    channel = _ident(raw["channel"], f"{where}.channel")
    duration = _number(raw["duration_s"], f"{where}.duration_s")
    if not MIN_DURATION_S <= duration <= MAX_DURATION_S:
        raise GtError(f"{where}.duration_s: must be > 0 (at least {MIN_DURATION_S:g} s) and at most "
                      f"{MAX_DURATION_S:g} s (clip {channel})")
    start = _number(raw.get("start_s", 0.0), f"{where}.start_s")
    source = raw.get("source")
    if source is not None and not isinstance(source, str):
        raise GtError(f"{where}.source: expected a string")
    normal = raw.get("normal", False)
    if not isinstance(normal, bool):
        raise GtError(f"{where}.normal: expected true or false")
    events_raw = raw.get("events", [])
    if not isinstance(events_raw, list):
        raise GtError(f"{where}.events: expected a list")
    if normal and events_raw:
        raise GtError(f"{where}: a normal (event-free) clip cannot have events")
    if not normal and not events_raw:
        raise GtError(f"{where}: no events; mark an event-free clip with \"normal\": true")
    events = []
    for j, ev_raw in enumerate(events_raw):
        ev = _event(ev_raw, f"{where}.events[{j}]")
        if ev.id in event_ids:
            raise GtError(f"{where}.events[{j}].id: {ev.id!r} is used by another event")
        event_ids.add(ev.id)
        events.append(ev)
    ignore_raw = raw.get("ignore", [])
    if not isinstance(ignore_raw, list):
        raise GtError(f"{where}.ignore: expected a list")
    ignore = tuple(_ignore(x, f"{where}.ignore[{k}]") for k, x in enumerate(ignore_raw))
    return GtClip(channel=channel, duration_s=duration, normal=normal,
                  conditions=_conditions(raw.get("conditions"), where), events=tuple(events), ignore=ignore,
                  start_s=start, source=source)


def _conditions(raw: Any, where: str) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    _obj(raw, f"{where}.conditions", required=(), optional=tuple(CONDITIONS))
    out = []
    for key, allowed in CONDITIONS.items():
        if key in raw:
            value = raw[key]
            if not isinstance(value, str) or value not in allowed:
                raise GtError(f"{where}.conditions.{key}: expected one of {', '.join(allowed)}")
            out.append((key, value))
    return tuple(out)


def _event(raw: Any, where: str) -> GtEvent:
    _obj(raw, where, required=("id", "type", "zone", "t_on", "t_off"), optional=("onset_t", "boxes", "direction"))
    ev_id = raw["id"]
    if not isinstance(ev_id, str) or not ev_id.strip() or not _EVENT_ID_RE.fullmatch(ev_id):
        raise GtError(f"{where}.id: expected a non-empty one-line string of at most 128 characters")
    typ = raw["type"]
    if not is_type_key(typ):
        raise GtError(f"{where}.type: expected {TYPE_KEY_TEXT}")
    zone = _ident(raw["zone"], f"{where}.zone")
    t_on = _number(raw["t_on"], f"{where}.t_on")
    t_off = _number(raw["t_off"], f"{where}.t_off")
    if t_off < t_on:
        raise GtError(f"{where}.t_off: must be >= t_on")
    onset = raw.get("onset_t")
    if onset is not None:
        onset = _number(onset, f"{where}.onset_t")
        if onset > t_on + _EPS_T:
            raise GtError(f"{where}.onset_t: must be <= t_on (loitering: entry, t_on = entry + T)")
    direction = None
    if "direction" in raw:
        if typ != LINE_CROSSING:
            raise GtError(f"{where}.direction: only {LINE_CROSSING} events record a direction (type {typ!r})")
        direction = raw["direction"]
        if not isinstance(direction, str) or direction not in DIRECTIONS:
            raise GtError(f"{where}.direction: expected one of {', '.join(DIRECTIONS)}")
    boxes_raw = raw.get("boxes", [])
    if boxes_raw is None:
        boxes_raw = []
    if not isinstance(boxes_raw, list):
        raise GtError(f"{where}.boxes: expected a list of {{t, box}} samples")
    per: dict[str, dict[float, Box]] = {}
    for k, s in enumerate(boxes_raw):
        sw = f"{where}.boxes[{k}]"
        _obj(s, sw, required=("t", "box"), optional=("person",))
        t = _number(s["t"], f"{sw}.t")
        box = _box(s["box"], f"{sw}.box")
        person = s.get("person", "")
        if not isinstance(person, str):
            raise GtError(f"{sw}.person: expected a string")
        samples = per.setdefault(person, {})
        if t in samples:
            raise GtError(f"{sw}.t: a second sample at t={t:g} for the same person")
        samples[t] = box
    persons = tuple(PersonTrack(name, tuple(sorted(s)), tuple(s[t] for t in sorted(s)))
                    for name, s in sorted(per.items()))
    return GtEvent(id=ev_id, type=typ, zone=zone, t_on=t_on, t_off=t_off, onset_t=onset, persons=persons,
                   direction=direction)


def _ignore(raw: Any, where: str) -> IgnoreSpan:
    _obj(raw, where, required=("t0", "t1", "note"), optional=("type", "zone", "event_id"))
    t0 = _number(raw["t0"], f"{where}.t0")
    t1 = _number(raw["t1"], f"{where}.t1")
    if t1 < t0:
        raise GtError(f"{where}.t1: must be >= t0")
    note = raw["note"]
    if not isinstance(note, str) or not note.strip():
        raise GtError(f"{where}.note: the review record is required (non-empty string)")
    typ = raw.get("type")
    if typ is not None and not is_type_key(typ):
        raise GtError(f"{where}.type: expected {TYPE_KEY_TEXT}")
    zone = None if raw.get("zone") is None else _ident(raw["zone"], f"{where}.zone")
    event_id = raw.get("event_id")
    if event_id is not None and (not isinstance(event_id, str) or not event_id.strip()
                                 or not _EVENT_ID_RE.fullmatch(event_id)):
        raise GtError(f"{where}.event_id: expected a non-empty one-line string of at most 128 characters")
    if typ is None and (zone is not None or event_id is not None):
        raise GtError(f"{where}: 'zone' and 'event_id' narrow a typed span; add the reviewed alarm's 'type'")
    return IgnoreSpan(t0, t1, note, typ, zone, event_id)


# ---------------------------------------------------------------------- field helpers
def _obj(raw: Any, where: str, required: tuple[str, ...], optional: tuple[str, ...]) -> None:
    if not isinstance(raw, dict):
        raise GtError(f"{where}: expected an object")
    for key in required:
        if key not in raw:
            raise GtError(f"{where}: missing '{key}'")
    allowed = set(required) | set(optional)
    for key in raw:
        if key not in allowed and not str(key).startswith("x_"):
            raise GtError(f"{where}: unknown key {key!r} (free annotations need an 'x_' prefix)")


def _is_bool(v: Any) -> bool:
    return isinstance(v, bool)


def is_finite_number(v: Any) -> bool:
    """A JSON number (not a boolean) that is finite as a float; JSON integers have no size limit,
    and one beyond the float range would make ``math.isfinite`` raise OverflowError."""
    if _is_bool(v) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _number(v: Any, where: str) -> float:
    if not is_finite_number(v):
        raise GtError(f"{where}: expected a finite number")
    return float(v)


def _ident(v: Any, where: str) -> str:
    if not isinstance(v, str) or not ID_RE.fullmatch(v):
        raise GtError(f"{where}: expected an id matching {ID_RE.pattern}")
    return v


def _box(v: Any, where: str) -> Box:
    if not isinstance(v, list) or len(v) != 4:
        raise GtError(f"{where}: expected [x1, y1, x2, y2]")
    x1, y1, x2, y2 = (_number(x, where) for x in v)
    if not (x2 > x1 and y2 > y1):
        raise GtError(f"{where}: need x2 > x1 and y2 > y1")
    return (x1, y1, x2, y2)
