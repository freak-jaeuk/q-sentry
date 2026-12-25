"""Event matching of the evaluation (analysis 8.3, MUST-05 AC2).

Per GT clip (one channel), with window [w0, w1] = [-2 s, +10 s] and IoU threshold 0.3 (both
settable):

1. An alarm (``kind: alarm`` lines, first and renotify alike) *can match* a GT event when
   channel, type and zone are equal, t_on + w0 <= t <= t_on + w1, and some alarm box has
   IoU >= 0.3 with a box of the event's people at the time of the alarm boxes (``evidence_t`` or
   ``t``). Types in ``zone_only_types`` skip the box test.
2. 1:1 and chronological: GT events in (t_on, id) order each take the earliest (t, run, line)
   unmatched alarm that can match it: a true positive (TP). This is greedy, not a maximum matching.
3. Every other alarm whose ``t`` lies in an ``ignore`` span of the clip that applies to it is set
   aside (not counted). A span without ``type`` applies to every alarm; a span with ``type`` only to
   alarms of that type (and of its ``zone`` and ``event_id`` when given), so a span typed for the
   reviewed alarm keeps another rule's false alarm. Ignore spans only remove alarms that match no GT
   event: on event-free footage that is every alarm (MUST-04 AC6), and on a clip with events a
   reviewed span can never turn a TP into an FN.
4. Every other alarm is a *duplicate* when it has the type and zone of a matched GT event and lies
   in that event's duplicate interval [t_on + w0, max(t_off, t_on) + w1] (the earliest such event by
   t_on, id). The interval starts with the matching window, so an alarm that could have matched is
   never an FP only because another alarm took the event first; it runs to w1 after the event
   ends, because an incident keeps notifying while the condition holds (periodic and new-person
   re-notification, a new incident after a gap or an ID switch the incident layer did not merge)
   and an alarm may trail the condition by the latency the window allows. Duplicates need no box
   test and are counted apart: they are neither TP nor FP.
5. The remaining alarms are false positives (FP), each with a reason: ``no_gt`` (no GT event of
   this type and zone in the clip), ``window`` (outside every such event's window), and, inside a
   window, ``no_alarm_box`` (the alarm has no usable box), ``no_gt_box`` (no GT box at that time)
   or ``iou`` (boxes overlap less than the threshold; the best IoU is kept).
6. The remaining GT events are false negatives (FN). An FN that a suppressed candidate
   (candidates.jsonl, ``suppressed: true``) could have matched by the rule of 1 (window at the
   candidate's ``t``, boxes at its ``evidence_t`` or ``t``) is *explained by a suppressed record*,
   with the candidate's ``reason``; candidates are used 1:1 in the same chronological way. An FN
   that no suppressed candidate explains may then be explained, the same way and 1:1, by the merge
   evidence of an update new_person line (``inputs``; reason ``merged``), so a GT event is never
   counted twice. The report counts these FNs as ``missed_suppressed`` and, when the record's
   incident has an alarm line in the run, as ``missed_merged_into_alarm`` (MUST-05 AC2).

Matching never tests a line crossing's direction or the alarm's rule (decision P2D-09): the
protocol is one rule per (type, zone or line) per evaluation run. ``EvalConfig.directions`` only
removes, before matching, the line_crossing GT events of the other direction on the lines it
names (``gt`` module docstring), and the report warns about keys with alarms of several rules.

``evaluate`` with ``status`` (the runs' status.json, ``inputs.read_status``; decision P2D-08)
attaches to every normal clip the status entry of the run channel mapped to it by the rule of the
lines (a run-qualified mapping, then an unqualified one, then the same id): its analysed seconds
(``rules.observed / analysis_fps``), its final channel status and the exposure min(analysed,
duration_s), 0 without an entry. At most one entry over all runs may map to a clip, and a clip
that also has lines must take its entry from the run channel of those lines, the same run and the
same channel id (``InputError`` otherwise: a status.json given out of the order of the events
files, or two run channels mapped to one clip, would pair one channel's alarms with another's
hours). A mapping entry that brings a normal clip its evidence is used, also when its run
channel has no lines (an event-free run), so it is not listed in ``Evaluation.unused_mapping``.

Times compare with a 1e-6 s tolerance (the JSONL files carry 6 decimals), IoU with 1e-9. Lookups
are sorted-array searches, so a long clip costs O((alarms + events) log events), not their product.
A run channel maps to the GT clip with the same channel id unless a mapping says otherwise
(``[RUN:]CHANNEL=CLIP``; RUN is the 1-based number of the events file).
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

from .gt import (DIRECTIONS, ID_RE, LINE_CROSSING, TYPE_KEY_TEXT, TYPE_RE, Box, GroundTruth, GtClip, GtEvent,
                 IgnoreSpan, check_boxes, is_finite_number, is_type_key)
from .inputs import AlarmRecord, InputError, RunData, StatusChannel, StatusData, SuppressedRecord
from .stats import exposure_needed

EPS_T = 1e-6
EPS_IOU = 1e-9
MAX_WINDOW_S = 86400.0  # a window edge beyond a day is a typo (and keeps latency sums finite)
_RUN_RE = re.compile(r"[0-9]{1,9}")


@dataclass(frozen=True, slots=True)
class Targets:
    """AC5 gate (MUST-04 AC5): point estimate >= target and, for recall and precision, the Wilson
    lower bound >= target - margin. F1 has no interval: point estimate only."""

    recall: float = 0.90
    precision: float = 0.90
    f1: float = 0.90
    margin: float = 0.10


# kpi03: 0.90 each (KPI-03). basic_only: lower targets, precision 0.80 and F1 0.84 (a proposal,
# analysis C.12).
PROFILES: dict[str, Targets] = {
    "kpi03": Targets(),
    "basic_only": Targets(precision=0.80, f1=0.84),
}


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Evaluation settings; every default is a proposal (제안값) of analysis 8.3 / MUST-04."""

    window_s: tuple[float, float] = (-2.0, 10.0)
    iou: float = 0.3
    box_hold_s: float = 0.5
    zone_only_types: frozenset[str] = frozenset({"crowd"})
    confidence: float = 0.95
    targets: Targets = Targets()
    unit_s: float = 60.0  # specificity unit on normal clips; 0 = one unit per clip, else >= 1 s
    fa_target: float | None = 0.0125  # FA/ch·h (analysis MUST-04 AC6 example)
    specificity_target: float | None = None  # no target by default
    ac5_positives: int = 67  # positive clips per rule that MUST-04 AC5 asks for (the plan's 67; P2D-07)
    ac5_gate: bool = True  # False: the AC5 verdicts are reported but are no gate (event-free GT files)
    ac5_night_ir_clips: int = 1  # night IR positive clips the AC5 sample clause asks for (proposal; 0 = off)
    types: tuple[str, ...] = ()  # configured rule types: a row and an FA verdict even without data (P2D-06)
    strict: bool = False  # every judged gate must 'pass'; an unproven exposure is not a pass (P2D-07/08)
    directions: tuple[tuple[str, str], ...] = ()  # (line, a_to_b | b_to_a): GT filter of a one-direction run

    def __post_init__(self) -> None:
        try:
            raw = tuple(self.window_s)
        except TypeError:
            raw = ()
        w = tuple(float(x) for x in raw if is_finite_number(x))
        if len(raw) != 2 or len(w) != 2 or w[0] > w[1] or max(map(abs, w)) > MAX_WINDOW_S:
            raise ValueError(f"window must be two numbers 'before,after' within ±{MAX_WINDOW_S:g} s with "
                             f"before <= after, got {self.window_s!r}")
        object.__setattr__(self, "window_s", w)
        if isinstance(self.zone_only_types, str):
            raise ValueError("zone_only_types must be a collection of event type keys, not one string")
        object.__setattr__(self, "zone_only_types", frozenset(self.zone_only_types))
        for t in self.zone_only_types:
            if not isinstance(t, str) or not TYPE_RE.fullmatch(t):
                raise ValueError(f"zone-only type {t!r} is not an event type key ({TYPE_RE.pattern})")
        _range("iou", self.iou, 0.0, 1.0)
        _range("box_hold_s", self.box_hold_s, 0.0, 60.0)
        _range("unit_s", self.unit_s, 0.0, 86400.0)
        if 0.0 < self.unit_s < 1.0:  # a sub-second unit is meaningless and multiplies the unit count
            raise ValueError(f"unit_s must be 0 (one unit per clip) or at least 1 s, got {self.unit_s!r}")
        if not is_finite_number(self.confidence) or not 0.5 <= self.confidence < 1.0:
            raise ValueError(f"confidence must be within 0.5..1, got {self.confidence!r}")
        if not 0.5 + self.confidence / 2.0 < 1.0:  # the largest double below 1: the Wilson quantile would be at 1
            raise ValueError(f"confidence {self.confidence!r} is too close to 1 for the intervals "
                             f"(at most {math.nextafter(math.nextafter(1.0, 0.0), 0.0)!r})")
        for name in ("recall", "precision", "f1"):
            _range(f"target {name}", getattr(self.targets, name), 0.0, 1.0)
        _range("target margin", self.targets.margin, 0.0, 1.0)
        if self.fa_target is not None and not (is_finite_number(self.fa_target) and self.fa_target > 0.0):
            raise ValueError(f"FA/ch·h target must be a positive number, got {self.fa_target!r}")
        if self.fa_target is not None and not math.isfinite(exposure_needed(self.fa_target, self.confidence)):
            # the report's hours_needed (-ln(1 - confidence) / target) would be infinite
            raise ValueError(f"FA/ch·h target {self.fa_target!r} is too small: the channel-hours it needs "
                             f"(hours_needed) are beyond the float range")
        if self.specificity_target is not None:
            _range("specificity target", self.specificity_target, 0.0, 1.0)
        n = self.ac5_positives
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 1_000_000:
            raise ValueError(f"ac5_positives must be a whole number within 1..1000000, got {n!r}")
        if not isinstance(self.ac5_gate, bool):
            raise ValueError(f"ac5_gate must be true or false, got {self.ac5_gate!r}")
        m = self.ac5_night_ir_clips
        if isinstance(m, bool) or not isinstance(m, int) or not 0 <= m <= 1_000_000:
            raise ValueError(f"ac5_night_ir_clips must be a whole number within 0..1000000, got {m!r}")
        if not isinstance(self.strict, bool):
            raise ValueError(f"strict must be true or false, got {self.strict!r}")
        if isinstance(self.types, str):
            raise ValueError("types must be a collection of event type keys, not one string")
        types = tuple(self.types)
        for t in types:
            if not is_type_key(t):
                raise ValueError(f"type {t!r} is not {TYPE_KEY_TEXT}")
        object.__setattr__(self, "types", tuple(sorted(set(types))))
        dirs = self.directions.items() if isinstance(self.directions, Mapping) else self.directions
        if isinstance(dirs, str):
            raise ValueError("directions must be (line, direction) pairs, not one string")
        pairs: dict[str, str] = {}
        for item in dirs:
            if isinstance(item, str) or len(tuple(item)) != 2:
                raise ValueError(f"direction {item!r}: expected a (line, direction) pair")
            line, d = tuple(item)
            if not isinstance(line, str) or not ID_RE.fullmatch(line):
                raise ValueError(f"direction line {line!r} is not a line id ({ID_RE.pattern})")
            if d not in DIRECTIONS:
                raise ValueError(f"direction of line {line!r} must be one of {', '.join(DIRECTIONS)}, got {d!r}")
            if line in pairs:
                raise ValueError(f"line {line!r} has two directions")
            pairs[line] = d
        object.__setattr__(self, "directions", tuple(sorted(pairs.items())))


def _range(name: str, value: float, lo: float, hi: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
        raise ValueError(f"{name} must be within {lo:g}..{hi:g}, got {value!r}")


# ---------------------------------------------------------------------- results
@dataclass(frozen=True, slots=True)
class Match:
    event: GtEvent
    alarm: AlarmRecord
    iou: float | None  # best IoU (None for zone-only types)

    @property
    def latency_s(self) -> float:
        return self.alarm.t - self.event.t_on


@dataclass(frozen=True, slots=True)
class Miss:
    event: GtEvent
    suppressed: SuppressedRecord | None = None  # the suppressed candidate that could have matched
    iou: float | None = None


@dataclass(frozen=True, slots=True)
class Duplicate:
    alarm: AlarmRecord
    event: GtEvent


@dataclass(frozen=True, slots=True)
class FalseAlarm:
    alarm: AlarmRecord
    reason: str  # no_gt | window | no_alarm_box | no_gt_box | iou
    best_iou: float | None = None


@dataclass(frozen=True, slots=True)
class Ignored:
    alarm: AlarmRecord
    span: IgnoreSpan


@dataclass(slots=True)
class ClipResult:
    clip: GtClip
    sources: list[tuple[int, str]] = field(default_factory=list)  # (run, run channel) mapped here
    matches: list[Match] = field(default_factory=list)
    misses: list[Miss] = field(default_factory=list)
    duplicates: list[Duplicate] = field(default_factory=list)
    false_alarms: list[FalseAlarm] = field(default_factory=list)
    ignored: list[Ignored] = field(default_factory=list)
    # normal clips with status evidence (evaluate's ``status``); all None in declared mode
    exposure_s: float | None = None  # min(analysed_s, duration_s); 0 without an entry
    analysed_s: float | None = None  # rules.observed / analysis_fps of the mapped entry (None: no entry)
    channel_status: str | None = None  # its final channel status (None: no entry)


@dataclass(slots=True)
class Evaluation:
    config: EvalConfig
    gt: GroundTruth  # as read (the direction filter changes only the clips of ``clips``)
    runs: list[RunData]
    clips: list[ClipResult]  # in GT order
    mapping: list[tuple[int, str, str]]  # (run, run channel, clip channel) of channels with lines
    unmapped: list[tuple[int, str, int]] = field(default_factory=list)  # (run, channel, alarms) dropped
    unused_mapping: list[str] = field(default_factory=list)  # entries used by no line and no status evidence
    status: list[StatusData] = field(default_factory=list)  # the runs' status.json (exposure "status")
    exposure: str = "declared"  # "status": normal clips use the status evidence; "declared": duration_s
    direction_filter: dict[str, tuple[str, int, int]] = field(default_factory=dict)  # line: (dir, kept, dropped)


# ---------------------------------------------------------------------- geometry
def iou(a: Box, b: Box) -> float:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0.0 or iy <= 0.0:
        return 0.0
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0.0 else 0.0


# ---------------------------------------------------------------------- matching
def _box_test(ev: GtEvent, boxes: tuple[Box, ...], box_t: float, cfg: EvalConfig) -> tuple[bool, float | None]:
    if ev.type in cfg.zone_only_types:
        return True, None
    gt_boxes = ev.boxes_at(box_t, cfg.box_hold_s)
    if not gt_boxes or not boxes:
        return False, None
    best = max(iou(g, b) for g in gt_boxes for b in boxes)
    return best >= cfg.iou - EPS_IOU, best


class _Intervals:
    """GT events of one (type, zone) in (t_on, id) order with their matching windows
    [t_on + w0, t_on + w1] and duplicate intervals [t_on + w0, max(t_off, t_on) + w1] (1e-6 s
    tolerance), for O(log n) lookups."""

    def __init__(self, events: Sequence[GtEvent], cfg: EvalConfig) -> None:
        w0, w1 = cfg.window_s
        self.events = list(events)
        self.starts = [ev.t_on + w0 - EPS_T for ev in self.events]  # non-decreasing: events go by t_on
        self.window_ends = [ev.t_on + w1 + EPS_T for ev in self.events]  # non-decreasing as well
        self.reach: list[float] = []  # running maximum of the duplicate interval ends
        for ev in self.events:
            end = max(ev.t_off, ev.t_on) + w1 + EPS_T
            self.reach.append(end if not self.reach else max(self.reach[-1], end))

    def in_window(self, t: float) -> list[GtEvent]:
        """The events whose matching window holds ``t`` (a contiguous run of the list)."""
        return self.events[bisect_left(self.window_ends, t):bisect_right(self.starts, t)]

    def first_holding(self, t: float) -> GtEvent | None:
        """The first event, in (t_on, id) order, whose duplicate interval holds ``t``: among the
        events starting at or before ``t``, the first whose end reaches ``t``, which is where the
        running maximum of the ends first reaches ``t``."""
        i = bisect_left(self.reach, t)
        return self.events[i] if i < bisect_right(self.starts, t) else None


class _Groups:
    """Records of one clip by (type, zone) as (index, record), index = position in ``records``
    (already sorted by (t, run, line)), for window lookups."""

    def __init__(self, records: Sequence) -> None:
        self._items: dict[tuple[str, str], list[tuple[int, Any]]] = {}
        for i, r in enumerate(records):
            self._items.setdefault((r.type, r.zone), []).append((i, r))
        self._times = {k: [r.t for _, r in v] for k, v in self._items.items()}

    def window(self, ev: GtEvent, cfg: EvalConfig) -> list[tuple[int, Any]]:
        key = (ev.type, ev.zone)
        items = self._items.get(key)
        if not items:
            return []
        ts = self._times[key]
        lo = bisect_left(ts, ev.t_on + cfg.window_s[0] - EPS_T)
        hi = bisect_right(ts, ev.t_on + cfg.window_s[1] + EPS_T)
        return items[lo:hi]


def match_clip(clip: GtClip, alarms: Sequence[AlarmRecord], suppressed: Sequence[SuppressedRecord],
               config: EvalConfig, sources: Sequence[tuple[int, str]] = ()) -> ClipResult:
    """Match the alarms and suppressed records (candidates and update-line merge evidence, told
    apart by ``SuppressedRecord.source``) of one clip's channel against its GT events."""
    res = ClipResult(clip, list(sources))
    ordered = sorted(alarms, key=lambda a: a.order)
    events = sorted(clip.events, key=lambda e: (e.t_on, e.id))
    groups = _Groups(ordered)
    taken: set[int] = set()
    matched: set[str] = set()
    for ev in events:
        for i, a in groups.window(ev, config):
            if i in taken:
                continue
            ok, best = _box_test(ev, a.boxes, a.box_t, config)
            if ok:
                taken.add(i)
                matched.add(ev.id)
                res.matches.append(Match(ev, a, best))
                break
    pools = [(_Groups(sorted((s for s in suppressed if s.source != "events"), key=lambda s: s.order)), set()),
             (_Groups(sorted((s for s in suppressed if s.source == "events"), key=lambda s: s.order)), set())]
    for ev in events:  # suppressed candidates first, then update-line merge evidence (step 6)
        if ev.id in matched:
            continue
        miss = Miss(ev)
        for sgroups, used in pools:
            if miss.suppressed is not None:
                break
            for i, s in sgroups.window(ev, config):
                if i in used:
                    continue
                ok, best = _box_test(ev, s.boxes, s.box_t, config)
                if ok:
                    used.add(i)
                    miss = Miss(ev, s, best)
                    break
        res.misses.append(miss)
    by_key: dict[tuple[str, str], list[GtEvent]] = {}
    for ev in events:
        by_key.setdefault((ev.type, ev.zone), []).append(ev)
    every = {k: _Intervals(v, config) for k, v in by_key.items()}
    matched_only = {k: _Intervals([ev for ev in v if ev.id in matched], config) for k, v in by_key.items()}
    for i, a in enumerate(ordered):
        if i in taken:
            continue
        span = clip.ignored(a.t, a.type, a.zone, a.event_id)
        if span is not None:
            res.ignored.append(Ignored(a, span))
            continue
        key = (a.type, a.zone)
        of = matched_only[key].first_holding(a.t) if key in matched_only else None
        if of is not None:
            res.duplicates.append(Duplicate(a, of))
        else:
            reason, best = _fp_reason(a, every.get(key), config)
            res.false_alarms.append(FalseAlarm(a, reason, best))
    return res


def _fp_reason(a: AlarmRecord, same: _Intervals | None, cfg: EvalConfig) -> tuple[str, float | None]:
    if same is None:
        return "no_gt", None
    inside = same.in_window(a.t)
    if not inside:
        return "window", None
    if not a.boxes:
        return "no_alarm_box", None
    best: float | None = None
    for ev in inside:
        _, b = _box_test(ev, a.boxes, a.box_t, cfg)
        if b is not None:
            best = b if best is None else max(best, b)
    if best is None:
        return "no_gt_box", None
    return "iou", best


# ---------------------------------------------------------------------- runs -> clips
def parse_mapping(items: Iterable[str]) -> dict[tuple[int | None, str], str]:
    """``[RUN:]CHANNEL=CLIP`` entries (RUN: 1-based events file number; without it the entry
    applies to that channel in every run)."""
    out: dict[tuple[int | None, str], str] = {}
    for item in items:
        left, sep, clip = str(item).partition("=")
        run: int | None = None
        if ":" in left:
            run_text, _, left = left.partition(":")
            if not _RUN_RE.fullmatch(run_text) or int(run_text) < 1:
                raise InputError(f"--map {item!r}: RUN must be a run number >= 1")
            run = int(run_text)
        if not sep or not ID_RE.fullmatch(left) or not ID_RE.fullmatch(clip):
            raise InputError(f"--map {item!r}: expected [RUN:]CHANNEL=CLIP with ids matching {ID_RE.pattern}")
        if (run, left) in out:
            raise InputError(f"--map {item!r}: channel {left!r} is mapped twice")
        out[(run, left)] = clip
    return out


def filter_directions(gt_clips: Sequence[GtClip], directions: Sequence[tuple[str, str]]
                      ) -> tuple[list[GtClip], dict[str, tuple[str, int, int]]]:
    """The clips without the line_crossing events of the other direction on the lines of
    ``directions`` (``InputError`` when such an event records no direction), and per line
    (direction, kept, dropped)."""
    want = dict(directions)
    if not want:
        return list(gt_clips), {}
    kept = {line: 0 for line in want}
    dropped = {line: 0 for line in want}
    out = []
    for c in gt_clips:
        events = []
        for e in c.events:
            if e.type == LINE_CROSSING and e.zone in want:
                if e.direction is None:
                    raise InputError(f"--direction needs every {LINE_CROSSING} event on line {e.zone} to record its "
                                     f"direction: event {e.id}")
                if e.direction != want[e.zone]:
                    dropped[e.zone] += 1
                    continue
                kept[e.zone] += 1
            events.append(e)
        out.append(c if len(events) == len(c.events) else replace(c, events=tuple(events)))
    return out, {line: (want[line], kept[line], dropped[line]) for line in sorted(want)}


def evaluate(gt: GroundTruth, runs: Sequence[RunData], config: EvalConfig | None = None,
             mapping: Mapping[tuple[int | None, str], str] | None = None, *,
             allow_unmapped: bool = False, status: Sequence[StatusData] | None = None) -> Evaluation:
    """Match every run channel's alarms against its GT clip (``GtError``/``InputError`` on
    inconsistent input: missing person boxes, unknown mapping targets, two run channels on one
    clip, or a run channel with alarms but no clip unless ``allow_unmapped``). ``status``: one
    status.json per run (``StatusData.run`` = the run numbers), the exposure evidence of the
    normal clips (module docstring; ``InputError`` when a clip's lines and its evidence come from
    different run channels); None keeps the declared ``duration_s``."""
    cfg = config if config is not None else EvalConfig()
    check_boxes(gt, cfg.zone_only_types)
    mapping = dict(mapping or {})
    gt_clips, direction_filter = filter_directions(gt.clips, cfg.directions)
    clips = {c.channel: c for c in gt_clips}
    numbers = {r.run for r in runs}
    if len(numbers) != len(runs):
        raise InputError("run numbers must be unique")
    if status is not None and sorted(s.run for s in status) != sorted(numbers):
        raise InputError(f"{len(runs)} events file(s) but {len(status)} status file(s); give one status.json per "
                         f"events file, in the same order")
    for (run, ch), target in mapping.items():
        entry = f"{'' if run is None else f'{run}:'}{ch}={target}"
        if run is not None and run not in numbers:
            raise InputError(f"--map {entry}: there is no run {run} (runs: {sorted(numbers)})")
        if target not in clips:
            raise InputError(f"--map {entry}: no GT clip has channel {target!r}")
    owner: dict[str, tuple[int, str]] = {}
    resolved: list[tuple[int, str, str]] = []
    unmapped: list[tuple[int, str, int]] = []
    used_keys: set[tuple[int | None, str]] = set()
    alarms: dict[str, list[AlarmRecord]] = {c: [] for c in clips}
    suppressed: dict[str, list[SuppressedRecord]] = {c: [] for c in clips}
    for r in sorted(runs, key=lambda r: r.run):
        run_alarms: dict[str, list[AlarmRecord]] = {}  # by channel, in file order (one pass per run)
        for a in r.alarms:
            run_alarms.setdefault(a.channel, []).append(a)
        run_suppressed: dict[str, list[SuppressedRecord]] = {}
        for s in (*r.suppressed, *r.merge_updates):
            run_suppressed.setdefault(s.channel, []).append(s)
        for ch in r.channels():
            key = (r.run, ch) if (r.run, ch) in mapping else (None, ch)
            target = mapping.get(key)
            if target is not None:
                used_keys.add(key)
            elif ch in clips:
                target = ch
            n_alarms = len(run_alarms.get(ch, ()))
            if target is None:
                if n_alarms and not allow_unmapped:
                    raise InputError(f"run {r.run} ({r.events_path}) channel {ch!r} has {n_alarms} alarm(s) but no GT "
                                     f"clip; add the clip, map it with --map {r.run}:{ch}=CLIP, "
                                     f"or allow unmapped channels")
                unmapped.append((r.run, ch, n_alarms))
                continue
            if target in owner:
                o_run, o_ch = owner[target]
                raise InputError(f"GT clip {target!r} would get run {o_run} channel {o_ch!r} and run {r.run} channel "
                                 f"{ch!r}; map them to different clips with --map RUN:CHANNEL=CLIP")
            owner[target] = (r.run, ch)
            resolved.append((r.run, ch, target))
            alarms[target].extend(run_alarms.get(ch, ()))
            suppressed[target].extend(run_suppressed.get(ch, ()))
    sources: dict[str, list[tuple[int, str]]] = {c: [] for c in clips}
    for run, ch, target in resolved:
        sources[target].append((run, ch))
    results = [match_clip(c, alarms[c.channel], suppressed[c.channel], cfg, sources[c.channel]) for c in gt_clips]
    if status is not None:
        evidence = _status_evidence(status, mapping, clips, used_keys)
        for res in results:
            if res.clip.normal:
                run, entry = evidence.get(res.clip.channel, (None, None))
                if entry is None:
                    res.exposure_s = 0.0
                else:
                    lines = owner.get(res.clip.channel)  # (run, run channel) of the clip's lines
                    if lines is not None and lines != (run, entry.channel_id):
                        raise InputError(f"clip {res.clip.channel} has its lines from run {lines[0]} channel "
                                         f"{lines[1]!r} but its status evidence from run {run} channel "
                                         f"{entry.channel_id!r}; give each run's status.json in the same order as "
                                         f"its events file, or use --map")
                    res.analysed_s = entry.analysed_s
                    res.channel_status = entry.status
                    res.exposure_s = min(entry.analysed_s, res.clip.duration_s)
    unused = sorted(f"{'' if k[0] is None else f'{k[0]}:'}{k[1]}={v}" for k, v in mapping.items() if k not in used_keys)
    return Evaluation(cfg, gt, list(runs), results, resolved, unmapped, unused,
                      status=sorted(status or (), key=lambda s: s.run),
                      exposure="declared" if status is None else "status", direction_filter=direction_filter)


def _status_evidence(status: Sequence[StatusData], mapping: Mapping[tuple[int | None, str], str],
                     clips: Mapping[str, GtClip], used_keys: set[tuple[int | None, str]]
                     ) -> dict[str, tuple[int, StatusChannel]]:
    """The run number and status entry of each normal clip, mapped like the lines (``InputError``
    when entries of several run channels map to one clip). A mapping entry that brings a normal
    clip its evidence is added to ``used_keys`` (it is used, also for a run channel without lines)."""
    out: dict[str, tuple[int, StatusChannel]] = {}
    for s in sorted(status, key=lambda s: s.run):
        for entry in s.channels:
            ch = entry.channel_id
            key = (s.run, ch) if (s.run, ch) in mapping else (None, ch)
            target = mapping.get(key)
            if target is None and ch in clips:
                target = ch
            if target is None or not clips[target].normal:
                continue
            if target in out:
                raise InputError(f"clip {target} has status evidence from several runs; give --map")
            out[target] = (s.run, entry)
            if key in mapping:
                used_keys.add(key)
    return out
