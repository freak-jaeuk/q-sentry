"""Metrics and report of the evaluation (analysis 8.3 '지표', MUST-13 AC3, MUST-04 AC5/AC6).

Per event type, never averaged across types (a type's row holds all rules of that type together:
evaluate one rule per (type, zone or line) per run, ``inputs.multi_rule_keys`` lists the keys whose
alarms carry several rule ids):

* TP, FP, FN, duplicates; recall TP/(TP+FN), precision TP/(TP+FP), F1 2TP/(2TP+FP+FN); Wilson
  intervals of recall and precision; the AC5 gate (``matching.Targets``), per type
  ``{recall, precision, f1, sample, hard_negatives, overall}`` (decision P2D-07): recall and
  precision are "n/a" without a denominator, "fail" when the point estimate misses the target,
  "insufficient" when it meets it but the Wilson lower bound is below target - margin, else
  "pass"; f1 is "n/a", "fail" or "pass"; sample is "pass" when the type has at least
  ``EvalConfig.ac5_positives`` positive clips (clips with a GT event of the type) and at least
  ``ac5_night_ir_clips`` of them night IR, else "insufficient"; hard_negatives is always
  "unverified" (the GT cannot mark them); overall is "fail" if recall, precision or f1 failed, else
  "n/a" if one of them is "n/a", else "insufficient" if recall, precision or sample is, else "pass".
* duplicate ratio: duplicates / all alarms of the type (TP + FP + duplicates); also per TP.
* FNs explained by a suppressed record (a candidate line, or the merge evidence of an update
  new_person line), decision P2D-15: ``missed_merged_into_alarm`` (by reason) counts those whose
  record's incident (``event_id``) has an alarm line in the run, i.e. people merged into an
  incident that was notified (the MUST-05 AC2 figure); ``missed_suppressed`` (by reason) counts
  every explained FN whatever the reason (a pending confirmation that was dropped and a rate-capped
  new incident count too), and ``missed_suppressed_without_alarm_by_reason`` the rest (for example
  ``pending`` of a confirmation that never came, ``rate_cap`` of a new incident whose alarm was
  capped); with ``confirm_s`` > 0, ``pending`` thus splits into merges into a later-confirmed
  incident and dropped confirmations. ``missed_suppressed`` = ``missed_merged_into_alarm`` + the
  rest.
* latency of matched alarms, t - t_on (video time, MUST-13 AC3): n, min, p50, p95, max, mean;
  ``negative_latency_tps``: TPs whose alarm came before t_on (informational: annotation slack also
  gives small negative latencies).
* ``onset_error_s``, for matched events with a GT ``onset_t``: the error of the zone entry of the
  alarm's *own* person, |(t - dwell_s) - GT onset_t| when the alarm has ``dwell_s`` (loitering;
  this equals the dwell error |dwell_s - (t - GT onset_t)| of MUST-03 AC4), else |onset_t - GT
  onset_t| for a ``first`` alarm. An alarm's ``onset_t`` is its incident's onset, i.e. the first
  person's, also on a re-notification for a new person, so such a re-notification without
  ``dwell_s`` is left out.
* ``positives_enough``: GT events of the type >= the statistical minimum (62 for an observed 0.90
  and a lower bound of 0.80; the Wilson bound counts events); ``positive_clips`` and
  ``night_ir_positive_clips``; ``positives_ac5``: positive clips >= ``EvalConfig.ac5_positives``
  (67, the number of positives per rule MUST-04 AC5 asks for, counted in clips).
* on normal (event-free) clips: specificity = share of units without an alarm (units of
  ``unit_s`` = 60 s: a clip of d seconds has max(1, floor(d / 60)) units, the last one takes the
  remainder; ``unit_s`` 0 = one unit per clip; units overlapping an ignore span of the type are
  dropped), with its Wilson interval; FA/ch·h = FP alarms / channel-hours (the type's ignored
  spans removed) with the exact one-sided Poisson upper bound and the hours needed to show the
  target with no alarm. A span counts for a type when it has no ``type`` or that type
  (``gt.IgnoreSpan.counts_for``). Such a span sets aside every alarm of the type in its time,
  except a span narrowed by ``zone`` or ``event_id``: that one keeps the units (and their time)
  that hold one of the type's false alarms, so a false alarm it did not set aside never lies in
  time it removed or in a unit it dropped (``_exposure_spans``). The FA gate is ``pass`` when the
  upper bound is at most the target, ``fail`` when the rate is above it, else ``insufficient``
  (more hours needed). The same block for all types together, with the spans without ``type``
  only; its FA gate is ``gates.fa["all"]`` (decision P2D-06). Units are counted from their edges,
  never listed, so the cost does not grow with the clip length.
* exposure (decision P2D-08): without status evidence a normal clip counts its declared span
  [start_s, start_s + duration_s] (``inputs.exposure`` "declared", with a note). With the runs'
  status.json (``evaluate``'s ``status``) it counts [start_s, start_s + exposure_s], exposure_s =
  min(analysed, duration_s) and 0 without evidence: hours and units come from that span (ignore
  spans clipped to it, no units for 0 s); false alarms count wherever they lie.

Every subset of clips (all, and each condition value) gets the same summary. Precision counts the
FPs of every clip in the file, normal clips included: evaluate long event-free footage for FA/ch·h
with its own GT file, or it dominates the AC5 precision. Such a file has no positives, so any false
alarm fails AC5 (precision 0); judge it with ``EvalConfig.ac5_gate`` False (``--ac5-gate none``),
which keeps the AC5 verdicts in the type blocks but leaves ``gates.ac5`` empty. ``EvalConfig.types``
adds types without data (a full row with tp/fp/fn 0 and its FA verdict).

Gates: ``gates.ac5`` (overall per type), ``gates.fa`` (per type, then "all"), ``gates.specificity``
(per type); ``any_fail`` is a "fail" among them. Strict mode (``EvalConfig.strict``) judges exactly
the gates switched on: ``gates.strict_fail`` when an entry is not "pass", and, when an FA or
specificity gate entry is judged (FA holds "all" whenever it is on; specificity needs an evaluated
type) and the GT has normal clips, without status evidence (every FA or specificity "pass" then reads
"insufficient") or with a normal clip whose channel did not end "finished"; ``gates.strict_reasons``
says why. hard_negatives is never judged. A strict run whose gates hold no entry judges nothing, so
it needs no exposure evidence and passes.

Alarms more than 1 s outside their clip's span [start_s, start_s + duration_s] are counted per
clip and noted: hours and units come from the declared span (with status evidence: the analysed
part from start_s), so such alarms mean a wrong ``duration_s`` or ``start_s`` (or a looped file)
and an FA/ch·h that is too high.

The text tables size the type column for the longest type key (16 characters at least); a strict
run whose gates hold no entry (every gate switched off, or no type) passes and says so. With status
evidence the note on GT clips without lines leaves out the normal clips that have evidence (their
channel status and analysed time are checked and noted on their own); ``inputs.clips_without_lines``
lists every clip.

The report is a JSON-ready dict (floats rounded to 6 decimals, no wall-clock values, stable
order), so equal inputs give byte-identical reports.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import replace
from typing import Any, Callable, Sequence

from .gt import CONDITIONS, GtClip, IgnoreSpan
from .matching import ClipResult, EvalConfig, Evaluation, Match
from .stats import exposure_needed, percentile, poisson_upper, required_positives, wilson_interval

REPORT_FORMAT = "qsentry-eval/2"
_EPS = 1e-12
_SPAN_TOL_S = 1.0  # alarms this far outside a clip's declared span are noted
_NEG_LATENCY_S = -1e-6  # a TP whose latency is below this came before t_on
_SHORT_ANALYSIS_S = 1.0  # a normal clip analysed for less than duration_s - this is listed
NO_EXPOSURE_EVIDENCE = "exposure: no --status evidence"


def _r(x: float | None, digits: int = 6) -> float | None:
    if x is None:
        return None
    v = round(float(x), digits)
    return 0.0 if v == 0.0 else v  # no -0.0


def _ratio(k: float, n: float) -> float | None:
    return k / n if n else None


def _ci(k: int, n: int, conf: float) -> list[float] | None:
    ci = wilson_interval(k, n, conf)
    return None if ci is None else [_r(ci[0]), _r(ci[1])]


def _mean(values: Sequence[float]) -> float:
    try:
        return math.fsum(values) / len(values)
    except OverflowError:  # finite values whose sum is not
        return math.fsum(v / len(values) for v in values)


def _dist(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "min": None, "p50": None, "p95": None, "max": None, "mean": None}
    return {"n": len(values), "min": _r(min(values)), "p50": _r(percentile(values, 50)),
            "p95": _r(percentile(values, 95)), "max": _r(max(values)), "mean": _r(_mean(values))}


def _entry_error(m: Match) -> float | None:
    """Zone-entry error of the matched alarm's own person (module docstring), or None."""
    gt_onset, a = m.event.onset_t, m.alarm
    if gt_onset is None:
        return None
    if a.dwell_s is not None:
        err = abs(a.t - a.dwell_s - gt_onset)
    elif a.onset_t is not None and a.notify == "first":
        err = abs(a.onset_t - gt_onset)
    else:
        return None
    return err if math.isfinite(err) else None


# ---------------------------------------------------------------------- gates
def _gate_one(point: float | None, lower: float | None, target: float, margin: float | None) -> str:
    """'n/a' without a point estimate, 'fail' when it misses the target, 'insufficient' when it
    meets it but the lower bound is below target - margin (``margin`` None: no bound), else 'pass'."""
    if point is None:
        return "n/a"
    if point < target - _EPS:
        return "fail"
    if margin is not None and (lower is None or lower < target - margin - _EPS):
        return "insufficient"
    return "pass"


def _gate(tp: int, fp: int, fn: int, positive_clips: int, night_ir_clips: int, cfg: EvalConfig) -> dict[str, str]:
    """The AC5 gate of a type (module docstring; decision P2D-07)."""
    t = cfg.targets
    rci = wilson_interval(tp, tp + fn, cfg.confidence)
    pci = wilson_interval(tp, tp + fp, cfg.confidence)
    r = _gate_one(_ratio(tp, tp + fn), None if rci is None else rci[0], t.recall, t.margin)
    p = _gate_one(_ratio(tp, tp + fp), None if pci is None else pci[0], t.precision, t.margin)
    f = _gate_one(_ratio(2 * tp, 2 * tp + fp + fn), None, t.f1, None)
    sample = ("pass" if positive_clips >= cfg.ac5_positives and night_ir_clips >= cfg.ac5_night_ir_clips
              else "insufficient")
    if "fail" in (r, p, f):
        overall = "fail"
    elif "n/a" in (r, p, f):
        overall = "n/a"
    elif "insufficient" in (r, p, sample):
        overall = "insufficient"
    else:
        overall = "pass"
    return {"recall": r, "precision": p, "f1": f, "sample": sample, "hard_negatives": "unverified",
            "overall": overall}


# ---------------------------------------------------------------------- normal footage
def _ignored_seconds(clip: GtClip, spans: Sequence[IgnoreSpan] | None = None) -> float:
    """Seconds of the clip covered by ``spans`` (default: every ignore span of the clip)."""
    lo, hi = clip.start_s, clip.start_s + clip.duration_s
    spans = sorted((max(lo, s.t0), min(hi, s.t1)) for s in (clip.ignore if spans is None else spans))
    total, end = 0.0, lo
    for a, b in spans:
        a = max(a, end)
        if b > a:
            total += b - a
            end = b
    return total


def _first_true(n: int, pred: Callable[[int], bool]) -> int:
    """Smallest i in [0, n) with ``pred(i)`` for a predicate that is false, then true; n if none."""
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi) // 2
        if pred(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


class _Grid:
    """The specificity units of a normal clip: n units, unit i spans [start(i), end(i)), the last
    one takes the remainder (``unit_s`` 0: one unit per clip)."""

    __slots__ = ("s", "d", "unit_s", "n", "step")

    def __init__(self, clip: GtClip, unit_s: float) -> None:
        self.s, self.d, self.unit_s = clip.start_s, clip.duration_s, unit_s
        self.n = 1 if unit_s <= 0.0 else max(1, int(math.floor(self.d / unit_s + 1e-9)))
        self.step = self.d if unit_s <= 0.0 else unit_s

    def start(self, i: int) -> float:
        return self.s + i * self.step

    def end(self, i: int) -> float:
        return self.s + self.d if i == self.n - 1 else self.s + (i + 1) * self.step

    def unit_of(self, t: float) -> int:
        """The unit an alarm at ``t`` counts for: floor((t - start_s) / unit_s), clamped to the clip."""
        x = 0.0 if self.unit_s <= 0.0 else (t - self.s) / self.unit_s
        return 0 if not x >= 0.0 else (self.n - 1 if x >= self.n else int(math.floor(x)))

    def overlapped(self, sp: IgnoreSpan) -> tuple[int, int]:
        """(first, last) unit the span overlaps (t0 < end and t1 > start); first > last for none.
        Starts and ends grow with i, so both are found by bisection."""
        first = _first_true(self.n, lambda i: self.end(i) > sp.t0)
        last = _first_true(self.n, lambda i: self.start(i) >= sp.t1) - 1
        return first, last


def _units(clip: GtClip, unit_s: float, times: Sequence[float],
           spans: Sequence[IgnoreSpan] | None = None) -> tuple[int, int]:
    """(units counted, units with an alarm) of a normal clip (``_Grid``). A unit is dropped when
    one of ``spans`` (default: every ignore span of the clip) overlaps it; an alarm counts for
    ``_Grid.unit_of``. The dropped units of a span are a run of indices, so nothing is per unit."""
    g = _Grid(clip, unit_s)
    n = g.n
    runs: list[tuple[int, int]] = []
    for sp in (clip.ignore if spans is None else spans):
        first, last = g.overlapped(sp)
        if first <= last:
            runs.append((first, last))
    dropped: list[tuple[int, int]] = []  # merged, sorted
    for a, b in sorted(runs):
        if dropped and a <= dropped[-1][1] + 1:
            dropped[-1] = (dropped[-1][0], max(dropped[-1][1], b))
        else:
            dropped.append((a, b))
    firsts = [a for a, _ in dropped]
    hits = {g.unit_of(t) for t in times}
    with_alarm = 0
    for i in hits:
        k = bisect_right(firsts, i) - 1
        if not (k >= 0 and i <= dropped[k][1]):
            with_alarm += 1
    return n - sum(b - a + 1 for a, b in dropped), with_alarm


def _exposure_spans(clip: GtClip, typ: str | None, unit_s: float, fp_times: Sequence[float]) -> list[IgnoreSpan]:
    """The spans that take normal-footage time and units out of ``typ`` (None: the all-types block):
    the clip's spans that count for it, where a span narrowed by ``zone`` or ``event_id`` is cut
    around the units that hold one of the type's false alarms (``fp_times``). Such a span sets
    aside only some alarms of the type, so without the cut a false alarm it kept could lie in time
    it removed (in the extreme FP > 0 with 0 hours) or in a unit it dropped. A span of any other
    scope sets aside every alarm of the type in its time and is used whole, as before."""
    spans = [sp for sp in clip.ignore if sp.counts_for(typ)]
    if not fp_times or all(sp.zone is None and sp.event_id is None for sp in spans):
        return spans
    g = _Grid(clip, unit_s)
    held = sorted({g.unit_of(t) for t in fp_times})
    out: list[IgnoreSpan] = []
    for sp in spans:
        first, last = g.overlapped(sp)
        k0, k1 = bisect_left(held, first), bisect_right(held, last)
        if (sp.zone is None and sp.event_id is None) or k0 >= k1:
            out.append(sp)
            continue
        cur = sp.t0
        for i in held[k0:k1]:  # the pieces between the held units overlap none of them
            if g.start(i) > cur:
                out.append(replace(sp, t0=cur, t1=g.start(i)))
            cur = max(cur, g.end(i))
        if cur < sp.t1:
            out.append(replace(sp, t0=cur, t1=sp.t1))
    return out


def _exposed_clip(res: ClipResult) -> GtClip:
    """The normal clip as far as it counts: its declared span, or with status evidence the span
    [start_s, start_s + exposure_s] (module docstring; decision P2D-08)."""
    if res.exposure_s is None or res.exposure_s == res.clip.duration_s:
        return res.clip
    return replace(res.clip, duration_s=res.exposure_s)


def _normal_block(results: Sequence[ClipResult], typ: str | None, cfg: EvalConfig,
                  unproven: bool = False) -> dict[str, Any]:
    """The normal-footage block of ``typ`` (None: all types). ``unproven``: a strict run without
    exposure evidence, where a 'pass' of the FA or specificity gate reads 'insufficient'."""
    units = with_alarm = fp = 0
    seconds = 0.0
    clips = 0
    for res in results:
        if not res.clip.normal:
            continue
        clips += 1
        times = [f.alarm.t for f in res.false_alarms if typ is None or f.alarm.type == typ]
        fp += len(times)
        clip = _exposed_clip(res)
        if not clip.duration_s > 0.0:
            continue  # no exposure evidence: no hours and no units; its false alarms still count
        spans = _exposure_spans(clip, typ, cfg.unit_s, times)
        seconds += max(0.0, clip.duration_s - _ignored_seconds(clip, spans))
        c, w = _units(clip, cfg.unit_s, times, spans)
        units += c
        with_alarm += w
    hours = seconds / 3600.0
    spec = _ratio(units - with_alarm, units)
    rate = fp / hours if hours > 0.0 else None
    upper = poisson_upper(fp, cfg.confidence) / hours if hours > 0.0 else None
    out: dict[str, Any] = {
        "clips": clips, "units": units, "units_with_alarm": with_alarm, "specificity": _r(spec),
        "specificity_ci": _ci(units - with_alarm, units, cfg.confidence), "hours": _r(hours), "fp": fp,
        "fa_per_ch_h": _r(rate), "fa_upper": _r(upper),
    }
    if cfg.specificity_target is not None:
        if spec is None:
            sgate = "n/a"
        else:
            sgate = "pass" if spec >= cfg.specificity_target - _EPS else "fail"
        out["specificity_gate"] = "insufficient" if unproven and sgate == "pass" else sgate
    if cfg.fa_target is not None:
        target = cfg.fa_target
        if rate is None or upper is None:
            gate = "n/a"
        elif upper <= target + _EPS:
            gate = "pass"
        elif rate > target + _EPS:
            gate = "fail"
        else:
            gate = "insufficient"
        out["fa_gate"] = "insufficient" if unproven and gate == "pass" else gate
        out["hours_needed"] = _r(exposure_needed(target, cfg.confidence), 3)
    return out


# ---------------------------------------------------------------------- summaries
def _type_block(results: Sequence[ClipResult], typ: str, cfg: EvalConfig, min_pos: int | None,
                unproven: bool = False) -> dict[str, Any]:
    ms = [m for r in results for m in r.matches if m.event.type == typ]
    misses = [x for r in results for x in r.misses if x.event.type == typ]
    fps = [f for r in results for f in r.false_alarms if f.alarm.type == typ]
    dups = [d for r in results for d in r.duplicates if d.alarm.type == typ]
    tp, fn, fp, dup = len(ms), len(misses), len(fps), len(dups)
    alarms = tp + fp + dup
    positive = [r.clip for r in results if any(e.type == typ for e in r.clip.events)]
    night_ir = sum(1 for c in positive if c.condition("time") == "night_ir")
    explained = [x.suppressed for x in misses if x.suppressed is not None]
    suppressed = Counter((s.reason or "null") for s in explained)
    into_alarm = Counter((s.reason or "null") for s in explained if s.alarmed)
    onset = [e for e in map(_entry_error, ms) if e is not None]
    return {
        "gt_events": tp + fn, "alarms": alarms, "tp": tp, "fp": fp, "fn": fn, "duplicates": dup,
        "recall": _r(_ratio(tp, tp + fn)), "recall_ci": _ci(tp, tp + fn, cfg.confidence),
        "precision": _r(_ratio(tp, tp + fp)), "precision_ci": _ci(tp, tp + fp, cfg.confidence),
        "f1": _r(_ratio(2 * tp, 2 * tp + fp + fn)),
        "gate": _gate(tp, fp, fn, len(positive), night_ir, cfg),
        "positives_enough": None if min_pos is None else tp + fn >= min_pos,
        "positive_clips": len(positive), "night_ir_positive_clips": night_ir,
        "positives_ac5": len(positive) >= cfg.ac5_positives,
        "duplicate_ratio": _r(_ratio(dup, alarms)), "duplicates_per_tp": _r(_ratio(dup, tp)),
        "missed_merged_into_alarm": sum(into_alarm.values()),
        "missed_merged_into_alarm_by_reason": dict(sorted(into_alarm.items())),
        "missed_suppressed": sum(suppressed.values()),
        "missed_suppressed_by_reason": dict(sorted(suppressed.items())),
        "missed_suppressed_without_alarm_by_reason": dict(sorted((suppressed - into_alarm).items())),
        "latency_s": _dist([m.latency_s for m in ms]),
        "negative_latency_tps": sum(1 for m in ms if m.latency_s < _NEG_LATENCY_S),
        "onset_error_s": _dist(onset),
        "fp_reasons": dict(sorted(Counter(f.reason for f in fps).items())),
        "normal": _normal_block(results, typ, cfg, unproven),
    }


def _types(results: Sequence[ClipResult], listed: Sequence[str] = ()) -> list[str]:
    """The evaluated types: those of the GT events and alarms, and ``listed`` (``EvalConfig.types``)."""
    found = {e.type for r in results for e in r.clip.events}
    found.update(listed)
    for r in results:
        found.update(m.alarm.type for m in r.matches)
        found.update(d.alarm.type for d in r.duplicates)
        found.update(f.alarm.type for f in r.false_alarms)
    return sorted(found)


def summarize(results: Sequence[ClipResult], types: Sequence[str], cfg: EvalConfig,
              min_pos: int | None = None, unproven: bool = False) -> dict[str, Any]:
    return {
        "clips": len(results), "normal_clips": sum(1 for r in results if r.clip.normal),
        "events": sum(len(r.clip.events) for r in results),
        "alarms": sum(len(r.matches) + len(r.duplicates) + len(r.false_alarms) for r in results),
        "ignored_alarms": sum(len(r.ignored) for r in results),
        "types": {t: _type_block(results, t, cfg, min_pos, unproven) for t in types},
        "normal": _normal_block(results, None, cfg, unproven),
    }


def _sample_size(cfg: EvalConfig) -> dict[str, Any]:
    """Positives needed. ``min_n`` takes the observed proportion as exact: the bound then grows
    with n, so it holds from ``min_n`` on. With whole detections (k = floor(target x n)) the
    bound is not monotone in n (63/71 = 0.887 gives 0.793 after 61/68 passed), so the two
    ``whole_counts`` values are where it is *first* reached: they explain the plan's 67
    (MUST-04 AC5), they are not a size from which every larger set passes. ``ac5_positives`` and
    ``ac5_night_ir_clips`` are the clips the AC5 sample clause asks for."""
    t, conf = cfg.targets, cfg.confidence
    out: dict[str, Any] = {"ac5_positives": cfg.ac5_positives, "ac5_night_ir_clips": cfg.ac5_night_ir_clips}
    for name, target in (("recall", t.recall), ("precision", t.precision)):
        lower = target - t.margin
        if target <= lower or lower < 0.0:
            out[name] = None
            continue
        out[name] = {
            "target": _r(target), "lower": _r(lower),
            "min_n": required_positives(target, lower, conf),
            "min_n_whole_counts": required_positives(target, lower, conf, counts="floor"),
            "min_n_whole_counts_bound_3_decimals": required_positives(target, lower, conf, counts="floor", decimals=3),
        }
    return out


def _exposure_judged(ev: Evaluation, types: Sequence[str]) -> bool:
    """Does a strict run judge exposure: does it judge an FA or specificity gate entry (``gates.fa``
    holds "all" whenever ``fa_target`` is set; ``gates.specificity`` holds one entry per evaluated
    type), and does the GT have normal clips? A run without such an entry needs no exposure evidence."""
    cfg = ev.config
    judged = cfg.fa_target is not None or (cfg.specificity_target is not None and bool(types))
    return judged and any(r.clip.normal for r in ev.clips)


def _strict(ev: Evaluation, types: Sequence[str], gates: dict[str, Any],
            not_finished: Sequence[dict[str, Any]]) -> list[str]:
    """The reasons a strict run fails (decision P2D-07/08): every judged gate entry that is not
    'pass', then the missing exposure evidence or the normal clips whose channel did not finish."""
    reasons = [f"{label} {name} {v}"
               for key, label in (("ac5", "AC5"), ("fa", "FA/ch-h"), ("specificity", "specificity"))
               for name, v in gates[key].items() if v != "pass"]
    if _exposure_judged(ev, types):
        if ev.exposure != "status":
            reasons.append(NO_EXPOSURE_EVIDENCE)
        else:
            reasons += [f"normal clip {x['clip']} channel {x['status'] or 'no evidence'}" for x in not_finished]
    return reasons


def build_report(ev: Evaluation) -> dict[str, Any]:
    """The JSON report (see the module docstring)."""
    cfg = ev.config
    results = ev.clips
    types = _types(results, cfg.types)
    sizes = _sample_size(cfg)
    min_pos = sizes["recall"]["min_n"] if sizes.get("recall") else None
    unproven = cfg.strict and ev.exposure != "status" and _exposure_judged(ev, types)
    summary = summarize(results, types, cfg, min_pos, unproven)
    by_condition: dict[str, Any] = {}
    for key, values in CONDITIONS.items():
        tagged = [r for r in results if r.clip.condition(key) is not None]
        if not tagged:
            continue
        group: dict[str, Any] = {}
        for value in values:
            sub = [r for r in results if r.clip.condition(key) == value]
            if sub:
                group[value] = summarize(sub, types, cfg, min_pos, unproven)
        rest = [r for r in results if r.clip.condition(key) is None]
        if rest:
            group["unspecified"] = summarize(rest, types, cfg, min_pos, unproven)
        by_condition[key] = group
    fa: dict[str, Any] = {}
    if cfg.fa_target is not None:
        fa = {t: summary["types"][t]["normal"].get("fa_gate") for t in types}
        fa["all"] = summary["normal"].get("fa_gate")
    gates: dict[str, Any] = {
        "ac5": {t: summary["types"][t]["gate"]["overall"] for t in types} if cfg.ac5_gate else {},
        "fa": fa,
        "specificity": ({t: summary["types"][t]["normal"].get("specificity_gate") for t in types}
                        if cfg.specificity_target is not None else {}),
    }
    gates["any_fail"] = any(v == "fail" for g in ("ac5", "fa", "specificity") for v in gates[g].values())
    inputs = _inputs(ev)
    reasons = _strict(ev, types, gates, inputs["normal_channels_not_finished"]) if cfg.strict else []
    gates["strict"] = cfg.strict
    gates["strict_fail"] = bool(reasons)
    gates["strict_reasons"] = reasons
    return {
        "format": REPORT_FORMAT,
        "config": _config(cfg),
        "inputs": inputs,
        "summary": summary,
        "gates": gates,
        "sample_size": sizes,
        "by_condition": by_condition,
        "clips": [_clip_detail(r) for r in results],
    }


def _config(cfg: EvalConfig) -> dict[str, Any]:
    t = cfg.targets
    return {
        "window_s": [cfg.window_s[0], cfg.window_s[1]], "iou": cfg.iou, "box_hold_s": cfg.box_hold_s,
        "duplicate_interval": "[t_on + window[0], max(t_off, t_on) + window[1]]",
        "zone_only_types": sorted(cfg.zone_only_types), "confidence": cfg.confidence,
        "targets": {"recall": t.recall, "precision": t.precision, "f1": t.f1, "margin": t.margin},
        "unit_s": cfg.unit_s, "fa_target": cfg.fa_target, "specificity_target": cfg.specificity_target,
        "ac5_gate": cfg.ac5_gate, "types": list(cfg.types), "strict": cfg.strict,
        "directions": {line: d for line, d in cfg.directions},
    }


def _multi_rule_keys(results: Sequence[ClipResult]) -> list[dict[str, Any]]:
    """(clip, type, zone) keys whose alarms (matched, duplicates, false alarms, ignored) carry two
    or more distinct rule ids (decision P2D-09)."""
    out = []
    for r in results:
        rules: dict[tuple[str, str | None], set[str]] = {}
        for a in _all_alarms(r):
            if a.rule is not None:
                rules.setdefault((a.type, a.zone), set()).add(a.rule)
        out += [{"clip": r.clip.channel, "type": typ, "zone": zone, "rules": sorted(ids)}
                for (typ, zone), ids in rules.items() if len(ids) >= 2]
    out.sort(key=lambda d: (d["clip"], d["type"], d["zone"] is not None, d["zone"] or ""))
    return out


def _inputs(ev: Evaluation) -> dict[str, Any]:
    gt = ev.gt
    runs = []
    for r in sorted(ev.runs, key=lambda r: r.run):
        runs.append({
            "run": r.run, "events": r.events_path, "events_sha256": r.events_sha256,
            "candidates": r.candidates_path, "candidates_sha256": r.candidates_sha256,
            "lines_by_kind": dict(sorted(r.kinds.items())), "alarms": len(r.alarms),
            "candidate_lines": r.candidate_lines, "suppressed_candidates": len(r.suppressed),
            "merge_updates": len(r.merge_updates),
            "bad_lines": list(r.bad_lines), "bad_lines_total": r.bad_line_count,
        })
    outside = [(r.clip.channel, _outside_span(r)) for r in ev.clips]
    with_status = ev.exposure == "status"
    normal = [r for r in ev.clips if r.clip.normal]
    short = [{"clip": r.clip.channel, "declared_s": r.clip.duration_s, "analysed_s": _r(r.analysed_s)}
             for r in normal if with_status
             and (r.analysed_s is None or r.analysed_s < r.clip.duration_s - _SHORT_ANALYSIS_S)]
    not_finished = [{"clip": r.clip.channel, "status": r.channel_status}
                    for r in normal if with_status and r.channel_status != "finished"]
    return {
        "gt": {"path": gt.path, "sha256": gt.sha256, "clips": len(gt.clips),
               "normal_clips": sum(1 for c in gt.clips if c.normal), "events": gt.event_count},
        "runs": runs,
        "mapping": [{"run": run, "channel": ch, "clip": clip} for run, ch, clip in ev.mapping],
        "unmapped": [{"run": run, "channel": ch, "alarms": n} for run, ch, n in ev.unmapped],
        "unused_mapping": list(ev.unused_mapping),
        "clips_without_lines": [r.clip.channel for r in ev.clips if not r.sources],
        "alarms_outside_span": [{"clip": ch, "alarms": n} for ch, n in outside if n],
        "exposure": ev.exposure,
        "status_files": [{"run": s.run, "path": s.path, "sha256": s.sha256} for s in ev.status],
        "clips_short_analysis": short,
        "normal_channels_not_finished": not_finished,
        "multi_rule_keys": _multi_rule_keys(ev.clips),
        "direction_filter": {line: {"direction": d, "kept": kept, "dropped": dropped}
                             for line, (d, kept, dropped) in sorted(ev.direction_filter.items())},
    }


def _all_alarms(r: ClipResult) -> list[Any]:
    return ([m.alarm for m in r.matches] + [d.alarm for d in r.duplicates] + [f.alarm for f in r.false_alarms]
            + [x.alarm for x in r.ignored])


def _outside_span(r: ClipResult) -> int:
    lo = r.clip.start_s - _SPAN_TOL_S
    hi = r.clip.start_s + r.clip.duration_s + _SPAN_TOL_S
    return sum(1 for a in _all_alarms(r) if not lo <= a.t <= hi)


def _alarm_ref(a: Any) -> dict[str, Any]:
    return {"run": a.run, "line": a.line, "channel": a.channel, "t": _r(a.t), "event_id": a.event_id,
            "notify": a.notify}


def _clip_detail(r: ClipResult) -> dict[str, Any]:
    c = r.clip
    matches = {m.event.id: m for m in r.matches}
    misses = {x.event.id: x for x in r.misses}
    dup_count = Counter(d.event.id for d in r.duplicates)
    events = []
    for e in sorted(c.events, key=lambda e: (e.t_on, e.id)):
        d: dict[str, Any] = {"id": e.id, "type": e.type, "zone": e.zone, "t_on": _r(e.t_on), "t_off": _r(e.t_off)}
        if e.id in matches:
            m = matches[e.id]
            d.update(result="tp", alarm=_alarm_ref(m.alarm), latency_s=_r(m.latency_s), iou=_r(m.iou),
                     duplicates=dup_count.get(e.id, 0))
        else:
            x = misses[e.id]
            s = x.suppressed
            d.update(result="fn", missed_by=None if s is None else {
                "run": s.run, "line": s.line, "t": _r(s.t), "reason": s.reason, "iou": _r(x.iou),
                "source": s.source, "event_id": s.event_id, "into_alarm": s.alarmed})
        events.append(d)
    out: dict[str, Any] = {
        "channel": c.channel, "source": c.source, "normal": c.normal, "duration_s": c.duration_s,
    }
    if c.normal:  # exposure (decision P2D-08): declared span, or the analysed part with --status
        out.update(exposure_s=_r(c.duration_s if r.exposure_s is None else r.exposure_s),
                   analysed_s=_r(r.analysed_s), channel_status=r.channel_status)
    out.update({
        "conditions": dict(c.conditions), "runs": [{"run": run, "channel": ch} for run, ch in r.sources],
        "alarms_outside_span": _outside_span(r),
        "events": events,
        "false_alarms": [dict(_alarm_ref(f.alarm), type=f.alarm.type, zone=f.alarm.zone, reason=f.reason,
                              best_iou=_r(f.best_iou)) for f in r.false_alarms],
        "duplicates": [dict(_alarm_ref(x.alarm), type=x.alarm.type, zone=x.alarm.zone, of=x.event.id)
                       for x in r.duplicates],
        "ignored": [dict(_alarm_ref(x.alarm), type=x.alarm.type, zone=x.alarm.zone, note=x.span.note)
                    for x in r.ignored],
    })
    return out


# ---------------------------------------------------------------------- text
def _f(x: float | None, digits: int = 3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _ci_text(ci: list[float] | None) -> str:
    return "[-]" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"


def _num_text(x: float | None) -> str:
    if x is None:
        return "-"
    return f"{x:g}" if abs(x) >= 1e-3 or x == 0 else f"{x:.2e}"


def _by_reason_text(total: int, by_reason: dict[str, int]) -> str:
    parts = ", ".join(f"{k} {v}" for k, v in by_reason.items())
    return f"{total}" + (f" ({parts})" if parts else "")


def _table(head: Sequence[str], rows: Sequence[Sequence[str]], right: Sequence[bool]) -> list[str]:
    """Columns as wide as their longest cell (header included), two spaces apart, so no cell runs
    into the next one; ``right``: right-aligned columns."""
    widths = [max(len(str(row[i])) for row in (head, *rows)) for i in range(len(head))]
    out = []
    for row in (head, *rows):
        cells = [str(v).rjust(w) if r else str(v).ljust(w) for v, w, r in zip(row, widths, right)]
        out.append("  ".join(cells).rstrip())
    return out


def _list_text(items: Sequence[str], limit: int = 10) -> str:
    return ", ".join(items[:limit]) + (" ..." if len(items) > limit else "")


def format_text(report: dict[str, Any]) -> str:
    """Readable tables of a report from :func:`build_report`."""
    cfg = report["config"]
    s = report["summary"]
    t = cfg["targets"]
    w0, w1 = cfg["window_s"]
    lines = [
        "Event-level evaluation (analysis 8.3)",
        f"window [{w0:+g}, {w1:+g}] s, IoU >= {cfg['iou']:g}, Wilson {cfg['confidence'] * 100:g}%; "
        f"targets recall {t['recall']:.2f} / precision {t['precision']:.2f} / F1 {t['f1']:.2f}, "
        f"lower bound >= target - {t['margin']:.2f}",
        f"GT {s['clips']} clips ({s['normal_clips']} normal), {s['events']} events; "
        f"{len(report['inputs']['runs'])} run(s); {s['alarms']} alarms ({s['ignored_alarms']} ignored)",
        "",
    ]
    types = s["types"]
    tw = max([16] + [len(name) + 1 for name in types])  # the type column: 16, wider for longer type keys
    if types:
        lines.append(f"{'type':<{tw}}{'GT':>5}{'alarms':>7}{'TP':>5}{'FP':>5}{'FN':>5}{'dup':>5}  "
                     f"{'recall [95% CI]':<22}{'precision [95% CI]':<22}{'F1':<7}gate")
        for name, b in types.items():
            g = b["gate"]
            lines.append(
                f"{name:<{tw}}{b['gt_events']:>5}{b['alarms']:>7}{b['tp']:>5}{b['fp']:>5}{b['fn']:>5}"
                f"{b['duplicates']:>5}  {_f(b['recall']) + ' ' + _ci_text(b['recall_ci']):<22}"
                f"{_f(b['precision']) + ' ' + _ci_text(b['precision_ci']):<22}{_f(b['f1']):<7}"
                f"{g['overall']} (R {g['recall']}, P {g['precision']}, F1 {g['f1']}, sample {g['sample']})")
        lines.append("")
        rows = []
        for name, b in types.items():
            lat = b["latency_s"]
            into = _by_reason_text(b["missed_merged_into_alarm"], b["missed_merged_into_alarm_by_reason"])
            rest = b["missed_suppressed_without_alarm_by_reason"]
            no_alarm = _by_reason_text(sum(rest.values()), rest)
            reasons = ", ".join(f"{k} {v}" for k, v in b["fp_reasons"].items()) or "-"
            rows.append((name, str(lat["n"]), _f(lat["p50"]), _f(lat["p95"]), _f(lat["max"]),
                         _f(b["duplicate_ratio"]), into, no_alarm, reasons))
        lines += _table(("type", "latency n", "p50", "p95", "max", "dup ratio", "merged into alarm (AC2)",
                         "suppressed, no alarm", "FP reasons"), rows,
                        (False, True, True, True, True, False, False, False, False))
        lines.append("")
    else:
        lines += ["no GT events and no alarms", ""]
    nb = s["normal"]
    if nb["clips"]:
        unit = f"units of {cfg['unit_s']:g} s" if cfg["unit_s"] > 0 else "one unit per clip"
        exposure = report["inputs"].get("exposure", "declared")
        lines.append(f"Normal footage: {nb['clips']} clips, {_num_text(nb['hours'])} h, {nb['units']} {unit} "
                     f"({'analysed span from --status' if exposure == 'status' else 'declared duration_s'})")
        fa_t = cfg["fa_target"]
        head = (f"{'type':<{tw}}{'units':>6}{'no alarm':>9}  {'specificity [95% CI]':<24}{'FP':>5}{'FA/ch-h':>10}"
                f"{'upper':>10}")
        if fa_t is not None:
            head += f"  {'gate (' + _num_text(fa_t) + ')':<16}hours needed"
        lines.append(head)
        rows = [(name, b["normal"]) for name, b in types.items()] + [("all types", nb)]
        for name, n in rows:
            row = (f"{name:<{tw}}{n['units']:>6}{n['units'] - n['units_with_alarm']:>9}  "
                   f"{_f(n['specificity']) + ' ' + _ci_text(n['specificity_ci']):<24}{n['fp']:>5}"
                   f"{_f(n['fa_per_ch_h'], 4):>10}{_f(n['fa_upper'], 4):>10}")
            if fa_t is not None:
                row += f"  {n['fa_gate']:<16}{_f(n['hours_needed'], 1)}"
            lines.append(row)
        lines.append("")
    if report["by_condition"]:
        lines.append("By condition (per type: TP/FP/FN, recall / precision / F1; normal footage of all types)")
        for key, group in report["by_condition"].items():
            for value, sub in group.items():
                lines.append(f"  {key}={value}: {sub['clips']} clips ({sub['normal_clips']} normal)")
                for name, b in sub["types"].items():
                    if b["gt_events"] or b["alarms"]:
                        lines.append(f"    {name:<{tw}}{b['tp']}/{b['fp']}/{b['fn']}  {_f(b['recall'])} / "
                                     f"{_f(b['precision'])} / {_f(b['f1'])}  dup {b['duplicates']}, latency p50 "
                                     f"{_f(b['latency_s']['p50'])} s")
                n = sub["normal"]
                if n["clips"]:
                    lines.append(f"    {'normal':<{tw}}specificity {_f(n['specificity'])} (units: {n['units']}), "
                                 f"FA/ch-h {_f(n['fa_per_ch_h'], 4)} (upper {_f(n['fa_upper'], 4)})")
        lines.append("")
    sizes = report["sample_size"]
    rec = sizes.get("recall")
    if rec:
        plan = " (how the analysis arrived at its planned 67)" if (rec["target"], rec["lower"]) == (0.9, 0.8) else ""
        lines.append(f"Sample size: with an observed recall of {rec['target']:.2f} the Wilson lower bound reaches "
                     f"{rec['lower']:.2f} from {rec['min_n']} positives on. With whole detections (floor) it is first "
                     f"reached at {rec['min_n_whole_counts']}, and at {rec['min_n_whole_counts_bound_3_decimals']} "
                     f"when the bound is rounded to 3 decimals{plan}; with whole detections it can fall below again "
                     f"for larger sets.")
    need = sizes.get("ac5_positives")
    need_ir = sizes.get("ac5_night_ir_clips", 0)
    short = [f"{name} {b['positive_clips']} clip(s)"
             + (f" (night IR {b['night_ir_positive_clips']})" if need_ir else "")
             for name, b in types.items() if b["gate"]["sample"] != "pass"]
    if s["events"] and need is not None and short:
        ir = f" (at least {need_ir} night IR)" if need_ir else ""
        lines.append(f"MUST-04 AC5 asks for at least {need} positive clips per rule{ir}; fewer: {', '.join(short)}.")
    if s["events"]:
        lines.append("AC5 hard negatives: unverified (the GT cannot mark them).")
    inputs = report["inputs"]
    with_status = inputs.get("exposure", "declared") == "status"
    notes = []
    no_lines = list(inputs["clips_without_lines"])
    if with_status:  # a normal clip with status evidence was processed (its own notes check how far)
        evidenced = {c["channel"] for c in report["clips"] if c["normal"] and c.get("channel_status") is not None}
        no_lines = [ch for ch in no_lines if ch not in evidenced]
    if no_lines:
        left_out = "; normal clips with --status evidence are not listed" if with_status else ""
        notes.append(f"{len(no_lines)} GT clip(s) have no lines in the runs (no alarms: check that they were "
                     f"processed{left_out}): {_list_text(no_lines)}")
    outside = inputs.get("alarms_outside_span") or []
    if outside:
        used = ("hours and units of normal clips use the analysed part from start_s" if with_status
                else "hours and units use the declared span")
        notes.append(f"{sum(o['alarms'] for o in outside)} alarm(s) lie outside their clip's span [start_s, start_s + "
                     f"duration_s] (check duration_s and start_s; {used}): "
                     + _list_text([f"{o['clip']} {o['alarms']}" for o in outside]))
    if s["normal_clips"] and not with_status:
        notes.append("FA/ch·h and specificity use the declared duration_s of the normal clips (no --status given); "
                     "a partly analysed clip counts in full")
    short_analysis = inputs.get("clips_short_analysis") or []
    if short_analysis:
        notes.append(f"{len(short_analysis)} normal clip(s) were analysed for less than their declared duration_s "
                     f"(hours and units use the analysed part from start_s): "
                     + _list_text([f"{x['clip']} " + ("no evidence" if x["analysed_s"] is None else
                                                      f"{_num_text(x['analysed_s'])} of {_num_text(x['declared_s'])} s")
                                   for x in short_analysis]))
    not_finished = inputs.get("normal_channels_not_finished") or []
    if not_finished:
        notes.append(f"{len(not_finished)} normal clip(s) whose channel did not end 'finished': "
                     + _list_text([f"{x['clip']} {x['status'] or 'no evidence'}" for x in not_finished]))
    multi = inputs.get("multi_rule_keys") or []
    if multi:
        notes.append(f"{len(multi)} (clip, type, zone) key(s) have alarms of several rules, and a type's row holds "
                     f"them all (protocol: one rule per (type, zone or line) per evaluation run): "
                     + _list_text([f"{x['clip']} {x['type']} {x['zone']} ({', '.join(x['rules'])})" for x in multi]))
    for name, b in types.items():
        if b.get("negative_latency_tps"):
            notes.append(f"{name}: {b['negative_latency_tps']} true positive(s) alarmed before t_on (negative latency; "
                         f"annotation slack also gives small ones)")
    for line, x in (inputs.get("direction_filter") or {}).items():
        notes.append(f"--direction {line}={x['direction']}: {x['kept']} line_crossing GT event(s) kept, "
                     f"{x['dropped']} of the other direction dropped")
    for u in inputs["unmapped"]:
        notes.append(f"run {u['run']} channel {u['channel']} has no GT clip: {u['alarms']} alarm(s) not evaluated")
    if inputs["unused_mapping"]:
        notes.append(f"mapping entries without lines{' or status evidence' if with_status else ''}: "
                     f"{', '.join(inputs['unused_mapping'])}")
    bad = sum(r["bad_lines_total"] for r in inputs["runs"])
    if bad:
        notes.append(f"{bad} malformed line(s) skipped")
    if notes:
        lines.append("")
        lines += [f"note: {n}" for n in notes]
    gates = report["gates"]
    parts = [f"{label} " + ", ".join(f"{name} {v}" for name, v in gates[key].items())
             for key, label in (("ac5", "AC5"), ("fa", "FA/ch-h"), ("specificity", "specificity")) if gates[key]]
    lines.append("")
    lines.append("gates: " + ("FAIL" if gates["any_fail"] else "no failure") + "".join(f" | {p}" for p in parts))
    if gates.get("strict"):
        if gates["strict_fail"]:
            lines.append("strict: FAIL (" + "; ".join(gates["strict_reasons"]) + ")")
        elif not any(gates[key] for key in ("ac5", "fa", "specificity")):
            lines.append("strict: pass (no gate entry was judged: every gate is switched off or has no type)")
        else:
            lines.append("strict: pass")
    return "\n".join(lines) + "\n"
