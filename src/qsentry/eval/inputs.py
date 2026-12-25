"""Readers of a run's ``events.jsonl``, ``candidates.jsonl`` and ``status.json`` for the evaluation.

Only the core keys of the contract (``qsentry.common.event_types``) are relied on:

* events.jsonl: lines with ``"kind": "alarm"`` are the notifications that are evaluated (``first``
  and ``renotify`` alike). Required: ``ch``, ``type``, ``zone``, ``t``, ``boxes``. Optional:
  ``event_id``, ``notify``, ``onset_t`` (the incident's onset: the *first* person's, also on a
  re-notification for a new person), ``dwell_s`` (loitering: dwell of the alarm's own evidence
  person at ``t``), ``evidence_t`` (written by ``qsentry.events``: the time the evidence boxes
  were seen, earlier than ``t`` for an alarm raised by confirmation or periodic re-notification;
  the box test uses it when present, else ``t``) and ``rule`` (the rule id; read leniently: a
  missing or non-string value is None, it only feeds the several-rules warning of the report).
  An alarm of type ``"all"`` is malformed: that key names the report's all-types total.
  Other kinds (update, end, media, channel) are counted and skipped, except the merge evidence
  below.
* candidates.jsonl: every line needs a boolean ``suppressed``; suppressed lines are kept for the
  'missed because of merging' count and need ``ch``, ``type``, ``zone``, ``t``, ``boxes``
  (``reason`` may be a string or null). Optional: ``evidence_t`` (the time the boxes were seen when
  it is older than the firing time ``t``, e.g. a lost track's last box; the box test uses it like
  on alarm lines) and ``event_id`` (the incident the candidate was merged into or opened).
* merge evidence: an ``update`` line with ``"cause": "new_person"``, a ``type`` and a non-empty
  ``boxes`` list (people who joined a notified incident without an alarm of their own, MUST-05
  AC2) is read like a suppressed candidate with reason ``merged``: ``ch``, ``type``, ``zone``,
  ``t``, ``boxes`` seen at ``evidence_t`` (``t`` when absent), ``event_id``. A line with ``"via":
  "candidate"`` repeats a candidates.jsonl line, so it is used only when the run has no candidates
  file. Update lines without ``type`` or ``boxes`` (files written before these keys existed, cause
  ``reopened``) are no evidence.

Each suppressed record notes whether the run's events.jsonl has an alarm line of its ``event_id``
(``alarmed``: it was merged into an incident that was notified; a pending incident that was never
confirmed, or a new incident whose alarm was rate-capped, has none).

``boxes`` is a list of ``[x1, y1, x2, y2]``; the writer turns non-finite coordinates into null.
Such boxes (and coordinates beyond the float range), and boxes without area, cannot overlap
anything: they are counted, not used. A number field beyond the float range (a JSON integer has no
size limit) is malformed like any other non-finite number.

A line that is not a JSON object, or lacks a required key or has a wrong type, or is longer than
16 MiB (real lines are a few KB; this keeps a wrong file such as a raw dump without newlines from
being read into memory whole), makes the whole file invalid (``InputError`` naming file and line),
unless ``skip_bad_lines`` is set (a write cut off by a full disk leaves one broken line): then the
line is skipped, counted (``RunData.bad_line_count``) and listed (the first ``MAX_BAD_LISTED``
messages). Even then a file with bad lines and no valid line (no line read without a problem: a
results.jsonl given as events.jsonl, or alarm lines that all lack a required key) is the wrong
file, not a run without alarms, and raises ``InputError``; each file is judged on its own lines.
Blank lines are skipped. The files are hashed (sha256) for the report's provenance.

status.json (``read_status``, ``--status``; decision P2D-08): the evidence of how much of each
channel a run analysed. The keys read are a declared contract of the producers
(``common/event_types.EVAL_STATUS_CHANNEL_KEYS`` and ``EVAL_STATUS_RULES_KEYS``): a JSON object
whose ``channels`` list holds, per channel, ``channel_id`` (string), ``status`` (string; a
channel that ran to the end of its file says ``finished``), ``analysis_fps`` (a number > 0 and at
most ``MAX_ANALYSIS_FPS``, 1000, which is ``common/event_types.EVAL_STATUS_MAX_ANALYSIS_FPS``: the
product samples at 0.5..30 per second, ``pipeline.sample_fps``, and an extreme rate could shrink the
exposure towards 0 and make the FA rate infinite; the supervisor rejects a worker report that would
put a value outside these bounds into status.json) and
``rules`` (absent or null when the channel runs no rules, else an object whose ``observed`` is a
whole number >= 0: the samples the rule engine judged, without paused, unobserved and repeated
samples; time disarmed by a schedule still counts). Analysed seconds = rules.observed /
analysis_fps (0 without rules). Every other key is ignored. The file must be a regular file of at
most 16 MiB of UTF-8 JSON; any other shape is an ``InputError`` naming the file and the JSON path.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator

from ..common.event_types import EVAL_STATUS_CHANNEL_KEYS, EVAL_STATUS_MAX_ANALYSIS_FPS, EVAL_STATUS_RULES_KEYS
from ..common.masking import mask_text, safe_exc
from .gt import TOTAL_KEY, Box, is_finite_number

MAX_LINE_BYTES = 16 << 20  # longer lines are malformed (read in chunks, never whole)
MAX_STATUS_BYTES = 16 << 20  # a status.json is a few KB per channel
STATUS_CHANNEL_KEYS = EVAL_STATUS_CHANNEL_KEYS  # ("channel_id", "status", "analysis_fps")
STATUS_RULES_KEYS = EVAL_STATUS_RULES_KEYS  # ("observed",)
MAX_OBSERVED = 1 << 53  # rules.observed above this is no sample count (and would not convert to a float)
# analysis_fps above this is no real rate (pipeline.sample_fps is at most 30); the supervisor applies
# the same bound to worker reports
MAX_ANALYSIS_FPS = EVAL_STATUS_MAX_ANALYSIS_FPS
MAX_BAD_LISTED = 100  # skipped lines listed by message; RunData.bad_line_count counts all of them
_CHUNK = 1 << 20


class InputError(ValueError):
    """Invalid run input (events.jsonl, candidates.jsonl, channel mapping)."""


@dataclass(frozen=True, slots=True)
class AlarmRecord:
    run: int  # 1-based run number (order of the events files)
    line: int  # 1-based line number in events.jsonl
    channel: str  # channel id in the run
    type: str
    zone: str
    t: float  # t_alarm: media time of the notification
    box_t: float  # media time of the boxes (evidence_t when the line has it, else t)
    boxes: tuple[Box, ...] = ()  # usable boxes
    bad_boxes: int = 0  # boxes with null, non-finite or empty coordinates
    event_id: str | None = None
    notify: str | None = None
    onset_t: float | None = None  # the incident's onset (the first person's), see the module docstring
    dwell_s: float | None = None  # loitering: dwell of the alarm's evidence person at t
    rule: str | None = None  # the alarm line's rule id (None when absent or not a string)

    @property
    def order(self) -> tuple[float, int, int]:
        return (self.t, self.run, self.line)


@dataclass(frozen=True, slots=True)
class SuppressedRecord:
    """A person who could have matched a GT event but got no alarm of their own: a suppressed
    candidate (candidates.jsonl) or, with ``source`` "events", the merge evidence of an update
    new_person line (module docstring)."""

    run: int
    line: int  # 1-based line number in candidates.jsonl (in events.jsonl for source "events")
    channel: str
    type: str
    zone: str
    t: float  # media time of the line (a candidate's firing time): the window test uses it
    boxes: tuple[Box, ...] = ()
    reason: str | None = None
    evidence_t: float | None = None  # media time of the boxes when the line has evidence_t (else t)
    event_id: str | None = None  # the incident it was merged into or opened
    alarmed: bool = False  # the run's events.jsonl has an alarm line of event_id (read_run sets it)
    source: str = "candidates"  # "candidates" or "events" (an update new_person line)

    @property
    def box_t(self) -> float:
        """Media time of the boxes (``evidence_t``, else ``t``): the box test uses it."""
        return self.t if self.evidence_t is None else self.evidence_t

    @property
    def order(self) -> tuple[float, int, int]:
        return (self.t, self.run, self.line)


@dataclass(slots=True)
class RunData:
    run: int
    events_path: str
    candidates_path: str | None = None
    alarms: list[AlarmRecord] = field(default_factory=list)
    suppressed: list[SuppressedRecord] = field(default_factory=list)
    kinds: dict[str, int] = field(default_factory=dict)  # events.jsonl lines by kind
    candidate_lines: int = 0
    bad_lines: list[str] = field(default_factory=list)  # "file:line: problem", the first MAX_BAD_LISTED
    events_sha256: str = ""
    candidates_sha256: str | None = None
    merge_updates: list[SuppressedRecord] = field(default_factory=list)  # update new_person lines used
    bad_line_count: int = 0  # every skipped line (skip_bad_lines only)

    def channels(self) -> list[str]:
        return sorted({a.channel for a in self.alarms} | {s.channel for s in self.suppressed}
                      | {s.channel for s in self.merge_updates})


class _BadLine(Exception):
    pass


def read_run(events_path: str | Path, candidates_path: str | Path | None = None, *, run: int = 1,
             skip_bad_lines: bool = False) -> RunData:
    """Read one run's files (``InputError`` on an unreadable file, on a file without any valid line
    of its kind or, unless ``skip_bad_lines``, on a malformed line)."""
    data = RunData(run=run, events_path=str(events_path),
                   candidates_path=None if candidates_path is None else str(candidates_path))
    alarmed: set[tuple[str, str]] = set()  # (channel, event_id) of the alarm lines
    updates: list[tuple[str | None, SuppressedRecord]] = []  # (via, merge evidence)
    h = hashlib.sha256()
    valid = 0  # lines read without a problem (a line counts in data.kinds before it is parsed)
    for no, obj in _objects(events_path, h, data, skip_bad_lines):
        try:
            kind = obj.get("kind")
            if not isinstance(kind, str):
                raise _BadLine("no 'kind' string (is this an events.jsonl file?)")
            data.kinds[kind] = data.kinds.get(kind, 0) + 1
            if kind == "alarm":
                a = _alarm(obj, run, no)
                data.alarms.append(a)
                if a.event_id is not None:
                    alarmed.add((a.channel, a.event_id))
            elif kind == "update":
                found = _merge_update(obj, run, no)
                if found is not None:
                    updates.append(found)
            valid += 1
        except _BadLine as exc:
            _bad(data, events_path, no, str(exc), skip_bad_lines)
    data.events_sha256 = h.hexdigest()
    _require_valid(data, events_path, 0, valid > 0, "a valid events.jsonl line")
    if candidates_path is not None:
        h = hashlib.sha256()
        bad_before, valid = data.bad_line_count, 0
        for no, obj in _objects(candidates_path, h, data, skip_bad_lines):
            try:
                data.candidate_lines += 1
                suppressed = obj.get("suppressed")
                if not isinstance(suppressed, bool):
                    raise _BadLine("no boolean 'suppressed' (is this a candidates.jsonl file?)")
                if suppressed:
                    data.suppressed.append(_suppressed(obj, run, no, alarmed))
                valid += 1
            except _BadLine as exc:
                _bad(data, candidates_path, no, str(exc), skip_bad_lines)
        data.candidates_sha256 = h.hexdigest()
        _require_valid(data, candidates_path, bad_before, valid > 0, "a valid candidates.jsonl line")
    data.merge_updates = [
        replace(rec, alarmed=rec.event_id is not None and (rec.channel, rec.event_id) in alarmed)
        for via, rec in updates if not (via == "candidate" and candidates_path is not None)]
    return data


def _bad(data: RunData, path: str | Path, no: int, problem: str, skip: bool) -> None:
    msg = f"{path}:{no}: {problem}"
    if not skip:
        raise InputError(msg)
    data.bad_line_count += 1
    if len(data.bad_lines) < MAX_BAD_LISTED:
        data.bad_lines.append(msg)


def _require_valid(data: RunData, path: str | Path, bad_before: int, valid: bool, what: str) -> None:
    """A file whose lines were all skipped is the wrong file, not a run without alarms."""
    bad = data.bad_line_count - bad_before
    if bad and not valid:
        raise InputError(f"{path}: none of its lines is {what} ({bad} malformed); is this the right file?")


def _objects(path: str | Path, h: Any, data: RunData, skip: bool) -> Iterator[tuple[int, dict]]:
    try:
        f = open(path, "rb")
    except OSError as exc:
        raise InputError(f"cannot read {path}: {safe_exc(exc)}") from None
    with f:
        no = 0
        while True:
            try:
                raw = f.readline(MAX_LINE_BYTES + 1)
                too_long = len(raw) > MAX_LINE_BYTES
                if too_long:  # hash and drop the rest of the line without holding it
                    h.update(raw)
                    end = raw.endswith(b"\n")
                    while not end:
                        chunk = f.readline(_CHUNK)
                        h.update(chunk)
                        end = not chunk or chunk.endswith(b"\n")
            except OSError as exc:
                raise InputError(f"cannot read {path}: {safe_exc(exc)}") from None
            if too_long:
                no += 1
                _bad(data, path, no, f"line longer than {MAX_LINE_BYTES} bytes", skip)
                continue
            if not raw:
                return
            no += 1
            h.update(raw)
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                _bad(data, path, no, "not UTF-8", skip)
                continue
            if not text.strip():
                continue
            try:
                obj = json.loads(text, parse_constant=_no_constant)
            except (ValueError, RecursionError) as exc:
                _bad(data, path, no, f"not JSON ({mask_text(str(exc))})", skip)
                continue
            if not isinstance(obj, dict):
                _bad(data, path, no, "not a JSON object", skip)
                continue
            yield no, obj


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not a number")


def _alarm(obj: dict, run: int, no: int) -> AlarmRecord:
    t = _num(obj, "t")
    ev_t = obj.get("evidence_t")
    box_t = t if ev_t is None else _num(obj, "evidence_t")
    boxes, bad = _boxes(obj)
    channel, typ = _text(obj, "ch"), _text(obj, "type")  # in this order, as before (the first problem is named)
    if typ == TOTAL_KEY:
        raise _BadLine(f"'type' must not be '{TOTAL_KEY}' (it names the report's all-types total)")
    return AlarmRecord(run=run, line=no, channel=channel, type=typ, zone=_text(obj, "zone"),
                       t=t, box_t=box_t, boxes=boxes, bad_boxes=bad, event_id=_opt_text(obj, "event_id"),
                       notify=_opt_text(obj, "notify"), onset_t=_opt_num(obj, "onset_t"),
                       dwell_s=_opt_num(obj, "dwell_s"), rule=_lenient_text(obj, "rule"))


def _suppressed(obj: dict, run: int, no: int, alarmed: set[tuple[str, str]]) -> SuppressedRecord:
    boxes, _ = _boxes(obj)
    channel = _text(obj, "ch")
    event_id = _opt_text(obj, "event_id")
    return SuppressedRecord(run=run, line=no, channel=channel, type=_text(obj, "type"), zone=_text(obj, "zone"),
                            t=_num(obj, "t"), boxes=boxes, reason=_opt_text(obj, "reason"),
                            evidence_t=_opt_num(obj, "evidence_t"), event_id=event_id,
                            alarmed=event_id is not None and (channel, event_id) in alarmed)


def _merge_update(obj: dict, run: int, no: int) -> tuple[str | None, SuppressedRecord] | None:
    """(via, merge evidence) of an update line, or None when the line is no merge evidence (module
    docstring); ``alarmed`` is set once the whole file is read."""
    if obj.get("cause") != "new_person" or obj.get("type") is None or obj.get("boxes") in (None, []):
        return None
    boxes, _ = _boxes(obj)
    rec = SuppressedRecord(run=run, line=no, channel=_text(obj, "ch"), type=_text(obj, "type"),
                           zone=_text(obj, "zone"), t=_num(obj, "t"), boxes=boxes, reason="merged",
                           evidence_t=_opt_num(obj, "evidence_t"), event_id=_opt_text(obj, "event_id"),
                           source="events")
    return _opt_text(obj, "via"), rec


def _text(obj: dict, key: str) -> str:
    v = obj.get(key)
    if not isinstance(v, str) or not v:
        raise _BadLine(f"'{key}' must be a non-empty string")
    return v


def _opt_text(obj: dict, key: str) -> str | None:
    v = obj.get(key)
    if v is None:
        return None
    if not isinstance(v, str):
        raise _BadLine(f"'{key}' must be a string or null")
    return v


def _lenient_text(obj: dict, key: str) -> str | None:
    v = obj.get(key)
    return v if isinstance(v, str) and v else None


def _num(obj: dict, key: str) -> float:
    v = obj.get(key)
    if not is_finite_number(v):
        raise _BadLine(f"'{key}' must be a finite number")
    return float(v)


def _opt_num(obj: dict, key: str) -> float | None:
    return None if obj.get(key) is None else _num(obj, key)


def _boxes(obj: dict) -> tuple[tuple[Box, ...], int]:
    raw = obj.get("boxes")
    if not isinstance(raw, list):
        raise _BadLine("'boxes' must be a list")
    good: list[Box] = []
    bad = 0
    for b in raw:
        if not isinstance(b, list) or len(b) != 4:
            raise _BadLine("every box must be [x1, y1, x2, y2]")
        vals = []
        for v in b:
            if v is None:
                vals.append(math.nan)
            elif isinstance(v, bool) or not isinstance(v, (int, float)):
                raise _BadLine("box coordinates must be numbers or null")
            else:  # an integer beyond the float range is unusable like an infinite coordinate
                vals.append(float(v) if is_finite_number(v) else math.nan)
        x1, y1, x2, y2 = vals
        if all(math.isfinite(v) for v in vals) and x2 > x1 and y2 > y1:
            good.append((x1, y1, x2, y2))
        else:
            bad += 1
    return tuple(good), bad


# ---------------------------------------------------------------------- status.json (--status)
@dataclass(frozen=True, slots=True)
class StatusChannel:
    """One ``channels`` entry of a run's status.json (the keys the eval reads)."""

    channel_id: str
    status: str
    analysis_fps: float
    observed: int | None = None  # rules.observed; None when the channel runs no rules

    @property
    def analysed_s(self) -> float:
        """Seconds the rule engine judged: rules.observed / analysis_fps (0 without rules)."""
        return 0.0 if self.observed is None else self.observed / self.analysis_fps


@dataclass(frozen=True, slots=True)
class StatusData:
    run: int  # the events file it belongs to (1-based, the same order)
    path: str
    sha256: str
    channels: tuple[StatusChannel, ...] = ()


def read_status(path: str | Path, *, run: int = 1) -> StatusData:
    """Read the exposure evidence of one run's status.json (module docstring; ``InputError`` on an
    unreadable file or any other shape). Opened without blocking and checked to be a regular file
    before anything is read, so a FIFO or a device at the path is refused, not waited on."""
    raw = _read_regular(path, MAX_STATUS_BYTES, "status file")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise InputError(f"status file {path} is not UTF-8 text") from None
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        raise InputError(f"status file {path} is not valid JSON: {mask_text(str(exc))}") from None
    if not isinstance(data, dict):
        raise InputError(f"status file {path}: expected a JSON object with a 'channels' list (is this a status.json?)")
    chans = data.get("channels")
    if not isinstance(chans, list):
        raise InputError(f"status file {path}: 'channels' must be a list (is this a status.json?)")
    out: list[StatusChannel] = []
    seen: set[str] = set()
    for i, c in enumerate(chans):
        where = f"{path}: channels[{i}]"
        if not isinstance(c, dict):
            raise InputError(f"status file {where}: expected an object")
        cid = c.get("channel_id")
        if not isinstance(cid, str) or not cid:
            raise InputError(f"status file {where}.channel_id: expected a non-empty string")
        if cid in seen:
            raise InputError(f"status file {where}.channel_id: {mask_text(cid)!r} is repeated")
        seen.add(cid)
        status = c.get("status")
        if not isinstance(status, str):
            raise InputError(f"status file {where}.status: expected a string")
        fps = c.get("analysis_fps")
        if not is_finite_number(fps) or not 0 < fps <= MAX_ANALYSIS_FPS:
            raise InputError(f"status file {where}.analysis_fps: expected a finite number > 0 and at most "
                             f"{MAX_ANALYSIS_FPS:g}")
        rules = c.get("rules")
        observed = None
        if rules is not None:
            if not isinstance(rules, dict):
                raise InputError(f"status file {where}.rules: expected an object or null")
            observed = rules.get("observed")
            if isinstance(observed, bool) or not isinstance(observed, int) or not 0 <= observed <= MAX_OBSERVED:
                raise InputError(f"status file {where}.rules.observed: expected a whole number from 0 to "
                                 f"{MAX_OBSERVED}")
        entry = StatusChannel(cid, status, float(fps), observed)
        if not math.isfinite(entry.analysed_s):
            raise InputError(f"status file {where}: rules.observed / analysis_fps is not a finite number of seconds")
        out.append(entry)
    return StatusData(run=run, path=str(path), sha256=hashlib.sha256(raw).hexdigest(), channels=tuple(out))


def _read_regular(path: str | Path, limit: int, what: str) -> bytes:
    """At most ``limit`` bytes of a regular file (``InputError`` otherwise)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as exc:
        raise InputError(f"cannot read {what} {path}: {safe_exc(exc)}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise InputError(f"{what} {path} is not a regular file")
        chunks: list[bytes] = []
        size = 0
        while size <= limit:
            b = os.read(fd, min(_CHUNK, limit + 1 - size))
            if not b:
                break
            chunks.append(b)
            size += len(b)
    except OSError as exc:
        raise InputError(f"cannot read {what} {path}: {safe_exc(exc)}") from None
    finally:
        os.close(fd)
    if size > limit:
        raise InputError(f"{what} {path} is larger than {limit >> 20} MiB")
    return b"".join(chunks)
