"""Contracts between the rule engine, the incident/event layer, the media service and the
evaluation harness (analysis 9.1 P2: MUST-04 rules, MUST-05 AC2 incidents, MUST-06 snapshots and
clips, MUST-13 AC3 evaluation).

Data flow per channel, on the inference engine's emit thread, in sample order (after the per-channel
reorder and the tracker)::

    InferResult (ok: detections + TrackReport; other statuses: no observation)
        --rules (qsentry.rules)-->  RuleOutput(candidates, rule states)
        --events (qsentry.events)--> candidates.jsonl, events.jsonl
                                     MediaRequest --media (qsentry.media)--> MediaResult

Times
    ``t_s``, ``onset_s`` and every other ``*_s`` media time are PTS seconds on the channel's
    timeline: the same value as ``"t"`` in results.jsonl (``SampleMeta.pts_s``, with the file-loop
    offset). ``*_ns`` values are pipeline-clock nanoseconds (monotonic in live mode, PTS-derived in
    video-clock mode, ``common/clock.py``). Wall time for schedules and reports comes from the
    channel clock's ``wall_ns``: the real wall clock in live mode; in video-clock mode the PTS-derived
    time anchored at ``VideoClock.origin_wall_ns`` (default 0 = 1970-01-01T00:00:00Z).
    Everything a video-clock run writes must be derived from PTS only, so that reruns are
    byte-identical per channel (MUST-13 AC2).

Boxes are source-frame pixels ``(x1, y1, x2, y2)``, like ``Detections.boxes``. Classes are
``ProductClass`` values.

JSONL files (one JSON object per line, written in sample order per channel; keys below are the
core every writer must emit and every reader may rely on; writers may add keys):

``candidates.jsonl`` -- every candidate, alarmed or suppressed, one line per candidate::

    {"ch", "seq", "t", "rule", "type", "zone", "trigger", "onset_t", "track_ids", "boxes", "count",
     "dwell_s", "direction", "severity", "ruleset", "suppressed": bool, "reason": str | null,
     "event_id": str | null}

``reason`` is null for the candidate that raised an alarm, else why it was suppressed (e.g.
"merged", "pending", "rate_cap", "cooldown", "schedule"); ``event_id`` names the incident it was
merged into or that it opened. A candidate whose evidence sample is older than its firing sample
(``Candidate.evidence_t_s`` set) also carries ``evidence_t``, the media time of its ``boxes``
(``t`` stays the firing time); without that key the boxes were seen at ``t``.

KPI-04 (decision P2D-02): candidates = alarms raised by a candidate + suppressed candidates. On
the files: candidate lines = alarm lines with a non-null ``candidate_id`` + candidate lines with
``suppressed`` true. In status.json, per channel (``channels[].events``): ``candidates`` =
``alarms_from_candidates`` + the sum of ``suppressed`` (``alarms_by_cause`` counts every alarm by
the cause of ``ALARM_CAUSES``). Three kinds of alarm are raised by a sample, not by a candidate,
and have ``candidate_id`` null: a confirmed alarm (``confirm_s`` > 0), a periodic re-notification
(``renotify_s`` > 0) and a re-notification for people the rule state brought (``cause``
"new_person" without a candidate). Join rule: a candidate line with reason "pending" whose
``event_id`` has an alarm line with ``cause`` "confirmed" was handed over to that alarm.

``events.jsonl`` -- incident lifecycle, one line per change::

    {"kind": "alarm", "event_id", "notify": "first" | "renotify", "type", "ch", "zone", "rule",
     "ruleset", "severity", "t", "onset_t", "seq", "track_ids", "boxes", "count", "dwell_s",
     "direction", "trigger", "dup_count", "frame_capture_at", "capture_clock"}
    {"kind": "update", "event_id", "ch", "t", "count", "dup_count", "track_ids"}
    {"kind": "update", "cause": "new_person", "event_id", "ch", "t", "count", "dup_count", "track_ids",
     "type", "zone", "rule", "boxes", "new_track_ids", "new_persons", "evidence_t", "via"}
    {"kind": "end", "event_id", "ch", "t", "reason", "dup_count", "duration_s"}
    {"kind": "media", "event_id", "ch", "media": "snapshot" | "clip", "state", "path", "sha256",
     "start_t", "end_t"}

An "alarm" line is a notification (the evaluation counts alarms; a "renotify" alarm of the same
incident is a duplicate if it falls in the same ground-truth interval). ``t`` is the media time of
the sample that caused the line. ``event_id`` is a UUID string, deterministic in video-clock mode.

Optional alarm keys the evaluation harness reads (written by ``qsentry.events``; documentation only):
``evidence_t`` is the media time of the evidence boxes (earlier than ``t`` for confirmed and periodic
alarms, and for candidates whose subject was not observed in the firing sample: see
``Candidate.ev_t_s``); ``onset_t`` is the incident's onset, i.e. the first person's, also on a
re-notification; ``dwell_s`` is the dwell of the alarm's own evidence person at ``t`` (loitering).
``rule`` (a core key) names the rule that raised the alarm. ``evidence_candidate_id`` (P2D-02) is
written only on alarm lines whose ``cause`` is "confirmed" or "periodic": the ``candidate_id`` of
the incident's evidence candidate (its last candidate, whose ``boxes`` and ``evidence_t`` the line
carries; ``candidate_id`` stays null). Every other alarm line has no such key: a candidate-raised
alarm names its candidate in ``candidate_id``, a re-notification for people of the rule state has
no candidate.

Media requests (``MediaRequest.request_id`` and ``rel_path``, decision P2D-03): the first alarm of an
incident asks for ``<event_id>:snapshot`` and ``<event_id>:clip`` at its evidence sample, files
``<channel>/<YYYYMMDD>/<event_id>_snapshot.jpg`` and ``..._clip.mp4``. A re-notification alarm (new
person or periodic) asks for ``<event_id>:snapshot:<n>`` only when the incident has no snapshot
request yet for its evidence sample (the same ``evidence_t`` and evidence ``seq``), and for
``<event_id>:clip:<n>`` only when its evidence sample lies outside every clip window already
requested for the incident (incident clock; a window always covers its own evidence sample, also
with clip_pre_s = clip_post_s = 0); ``n`` = 1, 2, ... per incident and kind, files
``<channel>/<YYYYMMDD>/<event_id>_<n>_snapshot.jpg`` and ``..._<n>_clip.mp4`` (the retention product
layout). An alarm held back by the hourly cap asks for nothing.

``update`` lines with ``"cause": "new_person"`` (a person joined a notified incident, or joined a
pending one and was counted when it was confirmed: then the line follows the confirmed alarm in the
same sample; MUST-05 AC2) also carry ``type`` (the rule type, as on alarm lines), ``zone``,
``rule``, ``boxes`` (the newcomers' boxes, source pixels, at ``evidence_t``), ``new_track_ids``
(their track ids, sorted; ``[]`` when the newcomers have none), ``new_persons`` (how many joined,
``len(boxes)`` when every newcomer has a box),
``evidence_t`` (media time of ``boxes``) and ``via``: ``"candidate"`` when a candidate brought them
(that candidate is also in candidates.jsonl) or ``"state"`` when the rule state's track ids did
(no candidate line exists). The evaluation harness reads these lines as merge evidence: a person
merged into an incident without an alarm of their own. Readers must accept ``update`` lines without
these keys (files written before they existed): such a line is no merge evidence.

``media`` lines may also carry the keys of ``MEDIA_LINE_DETAIL_KEYS``, copied from
``MediaResult.detail`` when present (``error`` and ``reason`` masked and cut to 1000 characters with
``common.masking.mask_capped``, the same in both layouts), and, when a request was refused (by
``MediaService.request`` or by a SKIPPED result marked with ``detail["refused"]``),
``"reason": "refused"`` and ``"refused"``: the ``MediaRefusal`` value. Nothing else of ``detail``
is copied (``free_mb`` and timings are not deterministic). ``ch``, ``event_id`` and ``media`` come
from the request, never from the media service's result. A request without a final result when
the incident layer stops gets one ``failed`` line (``path``, ``sha256``, ``start_t`` and ``end_t``
null, ``size_bytes`` 0, ``error`` and ``reason`` "no final result from the media service at stop").
Clip lines also carry ``gop_s`` (the longest keyframe interval the packet ring measured on the
clip's timeline up to the alarm's evidence sample, the request's ``t_s``; null when that sample is
in the timeline's first GOP or the ring cannot tell) and ``preroll_within_gop`` (true when nothing of the pre-roll was evicted from the
packet ring, whether or not the GOP is known; otherwise null when ``gop_s`` is null, else whether
the evicted part, counted from the timeline's first keyframe, is at most ``gop_s``) in their
GENERATING and final lines (decision P2D-12); ``truncated`` keeps its meaning (the clip ended
early). In live mode the event log writes ``alarm`` and ``media`` lines at once (urgent), the other
lines within its flush interval.

status.json keys the evaluation harness reads (``qsentry eval --status``, decision P2D-08; their
producers must not rename or remove them): per entry of ``channels``, the keys of
``EVAL_STATUS_CHANNEL_KEYS`` and, in its ``rules`` object (absent or null without rules), the keys of
``EVAL_STATUS_RULES_KEYS``. Its ``analysis_fps`` is a number > 0 and at most
``EVAL_STATUS_MAX_ANALYSIS_FPS``: the evaluation refuses any other, and the supervisor rejects a
worker report that would put one there.
"""

from __future__ import annotations

import enum
import json
from dataclasses import dataclass, field
from typing import Protocol

Box = tuple[float, float, float, float]


class RuleType(str, enum.Enum):
    """Event type keys of the rule engine (analysis 7.1)."""

    INTRUSION = "intrusion"
    LOITERING = "loitering"
    LINE_CROSSING = "line_crossing"


class Trigger(str, enum.Enum):
    """What made a rule fire."""

    ID_FREE = "id_free"  # detections only, no track needed (MUST-04 AC1)
    TRACK = "track"  # a confirmed track (hysteresis, dwell, segment crossing)
    OCCUPANCY = "occupancy"  # ID-free zone occupancy timer (one-person zones, analysis R-E4)


@dataclass(frozen=True, slots=True)
class Candidate:
    """One firing of one rule for one subject (a rising edge, not every sample the condition holds).

    ``subject`` identifies what fired within the rule: ``"track:<id>"`` for track-based firings,
    ``"zone"`` for ID-free firings, ``"occupancy"`` for the occupancy timer.

    Evidence: every box of ``boxes`` was seen in one sample, the *evidence sample*. It is the firing
    sample (``seq``/``pts``/``t_s``) unless ``evidence_t_s`` is set: a track rule firing while its track
    is lost carries the track's last observed box and that observation's time, PTS and sequence
    number (a track loitering rule never fires while its track is lost: it fires at a sample where
    the track is observed with its anchor in the zone, decision P2D-01, so its evidence is always the
    firing sample). An occupancy firing happens at a hit sample, so its evidence is the firing sample
    (fields None), and ID-free firings are always evidenced by the firing sample. Producers set
    either none or all three ``evidence_*`` fields; consumers read ``ev_t_s``, ``ev_pts`` and
    ``ev_seq``.
    """

    channel_id: str
    channel_idx: int
    seq: int
    pts: int
    t_s: float  # media time of the firing sample (the alarm time t_alarm in evaluation)
    rule_id: str
    rule_type: RuleType
    zone_id: str  # id of the zone or line of the rule
    trigger: Trigger
    subject: str
    onset_s: float  # when the condition began: first in-zone sample, zone entry (loitering), crossing
    severity: int
    ruleset_id: str  # 16 hex digits: hash of the channel's ruleset snapshot (zones, lines, rules, schedules)
    track_ids: tuple[int, ...] = ()
    boxes: tuple[Box, ...] = ()  # evidence boxes at ev_t_s (the objects that satisfied the rule)
    classes: tuple[int, ...] = ()  # aligned with boxes
    count: int = 0  # objects of the rule's classes in the zone at t_s
    dwell_s: float | None = None  # loitering: t_s - entry
    direction: str | None = None  # line crossing: "a_to_b" or "b_to_a"
    t_capture_ns: int = 0  # from SampleMeta (frame_capture_at, analysis 7.1)
    capture_source: str = "recv"
    # The sample the evidence boxes were seen in, when it is older than the firing sample (a lost
    # track fires with its last observed box). None means the firing sample itself (``seq``,
    # ``pts``, ``t_s``); read them through ``ev_seq``/``ev_pts``/``ev_t_s``.
    evidence_t_s: float | None = None  # media time of the evidence sample
    evidence_pts: int | None = None  # its PTS in stream ticks (``SampleMeta.pts``)
    evidence_seq: int | None = None  # its sequence number (``SampleMeta.seq``)

    @property
    def ev_t_s(self) -> float:
        """Media time of the evidence boxes (``evidence_t`` of alarm lines, the snapshot time)."""
        return self.t_s if self.evidence_t_s is None else self.evidence_t_s

    @property
    def ev_pts(self) -> int | None:
        """PTS (stream ticks) of the evidence sample; ``pts`` when the firing sample is the evidence."""
        return self.pts if self.evidence_t_s is None else self.evidence_pts

    @property
    def ev_seq(self) -> int | None:
        """Sequence number of the evidence sample (``MediaRequest.seq``); ``seq`` when it is the firing one."""
        return self.seq if self.evidence_t_s is None else self.evidence_seq


@dataclass(frozen=True, slots=True)
class RuleState:
    """Per sample and rule: is the rule's condition currently true for at least one subject?
    The incident layer uses it to release incidents (condition clear for a while), and confirmed
    and periodic alarm lines take ``count`` and ``track_ids`` from it. A track loitering rule's
    ``active``, ``count`` and ``track_ids`` cover only the stays it has fired for (decision P2D-01:
    a stay that reached its dwell while its track was lost or its anchor was outside the zone is not
    in the state until it fires; its occupancy timer, once fired, also keeps it active). A rule with
    a heading condition lists only the subjects that met it."""

    rule_id: str
    active: bool
    armed: bool = True  # False outside the rule's schedule
    count: int = 0
    track_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class RuleOutput:
    """What the rule engine returns for one sample of one channel.

    ``observed`` is False for samples that are not ``ok`` (dropped, error, skipped number): rules did
    not run, but media time still advances for the incident timers. ``paused`` is True while the
    channel's rules are paused (PTZ moving, preset left, tamper: MUST-04 AC7); no candidates then.
    """

    channel_id: str
    channel_idx: int
    seq: int
    t_s: float
    wall_s: float
    observed: bool
    paused: bool = False
    candidates: tuple[Candidate, ...] = ()
    states: tuple[RuleState, ...] = ()
    # Capture time of this sample (pipeline-clock ns, ``SampleMeta.t_capture_ns``) and its source, as
    # given to ``ChannelRules.update``; set on every output (observed or not, paused or not). The
    # incident layer stamps ``frame_capture_at`` of alarms raised without a candidate (confirmed,
    # periodic) with it. None: a producer that does not fill it (the incident layer then falls back
    # to the evidence candidate's capture time plus the incident-clock difference).
    t_capture_ns: int | None = None
    capture_source: str | None = None


class MediaKind(str, enum.Enum):
    SNAPSHOT = "snapshot"
    CLIP = "clip"


class MediaState(str, enum.Enum):
    GENERATING = "generating"  # clip: pre-roll written, post-roll still being recorded
    COMPLETE = "complete"
    # finished early (stream ended, reconnect, stop); covers less than asked. A pre-roll shortfall
    # alone never makes a clip truncated: shortfall_s, gop_s and preroll_within_gop describe it.
    TRUNCATED = "truncated"
    FAILED = "failed"
    SKIPPED = "skipped"  # not made: media off, queue full, disk below the watermark


class MediaRefusal(str, enum.Enum):
    """Why a media service refused a request: the falsy return value of ``MediaService.request`` and
    the value of ``detail["refused"]`` (``REFUSED_KEY``) of a SKIPPED result that stands for a refusal
    made on the far side (the ingest worker's bridge in the multi-process layout).

    Members are falsy, so ``if service.request(req):`` and ``bool(service.request(req))`` keep working;
    a plain ``False`` from a service that gives no reason reads as ``UNSPECIFIED`` (``refusal_of``).
    Only ``FULL`` is retryable, and only in live mode (``RETRYABLE_REFUSALS``): the queue, the
    channel's share of it or the command inbox was full at that moment. Video-clock services wait for
    room instead of refusing, so a refusal there is always final.
    """

    OFF = "off"  # media, or this kind, switched off
    FULL = "full"  # queue (or the channel's share of it, or the command inbox) full; live: retry later
    CLOSED = "closed"  # the service is closing or closed
    UNKNOWN_CHANNEL = "unknown_channel"  # no packet ring or no ingest worker for the channel
    TRANSPORT = "transport"  # multi-process: the worker is not connected, or a bounded retry ran out
    INVALID = "invalid"  # not a usable MediaRequest
    UNSPECIFIED = "unspecified"  # a plain False: the service gave no reason

    def __bool__(self) -> bool:
        return False


RETRYABLE_REFUSALS = frozenset({MediaRefusal.FULL})  # live mode only
REFUSED_KEY = "refused"  # MediaResult.detail key marking a SKIPPED result as a refusal (MediaRefusal value)
# MediaResult.detail keys the incident layer copies into events.jsonl media lines when present
# (deterministic values only; ``reason`` is masked and cut to 1000 characters). Producers:
# snapshots (frame_t, exact, corrupt, decode_errors), clips (requested_start_t, requested_end_t,
# shortfall_s, gop_s, preroll_within_gop, malformed_packets, partial_file_left), every non-complete
# state (reason). gop_s: float seconds or None; preroll_within_gop: bool or None (P2D-12).
MEDIA_LINE_DETAIL_KEYS = ("reason", "requested_start_t", "requested_end_t", "shortfall_s", "exact", "frame_t",
                          "corrupt", "decode_errors", "malformed_packets", "partial_file_left", "gop_s",
                          "preroll_within_gop")

# Keys of the incident layer's per-channel status counter ``alarms_by_cause`` (decision P2D-02), one
# per kind of alarm: raised by a candidate (a first alarm, cause "candidate"), confirmed, periodic,
# and the new-person re-notification raised by a candidate or by the rule state (cause
# "new_person" on the alarm line, with or without ``candidate_id``). Every key is always present.
ALARM_CAUSES = ("candidate", "confirmed", "periodic", "new_person_candidate", "new_person_state")

# status.json keys ``qsentry eval --status`` reads (decision P2D-08): in each entry of ``channels``
# (written by metrics.counters.ChannelCounters.snapshot) and in that entry's ``rules`` object
# (rules.engine.ChannelRules.stats; absent or null when the channel has no rules). Exposure of a
# normal clip = rules.observed / analysis_fps seconds; status tells whether the channel finished.
EVAL_STATUS_CHANNEL_KEYS = ("channel_id", "status", "analysis_fps")
EVAL_STATUS_RULES_KEYS = ("observed",)
# The largest channels[].analysis_fps of a status.json the evaluation reads (decision P2D-08; the
# product samples at most 30 per second, pipeline.sample_fps, and an extreme rate would shrink the
# exposure towards 0). One definition for both sides: eval.inputs.read_status refuses a larger one,
# and the supervisor rejects a worker report whose analysis_fps status.json would carry above it or
# at 0 or below (decision P2D-13), so the product never writes a status.json its evaluation refuses.
EVAL_STATUS_MAX_ANALYSIS_FPS = 1000.0


def refusal_of(outcome: object) -> MediaRefusal | None:
    """None when ``MediaService.request`` accepted (a truthy return), else the refusal reason."""
    if outcome:
        return None
    return outcome if isinstance(outcome, MediaRefusal) else MediaRefusal.UNSPECIFIED


def result_refusal(result: "MediaResult") -> MediaRefusal | None:
    """The refusal a SKIPPED result stands for (``detail["refused"]``), or None for any other result
    (including SKIPPED results without the marker, and unknown marker values)."""
    try:
        if MediaState(result.state) is not MediaState.SKIPPED:
            return None
        value = (result.detail or {}).get(REFUSED_KEY)
        return None if value is None else MediaRefusal(value)
    except (ValueError, TypeError, AttributeError):
        return None


@dataclass(frozen=True, slots=True)
class MediaRequest:
    """Ask the ingest side of a channel for a snapshot or a clip (analysis 6.1: qs-ingest owns the
    packet ring; the snapshot is re-decoded from the ring at source resolution, design 10장 7 option B).

    ``rel_path`` is relative to the media root and is chosen by the requester (deterministic in
    video-clock mode). Snapshots draw ``boxes`` (source pixels) with ``labels``.

    ``t_s``, ``pts`` and ``seq`` name one sample of the channel: the alarm's evidence sample
    (``Candidate.ev_t_s``/``ev_pts``/``ev_seq``), for the snapshot and the clip alike. ``seq`` (the
    channel's sample sequence number, ``SampleMeta.seq``) tells the media worker which timeline
    generation of its packet ring the request refers to (``PacketRing.generation_of``), so the answer
    does not depend on how far ingest has run ahead (MUST-13 AC2). None: unknown (an older requester);
    the worker then uses the ring generation it sees when the request arrives. JSON key ``"seq"``,
    written only when not None; a payload without it reads as None.
    """

    request_id: str
    kind: MediaKind
    channel_id: str
    channel_idx: int
    event_id: str
    t_s: float  # media time of the alarm's evidence sample (see above)
    pts: int | None  # its PTS in stream ticks, when known
    rel_path: str
    boxes: tuple[Box, ...] = ()
    labels: tuple[str, ...] = ()
    pre_s: float = 10.0  # clip: seconds before t_s (from the keyframe at or before t_s - pre_s)
    post_s: float = 20.0  # clip: seconds after t_s
    seq: int | None = None  # sequence number of the sample at t_s (timeline generation lookup)

    def to_json(self) -> bytes:
        d = {
            "request_id": self.request_id, "kind": self.kind.value, "channel_id": self.channel_id,
            "channel_idx": self.channel_idx, "event_id": self.event_id, "t_s": self.t_s, "pts": self.pts,
            "rel_path": self.rel_path, "boxes": [list(b) for b in self.boxes], "labels": list(self.labels),
            "pre_s": self.pre_s, "post_s": self.post_s,
        }
        if self.seq is not None:
            d["seq"] = self.seq
        return json.dumps(d, separators=(",", ":")).encode()

    @staticmethod
    def from_json(data: bytes | str) -> "MediaRequest":
        d = json.loads(data)
        return MediaRequest(
            request_id=str(d["request_id"]), kind=MediaKind(d["kind"]), channel_id=str(d["channel_id"]),
            channel_idx=int(d["channel_idx"]), event_id=str(d["event_id"]), t_s=float(d["t_s"]),
            pts=None if d.get("pts") is None else int(d["pts"]), rel_path=str(d["rel_path"]),
            boxes=tuple(tuple(float(v) for v in b) for b in d.get("boxes", ())),  # type: ignore[misc]
            labels=tuple(str(x) for x in d.get("labels", ())),
            pre_s=float(d.get("pre_s", 10.0)), post_s=float(d.get("post_s", 20.0)),
            seq=None if d.get("seq") is None else int(d["seq"]),
        )


@dataclass(frozen=True, slots=True)
class MediaResult:
    """State change of one media request. A clip reports GENERATING once its pre-roll is written and
    then exactly one final state (COMPLETE, TRUNCATED or FAILED); a snapshot reports one final state.
    ``start_t``/``end_t`` are the media times the file covers. ``error`` is already masked.
    A SKIPPED result with ``detail["refused"]`` (``REFUSED_KEY``, a ``MediaRefusal`` value) is a refusal
    made on the far side of a proxy; the incident layer treats it like a refused ``request()``."""

    request_id: str
    kind: MediaKind
    channel_idx: int
    event_id: str
    state: MediaState
    rel_path: str
    size_bytes: int = 0
    sha256: str = ""
    start_t: float | None = None
    end_t: float | None = None
    error: str | None = None
    detail: dict = field(default_factory=dict)

    def to_json(self) -> bytes:
        d = {
            "request_id": self.request_id, "kind": self.kind.value, "channel_idx": self.channel_idx,
            "event_id": self.event_id, "state": self.state.value, "rel_path": self.rel_path,
            "size_bytes": self.size_bytes, "sha256": self.sha256, "start_t": self.start_t, "end_t": self.end_t,
            "error": self.error, "detail": self.detail,
        }
        return json.dumps(d, separators=(",", ":")).encode()

    @staticmethod
    def from_json(data: bytes | str) -> "MediaResult":
        d = json.loads(data)
        return MediaResult(
            request_id=str(d["request_id"]), kind=MediaKind(d["kind"]), channel_idx=int(d["channel_idx"]),
            event_id=str(d["event_id"]), state=MediaState(d["state"]), rel_path=str(d["rel_path"]),
            size_bytes=int(d.get("size_bytes") or 0), sha256=str(d.get("sha256") or ""),
            start_t=None if d.get("start_t") is None else float(d["start_t"]),
            end_t=None if d.get("end_t") is None else float(d["end_t"]),
            error=d.get("error"), detail=dict(d.get("detail") or {}),
        )


class MediaService(Protocol):
    """Where the incident layer sends media requests (in-process or, in the multi-process layout, a
    proxy that forwards them to the ingest worker that owns the channel)."""

    def request(self, req: MediaRequest) -> "bool | MediaRefusal":
        """Queue a request. True when accepted (exactly one final result follows); otherwise a falsy
        value, a ``MediaRefusal`` (or plain False: ``MediaRefusal.UNSPECIFIED``), and the caller
        records the request as SKIPPED itself. Live mode never blocks. Video-clock mode may wait for
        room (up to about 120 s): never call it while holding a lock that other threads take. A call
        that waits returns ``MediaRefusal.CLOSED`` promptly once ``close()`` was called."""

    def poll_results(self) -> list[MediaResult]:
        """Results that arrived since the last call, in arrival order (thread-safe, non-blocking)."""

    def close(self) -> None: ...


class NullMediaService:
    """Media off: every request is refused (``MediaRefusal.OFF``)."""

    def request(self, req: MediaRequest) -> "bool | MediaRefusal":
        return MediaRefusal.OFF

    def poll_results(self) -> list[MediaResult]:
        return []

    def close(self) -> None:
        pass
