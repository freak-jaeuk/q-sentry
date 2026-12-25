"""Incident and event layer (analysis MUST-05 AC2, R-E5, SHOULD-08, 7.3 event table, 7.5 (3)).

The rule engine turns every sample of a channel into a ``RuleOutput`` (candidates: rising edges
of rule conditions; states: is each rule's condition true now, is the rule armed).
:class:`EventProcessor` turns that stream into

* ``candidates.jsonl``: every candidate with its decision (alarm, or suppressed and why) and the
  incident it belongs to (SHOULD-08); ``evidence_t`` when its boxes were seen in an older sample
  than the firing one (``Candidate.evidence_t_s``). KPI-04 (decision P2D-02): candidates = alarms
  raised by a candidate + suppressed candidates. Three kinds of alarm are raised by a sample, not by
  a candidate (``candidate_id`` null): confirmed, periodic, and the re-notification for people of
  the rule state. On the files: candidate lines = alarm lines with a non-null ``candidate_id`` +
  suppressed candidate lines; in ``stats()``: ``candidates`` = ``alarms_from_candidates`` + the sum
  of ``suppressed``, with every emitted alarm counted once in ``alarms_by_cause`` (the keys of
  ``ALARM_CAUSES``: ``candidate``, ``confirmed``, ``periodic``, ``new_person_candidate``,
  ``new_person_state``). Join rule: a ``pending`` candidate whose ``event_id`` has a ``confirmed``
  alarm line was handed over to that alarm;
* ``events.jsonl``: the life cycle of notified incidents (``alarm``, ``update``, ``end``,
  ``media``) and ``channel`` lines (noisy / normal). An alarm's ``boxes``, ``evidence_t`` and
  ``evidence_seq`` are its evidence: the candidate that raised it, or the incident's last one for an
  alarm raised by a sample, at that candidate's evidence sample (``Candidate.ev_t_s``/``ev_seq``);
  a confirmed or periodic alarm names that candidate in ``evidence_candidate_id`` (only these two
  causes carry the key);
* snapshot and clip requests to a ``MediaService`` (MUST-06) at the alarm's evidence sample (its
  time, PTS and sequence number), and a ``media`` line per request outcome: the first alarm of an
  incident asks for both; a re-notification (decision P2D-03) asks only for new evidence: a
  snapshot when the incident has no snapshot request yet for its evidence sample, a clip when that
  sample lies outside every clip the incident requested (``_request_media``).

Time
----
Every timer runs on a per-channel incident clock ``tau`` (seconds) built from the media time
``t_s``: it advances by the PTS difference between consecutive samples of the channel. When the
timeline is discontinuous (``t_s`` goes back, e.g. a new RTSP session, or jumps more than 5 s) it
advances by the difference of ``wall_s`` instead (0 if that is negative). In video-clock mode
both are PTS-derived, so everything below is reproducible. Unobserved samples (``observed`` False)
advance the clock like any other sample. The clip's extra post-roll (how far the alarm lies
behind its evidence sample, so that the clip still ends ``clip_post_s`` after the alarm) is
measured on this clock too: the clock since the incident's last candidate plus that candidate's
own evidence age, so a timeline reset in between neither inflates nor cuts it.

Incidents (one state machine per channel, zone and rule; R-E5)
--------------------------------------------------------------
States: idle (no entry), pending, active, releasing, cooldown. A rule's condition is *active* in
an observed sample when its ``RuleState.active`` is true or the sample has a candidate of that
key; an observed sample without a state for the rule counts as inactive.

1. A candidate while the key is idle opens an incident (new ``event_id``). With ``confirm_s`` 0
   it alarms at once (``notify: first``, ``cause: candidate``) unless the hourly cap is reached.
   With ``confirm_s`` > 0 the incident is pending: its candidates are suppressed with reason
   ``pending``; it alarms (``cause: confirmed``) at the first observed sample with the condition
   active once ``confirm_s`` has passed since it opened, and is dropped without any event line at
   the first observed sample with the condition inactive.
2. A candidate while the incident is pending, active or releasing is merged: ``dup_count`` + 1,
   reason ``merged`` (``pending`` while pending). An ID switch (same person, new track id) is a
   merge, never a second alarm. A candidate that brings a *new person* (below) adds to the
   incident's person count (``update`` line, ``cause: new_person``, ``via: candidate``) and, if the
   rule's ``renotify_new_person`` is set, re-notifies (``alarm``, ``notify: renotify``; the
   candidate is then not suppressed). So does, in an active or releasing incident that an ID-free
   candidate joined, a track of the rule's ``RuleState.track_ids`` that the tracker observes in this
   sample, that has a box in ``track_boxes`` and that is no subject and matches none (``via:
   state``): the ID-free trigger fires once per occupancy episode, so a person entering an occupied
   zone brings no candidate. (Track-based firings bring one candidate per person, so their rule
   states are not used to count people; a heading rule's state lists only the people who met the
   heading, and a loitering rule's state only the people it fired for.) A pending incident counts
   such people from the sample that confirms it, before its alarm (so the alarm's ``persons`` has
   them); right after that alarm the same sample writes one ``update`` line (``cause:
   new_person``, ``via: state``) for them, with no re-notification. A
   confirmed alarm held back by the hourly cap (6) writes neither. People seen only while the
   incident was pending are not counted. The re-notification for people of the rule state (a
   notified incident) is raised by the sample (no candidate, ``candidate_id`` null) and carries
   the newcomers' track ids and boxes, seen at ``t`` (``subject`` null, ``classes`` and
   ``dwell_s`` unknown). Every ``new_person`` line
   carries the newcomers as merge evidence for the evaluation: ``type``, ``boxes``,
   ``new_track_ids``, ``evidence_t`` (the time of ``boxes``), ``via``.
3. Release: the incident ends (``end``, reason ``released``) when the condition has been observed
   inactive over samples spanning ``release_s``: from the first observed inactive sample after
   the last active one to the current observed inactive sample. Unobserved samples are neither
   presence nor absence: they never release an incident by themselves, and a hole of more than
   ``release_s`` between two observed samples restarts the inactive span.
4. Cooldown: after any end the key stays in cooldown until ``merge_window_s`` after the
   incident's *last candidate*. A candidate in cooldown reopens the same incident (same
   ``event_id``, ``update`` line ``cause: reopened``, reason ``cooldown``, no new alarm); it then
   runs as in 2 and 3 again. After the cooldown the key is idle and the next candidate opens a new
   incident with a new alarm.
5. Periodic re-notification: with ``renotify_s`` > 0, a notified incident whose condition is
   active re-notifies (``cause: periodic``) once ``renotify_s`` has passed since its last alarm.
6. Hourly cap per channel: an alarm (first or renotify) beyond ``max_alarms_per_hour`` emitted
   alarms in the last 3600 s of the incident clock is not emitted. A capped first alarm leaves a
   *silent* incident: it merges candidates and ends like any other but writes no event line and
   never alarms. The first capped alarm writes ``{"kind": "channel", "state": "noisy"}``; when
   the alarm attempts (emitted + capped) of the last hour fall below the cap the channel writes
   ``"state": "normal"``.
7. Schedule and pause: a sample whose ``RuleState.armed`` is false ends that rule's incidents
   (reason ``schedule``); a paused sample (``RuleOutput.paused``) ends every incident of the
   channel (reason ``paused``). Both hold for unobserved samples too: the schedule and the pause
   are not observations (the rule engine reports ``armed`` in every sample), so a schedule end
   during a camera outage still ends the incident when it happens. Candidates in such samples are
   suppressed with the same reasons. Pending incidents are dropped silently. Ends of any kind are
   followed by the cooldown of 4. Exception: the drop and error records the inference engine sheds
   in live mode while its emit thread is behind (``InferEngine._shed``) never reach the processor,
   so their schedule and pause ends happen at the channel's next processed sample.
8. ``stop(reason)`` ends every open incident (reason ``stop`` by default) at the channel's last
   sample.

New person or same person (MUST-05 AC2 '트랙·위치가 겹치지 않음')
------------------------------------------------------------------
An incident keeps its *subjects* (people): track ids (with aliases after ID switches), last known
box and when it was last active. An evidence object of a candidate is a track id with a box: a
candidate with one id and one box pairs them; with more, each id takes the evidence box nearest to
its box in ``context["track_boxes"]`` (the rule engine lists ids sorted, not in box order), and ids
left unpaired (or all of them without that view) identify the candidate only as a whole: if one of
them is a known subject, boxes matching no subject do not count as new people. An object is the same
subject when (a) its track id is a subject's id, or (b) its box centre lies within ``size x (0.5 +
1/s x age)`` of a subject box seen at most ``switch_window_s`` ago (size: the largest side of the
two boxes), or (c) it has a track id and a box, a subject with track ids was active within
``switch_window_s`` but none of its ids is active now (the tracker replaced its id), and the
object's box centre lies within ``size x (0.5 + 1/s x (now - t_obs))`` of the subject's last
*observed* box (decision P2D-04): the box of one of its tracks in a sample where the tracker
observed it, a candidate's evidence box (at its evidence sample) or a rule-state newcomer's box,
``t_obs`` the incident-clock time of that observation. The predicted box of a lost track never
counts as observed, so a person who stopped or turned while hidden still matches where it was last
seen, and a newcomer beyond walking reach of it is a new person; an object without a box, or a
subject never observed with a box, is never taken by (c). (c) never takes a subject whose track the
tracker *observes* in this sample (``context["track_observed"]``): that person is visibly elsewhere
(for example walked out of the zone), so a newcomer with a new id away from it is a new person (AC2
'트랙·위치가 겹치지 않음'), not an ID switch. (b) does not take such a subject either when the object's own
track is observed too, unless the two boxes overlap heavily (IoU >= 0.5 with the subject's observed
track box: a duplicate track of one person): two tracks seen side by side are two people. Otherwise
it is a new person. Subject boxes are refreshed every observed sample from
``context["track_boxes"]`` when the integrator passes the tracker's boxes (their last observed boxes
only from the tracks that ``context["track_observed"]`` lists), otherwise only from candidates (then
(c) carries most ID switches, within reach of the last candidate box). An incident keeps the 64 most
recently seen subjects for matching; its person count (``count`` of update and end lines,
``persons`` of alarm lines) keeps counting beyond that. The track ids of the subjects dropped from
matching stay known (up to 4096 per incident, the least recently seen forgotten first): such a track
is a person counted already, never a new one, and no box-only subject adopts it.

Context
-------
``process(rule_output, context)`` takes the sample's lineage and clock from ``context``:
``model_id``, ``model_sha256``, ``precision``, ``config_sha256`` (written as ``model``,
``model_sha256``/``cfg`` cut to 16 hex digits, ``precision``), ``wall_of`` (pipeline-clock ns to
Unix ns, for ``frame_capture_at``) and optionally ``track_boxes`` (``{track_id: (x1, y1, x2, y2)}`` of
the tracker's confirmed and lost tracks, or a callable returning it; called only when the channel
has an open incident) and ``track_observed`` (the ids of the tracks observed, i.e. confirmed, in
this sample, or a callable returning them; called in every observed sample of a channel with an
open incident when ``track_boxes`` is not empty, to tell which subject boxes are observations
(P2D-04), and otherwise only when a candidate meets an open incident or the rule state of an
active or releasing ID-free incident lists a track id that no subject has).
``RuleOutput.t_capture_ns``/``capture_source`` (the sample's own capture time) stamp
``frame_capture_at``/``capture_clock`` of alarms raised by a sample without a candidate
(confirmed, periodic, a re-notification for people of the rule state); without them the capture
time is extrapolated from the evidence candidate's plus the incident clock. Alarms raised by a
candidate take the candidate's.
:func:`make_context` builds it from an ``InferResult`` and the channel clock.

Determinism and threads
-----------------------
Media lines: each is built from the request entry the processor keeps per request id (kind,
channel, event, path), never from the media service's result fields; the result gives only the
state, size, sha256, media times, error and the deterministic keys of ``MEDIA_LINE_DETAIL_KEYS``
(error and reason masked and cut to 1000 characters, as the media proxy keeps them, so both layouts
write the same line). A request is refused by ``MediaService.request`` (a falsy ``MediaRefusal``) or
by a SKIPPED result marked ``detail["refused"]`` (the ingest worker's bridge); both write the
same line (``"reason": "refused"``, ``"refused": <value>``) and count ``media_refused``. Live
mode keeps a FULL refusal and resubmits the same request from later ``process()`` calls (each at
most once per call, oldest request first; once a resubmission of a channel is refused FULL again
by ``request()`` itself, the channel's other retries wait for the next call) until it is accepted
or refused otherwise, or the alarm channel's incident clock or the monotonic clock passed the
retry window (``_RETRY_WINDOW_S``, the live ring margin), or ``stop()``; only then the refusal line
is written. In the multi-process layout the proxy accepts a request and the far side refuses it
FULL later, with a marked SKIPPED result, so that refusal never holds a channel's other retries
back: each retry whose far-side FULL has arrived is resubmitted in the next ``process()`` call
(of any channel), one shm command each, so while the far side keeps refusing it is resubmitted
once per call until its window ends. The transport bounds this: the proxy's ``request()`` returns
FULL at once when the worker's open commands (256), its send queue or the result inbox are full,
and that synchronous FULL defers the channel's other retries as above. Video-clock mode never
retries (the services wait instead of refusing). At most one GENERATING line per request; a
result for an id the processor does not know is not written (``media_unknown_results``).
``stop()`` writes one ``failed`` line ("no final result from the media service at stop") per
request still without a final result.

Video-clock mode: ids are UUIDv8 from the identifying fields, ``fired_at`` is left out, the
processing order is the input order, and media lines (whose arrival time depends on other
threads) are held back and written at ``stop()`` sorted by channel, incident, kind, request id
and state; every request is remembered until its final result (``stop()`` waits for all of
them). So both files are byte-identical per channel across reruns (lines of different channels
interleave in call order). Live mode: UUIDv7, ``fired_at``, media lines written as results
arrive, and at most 4096 requests are remembered while waiting: the oldest are then forgotten
into a map of at most 4096, whose final results are still written.

``process()`` runs on the emit thread; ``stats()``/``stats_all()`` may run on another thread. One
lock guards the state, and nothing waits while holding it: neither ``MediaService.request`` (in
video-clock mode it may wait up to about 120 s for room) nor any ``EventLog`` call (its writer may
apply back-pressure) runs under it. The lines made under the lock are buffered in call order
(``self.log``) and handed to the event log by the same ``process()``/``stop()`` call right after
it releases the lock; the requests made are registered (marked submitting), submitted after the
lock is released and their outcome recorded under it again, so within one ``process()`` call the
sample's lines come first and its refusal lines follow. ``stop()`` waits (bounded) until no
``process()`` call is still submitting, then for the results, writes its final lines, hands them
over and flushes; later outcomes are only counted (``after_stop``), so nothing is written after
that flush. ``MediaService.poll_results`` is non-blocking and may be called under the lock.
"""

from __future__ import annotations

import enum
import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from ..common.event_types import (ALARM_CAUSES, MEDIA_LINE_DETAIL_KEYS, RETRYABLE_REFUSALS, Box, Candidate, MediaKind,
                                  MediaRefusal, MediaRequest, MediaResult, MediaService, MediaState, NullMediaService,
                                  RuleOutput, RuleState, refusal_of, result_refusal)
from ..common.masking import mask_capped, safe_exc
from .config import EventsConfig
from .ids import EventIdFactory
from .log import EventLog
from .records import box_labels, box_list, class_labels, enum_text, iso_ms, num, safe_component, utc_day

log = logging.getLogger(__name__)

_MAX_STEP_S = 5.0  # a larger PTS step (or any step back) is a timeline discontinuity
_EPS = 1e-6  # tolerance of timer comparisons: the incident clock is a sum of PTS differences
_RATE_WINDOW_S = 3600.0
_SPEED_SIZES_PER_S = 1.0  # how far (in box sizes per second) a subject may move between sightings
_WARN_INTERVAL_S = 60.0
_FINAL_MEDIA = frozenset({MediaState.COMPLETE, MediaState.TRUNCATED, MediaState.FAILED, MediaState.SKIPPED})
_WITH_FILE = frozenset({MediaState.GENERATING, MediaState.COMPLETE, MediaState.TRUNCATED})  # lines with a path
_KIND_RANK = {MediaKind.SNAPSHOT: 0, MediaKind.CLIP: 1}
_MAX_SUBJECTS = 64  # subjects kept for matching per incident (the most recently seen); the count goes on
# Live mode: media requests remembered while waiting for their results; beyond it the oldest are
# forgotten into a map of the same bound (their final results are still written).
_MAX_OUTSTANDING = 4096
# Live mode: how long a FULL refusal is retried, on the alarm channel's incident clock and on the
# monotonic clock. Equal to the live ring margin (app._MEDIA_MARGIN_LIVE_S, a proposal value): the
# packet ring still holds the evidence sample that long.
_RETRY_WINDOW_S = 5.0
_STOP_ERROR = "no final result from the media service at stop"
# Characters kept of a media result's error and detail texts (masked first): the media proxy keeps
# as many of a worker's texts (media.remote), so both layouts write the same media lines.
_TEXT_MAX = 1000
_EMPTY: Mapping[str, Any] = {}
_UNSET: Any = object()


class IncidentState(str, enum.Enum):
    PENDING = "pending"
    ACTIVE = "active"
    RELEASING = "releasing"
    COOLDOWN = "cooldown"


_OPEN = (IncidentState.PENDING, IncidentState.ACTIVE, IncidentState.RELEASING)


@dataclass(slots=True, eq=False)
class _Subject:
    ids: set[int]
    box: Box | None  # last known box (rule (b)): also a lost track's predicted box
    box_tau: float
    active_tau: float
    # Last OBSERVED box and its incident-clock time (rule (c), P2D-04): an observed track's box, a
    # candidate's evidence box (at its evidence sample) or a rule-state newcomer's box; never the
    # predicted box of a lost track. None: never observed with a box.
    obs_box: Box | None = None
    obs_tau: float = 0.0

    def observed_at(self, box: Box, tau: float) -> None:
        """Record an observation of ``box`` at incident-clock time ``tau`` (the latest one is kept)."""
        if self.obs_box is None or tau >= self.obs_tau - _EPS:
            self.obs_box, self.obs_tau = box, tau


@dataclass(slots=True, eq=False)
class _Incident:
    key: tuple[str, str]  # (zone_id, rule_id)
    serial: int  # open order within the channel
    number: int  # incident number of the key (1, 2, ...)
    event_id: str
    cfg: EventsConfig
    state: IncidentState
    tau_open: float
    onset_t: float
    last: Candidate  # latest candidate (evidence for alarms raised by samples without one)
    last_cid: str
    last_tau: float
    active_tau: float
    active_t: float
    notified: bool = False
    silent: bool = False
    notify_tau: float = 0.0
    inactive_tau: float | None = None
    dup_count: int = 0
    reopened: int = 0
    persons: int = 0  # distinct people so far (the incident's person count)
    cooldown_until: float = 0.0
    subjects: list[_Subject] = field(default_factory=list)
    # An ID-free candidate joined it: that trigger fires once per occupancy episode, so a newcomer
    # brings no candidate and is counted from the rule state (via 'state'). Track-based firings
    # bring one candidate per person, so an incident only track-based candidates joined does not
    # count people from its rule states.
    id_free: bool = False
    # Track ids of the subjects dropped from matching (beyond _MAX_SUBJECTS), least recently seen
    # first, at most EventProcessor._MAX_DROPPED_IDS: such an id is a person already counted.
    dropped_ids: dict = field(default_factory=dict)
    # Media requested so far (P2D-03): the evidence samples of its snapshot requests, as the alarm
    # lines write them ((evidence_t, evidence_seq)), and its clip windows on the incident clock
    # ((start, end, evidence sample)); re-notification requests numbered per kind.
    snapshot_samples: set = field(default_factory=set)
    clip_windows: list = field(default_factory=list)
    renotify_snapshots: int = 0
    renotify_clips: int = 0

    @property
    def rule_id(self) -> str:
        return self.key[1]

    def track_ids(self) -> list[int]:
        return sorted({i for s in self.subjects for i in s.ids})


@dataclass(slots=True, eq=False)
class _Channel:
    idx: int
    channel_id: str
    tau: float = 0.0
    last_t: float | None = None
    last_wall: float | None = None
    last_seq: int = -1
    obs_tau: float | None = None  # incident clock of the previous observed sample
    incidents: dict = field(default_factory=dict)  # (zone_id, rule_id) -> _Incident, in open order
    numbers: dict = field(default_factory=dict)  # (zone_id, rule_id) -> incidents opened so far
    serial: int = 0
    emitted: deque = field(default_factory=deque)  # tau of emitted alarms (last hour)
    attempts: deque = field(default_factory=deque)  # tau of alarm attempts, emitted or capped (last hour)
    noisy: bool = False
    # counters (status.json)
    samples: int = 0
    timeline_resets: int = 0
    candidates: int = 0
    alarms_first: int = 0
    alarms_renotify: int = 0
    alarms_by_cause: dict = field(default_factory=lambda: dict.fromkeys(ALARM_CAUSES, 0))  # P2D-02
    updates: int = 0
    rate_capped: int = 0
    noisy_episodes: int = 0
    incidents_opened: int = 0
    unconfirmed: int = 0
    media_requested: int = 0
    media_refused: int = 0
    suppressed: dict = field(default_factory=dict)
    ended: dict = field(default_factory=dict)
    media_results: dict = field(default_factory=dict)
    media_retries: int = 0  # live: resubmissions of FULL refusals (media_requested counts each request once)
    media_refused_by: dict = field(default_factory=dict)  # MediaRefusal value -> final refusals


@dataclass(slots=True, eq=False)
class _Request:
    """A media request the processor made: its media lines are built from this entry (K05)."""

    kind: MediaKind
    channel_idx: int
    serial: int
    event_id: str
    req: MediaRequest  # as submitted; a live retry resubmits it unchanged
    submitting: bool = False  # registered, the outcome of request() not recorded yet
    generating: bool = False  # its GENERATING line is written (at most one per request)
    alarm_tau: float = 0.0  # incident clock of the channel when the alarm was raised
    refused_at: float | None = None  # live retry: monotonic time of the first FULL refusal
    order: int = 0  # requests made before it + 1 (live retries are resubmitted oldest first)


class _LineBuffer:
    """``EventProcessor.log``: the lines made while the processor lock is held (``event()``,
    ``candidate()``) wait here in call order until the same ``process()``/``stop()`` call hands
    them to the EventLog after releasing the lock (K12). ``stats()``, ``tick()``, ``flush()`` and
    any other attribute are the EventLog's (never used under the lock)."""

    __slots__ = ("target", "lines")

    def __init__(self, target: EventLog) -> None:
        self.target = target
        self.lines: deque[tuple[bool, dict]] = deque()  # (events.jsonl?, record)

    def event(self, rec: dict[str, Any]) -> None:
        self.lines.append((True, rec))

    def candidate(self, rec: dict[str, Any]) -> None:
        self.lines.append((False, rec))

    def stats(self) -> dict:
        return self.target.stats()

    def tick(self) -> None:
        self.target.tick()

    def flush(self) -> None:
        self.target.flush()

    def __getattr__(self, name: str) -> Any:
        if name in _LineBuffer.__slots__:
            raise AttributeError(name)
        return getattr(self.target, name)


class _Tracks:
    """The tracker's view of one sample from the context (``track_boxes``, ``track_observed``),
    each resolved on first use, so that channels without an open incident never build them."""

    __slots__ = ("_ctx", "_boxes", "_observed")

    def __init__(self, ctx: Mapping[str, Any]) -> None:
        self._ctx = ctx
        self._boxes: Any = _UNSET
        self._observed: Any = _UNSET

    @property
    def boxes(self) -> Mapping[int, Box] | None:
        if self._boxes is _UNSET:
            v = self._ctx.get("track_boxes")
            self._boxes = v() if callable(v) else v
        return self._boxes

    @property
    def observed(self) -> frozenset[int] | None:
        """Ids of the tracks observed in this sample, or None when the context does not say."""
        if self._observed is _UNSET:
            v = self._ctx.get("track_observed")
            if callable(v):
                v = v()
            self._observed = None if v is None else frozenset(v)
        return self._observed


def make_context(result: Any, clock: Any) -> dict[str, Any]:
    """Context for :meth:`EventProcessor.process` from an ``InferResult`` and its channel clock.

    ``track_boxes`` (confirmed and lost tracks) and ``track_observed`` (ids of the confirmed, i.e.
    observed, tracks) are built lazily, only for channels with an open incident; there
    ``track_boxes`` is read in every observed sample, and ``track_observed`` too whenever
    ``track_boxes`` is not empty (it tells which subject boxes are observations, P2D-04)."""
    track = getattr(result, "track", None)
    if track is None:
        boxes = observed = None
    else:
        def boxes() -> dict[int, Box]:
            return {o.id: o.box for o in track.tracks}

        def observed() -> frozenset[int]:
            return frozenset(o.id for o in track.tracks if o.state == "confirmed")
    return {"model_id": result.model_id, "model_sha256": result.model_sha256, "precision": result.precision,
            "config_sha256": getattr(result, "config_sha256", ""), "wall_of": clock.wall_ns, "track_boxes": boxes,
            "track_observed": observed}


class EventProcessor:
    """One per process (all channels). See the module docstring for the semantics."""

    def __init__(self, channel_ids: Sequence[str], config: EventsConfig, event_log: EventLog,
                 media: MediaService | None = None, *, live: bool, ids: EventIdFactory | None = None,
                 rule_overrides: Mapping[str, Mapping[str, Any]] | None = None,
                 now_ns: Callable[[], int] = time.time_ns) -> None:
        self.cfg = config
        self._event_log = event_log
        self.log = _LineBuffer(event_log)  # lines made under the lock, handed over after it (K12)
        self.media: MediaService = media if media is not None else NullMediaService()
        self.live = bool(live)
        self.ids = ids if ids is not None else EventIdFactory(self.live)
        self._now_ns = now_ns
        self._channels = [_Channel(i, str(cid)) for i, cid in enumerate(channel_ids)]
        self._lock = threading.Lock()
        self._handover = threading.Lock()  # keeps the call order when two threads hand lines over
        self._overrides: dict[str, EventsConfig] = {}
        self._rule_cfgs: dict[tuple[str, str], EventsConfig] = {}
        self._outstanding: dict[str, _Request] = {}  # accepted, or being submitted (oldest first)
        self._forgotten: dict[str, _Request] = {}  # live: forgotten by the bound, still answerable
        self._retries: dict[str, _Request] = {}  # live: FULL refusals waiting for a resubmission
        self._queued: list[_Request] = []  # made under the lock, submitted by process() after it
        self._deferred: list[tuple[tuple, dict]] = []  # video-clock mode: media lines written at stop()
        self._arrivals = 0
        self._made = 0  # media requests made so far (_Request.order)
        self._stopped = False
        self._final = False  # stop() wrote its final lines: later outcomes are only counted
        self._post_lock = 0  # process() calls submitting or handing over after releasing the lock
        self._last_warn = float("-inf")
        self.errors = 0
        self.media_errors = 0
        self.media_unresolved = 0
        self.media_forgotten = 0
        self.media_unknown_results = 0
        self.media_nonfinal_dropped = 0
        self.bad_channel = 0
        self.after_stop = 0
        if rule_overrides:
            self.set_rule_overrides(rule_overrides)

    # ------------------------------------------------------------------ public API
    def set_rule_overrides(self, overrides: Mapping[str, Mapping[str, Any]]) -> None:
        """Per-rule settings keyed by ``rule_id`` or ``"<channel_id>/<rule_id>"`` (the latter wins).
        Validated now (``ConfigError``); applies to incidents opened from now on."""
        built = {str(k): self.cfg.override(v) for k, v in overrides.items()}
        with self._lock:
            self._overrides = built
            self._rule_cfgs.clear()

    def process(self, out: RuleOutput, context: Mapping[str, Any] | None = None) -> None:
        """Handle one sample of one channel (emit thread, per-channel sample order). Never raises.

        The sample is processed under the lock. After releasing it, the same call hands the lines
        it made to the event log, resubmits the live retries due and submits the media requests it
        made, records their outcomes under the lock and hands the refusal lines over (K12)."""
        with self._lock:
            if self._stopped:
                self.after_stop += 1
                return
            try:
                self._process(out, context if context is not None else _EMPTY)
            except Exception as exc:  # a bug here must not stop the results
                self.errors += 1
                self._warn("event processing failed", exc)
            try:
                retries, queued = self._take_submissions()
            except Exception as exc:  # pragma: no cover - a bug here must not stop the results
                self.media_errors += 1
                self._warn("media submission failed", exc)
                retries, queued = [], []
            idle = not retries and not queued and not self.log.lines
            if not idle:
                self._post_lock += 1  # stop() waits for this phase (lines and requests after the lock)
        if idle:  # nothing to hand over or submit: no post-lock phase
            self._tick()
            return
        try:
            self._hand_over()
            if retries or queued:
                self._submit_batch(retries, queued)
                self._hand_over()
            self._tick()
        except Exception as exc:  # pragma: no cover - a bug here must not stop the results
            with self._lock:
                self.errors += 1
                self._warn("event hand-over or media submission failed", exc)
        finally:
            with self._lock:
                self._post_lock -= 1

    def stop(self, reason: str = "stop", media_timeout_s: float | None = None) -> None:
        """End every open incident, collect outstanding media results (up to ``media_timeout_s``,
        default 10 s in video-clock mode and 1 s live), write the final media lines, flush.

        Call it once, after the last ``process()`` call and after the media service has finished
        its requests (``MediaService.close()``, which keeps the results for ``poll_results``; this
        method never closes it), so that the media lines are complete and, in video-clock mode,
        reproducible. Within the timeout it first waits until no ``process()`` call is still
        submitting requests (one may wait in ``request()``), then for the results. Final lines: a
        ``failed`` line ("no final result from the media service at stop") per request still
        without a final result (``media_unresolved``), the refusal lines of live retries given up
        now, and in video-clock mode every held-back media line. They are handed to the event log
        outside the lock, then the event log is flushed (blocking). An outcome or a ``process()``
        call that comes later is only counted (``after_stop``): nothing is written after that."""
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            for ch in self._channels:
                if ch.last_t is None:
                    continue
                for inc in [i for i in ch.incidents.values() if i.state in _OPEN]:
                    self._end(ch, inc, reason, ch.last_t, ch.last_seq, ch.tau)
            self._poll_media()
        self._hand_over()
        timeout = (10.0 if not self.live else 1.0) if media_timeout_s is None else float(media_timeout_s)
        deadline = time.monotonic() + timeout
        while True:  # a process() call still submitting (a request() may be waiting for room)
            with self._lock:
                if not self._post_lock:
                    break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        while True:
            with self._lock:
                self._poll_media()
                if not self._outstanding or time.monotonic() >= deadline:
                    break
            time.sleep(0.02)
        with self._lock:
            self._final_lines()
            self._final = True
        self._hand_over(wait=True)
        try:
            self._event_log.flush()
        except Exception as exc:  # pragma: no cover - the event log counts its own I/O errors
            with self._lock:
                self.errors += 1
                self._warn("flushing the event log failed", exc)

    def stats(self, channel_idx: int) -> dict:
        with self._lock:
            return self._stats(self._channels[channel_idx])

    def stats_all(self) -> dict:
        with self._lock:
            channels = {ch.channel_id: self._stats(ch) for ch in self._channels}
            totals: dict[str, int] = {}
            for s in channels.values():
                for k, v in s.items():
                    if isinstance(v, int) and not isinstance(v, bool):
                        totals[k] = totals.get(k, 0) + v
            totals["noisy_channels"] = sum(1 for s in channels.values() if s["noisy"])
            out = {"mode": "live" if self.live else "video", "config": self.cfg.as_dict(), "channels": channels,
                   "totals": totals, "media_outstanding": len(self._outstanding),
                   "media_unresolved": self.media_unresolved,
                   "media_forgotten": self.media_forgotten, "errors": self.errors, "media_errors": self.media_errors,
                   "bad_channel": self.bad_channel, "media_pending_retry": len(self._retries),
                   "media_unknown_results": self.media_unknown_results,
                   "media_nonfinal_dropped": self.media_nonfinal_dropped, "after_stop": self.after_stop}
        out["files"] = self._event_log.stats()
        return out

    # ------------------------------------------------------------------ per sample
    def _process(self, out: RuleOutput, ctx: Mapping[str, Any]) -> None:
        idx = out.channel_idx
        if not isinstance(idx, int) or not 0 <= idx < len(self._channels):
            self.bad_channel += 1
            return
        ch = self._channels[idx]
        tau = self._advance(ch, out)
        ch.samples += 1
        self._poll_media()
        self._rate_window(ch, out, tau)
        if out.paused:
            for inc in [i for i in ch.incidents.values() if i.state in _OPEN]:
                self._end(ch, inc, "paused", out.t_s, out.seq, tau)
            for i, c in enumerate(out.candidates):
                ch.candidates += 1
                self._candidate(ch, c, self._cid(ch, c, i), "paused", None, ctx)
            return
        # ``armed`` holds for unobserved samples too (a schedule is not an observation); ``active``
        # is read only from observed samples (_observe).
        states: dict[str, RuleState] = {s.rule_id: s for s in out.states}
        if states and ch.incidents:
            for inc in [i for i in ch.incidents.values() if i.state in _OPEN]:
                s = states.get(inc.rule_id)
                if s is not None and not s.armed:
                    self._end(ch, inc, "schedule", out.t_s, out.seq, tau)
        tracks = _Tracks(ctx)
        fired: set[tuple[str, str]] = set()
        for i, c in enumerate(out.candidates):
            self._on_candidate(ch, c, i, states.get(c.rule_id), out, ctx, tau, tracks)
            fired.add((c.zone_id, c.rule_id))
        if out.observed:
            self._observe(ch, states, fired, out, ctx, tau, tracks)
        if ch.incidents:
            for key in [k for k, inc in ch.incidents.items()
                        if inc.state is IncidentState.COOLDOWN and tau >= inc.cooldown_until - _EPS]:
                del ch.incidents[key]

    def _advance(self, ch: _Channel, out: RuleOutput) -> float:
        t, wall = _finite(out.t_s), _finite(out.wall_s)
        if t is None:
            return ch.tau
        if ch.last_t is not None:
            d = t - ch.last_t
            if not 0.0 <= d <= _MAX_STEP_S + _EPS:
                ch.timeline_resets += 1
                dw = wall - ch.last_wall if wall is not None and ch.last_wall is not None else 0.0
                d = dw if dw > 0.0 else 0.0
            ch.tau += d
        ch.last_t, ch.last_seq = t, out.seq
        if wall is not None:
            ch.last_wall = wall
        return ch.tau

    def _rate_window(self, ch: _Channel, out: RuleOutput, tau: float) -> None:
        cap = self.cfg.max_alarms_per_hour
        limit = tau - _RATE_WINDOW_S + _EPS
        while ch.emitted and ch.emitted[0] <= limit:
            ch.emitted.popleft()
        while ch.attempts and ch.attempts[0] <= limit:
            ch.attempts.popleft()
        if ch.noisy and len(ch.attempts) < cap:
            ch.noisy = False
            self.log.event(self._channel_record(ch, out, "normal"))

    # ------------------------------------------------------------------ candidates
    def _on_candidate(self, ch: _Channel, c: Candidate, i: int, state: RuleState | None, out: RuleOutput,
                      ctx: Mapping[str, Any], tau: float, tracks: _Tracks) -> None:
        ch.candidates += 1
        cid = self._cid(ch, c, i)
        if state is not None and not state.armed:
            self._candidate(ch, c, cid, "schedule", None, ctx)
            return
        key = (c.zone_id, c.rule_id)
        inc = ch.incidents.get(key)
        if inc is not None and inc.state is IncidentState.COOLDOWN and tau >= inc.cooldown_until - _EPS:
            del ch.incidents[key]
            inc = None
        if inc is None:
            self._open(ch, key, c, cid, state, out, ctx, tau, tracks)
            return
        reopened = inc.state is IncidentState.COOLDOWN
        if reopened:
            inc.reopened += 1
            reason = "cooldown"
        elif inc.state is IncidentState.PENDING:
            reason = "pending"
        else:
            reason = "merged"
        if inc.state is not IncidentState.PENDING:
            inc.state = IncidentState.ACTIVE
        inc.inactive_tau = None
        inc.last, inc.last_cid, inc.last_tau = c, cid, tau
        inc.active_tau, inc.active_t = tau, c.t_s
        inc.id_free = inc.id_free or enum_text(c.trigger) == "id_free"
        new = self._attribute(inc, c, state, tau, tracks)
        renotify = bool(new) and inc.notified and inc.cfg.renotify_new_person
        if not (renotify and not self._capped(ch)):
            inc.dup_count += 1  # suppressed: counted before the update line, which shows the result
        if inc.notified and (reopened or new):
            ch.updates += 1
            self.log.event(self._update_record(ch, inc, out, "reopened" if reopened else "new_person", c.count, new,
                                               "candidate", c.ev_t_s))
        if renotify:
            if self._try_alarm(ch, inc, out, ctx, "renotify", "new_person", c, cid, state, tau):
                self._candidate(ch, c, cid, None, inc.event_id, ctx)
                return
            reason = "rate_cap"
        self._candidate(ch, c, cid, reason, inc.event_id, ctx)

    def _open(self, ch: _Channel, key: tuple[str, str], c: Candidate, cid: str, state: RuleState | None,
              out: RuleOutput, ctx: Mapping[str, Any], tau: float, tracks: _Tracks) -> None:
        number = ch.numbers.get(key, 0) + 1
        ch.numbers[key] = number
        ch.serial += 1
        ch.incidents_opened += 1
        cfg = self._rule_cfg(ch.channel_id, c.rule_id)
        inc = _Incident(key=key, serial=ch.serial, number=number,
                        event_id=self.ids.event_id(ch.channel_id, c.rule_id, c.zone_id, number, c.t_s), cfg=cfg,
                        state=IncidentState.PENDING if cfg.confirm_s > 0 else IncidentState.ACTIVE, tau_open=tau,
                        onset_t=c.onset_s, last=c, last_cid=cid, last_tau=tau, active_tau=tau, active_t=c.t_s,
                        id_free=enum_text(c.trigger) == "id_free")
        self._attribute(inc, c, state, tau, tracks)
        if not inc.subjects:
            inc.subjects.append(_Subject(set(), None, tau, tau))
            inc.persons = 1
        ch.incidents[key] = inc
        if inc.state is IncidentState.PENDING:
            self._candidate(ch, c, cid, "pending", inc.event_id, ctx)
        elif self._try_alarm(ch, inc, out, ctx, "first", "candidate", c, cid, state, tau):
            self._candidate(ch, c, cid, None, inc.event_id, ctx)
        else:
            inc.silent = True
            self._candidate(ch, c, cid, "rate_cap", inc.event_id, ctx)

    def _rule_cfg(self, channel_id: str, rule_id: str) -> EventsConfig:
        cfg = self._rule_cfgs.get((channel_id, rule_id))
        if cfg is None:
            cfg = self._overrides.get(f"{channel_id}/{rule_id}") or self._overrides.get(rule_id) or self.cfg
            self._rule_cfgs[(channel_id, rule_id)] = cfg
        return cfg

    # ------------------------------------------------------------------ subjects
    def _attribute(self, inc: _Incident, c: Candidate, state: RuleState | None, tau: float,
                   tracks: _Tracks) -> list[_Subject]:
        """Match the candidate's evidence to the incident's subjects; return the new people it adds."""
        ids, boxes = tuple(c.track_ids), tuple(c.boxes)
        loose: tuple[int, ...] = ()
        if ids and boxes:
            if len(ids) == 1 and len(boxes) == 1:
                objs: list[tuple[int | None, Box | None]] = [(ids[0], boxes[0])]
            else:  # several: the order of ids need not follow the boxes (qsentry.rules sorts them)
                objs, loose = _pair(ids, boxes, tracks.boxes)
        elif boxes:
            objs = [(None, b) for b in boxes]
        else:
            objs = [(tid, None) for tid in ids]
        # Ids that cannot be paired with boxes still identify the candidate as a whole.
        known_loose = (any(tid in s.ids for s in inc.subjects for tid in loose)
                       or any(tid in inc.dropped_ids for tid in loose))
        window = inc.cfg.switch_window_s
        active = set(state.track_ids) if state is not None else None
        ev_tau = tau - _evidence_age(c)  # when the candidate's boxes were seen (incident clock)
        used: list[_Subject] = []
        new: list[_Subject] = []
        for tid, box in objs:
            if tid is not None and tid in inc.dropped_ids and all(tid not in s.ids for s in inc.subjects):
                self._was_dropped(inc, tid)
                continue  # a person counted before, whose subject was dropped from matching
            subj = self._match(inc, tid, box, tau, active, used, window, tracks)
            if subj is None:
                if known_loose or (tid is None and box is None):
                    continue
                subj = _Subject(set() if tid is None else {tid}, box, tau, tau)
                if box is not None:
                    subj.observed_at(box, ev_tau)
                inc.subjects.append(subj)
                inc.persons += 1
                new.append(subj)
            else:
                if tid is not None:
                    subj.ids.add(tid)
                if box is not None:
                    subj.box, subj.box_tau = box, tau
                    subj.observed_at(box, ev_tau)
                subj.active_tau = tau
            used.append(subj)
        if loose and len(boxes) == 1 and len(used) == 1:  # one object: its ids, whatever their number
            used[0].ids.update(loose)
        self._keep_recent_subjects(inc)
        return new

    @staticmethod
    def _match(inc: _Incident, tid: int | None, box: Box | None, tau: float, active: set[int] | None,
               used: list[_Subject], window: float, tracks: _Tracks) -> _Subject | None:
        if tid is not None:
            for s in inc.subjects:
                if tid in s.ids:
                    return s
        if box is not None:
            # (b) never joins two tracks the tracker observes in this sample unless their boxes overlap
            # heavily (a duplicate track of one person): two people side by side are two people.
            observed = tracks.observed if tid is not None and inc.subjects else None
            guard = observed is not None and tid in observed
            best, best_d = None, math.inf
            for s in inc.subjects:
                if s.box is None or any(s is u for u in used):
                    continue
                age = tau - s.box_tau
                if age > window + _EPS:
                    continue
                d = _centre_distance(box, s.box)
                if not (d <= _radius(box, s.box, age) and d < best_d):
                    continue
                if guard and not EventProcessor._same_object(box, s, observed, tracks.boxes):
                    continue
                best, best_d = s, d
            if best is not None:
                return best
        if tid is not None and box is not None and active is not None:
            # (c) the tracker replaced a subject's id: never a subject the tracker still observes
            # elsewhere in this sample (it walked away; the newcomer is another person), and only
            # within walking reach of where the subject was last OBSERVED (P2D-04: never the
            # predicted box of a lost track; a newcomer without a box, or a subject never observed
            # with a box, is never taken).
            best = None
            for s in inc.subjects:
                if not s.ids or s.ids & active or any(s is u for u in used) or tau - s.active_tau > window + _EPS:
                    continue
                observed = tracks.observed
                if observed is not None and not s.ids.isdisjoint(observed):
                    continue
                if s.obs_box is None or _centre_distance(box, s.obs_box) > _radius(box, s.obs_box, tau - s.obs_tau):
                    continue
                if best is None or s.active_tau > best.active_tau:
                    best = s
            return best
        return None

    def _refresh_subjects(self, inc: _Incident, state: RuleState, track_boxes: Mapping[int, Box] | None,
                          tau: float, observed: frozenset[int] | None = None) -> None:
        """Subject boxes from the tracker's boxes (confirmed and lost tracks: rule (b)); the boxes of
        the tracks ``observed`` in this sample are also their last observed boxes (rule (c))."""
        active = set(state.track_ids)
        attributed: set[int] = set()
        for s in inc.subjects:
            if not s.ids:
                continue
            attributed |= s.ids
            if s.ids & active:
                s.active_tau = tau
            if track_boxes:
                present = [i for i in s.ids if i in track_boxes]
                if present:
                    s.box, s.box_tau = tuple(track_boxes[max(present)]), tau
                    seen = [i for i in present if i in observed] if observed else ()
                    if seen:
                        s.observed_at(tuple(track_boxes[max(seen)]), tau)
        if not track_boxes or not active:
            return
        # Subjects known only by a box (ID-free candidates) adopt the nearest active track (never one
        # of a subject dropped from matching: that is another person, counted already).
        free = sorted(i for i in active - attributed if i in track_boxes and i not in inc.dropped_ids)
        for s in inc.subjects:
            if s.ids or s.box is None or not free:
                continue
            age = tau - s.box_tau
            if age > inc.cfg.switch_window_s + _EPS:
                continue
            best, best_d = None, math.inf
            for tid in free:
                b = tuple(track_boxes[tid])
                d = _centre_distance(b, s.box)
                if d <= _radius(b, s.box, age) and d < best_d:
                    best, best_d = tid, d
            if best is not None:
                s.ids.add(best)
                s.box, s.box_tau, s.active_tau = tuple(track_boxes[best]), tau, tau
                if observed and best in observed:
                    s.observed_at(s.box, tau)
                free.remove(best)

    # ------------------------------------------------------------------ observed samples
    def _observe(self, ch: _Channel, states: Mapping[str, RuleState], fired: set[tuple[str, str]], out: RuleOutput,
                 ctx: Mapping[str, Any], tau: float, tracks: _Tracks) -> None:
        gap = tau - ch.obs_tau if ch.obs_tau is not None else 0.0
        ch.obs_tau = tau
        if not ch.incidents:
            return
        track_boxes = tracks.boxes
        observed = tracks.observed if track_boxes else None  # which boxes are observations (P2D-04)
        for inc in [i for i in ch.incidents.values() if i.state in _OPEN]:
            s = states.get(inc.rule_id)
            if s is not None:
                self._refresh_subjects(inc, s, track_boxes, tau, observed)
                if inc.id_free and inc.state is not IncidentState.PENDING and s.track_ids:
                    self._state_newcomers(ch, inc, s, out, ctx, tau, tracks)
            active = inc.key in fired or (s is not None and s.active)
            cfg = inc.cfg
            if inc.state is IncidentState.PENDING:
                if not active:
                    del ch.incidents[inc.key]
                    ch.unconfirmed += 1
                    continue
                inc.active_tau, inc.active_t = tau, out.t_s
                if tau - inc.tau_open >= cfg.confirm_s - _EPS:
                    inc.state = IncidentState.ACTIVE
                    joined: list[_Subject] = []
                    if inc.id_free and s is not None and s.track_ids:
                        # not notified yet: counted before the alarm, so the alarm's persons has them
                        joined = self._state_newcomers(ch, inc, s, out, ctx, tau, tracks)
                    if not self._try_alarm(ch, inc, out, ctx, "first", "confirmed", None, None, s, tau):
                        inc.silent = True  # capped: no line for the newcomers either
                    elif joined:  # their merge evidence (K07 via 'state'); the alarm counts them: no renotify
                        ch.updates += 1
                        self.log.event(self._update_record(ch, inc, out, "new_person", s.count, joined, "state",
                                                           out.t_s))
                continue
            if active:
                inc.state = IncidentState.ACTIVE
                inc.inactive_tau = None
                inc.active_tau, inc.active_t = tau, out.t_s
                if inc.notified and cfg.renotify_s > 0 and tau - inc.notify_tau >= cfg.renotify_s - _EPS:
                    self._try_alarm(ch, inc, out, ctx, "renotify", "periodic", None, None, s, tau)
                continue
            if inc.inactive_tau is None or gap > cfg.release_s + _EPS:
                inc.inactive_tau = tau  # a long hole between observations restarts the span
            inc.state = IncidentState.RELEASING
            if tau - inc.inactive_tau >= cfg.release_s - _EPS:
                self._end(ch, inc, "released", out.t_s, out.seq, tau)

    def _end(self, ch: _Channel, inc: _Incident, reason: str, t: float, seq: int, tau: float) -> None:
        if inc.state is IncidentState.PENDING:
            del ch.incidents[inc.key]
            ch.unconfirmed += 1
            return
        if inc.notified:
            self.log.event({
                "kind": "end", "event_id": inc.event_id, "ch": ch.channel_id, "t": num(t, 6), "reason": reason,
                "dup_count": inc.dup_count, "duration_s": num(max(0.0, inc.active_tau - inc.tau_open), 3),
                "seq": seq, "last_t": num(inc.active_t, 6), "count": inc.persons, "track_ids": inc.track_ids(),
                "zone": inc.key[0], "rule": inc.rule_id,
            })
        ch.ended[reason] = ch.ended.get(reason, 0) + 1
        inc.state = IncidentState.COOLDOWN
        inc.inactive_tau = None
        inc.cooldown_until = inc.last_tau + inc.cfg.merge_window_s
        if inc.cooldown_until <= tau + _EPS:
            del ch.incidents[inc.key]

    # ------------------------------------------------------------------ alarms
    def _capped(self, ch: _Channel) -> bool:
        """Would an alarm of the channel be suppressed by the hourly cap now?"""
        cap = self.cfg.max_alarms_per_hour
        return cap > 0 and len(ch.emitted) >= cap

    def _try_alarm(self, ch: _Channel, inc: _Incident, out: RuleOutput, ctx: Mapping[str, Any], notify: str,
                   cause: str, cand: Candidate | None, cid: str | None, state: RuleState | None, tau: float, *,
                   newcomers: Sequence[_Subject] | None = None) -> bool:
        """Write an alarm line unless the hourly cap holds it back (False). ``cand`` raised it, or None:
        the sample raised it (confirmed, periodic) with the incident's last candidate as evidence, or,
        with ``newcomers`` (people only the rule state brought, K07), with their boxes seen now.
        An emitted alarm counts once in ``alarms_by_cause`` (P2D-02) and asks for its media (P2D-03)."""
        ch.attempts.append(tau)
        inc.notify_tau = tau
        if self._capped(ch):
            ch.rate_capped += 1
            if not ch.noisy:
                ch.noisy = True
                ch.noisy_episodes += 1
                self.log.event(self._channel_record(ch, out, "noisy"))
            return False
        ch.emitted.append(tau)
        ev = cand if cand is not None else inc.last
        late = self._clip_late(ch, inc, ev)  # how far the alarm lies behind its evidence sample (K02)
        if cand is not None:
            capture_ns, clock = cand.t_capture_ns, cand.capture_source
        elif out.t_capture_ns is not None:  # raised by this sample: its own capture time (K03)
            capture_ns = out.t_capture_ns
            clock = out.capture_source if out.capture_source is not None else ev.capture_source
        else:  # a producer without the sample's capture time: extrapolated from the evidence's
            capture_ns = inc.last.t_capture_ns + int(round((tau - inc.last_tau) * 1e9))
            clock = ev.capture_source
        wall_ns = _wall(ctx, capture_ns)
        # The evidence: boxes (with their ids and classes) and the sample they were seen in.
        boxes, classes, subject = ev.boxes, ev.classes, ev.subject
        ev_t, ev_seq, ev_pts = ev.ev_t_s, ev.ev_seq, ev.ev_pts
        if cand is not None:
            track_ids, count, dwell = list(cand.track_ids), cand.count, cand.dwell_s
        elif newcomers is not None:  # tracks seen in this sample; their classes and dwell are not known here
            track_ids = sorted({i for s in newcomers for i in s.ids})
            count = state.count if state is not None else ev.count
            dwell = None
            boxes, classes, subject, ev_t, ev_seq = (tuple(s.box for s in newcomers if s.box is not None), (), None,
                                                     out.t_s, out.seq)
            ev_pts, late = None, 0.0  # this sample (a RuleOutput has no PTS)
        else:
            track_ids = sorted(state.track_ids) if state is not None and state.track_ids else list(ev.track_ids)
            count = state.count if state is not None else ev.count
            dwell = None if ev.dwell_s is None else ev.dwell_s + (tau - inc.last_tau)
        rec = {
            "kind": "alarm", "event_id": inc.event_id, "notify": notify, "type": enum_text(ev.rule_type),
            "ch": ch.channel_id, "zone": ev.zone_id, "rule": ev.rule_id, "ruleset": ev.ruleset_id,
            "severity": ev.severity, "t": num(out.t_s, 6), "onset_t": num(inc.onset_t, 6), "seq": out.seq,
            "track_ids": track_ids, "boxes": box_list(boxes), "count": count, "dwell_s": num(dwell, 3),
            "direction": ev.direction, "trigger": enum_text(ev.trigger), "dup_count": inc.dup_count,
            "frame_capture_at": iso_ms(wall_ns), "capture_clock": clock,
            "cause": cause, "persons": inc.persons, "subject": subject, "classes": class_labels(classes),
            "candidate_id": cid,
        }
        if cause in ("confirmed", "periodic"):  # raised by the sample: its evidence candidate (P2D-02)
            rec["evidence_candidate_id"] = inc.last_cid
        rec["evidence_seq"] = ev_seq
        rec["evidence_t"] = num(ev_t, 6)
        rec.update(_lineage(ctx))
        if self.live:
            rec["fired_at"] = iso_ms(self._now_ns())
        self.log.event(rec)
        if cause == "new_person":
            by_cause = "new_person_candidate" if cand is not None else "new_person_state"
        else:
            by_cause = cause
        ch.alarms_by_cause[by_cause] = ch.alarms_by_cause.get(by_cause, 0) + 1
        if notify == "first":
            inc.notified = True
            ch.alarms_first += 1
        else:
            ch.alarms_renotify += 1
        self._request_media(ch, inc, notify == "first", boxes, classes, ev_t, ev_pts, ev_seq, late, wall_ns)
        return True

    # ------------------------------------------------------------------ media
    def _request_media(self, ch: _Channel, inc: _Incident, first: bool, boxes: Sequence[Box], classes: Sequence[int],
                       ev_t: float, ev_pts: int | None, ev_seq: int | None, late: float, wall_ns: int | None) -> None:
        """The snapshot and clip requests of an emitted alarm, at its evidence sample: the time, PTS and
        sequence number of the sample its line's ``boxes`` were seen in (the sequence number tells the
        media worker the timeline generation, K01, K02). ``late``: how far the alarm lies behind that
        sample on the incident clock (the clip still ends ``clip_post_s`` after the alarm).

        A first alarm asks for ``<event_id>:snapshot`` and ``<event_id>:clip``. A re-notification
        (P2D-03) asks only for new evidence: a snapshot ``<event_id>:snapshot:<n>`` when the incident
        has no snapshot request yet for this evidence sample (``(evidence_t, evidence_seq)`` as the
        alarm line writes them), and a clip ``<event_id>:clip:<n>`` when the sample lies outside
        every clip window requested for the incident (incident clock, so a timeline reset in between
        does not matter); ``n`` counts the incident's re-notification requests per kind from 1.
        Files ``<channel>/<YYYYMMDD>/<event_id>[_<n>]_snapshot.jpg`` and ``..._clip.mp4`` (the product
        layout of ``media.storage``), the day from the alarm's capture wall time."""
        cfg = inc.cfg
        if not (cfg.snapshot or cfg.clip):
            return
        sample = (num(ev_t, 6), ev_seq)
        ev_tau = ch.tau - late  # the evidence sample on the incident clock
        base = f"{safe_component(ch.channel_id)}/{utc_day(wall_ns)}/{safe_component(inc.event_id)}"
        if cfg.snapshot and (first or sample not in inc.snapshot_samples):
            if first:
                rid, name = f"{inc.event_id}:snapshot", f"{base}_snapshot.jpg"
            else:
                inc.renotify_snapshots += 1
                n = inc.renotify_snapshots
                rid, name = f"{inc.event_id}:snapshot:{n}", f"{base}_{n}_snapshot.jpg"
            inc.snapshot_samples.add(sample)
            self._submit(ch, inc, MediaRequest(
                request_id=rid, kind=MediaKind.SNAPSHOT, channel_id=ch.channel_id, channel_idx=ch.idx,
                event_id=inc.event_id, t_s=ev_t, pts=ev_pts, rel_path=name,
                boxes=tuple(tuple(float(v) for v in b) for b in boxes), labels=box_labels(boxes, classes), seq=ev_seq))
        if cfg.clip and (first or not self._in_clip_windows(inc, ev_tau, sample)):
            if first:
                rid, name = f"{inc.event_id}:clip", f"{base}_clip.mp4"
            else:
                inc.renotify_clips += 1
                n = inc.renotify_clips
                rid, name = f"{inc.event_id}:clip:{n}", f"{base}_{n}_clip.mp4"
            post_s = cfg.clip_post_s + late
            inc.clip_windows.append((ev_tau - cfg.clip_pre_s, ev_tau + post_s, sample))
            self._submit(ch, inc, MediaRequest(
                request_id=rid, kind=MediaKind.CLIP, channel_id=ch.channel_id, channel_idx=ch.idx,
                event_id=inc.event_id, t_s=ev_t, pts=ev_pts, rel_path=name, pre_s=cfg.clip_pre_s, post_s=post_s,
                seq=ev_seq))

    @staticmethod
    def _in_clip_windows(inc: _Incident, ev_tau: float, sample: tuple) -> bool:
        """Does a clip already requested for the incident cover this evidence sample? A window
        ``[start, end)`` on the incident clock covers ``start - eps <= ev_tau < end - eps``; a clip
        always covers its own evidence sample (also with clip_pre_s and clip_post_s 0)."""
        return any(start - _EPS <= ev_tau < end - _EPS or sample == own for start, end, own in inc.clip_windows)

    def _submit(self, ch: _Channel, inc: _Incident, req: MediaRequest) -> None:
        """Register a request (outstanding, marked submitting) and queue it; ``process()`` submits
        it after releasing the lock (K12)."""
        ch.media_requested += 1
        self._made += 1
        entry = _Request(req.kind, ch.idx, inc.serial, inc.event_id, req, submitting=True, alarm_tau=ch.tau,
                         order=self._made)
        self._outstanding[req.request_id] = entry
        self._queued.append(entry)

    def _poll_media(self) -> None:
        try:
            results = self.media.poll_results()
        except Exception as exc:
            self.media_errors += 1
            self._warn("media result poll failed", exc)
            return
        for r in results:
            try:
                self._on_media_result(r)
            except Exception as exc:  # a malformed result must not stop the others
                self.media_errors += 1
                self._warn("media result handling failed", exc)

    def _on_media_result(self, r: MediaResult) -> None:
        """One result (under the lock). Its line is built from the request entry (kind, channel,
        event, path); the result gives the state, size, sha256, times, error and detail keys."""
        rid = r.request_id
        table = self._outstanding
        entry = table.get(rid)
        if entry is None and rid in self._forgotten:  # live: forgotten by the bound, still written
            table = self._forgotten
            entry = table[rid]
        if entry is None:  # never made, already final, or dropped from the forgotten map
            self.media_unknown_results += 1
            return
        state = MediaState(r.state)
        ch = self._channels[entry.channel_idx]
        if state not in _FINAL_MEDIA:
            if entry.generating:  # at most one GENERATING line per request
                self.media_nonfinal_dropped += 1
                return
            rec = self._result_record(ch, entry, r, state)
            entry.generating = True
        else:
            refusal = result_refusal(r)
            if refusal is not None:  # a refusal made on the far side (the bridge): like a refused request()
                del table[rid]
                self._on_refusal(entry, refusal)
                return
            rec = self._result_record(ch, entry, r, state)
            del table[rid]
        ch.media_results[state.value] = ch.media_results.get(state.value, 0) + 1
        self._media_line(ch.idx, entry.serial, entry.kind, state, rid, rec)

    def _media_line(self, idx: int, serial: int, kind: MediaKind, state: MediaState, request_id: str, rec: dict) -> None:
        if self.live:
            self.log.event(rec)
            return
        self._arrivals += 1
        final = 1 if state in _FINAL_MEDIA else 0
        self._deferred.append(((idx, serial, _KIND_RANK.get(kind, 9), request_id, final, self._arrivals), rec))

    def _result_record(self, ch: _Channel, entry: _Request, r: MediaResult, state: MediaState) -> dict:
        path = entry.req.rel_path if state in _WITH_FILE else None
        sha = r.sha256 if isinstance(r.sha256, str) and r.sha256 else None
        rec = {
            "kind": "media", "event_id": entry.event_id, "ch": ch.channel_id, "media": entry.kind.value,
            "state": state.value, "path": path or None, "sha256": sha, "start_t": num(r.start_t, 6),
            "end_t": num(r.end_t, 6), "request_id": entry.req.request_id, "size_bytes": int(r.size_bytes or 0),
            "error": mask_capped(str(r.error), _TEXT_MAX) if r.error else None,
        }
        rec.update(self._detail_keys(r.detail))
        return rec

    @staticmethod
    def _detail_keys(detail: Any) -> dict:
        """The keys of ``MediaResult.detail`` a media line copies (``MEDIA_LINE_DETAIL_KEYS``, when
        present): deterministic scalars only, strings masked; never free_mb or timings (K05)."""
        out: dict[str, Any] = {}
        if not isinstance(detail, Mapping):
            return out
        for key in MEDIA_LINE_DETAIL_KEYS:
            if key not in detail:
                continue
            v = detail[key]
            if isinstance(v, str):
                out[key] = mask_capped(v, _TEXT_MAX)
            elif v is None or isinstance(v, (bool, int)):
                out[key] = v
            elif isinstance(v, float):
                out[key] = v if math.isfinite(v) else None
        return out

    def _media_record(self, entry: _Request, state: MediaState, **keys: Any) -> dict:
        """A media line of a request without a result of its own (a refusal, the stop-time line)."""
        rid = entry.req.request_id
        return {"kind": "media", "event_id": entry.event_id, "ch": self._channels[entry.channel_idx].channel_id,
                "media": entry.kind.value, "state": state.value, "path": None, "sha256": None, "start_t": None,
                "end_t": None, "request_id": rid, "size_bytes": 0, **keys}

    def _on_refusal(self, entry: _Request, refusal: MediaRefusal) -> None:
        """Under the lock: a live FULL refusal is kept for a resubmission (K04); any other refusal,
        every video-clock refusal and one after ``stop()`` began is final."""
        if self.live and refusal in RETRYABLE_REFUSALS and not self._stopped:
            if entry.refused_at is None:
                entry.refused_at = time.monotonic()
            entry.submitting = False
            self._retries[entry.req.request_id] = entry
            return
        self._refused(entry, refusal)

    def _refused(self, entry: _Request, refusal: MediaRefusal) -> None:
        ch = self._channels[entry.channel_idx]
        ch.media_refused += 1
        ch.media_refused_by[refusal.value] = ch.media_refused_by.get(refusal.value, 0) + 1
        self._media_line(ch.idx, entry.serial, entry.kind, MediaState.SKIPPED, entry.req.request_id,
                         self._media_record(entry, MediaState.SKIPPED, error=None, reason="refused",
                                            refused=refusal.value))

    def _take_submissions(self) -> tuple[list[_Request], list[_Request]]:
        """Under the lock: what ``process()`` submits after releasing it. The live retries due,
        oldest request first (one whose alarm channel's incident clock or the monotonic clock
        passed the retry window since the alarm or its first refusal is given up now with its
        refusal line; the others stay pending until ``_submit_batch`` takes them), and the requests
        made in this sample (outstanding and marked submitting until their outcome is recorded)."""
        retries: list[_Request] = []
        if self._retries:
            now = time.monotonic()
            for rid, entry in list(self._retries.items()):
                refused_at = entry.refused_at if entry.refused_at is not None else now
                if (self._channels[entry.channel_idx].tau - entry.alarm_tau > _RETRY_WINDOW_S + _EPS
                        or now - refused_at > _RETRY_WINDOW_S):
                    del self._retries[rid]
                    self._refused(entry, MediaRefusal.FULL)
                else:
                    retries.append(entry)
            if len(retries) > 1:  # a FULL refusal moves its entry to the end of the map
                retries.sort(key=lambda e: e.order)
        queued = self._queued
        if queued:
            self._queued = []
        return retries, queued

    def _submit_batch(self, retries: list[_Request], queued: list[_Request]) -> None:
        """Outside the lock (emit thread): resubmit the live retries due, then submit the requests
        of this sample, recording each outcome under the lock (K04, K12).

        Each pending retry is resubmitted at most once per call. Once a resubmission of a channel
        is refused FULL again, that channel's other retries are not asked in this call (they stay
        pending, in order): a full queue or a full channel share refuses them too, and asking each
        one on every sample of every channel would cost (pending retries x samples) refused calls.
        A FULL made on the far side (multi-process layout: the proxy accepts, the worker's bridge
        answers later with a marked SKIPPED result) is not seen here: every retry whose far-side
        refusal has arrived is resubmitted in this call, one shm command each, and only a FULL
        returned by the proxy's ``request()`` (the worker's open commands, its send queue or the
        result inbox are full) holds the channel's other retries back. A request made in this
        sample is always submitted once."""
        full: set[int] = set()  # channels whose resubmission was refused FULL in this call
        for entry in retries:
            if entry.channel_idx in full:
                continue
            rid = entry.req.request_id
            with self._lock:
                if self._stopped or self._retries.get(rid) is not entry:
                    continue  # stop() began (it gives the pending retries up), or it is no longer pending
                del self._retries[rid]
                entry.submitting = True
                self._outstanding[rid] = entry
                self._channels[entry.channel_idx].media_retries += 1
            refusal, exc = self._ask(entry)
            with self._lock:
                self._record_outcome(entry, refusal, exc)
            if refusal is MediaRefusal.FULL:
                full.add(entry.channel_idx)
        if not queued:
            return
        outcomes = [(entry, *self._ask(entry)) for entry in queued]
        with self._lock:
            for entry, refusal, exc in outcomes:
                self._record_outcome(entry, refusal, exc)

    def _ask(self, entry: _Request) -> tuple[MediaRefusal | None, Exception | None]:
        """Outside the lock: ``MediaService.request`` and how its answer reads (``refusal_of``, also
        inside the try: a return value whose truth value raises is a service bug too). A raising
        service reads as UNSPECIFIED. Not asked once stop() wrote its final lines."""
        if self._final:  # stop() already wrote this request's final line: nothing more to ask
            return None, None
        try:
            return refusal_of(self.media.request(entry.req)), None
        except Exception as exc:  # a media service bug must not stop the events
            return MediaRefusal.UNSPECIFIED, exc

    def _record_outcome(self, entry: _Request, refusal: MediaRefusal | None, exc: Exception | None) -> None:
        """Under the lock: accepted (``refusal`` None): clear the submitting mark; refused: remove
        the entry and write its refusal line, or keep a live FULL refusal for a retry (K04)."""
        if self._final:  # the request already has its stop-time line
            self.after_stop += 1
            return
        if exc is not None:
            self.media_errors += 1
            self._warn("media request failed", exc)
        rid = entry.req.request_id
        if self._outstanding.get(rid) is not entry:  # a result already ended it (stop() polled meanwhile)
            return
        if refusal is None:
            entry.submitting = False
            self._bound_outstanding()
            return
        del self._outstanding[rid]
        self._on_refusal(entry, refusal)

    def _bound_outstanding(self) -> None:
        """Live mode: beyond ``_MAX_OUTSTANDING`` the oldest accepted requests are forgotten into a
        map of the same bound (oldest dropped), whose final results are still written. Video-clock
        mode keeps every request: which ones were forgotten would depend on when results arrived,
        and stop() must wait for all of them (the media service bounds its own queue there)."""
        if not self.live:
            return
        while len(self._outstanding) > _MAX_OUTSTANDING:
            rid = next((k for k, e in self._outstanding.items() if not e.submitting), None)
            if rid is None:
                return
            self._forgotten[rid] = self._outstanding.pop(rid)
            self.media_forgotten += 1
            while len(self._forgotten) > _MAX_OUTSTANDING:
                del self._forgotten[next(iter(self._forgotten))]

    def _final_lines(self) -> None:
        """Under the lock, at stop: a failed line per request without a final result, the refusal
        lines of the live retries given up now, then (video-clock mode) every held-back line."""
        unresolved = list(self._outstanding.values())
        self.media_unresolved = len(unresolved)
        if unresolved:
            log.warning("%d media request(s) unresolved at stop", len(unresolved))
        given_up = list(self._retries.values())  # live mode only
        self._retries.clear()
        lines = [(e, True) for e in unresolved] + [(e, False) for e in given_up]
        lines.sort(key=lambda x: (x[0].channel_idx, x[0].serial, _KIND_RANK.get(x[0].kind, 9), x[0].req.request_id))
        for entry, failed in lines:  # video-clock mode: into _deferred, under the same key
            if failed:
                self._media_line(entry.channel_idx, entry.serial, entry.kind, MediaState.FAILED, entry.req.request_id,
                                 self._media_record(entry, MediaState.FAILED, error=_STOP_ERROR, reason=_STOP_ERROR))
            else:
                self._refused(entry, MediaRefusal.FULL)
        for _, rec in sorted(self._deferred, key=lambda item: item[0]):
            self.log.event(rec)
        self._deferred.clear()

    def _hand_over(self, wait: bool = False) -> None:
        """Outside the lock: write the buffered lines to the event log in call order (K12). The
        hand-over lock keeps that order when ``stop()`` and a ``process()`` hand over at once;
        ``wait``: also wait for a hand-over in progress (stop's last one, before its flush)."""
        if not wait and not self.log.lines:  # nothing buffered by this call (lines are added under the lock)
            return
        with self._handover:
            while True:
                with self._lock:
                    if not self.log.lines:
                        return
                    batch = list(self.log.lines)
                    self.log.lines.clear()
                for events, rec in batch:
                    try:
                        if events:
                            self._event_log.event(rec)
                        else:
                            self._event_log.candidate(rec)
                    except Exception as exc:  # pragma: no cover - the event log counts its own errors
                        with self._lock:
                            self.errors += 1
                            self._warn("writing an event line failed", exc)

    def _tick(self) -> None:
        try:
            self._event_log.tick()
        except Exception as exc:  # pragma: no cover - the event log counts its own errors
            with self._lock:
                self.errors += 1
                self._warn("event log tick failed", exc)

    @staticmethod
    def _clip_late(ch: _Channel, inc: _Incident, ev: Candidate) -> float:
        """How far the alarm lies behind its evidence sample, on the incident clock (K02): the clock
        since the incident's last candidate (``ev`` is ``inc.last``) plus that candidate's own
        evidence age (firing time minus evidence time). The incident clock does not jump at a
        timeline reset; without one this equals the alarm time minus the evidence time."""
        late = (ch.tau - inc.last_tau) + _evidence_age(ev)
        return round(late, 6) if math.isfinite(late) and late > 0.0 else 0.0

    # ------------------------------------------------------------------ records
    def _cid(self, ch: _Channel, c: Candidate, i: int) -> str:
        return self.ids.candidate_id(ch.channel_id, c.seq, i, c.rule_id, c.zone_id, c.subject, c.t_s)

    def _candidate(self, ch: _Channel, c: Candidate, cid: str, reason: str | None, event_id: str | None,
                   ctx: Mapping[str, Any]) -> None:
        if reason is not None:
            ch.suppressed[reason] = ch.suppressed.get(reason, 0) + 1
        rec = {
            "ch": ch.channel_id, "seq": c.seq, "t": num(c.t_s, 6), "rule": c.rule_id, "type": enum_text(c.rule_type),
            "zone": c.zone_id, "trigger": enum_text(c.trigger), "onset_t": num(c.onset_s, 6),
            "track_ids": list(c.track_ids), "boxes": box_list(c.boxes), "count": c.count, "dwell_s": num(c.dwell_s, 3),
            "direction": c.direction, "severity": c.severity, "ruleset": c.ruleset_id,
            "suppressed": reason is not None, "reason": reason, "event_id": event_id,
            "candidate_id": cid, "subject": c.subject, "pts": c.pts, "classes": class_labels(c.classes),
            "frame_capture_at": iso_ms(_wall(ctx, c.t_capture_ns)), "capture_clock": c.capture_source,
        }
        if c.evidence_t_s is not None:  # the boxes were seen in an older sample than the firing one (K02)
            rec["evidence_t"] = num(c.ev_t_s, 6)
        rec.update(_lineage(ctx))
        if self.live:
            rec["fired_at"] = iso_ms(self._now_ns())
        self.log.candidate(rec)

    def _update_record(self, ch: _Channel, inc: _Incident, out: RuleOutput, cause: str, zone_count: int,
                       new: Sequence[_Subject], via: str | None = None, evidence_t: float | None = None) -> dict:
        """An ``update`` line. ``new``: the people who joined in this sample. A ``new_person`` line also
        carries them as merge evidence (K07): their boxes at ``evidence_t``, their track ids, the rule
        type and ``via`` ("candidate": a candidate brought them; "state": the rule state did)."""
        rec = {"kind": "update", "event_id": inc.event_id, "ch": ch.channel_id, "t": num(out.t_s, 6),
               "count": inc.persons, "dup_count": inc.dup_count, "track_ids": inc.track_ids(),
               "seq": out.seq, "cause": cause, "new_persons": len(new), "zone_count": zone_count,
               "zone": inc.key[0], "rule": inc.rule_id}
        if cause == "new_person":
            rec.update(type=enum_text(inc.last.rule_type), boxes=box_list(s.box for s in new if s.box is not None),
                       new_track_ids=sorted({i for s in new for i in s.ids}), evidence_t=num(evidence_t, 6), via=via)
        return rec

    def _state_newcomers(self, ch: _Channel, inc: _Incident, state: RuleState, out: RuleOutput,
                         ctx: Mapping[str, Any], tau: float, tracks: _Tracks) -> list[_Subject]:
        """People the rule state brings into an ID-free incident that is not pending (K07 via 'state'):
        a track of ``state.track_ids`` that the tracker observes in this sample, with a box in
        ``track_boxes``, that belongs to no subject and matches none ((a)-(c)) is a new person. The
        ID-free trigger fires once per occupancy episode, so a person entering an occupied zone brings
        no candidate. An id of a subject dropped from matching (``dropped_ids``) is no newcomer.

        A notified incident writes their ``update`` line (and the re-notification) here. An incident
        not notified yet writes nothing: in the sample that confirms it, ``_observe`` writes their line
        after the confirmed alarm (none when the cap holds the alarm back). Returns the newcomers."""
        known = {i for s in inc.subjects for i in s.ids}
        fresh = sorted({i for i in state.track_ids if i not in known and not self._was_dropped(inc, i)})
        if not fresh:
            return []
        observed, boxes = tracks.observed, tracks.boxes
        if not observed or not boxes:
            return []
        active = set(state.track_ids)
        new: list[_Subject] = []
        for tid in fresh:
            box = boxes.get(tid) if tid in observed else None
            if box is None:
                continue  # tentative or lost (not observed now), or no box: not a newcomer
            box = tuple(box)
            # No 'used' list: a subject matched or added here has an observed track now, so (b)'s
            # guard and (c) keep the next observed track from joining it unless it is a duplicate.
            subj = self._match(inc, tid, box, tau, active, [], inc.cfg.switch_window_s, tracks)
            if subj is not None:
                subj.ids.add(tid)
                subj.box, subj.box_tau, subj.active_tau = box, tau, tau
                subj.observed_at(box, tau)
                continue
            subj = _Subject({tid}, box, tau, tau, box, tau)
            inc.subjects.append(subj)
            inc.persons += 1
            new.append(subj)
        if not new:
            return new
        self._keep_recent_subjects(inc)
        if not inc.notified:  # being confirmed (_observe writes the line after the alarm) or silent: no line
            return new
        ch.updates += 1
        self.log.event(self._update_record(ch, inc, out, "new_person", state.count, new, "state", out.t_s))
        if inc.cfg.renotify_new_person:
            self._try_alarm(ch, inc, out, ctx, "renotify", "new_person", None, None, state, tau, newcomers=new)
        return new

    _MAX_DROPPED_IDS = 4096  # track ids of dropped subjects remembered per incident (the most recently seen)

    @staticmethod
    def _keep_recent_subjects(inc: _Incident) -> None:
        """Keep the most recently seen ``_MAX_SUBJECTS`` subjects for matching. The ids of the others
        stay known (``dropped_ids``): a person counted once is never counted again by its track id."""
        if len(inc.subjects) <= _MAX_SUBJECTS:
            return
        inc.subjects.sort(key=lambda s: max(s.active_tau, s.box_tau))  # stable: reproducible
        n = len(inc.subjects) - _MAX_SUBJECTS
        dropped = inc.dropped_ids
        for s in inc.subjects[:n]:
            for i in sorted(s.ids):
                dropped.pop(i, None)
                dropped[i] = None
        del inc.subjects[:n]
        while len(dropped) > EventProcessor._MAX_DROPPED_IDS:
            del dropped[next(iter(dropped))]

    @staticmethod
    def _was_dropped(inc: _Incident, tid: int) -> bool:
        """Is ``tid`` an id of a subject dropped from matching? It was seen again: it becomes the most
        recently seen of ``dropped_ids``, so that an id still present is not forgotten."""
        dropped = inc.dropped_ids
        if tid not in dropped:
            return False
        del dropped[tid]
        dropped[tid] = None
        return True

    _DUPLICATE_IOU = 0.5  # rule (b): two observed tracks are one person only above this overlap (proposal)

    @staticmethod
    def _same_object(box: Box, subj: _Subject, observed: frozenset[int],
                     track_boxes: Mapping[int, Box] | None) -> bool:
        """May ``box`` (of a track observed now) be the subject although the subject's own track is
        observed too? Only for a duplicate track: IoU >= ``_DUPLICATE_IOU`` with the subject's observed
        track box (its last box when the tracker gave none). True when no track of it is observed."""
        seen = subj.ids & observed
        if not seen:
            return True
        others = [tuple(track_boxes[i]) for i in seen if i in track_boxes] if track_boxes else []
        return max(EventProcessor._iou(box, b) for b in (others or [subj.box])) >= EventProcessor._DUPLICATE_IOU

    @staticmethod
    def _iou(a: Sequence[float], b: Sequence[float]) -> float:
        iw = min(a[2], b[2]) - max(a[0], b[0])
        ih = min(a[3], b[3]) - max(a[1], b[1])
        if not (iw > 0.0 and ih > 0.0):  # disjoint, touching, or not finite
            return 0.0
        inter = iw * ih
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0.0 else 0.0

    def _channel_record(self, ch: _Channel, out: RuleOutput, state: str) -> dict:
        return {"kind": "channel", "ch": ch.channel_id, "t": num(out.t_s, 6), "state": state, "seq": out.seq,
                "alarms_last_hour": len(ch.emitted), "attempts_last_hour": len(ch.attempts),
                "max_alarms_per_hour": self.cfg.max_alarms_per_hour}

    # ------------------------------------------------------------------ helpers
    def _stats(self, ch: _Channel) -> dict:
        states = [inc.state for inc in ch.incidents.values()]
        by_cause = {k: ch.alarms_by_cause.get(k, 0) for k in ALARM_CAUSES}
        return {
            "samples": ch.samples, "candidates": ch.candidates, "alarms": ch.alarms_first + ch.alarms_renotify,
            "alarms_first": ch.alarms_first, "alarms_renotify": ch.alarms_renotify,
            # KPI-04 (P2D-02): candidates == alarms_from_candidates + sum(suppressed)
            "alarms_by_cause": by_cause,
            "alarms_from_candidates": by_cause["candidate"] + by_cause["new_person_candidate"], "updates": ch.updates,
            "suppressed": dict(ch.suppressed), "rate_capped": ch.rate_capped, "noisy": ch.noisy,
            "noisy_episodes": ch.noisy_episodes, "alarms_last_hour": len(ch.emitted),
            "incidents_opened": ch.incidents_opened, "incidents_open": sum(1 for s in states if s in _OPEN),
            "incidents_cooldown": sum(1 for s in states if s is IncidentState.COOLDOWN),
            "incidents_unconfirmed": ch.unconfirmed, "ended": dict(ch.ended), "timeline_resets": ch.timeline_resets,
            "media_requested": ch.media_requested, "media_refused": ch.media_refused,
            "media_results": dict(ch.media_results), "media_retries": ch.media_retries,
            "media_refused_by": dict(ch.media_refused_by),
        }

    def _warn(self, what: str, exc: BaseException) -> None:
        now = time.monotonic()
        if now - self._last_warn >= _WARN_INTERVAL_S:
            self._last_warn = now
            log.error("%s (%d error(s) so far): %s", what, self.errors + self.media_errors, safe_exc(exc))


def _evidence_age(c: Candidate) -> float:
    """How much older the candidate's evidence sample is than its firing sample (seconds, >= 0):
    its boxes were seen that long before the incident-clock time of the firing sample (K02)."""
    t, ev_t = _finite(c.t_s), _finite(c.ev_t_s)
    return t - ev_t if t is not None and ev_t is not None and t > ev_t else 0.0


def _finite(value: Any) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _wall(ctx: Mapping[str, Any], t_ns: int) -> int | None:
    wall_of = ctx.get("wall_of")
    if wall_of is None:
        return None
    try:
        return int(wall_of(int(t_ns)))
    except Exception:  # a clock problem must not lose the record
        return None


def _lineage(ctx: Mapping[str, Any]) -> dict[str, Any]:
    sha = ctx.get("model_sha256")
    cfg = ctx.get("config_sha256")
    return {"model": ctx.get("model_id"), "model_sha256": sha[:16] if isinstance(sha, str) else None,
            "precision": ctx.get("precision"), "cfg": cfg[:16] if isinstance(cfg, str) and cfg else None}


def _pair(ids: Sequence[int], boxes: Sequence[Box],
          track_boxes: Mapping[int, Box] | None) -> tuple[list[tuple[int | None, Box | None]], tuple[int, ...]]:
    """Pair a candidate's track ids with its evidence boxes through the tracker's boxes: each id
    (in the given order) takes the free evidence box nearest to its track box, within half a box
    size. Returns the objects and the ids left unpaired (all of them without the tracker's view)."""
    objs: list[list[Any]] = [[None, b] for b in boxes]
    loose: list[int] = []
    for tid in ids:
        tb = track_boxes.get(tid) if track_boxes else None
        best, best_d = None, math.inf
        if tb is not None:
            for k, (other, b) in enumerate(objs):
                if other is not None:
                    continue
                d = _centre_distance(tb, b)
                if d <= _radius(tb, b, 0.0) and d < best_d:
                    best, best_d = k, d
        if best is None:
            loose.append(tid)
        else:
            objs[best][0] = tid
    return [(o[0], o[1]) for o in objs], tuple(loose)


def _centre_distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot((a[0] + a[2] - b[0] - b[2]) / 2.0, (a[1] + a[3] - b[1] - b[3]) / 2.0)


def _radius(a: Sequence[float], b: Sequence[float], age: float) -> float:
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return size * (0.5 + _SPEED_SIZES_PER_S * max(0.0, age))
