"""Media requests across processes (multi-process layout; analysis 6.1 'qs-event -> qs-ingest 클립
절단 요청'): the packet rings live in the ingest workers, the incident layer in the inference process.

* :class:`RemoteMediaService` (inference process) is the incident layer's ``MediaService``. It
  forwards each ``MediaRequest`` as JSON to the ingest worker that owns the channel over the shared
  memory command channel (``ShmConsumer.send_command``, protocol 3 and later) and turns the command
  results back into ``MediaResult`` objects. A command that ends with an error (the worker was lost,
  closed or quarantined, its handler failed) becomes a FAILED result with the masked reason, so
  every accepted request ends in a final state. Live mode only: a request without a final result
  ``pre_s + post_s + deadline_margin_s`` after it was sent is FAILED and later results for it are
  ignored (the transport has no command timeout). Video-clock mode has no deadline: the worker
  always answers, or the connection ends and the consumer fails the command.
* :class:`MediaCommandBridge` (ingest worker) receives the commands on the producer's connection
  thread (``on_command`` only queues them and returns), hands them to the worker's ``MediaWorker``
  on a thread of its own and sends every ``MediaResult`` back with ``send_command_result``
  (GENERATING as a non-final result, the final state as the final one). A request the media worker
  refuses is answered at once with a final SKIPPED result marked as a refusal:
  ``detail = {"reason": "refused by the media worker", "refused": <MediaRefusal value>}``
  (``"media closed"`` and ``"closed"`` once the bridge has closed its media), so the incident layer
  records it like a refusal of ``request()`` in the single-process layout.

Refusals (``RemoteMediaService.request`` returns True or a falsy ``MediaRefusal``): CLOSED once
``close()`` was called, INVALID for something that is not a usable ``MediaRequest`` (or a payload
over the transport limit), OFF for a kind switched off in the media config (``snapshot``/``clip``:
no command is sent, as ``MediaWorker`` refuses it in the single-process layout), UNKNOWN_CHANNEL
when no worker owns the channel. When the transport refuses the command (``send_command`` None:
the result inbox, the worker's 256 open commands or its send queue are full, or it is not
connected): live mode returns FULL while the worker is connected (the incident layer may retry)
and TRANSPORT when it is not. Video-clock mode does not refuse for lack of room (MUST-13 AC2): it
takes the results that arrived meanwhile (``poll_results`` returns them later), waits about 20 ms
and sends again, for up to ``video_wait_s`` (120 s, like ``MediaWorker``); it returns TRANSPORT at
once when the worker is not connected, after ``video_wait_s``, and at once for a worker whose last
wait already ran out without a send getting through since (so a stuck worker costs one wait, not
one per request). It never holds the proxy's lock while it waits (each attempt holds it across the
send and the registration of the request), so ``stats()``, ``pending()``, ``poll_results()`` and
``close()`` never wait behind it, and it returns CLOSED as soon as ``close()`` was called.

Results are not trusted (a buggy or compromised ingest worker, P2R-16). Each one is checked against
its own pending request, one by one, so a bad result never costs the others of the same poll: the
JSON must be an object whose ``request_id``, ``kind``, ``channel_idx``, ``event_id`` and
``rel_path`` equal the request's, with a known ``state`` that agrees with the final flag, an int
``size_bytes`` >= 0, a ``sha256`` that is empty or 64 lowercase hex digits, finite or null
``start_t``/``end_t`` (NaN and Infinity are rejected), a string or null ``error`` and an object or
null ``detail``. The ``MediaResult`` passed on is built from the request (id, kind, channel, event,
path); from the worker it takes only the state, size, sha256, times, the ``error`` masked and capped
at 1000 characters and ``detail`` reduced to at most 64 entries (of the first 256) with scalar values
(strings masked and capped at 1000 characters, at most 2048 characters of them masked per result,
a later string that does not fit is dropped; lists and objects are dropped). A long string is cut
before it is masked, so the masking cost stays bounded, at a point moved left so that the text kept
is a prefix of the whole string masked: no registered secret, of any length, and no URL user
information is cut in two (``mask_capped`` of ``common/masking.py``, imported here as
``_mask_capped``); every check runs before any masking. A final result that fails a check is FAILED
('unreadable result from the ingest worker', ``failed_unreadable``); a non-final one is dropped.
Both count in ``results_rejected``. Only the first non-final result of a clip command is looked at
(passed on when it is a valid GENERATING); every other non-final result is dropped unparsed and
counted in ``non_final_dropped``, so a flood of progress lines costs no parsing and no masking.
The incident layer cuts the error and the detail strings of every media line with the same
``mask_capped(text, 1000)`` in both layouts, so the lines do not depend on the layout. Peer
authentication of the worker is not done here, and no peer pid check is made (decision P2D-13): in
the built-in layout the control socket, the segments and the lock files are private to the service
user (0600, in a run folder it owns that neither its group nor others can write; made 0700), and the
transport quarantines a connection that publishes frames for a channel of another worker or sends a
report it cannot parse.

Shutdown: ``RemoteMediaService.close()`` marks the proxy closing first (a waiting ``request()``
returns CLOSED, later ones are refused) and then sends ``{"op": "close"}`` to every connected
worker, sending it again every 20 ms while the transport refuses it (a busy worker with 256 open
commands) until it is accepted or that worker's connection is gone; commands of one connection stay
in order, so the bridge sees it after every request of that worker. The bridge then closes its
``MediaWorker`` (which handles every queued request in video-clock mode, finishes or truncates the
clips), sends the results and only then answers the close command, which ``close()`` waits for.
The results stay available to ``poll_results`` until taken. So in video-clock mode the media
results do not depend on when the worker processes were stopped (MUST-13 AC2): the pipeline
closes the media service only after the engine has emitted every sample, before it stops the
workers.

Payloads: requests ``MediaRequest.to_json()``, results ``MediaResult.to_json()`` (both well under the
transport's 60,000-byte limit; a result over it is replaced by a FAILED one). The command id is
never written to results or events; ``request_id`` is the deterministic id.
"""

from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

from ..common.event_types import REFUSED_KEY, MediaKind, MediaRefusal, MediaRequest, MediaResult, MediaState, refusal_of
from ..common.masking import CUT_GUARD as _CUT_GUARD
from ..common.masking import mask_capped as _mask_capped  # moved to common/masking.py (same function)
from ..common.masking import safe_exc

log = logging.getLogger(__name__)

FINAL_STATES = frozenset({MediaState.COMPLETE, MediaState.TRUNCATED, MediaState.FAILED, MediaState.SKIPPED})
CLOSE_OP = b'{"op":"close"}'
MAX_PAYLOAD_BYTES = 60_000  # transport.shm.MAX_COMMAND_BYTES (not imported: that module is large)
VIDEO_WAIT_S = 120.0  # video-clock mode: how long request() keeps sending (MediaWorker's video_wait_s)
UNREADABLE = "unreadable result from the ingest worker"
_RETRY_WAIT_S = 0.02  # proxy: pause between two sends of a refused request or close op
_IDLE_WAIT_S = 0.5  # bridge: wake-up period with nothing to do
_BUSY_WAIT_S = 0.02  # bridge: result polling period while requests are outstanding
_DONE_WAIT_S = 2.0  # bridge: how long to keep sending results at shutdown
_TEXT_MAX = 1000  # characters kept of a worker's error text and of each detail string
_DETAIL_TEXT_BUDGET = 2048  # characters of detail strings masked per result (later string entries dropped)
_DETAIL_MAX_ENTRIES = 64
_DETAIL_SCAN_MAX = 256  # detail entries looked at per result
_DETAIL_KEY_MAX = 64
_INT_LIMIT = 1 << 63
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_STATES = {s.value: s for s in MediaState}
_WARN_EVERY_S = 10.0  # proxy: at most one warning of a kind (and worker) per this period


def _exc_text(exc: BaseException, limit: int = 200) -> str:
    """``safe_exc(exc)`` cut to ``limit`` characters at a bounded cost (the text may quote a worker)."""
    return f"{type(exc).__name__}: {_mask_capped(str(exc), limit)}"[:limit]


def _failed(req: MediaRequest, reason: str) -> MediaResult:
    reason = _mask_capped(reason)
    return MediaResult(req.request_id, MediaKind(req.kind), req.channel_idx, req.event_id, MediaState.FAILED,
                       req.rel_path, error=reason, detail={"reason": reason})


# ---------------------------------------------------------------------------------- result checks
def _no_constant(name: str):
    raise ValueError(f"{name} is not a finite number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # 1e999
        raise ValueError("number out of range")
    return value


def _time(value: Any) -> float | None:
    if value is None:
        return None
    if type(value) not in (int, float):
        raise ValueError("start_t/end_t must be a number or null")
    out = float(value)  # OverflowError for an int beyond the float range
    if not math.isfinite(out):
        raise ValueError("start_t/end_t out of range")
    return out


def _clean_detail(detail: dict) -> dict:
    """At most 64 entries (of the first 256) with short keys and scalar values; strings masked and
    capped (``_mask_capped``), at most 2048 characters of them masked per result: a later string
    entry that does not fit is dropped."""
    out: dict = {}
    budget = _DETAIL_TEXT_BUDGET
    for n, (key, value) in enumerate(detail.items()):
        if len(out) >= _DETAIL_MAX_ENTRIES or n >= _DETAIL_SCAN_MAX:
            break
        if type(key) is not str or len(key) > _DETAIL_KEY_MAX:
            continue
        if value is None or type(value) in (bool, float):  # floats are finite (parsed by _finite_float)
            out[key] = value
        elif type(value) is int:
            if -_INT_LIMIT < value < _INT_LIMIT:
                out[key] = value
        elif type(value) is str:
            cost = min(len(value), _TEXT_MAX + _CUT_GUARD)  # what _mask_capped masks at most
            if cost <= budget:
                budget -= cost
                out[key] = _mask_capped(value)
    return out


def _read_result(req: MediaRequest, payload: bytes, final: bool) -> tuple[MediaState, dict]:
    """The worker's ``MediaResult`` JSON for ``req``, checked field by field: (state, the fields the
    worker may set). Raises (ValueError, TypeError, RecursionError, ...) for anything else. Every
    check comes before the strings are masked, and no error message quotes the worker's text."""
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("result too large")
    d = json.loads(payload, parse_constant=_no_constant, parse_float=_finite_float)
    if type(d) is not dict:
        raise ValueError("result is not a JSON object")
    for key, want in (("request_id", req.request_id), ("kind", MediaKind(req.kind).value),
                      ("event_id", req.event_id), ("rel_path", req.rel_path)):
        value = d.get(key)
        if type(value) is not str or value != want:
            raise ValueError(f"{key} does not match the request")
    idx = d.get("channel_idx")
    if type(idx) is not int or idx != req.channel_idx:
        raise ValueError("channel_idx does not match the request")
    state = d.get("state")
    state = _STATES.get(state) if type(state) is str else None
    if state is None:
        raise ValueError("state is not a known media state")
    if (state in FINAL_STATES) != final:
        raise ValueError(f"state {state.value} with final={final}")
    size = d.get("size_bytes")
    size = 0 if size is None else size
    if type(size) is not int or not 0 <= size < _INT_LIMIT:
        raise ValueError("size_bytes must be an int >= 0")
    sha = d.get("sha256")
    sha = "" if sha is None else sha
    if type(sha) is not str or (sha and not _SHA256_RE.fullmatch(sha)):
        raise ValueError("sha256 must be empty or 64 lowercase hex digits")
    start_t, end_t = _time(d.get("start_t")), _time(d.get("end_t"))
    error = d.get("error")
    if error is not None and type(error) is not str:
        raise ValueError("error must be a string or null")
    detail = d.get("detail")
    detail = {} if detail is None else detail
    if type(detail) is not dict:
        raise ValueError("detail must be an object or null")
    return state, {"size_bytes": size, "sha256": sha, "start_t": start_t, "end_t": end_t,
                   "error": None if error is None else _mask_capped(error), "detail": _clean_detail(detail)}


# ---------------------------------------------------------------------------------- inference side
@dataclass(slots=True)
class RemoteMediaStats:
    requests: int = 0
    sent: int = 0
    send_retries: int = 0  # video-clock mode: sends repeated after the transport refused one
    refused_closed: int = 0
    refused_no_worker: int = 0
    refused_transport: int = 0  # send_command refused (live FULL, not connected, video wait ran out)
    refused_invalid: int = 0
    refused_disabled: int = 0  # the kind is switched off in the media config (no command sent)
    results: int = 0
    failed_errors: int = 0  # command ended with an error (worker lost, closed, handler failed)
    failed_unreadable: int = 0  # final results that failed the checks (FAILED instead)
    results_rejected: int = 0  # results that failed the checks (final: FAILED; non-final: dropped)
    non_final_dropped: int = 0  # non-final results dropped unparsed (a snapshot's; a clip's after its first)
    expired: int = 0  # live mode: no final result in time
    unknown: int = 0  # results for a request no longer pending (expired) or never sent
    close_ops: int = 0
    close_retries: int = 0  # close ops sent again after the transport refused them
    close_timeouts: int = 0


@dataclass(slots=True)
class _Pending:
    req: MediaRequest
    deadline: float | None  # live mode: monotonic time after which the request is FAILED
    progress_seen: bool = False  # a non-final result was looked at (passed on or rejected); later ones are not


class RemoteMediaService:
    """``MediaService`` of the inference process in the multi-process layout (module docstring).

    ``consumer`` is the pipeline's ``ShmConsumer``; ``worker_of(channel_idx)`` gives the worker id
    that owns a channel (None: no such worker). ``snapshot``/``clip`` are the media config's kind
    switches: a request of a kind switched off is refused (``MediaRefusal.OFF``, no command sent).
    Thread-safe: ``request`` and ``poll_results`` run on the emit thread (incident layer) and, at
    shutdown, on the thread that stops the pipeline; ``stats`` on any thread (it reads only the
    proxy's own counters and never calls the consumer)."""

    def __init__(self, consumer: Any, worker_of: Callable[[int], int | None], *, live: bool,
                 deadline_margin_s: float = 60.0, snapshot: bool = True, clip: bool = True) -> None:
        self._consumer = consumer
        self._worker_of = worker_of
        self.live = bool(live)
        self.snapshot = bool(snapshot)  # media.snapshot
        self.clip = bool(clip)  # media.clip
        self.video_wait_s = VIDEO_WAIT_S  # video-clock mode: longest wait of one request for the transport
        self._margin_s = float(deadline_margin_s)
        self._lock = threading.Lock()
        self._closing_event = threading.Event()  # wakes a request() that waits for the transport
        self._pending: dict[int, _Pending] = {}  # cmd_id -> request, until its final result
        self._buffer: list[MediaResult] = []  # results taken while waiting or closing, for poll_results
        self._stuck: set[int] = set()  # video-clock mode: workers whose last wait ran out
        self._close_ids: dict[int, int] = {}  # cmd_id of a close op -> worker id
        self._close_unsent: set[int] = set()  # workers whose close op the transport has not accepted yet
        self._closed_workers: set[int] = set()
        self._closing = False
        self._warned: dict[str, float] = {}
        self.counters = RemoteMediaStats()

    def request(self, req: MediaRequest) -> bool | MediaRefusal:
        """``MediaService.request``: True when sent (exactly one final result follows), else the
        ``MediaRefusal`` (module docstring). Video-clock mode may wait for the transport."""
        c = self.counters
        with self._lock:  # held across the send: a result can only be taken once the request is pending
            c.requests += 1
            if self._closing:
                c.refused_closed += 1
                return MediaRefusal.CLOSED
            try:
                kind = MediaKind(req.kind)
                idx = int(req.channel_idx)
                payload = req.to_json()
                span_s = max(0.0, float(req.pre_s)) + max(0.0, float(req.post_s))
            except Exception:  # not a usable MediaRequest: refuse, never raise
                c.refused_invalid += 1
                return MediaRefusal.INVALID
            if not (self.snapshot if kind is MediaKind.SNAPSHOT else self.clip):
                c.refused_disabled += 1
                return MediaRefusal.OFF
            try:
                worker = self._worker_of(idx)
            except Exception:
                worker = None
            if worker is None:
                c.refused_no_worker += 1
                return MediaRefusal.UNKNOWN_CHANNEL
            if len(payload) > MAX_PAYLOAD_BYTES:
                c.refused_invalid += 1
                return MediaRefusal.INVALID
            if self._send(req, worker, payload, span_s):
                return True
            connected = self._connected(worker)
            if self.live or not connected or worker in self._stuck:
                c.refused_transport += 1
                return MediaRefusal.FULL if (self.live and connected) else MediaRefusal.TRANSPORT
        return self._wait_and_send(req, worker, payload, span_s)

    def poll_results(self) -> list[MediaResult]:
        with self._lock:
            out, self._buffer = self._buffer, []
            self._take(self._consumer.poll_command_results(), out)
            if self.live and self._pending:
                self._expire(out)
        return out

    def close(self, timeout_s: float | None = None) -> None:
        """Ask every connected worker to finish its media (see the module docstring) and wait for
        their answers; a waiting ``request()`` returns CLOSED and later requests are refused.
        Results stay available to ``poll_results``."""
        with self._lock:
            if self._closing:
                return
            self._closing = True
            self._closing_event.set()
            try:
                self._close_unsent = {p.worker_id for p in self._consumer.producers() if p.state == "active"}
            except Exception as exc:  # pragma: no cover - the consumer never raises here
                log.error("media close: cannot list the ingest workers: %s", safe_exc(exc))
            self._send_close_ops(retry=False)
        wait = timeout_s if timeout_s is not None else (15.0 if self.live else 600.0)
        deadline = time.monotonic() + wait
        while True:
            with self._lock:
                self._take(self._consumer.poll_command_results(), self._buffer)
                if self._close_unsent:
                    self._send_close_ops(retry=True)
                waiting = len(self._close_unsent) + sum(1 for w in self._close_ids.values()
                                                        if w not in self._closed_workers)
                timed_out = bool(waiting) and time.monotonic() >= deadline
                if timed_out:
                    self.counters.close_timeouts += 1
            if not waiting:
                return
            if timed_out:
                log.warning("media of %d ingest worker(s) did not finish within %.0f s", waiting, wait)
                return
            time.sleep(_RETRY_WAIT_S)

    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def stats(self) -> dict:
        with self._lock:
            d = {k: getattr(self.counters, k) for k in self.counters.__dataclass_fields__}
            d["pending"] = len(self._pending)
        d["kind"] = "remote"
        return d

    # ------------------------------------------------------------------ sending
    def _wait_and_send(self, req: MediaRequest, worker: int, payload: bytes, span_s: float) -> bool | MediaRefusal:
        """Video-clock mode, after the transport refused the first send: send again every 20 ms
        until it is accepted, ``close()`` is called, the worker is gone or ``video_wait_s`` ran out.
        The lock is held only for each attempt and for taking the results that arrived meanwhile
        (the emit thread, which polls them otherwise, is the one waiting here)."""
        c = self.counters
        give_up = time.monotonic() + self.video_wait_s
        while True:
            with self._lock:
                if not self._closing:
                    self._take(self._consumer.poll_command_results(), self._buffer)
            self._closing_event.wait(_RETRY_WAIT_S)
            with self._lock:
                if self._closing:
                    c.refused_closed += 1
                    return MediaRefusal.CLOSED
                c.send_retries += 1
                if self._send(req, worker, payload, span_s):
                    return True
                if not self._connected(worker):
                    c.refused_transport += 1
                    return MediaRefusal.TRANSPORT
                if time.monotonic() >= give_up:
                    self._stuck.add(worker)
                    c.refused_transport += 1
                    self._warn(f"stuck:{worker}", "ingest worker %s took no media command for %.0f s; media "
                               "requests for its channels are refused until it takes one again (the media "
                               "lines of this run now depend on timing)", worker, self.video_wait_s)
                    return MediaRefusal.TRANSPORT

    def _send(self, req: MediaRequest, worker: int, payload: bytes, span_s: float) -> bool:
        """One send (lock held); registers the request as pending when the transport takes it."""
        try:
            cmd_id = self._consumer.send_command(worker, payload)
        except Exception as exc:  # never raise out of request()
            self._warn(f"send:{worker}", "media command for ingest worker %s failed: %s", worker, _exc_text(exc))
            cmd_id = None
        if cmd_id is None:
            return False
        self._stuck.discard(worker)
        self.counters.sent += 1
        deadline = time.monotonic() + span_s + self._margin_s if self.live else None
        self._pending[cmd_id] = _Pending(req, deadline)
        return True

    def _send_close_ops(self, retry: bool) -> None:
        """Lock held: send the close op to every worker that has not taken it yet."""
        for w in sorted(self._close_unsent):
            if retry:
                if not self._connected(w):  # gone: the consumer has failed its open commands
                    self._close_unsent.discard(w)
                    continue
                self.counters.close_retries += 1
            try:
                cmd_id = self._consumer.send_command(w, CLOSE_OP)
            except Exception as exc:  # pragma: no cover - CLOSE_OP is valid bytes
                log.error("media close op for ingest worker %s failed: %s", w, safe_exc(exc))
                self._close_unsent.discard(w)
                continue
            if cmd_id is not None:
                self._close_ids[cmd_id] = w
                self._close_unsent.discard(w)
                self.counters.close_ops += 1

    def _connected(self, worker: int) -> bool:
        try:
            return any(p.worker_id == worker and p.state == "active" for p in self._consumer.producers())
        except Exception:  # pragma: no cover - the consumer never raises here
            return False

    # ------------------------------------------------------------------ results (lock held)
    def _take(self, results: list, out: list[MediaResult]) -> None:
        for r in results:
            try:
                final = bool(r.final) or r.error is not None
                if r.cmd_id in self._close_ids:
                    if final:
                        self._closed_workers.add(self._close_ids[r.cmd_id])
                    continue
                entry = self._pending.get(r.cmd_id)
                if entry is None:
                    self.counters.unknown += 1
                    continue
                if final:
                    del self._pending[r.cmd_id]
                self.counters.results += 1
                res = self._convert(entry, r, final)
            except Exception as exc:  # pragma: no cover - not a CommandResult; keep the others
                self.counters.results_rejected += 1
                self._warn("take", "media command result skipped: %s", _exc_text(exc))
                continue
            if res is not None:
                out.append(res)

    def _convert(self, entry: _Pending, r, final: bool) -> MediaResult | None:
        req = entry.req
        c = self.counters
        if r.error is not None:
            c.failed_errors += 1
            return _failed(req, f"ingest worker: {r.error}")
        if not final:
            # Only the first non-final result of a clip command is looked at: an excess progress
            # line (a snapshot's, or a clip's after the first) costs no parsing and no masking.
            if entry.progress_seen or MediaKind(req.kind) is not MediaKind.CLIP:
                c.non_final_dropped += 1
                return None
            entry.progress_seen = True
        try:
            state, fields = _read_result(req, r.payload, final)
        except Exception as exc:  # whatever the worker sent: this result alone is lost
            c.results_rejected += 1
            worker = getattr(r, "worker_id", "?")
            self._warn(f"rejected:{worker}", "media result from ingest worker %s rejected: %s", worker,
                       _exc_text(exc))
            if not final:
                return None
            c.failed_unreadable += 1
            return _failed(req, UNREADABLE)
        return MediaResult(req.request_id, MediaKind(req.kind), req.channel_idx, req.event_id, state, req.rel_path,
                           **fields)

    def _expire(self, out: list[MediaResult]) -> None:
        now = time.monotonic()
        for cmd_id in [k for k, e in self._pending.items() if e.deadline is not None and now > e.deadline]:
            req = self._pending.pop(cmd_id).req
            self.counters.expired += 1
            out.append(_failed(req, "no result from the ingest worker in time"))

    def _warn(self, key: str, msg: str, *args) -> None:
        now = time.monotonic()  # logging only
        if now - self._warned.get(key, -_WARN_EVERY_S) >= _WARN_EVERY_S:
            self._warned[key] = now
            log.warning(msg, *args)


# ---------------------------------------------------------------------------------- ingest worker side
@dataclass(slots=True)
class BridgeStats:
    commands: int = 0
    requests: int = 0
    refused: int = 0  # answered SKIPPED at once (the media worker refused, or media closed)
    results_sent: int = 0
    results_dropped: int = 0  # the command's connection ended before its result could be sent
    close_ops: int = 0


class MediaCommandBridge:
    """Ingest worker side of the media commands (module docstring). ``on_command`` is the
    ``ShmProducer`` callback; ``attach(producer)`` before the first command can arrive."""

    def __init__(self, media: Any) -> None:
        self.media = media  # MediaWorker
        self.producer: Any = None
        self._cond = threading.Condition()
        self._inbox: deque[tuple[int, Any]] = deque()  # (cmd_id, MediaRequest or "close")
        self._cmd_of: dict[str, int] = {}  # request_id -> cmd_id, until its final result
        self._out: deque[tuple[int, bytes, bool]] = deque()  # results waiting to be sent, in order
        self._media_closed = False
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="media-bridge", daemon=True)
        self._started = False
        self.counters = BridgeStats()

    def attach(self, producer: Any) -> None:
        self.producer = producer

    def start(self) -> None:
        if not self._started:
            self._thread.start()  # (this may fail)
            self._started = True

    def on_command(self, cmd: Any) -> None:
        """Producer connection thread: parse and queue, never block. Raising answers the command
        with an error result (the inference side reports it FAILED)."""
        d = json.loads(cmd.payload)
        if isinstance(d, dict) and "op" in d:
            if d.get("op") != "close":
                raise ValueError(f"unknown media operation {d.get('op')!r}")
            item: Any = "close"
        else:
            item = MediaRequest.from_json(cmd.payload)
        with self._cond:
            self._inbox.append((cmd.cmd_id, item))
            self._cond.notify()

    def close(self, timeout_s: float = _DONE_WAIT_S) -> None:
        """Worker shutdown: close the media worker if no close op came, send what is left, stop."""
        with self._cond:
            self._stop = True
            self._cond.notify()
        if self._started:
            self._thread.join(timeout_s + 660.0)
        else:
            self._finish_media()
            self._flush(time.monotonic() + timeout_s)

    def stats(self) -> dict:
        return {k: getattr(self.counters, k) for k in self.counters.__dataclass_fields__}

    # ------------------------------------------------------------------ bridge thread
    def _run(self) -> None:
        while True:
            with self._cond:
                if not self._inbox and not self._stop:
                    self._cond.wait(_BUSY_WAIT_S if (self._cmd_of or self._out) else _IDLE_WAIT_S)
                items = list(self._inbox)
                self._inbox.clear()
                stop = self._stop
            try:
                for cmd_id, item in items:
                    self.counters.commands += 1
                    if isinstance(item, str):  # "close": every result of this worker's media first
                        self.counters.close_ops += 1
                        self._finish_media()
                        self._out.append((cmd_id, b"{}", True))
                    else:
                        self._request(cmd_id, item)
                    # Results go out between the commands of a batch too: a request may wait for
                    # queue room in video-clock mode, and the proxy's commands stay open until then.
                    self._forward()
                    self._send()
                self._forward()
                self._send()
            except Exception as exc:  # pragma: no cover - keep serving the other commands
                log.error("media command bridge failed: %s", safe_exc(exc))
            if stop:
                break
        self._finish_media()
        self._flush(time.monotonic() + _DONE_WAIT_S)

    def _request(self, cmd_id: int, req: MediaRequest) -> None:
        self.counters.requests += 1
        outcome: Any = False
        if not self._media_closed:
            try:
                outcome = self.media.request(req)  # video-clock mode may wait for queue room here
            except Exception as exc:
                log.error("media request failed: %s", safe_exc(exc))
                outcome = False
        if outcome:
            self._cmd_of[req.request_id] = cmd_id
            return
        self.counters.refused += 1
        if self._media_closed:
            reason, refusal = "media closed", MediaRefusal.CLOSED
        else:
            reason, refusal = "refused by the media worker", refusal_of(outcome)
        res = MediaResult(req.request_id, MediaKind(req.kind), req.channel_idx, req.event_id, MediaState.SKIPPED,
                          req.rel_path, detail={"reason": reason, REFUSED_KEY: refusal.value})
        self._out.append((cmd_id, res.to_json(), True))

    def _finish_media(self) -> None:
        if self._media_closed:
            return
        self._media_closed = True
        try:
            self.media.close()  # every queued request in video-clock mode; clips end
        except Exception as exc:  # pragma: no cover
            log.error("closing the media worker failed: %s", safe_exc(exc))
        self._forward()

    def _forward(self) -> None:
        for r in self.media.poll_results():
            cmd_id = self._cmd_of.get(r.request_id)
            if cmd_id is None:
                continue
            final = r.state in FINAL_STATES
            if final:
                del self._cmd_of[r.request_id]
            payload = r.to_json()
            if len(payload) > MAX_PAYLOAD_BYTES:  # never seen (a result is about 0.5 KB); keep the contract
                if not final:
                    continue
                payload = MediaResult(r.request_id, r.kind, r.channel_idx, r.event_id, MediaState.FAILED, r.rel_path,
                                      error="result too large", detail={"reason": "result too large"}).to_json()
            self._out.append((cmd_id, payload, final))

    def _send(self) -> None:
        producer = self.producer
        while self._out and producer is not None:
            cmd_id, payload, final = self._out[0]
            if producer.send_command_result(cmd_id, payload, final):
                self.counters.results_sent += 1
                self._out.popleft()
            elif producer.command_open(cmd_id):
                return  # the producer's result queue is full: try again later
            else:  # its connection ended: the consumer has failed the command already
                self.counters.results_dropped += 1
                self._out.popleft()

    def _flush(self, deadline: float) -> None:
        self._forward()
        self._send()
        while self._out and time.monotonic() < deadline:
            time.sleep(0.02)
            self._send()
