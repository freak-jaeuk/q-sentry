"""Inference engine: transport -> age check -> OpenVINO -> per-channel reorder -> tracker -> rules
-> incident layer -> sinks.

Two threads:

* submit thread: receives frames from the transport (holding them back while the emit backlog is
  full, below), notes sequence gaps, waits for a free infer request, then checks the frame age
  (live mode only, MUST-08 AC3: age = inference start - t_recv, less ``reorder_ns``, which the
  B-frames of a stream cost), submits the frame and releases
  its slot immediately (inputs are copied into the request). Drop records from ingest (no slot)
  become ``dropped_no_slot`` results. A failure while handling one frame becomes an ``error``
  result for that sample; the thread keeps running. A sample whose channel index is outside the
  configured channels (a misconfigured ingest worker) is counted in ``bad_channel`` and dropped.
* emit thread: the only writer of results. It takes completed results and skip markers,
  restores per-channel order, runs the channel's tracker on ``ok`` results (MUST-03; results
  that are not ``ok`` and skipped numbers are no observation and never reach the tracker), then
  the channel's rule engine on every result (MUST-04; ``observed`` False for results that are not
  ``ok``) and hands its output to the incident layer (MUST-05, ``qsentry.events``), updates
  counters (P/late/dropped/errors, sequence gaps, age, latency, tracker, rule and incident cost
  distributions) and calls the sinks. At stop it emits what is still waiting in seq order.

Emit backlog (both modes): the submit thread hands a sample on (submits it, or makes its drop or
error record) only while fewer than ``emit_backlog_limit`` samples (max(8, 2 x infer requests))
are handed on and not yet emitted: in inference, in the result queue, or held by the emit thread.
Otherwise it holds samples back in arrival order, each keeping its transport slot. While it holds
back it takes every sample the transport has pending (``receive(0)`` until none) after each emit
progress or 10 ms wait, so the samples waiting for the emit thread are all in the engine, whatever
the input rate (this also keeps the transport's own loop running: shm accepts, reports, command
results). Every sample it takes counts in ``received``. A slow emit thread therefore fills the
transport slots instead of a queue.

* Video-clock mode: ingest waits for a slot, so it leads the emit thread by at most the transport
  slots plus ``emit_backlog_limit`` samples.
* Live mode: ingest drops new samples for lack of a slot while the held ones keep theirs, and the
  held samples age. A held sample past the age limit when it is handed on is age-dropped at once
  (no wait for a request). A record without observation made from a held sample (age drop, slot
  drop, error) is *shed*: the emit thread writes its results line and counters (``_shed``) but
  skips the rules and the incident layer. Those do nothing with an unobserved sample except move
  their clocks, schedules and pauses, which then happens at the channel's next sample that reaches
  them. So while the emit thread is behind, records cost it only their results line, and only held
  samples still young when handed on are inferred and emitted in full. A sample taken while the
  backlog has room (nothing held back) is handed on as before and its record goes through the
  rules. The backlog stays near ``emit_backlog_limit`` plus the input of the age limit and of
  ``emit_backlog_limit`` full emits (measured at 320 samples/s with a full emit of 5-25 ms: at most
  124-244 samples, where it grew without bound). It is unbounded only when the input outruns the
  shed path itself (a results line per sample) or the emit thread stops for good; it then grows
  in the held-back samples, which ``emit_backlog()`` counts.

Holding back stops at ``stop()``, and after the emit thread made no progress for ``_EMIT_STALL_S``
(a warning naming the channels whose results wait behind a missing one; it starts again once the
backlog is below the bound). ``emit_backlog()`` reports the samples the engine took from the
transport and has not emitted (held back, in inference, in the result queue, held for order) and
how long the first taken of them has been waiting: in live mode since its receive time
(``t_recv_ns`` + ``reorder_ns``, as for its age), in video-clock mode since it was taken.

Stop: ``stop()`` returns whether the emit thread ended. In video-clock mode it waits for the emit
thread as long as it emits results (one result may wait up to the media service's 120 s
video-clock wait) and gives up only after no progress for ``_EMIT_STALL_S``; live mode bounds the
join. Nothing is detached when it gives up: the emit thread keeps calling the sinks and the incident
layer, which count what comes after their close, and ``results_unemitted`` counts the samples the
engine took from the transport but did not emit (held-back ones included).

The emit time, and so latency and the P (in-deadline) judgement, is taken after tracking, the
rules and the incident layer: a result is complete when its tracks and its rule decisions are.
A late result that would have been in time without ``reorder_ns`` counts in ``late_b_frames`` too, and
is no sign of overload: it neither lowers the analysis rate nor makes the channel ``degraded``.

Rules get the channel clock's wall time for their schedules: the capture time in live mode, and in
video-clock mode the PTS (anchored at the channel's ``VideoClock`` origin), so that a rerun gives
the same schedule decisions. The source frame size comes from the sample's ``ResizeInfo``.

In video-clock mode there are no age drops and no deadline accounting, and ingest waits for a
slot instead of dropping: every sample is inferred, so results depend only on the input
(MUST-13 AC2).
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

from ..common.clock import Clock
from ..common.masking import safe_exc
from ..common.types import Detections, InferResult, ResultStatus, SampleMeta
from ..metrics.counters import ChannelCounters
from ..track import ChannelTracker, TrackerConfig
from ..events.processor import make_context
from ..transport.base import FrameTransport
from .reorder import ReorderBuffer
from .runtime import OpenVINODetector

log = logging.getLogger(__name__)


@dataclass(slots=True)
class _Skip:
    channel_idx: int
    start: int
    stop: int


_STOP = object()

# Smallest emit backlog bound (samples handed on by the submit thread and not yet emitted); the
# bound is max(this, 2 x infer requests), so a fast emit thread never keeps the requests from filling.
_EMIT_BACKLOG_MIN = 8
# No emitted result for this long counts as an emit-thread stall (video-clock stop, back-pressure):
# longer than one media request's video-clock wait (MediaWorker video_wait_s, 120 s;
# RemoteMediaService retries as long) plus a margin. A result whose alarms make several requests
# that each wait that long can still exceed it (a proposal value; see the design doc, 15장).
_EMIT_STALL_S = 150.0


class InferEngine:
    def __init__(
        self,
        transport: FrameTransport,
        detector: OpenVINODetector,
        clocks: list[Clock],
        counters: list[ChannelCounters],
        live: bool,
        frame_age_drop_ms: float = 300.0,
        deadline_ms: float = 200.0,
        sinks: list[Callable[[InferResult], None]] | None = None,
        tracker_config: TrackerConfig | None = None,
        rules: list | None = None,
        events=None,
        emit_backlog_limit: int | None = None,
    ) -> None:
        self.transport = transport
        self.detector = detector
        self.clocks = clocks
        self.counters = counters
        self.live = live
        self.age_limit_ns = int(frame_age_drop_ms * 1e6)
        self.deadline_ns = int(deadline_ms * 1e6)
        self.sinks = list(sinks or [])
        self._reorder: ReorderBuffer[InferResult] = ReorderBuffer()
        self._last_seq: dict[int, int] = {}
        self._stop_submit = threading.Event()
        self._submit_thread = threading.Thread(target=self._submit_loop, name="infer-submit", daemon=True)
        self._emit_thread = threading.Thread(target=self._emit_loop, name="infer-emit", daemon=True)
        self.emitted = 0
        self.submit_errors = 0
        self.sink_errors = 0
        self.bad_channel = 0
        self._sink_error_logged_ns = 0
        # One tracker per channel, used only by the emit thread (not thread-safe).
        self.trackers: list[ChannelTracker] | None = (
            [ChannelTracker(tracker_config) for _ in counters] if tracker_config is not None else None)
        # One rule engine per channel (``qsentry.rules.ChannelRules``, None for a channel without
        # rules) and the process's incident layer (``qsentry.events.EventProcessor``); emit thread.
        self.rules: list | None = rules if rules and any(r is not None for r in rules) else None
        self.events = events if self.rules is not None else None
        self.rules_errors = 0
        self._emitted_seq: dict[int, int] = {}
        # Emit backlog and accounting (module docstring). ``received``: samples of a configured
        # channel taken from the transport (each gives exactly one result, held-back ones
        # included); ``_handed``: those handed on (submitted or made into a record); both written
        # by the submit thread. ``_emit_done``: results whose emit finished (sinks called); the
        # emit thread. ``emit_shed``: records written by ``_shed`` (live mode, emit thread behind).
        self.received = 0
        self._handed = 0
        self._emit_done = 0
        self.emit_shed = 0
        if emit_backlog_limit is None:
            emit_backlog_limit = self.default_backlog_limit(detector)
        self.emit_backlog_limit = max(1, int(emit_backlog_limit))
        self._emit_room = threading.Event()  # set by the emit thread after each result
        from collections import deque

        # Samples received but held back (back-pressure), in arrival order; submit thread only.
        self._parked: deque = deque()
        self._backpressure_off = False  # set after an emit stall; cleared once below the bound
        self._stall_done, self._stall_since = 0, None  # emit progress while holding back
        # (channel index, seq) -> when the sample's wait began (``_take``: live, when the decoder gave it
        # out, channel clock; video-clock, time.monotonic_ns() at take), for every received sample not
        # emitted yet, in take order (so the first entry is the oldest taken; a repeated key keeps
        # its first time). Submit thread adds, emit thread removes.
        self._taken: dict[tuple[int, int], int] = {}
        self._taken_lock = threading.Lock()
        # The records to shed (live mode, made from held-back samples), by id(); the value keeps
        # the object alive, so an id is never reused while listed. The submit thread adds before it
        # queues the record, the emit thread removes when it writes it.
        self._to_shed: dict[int, InferResult] = {}
        self._emit_cpu_ns = 0  # the emit thread's CPU time, stamped by itself after each result
        self._cpu_marks: dict[str, tuple[int, int]] = {}  # caller -> (monotonic ns, emit CPU ns) of its last read
        self._stopped = False

    @staticmethod
    def default_backlog_limit(detector) -> int:
        """The emit backlog bound when none is given: max(``_EMIT_BACKLOG_MIN``, 2 x the detector's
        infer requests). Also what the video-clock ingest lead adds to the transport slots
        (``app.warn_video_ingest_lead``)."""
        try:
            jobs = max(1, int(getattr(detector, "jobs", 1)))
        except (TypeError, ValueError):
            jobs = 1
        return max(_EMIT_BACKLOG_MIN, 2 * jobs)

    def start(self) -> None:
        self._submit_thread.start()
        self._emit_thread.start()

    def stop(self, timeout_s: float = 30.0, *, stall_s: float | None = None) -> bool:
        """Drain: submit everything still queued, wait for inference, emit, then stop.

        Returns True when the emit thread ended. False: it is still running; the caller closes what
        it feeds anyway (they count what comes after their close) and ``results_unemitted`` counts
        the samples that were not emitted. Live mode: each join waits at most ``timeout_s``.
        Video-clock mode: the emit thread is waited for as long as it emits results and given up
        only after none was emitted for ``stall_s`` (default ``_EMIT_STALL_S``)."""
        self._stop_submit.set()
        self._emit_room.set()  # held-back samples are handed on now, whatever the backlog
        if self._submit_thread.is_alive():  # (neither thread is when ``start`` could not start it)
            self._submit_thread.join(timeout_s)
        try:
            self.detector.wait_all()
        except Exception as exc:  # the emit thread must still get _STOP
            log.error("waiting for inference at stop failed: %s", safe_exc(exc))
        finally:
            self.detector.results.put(_STOP)
        if self.live and self._emit_thread.is_alive():
            self._emit_thread.join(timeout_s)
        elif self._emit_thread.is_alive():
            self._join_emit(_EMIT_STALL_S if stall_s is None else float(stall_s))
        self._stopped = True
        return not self._emit_thread.is_alive()

    def _join_emit(self, stall_s: float) -> None:
        """Join the emit thread while it makes progress; give up after ``stall_s`` without any."""
        step = min(0.5, max(0.01, stall_s / 4))
        last, since = self._emit_done, time.monotonic()
        while True:
            self._emit_thread.join(step)
            if not self._emit_thread.is_alive():
                return
            done, now = self._emit_done, time.monotonic()
            if done != last:
                last, since = done, now
            elif now - since > stall_s:
                return

    # ------------------------------------------------------------------ emit backlog
    @property
    def emit_alive(self) -> bool:
        return self._emit_thread.is_alive()

    @property
    def submit_alive(self) -> bool:
        """True while the submit thread runs (``Pipeline.stop`` closes the detector only after it ended)."""
        return self._submit_thread.is_alive()

    @property
    def results_unemitted(self) -> int:
        """Samples the engine took from the transport and did not emit, once ``stop()`` returned (0
        before): with an emit thread that was given up (or a submit thread still stuck), what was
        not emitted yet, held-back samples included; 0 when everything came out."""
        return self.emit_backlog_depth() if self._stopped else 0

    def emit_backlog_depth(self) -> int:
        """Samples taken from the transport and not emitted yet: held back, in inference, in the
        result queue, or held by the emit thread (for order, or being emitted)."""
        return max(0, self.received - self._emit_done)

    def emit_backlog(self) -> tuple[int, float]:
        """(``emit_backlog_depth()``, how long in seconds the first taken of those samples has been
        waiting; 0.0 when there is none). Live mode: since the decoder gave it out (channel clock), so
        its wait in the transport queue counts; video-clock mode: since the submit thread
        took it from the transport (monotonic clock). Samples still in the transport queue are not
        in the depth (status ``queue_depth``)."""
        with self._taken_lock:
            oldest = next(iter(self._taken.items()), None)
        depth = self.emit_backlog_depth()
        if oldest is None:
            return depth, 0.0
        (ch, _seq), since = oldest
        now = self.clocks[ch].now_ns() if self.live else time.monotonic_ns()
        return depth, round(max(0.0, (now - since) / 1e9), 3)

    @property
    def emit_cpu_s(self) -> float:
        """CPU seconds of the emit thread (as of its latest result)."""
        return round(self._emit_cpu_ns / 1e9, 3)

    def emit_cpu_cores(self, caller: str = "status") -> float | None:
        """Cores the emit thread used since the same caller's previous call (None at its first call):
        status writes and Prometheus reads (``Pipeline.server_metrics``) keep separate marks, so they
        never shorten each other's interval."""
        now, cpu = time.monotonic_ns(), self._emit_cpu_ns
        mark = self._cpu_marks.get(caller)
        self._cpu_marks[caller] = (now, cpu)
        if mark is None or now <= mark[0]:
            return None
        return round((cpu - mark[1]) / (now - mark[0]), 3)

    def emit_status(self) -> dict:
        """The emit thread's entries of status.json's ``engine`` block (one consistent snapshot)."""
        depth, age = self.emit_backlog()
        return {"emit_queue_depth": depth, "emit_oldest_age_s": age, "emit_alive": self.emit_alive,
                "emit_cpu_s": self.emit_cpu_s, "emit_shed": self.emit_shed,
                "results_unemitted": depth if self._stopped else 0}

    def _emit_room_free(self) -> bool:
        """Back-pressure (module docstring): False while ``emit_backlog_limit`` samples are handed on
        and not emitted. True at stop, and after the emit thread made no progress for
        ``_EMIT_STALL_S`` (warned once; holding back starts again once the backlog is below the
        bound). Submit thread only."""
        done = self._emit_done
        if self._handed - done < self.emit_backlog_limit:
            self._backpressure_off = False
            self._stall_since = None
            return True
        if self._backpressure_off or self._stop_submit.is_set():
            return True
        now = time.monotonic()
        if self._stall_since is None or done != self._stall_done:
            self._stall_done, self._stall_since = done, now
        elif now - self._stall_since > _EMIT_STALL_S:
            self._backpressure_off = True
            # A result that never completes holds its channel's later results for order, and so
            # the bound, for every channel: name the channels with results waiting behind a gap.
            behind = {self.counters[ch].channel_id: n for ch in self._reorder.channels()
                      if 0 <= ch < len(self.counters) and (n := self._reorder.waiting(ch))}
            log.warning("emit thread made no progress for %.0f s with %d sample(s) waiting (held for order "
                        "behind a missing result: %s); samples are no longer held back until the backlog is "
                        "below %d again", now - self._stall_since, self.received - done, behind or "none",
                        self.emit_backlog_limit)
            return True
        return False

    # ------------------------------------------------------------------ submit side
    def _result(self, meta: SampleMeta, status: ResultStatus, t_ns: int, error: str | None = None) -> InferResult:
        d = self.detector
        return InferResult(meta=meta, status=status, detections=Detections.empty(), model_id=d.model_id,
                           model_sha256=d.model_sha256, precision=d.precision, t_infer_start_ns=t_ns,
                           t_infer_end_ns=t_ns, error=error, config_sha256=getattr(d, "config_sha256", ""))

    def _submit_loop(self) -> None:
        parked = self._parked
        while True:
            if parked:  # held back: hand on in arrival order once the emit backlog has room
                if self._emit_room_free():
                    self._submit_item(parked.popleft(), held=True)
                    continue
                self._emit_room.wait(0.01)  # set by the emit thread after each result
                self._emit_room.clear()
                self._take_pending()
                continue
            item = self.transport.receive(0.05)
            if item is None:
                if self._stop_submit.is_set():
                    return
                continue
            if not self._take(item):
                continue
            if self._emit_room_free():
                self._submit_item(item)
            else:
                parked.append(item)  # back-pressure: the sample keeps its transport slot meanwhile

    def _take_pending(self) -> None:
        """While holding back: take every sample the transport has pending (``receive(0)`` until it
        has none; this also runs the transport's own loop: shm accepts, reports, command results)
        and hold them all back. So the whole backlog waits in the held-back samples at any input
        rate, where the age shortcut and the shed rule apply and ``emit_backlog()`` counts it
        (taking one sample per wake left the rest in the transport queue, where every record still
        cost a full emit and no emit gauge saw it). Ends: taking a sample costs microseconds."""
        parked = self._parked
        while (item := self.transport.receive(0)) is not None:
            if self._take(item):
                parked.append(item)  # each keeps its transport slot (a drop record has none)

    def _take(self, item) -> bool:
        """A sample just taken from the transport: False (dropped, counted in ``bad_channel``) for a
        channel index outside the configured channels; otherwise count it in ``received`` and note
        when its wait began (it gives exactly one result from now on): live mode, ``t_recv_ns`` +
        ``reorder_ns`` on the channel clock (from there its age is judged, so the transport wait
        counts too); video-clock mode, when it was taken (``time.monotonic_ns()``; the PTS clock
        does not measure waiting)."""
        meta = item.meta
        ch = meta.channel_idx
        if not (isinstance(ch, int) and 0 <= ch < len(self.counters)):
            self.bad_channel += 1  # a misconfigured ingest worker: never index the channel tables
            if self.bad_channel == 1:
                log.error("sample with channel index %r outside 0..%d dropped (channel %s)", ch,
                          len(self.counters) - 1, meta.channel_id)
            if item.slot is not None:
                self.transport.release(item.slot)
            return False
        since = meta.t_recv_ns + meta.reorder_ns if self.live else time.monotonic_ns()
        with self._taken_lock:
            self._taken.setdefault((ch, meta.seq), since)
        self.received += 1
        return True

    def _queue_record(self, result: InferResult, shed: bool) -> None:
        """Queue a record made here (drop or error) for the emit thread; ``shed``: written by
        ``_shed`` (module docstring)."""
        if shed:
            self._to_shed[id(result)] = result  # before the put: the emit thread may take it at once
        self.detector.results.put(result)

    def _submit_item(self, item, held: bool = False) -> None:
        """Hand on one received sample: a skip marker for a sequence gap, then exactly one result (a
        drop record, an age drop, an error, or the inference started here). ``held``: the sample
        was held back; in live mode its record, if it gets one, is shed and, when it is already past
        the age limit, it is age-dropped without waiting for a request."""
        results = self.detector.results
        meta = item.meta
        ch = meta.channel_idx
        shed = held and self.live
        self._handed += 1  # every branch below hands exactly one result to the emit thread
        try:
            last = self._last_seq.get(ch, -1)
            if meta.seq > last + 1:
                results.put(_Skip(ch, last + 1, meta.seq))
            if meta.seq > last:
                self._last_seq[ch] = meta.seq
            if item.slot is None:  # ingest dropped this sample for lack of a slot (live mode)
                self._queue_record(self._result(meta, ResultStatus.DROPPED_NO_SLOT, self.clocks[ch].now_ns()), shed)
                return
            now = self.clocks[ch].now_ns()
            too_old = meta.t_recv_ns + meta.reorder_ns + self.age_limit_ns
            if not (shed and now > too_old):
                # Wait for a free request first: start_async then starts at once, so `now` is the
                # real inference start of the age rule (MUST-08 AC3) and of perf.age_ms. (A held
                # sample already past the limit would only be older at that start.)
                wait_idle = getattr(self.detector, "wait_idle", None)
                if wait_idle is not None:
                    wait_idle()
                now = self.clocks[ch].now_ns()
            if self.live and now > too_old:
                self._queue_record(self._result(meta, ResultStatus.DROPPED_AGE, now), shed)
                return
            self.detector.submit(item.array, meta, now)
        except Exception as exc:  # one bad frame or a runtime failure must not stop inference
            self.submit_errors += 1
            log.error("channel %s seq %d: inference submit failed: %s", meta.channel_id, meta.seq, safe_exc(exc))
            self._queue_record(self._result(meta, ResultStatus.ERROR, self.clocks[ch].now_ns(),
                                            error=safe_exc(exc)), shed)
        finally:
            if item.slot is not None:
                self.transport.release(item.slot)

    # ------------------------------------------------------------------ emit side
    def _emit_loop(self) -> None:
        results = self.detector.results
        while True:
            item = results.get()
            if item is _STOP:
                break
            try:
                if isinstance(item, _Skip):
                    self.counters[item.channel_idx].seq_gaps += item.stop - item.start
                    ready = self._reorder.skip_range(item.channel_idx, item.start, item.stop)
                else:
                    ready = self._reorder.push(item.meta.channel_idx, item.meta.seq, item)
            except Exception:  # pragma: no cover - keep emitting the other results
                log.exception("result emit failed")
                continue
            for result in ready:
                self._emit_held(result)
        # A result that never completed leaves a hole; emit everything behind it in seq order.
        for channel in self._reorder.channels():
            leftovers = self._reorder.drain(channel)
            if leftovers:
                log.warning("channel index %d: %d result(s) still waiting at shutdown; emitted out of the gap",
                            channel, len(leftovers))
            for result in leftovers:
                self._emit_held(result)

    def _emit_held(self, result: InferResult) -> None:
        """Emit one result the emit thread holds (``_shed`` for a shed record, else ``_emit``); then
        account for it and wake a waiting submit."""
        try:
            if self._to_shed and self._to_shed.pop(id(result), None) is result:
                self._shed(result)
            else:
                self._emit(result)
        except Exception:  # pragma: no cover - keep emitting the other results
            log.exception("result emit failed")
        finally:
            meta = result.meta
            with self._taken_lock:
                self._taken.pop((meta.channel_idx, meta.seq), None)
            self._emit_done += 1
            self._emit_cpu_ns = time.thread_time_ns()
            self._emit_room.set()

    def _shed(self, result: InferResult) -> None:
        """Live mode, emit thread behind: a record without observation (drop or error) made from a
        held-back sample. Its counters and results line are those ``_emit`` gives such a record
        (without the rule fields). The tracker (never run for such a record), the rules and the
        incident layer are skipped: for an unobserved sample they would only move their clocks,
        schedules and pauses, which then happens at the channel's next sample that reaches them
        (module docstring)."""
        meta = result.meta
        c = self.counters[meta.channel_idx]
        status = result.status
        result.t_emit_ns = self.clocks[meta.channel_idx].now_ns()
        if status is ResultStatus.DROPPED_AGE:
            c.dropped_age += 1
            c.last_degrade_ns = time.monotonic_ns()
        elif status is ResultStatus.ERROR:
            c.infer_errors += 1
            c.last_error = result.error
            c.last_degrade_ns = time.monotonic_ns()
        # DROPPED_NO_SLOT: counted by the ingest thread, the only writer of dropped_no_slot.
        self.emitted += 1
        c.last_emit_ns = time.monotonic_ns()  # liveness as in _emit: a shed record is an emitted result
        self.emit_shed += 1
        self._emitted_seq[meta.channel_idx] = meta.seq
        for sink in self.sinks:
            try:
                sink(result)
            except Exception as exc:  # as in _emit: a sink must not stop the pipeline
                self.sink_errors += 1
                now = time.monotonic_ns()
                if now - self._sink_error_logged_ns >= 60_000_000_000 or self.sink_errors == 1:
                    self._sink_error_logged_ns = now
                    log.error("result sink failed (%d so far): %s", self.sink_errors, safe_exc(exc))

    def _emit(self, result: InferResult) -> None:
        meta = result.meta
        c = self.counters[meta.channel_idx]
        status = result.status
        if self.trackers is not None and status is ResultStatus.OK:
            try:
                result.track = self.trackers[meta.channel_idx].update(result.detections, meta.pts_s, meta.pts)
                c.record_track(result.track.cpu_ms)
            except Exception as exc:  # pragma: no cover - a tracker bug must not stop the results
                log.error("channel %s seq %d: tracker update failed: %s", meta.channel_id, meta.seq, safe_exc(exc))
        if self.rules is not None:
            self._run_rules(result, c)
        result.t_emit_ns = self.clocks[meta.channel_idx].now_ns()
        if status is ResultStatus.DROPPED_AGE:
            c.dropped_age += 1
            c.last_degrade_ns = time.monotonic_ns()
        elif status is ResultStatus.DROPPED_NO_SLOT:
            pass  # counted by the ingest thread, the only writer of dropped_no_slot
        elif status is ResultStatus.ERROR:
            c.infer_errors += 1
            c.last_error = result.error
            c.last_degrade_ns = time.monotonic_ns()
        elif self.live:
            latency = result.t_emit_ns - meta.t_recv_ns
            c.record_latency(latency / 1e6)
            c.record_age((result.t_infer_start_ns - meta.t_recv_ns) / 1e6)
            if latency <= self.deadline_ns:
                c.in_deadline += 1
            else:
                c.late += 1
                if latency - meta.reorder_ns <= self.deadline_ns:
                    c.late_b_frames += 1  # only the B-frames made it late: nothing here is behind
                else:
                    c.last_degrade_ns = time.monotonic_ns()
        else:
            c.in_deadline += 1
        self.emitted += 1
        c.last_emit_ns = time.monotonic_ns()  # liveness: 10 s without an emit reads 'stopped'
        self._emitted_seq[meta.channel_idx] = meta.seq
        for sink in self.sinks:
            try:
                sink(result)
            except Exception as exc:  # a sink must not stop the pipeline; log at most once per minute
                self.sink_errors += 1
                now = time.monotonic_ns()
                if now - self._sink_error_logged_ns >= 60_000_000_000 or self.sink_errors == 1:
                    self._sink_error_logged_ns = now
                    log.error("result sink failed (%d so far): %s", self.sink_errors, safe_exc(exc))

    def _run_rules(self, result: InferResult, c: ChannelCounters) -> None:
        """The channel's rule engine on one result (every status), then the incident layer."""
        meta = result.meta
        rules = self.rules[meta.channel_idx]
        if rules is None:
            return
        ok = result.status is ResultStatus.OK
        clock = self.clocks[meta.channel_idx]
        # Schedules: capture time in live mode; PTS in video-clock mode (reproducible).
        t_ns = meta.t_capture_ns if self.live else int(round(meta.pts_s * 1e9))
        t0 = time.thread_time_ns()
        try:
            out = rules.update(seq=meta.seq, pts=meta.pts, t_s=meta.pts_s, wall_s=clock.wall_ns(t_ns) / 1e9,
                               src_w=meta.resize.src_w, src_h=meta.resize.src_h,
                               detections=result.detections if ok else None, tracks=result.track if ok else None,
                               observed=ok, t_capture_ns=meta.t_capture_ns, capture_source=meta.capture_source)
        except Exception as exc:  # a rule bug must not stop the results
            self.rules_errors += 1
            c.rules_errors += 1  # per channel, and 'degraded' for the state window (MUST-08 AC1)
            c.last_degrade_ns = time.monotonic_ns()
            if self.rules_errors == 1 or self.rules_errors % 1000 == 0:
                log.error("channel %s seq %d: rule engine failed (%d so far): %s", meta.channel_id, meta.seq,
                          self.rules_errors, safe_exc(exc))
            return
        t1 = time.thread_time_ns()
        result.rules = out
        result.rules_ms = (t1 - t0) / 1e6
        c.record_rules(result.rules_ms)
        c.rules_paused = out.paused
        if self.events is not None:
            self.events.process(out, make_context(result, clock))  # never raises
            c.record_events((time.thread_time_ns() - t1) / 1e6)

    def last_seq(self, channel_idx: int) -> int:
        """Highest sequence number received for a channel so far (-1 before the first)."""
        return self._last_seq.get(channel_idx, -1)

    def emitted_seq(self, channel_idx: int) -> int:
        """Sequence number of the channel's latest emitted result (-1 before the first)."""
        return self._emitted_seq.get(channel_idx, -1)

    def tracker_status(self, channel_idx: int) -> dict | None:
        """Tracker counters of one channel for status.json (None with tracking off)."""
        if self.trackers is None:
            return None
        t = self.trackers[channel_idx]
        return {"live_tracks": t.live_tracks, **t.stats.as_dict(), "dedup_suppressed": t.dedup_suppressed}

    def rules_status(self, channel_idx: int) -> dict | None:
        """Rule engine counters of one channel for status.json (None without rules)."""
        if self.rules is None or self.rules[channel_idx] is None:
            return None
        return self.rules[channel_idx].stats()
