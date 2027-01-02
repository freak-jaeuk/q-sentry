"""Channel counters (analysis 7.1 프레임 누락, MUST-08 AC1/AC3/AC5).

KPI-01 counters per channel c:

* E (``packets``): video access units the source delivered to us. For RTSP this is what
  arrived; frames lost in the network before the demuxer are not visible here. Packets before
  the first keyframe of a connection are never decoded (``pre_keyframe_packets``).
* D (``frames_decoded``): frames the decoder produced. "No loss" requires
  D = E - ``pre_keyframe_packets``.
* S (``samples``): frames the 200 ms PTS grid selected.
* P (``in_deadline``): samples whose result was recorded within the deadline (200 ms) after
  receipt. "No loss" requires P = S. Every other sample ends in exactly one of ``late``
  (processed after 200 ms), ``dropped_age`` (older than 300 ms, not inferred),
  ``dropped_no_slot`` (no transport slot), ``dropped_rate`` (not analysed at a reduced analysis
  rate, MUST-08 AC3, or beyond 1.5 times ``sample_fps`` while the pictures of a camera are handed
  on faster than usual), ``infer_errors``, ``resize_errors`` or ``dropped_transport``
  (lost between an ingest worker and the inference process, multi-process mode only).
* ``late_b_frames``: those of ``late`` that would have been in time without the time that the
  B-frames cost (``SampleMeta.reorder_ns``). A stream with B-frames sends some pictures
  after others that are shown later, and the decoder has to wait for them. ``dropped_age`` does not
  count that time either: such a sample is analysed, and is ``late``.

Writers: each counter has a single writer thread, either the channel's ingest thread or the
inference emit thread, so plain integer updates under the GIL are sufficient. ``last_error`` is
written by both threads, ``last_degrade_ns`` by both and by the status thread (while a result or
event writer is stalled), always by plain assignment (never read-modify-write). Inference-side
fields (``INFER_COUNTERS``, ``last_emit_ns``, ``emit_watch_ns``) are never part of an ingest
report, so ``apply_ingest`` never overwrites them. Readers take snapshots; ``snapshot`` changes
no counter (it only notes ``emit_watch_ns`` and caches the distribution summaries).

Distributions (latency, frame age, ingest lag, tracker, rule engine and incident layer cost): an
in-place ring per distribution (``Window``) of at most ``WINDOW_VALUES`` values; n, p50, p95,
p99 and max cover the values recorded within ``WINDOW_S`` seconds of the newest one. ``snapshot``
computes them (once per status write); ``CounterRegistry.prometheus_text`` reuses a summary
younger than ``REUSE_S`` instead of computing it again.

Multi-process mode (``pipeline.ingest_workers`` > 0): the ingest-owned fields live in the worker
process. The worker sends ``ingest_report()`` in its REPORT; the inference process copies it into
its own counters with ``apply_ingest`` (the supervisor thread is then the single writer of those
fields there), adding the totals of earlier processes of a restarted worker. In the other
direction the inference process sends ``in_deadline``, ``late``, ``dropped_age``, ``infer_errors``
and ``late_b_frames`` back (``FEEDBACK_FIELDS``), which the worker's analysis-rate control reads.

Analysis state (MUST-08 AC1, '정상 / 저하 / 분석 중단 / 일시정지'), each judged over a 10 s window:

* ``stopped``: the stream is not streaming, or no sample arrived for 10 s; or the channel streams
  with fresh samples but nothing was emitted for 10 s (the emit thread or inference is stuck).
  That gap runs from the later of the last emit (``last_emit_ns``) and the moment this state was
  first seen streaming with fresh samples (``emit_watch_ns``), so neither the start of a channel
  nor the first seconds after a reconnect read as stopped;
* ``paused``: the channel's rules are paused (MUST-04 AC7: PTZ moving, preset left, tamper, an
  operator); detection and tracking go on, no rule fires;
* ``degraded``: within the last 10 s a sample missed (late, unless ``late_b_frames``, dropped for age or
  for lack of a slot), inference or the rule engine failed, decoding failed or concealed corruption, the
  decoder self-test failed, the ingest lag exceeded the frame-age limit, or a result or event
  writer stalled; or the analysis rate is lowered;
* ``normal`` otherwise.
"""

from __future__ import annotations

import math
import threading
import time
from array import array
from dataclasses import dataclass, field

import numpy as np

_COUNTERS = (
    "packets", "frames_decoded", "samples", "in_deadline", "late", "dropped_age", "dropped_no_slot",
    "dropped_rate", "decode_errors", "corrupt_frames", "corrupt_packets", "read_errors", "connects",
    "connect_failures", "reconnects", "crashes", "discontinuities", "skipped_grid_points", "no_pts",
    "no_pts_leading", "pre_keyframe_packets", "infer_errors", "resize_errors", "ring_overflow_evictions",
    "ring_forced_evictions", "ring_timeline_resets", "dropped_transport", "seq_gaps", "rules_errors",
    "late_b_frames",
)
# Counters written by the inference process (emit thread); all others by the channel's ingest thread.
INFER_COUNTERS = ("in_deadline", "late", "dropped_age", "infer_errors", "seq_gaps", "rules_errors",
                  "late_b_frames")
INGEST_COUNTERS = tuple(name for name in _COUNTERS if name not in INFER_COUNTERS)
# Ingest-owned state a worker reports besides its counters (multi-process mode).
INGEST_STATE = ("status", "last_error", "probe", "decoder_selftest", "skip_nonref", "base_fps", "analysis_fps",
                "ring_keyframe_in_window", "last_sample_ns", "last_degrade_ns", "ring_seconds")
# Inference-side outcomes the analysis-rate control of a worker's channel needs (FEEDBACK).
FEEDBACK_FIELDS = ("in_deadline", "late", "dropped_age", "infer_errors", "late_b_frames")

ANALYSIS_STATES = ("normal", "degraded", "stopped", "paused")
_STATE_WINDOW_NS = 10_000_000_000

# Distribution windows: the values of the last WINDOW_S seconds, at most WINDOW_VALUES of them
# (60 s at up to 34 values per second; 32 KiB per distribution, allocated with the counters).
WINDOW_S = 60.0
WINDOW_VALUES = 2048
_WINDOW_NS = int(WINDOW_S * 1e9)
# prometheus_text() reuses distribution summaries up to this old (the status write's).
REUSE_S = 5.0
_QUANTILES = (("p50", 0.50), ("p95", 0.95), ("p99", 0.99))
# Decimals of analysis_fps in status.json and Prometheus; the supervisor checks a worker report's value
# as rounded here (the evaluation reads it from status.json).
ANALYSIS_FPS_DIGITS = 3


class Window:
    """Recent values of one distribution: an in-place ring of at most ``WINDOW_VALUES`` values
    with their ``time.monotonic_ns()`` (O(1) per value). ``values()`` returns those recorded
    within ``WINDOW_S`` of the newest. One writer thread; a reader copies, so a value written
    during a read may be missed or seen with its slot's previous time.

    The storage (2 x 16 KiB) is allocated here, on the thread that makes the counters (the
    Pipeline or the ingest worker, before any channel thread starts); ``append`` never allocates.
    Allocated at the first value instead, it came from each channel's ingest thread at its first
    packet and stayed in the malloc arena the stream open had just used. In a start-up of many
    channels at once their first decode and resize then slept about twice as often on the
    process's memory-map lock (page faults, heap growth), with the same CPU time: at 24 channels
    the first samples were 10-30 ms older and two to three times as many missed the deadline."""

    __slots__ = ("_v", "_t", "_next", "_n")

    def __init__(self) -> None:
        self._t = array("q", bytes(8 * WINDOW_VALUES))
        self._v = array("d", bytes(8 * WINDOW_VALUES))
        self._next = 0
        self._n = 0

    def append(self, value: float, now_ns: int | None = None) -> None:
        i = self._next
        self._t[i] = time.monotonic_ns() if now_ns is None else now_ns
        self._v[i] = value
        self._next = i + 1 if i + 1 < WINDOW_VALUES else 0
        if self._n < WINDOW_VALUES:
            self._n += 1

    def __len__(self) -> int:
        """Values held (at most ``WINDOW_VALUES``, also older than the window)."""
        return self._n

    def values(self) -> np.ndarray:
        """The values recorded within ``WINDOW_S`` of the newest one (a copy, ring order)."""
        n = self._n
        if not n:
            return np.empty(0)
        newest = self._t[self._next - 1]  # index -1 is the last slot when the ring just wrapped
        t = np.frombuffer(self._t, np.int64, n)
        v = np.frombuffer(self._v, np.float64, n)
        return v[t >= newest - _WINDOW_NS]


def _is_flag(value) -> bool:
    return isinstance(value, bool)


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite(value, name: str) -> float:
    """``float(value)``, which must be finite (ValueError otherwise)."""
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} is not a finite number")
    return out


def _percentiles(window: Window, digits: int = 2) -> dict:
    """n, p50, p95, p99 (linear interpolation, as numpy's default) and max of a window."""
    s = np.sort(window.values())
    n = int(s.size)
    if not n:
        return {"n": 0}
    out: dict = {"n": n}
    for name, q in _QUANTILES:
        pos = q * (n - 1)
        lo = int(pos)
        hi = lo + 1 if lo + 1 < n else lo
        out[name] = round(float(s[lo] + (s[hi] - s[lo]) * (pos - lo)), digits)
    out["max"] = round(float(s[-1]), digits)
    return out


@dataclass(slots=True)
class ChannelCounters:
    channel_id: str
    packets: int = 0
    frames_decoded: int = 0
    samples: int = 0
    in_deadline: int = 0
    late: int = 0
    dropped_age: int = 0
    dropped_no_slot: int = 0
    dropped_rate: int = 0
    decode_errors: int = 0
    corrupt_frames: int = 0
    corrupt_packets: int = 0
    read_errors: int = 0
    connects: int = 0
    connect_failures: int = 0
    reconnects: int = 0
    crashes: int = 0
    discontinuities: int = 0
    skipped_grid_points: int = 0
    no_pts: int = 0
    no_pts_leading: int = 0
    pre_keyframe_packets: int = 0
    infer_errors: int = 0
    resize_errors: int = 0
    ring_overflow_evictions: int = 0
    ring_forced_evictions: int = 0
    ring_timeline_resets: int = 0
    dropped_transport: int = 0  # published by an ingest worker but lost on the way (multi-process)
    seq_gaps: int = 0  # sequence numbers that never reached inference (resize errors, transport losses)
    ring_keyframe_in_window: bool | None = None
    ring_seconds: float | None = None  # packet ring length in use (raised for media pre-roll)
    status: str = "starting"
    last_error: str | None = None
    probe: dict | None = None
    decoder_selftest: dict | None = None
    skip_nonref: bool = False
    base_fps: float = 5.0
    analysis_fps: float = 5.0
    rules_errors: int = 0  # rule engine failures on this channel's samples (emit thread)
    late_b_frames: int = 0  # those of `late` that only the B-frames made late (emit thread)
    last_degrade_ns: int = 0  # time.monotonic_ns() of the latest degradation event
    last_sample_ns: int = 0  # time.monotonic_ns() of the latest grid sample
    remote_degrade_ns: int = 0  # multi-process mode: the ingest worker's last_degrade_ns
    last_emit_ns: int = 0  # time.monotonic_ns() of the latest emitted result (emit thread)
    # time.monotonic_ns() when analysis_state() last saw the channel turn streaming with fresh
    # samples, 0 while it is not (written by the thread evaluating analysis_state)
    emit_watch_ns: int = 0
    ingest_lag_ms: float = 0.0
    ingest_lag_remote: dict | None = None  # multi-process mode: the worker's ingest-lag summary
    latencies_ms: Window = field(default_factory=Window)
    ages_ms: Window = field(default_factory=Window)
    ingest_lags_ms: Window = field(default_factory=Window)
    track_ms: Window = field(default_factory=Window)  # tracker CPU per update
    rules_ms: Window = field(default_factory=Window)  # rule engine CPU per sample
    events_ms: Window = field(default_factory=Window)  # incident layer CPU per sample
    rules_paused: bool = False  # the channel's rules are paused (as of the last sample; emit thread)
    _dists: tuple | None = field(default=None, repr=False, compare=False)  # (computed at ns, summaries)

    def record_latency(self, ms: float) -> None:
        self.latencies_ms.append(ms)

    def record_age(self, ms: float) -> None:
        self.ages_ms.append(ms)

    def record_ingest_lag(self, ms: float) -> None:
        self.ingest_lag_ms = ms
        self.ingest_lags_ms.append(ms)

    def record_track(self, ms: float) -> None:
        self.track_ms.append(ms)

    def record_rules(self, ms: float) -> None:
        self.rules_ms.append(ms)

    def record_events(self, ms: float) -> None:
        self.events_ms.append(ms)

    def analysis_state(self, now_ns: int | None = None) -> str:
        now = time.monotonic_ns() if now_ns is None else now_ns
        if self.status != "streaming" or now - self.last_sample_ns > _STATE_WINDOW_NS:
            self.emit_watch_ns = 0
            return "stopped"
        watch = self.emit_watch_ns
        if not watch:  # just turned streaming with fresh samples: the emit gap starts now
            self.emit_watch_ns = watch = now
        if now - max(self.last_emit_ns, watch) > _STATE_WINDOW_NS:
            return "stopped"  # samples arrive, but no result came out for 10 s
        if self.rules_paused:
            return "paused"
        degraded_ns = max(self.last_degrade_ns, self.remote_degrade_ns)
        if (degraded_ns and now - degraded_ns < _STATE_WINDOW_NS) or self.analysis_fps < self.base_fps - 1e-9:
            return "degraded"
        return "normal"

    def distributions(self, max_age_s: float = 0.0) -> dict:
        """Summaries (n, p50, p95, p99, max) of latency_ms, age_ms, track_ms, the ingest lag
        (current, p95, n) and, on a channel with rules, rules_ms and events_ms. A summary computed
        within the last ``max_age_s`` is returned again (0 = always compute)."""
        now = time.monotonic_ns()
        cached = self._dists
        if cached is not None and now - cached[0] <= max_age_s * 1e9:
            return cached[1]
        out = {"latency_ms": _percentiles(self.latencies_ms),
               "age_ms": _percentiles(self.ages_ms),  # frame age at inference start (MUST-08 AC3)
               "ingest_lag_ms": self.ingest_lag_remote if self.ingest_lag_remote is not None
               else self._ingest_lag_summary(),
               "track_ms": _percentiles(self.track_ms, 3)}  # tracker CPU per analysed sample
        if self.rules_ms or self.events_ms:  # channels with rules
            out["rules_ms"] = _percentiles(self.rules_ms, 3)  # rule engine CPU per sample
            out["events_ms"] = _percentiles(self.events_ms, 3)  # incident layer CPU per sample
        self._dists = (now, out)
        return out

    # ------------------------------------------------------------------ multi-process mode
    def _ingest_lag_summary(self) -> dict:
        lag = _percentiles(self.ingest_lags_ms)
        return {"current": round(self.ingest_lag_ms, 2), "p95": lag.get("p95"), "n": lag["n"]}

    def ingest_report(self) -> dict:
        """Ingest-owned counters and state, as an ingest worker reports them (JSON-ready)."""
        data = {name: getattr(self, name) for name in INGEST_COUNTERS + INGEST_STATE}
        data["ingest_lag_ms"] = self._ingest_lag_summary()
        return data

    def apply_ingest(self, report: dict, base: dict | None = None) -> None:
        """Take the ingest-owned fields of a worker report (inference process, supervisor thread).

        ``base`` holds counter totals of earlier processes of the same worker: a restarted worker
        counts from zero, the channel's counters must not. ``last_error`` is left to the caller
        (it has two writers here and is only assigned when the worker's value changes).

        Every new value is converted and checked before any is assigned: a counter must convert
        to an int, and the float fields (``base_fps``, ``analysis_fps``, ``ring_seconds`` unless
        null, the ingest lag's ``current``) must be finite. A value that fails raises (TypeError,
        ValueError, OverflowError) and leaves the channel as it was, so a rejected report can
        never leave it half applied (for example ``finished`` without its counters)."""
        base = base or {}
        new: dict = {name: int(report.get(name) or 0) + int(base.get(name, 0)) for name in INGEST_COUNTERS}
        for name in ("status", "probe", "decoder_selftest", "ring_keyframe_in_window", "ring_seconds"):
            if name in report:
                new[name] = report[name]
        if new.get("ring_seconds") is not None:
            new["ring_seconds"] = _finite(new["ring_seconds"], "ring_seconds")
        new["skip_nonref"] = bool(report.get("skip_nonref", self.skip_nonref))
        new["base_fps"] = _finite(report.get("base_fps", self.base_fps), "base_fps")
        new["analysis_fps"] = _finite(report.get("analysis_fps", self.analysis_fps), "analysis_fps")
        new["last_sample_ns"] = int(report.get("last_sample_ns") or 0)
        new["remote_degrade_ns"] = int(report.get("last_degrade_ns") or 0)
        lag = report.get("ingest_lag_ms")
        if isinstance(lag, dict):
            new["ingest_lag_remote"] = lag
            new["ingest_lag_ms"] = _finite(lag.get("current") or 0.0, "ingest_lag_ms.current")
        for name, value in new.items():
            setattr(self, name, value)

    def feedback(self) -> list[int]:
        """Inference-side outcomes for the worker's analysis-rate control (``FEEDBACK_FIELDS``)."""
        return [getattr(self, name) for name in FEEDBACK_FIELDS]

    def apply_feedback(self, values) -> None:
        """Worker side: take the outcomes the inference process counted (feedback thread only)."""
        for name, value in zip(FEEDBACK_FIELDS, values):
            setattr(self, name, int(value))

    def snapshot(self) -> dict:
        now = time.monotonic_ns()
        data = {name: getattr(self, name) for name in _COUNTERS}
        data["channel_id"] = self.channel_id
        data["status"] = self.status
        data["analysis_state"] = self.analysis_state(now)
        data["last_emit_age_s"] = round((now - self.last_emit_ns) / 1e9, 3) if self.last_emit_ns else None
        data["analysis_fps"] = round(self.analysis_fps, ANALYSIS_FPS_DIGITS)
        data["last_error"] = self.last_error
        data["probe"] = self.probe
        data["decoder_selftest"] = self.decoder_selftest
        data["skip_nonref"] = self.skip_nonref
        data["ring_keyframe_in_window"] = self.ring_keyframe_in_window
        data["ring_seconds"] = self.ring_seconds
        data.update(self.distributions())  # computed here, once per status write
        data["kpi01"] = {
            # skip_nonref drops non-reference frames on purpose: D = E cannot be judged (None).
            "decode_complete": None if self.skip_nonref
            else self.frames_decoded == self.packets - self.pre_keyframe_packets,
            "samples_complete": self.in_deadline == self.samples and self.no_pts == 0,
        }
        return data


class CounterRegistry:
    def __init__(self) -> None:
        self._channels: dict[str, ChannelCounters] = {}
        self._lock = threading.Lock()
        self.server: dict = {}

    def channel(self, channel_id: str) -> ChannelCounters:
        with self._lock:
            c = self._channels.get(channel_id)
            if c is None:
                c = ChannelCounters(channel_id)
                self._channels[channel_id] = c
            return c

    def channels(self) -> list[ChannelCounters]:
        with self._lock:
            return list(self._channels.values())

    def snapshot(self) -> dict:
        return {"channels": [c.snapshot() for c in self.channels()], "server": dict(self.server)}

    def prometheus_text(self, server: dict | None = None) -> str:
        """Prometheus text of every channel and of the server gauges (``server``, by default the
        ones the last status write stored in ``self.server``). Counters, states and the decoder
        self-test are read now; the distribution quantiles reuse a summary up to ``REUSE_S`` old
        (the status write's) instead of computing it again."""
        channels = self.channels()
        dists = [(c, c.distributions(REUSE_S)) for c in channels]
        lines: list[str] = []
        for name in _COUNTERS:
            metric = f"qsentry_channel_{name}_total"
            lines.append(f"# TYPE {metric} counter")
            for c in channels:
                lines.append(f'{metric}{{channel="{c.channel_id}"}} {getattr(c, name)}')
        lines.append("# TYPE qsentry_channel_up gauge")
        for c in channels:
            lines.append(f'qsentry_channel_up{{channel="{c.channel_id}"}} {1 if c.status == "streaming" else 0}')
        lines.append("# TYPE qsentry_channel_analysis_state gauge")
        for c in channels:
            current = c.analysis_state()
            for state in ANALYSIS_STATES:
                value = 1 if current == state else 0
                lines.append(f'qsentry_channel_analysis_state{{channel="{c.channel_id}",state="{state}"}} {value}')
        lines.append("# TYPE qsentry_channel_analysis_fps gauge")
        for c in channels:
            fps = round(c.analysis_fps, ANALYSIS_FPS_DIGITS)
            lines.append(f'qsentry_channel_analysis_fps{{channel="{c.channel_id}"}} {fps}')
        for key, metric in (("latency_ms", "qsentry_channel_latency_ms"), ("age_ms", "qsentry_channel_frame_age_ms"),
                            ("track_ms", "qsentry_channel_track_ms"), ("rules_ms", "qsentry_channel_rules_ms"),
                            ("events_ms", "qsentry_channel_events_ms")):
            if not any(key in d for _, d in dists):
                continue
            lines.append(f"# TYPE {metric} gauge")
            for c, d in dists:
                for q, _ in _QUANTILES:
                    if q in d.get(key, ()):
                        lines.append(f'{metric}{{channel="{c.channel_id}",quantile="{q}"}} {d[key][q]}')
        lines.append("# TYPE qsentry_channel_ingest_lag_ms gauge")
        for c in channels:
            lines.append(f'qsentry_channel_ingest_lag_ms{{channel="{c.channel_id}"}} {round(c.ingest_lag_ms, 2)}')
        # Decoder delay from the self-test (MUST-08 AC5), for the channels that have one; passed
        # is 1 or 0 once the self-test window is complete.
        selftests = [(c, c.decoder_selftest) for c in channels if isinstance(c.decoder_selftest, dict)]
        for key, metric, valid in (("max_delay_frames", "qsentry_channel_decoder_delay_frames", _is_count),
                                   ("reorder_depth", "qsentry_channel_decoder_reorder_depth", _is_count),
                                   ("passed", "qsentry_channel_decoder_selftest_passed", _is_flag)):
            rows = [(c, st[key]) for c, st in selftests if valid(st.get(key))]
            if rows:
                lines.append(f"# TYPE {metric} gauge")
                lines.extend(f'{metric}{{channel="{c.channel_id}"}} {int(v)}' for c, v in rows)
        for key, value in sorted((self.server if server is None else server).items()):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                lines.append(f"# TYPE qsentry_server_{key} gauge")
                lines.append(f"qsentry_server_{key} {value}")
        return "\n".join(lines) + "\n"
