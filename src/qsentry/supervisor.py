"""Ingest worker processes of the multi-process layout (analysis 6.1, 6.2 프로세스 구조).

With ``pipeline.ingest_workers`` = N > 0 this process (qs-infer) runs the OpenVINO engine, the
trackers and the sinks on a ``ShmConsumer``. The enabled channels are split into N contiguous
groups; each group runs in an ingest worker process (``qsentry.ingest.worker``, qs-ingest@N) on
its own ``ShmProducer``. :class:`IngestWorkers` starts the workers, watches them and merges what
they report:

* Start: ``python -m qsentry.ingest.worker`` with the spec on stdin (URLs may hold passwords),
  in a session of its own (a terminal's Ctrl+C reaches only this process, which then stops the
  workers in order), with this process's CPU affinity, ``OPENBLAS_NUM_THREADS=1`` and no GPU.
* Reports: every worker reports every 0.5 s. The ingest-owned counters are copied into this
  process's ``ChannelCounters`` (``apply_ingest``) plus the totals of the worker's earlier
  processes, so a channel's counters never go back after a restart. When reports stop for 5 s
  while the process runs (or a connected process has sent none for 5 s), its channels show the
  status ``worker_stale``; the next report clears it. A report is decoded and its shape checked
  before anything of it is applied (``_checked_report``: a JSON object without NaN, Infinity,
  numbers beyond the float range or integers outside the signed 64-bit range, ``pid`` an int,
  ``channels`` an object of objects under decimal channel indexes, each channel's ``status`` one
  that a channel can have and its ``analysis_fps`` a number that status.json carries as > 0 and at most
  ``EVAL_STATUS_MAX_ANALYSIS_FPS``, the bound of ``qsentry eval --status``, ``next_seq`` an object
  of ints, ``rss_mb`` a number, ``media`` an object, nested at most ``_MAX_REPORT_DEPTH`` deep). A
  report that fails, or whose values cannot be applied (a malformed counter, a float field that
  is not finite), is rejected: it is never tried again, the consumer quarantines the connection
  and counts ``bad_reports`` (``ShmConsumer.reject_report``), a WARNING names the worker (at most
  once a minute), and the last good report stays the worker's report. A channel's entry is
  applied in full or not at all (``apply_ingest`` checks every value before it assigns any);
  channels applied before a failing one keep their new values (no rollback). ``poll()`` never
  raises because of a report (P2D-13).
* Channel ownership: the channel split goes to the consumer (``set_channel_owners``) before any
  worker starts, so a worker can only publish for its own channels. The built-in layout runs
  every process as one user: the spec asks the workers for 0600 segments and lock files
  (``SHM_MODE``).
* Feedback (live mode): once per second each worker gets its channels' inference-side outcomes,
  which its analysis-rate control needs (MUST-08 AC3); in several FEEDBACK records when one
  would exceed ``MAX_REPORT_BYTES`` (very many channels per worker).
* Restart (live mode; minimal supervision): a worker with a never-ending channel (a camera or a
  looping file) that exits while the pipeline runs is started again after 1, 2, 4 ... 30 s (1 s
  again after a process that ran 60 s). Its channels show ``worker_lost`` meanwhile. The new
  process continues every channel's sequence numbers after the last one the consumer received,
  so per-channel result order holds; frames the dead process had queued are discarded by the
  consumer and count as sequence gaps (``seq_gaps``) and in ``dropped_transport``. The samples
  it published after its last report are added to S, each in its bucket (``_finalize``: drop
  records in ``dropped_no_slot``, numbers that never reached the engine in
  ``dropped_transport``), so the S sum still holds. A
  worker whose channels are all finite files is not restarted (its files would start over), and
  in video-clock mode no worker is (a run must be reproducible): their unfinished channels end
  ``failed``.
* Stop: SIGTERM to every worker while the engine still runs, so they drain through it (as long
  as frames keep coming back, and at most ``STOP_DRAIN_S`` after the signal, which the spec
  passes on); SIGKILL after ``timeout_s`` (``STOP_TIMEOUT_S``) for a worker still running then
  (the drain alone never takes that long: something else holds it, such as a hung thread).
  Frames the consumer still had queued when a worker left count in that channel's
  ``dropped_transport``. Workers also stop by themselves when this process is gone.
* Media (MUST-06): with ``media`` set, every worker runs a ``MediaWorker`` on its channels' rings
  and answers the inference process's media commands (``qsentry.media.remote``); its REPORT carries
  the media statistics. Such workers *linger* after their finite files ended (they wait for SIGTERM:
  alarms of their last samples still come), so ``channels_done`` (every channel ended) replaces
  ``finished`` as the end of a video-clock run.

Not thread-safe: ``poll`` runs on the pipeline's supervisor thread; ``stop`` and ``finalize`` run
after that thread has ended.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from .common.config import AppConfig, ChannelConfig
from .common.event_types import EVAL_STATUS_MAX_ANALYSIS_FPS
from .common.masking import mask_capped, mask_text, safe_exc
from .metrics.counters import ANALYSIS_FPS_DIGITS, INGEST_COUNTERS, ChannelCounters
from .transport.shm import MAX_REPORT_BYTES, MAX_SLOTS, ProducerInfo, ShmConsumer

log = logging.getLogger(__name__)

REPORT_INTERVAL_S = 0.5
FEEDBACK_INTERVAL_S = 1.0
STALE_AFTER_S = 5.0
BACKOFF_INITIAL_S = 1.0
BACKOFF_MAX_S = 30.0
HEALTHY_RUN_S = 60.0  # a process that ran this long resets the restart backoff
STOP_TIMEOUT_S = 20.0  # stop(): SIGKILL a worker still running this long after its SIGTERM
# A worker ends its shutdown drain at the latest this long after the SIGTERM (spec "stop_drain_s"),
# so its final report, BYE and exit come before the SIGKILL even while it drains a long backlog.
STOP_DRAIN_S = STOP_TIMEOUT_S - 5.0
_FINALIZE_WAIT_S = 2.0  # how long to wait for the consumer to see a dead worker's connection end
# Built-in layout (P2D-13): the socket, the segments and the lock files are for this user only.
SHM_MODE = 0o600
_MAX_REPORT_DEPTH = 32  # nesting of a report's JSON (a real one has 5 levels)
# Report integers: the signed 64-bit range (counters and ns timestamps fit; a larger one breaks float sums)
_MIN_REPORT_INT = -(1 << 63)
_MAX_REPORT_INT = (1 << 63) - 1
_REJECT_LOG_S = 60.0  # a rejected report's warning: at most once a minute per worker
# A channel's statuses: the ingest thread's (ingest/channel.py), the counters' initial one and this
# module's own (worker_stale, worker_lost). A report with any other is rejected.
_CHANNEL_STATUSES = frozenset(("starting", "streaming", "reconnecting", "finished", "failed", "stopped",
                               "worker_stale", "worker_lost"))
_SRC_DIR = str(Path(__file__).resolve().parents[1])  # the directory holding the qsentry package
_CLK_TCK = os.sysconf("SC_CLK_TCK")


def _add(counts: dict[str, int], name: str, n: int) -> None:
    if n:
        counts[name] = counts.get(name, 0) + n


def _feedback_payloads(entries: dict[str, list[int]]) -> list[bytes]:
    """A worker's FEEDBACK (channel -> outcome counters) as JSON payloads of at most
    ``MAX_REPORT_BYTES`` each, in channel order. One payload as long as it fits (some 40 bytes
    per channel with large counters, so more than a thousand channels); a worker with more gets
    several, each with whole channels: it applies every payload's channels on their own
    (``qsentry.ingest.worker``). ``ShmConsumer.send_feedback`` refuses a larger payload."""
    payloads: list[bytes] = []
    items: list[str] = []
    size = 2  # the braces
    for key, values in entries.items():
        item = json.dumps({key: values}, separators=(",", ":"))[1:-1]  # '"<idx>":[...]', ASCII
        if items and size + 1 + len(item) > MAX_REPORT_BYTES:
            payloads.append(("{" + ",".join(items) + "}").encode())
            items, size = [], 2
        size += len(item) + (1 if items else 0)
        items.append(item)
    if items or not payloads:
        payloads.append(("{" + ",".join(items) + "}").encode())
    return payloads


def _no_constant(name: str) -> float:
    raise ValueError(f"{name} is not a number")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):  # 1e400 and the like: beyond the float range
        raise ValueError(f"{text[:20]} is beyond the float range")
    return value


def _int64(text: str) -> int:
    value = int(text)
    if not _MIN_REPORT_INT <= value <= _MAX_REPORT_INT:  # status.json and Prometheus sum and print it as a float
        raise ValueError(f"integer {text[:20]}... is beyond 64 bits")
    return value


def _shown(value: object) -> str:
    """A report value (or a channel key) as a rejection reason shows it: a string masked and cut
    to 24 characters before it is quoted (quoting escapes a backslash or a control character, so a
    registered password holding one might no longer match the mask); a number, a boolean or None as
    written (masked, cut to 24 characters); anything else (a list, an object) by its type name only."""
    if isinstance(value, str):
        return repr(mask_capped(value, 24))
    if value is None or isinstance(value, (bool, int, float)):
        return mask_capped(repr(value), 24)
    return type(value).__name__


def _check_channel_values(key: str, ch: dict) -> None:
    """A channel's ``status`` and ``analysis_fps``, when the report carries them, must be values
    that status.json can carry for the evaluation (decision P2D-08): a status a channel has, and a
    number (not a boolean) whose value as status.json writes it is > 0 and at most
    ``EVAL_STATUS_MAX_ANALYSIS_FPS``, the bound ``qsentry eval --status`` reads with."""
    if "status" in ch:
        status = ch["status"]
        if not (isinstance(status, str) and status in _CHANNEL_STATUSES):
            raise ValueError(f"channel {key}: status {_shown(status)} is no channel status")
    if "analysis_fps" in ch:
        fps = ch["analysis_fps"]
        if (isinstance(fps, bool) or not isinstance(fps, (int, float))
                or not 0 < round(fps, ANALYSIS_FPS_DIGITS) <= EVAL_STATUS_MAX_ANALYSIS_FPS):
            raise ValueError(f"channel {key}: analysis_fps {_shown(fps)} is not a rate > 0 and at most "
                             f"{EVAL_STATUS_MAX_ANALYSIS_FPS:g}")


def _checked_report(payload: bytes) -> dict:
    """A worker's REPORT decoded, with its top-level shape checked before anything is applied.
    NaN, Infinity, -Infinity, numbers beyond the float range and integers outside the signed
    64-bit range are refused while decoding (status.json and Prometheus would carry them on, or
    fail on them). A channel status or analysis_fps that status.json cannot carry for the
    evaluation is refused too (``_check_channel_values``). Raises (ValueError, RecursionError, ...)
    for anything else."""
    rep = json.loads(payload, parse_constant=_no_constant, parse_float=_finite_float, parse_int=_int64)
    if not isinstance(rep, dict):
        raise ValueError(f"not a JSON object but {type(rep).__name__}")
    if type(rep.get("pid")) is not int:
        raise ValueError("pid is not an integer")
    if "channels" in rep:
        channels = rep["channels"]
        if not isinstance(channels, dict):
            raise ValueError("channels is not an object")
        for key, ch in channels.items():
            if not (key.isascii() and key.isdecimal()):
                raise ValueError(f"channel key {_shown(key)} is not a channel index")  # masked, then quoted
            if not isinstance(ch, dict):
                raise ValueError(f"channel {key} is not an object")
            _check_channel_values(key, ch)
    if "next_seq" in rep:
        next_seq = rep["next_seq"]
        if not isinstance(next_seq, dict) or any(type(v) is not int for v in next_seq.values()):
            raise ValueError("next_seq is not an object of integers")
    rss = rep.get("rss_mb")
    if rss is not None and (isinstance(rss, bool) or not isinstance(rss, (int, float))):
        raise ValueError("rss_mb is not a number")
    if rep.get("media") is not None and not isinstance(rep["media"], dict):
        raise ValueError("media is not an object")
    stack = [(rep, 1)]  # status.json and Prometheus serialise parts of it again: no deep nesting
    while stack:
        obj, depth = stack.pop()
        if depth > _MAX_REPORT_DEPTH:
            raise ValueError(f"nested more than {_MAX_REPORT_DEPTH} levels deep")
        if isinstance(obj, dict):
            stack.extend((v, depth + 1) for v in obj.values() if isinstance(v, (dict, list)))
        elif isinstance(obj, list):
            stack.extend((v, depth + 1) for v in obj if isinstance(v, (dict, list)))
    return rep


def _proc_cpu_s(pid: int) -> float | None:
    """CPU seconds (user + system, all threads) of a running or not yet reaped process."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            data = fh.read()
        fields = data[data.rindex(b")") + 2:].split()
        return (int(fields[11]) + int(fields[12])) / _CLK_TCK
    except (OSError, ValueError, IndexError):
        return None


class _Worker:
    def __init__(self, worker_id: int, channels: list[tuple[int, ChannelConfig]], n_slots: int,
                 live: bool) -> None:
        self.worker_id = worker_id
        self.channels = channels
        self.n_slots = n_slots
        self.never_ending = any(ch.is_camera(live) or ch.loop for _, ch in channels)
        self.proc: subprocess.Popen | None = None
        self.pid: int | None = None
        self.state = "new"  # starting | running | exited | restarting | finished | failed | stopped
        self.starts = 0
        self.restarts = 0
        self.exit_codes: list[int] = []
        self.started_s = 0.0
        self.exited_s = 0.0
        self.restart_at_s = 0.0
        self.backoff_s = BACKOFF_INITIAL_S
        self.seq_next = {idx: 0 for idx, _ in channels}
        self.base: dict[int, dict[str, int]] = {idx: {} for idx, _ in channels}  # earlier processes' totals
        self.report: dict | None = None  # latest report of the current process
        self.last_report: dict | None = None  # latest report of any process (for status)
        self.report_ns = 0  # ProducerInfo.report_ns of that report
        self.report_at_s = 0.0
        self.worker_errors: dict[int, str | None] = {idx: None for idx, _ in channels}
        self.cpu_done_s = 0.0  # CPU of earlier processes
        self.cpu_now_s = 0.0  # CPU of the current process (/proc)
        self.bad_reports = 0  # reports rejected (any process of this worker)
        self.reject_log_s = float("-inf")  # when the last rejection was logged


class IngestWorkers:
    def __init__(self, cfg: AppConfig, channels: list[ChannelConfig], counters: list[ChannelCounters],
                 consumer: ShmConsumer, *, socket_path: Path, run_dir: Path, instance_id: str,
                 frame_hw: tuple[int, int], resize: str, interpolation: str,
                 last_received_seq: Callable[[int], int] | None = None, media: dict | None = None,
                 media_root: str = "", media_ring_min_s: float = 0.0) -> None:
        self.cfg = cfg
        self.media = media  # MediaConfig as a dict for the worker spec (None: media off)
        self.media_root = str(media_root)
        self.media_ring_min_s = float(media_ring_min_s)
        # Highest sequence number the inference engine received for a channel (-1: none yet).
        self._last_received = last_received_seq or (lambda idx: -1)
        self.counters = counters
        self.consumer = consumer
        self.socket_path = Path(socket_path)
        self.run_dir = Path(run_dir)
        self.instance_id = instance_id
        self.frame_hw = frame_hw
        self.resize = resize
        self.interpolation = interpolation
        self.live = cfg.pipeline.mode == "live"
        self.stopping = False
        self._feedback_at_s = 0.0
        n = min(cfg.pipeline.ingest_workers, len(channels))
        self.workers: list[_Worker] = []
        for w in range(n):
            lo, hi = w * len(channels) // n, (w + 1) * len(channels) // n
            group = [(i, channels[i]) for i in range(lo, hi)]
            slots = min(MAX_SLOTS, cfg.pipeline.transport_slots or max(16, 4 * len(group)))
            self.workers.append(_Worker(w, group, slots, self.live))
        self._by_channel = {idx: w for w in self.workers for idx, _ in w.channels}
        # Before any worker runs: a connection may publish only for its worker's channels (P2D-13).
        consumer.set_channel_owners({idx: w.worker_id for idx, w in self._by_channel.items()})

    # ------------------------------------------------------------------ processes
    def start(self) -> None:
        for w in self.workers:
            self._spawn(w)

    def _spec(self, w: _Worker) -> dict:
        p = self.cfg.pipeline
        return {
            "worker_id": w.worker_id, "instance_id": self.instance_id, "socket": str(self.socket_path),
            "run_dir": str(self.run_dir), "n_slots": w.n_slots, "frame_hw": list(self.frame_hw),
            "resize": self.resize, "interpolation": self.interpolation, "mode": p.mode, "sample_fps": p.sample_fps,
            "frame_age_drop_ms": p.frame_age_drop_ms, "overload_step_down": p.overload_step_down,
            "rtsp": dataclasses.asdict(self.cfg.rtsp), "report_interval_s": REPORT_INTERVAL_S,
            "log_level": logging.getLevelName(logging.getLogger().getEffectiveLevel()), "parent_pid": os.getpid(),
            "channels": [{"idx": idx, "seq_start": w.seq_next[idx], "config": dataclasses.asdict(ch)}
                         for idx, ch in w.channels],
            "media": self.media, "media_root": self.media_root, "media_ring_min_s": self.media_ring_min_s,
            "linger": self.media is not None, "stop_drain_s": STOP_DRAIN_S, "shm_mode": SHM_MODE,
        }

    def _spawn(self, w: _Worker) -> None:
        env = dict(os.environ)
        env.update({"CUDA_VISIBLE_DEVICES": "", "NUMPY_MADVISE_HUGEPAGE": "0", "OPENBLAS_NUM_THREADS": "1"})
        env["PYTHONPATH"] = os.pathsep.join([_SRC_DIR] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
        spec = json.dumps(self._spec(w)).encode()
        try:
            proc = subprocess.Popen([sys.executable, "-m", "qsentry.ingest.worker"], stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, env=env, close_fds=True, start_new_session=True)
        except OSError as exc:
            log.error("ingest worker %d could not be started: %s", w.worker_id, exc)
            self._after_exit(w, -1, time.monotonic(), spawned=False)
            return
        try:
            proc.stdin.write(spec)
            proc.stdin.close()
        except OSError:
            pass  # it died at once; poll() sees the exit
        w.proc, w.pid = proc, proc.pid
        w.starts += 1
        w.started_s = time.monotonic()
        w.state = "starting"
        w.report, w.report_ns, w.report_at_s = None, 0, 0.0
        w.cpu_now_s = 0.0
        log.info("ingest worker %d started (pid %d, start #%d): %s", w.worker_id, proc.pid, w.starts,
                 ", ".join(ch.id for _, ch in w.channels))

    # ------------------------------------------------------------------ supervision
    def poll(self) -> None:
        """Apply new reports, notice exits, restart when due, send feedback (supervisor thread)."""
        now = time.monotonic()
        infos = {info.worker_id: info for info in self.consumer.producers()}
        for w in self.workers:
            info = infos.get(w.worker_id)
            if w.proc is not None:
                cpu = _proc_cpu_s(w.proc.pid)  # before poll() reaps it: a zombie still has its totals
                if cpu is not None:
                    w.cpu_now_s = cpu
                code = w.proc.poll()
                self._apply_report(w, info, now)
                if code is not None:
                    self._on_exit(w, code, now)
                elif self._stale(w, info, now):
                    for idx, _ in w.channels:
                        self.counters[idx].status = "worker_stale"
            if w.state == "exited":
                self._finalize(w, info, now)
            if w.state == "restarting" and now >= w.restart_at_s and not self.stopping:
                w.restarts += 1
                self._spawn(w)
        if self.live and not self.stopping and now - self._feedback_at_s >= FEEDBACK_INTERVAL_S:
            self._feedback_at_s = now
            self._send_feedback()

    @staticmethod
    def _stale(w: _Worker, info: ProducerInfo | None, now: float) -> bool:
        """No report for ``STALE_AFTER_S``: since the last one, or, for a process that never
        reported, since it connected (its process runs)."""
        if w.state == "running":
            return now - w.report_at_s > STALE_AFTER_S
        connected = (w.state == "starting" and info is not None and info.pid == w.pid and info.state == "active"
                     and info.connected_ns > 0)
        return connected and now - info.connected_ns / 1e9 > STALE_AFTER_S

    def _apply_report(self, w: _Worker, info: ProducerInfo | None, now: float) -> None:
        """Apply the newest report of the worker's current process (once). Never raises: a report
        that cannot be decoded, checked or applied is rejected (``_reject_report``)."""
        if info is None or info.report is None or info.report_ns == w.report_ns or w.pid is None:
            return
        try:
            rep = _checked_report(info.report)
            if rep["pid"] != w.pid:
                return  # from an earlier process of this worker
            for key, ch in (rep.get("channels") or {}).items():
                idx = int(key)
                if idx not in w.base:
                    continue
                c = self.counters[idx]
                c.apply_ingest(ch, w.base[idx])
                error = ch.get("last_error")
                if error != w.worker_errors[idx]:  # last_error has two writers: assign changes only
                    w.worker_errors[idx] = error
                    if error is not None:
                        c.last_error = error
        except Exception as exc:  # RecursionError, MemoryError, a malformed value: P2D-13
            self._reject_report(w, info, now, exc)
            return
        # Only a report applied in full becomes the worker's report (status, next_seq, _finalize).
        w.report_ns, w.report, w.report_at_s = info.report_ns, rep, now
        w.last_report = rep
        if w.state == "starting":
            w.state = "running"

    def _reject_report(self, w: _Worker, info: ProducerInfo, now: float, exc: BaseException) -> None:
        """A report that cannot be used: never tried again, the connection quarantined and counted
        by the consumer, a warning at most once a minute per worker. Channels already applied keep
        their values; the last good report stays the worker's report."""
        w.report_ns = info.report_ns
        w.bad_reports += 1
        reason = safe_exc(exc)[:300]
        quarantined = self.consumer.reject_report(info.conn_id, reason)
        if now - w.reject_log_s >= _REJECT_LOG_S:
            w.reject_log_s = now
            log.warning("ingest worker %d sent a report that cannot be used (%d so far): %s; %s", w.worker_id,
                        w.bad_reports, mask_text(reason),
                        "its connection is quarantined" if quarantined else "ignored")

    def _on_exit(self, w: _Worker, code: int, now: float) -> None:
        w.exit_codes.append(code)
        w.proc = None
        w.exited_s = now
        w.state = "exited"
        expected = self.stopping or (code == 0 and not w.never_ending)
        (log.info if expected else log.warning)("ingest worker %d (pid %s) exited with code %d", w.worker_id, w.pid,
                                                code)

    def _finalize(self, w: _Worker, info: ProducerInfo | None, now: float) -> None:
        """After an exit: once the consumer has read the end of that process's connection (its last
        records and REPORT included), fold its counters into the base and decide what comes next."""
        mine = info is not None and info.pid == w.pid
        if mine and info.state == "active" and now - w.exited_s < _FINALIZE_WAIT_S:
            return  # the consumer has not polled the end of the connection yet
        self._apply_report(w, info, now)
        rep = w.report or {}
        # What the consumer read of each channel, fixed once it saw the connection end (None while
        # it has not: the engine stopped polling).
        seqs = info.seqs if mine else None
        for idx, _ in w.channels:
            base = w.base[idx]
            published_to = info.last_seq.get(idx, -1) + 1 if mine else 0  # seqs the consumer saw: < this
            reported_to = max(w.seq_next[idx], int((rep.get("next_seq") or {}).get(str(idx), 0)))
            notes = seqs.get(idx) if seqs is not None else None
            ch = (rep.get("channels") or {}).get(str(idx))
            if ch is not None:
                for name in INGEST_COUNTERS:
                    base[name] = base.get(name, 0) + int(ch.get(name) or 0)
            if notes is not None:
                # Reported frames the consumer discarded unread when the connection ended (the drain
                # gave up, or the process died): in S, and no outcome reached the engine.
                _add(base, "dropped_transport", notes.discarded_before(reported_to))
            if not rep.get("final") and published_to > reported_to:
                # Killed between two reports: the samples it published after its last report are in
                # no reported S. Count them, each in its bucket: drop records (the engine leaves
                # dropped_no_slot to the worker) and numbers that never reached the engine (never
                # read: resize errors, losses on the worker's side; or discarded unread) as lost in
                # transport, so S still adds up (one report interval of E and D stays unknown).
                _add(base, "samples", published_to - reported_to)
                split = notes.unreported(reported_to) if notes is not None else None
                if split is not None:
                    drops, lost = split
                    _add(base, "dropped_no_slot", drops)
                    _add(base, "dropped_transport", lost)
                else:  # no notes: everything above what the engine received counts as lost
                    received_to = max(reported_to, min(published_to, self._last_received(idx) + 1))
                    _add(base, "dropped_transport", published_to - received_to)
            w.seq_next[idx] = max(reported_to, published_to)
            c = self.counters[idx]
            for name in INGEST_COUNTERS:  # the totals so far, until the next process reports
                setattr(c, name, base.get(name, 0))
        w.cpu_done_s += w.cpu_now_s
        w.cpu_now_s = 0.0
        w.report, w.pid = None, None
        self._after_exit(w, w.exit_codes[-1] if w.exit_codes else -1, now, finished=bool(rep.get("finished")))

    def _after_exit(self, w: _Worker, code: int, now: float, spawned: bool = True, finished: bool = False) -> None:
        if self.stopping:
            w.state = "stopped"
            return
        if self.live and w.never_ending:
            if spawned and now - w.started_s >= HEALTHY_RUN_S:
                w.backoff_s = BACKOFF_INITIAL_S
            w.restart_at_s = now + w.backoff_s
            log.warning("ingest worker %d: restart in %.1f s", w.worker_id, w.backoff_s)
            w.backoff_s = min(w.backoff_s * 2, BACKOFF_MAX_S)
            w.state = "restarting"
            for idx, _ in w.channels:
                self.counters[idx].status = "worker_lost"
            return
        w.state = "finished" if code == 0 and finished else "failed"
        if w.state == "failed":
            for idx, _ in w.channels:
                c = self.counters[idx]
                if c.status not in ("finished", "failed"):
                    c.status = "failed"
                    c.last_error = f"ingest worker {w.worker_id} exited with code {code}"

    def _send_feedback(self) -> None:
        for w in self.workers:
            if w.state != "running":
                continue
            entries = {str(idx): self.counters[idx].feedback() for idx, _ in w.channels}
            for payload in _feedback_payloads(entries):
                self.consumer.send_feedback(w.worker_id, payload)

    # ------------------------------------------------------------------ queries
    def finished(self) -> bool:
        """True when no worker runs or will be restarted (all finished, failed or stopped)."""
        return all(w.state in ("finished", "failed", "stopped") for w in self.workers)

    def channels_done(self) -> bool:
        """True when every worker has ended, or runs and reported that all its channels ended
        (lingering workers with media; supervisor thread data, read without a lock)."""
        return all(w.state in ("finished", "failed", "stopped")
                   or (w.state == "running" and bool((w.report or {}).get("finished"))) for w in self.workers)

    def worker_of(self, channel_idx: int) -> int | None:
        """Worker id that owns a channel while its process runs (media commands), else None."""
        w = self._by_channel.get(channel_idx)
        return w.worker_id if w is not None and w.state in ("starting", "running") else None

    def reported_next_seq(self) -> dict[int, int]:
        """Per channel: the next sequence number its worker reported (final once channels_done)."""
        out: dict[int, int] = {}
        for w in self.workers:
            rep = (w.report or w.last_report or {}).get("next_seq") or {}
            for idx, _ in w.channels:
                out[idx] = max(w.seq_next[idx], int(rep.get(str(idx), 0)))
        return out

    def media_status(self) -> list[dict]:
        """Latest media statistics each worker reported (media on)."""
        return [{"worker": w.worker_id, **((w.last_report or {}).get("media") or {})} for w in self.workers]

    def alive_pids(self) -> list[int]:
        return [w.proc.pid for w in self.workers if w.proc is not None and w.proc.poll() is None]

    def cpu_s(self) -> float:
        return sum(w.cpu_done_s + w.cpu_now_s for w in self.workers)

    def status(self) -> list[dict]:
        now = time.monotonic()
        out = []
        for w in self.workers:
            rep = w.last_report or {}
            out.append({
                "worker": w.worker_id, "pid": w.pid if w.pid is not None else rep.get("pid"), "state": w.state,
                "starts": w.starts, "restarts": w.restarts,
                "exit_codes": w.exit_codes[-5:], "channels": [ch.id for _, ch in w.channels], "slots": w.n_slots,
                "generation": rep.get("generation"),
                "report_age_s": round(now - w.report_at_s, 2) if w.report_at_s else None,
                "cpu_s": round(w.cpu_done_s + w.cpu_now_s, 2), "rss_mb": rep.get("rss_mb"),
                "transport": rep.get("transport"),
            })
        return out

    # ------------------------------------------------------------------ shutdown
    def stop(self, timeout_s: float = STOP_TIMEOUT_S) -> None:
        """SIGTERM every worker (they drain through the still running engine, at most
        ``STOP_DRAIN_S``), wait, then SIGKILL the ones still running after ``timeout_s``."""
        self.stopping = True
        for w in self.workers:
            if w.proc is not None:
                try:
                    w.proc.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + timeout_s
        while any(w.proc is not None for w in self.workers) and time.monotonic() < deadline:
            self.poll()
            time.sleep(0.05)
        for w in self.workers:
            if w.proc is not None:
                log.error("ingest worker %d (pid %d) did not stop within %.0f s; killing it", w.worker_id,
                          w.proc.pid, timeout_s)
                w.proc.kill()
                try:
                    w.proc.wait(5.0)
                except subprocess.TimeoutExpired:  # pragma: no cover - unkillable (D state)
                    log.error("ingest worker %d (pid %d) could not be reaped", w.worker_id, w.proc.pid)
        self.poll()
        for w in self.workers:
            if w.state in ("new", "restarting"):  # waiting for a (re)start that will not come
                w.state = "stopped"

    def finalize(self) -> None:
        """After the engine stopped and the consumer saw every connection end: take the last reports."""
        now = time.monotonic()
        infos = {info.worker_id: info for info in self.consumer.producers()}
        for w in self.workers:
            if w.state == "exited":
                w.exited_s = min(w.exited_s, now - _FINALIZE_WAIT_S)  # do not wait any longer
                self._finalize(w, infos.get(w.worker_id), now)
