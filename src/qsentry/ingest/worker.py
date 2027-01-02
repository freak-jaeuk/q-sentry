"""Ingest worker process (analysis 6.1 qs-ingest@N): channel threads on one shared-memory producer.

The inference process starts one worker per group of channels (``pipeline.ingest_workers``)::

    python -m qsentry.ingest.worker        # JSON spec on stdin

The spec comes on stdin, never on the command line, because channel URLs may carry passwords.
The worker runs one ``ChannelRunner`` thread per channel, exactly as the single-process pipeline
does, on a ``ShmProducer`` instead of the in-process transport (its segment and lock file get the
spec's ``shm_mode``: 0600 in the built-in layout, the transport default when absent). Every
``report_interval_s`` it sends a REPORT with its channels' ingest-owned counters
(``ChannelCounters.ingest_report``), its process CPU time and its producer statistics; the
inference process merges them into status.json. In live mode the inference process sends
FEEDBACK with each channel's inference-side outcomes (``counters.FEEDBACK_FIELDS``: in deadline, late,
dropped for age, inference errors, late because of B-frames), which the channel's analysis-rate control
reads (MUST-08 AC3).

Life cycle:

* SIGTERM: stop the channels, wait until the consumer has released every frame in flight
  (reporting meanwhile; given up after 10 s without a release, and in any case ``stop_drain_s``
  of the spec, 15 s, after the signal), send a final report, close the producer (its segment is
  unlinked) and exit 0. The bound ends the drain safely before the inference process's SIGKILL
  (``IngestWorkers.stop``, 20 s), so a worker that drains a long backlog still says BYE and
  exits 0; the frames the consumer still had queued count in their channels'
  ``dropped_transport``. SIGINT is ignored: the inference process orders the shutdown.
* All channels are finite files and have finished (video-clock mode): the same shutdown, exit 0,
  except that the drain does not give up while the consumer is connected (every published frame
  must reach the engine, MUST-13 AC2, and the engine may work through other workers' frames for
  longer than 10 s first); a SIGTERM or the parent's end brings the 10 s limit back, counted
  from then, and a SIGTERM also the ``stop_drain_s`` bound. With ``linger`` in the spec (media
  on) the worker instead keeps serving media commands until SIGTERM, because alarms of its last
  samples still come from the inference process.
* The parent (inference) process is gone: the same shutdown.
* No consumer within ``connect_timeout_s``: exit 3. A bad spec: exit 2.

Media (MUST-06, analysis 6.1 qs-ingest; ``qsentry.media.remote``): with ``media`` in the spec the
worker runs a ``MediaWorker`` on its channels' packet rings; the inference process's media requests
arrive as shared-memory commands (``MediaCommandBridge``) and their results go back as command
results. At shutdown the bridge closes the media worker (unless the inference process already
asked it to) and sends the last results before the final report and BYE.

Sequence numbers continue at each channel's ``seq_start``, so a restarted worker never reuses a
number the inference process has already seen.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import sys
import threading
import time

log = logging.getLogger("qsentry.ingest.worker")

EXIT_OK, EXIT_ERROR, EXIT_BAD_SPEC, EXIT_NO_CONSUMER = 0, 1, 2, 3
_JOIN_S = 15.0
_DRAIN_S = 10.0  # the drain at shutdown gives up after this long without a release (unless it must wait)
# After a SIGTERM the drain ends at the latest this long after the signal (spec "stop_drain_s",
# set by the supervisor below its SIGKILL timeout): the final report, the BYE and the exit follow.
_STOP_DRAIN_S = 15.0


def _drain(producer, report, interval_s: float, wait_all=lambda: False, deadline=lambda: None) -> bool:
    """Wait until the consumer has released every frame in flight, sending a (non-final) report
    every ``interval_s`` meanwhile, so the supervisor never takes the worker for stale. A drain
    that makes progress is not cut short by the ``_DRAIN_S`` limit; it gives up after ``_DRAIN_S``
    without a release, except while ``wait_all()`` is true: a video-clock worker whose files ended
    must hand every frame to the engine (the consumer serves the workers' frames in arrival order,
    so this one's last frames may wait behind other workers' for longer than ``_DRAIN_S``). Once
    ``wait_all()`` turns false (SIGTERM, the parent gone), the ``_DRAIN_S`` limit counts from then.

    ``deadline()`` is a ``time.monotonic()`` value at which the drain ends whatever happens, or
    None (no bound): after a SIGTERM the worker must leave before the supervisor's SIGKILL, even
    while frames keep coming back. A lost connection ends the drain at once (the producer takes its
    slots back). True when nothing is in flight any more."""
    released = producer.stats.released
    last_release_s = progress_s = time.monotonic()  # progress_s: when the _DRAIN_S limit started
    noted = False
    while True:
        end = deadline()
        wait = interval_s if end is None else min(interval_s, max(0.0, end - time.monotonic()))
        if producer.drain(wait):
            return True
        now = time.monotonic()
        if end is not None and now >= end:
            return False
        if producer.stats.released != released:
            released, last_release_s, progress_s = producer.stats.released, now, now
        elif wait_all():
            progress_s = now
            if not noted and now - last_release_s >= _DRAIN_S:
                noted = True
                log.info("%d frame(s) in flight, no release for %.0f s: still waiting for the engine",
                         producer.in_flight(), _DRAIN_S)
        elif now - progress_s >= _DRAIN_S:
            return False
        report()


def _rss_mb() -> float | None:
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            return round(int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20, 1)
    except (OSError, ValueError, IndexError):
        return None


def run(spec: dict) -> int:
    from ..common.clock import LiveClock, VideoClock
    from ..common.config import ChannelConfig, RtspConfig
    from ..common.masking import register_url_secrets, safe_exc
    from ..common.types import ResizeMode
    from ..metrics.counters import CounterRegistry
    from ..transport.shm import MAX_REPORT_TOTAL_BYTES, SEGMENT_MODE, ShmProducer
    from .channel import ChannelRunner
    from .resize import Resizer

    media = bridge = None
    if spec.get("media"):
        from pathlib import Path

        from ..media.config import MediaConfig
        from ..media.remote import MediaCommandBridge
        from ..media.worker import MediaWorker

        media = MediaWorker(MediaConfig(**spec["media"]), Path(spec["media_root"]), live=spec["mode"] == "live")
        bridge = MediaCommandBridge(media)
    linger = bool(spec.get("linger")) and media is not None

    worker_id = int(spec["worker_id"])
    live = spec["mode"] == "live"
    parent_pid = int(spec.get("parent_pid") or os.getppid())
    h, w = (int(v) for v in spec["frame_hw"])
    channels = [(int(c["idx"]), ChannelConfig(**c["config"]), int(c.get("seq_start", 0))) for c in spec["channels"]]
    for _, ch, _ in channels:
        register_url_secrets(ch.url)
    rtsp = RtspConfig(**spec["rtsp"])
    interval = float(spec.get("report_interval_s", 0.5))  # also the report period of the shutdown drain
    stop_drain_s = float(spec.get("stop_drain_s", _STOP_DRAIN_S))

    stop = threading.Event()
    terminated_at: list[float] = []  # time.monotonic() of the first SIGTERM (``stop`` is also set when the worker
    # leaves by itself)
    leaving = False

    def on_sigterm(*_) -> None:
        nonlocal leaving
        if not terminated_at:
            terminated_at.append(time.monotonic())
        # Once only, and this thread never calls stop.wait(): inside either it holds the event's lock, and a signal
        # that comes then would wait for that lock for ever (as in cli._run_pipeline)
        if not leaving:
            leaving = True
            stop.set()

    def stopped_within(seconds: float) -> bool:
        end = time.monotonic() + seconds
        while not stop.is_set() and time.monotonic() < end:
            time.sleep(min(0.05, seconds))
        return stop.is_set()

    signal.signal(signal.SIGTERM, on_sigterm)

    registry = CounterRegistry()
    counters = {idx: registry.channel(ch.id) for idx, ch, _ in channels}

    def on_feedback(payload: bytes) -> None:
        # Inference-side outcomes of this worker's channels; the producer's connection thread is
        # their only writer here (the channel threads read them for the analysis-rate control).
        data = json.loads(payload)
        for key, values in data.items():
            c = counters.get(int(key))
            if c is not None:
                c.apply_feedback(values)

    # The segment's and the lock file's mode: 0600 in the built-in layout (P2D-13), else the default.
    producer = ShmProducer(spec["socket"], spec["instance_id"], worker_id, (h, w, 3), int(spec["n_slots"]),
                           lock_dir=spec["run_dir"], wait_for_slot_s=0.0, mode=int(spec.get("shm_mode", SEGMENT_MODE)),
                           on_feedback=on_feedback, on_command=bridge.on_command if bridge is not None else None)
    if bridge is not None:
        bridge.attach(producer)
    runners: list = []
    reported_big = False
    files_ended = False  # video-clock mode: the worker leaves because every channel's file ended

    def report(final: bool = False) -> None:
        nonlocal reported_big
        data = {
            "worker": worker_id, "pid": os.getpid(), "generation": producer.generation,
            "cpu_s": round(time.process_time(), 3), "rss_mb": _rss_mb(), "final": final,
            "finished": bool(runners) and all(r.finished.is_set() for r in runners),
            "transport": producer.stats.as_dict(),
            "next_seq": {str(r.idx): r.next_seq for r in runners},
            "channels": {str(idx): c.ingest_report() for idx, c in counters.items()},
        }
        if media is not None:
            data["media"] = {**media.stats(), "bridge": bridge.stats(), "open_commands": producer.open_commands()}
        payload = json.dumps(data, separators=(",", ":")).encode()
        if len(payload) > MAX_REPORT_TOTAL_BYTES:  # very many channels: leave out the bulky probe and self-test
            for ch in data["channels"].values():
                ch.pop("probe", None)
                ch.pop("decoder_selftest", None)
            payload = json.dumps(data, separators=(",", ":")).encode()
            if not reported_big:
                reported_big = True
                log.warning("report of %d channel(s) too large with probe and self-test details; sending it "
                            "without them", len(data["channels"]))
        # One record up to MAX_REPORT_BYTES, else compressed in parts; a report that is still too
        # large is logged and counted by the producer (reports_too_big), never dropped silently.
        producer.send_report(payload)

    def wait_all() -> bool:  # the shutdown drain must hand every frame to the engine (see _drain)
        return files_ended and not terminated_at and os.getppid() == parent_pid

    def stop_deadline() -> float | None:  # after a SIGTERM: leave before the supervisor's SIGKILL
        return terminated_at[0] + stop_drain_s if terminated_at else None

    code = EXIT_OK
    try:
        connect_deadline = time.monotonic() + float(spec.get("connect_timeout_s", 30.0))
        while not producer.wait_connected(0.2):
            if stop.is_set() or os.getppid() != parent_pid:
                return EXIT_OK
            if time.monotonic() >= connect_deadline:
                log.error("no consumer at %s: %s", spec["socket"], producer.last_error)
                return EXIT_NO_CONSUMER
        resize = ResizeMode(spec["resize"])
        live_clock = LiveClock() if live else None
        for idx, ch, seq_start in channels:
            runners.append(ChannelRunner(
                ch, idx, transport=producer, resizer=Resizer(w, h, resize, spec["interpolation"]),
                clock=live_clock or VideoClock(), counters=counters[idx], rtsp=rtsp,
                sample_period_s=1.0 / float(spec["sample_fps"]), stop_event=stop,
                frame_age_limit_ms=float(spec["frame_age_drop_ms"]),
                overload_step_down=bool(spec["overload_step_down"]), seq_start=seq_start,
                media=media, media_ring_min_s=float(spec.get("media_ring_min_s") or 0.0),
            ))
            if media is not None:
                media.register_channel(idx, ch.id, runners[-1].ring, runners[-1].stream_params.get)
        if media is not None:
            media.start()
            bridge.start()
        for r in runners:
            r.start()
        log.info("worker %d (pid %d, generation %d): %d channel(s) %s", worker_id, os.getpid(), producer.generation,
                 len(runners), ", ".join(f"{r.cfg.id}@{r.next_seq}" for r in runners))
        while not stopped_within(interval):
            report()
            if all(r.finished.is_set() for r in runners) and not linger:
                files_ended = not live
                break  # every channel was a finite file and has ended
            if os.getppid() != parent_pid:
                log.warning("worker %d: the inference process is gone; stopping", worker_id)
                break
    except Exception as exc:  # report it, then shut down cleanly so the segment is unlinked
        log.error("worker %d failed: %s", worker_id, safe_exc(exc))
        code = EXIT_ERROR
    finally:
        leaving = True  # from here on the handler leaves the event alone
        stop.set()
        deadline = time.monotonic() + _JOIN_S
        for r in runners:
            if r.is_alive():  # (not one that could not be started)
                r.join(timeout=max(0.1, deadline - time.monotonic()))
        if bridge is not None:
            try:  # the last media results travel before the final report and the BYE
                bridge.close()
            except Exception as exc:  # pragma: no cover
                log.error("worker %d: closing media failed: %s", worker_id, safe_exc(exc))
        try:
            if not _drain(producer, report, interval, wait_all, stop_deadline):
                end = stop_deadline()
                why = (f"{stop_drain_s:.0f} s after SIGTERM" if end is not None and time.monotonic() >= end
                       else f"no release for {_DRAIN_S:.0f} s")
                log.warning("worker %d: %d frame(s) still in flight at exit (%s); the ones still queued count as "
                            "lost in transport", worker_id, producer.in_flight(), why)
            report(final=True)  # after the drain; the consumer reads it before the BYE
        finally:
            producer.close()
    return code


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # this pipeline never uses a GPU
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        spec = json.loads(sys.stdin.read())
        level = str(spec.get("log_level", "INFO"))
    except (ValueError, OSError) as exc:
        print(f"ingest worker: bad spec on stdin: {exc}", file=sys.stderr)
        return EXIT_BAD_SPEC
    from ..common.logging_setup import setup_logging

    setup_logging(level, tag=f"ingest-w{spec.get('worker_id', '?')}")
    from ..common.masking import safe_exc

    try:
        return run(spec)
    except (KeyError, TypeError, ValueError) as exc:
        log.error("bad worker spec: %s", safe_exc(exc))
        return EXIT_BAD_SPEC
    except Exception as exc:  # e.g. the producer cannot start (/dev/shm full, lock held)
        log.error("worker could not start: %s", safe_exc(exc))
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
