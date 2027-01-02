"""Pipeline assembly: channel ingest + frame transport + inference engine (+ tracker) + sinks.

Two layouts, selected by ``pipeline.ingest_workers``:

* 0 (default): one process. One ``ChannelRunner`` thread per channel feeds an ``InProcTransport``.
* N > 0 (analysis 6.1, qs-ingest@N -> qs-infer): this process runs the inference engine, the
  trackers and the sinks on a ``ShmConsumer``; N ingest worker processes run the channel threads
  on ``ShmProducer`` slot rings (``supervisor.IngestWorkers`` starts, watches and restarts them
  and merges their counters into this process's ``ChannelCounters``).

Everything after the transport (engine, tracker, rules, incident layer, results, status) is the
same in both layouts, so a video-clock run gives the same per-channel results, candidates and
events either way (MUST-13 AC2).

Rules, incidents and media (MUST-04, MUST-05 AC2, MUST-06; design 14~17장): with rules configured,
the engine's emit thread runs one ``ChannelRules`` per channel right after the tracker (also for
samples that are not ``ok``) and the process's ``EventProcessor``, which writes candidates.jsonl
and events.jsonl next to the results and asks the media service for a snapshot and a clip on the
first alarm of an incident and, for a re-notification, only for new evidence (decision P2D-03). The
media service owns the packet rings: an in-process ``MediaWorker`` in the single-process layout; in
the multi-process layout a ``MediaWorker`` in each ingest worker, reached through
``RemoteMediaService`` (shared-memory commands). It runs when some rule's effective
incident settings (``events`` with its rule override) ask for a kind that ``media`` makes
(``AppConfig.media_kinds``); a kind that is not made is masked out of the settings the incident
layer gets, so it is never requested and both layouts write the same events. A
``RetentionSweeper`` runs on a thread of its own (at start and every ``media.sweep_interval_s``)
whenever the configuration has media settings, which ``parse_config`` always builds (the defaults
when there is no ``media`` section), so also with capture off and without rules: capture switches
never stop the destruction of expired media.

Stop order (``stop``): channels, then the engine drains (every sample emitted, so every alarm and
media request made), then the media service finishes its requests, then the incident layer ends
the open incidents and writes the media lines, then the files close and the final status.json is
written, and last the detector is closed (``OpenVINODetector.close`` releases its request queue
and compiled model, design 10장 30; ``describe()`` and so ``status()`` still work afterwards). It is
not closed while the engine's submit thread still runs (it may be inside a request call or about
to submit): one warning, and the detector stays until the process ends. A pipeline whose
construction fails after the detector was built closes it before the error propagates. In the
multi-process layout the media of the workers is closed through the command
channel before the workers get SIGTERM (in video-clock mode only after the engine emitted every
sample they published), so the media lines do not depend on process timing. In video-clock mode the
engine drain waits as long as the emit thread emits results (``InferEngine.stop``); if the emit
thread is still running when it returns (live: after its bounded join; video-clock: no result for
longer than the media service's wait), one warning is logged and the order goes on without
detaching anything: what the emit thread still produces is counted by the receivers after their
close (lines lost, after-stop calls), and status.json's ``results_unemitted`` counts the samples it
did not emit, so every received sample is a results line, a lost line or unemitted.

Output files and folders (P2D-10, P2D-13; design 8장): the output folder and the status folder are
checked while the pipeline is built, before any file is opened. First against the media root, by
the rule of the parsing check (``common.config.media_root_conflict``), as resolved here: a relative
``output.dir`` or ``output.status_path`` of a configuration parsed with a relative base folder is
resolved against the current folder, which may have changed since parsing; a conflict is a
``ConfigError`` before any folder is made. Then they are made 0750 when missing, refused
(``ConfigError``) unless they are folders of this user that others cannot write; a folder its group
can write gets one warning. The files the product writes (results, candidates, events, status) are
created 0640 and opened without following a link (``qsentry.common.safe_files``). In the built-in
multi-process layout the run folder is private (0700, checked like the long-path fallback:
``_private_run_dir``, right after the output folders, so a refused one is refused before any file
is opened or truncated; a refusal is a ``RunDirError``, also for an ancestor that is a file or a
dangling link) and the socket, the segments and the lock files are 0600. The run folder it chose is
checked against the media root first, by the same rule, as the environment may have changed since
parsing: a conflict is a ``RunDirError`` before the run folder, the media root or a segment is made
(the output and status folders, checked against the media root before they were made, exist by
then).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import tempfile  # noqa: F401  (AppConfig.run_folder calls tempfile.gettempdir(); tests patch it here)
import threading
import time
from pathlib import Path

from .common.clock import Clock, LiveClock, VideoClock
from .common.config import RUN_SOCKET_NAME, SUN_PATH_MAX, AppConfig, media_root_conflict
from .common.masking import safe_exc
from .infer.adapters import make_adapter
from .infer.engine import InferEngine
from .infer.manifest import load_manifest
from .infer.precision import isa_summary
from .infer.runtime import OpenVINODetector
from .ingest.channel import ChannelRunner
from .ingest.resize import Resizer
from .metrics.counters import CounterRegistry
from .sink.jsonl import JsonlSink
from .transport.inproc import InProcTransport

log = logging.getLogger(__name__)

_MB = 1024 * 1024
_SUPERVISE_INTERVAL_S = 0.2
_SOCKET_NAME = RUN_SOCKET_NAME
_SUN_PATH_MAX = SUN_PATH_MAX  # bytes of a Unix socket path (sun_path without the terminating NUL)
_FOLDER_ADVICE = "use a folder only the service user can write"
# Media pre-roll margin: how far behind the newest packet a request may be handled. Live: queue and
# inference latency (a busy media thread). Video-clock: when the emit thread makes a request, ingest
# is ahead of it by at most the transport slots plus the engine's emit backlog bound
# (InferEngine.emit_backlog_limit = max(8, 2 x infer requests) samples, held back at submit),
# i.e. that many sample intervals of media time on one channel; the margin must cover it
# (warn_video_ingest_lead). Both values are proposals. A clip's media line in events.jsonl shows a
# pre-roll shortfall as shortfall_s (with requested_start_t/requested_end_t), and whether its evicted
# part stays within one GOP as gop_s and preroll_within_gop (decision P2D-12); the media worker counts
# a margin too small (an evicted part) in preroll_shortfalls and a request from before the timeline's
# first keyframe (an alarm soon after the stream start) apart in preroll_shortfalls_stream_start.
# The live margin is also the incident layer's retry window for FULL refusals
# (qsentry.events.processor._RETRY_WINDOW_S, kept equal by a test).
_MEDIA_MARGIN_LIVE_S = 5.0
_MEDIA_MARGIN_VIDEO_S = 30.0
_DRAIN_WAIT_S = 60.0  # video-clock multi-process stop: wait for the engine to emit what was published


def _rss_mb() -> float | None:
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            return round(int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / _MB, 1)
    except (OSError, ValueError, IndexError):
        return None


def media_ring_min_s(cfg: AppConfig, live: bool) -> float:
    """Pre-roll the packet rings must hold for media requests (design 16장 링 길이). A request asks
    for its evidence sample (snapshot) and clip_pre_s before it (clip); a confirmed alarm is raised
    up to confirm_s after its evidence sample. So pre = max(events.clip_pre_s + events.confirm_s,
    the same sum for every rule override merged with events), plus the handling margin (live 5 s,
    video-clock 30 s); the channel runner adds the longest GOP. (media.pre_s, once a further term,
    was removed by decision P2D-14: a longer ring is channels[].ring_seconds.)"""
    ev = cfg.events
    pre = [ev.clip_pre_s + ev.confirm_s]
    for values in cfg.event_overrides.values():
        merged = ev.override(values)
        pre.append(merged.clip_pre_s + merged.confirm_s)
    return max(pre) + (_MEDIA_MARGIN_LIVE_S if live else _MEDIA_MARGIN_VIDEO_S)


def _lead_slots(cfg: AppConfig) -> int:
    """``pipeline.transport_slots``, or the in-process default: 4 per enabled channel, at least 16."""
    return cfg.pipeline.transport_slots or max(16, 4 * sum(1 for c in cfg.channels if c.enabled))


def video_ingest_lead_s(cfg: AppConfig, backlog: int = 0) -> float:
    """Video-clock mode: how far in media time ingest can run ahead of the emit thread, the transport
    slots plus the engine's emit backlog bound (``backlog`` samples, ``InferEngine.emit_backlog_limit``;
    the submit thread holds samples back beyond it) times the sample interval."""
    return (_lead_slots(cfg) + max(0, int(backlog))) / float(cfg.pipeline.sample_fps)


def warn_video_ingest_lead(cfg: AppConfig, live: bool, media_on: bool, backlog: int = 0) -> float | None:
    """Warn (and return the lead) when, in video-clock mode with media on, the ingest lead can exceed
    the video-clock media margin: requests may then find their pre-roll evicted (shortfall_s) or
    their snapshot target gone. ``backlog``: the engine's emit backlog bound in samples (the
    Pipeline passes ``InferEngine.default_backlog_limit`` of its detector). None when there is
    nothing to warn about."""
    if live or not media_on:
        return None
    lead = video_ingest_lead_s(cfg, backlog)
    if lead <= _MEDIA_MARGIN_VIDEO_S:
        return None
    log.warning("video-clock mode: ingest can run up to %.1f s ahead of the emit thread ((%d transport slots + %d "
                "samples of emit backlog) x %.3g s sample interval), more than the %.0f s media margin of the packet "
                "rings; clips may start late and snapshots fail. Lower pipeline.transport_slots or raise "
                "pipeline.sample_fps", lead, _lead_slots(cfg), max(0, int(backlog)),
                1.0 / float(cfg.pipeline.sample_fps), _MEDIA_MARGIN_VIDEO_S)
    return lead


# The run-folder refusal below is both a transport error and a configuration error (P2D-13): the
# class needs both bases when this module is imported, so they are imported here.
from .common.config import ConfigError as _ConfigError  # noqa: E402
from .transport.shm import ShmTransportError as _ShmTransportError  # noqa: E402


class RunDirError(_ShmTransportError, _ConfigError):
    """A run folder of the built-in multi-process layout that cannot be used (``_private_run_dir``).
    A ``ShmTransportError`` and a ``ConfigError``: ``qsentry run`` and ``bench`` print ``config
    error: ...`` and exit 2."""


def _private_run_dir(path: Path) -> None:
    """The run folder of the built-in layout, configured (``pipeline.run_dir``), default
    (``<output.dir>/run``) or the long-path fallback in the shared temporary folder (a name anyone
    can compute): create it private (0700; missing ancestors with the default mode), or use an
    existing entry only when it is a real directory of this user that neither its group nor others
    can write (a planted folder or link would hand over the socket and the lock files). Raises
    ``RunDirError`` (a ShmTransportError) otherwise, before any socket, lock or segment exists."""
    import stat

    path = Path(path)

    def cannot(exc: OSError) -> RunDirError:
        return RunDirError(f"run directory {path} cannot be created ({exc.strerror or exc}); set pipeline.run_dir "
                           "to a private directory")

    try:  # an ancestor that is a file or a dangling link raises here (FileExistsError included)
        os.makedirs(path.parent, exist_ok=True)
    except OSError as exc:
        raise cannot(exc) from None
    try:
        os.mkdir(path, 0o700)
        return
    except FileExistsError:
        pass
    except OSError as exc:
        raise cannot(exc) from None
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise cannot(exc) from None
    if not stat.S_ISDIR(st.st_mode):
        problem = "not a directory (a link or another file)"
    elif st.st_uid != os.geteuid():
        problem = f"owned by uid {st.st_uid}, not by this user"
    elif st.st_mode & 0o022:
        problem = f"writable by group or others (mode {stat.S_IMODE(st.st_mode):04o})"
    else:
        return
    raise RunDirError(f"run directory {path} is {problem}; set pipeline.run_dir to a private directory")


def _checked_folder(path: Path, what: str) -> None:
    """P2D-10 (design 8장): make an output or status folder when missing (0750), then refuse it
    (``ConfigError``) unless it is a directory of this user that others cannot write. A folder its
    group can write is used with one warning. ``os.stat`` follows a link: the check is about the
    folder the files go into."""
    import stat

    from .common.safe_files import make_dir

    try:
        make_dir(path)
        st = os.stat(path)
    except OSError as exc:
        raise _ConfigError(f"{what} {path} cannot be made or read ({exc.strerror or exc}); {_FOLDER_ADVICE}") from None
    mode = stat.S_IMODE(st.st_mode)
    if not stat.S_ISDIR(st.st_mode):
        problem = "not a directory"
    elif st.st_uid != os.geteuid():
        problem = f"owned by uid {st.st_uid}, not by this user"
    elif mode & 0o002:
        problem = f"writable by others (mode {mode:04o})"
    else:
        if mode & 0o020:
            log.warning("%s %s is writable by its group (mode %04o): members of that group can replace the files "
                        "written there", what, path, mode)
        return
    raise _ConfigError(f"{what} {path} is {problem}; {_FOLDER_ADVICE}")


class Pipeline:
    def __init__(self, cfg: AppConfig) -> None:
        # This pipeline never uses a GPU, also not implicitly through a decoder or plugin.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        self.cfg = cfg
        self.live = cfg.pipeline.mode == "live"
        channels = [c for c in cfg.channels if c.enabled]
        self.channels = channels
        self.registry = CounterRegistry()
        self.counters = [self.registry.channel(c.id) for c in channels]
        self.multiprocess = cfg.pipeline.ingest_workers > 0

        self.live_clock: LiveClock | None = None
        if self.live:
            # CLOCK_MONOTONIC is host-wide: t_recv stamped in an ingest worker is comparable here.
            self.live_clock = LiveClock()
            self.clocks: list[Clock] = [self.live_clock for _ in channels]
        else:
            # Video-clock mode: in the multi-process layout these clocks are not advanced (the
            # workers' clocks are); they only time t_emit / t_infer_end, which video-mode results omit.
            # Their origin (channels[].video_start) anchors PTS 0 for schedules and reported times.
            self.clocks = [VideoClock(origin_wall_ns=cfg.video_origin_ns(c)) for c in channels]

        self.manifest = load_manifest(cfg.resolve(cfg.model.manifest))
        self.adapter = make_adapter(self.manifest, cfg.model.thresholds)
        h, w = self.manifest.preprocess.size_hw
        self.detector = OpenVINODetector(
            self.manifest, self.adapter, clock_for=lambda meta: self.clocks[meta.channel_idx],
            precision=cfg.model.precision, num_streams=cfg.model.num_streams,
            inference_threads=cfg.model.inference_threads,
        )
        try:  # a failure from here on closes the detector before it propagates (no submit thread yet)
            self._build(cfg, channels, h, w)
        except BaseException:
            self._close_detector()
            raise

    def _build(self, cfg: AppConfig, channels: list, h: int, w: int) -> None:
        """The rest of ``__init__``, after the detector (``__init__`` closes it when this raises):
        the output, status and run folders, the results sink, then (in one block whose failure
        releases the run folder or the consumer, the files and the in-process media worker made so
        far) the media service, the transport or the ingest workers, the rules and the incident
        layer, the engine, the channel runners and the retention sweeper."""
        out = cfg.output
        self.out_dir = cfg.resolve(out.dir)
        # Before any output file is opened (P2D-10): the output folder, and the status folder when
        # it is another one. Before either is made, both are checked against the media root by the
        # rule of the parsing check: a relative output.dir or output.status_path is resolved here
        # again, against the current folder when the configuration's folder is relative, which an
        # embedding application may have changed since parsing. A media root at or above one of them,
        # or on its written path, would otherwise be made here without its legal_hold.json.
        status_dir = self.status_path.parent
        for what, folder in (("output folder", self.out_dir), ("status folder", status_dir)):
            conflict = media_root_conflict(cfg, what, folder, self.out_dir)
            if conflict is not None:
                raise _ConfigError(conflict)
        _checked_folder(self.out_dir, "output folder")
        if status_dir != self.out_dir:
            _checked_folder(status_dir, "status folder")
        self.consumer = None
        self.workers = None
        self._remove_run_dir = False
        if self.multiprocess:
            # P2D-13: the run folder too, before any output file is opened, so a refused one leaves
            # the files of an earlier run as they were (video-clock mode truncates them at open).
            self._plan_run_dir()
        self.sink: JsonlSink | None = None
        try:
            if out.results_jsonl:
                if self.live:  # append, rotate and cap: a 24 h run must not fill the disk (KPI-08)
                    self.sink = JsonlSink(self.out_dir / "results.jsonl", self.clocks, True, out.include_perf,
                                          append=True, rotate_bytes=int(out.results_rotate_mb * _MB),
                                          rotate_s=out.results_rotate_s,
                                          retain_bytes=int(out.results_retain_mb * _MB),
                                          retain_files=out.results_retain_files, include_tracks=out.include_tracks)
                else:  # video-clock mode: one fresh file per run, comparable between runs
                    self.sink = JsonlSink(self.out_dir / "results.jsonl", self.clocks, False, out.include_perf,
                                          include_tracks=out.include_tracks)
        except BaseException:
            self._release_transport()  # the run folder made just above, when empty
            raise

        self.stop_event = threading.Event()
        self.runners: list[ChannelRunner] = []
        self._supervisor_thread: threading.Thread | None = None
        # Rules, incident layer and media (MUST-04/05/06).
        self.analysis = cfg.analysis_on
        self.media_on = cfg.media_on
        self.media = None  # MediaWorker (single process) or RemoteMediaService (multi-process)
        self.media_root: Path | None = None
        self.media_ring_min_s = 0.0
        self.rules: list | None = None
        self.event_log = None
        self.events = None
        self.sweeper = None
        self._retention_report: dict | None = None
        self._retention_thread: threading.Thread | None = None
        try:
            # Inside this block, so that a failure here also removes the run folder made above.
            self.media_root = cfg.media.root(self.out_dir) if self.media_on else None
            self.media_ring_min_s = self._media_ring_min_s() if self.media_on else 0.0
            warn_video_ingest_lead(cfg, self.live, self.media_on, InferEngine.default_backlog_limit(self.detector))
            if self.media_on and not self.multiprocess:
                from .media.worker import MediaWorker

                self.media = MediaWorker(cfg.media, self.media_root, live=self.live)
            if self.multiprocess:
                self._setup_workers((h, w))
            else:
                slots = cfg.pipeline.transport_slots or max(16, 4 * len(channels))
                self.transport = InProcTransport((h, w, 3), slots)
            if self.media_on and self.multiprocess:
                from .media.remote import RemoteMediaService

                self.media = RemoteMediaService(self.consumer, self.workers.worker_of, live=self.live,
                                                snapshot=cfg.media.snapshot, clip=cfg.media.clip)
            if self.analysis:
                self._setup_analysis()
            self.engine = InferEngine(
                self.transport, self.detector, self.clocks, self.counters, self.live,
                frame_age_drop_ms=cfg.pipeline.frame_age_drop_ms, deadline_ms=cfg.pipeline.result_deadline_ms,
                sinks=[self.sink] if self.sink is not None else [], tracker_config=cfg.tracker,
                rules=self.rules, events=self.events,
            )
            if not self.multiprocess:
                period = 1.0 / float(cfg.pipeline.sample_fps)
                self.runners = [
                    ChannelRunner(
                        ch, i, transport=self.transport,
                        resizer=Resizer(w, h, self.manifest.preprocess.resize, self.manifest.preprocess.interpolation),
                        clock=self.clocks[i], counters=self.counters[i], rtsp=cfg.rtsp,
                        sample_period_s=period, stop_event=self.stop_event,
                        frame_age_limit_ms=cfg.pipeline.frame_age_drop_ms,
                        overload_step_down=cfg.pipeline.overload_step_down,
                        media=self.media, media_ring_min_s=self.media_ring_min_s,
                    )
                    for i, ch in enumerate(channels)
                ]
                if self.media is not None:
                    for i, r in enumerate(self.runners):
                        self.media.register_channel(i, channels[i].id, r.ring, r.stream_params.get)
            if cfg.media is not None:  # retention runs whatever the capture switches say (design 16장)
                from .media import make_sweeper

                self.sweeper = make_sweeper(cfg.media, self.out_dir)
        except BaseException:
            self._release_transport()
            if self.sink is not None:
                self.sink.close()
            if self.event_log is not None:
                self.event_log.close()
            if self.media is not None and not self.multiprocess:
                self.media.close()
            raise
        self._status_thread: threading.Thread | None = None
        self._t_start = 0.0
        self._cpu_start = 0.0
        self._cpu_mark: tuple[float, float] | None = None

    def _media_ring_min_s(self) -> float:
        """Pre-roll the rings must hold for media requests (``media_ring_min_s``)."""
        return media_ring_min_s(self.cfg, self.live)

    def _setup_analysis(self) -> None:
        """One rule engine per channel with rules, the incident layer and its two files."""
        from .events import EventLog, EventProcessor
        from .rules import ChannelRules

        cfg, out = self.cfg, self.cfg.output
        self.rules = [ChannelRules(c.id, i, cfg.rules[c.id]) if c.id in cfg.rules and cfg.rules[c.id].enabled_rules
                      else None for i, c in enumerate(self.channels)]
        if self.live:  # rotated and capped like the results (design 15장)
            self.event_log = EventLog(self.out_dir, True, rotate_bytes=int(out.events_rotate_mb * _MB),
                                      rotate_s=out.events_rotate_s, retain_bytes=int(out.events_retain_mb * _MB),
                                      retain_files=out.events_retain_files)
        else:  # one fresh pair per run, comparable between runs
            self.event_log = EventLog(self.out_dir, False)
        # A kind the media service does not make (media off, or media.snapshot/clip false) is never
        # asked for, neither by the base settings nor by a rule override: no refused lines, and the
        # same events.jsonl in both layouts.
        events_cfg, overrides = cfg.masked_event_configs()
        self.events = EventProcessor([c.id for c in self.channels], events_cfg, self.event_log, self.media,
                                     live=self.live, rule_overrides=overrides or None)

    def _plan_run_dir(self) -> None:
        """Multi-process layout: the run folder (``AppConfig.run_folder`` of ``self.out_dir``, the
        output folder resolved once, so a link switched meanwhile cannot move it; one of the
        folders the media-root check tested, ``AppConfig.run_folders``: ``pipeline.run_dir``; else
        ``<output.dir>/run``, or for an output folder too deep for a Unix socket path a fallback in
        the shared temporary folder, chosen here, after the output and status folders were made)
        and its check, while the pipeline is built and before any output file is opened.
        The folder chosen is first checked against the media root by the rule of the parsing check
        (``media_root_conflict``): the parsing tested the folders of its own environment (the
        current folder, TMPDIR, TEMP, TMP, the links on the written paths), which an embedding
        application may change before it builds the pipeline; a media root that is the chosen
        folder, a folder above it or on its written path is a ``RunDirError`` (a ConfigError) before
        the run folder, the media root or a segment is made (the output and status folders were
        made already, after the same check of their own), as it would otherwise be made as the run
        folder or on its way, without its ``legal_hold.json``.
        One rule for the configured, the default and the fallback run folder (P2D-13): made 0700, or
        an existing real directory of this user that no one else can write; refused
        (``RunDirError``, a ShmTransportError) before any socket, lock or segment exists (a
        predictable name in a shared folder: never a planted one); so is a fallback without any
        usable temporary folder. A socket path that would still be too long is a ShmTransportError."""
        p = self.cfg.pipeline
        try:
            run_dir, fallback = self.cfg.run_folder(self.out_dir)
        except OSError as exc:  # no usable temporary folder for the fallback (tempfile.gettempdir)
            raise RunDirError(f"no run directory for the ingest workers ({safe_exc(exc)}); set pipeline.run_dir "
                              "to a private directory") from None
        conflict = media_root_conflict(self.cfg, "run folder", run_dir, self.out_dir)
        if conflict is not None:
            raise RunDirError(f"{conflict}, or set pipeline.run_dir to a private directory")
        if fallback:  # a deep output directory
            log.info("output directory too deep for a Unix socket path; run directory %s", run_dir)
        socket_path = run_dir / _SOCKET_NAME
        if len(os.fsencode(str(socket_path))) > _SUN_PATH_MAX:
            raise _ShmTransportError(f"socket path {socket_path} is longer than {_SUN_PATH_MAX} bytes; "
                                     "set a shorter pipeline.run_dir")
        existed = os.path.lexists(run_dir)
        _private_run_dir(run_dir)
        self.run_dir = run_dir
        # Removed at stop when empty: the default location always, a configured one if we created it.
        self._remove_run_dir = not p.run_dir or not existed

    def _setup_workers(self, frame_hw: tuple[int, int]) -> None:
        from .supervisor import SHM_MODE, IngestWorkers
        from .transport.shm import ShmConsumer, sweep_locks, sweep_segments

        p = self.cfg.pipeline
        socket_path = self.run_dir / _SOCKET_NAME  # planned and checked by _plan_run_dir
        # Default instance id: stable per run directory, so a restarted pipeline sweeps what a crashed
        # predecessor with the same configuration left in /dev/shm; a second pipeline on the same run
        # directory fails on the consumer lock instead of mixing up segments.
        self.instance_id = p.instance_id or "r" + hashlib.sha256(str(self.run_dir).encode()).hexdigest()[:12]
        # Checked again right before the socket and the lock files are made (a no-op for our own
        # private folder).
        _private_run_dir(self.run_dir)
        # Segments and lock files left by workers of an earlier, crashed run of this instance.
        sweep_segments(self.instance_id, self.run_dir)
        sweep_locks(self.instance_id, self.run_dir)
        # The built-in layout: every process runs as this user, so socket and lock files are 0600.
        self.consumer = ShmConsumer(socket_path, self.instance_id, (frame_hw[0], frame_hw[1], 3), mode=SHM_MODE)
        self.transport = self.consumer
        pre = self.manifest.preprocess
        self.workers = IngestWorkers(self.cfg, self.channels, self.counters, self.consumer, socket_path=socket_path,
                                     run_dir=self.run_dir, instance_id=self.instance_id, frame_hw=frame_hw,
                                     resize=pre.resize.value, interpolation=pre.interpolation,
                                     last_received_seq=lambda idx: self.engine.last_seq(idx),
                                     media=dataclasses.asdict(self.cfg.media) if self.media_on else None,
                                     media_root=str(self.media_root or ""), media_ring_min_s=self.media_ring_min_s)

    def _release_transport(self) -> None:
        """Multi-process layout: close the consumer, remove what the workers left, tidy the run dir."""
        if not getattr(self, "_remove_run_dir", False) and self.consumer is None:
            return
        from .transport.shm import sweep_locks, sweep_segments

        if self.consumer is not None:
            try:
                self.consumer.close()
            except Exception as exc:  # pragma: no cover - close() logs its own problems
                log.error("closing the frame consumer failed: %s", safe_exc(exc))
            sweep_segments(self.instance_id, self.run_dir)
            sweep_locks(self.instance_id, self.run_dir)
        if self._remove_run_dir:
            try:
                self.run_dir.rmdir()  # only when empty
            except OSError:
                pass

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._t_start = time.monotonic()
        self._cpu_start = time.process_time()
        self._cpu_mark = (self._t_start, self._cpu_s())  # process_cpu_cores is known from the first read on
        self.engine.start()  # first: the consumer answers HELLO from inside the engine's receive()
        if self.media is not None and not self.multiprocess:
            self.media.start()
        if self.sweeper is not None:
            self._retention_thread = threading.Thread(target=self._retention_loop, name="media-retention",
                                                      daemon=True)
            self._retention_thread.start()
        if self.workers is not None:
            self.workers.start()
            self._supervisor_thread = threading.Thread(target=self._supervise, name="ingest-supervisor", daemon=True)
            self._supervisor_thread.start()
        for runner in self.runners:
            runner.start()
        if self.cfg.output.status_interval_s > 0:
            self._status_thread = threading.Thread(target=self._status_loop, name="status", daemon=True)
            self._status_thread.start()
        log.info("pipeline started: %d channel(s), mode=%s, %s, %s", len(self.channels), self.cfg.pipeline.mode,
                 f"{len(self.workers.workers)} ingest worker process(es)" if self.workers else "single process",
                 self.detector.describe())

    def _supervise(self) -> None:
        while not self.stop_event.wait(_SUPERVISE_INTERVAL_S):
            try:
                self.workers.poll()
            except Exception:  # pragma: no cover - keep supervising
                log.exception("ingest worker supervision failed")

    def wait(self, duration_s: float | None = None) -> None:
        """Block until every finite channel finished, the duration elapsed, or stop() was called."""
        deadline = None if duration_s is None else time.monotonic() + duration_s
        live = self.cfg.pipeline.mode == "live"
        all_finite = all(not (ch.is_camera(live) or ch.loop) for ch in self.channels)
        while not self.stop_event.is_set():
            if all_finite:
                if self.workers is not None:
                    # Workers with media linger after their files ended (alarms still come from here).
                    if self.workers.finished() or (self.media_on and self.workers.channels_done()):
                        return
                elif all(r.finished.is_set() for r in self.runners):
                    return
            if deadline is not None and time.monotonic() >= deadline:
                return
            time.sleep(0.1)

    def stop(self) -> None:
        """Stop everything (order in the module docstring); always closes the results, candidates
        and events files and writes the final status.json. Also after a ``start`` that could not start
        all its threads ("can't start new thread"): such a thread is not alive, and ``join`` would raise."""
        self.stop_event.set()
        if self._status_thread is not None and self._status_thread.is_alive():
            self._status_thread.join(timeout=10)  # never two writers of status.json at once
        if self._supervisor_thread is not None and self._supervisor_thread.is_alive():
            self._supervisor_thread.join(timeout=10)
        try:
            if self.workers is not None:
                if self.media is not None:
                    if not self.live and self.workers.channels_done():
                        self._drain_engine()  # every published sample emitted: every request made
                    self._close_media()  # the workers finish their media through the command channel
                self.workers.stop()  # SIGTERM: the workers drain through the still running engine
                self._stop_engine()
                self._read_connection_ends()
                self.workers.finalize()
            else:
                for runner in self.runners:
                    if runner.is_alive():
                        runner.join(timeout=15)
                self._stop_engine()
                if self.media is not None:
                    self._close_media()
            if self.events is not None:
                try:
                    self.events.stop()  # ends open incidents, writes the media lines
                except Exception as exc:  # pragma: no cover - stop() logs its own problems
                    log.error("stopping the incident layer failed: %s", safe_exc(exc))
        finally:
            if self._retention_thread is not None and self._retention_thread.is_alive():
                self._retention_thread.join(timeout=10)
            try:
                if self.event_log is not None:
                    self.event_log.close()
            except Exception as exc:  # pragma: no cover - the log counts I/O errors itself
                log.error("closing the event files failed: %s", safe_exc(exc))
            try:
                if self.sink is not None:
                    self.sink.close()
            except Exception as exc:  # pragma: no cover - the sink counts I/O errors itself
                log.error("closing the results file failed: %s", safe_exc(exc))
            try:
                self._release_transport()
            except Exception as exc:  # pragma: no cover
                log.error("releasing the frame transport failed: %s", safe_exc(exc))
            try:
                self.write_status()
            except Exception as exc:
                log.error("writing the final status failed: %s", safe_exc(exc))
            self._close_detector()
            log.info("pipeline stopped")

    def _close_detector(self) -> None:
        """Release the detector's request queue and compiled model (``OpenVINODetector.close``,
        design 10장 30): the last step of ``stop``, and of an ``__init__`` that failed after the
        detector was built. Not while the engine's submit thread runs (it may be inside a request
        call or about to submit): then one warning, and the detector stays until the process ends.
        A stand-in detector without ``close`` is left as it is; an error is logged, never raised."""
        engine = getattr(self, "engine", None)  # None: __init__ failed before the engine was built
        if engine is not None and engine.submit_alive:
            log.warning("the inference submit thread is still running at stop; the detector is not closed and "
                        "keeps its compiled model and threads until the process ends")
            return
        close = getattr(self.detector, "close", None)
        if close is None:
            return
        try:
            close()
        except Exception as exc:
            log.error("closing the detector failed: %s", safe_exc(exc))

    def _close_media(self) -> None:
        try:
            self.media.close()
        except Exception as exc:  # pragma: no cover - media must never block the shutdown
            log.error("closing the media service failed: %s", safe_exc(exc))

    def _drain_engine(self, timeout_s: float = _DRAIN_WAIT_S) -> None:
        """Video-clock multi-process stop: wait until the engine has emitted every sample the
        workers reported (they linger), so every alarm, and so every media request, has been made
        before their media is closed. Gives up when nothing moved for 5 s (a sequence number that
        never reached the engine at the end of a channel cannot be emitted)."""
        targets = self.workers.reported_next_seq()
        end = time.monotonic() + timeout_s
        last, moved = self.engine.emitted, time.monotonic()
        while time.monotonic() < end:
            if all(self.engine.emitted_seq(idx) >= n - 1 for idx, n in targets.items()):
                return
            now = time.monotonic()
            if self.engine.emitted != last:
                last, moved = self.engine.emitted, now
            elif now - moved > 5.0 and self.transport.pending() == 0:
                break
            time.sleep(0.02)
        log.warning("engine drain at stop: %s", {self.channels[i].id: (self.engine.emitted_seq(i), n - 1)
                                                  for i, n in targets.items() if self.engine.emitted_seq(i) < n - 1})

    def _read_connection_ends(self, timeout_s: float = 3.0) -> None:
        """The engine has stopped polling: read the workers' final REPORT, BYE and EOF here."""
        end = time.monotonic() + timeout_s
        while any(info.state == "active" for info in self.consumer.producers()) and time.monotonic() < end:
            item = self.consumer.receive(0.05)
            if item is not None and item.slot is not None:  # pragma: no cover - workers drained before exit
                self.consumer.release(item.slot)

    def _stop_engine(self) -> bool:
        """``InferEngine.stop`` with the liveness check of the stop order (module docstring):
        True when the emit thread ended; otherwise one warning, and nothing is detached."""
        if self.engine.stop():
            return True
        depth, age_s = self.engine.emit_backlog()
        log.warning("the emit thread is still running at stop (%d sample(s) not emitted, the oldest waiting "
                    "for %.1f s); closing the media service, the incident layer and the files anyway: what it "
                    "emits from now on is counted as lost (results_unemitted in status.json)", depth, age_s)
        return False

    def _writer_stalled_s(self) -> float:
        """How long the results or event-log writer has been inside its current file operation
        (write, open, close or retention; the longer of the two; 0.0 when idle). Reads the
        writers' ``writer_stalled_s`` stat."""
        stalled = 0.0
        for writer in (self.sink, self.event_log):
            if writer is None:
                continue
            try:
                value = float(writer.stats().get("writer_stalled_s", 0.0) or 0.0)
            except (TypeError, ValueError, AttributeError):
                continue
            if value > stalled:  # NaN never compares greater
                stalled = value
        return round(stalled, 3)

    def _mark_writer_stall(self, threshold_s: float = 1.0) -> float:
        """Status thread: while a results or event-log file operation has been stuck for more than
        ``threshold_s``, mark every channel degraded (last_degrade_ns; plain assignment, as the
        counters' other writers do). Returns the stall."""
        stalled = self._writer_stalled_s()
        if stalled > threshold_s:
            now = time.monotonic_ns()
            for c in self.counters:
                c.last_degrade_ns = now
        return stalled

    # ------------------------------------------------------------------ status
    def _cpu_s(self) -> float:
        """CPU seconds of this process and, in the multi-process layout, of its ingest workers."""
        return time.process_time() + (self.workers.cpu_s() if self.workers is not None else 0.0)

    def server_metrics(self, caller: str = "status") -> dict:
        """Server gauges for status.json and Prometheus (MUST-08 AC5), read now.
        ``process_cpu_cores`` is the CPU rate since the same caller's previous call (since start()
        for its first one), so status writes and Prometheus reads never shorten each other's
        interval; None before start()."""
        now = time.monotonic()
        cpu = self._cpu_s()
        marks = self.__dict__.setdefault("_cpu_marks", {})  # caller -> (monotonic s, CPU s) of its last call
        mark = marks.get(caller, self._cpu_mark)
        cores = None
        if mark is not None and now > mark[0]:
            cores = round((cpu - mark[1]) / (now - mark[0]), 2)
        if self._cpu_mark is not None:
            marks[caller] = (now, cpu)
        disk_free_mb = None
        try:
            st = os.statvfs(self.out_dir)
            disk_free_mb = round(st.f_bavail * st.f_frsize / _MB, 1)
        except OSError:
            pass
        metrics = {
            "process_cpu_cores": cores,
            "rss_mb": _rss_mb(),
            "disk_free_mb": disk_free_mb,
            "queue_depth": self.transport.pending(),
            "free_slots": self.transport.free_slots(),
            "results_lines_lost": self.sink.lines_lost if self.sink is not None else 0,
            "results_write_errors": self.sink.write_errors if self.sink is not None else 0,
        }
        if self.event_log is not None:
            metrics["events_lines_lost"] = self.event_log.lines_lost
            metrics["events_write_errors"] = self.event_log.write_errors
        if getattr(self, "engine", None) is not None:  # emit thread and writers (P2R-11/12/61)
            # One snapshot per status(): status() calls this first and puts the same values in its
            # 'engine' block, so the two never disagree.
            emit = self.engine.emit_status()
            if caller == "status":  # a Prometheus read on another thread never replaces status()'s snapshot
                self._emit_snapshot = emit
            metrics["emit_queue_depth"] = emit["emit_queue_depth"]
            metrics["emit_oldest_age_s"] = emit["emit_oldest_age_s"]
            metrics["emit_cpu_cores"] = self.engine.emit_cpu_cores(caller)
            # The status thread's tick passes the stall it just marked the channels with (one
            # reading per tick); any other caller reads the writers now.
            stalled = getattr(self, "_tick_writer_stall", None)
            metrics["writer_stalled_s"] = stalled if stalled is not None else self._writer_stalled_s()
            metrics["results_unemitted"] = emit["results_unemitted"]
        if self.workers is not None:
            metrics["worker_restarts"] = sum(w.restarts for w in self.workers.workers)
            metrics["workers_running"] = sum(1 for w in self.workers.workers if w.state == "running")
            metrics["rss_mb_workers"] = round(sum((w.report or {}).get("rss_mb") or 0.0  # running workers
                                                  for w in self.workers.workers), 1)
        if self.live_clock is not None:
            metrics["clock_steps"] = self.live_clock.steps
        metrics["status_write_errors"] = getattr(self, "_status_write_errors", 0)
        return metrics

    def _transport_status(self) -> dict:
        if self.consumer is not None:
            stats = self.consumer.stats.as_dict()
            return {"kind": "shm", "instance": self.instance_id, "slots": self.consumer.n_slots,
                    "pending": self.consumer.pending(), "held": self.consumer.held(),
                    "commands_pending": self.consumer.pending_commands(), **stats}
        t = self.transport.stats
        return {"kind": "inproc", "slots": self.transport.n_slots, "published": t.published, "received": t.received,
                "dropped_no_slot": t.dropped_no_slot, "max_queue_depth": t.max_queue_depth,
                "pending": self.transport.pending(), "free_slots": self.transport.free_slots()}

    def status(self) -> dict:
        wall_ms = time.time_ns() // 10**6
        written_at = f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(wall_ms // 1000))}.{wall_ms % 1000:03d}Z"
        self.registry.server.update(self.server_metrics())
        elapsed = time.monotonic() - self._t_start if self._t_start else 0.0
        cpu = self._cpu_s() - self._cpu_start if self._t_start else 0.0
        workers = self.workers.status() if self.workers is not None else None
        channels = []
        events = self.events.stats_all() if self.events is not None else None
        for i, c in enumerate(self.counters):
            snap = c.snapshot()
            tracker = self.engine.tracker_status(i)
            if tracker is not None:
                snap["tracker"] = tracker
            rules = self.engine.rules_status(i)
            if rules is not None:
                snap["rules"] = rules
            if events is not None:
                snap["events"] = events["channels"].get(self.channels[i].id)
            if self.workers is not None:
                snap["worker"] = self.workers._by_channel[i].worker_id
            channels.append(snap)
        status = {
            "written_at": written_at,  # UTC: a reader sees how current the status is (MUST-08 AC2)
            "mode": self.cfg.pipeline.mode,
            "layout": "multiprocess" if self.workers is not None else "single",
            "elapsed_s": round(elapsed, 2),
            "process_cpu_s": round(cpu, 2),
            "cpu_cores_avg": round(cpu / elapsed, 2) if elapsed > 0 else None,
            "allowed_cpus": len(os.sched_getaffinity(0)),
            "isa": isa_summary(),
            "model": self.detector.describe(),
            "tracker": self.cfg.tracker.as_dict() if self.cfg.tracker is not None else None,
            "transport": self._transport_status(),
            "results": self.sink.stats() if self.sink is not None else None,
            "results_written": self.sink.lines if self.sink is not None else 0,
            "results_write_errors": self.sink.write_errors if self.sink is not None else 0,
            "engine": {"submit_errors": self.engine.submit_errors, "sink_errors": self.engine.sink_errors,
                       "bad_channel": self.engine.bad_channel, "rules_errors": self.engine.rules_errors,
                       **(getattr(self, "_emit_snapshot", None) or self.engine.emit_status())},
            "channels": channels,
            "server": dict(self.registry.server),
        }
        if events is not None:
            status["events"] = {k: v for k, v in events.items() if k != "channels"}  # per channel: channels[].events
        if self.media is not None or self.sweeper is not None:
            status["media"] = self.media_status()
        if workers is not None:
            status["workers"] = workers
        if self.live_clock is not None:
            status["clock"] = {"steps": self.live_clock.steps, "last_step_s": self.live_clock.last_step_s}
        return status

    def media_status(self) -> dict:
        """Media service statistics: the in-process worker's, or the proxy's plus each worker's. With
        the media service off, only the retention report (retention still runs, design 16장)."""
        if self.media is None:
            root = self.sweeper.root if self.sweeper is not None else None
            return {"layout": "off", "root": None if root is None else str(root), "retention": self._retention_report}
        if self.workers is not None:
            out = {"layout": "remote", "proxy": self.media.stats(), "workers": self.workers.media_status()}
        else:
            out = {"layout": "in-process", **self.media.stats()}
        out["root"] = str(self.media_root)
        out["ring_min_s"] = round(self.media_ring_min_s, 3)
        out["retention"] = self._retention_report
        return out

    def prometheus_text(self) -> str:
        """Prometheus text exposition: channel counters and server gauges (``CounterRegistry``)
        plus the incident layer's per-channel counts (alarms also per cause,
        ``qsentry_channel_alarms_by_cause_total``), the media counters (MUST-08 AC5) and, once a
        retention sweep was attempted, its health (``qsentry_retention_hold_error``, ``_errors``,
        ``_consecutive_failures``). The server gauges are read now (also with status_interval_s 0);
        the channel distributions reuse the last status write's summaries while they are recent."""
        lines = [self.registry.prometheus_text(server=self.server_metrics("prometheus")).rstrip("\n")]
        if self.events is not None:
            stats = self.events.stats_all()["channels"]
            for key, metric, kind in (("alarms", "qsentry_channel_alarms_total", "counter"),
                                      ("candidates", "qsentry_channel_candidates_total", "counter"),
                                      ("incidents_opened", "qsentry_channel_incidents_total", "counter"),
                                      ("incidents_open", "qsentry_channel_incidents_open", "gauge"),
                                      ("noisy", "qsentry_channel_noisy", "gauge")):
                lines.append(f"# TYPE {metric} {kind}")
                for cid, st in stats.items():
                    lines.append(f'{metric}{{channel="{cid}"}} {int(st[key])}')
            lines.append("# TYPE qsentry_channel_suppressed_total counter")
            for cid, st in stats.items():
                for reason, n in sorted(st["suppressed"].items()):
                    lines.append(f'qsentry_channel_suppressed_total{{channel="{cid}",reason="{reason}"}} {n}')
            # KPI-04 (P2D-02): alarms per cause, five lines per channel; an older stats dict reads 0.
            from .common.event_types import ALARM_CAUSES

            lines.append("# TYPE qsentry_channel_alarms_by_cause_total counter")
            for cid, st in stats.items():
                by_cause = st.get("alarms_by_cause") or {}
                for cause in ALARM_CAUSES:
                    lines.append(f'qsentry_channel_alarms_by_cause_total{{channel="{cid}",cause="{cause}"}} '
                                 f'{int(by_cause.get(cause, 0))}')
        if self.rules is not None:
            lines.append("# TYPE qsentry_channel_rules_paused gauge")
            for i, r in enumerate(self.rules):
                if r is not None:
                    lines.append(f'qsentry_channel_rules_paused{{channel="{self.channels[i].id}"}} {int(r.paused)}')
        if self.media is not None:
            stats = self.media.stats() if self.workers is None else self._media_totals()
            for key, value in sorted(stats.items()):
                if isinstance(value, int) and not isinstance(value, bool):
                    lines.append(f"# TYPE qsentry_media_{key} gauge")
                    lines.append(f"qsentry_media_{key} {value}")
        report = self._retention_report
        if self.sweeper is not None and report is not None:  # P2D-11: from the first sweep attempt on
            for name, value in (("hold_error", int(report.get("hold_error") is not None)),
                                ("errors", int(report.get("errors") or 0)),
                                ("consecutive_failures", int(report.get("consecutive_failures") or 0))):
                lines.append(f"# TYPE qsentry_retention_{name} gauge")
                lines.append(f"qsentry_retention_{name} {value}")
        return "\n".join(lines) + "\n"

    def _media_totals(self) -> dict:
        """Multi-process: the media counters summed over the workers' latest reports."""
        totals: dict[str, int] = {}
        for rep in self.workers.media_status():
            for k, v in rep.items():
                if isinstance(v, int) and not isinstance(v, bool) and k != "worker":
                    totals[k] = totals.get(k, 0) + v
        return totals

    @property
    def status_path(self) -> Path:
        """Where write_status() writes: output.status_path (relative to the configuration file),
        or <output.dir>/status.json. Only the folder of a relative path is resolved: a link at its
        final name is replaced by the rename, never followed, as for an absolute path."""
        path = self.cfg.output.status_path
        return self.cfg.resolve_file(path) if path else self.out_dir / "status.json"

    @staticmethod
    def _status_write_new(tmp: Path, data: bytes) -> None:
        """Write a new status file and reserve room beyond its end for a later in-place rewrite
        (``_status_write_in_place``). P2D-10: the temporary name is unlinked first (a stale
        temporary file of this process, or anything planted there; a link is removed, never
        followed), then created exclusively with mode 0640 (``O_EXCL | O_NOFOLLOW``) and checked: a
        regular file of this user with one name (``safe_files.open_output``). Any error raises."""
        from .common import safe_files

        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        fd = safe_files.open_output(tmp, append=False, exclusive=True)
        try:
            try:  # Linux fallocate(FALLOC_FL_KEEP_SIZE): 256 KiB or twice the text, size unchanged
                import ctypes

                fallocate = ctypes.CDLL(None, use_errno=True).fallocate
                fallocate.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64)
                fallocate(fd, 1, 0, max(256 * 1024, 2 * len(data)))  # best effort: the result is ignored
            except (OSError, AttributeError):
                pass
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view):]
        finally:
            os.close(fd)

    @staticmethod
    def _status_write_in_place(path: Path, data: bytes) -> bool:
        """Rewrite the existing status file in place when ``data`` fits into the blocks it already
        holds, so a full volume needs no new block. A shorter text is padded with spaces (JSON
        whitespace) to the old length, so the file keeps its blocks. Not atomic: a reader may see
        a mixed file for a moment. False when it does not fit or the path is not a regular file of
        this user with a single name (P2D-10: a hard link or another user's file is not written).
        The open never follows a link and never waits (``O_NONBLOCK``: a FIFO without a reader
        fails with ENXIO instead of blocking; nothing is written into one with a reader)."""
        import stat

        fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
        try:
            st = os.fstat(fd)
            if (not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_nlink != 1
                    or len(data) > st.st_blocks * 512):
                return False
            data = data.ljust(st.st_size, b" ")
            done = 0
            while done < len(data):
                done += os.pwrite(fd, data[done:], done)
            return True
        finally:
            os.close(fd)

    def _status_write_failed(self, exc: OSError, in_place: bool) -> None:
        """Log a failed status write: the first one, then at most once a minute."""
        now = time.monotonic()
        last = getattr(self, "_status_log_s", None)
        if last is not None and now - last < 60.0:
            return
        self._status_log_s = now
        log.error("status write failed (%d so far)%s: %s", self._status_write_errors,
                  "; status.json was rewritten in place instead" if in_place else "", safe_exc(exc))

    # ------------------------------------------------------------------ rules control
    def _channel_rules(self, channel_id: str):
        if self.rules is not None:
            for i, ch in enumerate(self.channels):
                if ch.id == channel_id:
                    return self.rules[i]
        return None

    def pause_rules(self, channel_id: str, reason: str = "operator", *, at_wall_s: float | None = None) -> bool:
        """Pause every rule of one channel (MUST-04 AC7: PTZ moving, preset left, tamper, an
        operator): no candidates and no events until resumed; open incidents end ('paused').
        ``at_wall_s``: where the pause starts on the channel's sample clock (the scale of
        ``RuleOutput.wall_s``: Unix seconds of the capture time live, video_start + PTS in
        video-clock mode); None: from the next sample processed (``ChannelRules.pause``).
        Thread-safe. False when no rule engine runs for the channel: it has no enabled rules, or
        ``events.enabled`` is false (then no rule engine is built at all)."""
        rules = self._channel_rules(channel_id)
        if rules is None:
            return False
        rules.pause(reason, at_wall_s=at_wall_s)
        log.info("channel %s: rules paused (%s)", channel_id, reason)
        return True

    def resume_rules(self, channel_id: str, reason: str | None = None, *, at_wall_s: float | None = None) -> bool:
        """Lift one pause reason, or all with None. Subjects start fresh. ``at_wall_s``: where the
        pause ends on the sample clock (exclusive; see ``pause_rules``); None: from the next sample
        processed. Thread-safe. False when no rule engine runs for the channel (as ``pause_rules``)."""
        rules = self._channel_rules(channel_id)
        if rules is None:
            return False
        rules.resume(reason, at_wall_s=at_wall_s)
        log.info("channel %s: rules resumed (%s)", channel_id, reason or "all reasons")
        return True

    def rules_paused(self, channel_id: str) -> bool:
        """True while a pause reason of the channel's rules is set and not resumed (``ChannelRules.paused``;
        a resume with a future ``at_wall_s`` reads False at once, while ``RuleOutput.paused`` tells per
        sample whether it was paused). False when no rule engine runs for the channel."""
        rules = self._channel_rules(channel_id)
        return bool(rules is not None and rules.paused)

    def _retention_loop(self) -> None:
        """Media retention (MUST-06 AC4): one sweep at start, then every media.sweep_interval_s.
        status.json media.retention holds the last sweep's report with ``swept_at``, ``error`` None
        and ``consecutive_failures`` 0. A sweep that raised replaces it with ``error``, ``failed_at``,
        ``consecutive_failures`` and ``last_success_at`` and none of the counts, so a failure never
        shows with the previous sweep's numbers (records of deleted files are on disk)."""
        from .common.masking import mask_text
        from .events.records import iso_ms

        interval = float(self.cfg.media.sweep_interval_s)
        failures, last_success = 0, None
        while True:
            try:
                report = self.sweeper.sweep().as_dict()
            except Exception as exc:  # e.g. an unexpected OSError; known conditions are in the report
                failures += 1
                error = mask_text(safe_exc(exc))
                self._retention_report = {"error": error, "failed_at": iso_ms(time.time_ns()),
                                          "consecutive_failures": failures, "last_success_at": last_success}
                log.error("media retention sweep failed (%d in a row): %s", failures, error)
            else:
                failures, last_success = 0, iso_ms(time.time_ns())
                self._retention_report = {**report, "swept_at": last_success, "error": None,
                                          "consecutive_failures": 0}
            if interval <= 0 or self.stop_event.wait(interval):
                return

    def write_status(self) -> Path | None:
        """Write status.json at ``status_path``: a temporary file next to it (0640, never through a
        link or into a FIFO: ``_status_write_new``), then a rename. The status folder is made 0750
        when missing.

        Never raises for an I/O error: a failed write counts in server.status_write_errors and is
        logged (the first, then at most once a minute). When the temporary file cannot be written
        for lack of space (ENOSPC, EDQUOT), the existing file is rewritten in place if the new text
        fits into the blocks it holds (each new file reserves room for that where the filesystem
        allows it), so the status and its error count stay current on a full volume; a status
        path on a volume of its own (output.status_path) avoids the case. Returns the path
        written, or None when nothing was written."""
        import errno

        path = self.status_path
        status = self.status()
        # One temporary file per writer: the status thread and stop() never share one.
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            from .common.safe_files import make_dir

            make_dir(path.parent)
            self._status_write_new(tmp, json.dumps(status, ensure_ascii=False, indent=1).encode("utf-8"))
            tmp.replace(path)
            return path
        except OSError as exc:
            self._status_write_errors = getattr(self, "_status_write_errors", 0) + 1
            in_place = False
            if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                status["server"]["status_write_errors"] = self._status_write_errors
                try:
                    in_place = self._status_write_in_place(
                        path, json.dumps(status, ensure_ascii=False, indent=1).encode("utf-8"))
                except OSError:
                    pass
            self._status_write_failed(exc, in_place)
            return path if in_place else None
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def _status_loop(self) -> None:
        while not self.stop_event.wait(self.cfg.output.status_interval_s):
            try:
                if self.live_clock is not None:
                    self.live_clock.check()
                # Before the wakes: a stuck write() marks the channels degraded; status.json's
                # server writer_stalled_s of this tick is the same reading (server_metrics).
                self._tick_writer_stall = self._mark_writer_stall()
                if self.sink is not None:
                    self.sink.tick()  # a wake for the writer thread (K11: never blocks)
                if self.event_log is not None:
                    self.event_log.tick()
                self.write_status()
            except Exception as exc:  # pragma: no cover
                log.error("status write failed: %s", safe_exc(exc))
            finally:
                self._tick_writer_stall = None
