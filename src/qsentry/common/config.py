"""Pipeline configuration (YAML) with validation.

Example::

    pipeline:
      mode: live            # live | video (video-clock mode, files only, MUST-13 AC2)
      sample_fps: 5
      frame_age_drop_ms: 300
      result_deadline_ms: 200
      overload_step_down: true   # live mode: analysis fps 5 -> 3 -> 2 under sustained overload, and at most 1.5 x
                                 # sample_fps of a camera that is caught up with or whose timestamps run too fast
                                 # (never an RTSP one)
      ingest_workers: 0     # 0 = one process; N = N ingest worker processes over shared memory
      instance_id: ""       # multi-process: shared-memory instance name ("" = derived from run_dir)
      run_dir: ""           # multi-process: socket and lock directory ("" = <output.dir>/run)
    model:
      manifest: models/dfine-n-coco/manifest.json
      precision: auto       # auto | bf16 | f32
      num_streams: auto     # auto | int
      inference_threads: 0  # 0 = OpenVINO default (honours the process CPU affinity)
    output:
      dir: out/run1
      include_perf: true
      results_jsonl: true   # per-sample results; live mode rotates and caps them
      include_tracks: true  # tracker fields (det_tid, trk, trk_removed) in the result lines
      status_path: ""       # status.json elsewhere, e.g. /run/qsentry/status.json ("" = <dir>/status.json)
    tracker:                # multi-object tracker (MUST-03); keys of qsentry.track.TrackerConfig
      enabled: true
      lost_buffer_s: 1.5
      dedup_iou: 0.9        # same-group duplicate boxes suppressed before the tracker (0 = off)
    rtsp:                   # every camera, also one that is not RTSP (ChannelConfig.is_camera)
      timeout_s: 5
      backoff_initial_s: 1
      backoff_max_s: 30
    schedules: {}           # rule schedules by id (qsentry.rules.config)
    events: {}              # incident layer (qsentry.events.config), plus rule_overrides
    media: {}               # snapshots, clips, retention (qsentry.media.config)
    channels:
      - id: cam01
        url: rtsp://user:pass@10.0.0.5/stream2   # or http://...: MJPEG, MPEG-TS, FLV, MP4, HLS, H.264, H.265
        zones: []           # rule zones, lines and rules of the channel (qsentry.rules.config)
        lines: []
        rules: []
      - id: file01
        url: tests/data/clips/people_720p25_ippp.mp4
        loop: true
        pacing: realtime    # realtime | asap (asap only in video mode)
        video_start: ""     # video-clock mode: wall time of PTS 0 (ISO 8601 with offset) for schedules

Relative paths given in the file are relative to the configuration file. Keys left out take
the defaults below; the default model manifest and output directory are absolute paths in the
package tree (``DEFAULT_MANIFEST``, ``DEFAULT_OUTPUT_DIR``), not paths next to the config file.

Rules, events and media (``configs/example_rules.yaml``): the per-channel ``zones``, ``lines`` and
``rules`` and the top-level ``schedules`` are parsed by ``qsentry.rules.config`` with the tracker's
class groups and ``dedup_iou``; ``events`` by ``qsentry.events.config`` (its ``rule_overrides``
mapping, keyed by rule id or ``<channel>/<rule>``, takes per-rule incident settings); ``media`` by
``qsentry.media.config``. Rules that need tracks (intrusion with trigger track or both, loitering,
line crossing) need the tracker on. Line crossing and track intrusion count the step across an
occlusion, which joins the last observation before it and the first one after it: the tracker
keeps a lost track while its misses span less than ``lost_buffer_s``, so the two observations can
be up to ``lost_buffer_s`` + 2 sample intervals apart (one interval before the first miss, one
after the last). So ``tracker.trajectory_s`` must be >= ``lost_buffer_s`` + 2 sample intervals,
and at least ``lost_buffer_s`` + 2 s as before (a warning in live mode with
``overload_step_down`` when the step-down interval, 3 sample intervals, needs more).

Sample interval (``1 / pipeline.sample_fps``): thresholds measured between two observed samples
restart their window on any longer gap, so each must be at least one interval or it never
completes (ConfigError): ``max_gap_s`` of an ID-free intrusion (trigger id_free or both),
``occupancy_gap_s`` of a loitering rule with ``occupancy``, and a non-zero ``events.release_s``
(base and rule overrides; 0 releases at the first inactive sample). Below 1.5 intervals (sample
times jitter by a source frame) or, in live mode with ``overload_step_down``, below the
step-down interval, a warning. Every value stays a proposal; nothing is derived from the rate.

Media root (``media.dir``, or ``<output.dir>/media``): the retention sweep deletes old media files
below it, also when capture is off, so it must be a folder of its own: '/', the home folder or a
folder above it, the output folder or a folder above it, the folder of the status file
(``output.status_path``) or a folder above it, with ingest workers the run folder they use
(``pipeline.run_dir``, else ``<output.dir>/run``, or for a deep output folder the fallback in the
temporary folder: ``AppConfig.run_folder``) or a folder above it, and a folder above a local
channel source are rejected (ConfigError). So is a folder on the written path of the output,
status or run folder (through '..', for example ``<d>/media/../state``). These folders are made at
start, with their missing parents along the written path, before the media storage, so such a
root would already exist and never get its empty ``legal_hold.json``. The pipeline chooses the
temporary folder of the fallback when it plans the run folder, after it made the output and status
folders (parsing never calls ``tempfile.gettempdir()``, which keeps its first pick for the whole
process), so the check tests the fallback in every folder it could be (``AppConfig.run_folders``:
TMPDIR, TEMP, TMP, /tmp, /var/tmp, /usr/tmp and the current folder, or only the one the process
already uses). That list, and a relative ``output.dir`` or ``output.status_path`` of a configuration
parsed with a relative base folder (``parse_config(raw)``: resolved against the current folder each
time), assume the environment (the current folder, TMPDIR, TEMP and TMP) is the same when the
pipeline is built. An application may change it in between, and a link on the path of a configured
run folder or of the media root may be switched, so the pipeline checks the folders it resolved
once more by the same rule (``media_root_conflict``): the output and status folders right before it
makes them (``ConfigError`` before any folder is made), and the run folder it chose in
``Pipeline._plan_run_dir`` (``RunDirError``, a ConfigError, before the run folder, the media root or
a segment is made; the output and status folders, checked first, exist by then).

Warnings for settings that do not do what they seem to: live rotation 0/0 (``*_rotate_mb`` and
``*_rotate_s`` both 0) with retain limits (one file, never capped), and ``events.enabled: false``
with enabled rules (no rule engine runs then).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import logging
import math
import os
import re
import tempfile
import types as _pytypes
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from ..track.config import TrackerConfig
from .masking import cut_credential, mask_url, register_url_secrets
from .types import ProductClass

log = logging.getLogger(__name__)

# Whole-string patterns (fullmatch): '$' with match() would accept a trailing newline.
_ID_RE = re.compile(r"[A-Za-z0-9_.\-]{1,64}")
_INSTANCE_RE = re.compile(r"[A-Za-z0-9]{1,32}")  # shared-memory segment names (transport/shm.py)
# The kinds of address this product reads. With one that FFmpeg does not know a channel would try to connect for ever.
_SCHEMES = frozenset(("file", "rtsp", "rtsps", "http", "https", "rtmp", "rtmps", "rtmpt", "rtmpts", "udp", "udplite",
                      "rtp", "tcp", "tls", "unix", "mmsh", "mmst", "ftp"))
MAX_TIMEOUT_S = 2000.0  # FFmpeg takes at most 2,147 s for RTSP
MAX_INGEST_WORKERS = 64
MAX_SLOTS_PER_WORKER = 256  # transport.shm.MAX_SLOTS
RUN_SOCKET_NAME = "infer.sock"  # the control socket in the run folder of the ingest workers
SUN_PATH_MAX = 107  # bytes of a Unix socket path (sun_path without the terminating NUL)

# Source tree: <root>/src/qsentry/common/config.py -> <root>. An installed product replaces these
# two defaults with install-time constants.
PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MANIFEST = PACKAGE_ROOT / "models/dfine-n-coco/manifest.json"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "out"

# MUST-01 AC2: recovery within 35 s after a long outage. Besides the reconnect wait, a recovery
# needs the RTSP set-up and the first IDR (about 0.5 s + one GOP of 2 s on a typical sub-stream).
_RECOVERY_BOUND_S = 35.0
_SETUP_AND_FIRST_IDR_S = 2.5

# Sample-interval checks: sample times jitter by one source frame around the grid (ingest/sampler.py),
# so a gap threshold below 1.5 intervals is warned; the live step-down's lowest level analyses 2 of
# every 5 grid samples, which are then up to 3 grid intervals apart.
_GAP_WARN_INTERVALS = 1.5
_STEP_DOWN_INTERVALS = 3.0
_EPS_S = 1e-9


class ConfigError(ValueError):
    pass


@dataclass(slots=True)
class PipelineConfig:
    mode: str = "live"
    sample_fps: float = 5.0
    frame_age_drop_ms: float = 300.0
    result_deadline_ms: float = 200.0
    transport_slots: int = 0  # 0 = automatic (4 per channel, at least 16; per worker in multi-process mode)
    overload_step_down: bool = True  # live mode only: analysis fps 5 -> 3 -> 2 (MUST-08 AC3), and the limit of
    # 1.5 x sample_fps for a camera in a hurry, never an RTSP one (see AnalysisRateController)
    # Multi-process layout (analysis 6.1): 0 runs ingest as threads of this process; N > 0 starts N
    # ingest worker processes that hand frames over through shared memory.
    ingest_workers: int = 0
    instance_id: str = ""  # shared-memory instance name, unique per inference process ("" = from run_dir)
    run_dir: str = ""  # directory of the control socket and lock files ("" = <output.dir>/run)


@dataclass(slots=True)
class ModelConfig:
    manifest: str = str(DEFAULT_MANIFEST)
    precision: str = "auto"
    num_streams: int | str = "auto"
    inference_threads: int = 0
    thresholds: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class OutputConfig:
    dir: str = str(DEFAULT_OUTPUT_DIR)
    include_perf: bool = True
    status_interval_s: float = 5.0  # 0 disables the periodic status.json (a final one is still written)
    # status.json location ("" = <dir>/status.json). A small volume of its own (for example a tmpfs
    # such as /run/qsentry/status.json) keeps it current while the output volume is full.
    status_path: str = ""
    results_jsonl: bool = True  # one JSONL line per sample
    # Live mode only (video-clock mode writes one fresh results.jsonl per run): rotate the per-sample
    # files by size or age and keep at most this much of them (0 = no limit for that rule).
    results_rotate_mb: float = 256.0
    results_rotate_s: float = 3600.0
    results_retain_mb: float = 2048.0
    results_retain_files: int = 0
    include_tracks: bool = True  # tracker fields in the result lines (when tracking is on)
    # Live mode: events-<UTC start>-<n>.jsonl and candidates-<UTC start>-<n>.jsonl, rotated and
    # capped per file kind like the results (0 = no limit for that rule; proposals). Video-clock
    # mode writes one fresh events.jsonl and candidates.jsonl per run.
    events_rotate_mb: float = 64.0
    events_rotate_s: float = 86400.0
    events_retain_mb: float = 1024.0
    events_retain_files: int = 0


@dataclass(slots=True)
class RtspConfig:
    timeout_s: float = 5.0
    backoff_initial_s: float = 1.0
    backoff_max_s: float = 30.0
    backoff_jitter: float = 0.2


@dataclass(slots=True)
class ChannelConfig:
    id: str
    url: str
    loop: bool = False
    pacing: str = "realtime"
    skip_nonref: bool = False
    ring_seconds: float = 10.0
    enabled: bool = True
    # Video-clock mode: wall time of PTS 0 (ISO 8601 with a UTC offset, e.g. 2027-01-04T21:59:00+09:00)
    # for rule schedules and reported times; "" = 1970-01-01T00:00:00Z (common/clock.VideoClock).
    video_start: str = ""

    @property
    def is_rtsp(self) -> bool:
        return self.url.lower().startswith(("rtsp://", "rtsps://"))

    def is_camera(self, live: bool) -> bool:
        """True for a source that has no end: it is connected again whenever it stops. In live mode
        that is every network address without ``loop``; anything else is read like a file, to its end
        (or again and again). RTSP is always a camera."""
        network = "://" in self.url and not self.url.lower().startswith("file://")
        return self.is_rtsp or (live and network and not self.loop)

    @property
    def safe_url(self) -> str:
        return mask_url(self.url)


@dataclass(slots=True)
class AppConfig:
    pipeline: PipelineConfig
    model: ModelConfig
    output: OutputConfig
    rtsp: RtspConfig
    channels: list[ChannelConfig]
    base_dir: Path = Path(".")
    tracker: TrackerConfig | None = None  # None: tracking off
    # Rules per channel id (qsentry.rules.ChannelRulesConfig; channels without rules are absent),
    # the incident layer (qsentry.events.EventsConfig) and its per-rule overrides, and the media
    # service (qsentry.media.MediaConfig). Typed loosely: those packages import this module.
    rules: dict[str, Any] = field(default_factory=dict)
    events: Any = None
    event_overrides: dict[str, dict] = field(default_factory=dict)
    media: Any = None

    @property
    def analysis_on(self) -> bool:
        """True when some enabled channel has enabled rules and the incident layer is on."""
        enabled = {c.id for c in self.channels if c.enabled}
        return bool(self.events is not None and self.events.enabled
                    and any(cid in enabled and r.enabled_rules for cid, r in self.rules.items()))

    def rule_events(self, channel_id: str, rule_id: str) -> Any:
        """The incident settings one rule runs with: ``events`` with its rule override applied
        ('<channel>/<rule>' wins over '<rule>', as ``EventProcessor`` picks them)."""
        values = self.event_overrides.get(f"{channel_id}/{rule_id}")
        if values is None:
            values = self.event_overrides.get(rule_id)
        return self.events.override(values) if values else self.events

    def _running_rules(self) -> list[tuple[str, Any]]:
        """(channel id, rule) of every enabled rule of an enabled channel, in configuration order."""
        enabled = {c.id for c in self.channels if c.enabled}
        return [(cid, r) for cid, cr in self.rules.items() if cid in enabled for r in cr.enabled_rules]

    @property
    def media_kinds(self) -> tuple[bool, bool]:
        """(snapshot, clip): the media kinds alarms will ask for. A kind is on when the media service
        makes it (``media.enabled`` and ``media.snapshot``/``clip``) and the effective incident
        settings of some running rule (``events`` with its rule override) request it."""
        if not self.analysis_on or self.media is None or not self.media.enabled:
            return False, False
        cfgs = [self.rule_events(cid, r.id) for cid, r in self._running_rules()]
        return (bool(self.media.snapshot and any(c.snapshot for c in cfgs)),
                bool(self.media.clip and any(c.clip for c in cfgs)))

    @property
    def media_on(self) -> bool:
        """True when alarms ask for snapshots or clips (``media_kinds``): the media service runs."""
        return any(self.media_kinds)

    def masked_event_configs(self) -> tuple[Any, dict[str, dict]]:
        """``events`` and ``event_overrides`` for the incident layer, with every media kind that is not
        on (``media_kinds``: media off, or that kind off in ``media``) forced false in both, so that
        kind is never requested (no refused line). Both layouts then write the same events."""
        snapshot, clip = self.media_kinds
        off = {k: False for k, on in (("snapshot", snapshot), ("clip", clip)) if not on}
        if not off or self.events is None:
            return self.events, dict(self.event_overrides)
        from dataclasses import replace

        events = replace(self.events, **off)
        overrides = {key: {**v, **{k: False for k in off if k in v}} for key, v in self.event_overrides.items()}
        return events, overrides

    def video_origin_ns(self, ch: ChannelConfig) -> int:
        """Video-clock mode: Unix ns of the channel's PTS 0 (``video_start``; 0 when unset)."""
        return _parse_wall_ns(ch.video_start) if ch.video_start else 0

    def resolve(self, path: str) -> Path:
        p = Path(os.path.expanduser(path))
        return p if p.is_absolute() else (self.base_dir / p).resolve()

    def resolve_file(self, path: str) -> Path:
        """A file path: a leading '~' is expanded once (as in ``resolve``); a relative path has
        only its folder resolved against the configuration folder and keeps its final name, so a
        link at that name stays the file itself, as for an absolute path. ``./~/x`` is a folder
        named '~' there, not the home folder."""
        p = Path(os.path.expanduser(path))
        return p if p.is_absolute() else (self.base_dir / p.parent).resolve() / p.name

    def run_folder(self, out_dir: Path | None = None) -> tuple[Path, bool]:
        """The run folder of the ingest workers (control socket and lock files) and whether it is
        the fallback: ``pipeline.run_dir`` (``resolve``: an absolute path as written); else
        ``<output.dir>/run``, or, when the socket path there would be longer than
        ``SUN_PATH_MAX`` bytes (a deep output folder), ``qsentry-<uid>-<12 hex of its sha256>`` in
        the temporary folder (``tempfile.gettempdir()`` at call time). ``out_dir`` is the output
        folder as already resolved: the pipeline passes ``Pipeline.out_dir``, so a link switched
        during start-up cannot move the run folder away from it (default: ``output.dir`` resolved
        now). Only the pipeline calls this, when it plans the run folder: ``gettempdir`` keeps its
        first pick for the whole process. The media-root check tests ``run_folders``, which holds
        this folder while the environment is the one of parsing; the pipeline checks the folder this
        returns once more (``media_root_conflict``)."""
        folder, fallback = self._run_folder_choice(out_dir)
        if fallback is None:
            return folder, False
        return Path(tempfile.gettempdir()) / fallback, True

    def run_folders(self, out_dir: Path | None = None) -> list[Path]:
        """Every folder ``run_folder`` can return, found without choosing the temporary folder: the
        configured or the default run folder, or for a deep output folder the fallback in each
        folder ``tempfile.gettempdir()`` could pick (``temp_folder_candidates``). The media-root
        check tests them all while the configuration is parsed, before the start makes folders
        such as the status folder, which may be TMPDIR itself. The list holds for the environment
        of this call (the current folder, TMPDIR, TEMP and TMP, and the links on the written paths);
        it assumes nothing of it changes before the pipeline plans its run folder, which is why the
        planning checks the folder it chose again (``Pipeline._plan_run_dir``)."""
        folder, fallback = self._run_folder_choice(out_dir)
        if fallback is None:
            return [folder]
        return [Path(temp) / fallback for temp in temp_folder_candidates()]

    def _run_folder_choice(self, out_dir: Path | None) -> tuple[Path, str | None]:
        """One algorithm for ``run_folder`` and ``run_folders``: (``pipeline.run_dir`` or
        ``<output.dir>/run`` resolved, None), or, when the socket path in ``<output.dir>/run``
        would be too long, (that folder, the name of the fallback folder)."""
        if self.pipeline.run_dir:
            return self.resolve(self.pipeline.run_dir), None
        run_dir = ((self.resolve(self.output.dir) if out_dir is None else Path(out_dir)) / "run").resolve()
        if len(os.fsencode(str(run_dir / RUN_SOCKET_NAME))) <= SUN_PATH_MAX:
            return run_dir, None
        tag = hashlib.sha256(str(run_dir).encode()).hexdigest()[:12]
        return run_dir, f"qsentry-{os.getuid()}-{tag}"


def temp_folder_candidates() -> list[str]:
    """The folders ``tempfile.gettempdir()`` can return, found without calling it (its first call
    tries the folders in turn and keeps its pick for the whole process): ``tempfile.tempdir`` when
    it is set (an earlier pick, or a value an application set), returned as it is, as gettempdir
    returns it: not made absolute, so a cached '.' stays the relative '.', which names the current
    folder of each later use. Otherwise its search list as Python documents it for POSIX: the
    folders named by TMPDIR, TEMP and TMP (each when set and not empty), /tmp, /var/tmp, /usr/tmp and
    last the current folder, each made absolute at this call and listed once. A relative name
    without a current folder is left out: gettempdir cannot pick it either. These names may be
    spelled otherwise than gettempdir's pick of the same folder (CPython keeps a candidate spelled
    exactly '.' (``TMPDIR=.``, say) as the literal '.', a relative pick that follows a later change
    of the current folder; this list holds it made absolute at this call); the media-root check
    compares real paths, so only the folder named counts there. The list is made from the
    environment of this call (the current folder, TMPDIR, TEMP and TMP) and assumes it is unchanged
    when the pipeline plans its run folder, which checks the folder it chose again."""
    if tempfile.tempdir is not None:
        return [os.fsdecode(tempfile.tempdir)]
    names = [value for value in (os.environ.get(key) for key in ("TMPDIR", "TEMP", "TMP")) if value]
    found: list[str] = []
    for name in names + ["/tmp", "/var/tmp", "/usr/tmp"]:
        try:
            found.append(os.path.abspath(name))
        except OSError:  # a relative name, and the current folder was removed
            pass
    try:
        found.append(os.getcwd())
    except OSError:
        pass
    return list(dict.fromkeys(found))


def _section(raw: dict, name: str) -> dict:
    value = raw.get(name, {}) or {}
    if not isinstance(value, dict):
        raise ConfigError(f"'{name}' must be a mapping")
    return value


def _type_ok(value: Any, hint: Any) -> bool:
    """Strict check of a YAML value against a dataclass field annotation.

    bool fields take only booleans (a quoted "false" is a non-empty string and would be truthy);
    numeric fields take int or float but never bool or str.
    """
    origin = typing.get_origin(hint)
    if origin in (typing.Union, _pytypes.UnionType):
        return any(_type_ok(value, arg) for arg in typing.get_args(hint))
    if hint is bool:
        return isinstance(value, bool)
    if hint is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if hint is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if hint is str:
        return isinstance(value, str)
    if hint is type(None):
        return value is None
    if origin is dict or hint is dict:
        return isinstance(value, dict)
    if origin is list or hint is list:
        return isinstance(value, list)
    return True


def _build(cls, values: dict, where: str):
    allowed = set(cls.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ConfigError(f"unknown key(s) in {where}: {sorted(map(str, unknown))}")
    hints = typing.get_type_hints(cls)  # config.py uses postponed annotations
    for key, value in values.items():
        hint = hints.get(key)
        if hint is not None and not _type_ok(value, hint):
            shown = value if isinstance(value, (bool, int, float)) else type(value).__name__
            raise ConfigError(f"{where}.{key}: expected {getattr(hint, '__name__', hint)}, got {shown!r}")
        if hint is float and isinstance(value, int):
            try:
                values = {**values, key: float(value)}
            except OverflowError:  # an integer too large for a float (a long digit string in YAML)
                raise ConfigError(f"{where}.{key}: number out of range") from None
        if isinstance(value, float) and not math.isfinite(value):
            raise ConfigError(f"{where}.{key}: expected a finite number, got {value!r}")
    try:
        return cls(**values)
    except TypeError as exc:
        raise ConfigError(f"{where}: {exc}") from None


def _check_thresholds(thresholds: dict) -> None:
    labels = {c.label for c in ProductClass}
    for name, value in thresholds.items():
        if not isinstance(name, str) or name.strip().lower() not in labels:
            raise ConfigError(f"model.thresholds: unknown class {name!r}; known: {sorted(labels)}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
            raise ConfigError(f"model.thresholds.{name}: must be a score within [0, 1]")


def parse_config(raw: dict[str, Any], base_dir: Path | str = ".") -> AppConfig:
    if not isinstance(raw, dict):
        raise ConfigError("configuration root must be a mapping")
    unknown = set(raw) - {"pipeline", "model", "output", "rtsp", "channels", "tracker", "schedules", "events", "media"}
    if unknown:
        raise ConfigError(f"unknown top-level key(s): {sorted(map(str, unknown))}")

    pipeline = _build(PipelineConfig, _section(raw, "pipeline"), "pipeline")
    model = _build(ModelConfig, _section(raw, "model"), "model")
    output = _build(OutputConfig, _section(raw, "output"), "output")
    rtsp = _build(RtspConfig, _section(raw, "rtsp"), "rtsp")

    if pipeline.mode not in ("live", "video"):
        raise ConfigError("pipeline.mode must be 'live' or 'video'")
    if not 0.5 <= float(pipeline.sample_fps) <= 30:
        raise ConfigError("pipeline.sample_fps must be within 0.5..30")
    if pipeline.frame_age_drop_ms <= 0 or pipeline.result_deadline_ms <= 0:
        raise ConfigError("pipeline time limits must be positive")
    if pipeline.frame_age_drop_ms < pipeline.result_deadline_ms:
        raise ConfigError("pipeline.frame_age_drop_ms must be >= pipeline.result_deadline_ms (MUST-08 AC3)")
    if pipeline.transport_slots < 0:
        raise ConfigError("pipeline.transport_slots must be 0 (automatic) or a positive number")
    if not 0 <= pipeline.ingest_workers <= MAX_INGEST_WORKERS:
        raise ConfigError(f"pipeline.ingest_workers must be within 0..{MAX_INGEST_WORKERS}")
    if pipeline.instance_id and not _INSTANCE_RE.fullmatch(pipeline.instance_id):
        raise ConfigError("pipeline.instance_id must be 1-32 ASCII letters or digits (or empty)")
    if pipeline.ingest_workers > 0 and pipeline.transport_slots > MAX_SLOTS_PER_WORKER:
        raise ConfigError(f"pipeline.transport_slots must be at most {MAX_SLOTS_PER_WORKER} per ingest worker")
    if model.precision not in ("auto", "bf16", "f32"):
        raise ConfigError("model.precision must be auto, bf16 or f32 (INT8 needs a validated INT8 IR)")
    if model.num_streams != "auto" and (not isinstance(model.num_streams, int) or model.num_streams < 1):
        raise ConfigError("model.num_streams must be 'auto' or a positive integer")
    if model.inference_threads < 0:
        raise ConfigError("model.inference_threads must be >= 0")
    _check_thresholds(model.thresholds)
    if rtsp.timeout_s <= 0 or rtsp.backoff_initial_s <= 0 or rtsp.backoff_max_s < rtsp.backoff_initial_s:
        raise ConfigError("rtsp timeouts/backoff must be positive and backoff_max_s >= backoff_initial_s")
    if rtsp.timeout_s > MAX_TIMEOUT_S:
        raise ConfigError(f"rtsp.timeout_s must be at most {MAX_TIMEOUT_S:.0f}")
    if not 0 <= rtsp.backoff_jitter < 1:
        raise ConfigError("rtsp.backoff_jitter must be within [0, 1)")
    if output.status_interval_s < 0:
        raise ConfigError("output.status_interval_s must be >= 0 (0 disables the periodic write)")
    if output.status_path:  # a file; relative to the configuration file like every path
        text = output.status_path
        status_path = Path(os.path.expanduser(text))
        if "\x00" in text or text.endswith(("/", os.sep)) or status_path.name in ("", ".", ".."):
            raise ConfigError("output.status_path must name a file (for example /run/qsentry/status.json)")
        if (status_path if status_path.is_absolute() else Path(base_dir) / status_path).is_dir():
            raise ConfigError("output.status_path is a directory; give the file name (for example .../status.json)")
    for key in ("results_rotate_mb", "results_rotate_s", "results_retain_mb", "results_retain_files",
                "events_rotate_mb", "events_rotate_s", "events_retain_mb", "events_retain_files"):
        if getattr(output, key) < 0:
            raise ConfigError(f"output.{key} must be >= 0")
    if pipeline.mode == "live":  # rotation 0/0 writes one append-only file: the retain limits never apply
        for kind in ("results", "events"):
            if kind == "results" and not output.results_jsonl:
                continue
            rotating = getattr(output, f"{kind}_rotate_mb") > 0 or getattr(output, f"{kind}_rotate_s") > 0
            if not rotating and (getattr(output, f"{kind}_retain_mb") > 0 or getattr(output, f"{kind}_retain_files") > 0):
                log.warning("output.%s_rotate_mb and output.%s_rotate_s are 0: the %s files are not rotated, so "
                            "output.%s_retain_mb and output.%s_retain_files never apply and one file grows without "
                            "a cap", kind, kind, kind, kind, kind)
    tracker_params, tracker_on = _tracker_config(raw.get("tracker"))
    tracker = tracker_params if tracker_on else None

    # Imported here: these packages import ConfigError from this module.
    from ..events.config import parse_events_config
    from ..media.config import parse_media_config
    from ..rules.config import parse_channel_rules, parse_schedules

    schedules = parse_schedules(raw.get("schedules"))
    events_raw = raw.get("events")
    overrides_raw: Any = None
    if isinstance(events_raw, dict) and "rule_overrides" in events_raw:
        events_raw = dict(events_raw)
        overrides_raw = events_raw.pop("rule_overrides")
    events = parse_events_config(events_raw)
    media = parse_media_config(raw.get("media"), base_dir)
    rules: dict[str, Any] = {}

    raw_channels = raw.get("channels") or []
    if not isinstance(raw_channels, list) or not raw_channels:
        raise ConfigError("'channels' must be a non-empty list")
    channels: list[ChannelConfig] = []
    seen: set[str] = set()
    for i, item in enumerate(raw_channels):
        if not isinstance(item, dict):
            raise ConfigError(f"channels[{i}] must be a mapping")
        item = dict(item)
        rules_raw = {k: item.pop(k) for k in ("zones", "lines", "rules") if k in item}
        if any(v is None and k not in ChannelConfig.__dataclass_fields__ for k, v in item.items()):
            raise ConfigError(f"channels[{i}]: an unknown key without a value (not shown, it may be a piece of a URL). "
                              f"Between '{{' and '}}' put a space after 'url:' and the URL in quotes: a ',' ends it")
        ch = _build(ChannelConfig, item, f"channels[{i}]")
        check_url(ch.url, f"channels[{i}].url", base_dir)
        if "://" not in ch.url or ch.url.lower().startswith("file://"):
            # Local files: relative paths are relative to the configuration file.
            local = Path(os.path.expanduser(ch.url[7:] if ch.url.lower().startswith("file://") else ch.url))
            ch.url = str(local if local.is_absolute() else (Path(base_dir) / local).resolve())
        if not _ID_RE.fullmatch(str(ch.id)):
            raise ConfigError(f"channels[{i}].id must be 1-64 ASCII letters, digits, '_', '.' or '-'")
        if ch.id in seen:
            raise ConfigError(f"duplicate channel id {ch.id!r}")
        seen.add(ch.id)
        if rules_raw:
            channel_rules = parse_channel_rules(rules_raw, schedules, f"channels[{i}]",
                                                class_groups=tracker_params.class_groups,
                                                dedup_iou=tracker_params.dedup_iou or None)
            if channel_rules.rules:
                rules[ch.id] = channel_rules
                _check_rules_need_tracks(channel_rules, tracker, f"channels[{i}]", pipeline)
        if ch.video_start:
            if pipeline.mode != "video":
                raise ConfigError(f"channels[{i}].video_start applies to video-clock mode (pipeline.mode video)")
            _parse_wall_ns(ch.video_start, f"channels[{i}].video_start")
        register_url_secrets(ch.url)
        if ch.pacing not in ("realtime", "asap"):
            raise ConfigError(f"channels[{i}].pacing must be realtime or asap")
        if ch.is_rtsp and pipeline.mode == "video":
            raise ConfigError(f"channel {ch.id}: video-clock mode is for file input only")
        if ch.is_rtsp and ch.loop:
            raise ConfigError(f"channel {ch.id}: loop does not apply to an rtsp:// address")
        if ch.pacing == "asap" and pipeline.mode != "video":
            raise ConfigError(f"channel {ch.id}: pacing 'asap' requires pipeline.mode 'video'")
        if ch.ring_seconds < 0:
            raise ConfigError(f"channel {ch.id}: ring_seconds must be >= 0")
        if ch.skip_nonref:
            log.warning("channel %s: skip_nonref is on. On B-frame streams it breaks MUST-01 AC4 (200±40 ms) "
                        "and KPI-01 D = E; kpi01.decode_complete is reported as null", ch.id)
        channels.append(ch)

    if not any(ch.enabled for ch in channels):
        raise ConfigError("no enabled channel")
    n_enabled = sum(1 for ch in channels if ch.enabled)
    if pipeline.ingest_workers > n_enabled:
        log.warning("pipeline.ingest_workers=%d but only %d enabled channel(s): %d worker(s) will run",
                    pipeline.ingest_workers, n_enabled, n_enabled)
    if pipeline.mode == "video":
        for ch in channels:
            if ch.loop:
                raise ConfigError(f"channel {ch.id}: loop is not allowed in video-clock mode")

    if pipeline.mode == "live":
        if output.status_interval_s > 10:
            log.warning("output.status_interval_s=%s: faults reach status.json later than the 10 s of MUST-08 AC2",
                        output.status_interval_s)
        for ch in channels:
            if ch.loop and "://" in ch.url:
                log.warning("channel %s: loop is on, so this address is played like a file: without time limits, from "
                            "its start again after a cut, and the channel ends when it cannot be opened again. Leave "
                            "loop out for a camera", ch.id)
        if (any(ch.is_camera(True) for ch in channels)
                and rtsp.backoff_max_s + _SETUP_AND_FIRST_IDR_S > _RECOVERY_BOUND_S):
            log.warning("rtsp.backoff_max_s=%s: worst-case recovery after a long outage is about %.1f s, "
                        "above the 35 s of MUST-01 AC2", rtsp.backoff_max_s,
                        rtsp.backoff_max_s + _SETUP_AND_FIRST_IDR_S)

    overrides = _event_overrides(overrides_raw, events, rules)
    cfg = AppConfig(pipeline, model, output, rtsp, channels, Path(base_dir), tracker=tracker, rules=rules,
                    events=events, event_overrides=overrides, media=media)
    _check_media_root(cfg)
    _check_sample_interval(cfg)
    if not events.enabled and cfg._running_rules():
        log.warning("events.enabled is false: the rules of channel(s) %s are not evaluated (no rule engine, "
                    "no rules status, Pipeline.pause_rules returns False)",
                    ", ".join(sorted({cid for cid, _ in cfg._running_rules()})))
    return cfg


def check_url(url: str, where: str, base_dir: Path | str) -> None:
    """Refuse a camera URL that is or looks mistyped. No text here shows any of it: it may hold a password."""
    if not re.match(r"(?i)[a-z][a-z0-9+.-]*://", url):
        # 'rtsp:/...', 'rtsp;//...', 'user:password@cam1/...': taken for a file name, it would show in error texts
        login = url.rpartition("@")[0]
        if ((re.match(r"(?i)\s*(?:rtsp|http)s?\s*(?:[:;]|/[/:])", url) or re.search(r"(?:^/*|//)[^/]*:", login))
                and not os.path.exists(os.path.join(base_dir, url))):
            raise ConfigError(f"{where}: a camera URL starts with rtsp://, rtsps:// or http://")
        if "://" not in url:
            return  # a file
    if url.partition("://")[0].lower() not in _SCHEMES:
        raise ConfigError(f"{where}: unknown kind of address before '://'. A camera URL starts with rtsp://, rtsps:// "
                          f"or http://")
    cut, port_ok = cut_credential(url), True
    # urlsplit refuses a raw '[' in a password, FFmpeg opens such an http URL: http is checked only without a login
    has_login = re.match(r"[^/]*//[^/?#]*@", url)
    if url.lower().startswith(("rtsp://", "rtsps://") if has_login else ("rtsp://", "rtsps://", "http://", "https://")):
        try:
            urlsplit(url).port
        except ValueError:
            port_ok = False
    if "@" not in url and re.match(r"(?i)(?:rtsp|http)s?://[^/?]*#", url):
        port_ok = False  # '#' typed for the '@': a password of digits reads as a port
    hint = ("Write '/', '?', '#', '@' and '=' in a user name or password as %2F, %3F, %23, %40 and %3D. If the '@' "
            "belongs to the path and no password stands in the path before it, give the camera's IP address instead of "
            "its name")
    if cut and (cut[2] or not port_ok):
        raise ConfigError(f"{where}: the user name or password holds a raw '/', '?' or '#', which ends the address "
                          f"there{'' if cut[2] else ', or the port is invalid'}. {hint}")
    if not port_ok:
        raise ConfigError(f"{where}: invalid port. Check also the '@' after the password, and write '[' and ']' in a "
                          f"password as %5B and %5D")
    if cut:
        log.warning("%s: logs and status hide this URL from its address to the path after its last '@'. An '@' follows "
                    "a '/', '?', '#' or a text such as 'pass=', so it may end the user name and password or belong to "
                    "the path. %s", where, hint)


def _tracker_config(section: Any) -> tuple[TrackerConfig, bool]:
    """``tracker:`` section: ``enabled`` (default true) plus any ``TrackerConfig`` key. Returns the
    parameters (also when tracking is off: the rules take the class groups and ``dedup_iou``) and
    whether tracking is on."""
    if section is None:
        return TrackerConfig(), True
    if not isinstance(section, dict):
        raise ConfigError("'tracker' must be a mapping")
    values = dict(section)
    enabled = values.pop("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError(f"tracker.enabled: expected bool, got {enabled!r}")
    try:
        cfg = TrackerConfig.from_mapping(values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(str(exc)) from None
    return cfg, enabled


# Track subjects these rules evaluate (the rest work on detections alone).
def _needs_tracks(rule) -> bool:
    kind = getattr(rule.type, "value", rule.type)
    return kind in ("loitering", "line_crossing") or (kind == "intrusion" and rule.trigger in ("track", "both"))


def _intervals(pipeline: PipelineConfig) -> tuple[float, float]:
    """(sample interval, longest interval between analysed samples): the second is 3 intervals in
    live mode with ``overload_step_down`` (its lowest level), else the sample interval."""
    dt = 1.0 / float(pipeline.sample_fps)
    stepped = pipeline.mode == "live" and pipeline.overload_step_down
    return dt, (_STEP_DOWN_INTERVALS * dt if stepped else dt)


def _check_rules_need_tracks(channel_rules, tracker: TrackerConfig | None, where: str,
                             pipeline: PipelineConfig) -> None:
    track_rules = [r.id for r in channel_rules.enabled_rules if _needs_tracks(r)]
    if not track_rules:
        return
    if tracker is None:
        raise ConfigError(f"{where}: rule(s) {track_rules} need tracks, but the tracker is off (tracker.enabled)")
    needs_steps = [r.id for r in channel_rules.enabled_rules
                   if getattr(r.type, "value", r.type) == "line_crossing"
                   or (getattr(r.type, "value", r.type) == "intrusion" and r.trigger in ("track", "both"))]
    if not needs_steps:
        return
    # The step across an occlusion joins two observations up to lost_buffer_s + 2 sample intervals
    # apart (module docstring); both must still be in the trajectory.
    dt, dt_low = _intervals(pipeline)
    need = tracker.lost_buffer_s + max(2.0, 2.0 * dt)
    if tracker.trajectory_s < need - _EPS_S:
        raise ConfigError(f"{where}: rule(s) {needs_steps} count steps across occlusions, which needs "
                          f"tracker.trajectory_s >= tracker.lost_buffer_s + 2 sample intervals and at least "
                          f"tracker.lost_buffer_s + 2 s ({tracker.trajectory_s:g} < {need:g} at "
                          f"pipeline.sample_fps {pipeline.sample_fps:g})")
    low = tracker.lost_buffer_s + 2.0 * dt_low
    if tracker.trajectory_s < low - _EPS_S:
        log.warning("%s: rule(s) %s count steps across occlusions; at the live step-down rate samples are up to "
                    "%g s apart, which needs tracker.trajectory_s >= %g (it is %g): crossings during an occlusion "
                    "can be missed while the rate is stepped down", where, needs_steps, dt_low, low,
                    tracker.trajectory_s)


def _check_sample_interval(cfg: AppConfig) -> None:
    """Thresholds measured between two observed samples against the sample interval (module
    docstring): ConfigError below one interval, a warning below 1.5 intervals or the step-down
    interval. Checked for every enabled rule of an enabled channel with its effective incident
    settings; each setting is reported once."""
    dt, dt_low = _intervals(cfg.pipeline)
    warn_below = max(_GAP_WARN_INTERVALS * dt, dt_low)
    fps = cfg.pipeline.sample_fps
    found: dict[str, tuple[float, str, list[str]]] = {}  # setting -> (value, what restarts, rules)

    def add(setting: str, value: float, what: str, rule: str) -> None:
        found.setdefault(setting, (value, what, []))[2].append(rule)

    for cid, r in cfg._running_rules():
        kind = getattr(r.type, "value", r.type)
        label = f"{cid}/{r.id}"
        if kind == "intrusion" and r.trigger in ("id_free", "both"):
            add(f"channel {cid} rule {r.id} max_gap_s", r.max_gap_s, "the ID-free hit window", label)
        if kind == "loitering" and r.occupancy:
            add(f"channel {cid} rule {r.id} occupancy_gap_s", r.occupancy_gap_s, "the occupancy timer", label)
        release = cfg.rule_events(cid, r.id).release_s
        if release > 0:
            key = f"{cid}/{r.id}" if f"{cid}/{r.id}" in cfg.event_overrides else r.id
            source = (f"events.rule_overrides.{key}.release_s"
                      if "release_s" in cfg.event_overrides.get(key, {}) else "events.release_s")
            add(source, release, "the release span of an incident", label)
    for setting, (value, what, rules) in found.items():
        if value < dt - _EPS_S:
            raise ConfigError(f"{setting} = {value:g} s is shorter than the sample interval {dt:g} s "
                              f"(pipeline.sample_fps {fps:g}): every observed sample restarts {what}, so it never "
                              f"completes (rules {', '.join(rules)}); set it to at least {_GAP_WARN_INTERVALS * dt:g} s "
                              f"or sample faster")
        if value < warn_below - _EPS_S:
            log.warning("%s = %g s is below %g s (1.5 sample intervals%s): longer gaps between observed samples "
                        "restart %s (rules %s)", setting, value, warn_below,
                        ", or the live step-down interval" if dt_low > dt else "", what, ", ".join(rules))


def _real_media_root(cfg: AppConfig, out_written: Path) -> Path:
    """The media root as the retention sweep reaches it: ``media.dir``, or ``<output.dir>/media`` of
    the output folder ``out_written`` (as written), as a real path."""
    return Path(os.path.realpath(cfg.media.root(Path(os.path.realpath(out_written)))))


def _covers(root: Path, path: Path | str) -> bool:
    """The media root ``root`` (a real path) is ``path`` or a folder above it."""
    p = Path(os.path.realpath(path))
    return p == root or root in p.parents


def _media_root_message(root: Path, problem: str) -> str:
    return (f"media.dir: the media root {root} is {problem}; the retention sweep deletes old .jpg/.mp4 files below "
            "it, so give media a folder of its own (default <output.dir>/media)")


def media_root_conflict(cfg: AppConfig, what: str, written: Path, out_written: Path) -> str | None:
    """The media-root rule for one folder the pipeline makes before the media storage, with its
    missing parents along ``written`` (as written, '..' kept): the ConfigError message when the media
    root (``_real_media_root`` of ``out_written``) is that folder or a folder above it, or is passed
    through on its written path; None when it is neither (or media is off). The one rule of the
    parsing check (``_check_media_root``: the output, status and every possible run folder) and of
    the pipeline, which applies it again to the output and status folders it resolved, before it
    makes them (``Pipeline.__init__``), and to the run folder it chose (``Pipeline._plan_run_dir``)."""
    if cfg.media is None:
        return None
    root = _real_media_root(cfg, out_written)
    written = Path(written)
    if _covers(root, written):
        problem = f"the {what} {os.path.realpath(written)} or a folder above it"
    elif any(_covers(root, parent) for parent in written.parents):
        problem = f"passed through on the way to the {what} {written}"
    else:
        return None
    return _media_root_message(root, problem)


def _check_media_root(cfg: AppConfig) -> None:
    """The retention sweep deletes old media files below the media root (also with capture off), so
    the root must be a folder of its own (module docstring)."""
    if cfg.media is None:
        return
    out_written = cfg.resolve(cfg.output.dir)
    root = _real_media_root(cfg, out_written)
    # The folders Pipeline.__init__ makes before the media storage, as it writes them: the output
    # folder, the status folder (Pipeline.status_path) and with ingest workers the run folder they
    # use (AppConfig.run_folders: configured, <output.dir>/run, or the fallback in every folder the
    # pipeline's tempfile.gettempdir() could pick; it is not called here, as it keeps its first pick
    # for the whole process). Each is made with its missing parents along the written path, which
    # keeps '..', so a root at or above one of them, or on its path, would exist without the empty
    # legal_hold.json.
    folders = [("output folder", out_written),
               ("status folder", cfg.resolve_file(cfg.output.status_path).parent
                if cfg.output.status_path else out_written)]
    if cfg.pipeline.ingest_workers > 0:
        folders += [("run folder", folder) for folder in cfg.run_folders(out_written)]

    problem = None
    if root == Path(root.anchor):
        problem = "the file-system root"
    else:
        try:
            home: Path | None = Path.home()
        except (RuntimeError, KeyError):  # no HOME and no passwd entry
            home = None
        if home is not None and _covers(root, home):
            problem = f"the home folder {home} or a folder above it"
    if problem is not None:
        raise ConfigError(_media_root_message(root, problem))
    for what, written in folders:
        message = media_root_conflict(cfg, what, written, out_written)
        if message is not None:
            raise ConfigError(message)
    for ch in cfg.channels:
        if "://" not in ch.url and _covers(root, ch.url):
            raise ConfigError(_media_root_message(root, f"a folder above the source of channel {ch.id}"))


def _event_overrides(raw: Any, events, rules: dict[str, Any]) -> dict[str, dict]:
    """``events.rule_overrides``: {rule id or "<channel>/<rule id>": {incident key: value}}, each
    validated against ``EventsConfig.override``; every key must name a configured rule."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("events.rule_overrides must be a mapping")
    rule_ids = {r.id for cr in rules.values() for r in cr.rules}
    out: dict[str, dict] = {}
    for key, values in raw.items():
        where = f"events.rule_overrides.{key}"
        if not isinstance(key, str) or not key:
            raise ConfigError("events.rule_overrides: keys are rule ids or '<channel>/<rule id>'")
        ch, _, rid = key.rpartition("/")
        if ch:
            if ch not in rules or rid not in {r.id for r in rules[ch].rules}:
                raise ConfigError(f"{where}: no rule {rid!r} on channel {ch!r}")
        elif rid not in rule_ids:
            raise ConfigError(f"{where}: no rule {rid!r} on any channel")
        if not isinstance(values, dict):
            raise ConfigError(f"{where} must be a mapping")
        try:
            events.override(values)
        except ConfigError as exc:
            raise ConfigError(f"{where}: {exc}") from None
        out[key] = dict(values)
    return out


def _parse_wall_ns(text: str, where: str = "video_start") -> int:
    """ISO 8601 date and time with a UTC offset -> Unix ns."""
    try:
        t = _dt.datetime.fromisoformat(text.strip())
    except (TypeError, ValueError):
        raise ConfigError(f"{where}: expected an ISO 8601 time such as 2027-01-04T21:59:00+09:00") from None
    if t.tzinfo is None:
        raise ConfigError(f"{where}: give the UTC offset (e.g. +09:00), the zone is not implied")
    delta = t - _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1000


def load_config(path: str | os.PathLike) -> AppConfig:
    p = Path(path)
    try:
        with p.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except OSError:
        raise
    except Exception as exc:  # also bytes that are no UTF-8, a date that does not exist, a wrong tag or too many levels
        raise ConfigError(f"{p} is not a valid YAML text: {exc}") from None
    return parse_config(raw, base_dir=p.resolve().parent)
