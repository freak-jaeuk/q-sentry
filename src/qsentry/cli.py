"""Command line: run, probe, selftest, bench, eval.

Importing this module loads no third-party package (only the standard library and
``qsentry.common.masking``/``logging_setup``), and the ``eval`` route sets up logging without PyAV:
``qsentry eval`` (and ``python -m qsentry eval``) is the same stdlib-only tool as
``python -m qsentry.eval`` (17장). The product's dependencies (PyYAML, numpy, PyAV, OpenVINO) are
imported by the other commands, inside them.

Passwords: every user of a computer can read the command line of a running program. So ``run`` reads
the camera addresses from its config, and ``probe`` from a config or from standard input: it refuses an
address with a password as an argument, and so does ``selftest``.

Exit codes: 0 done, 1 an unexpected error, 2 a bad argument or config (also an unknown
``--log-level``, an output, status or run folder refused at start, and for ``bench`` a
``--json-out`` file it may not write), 130 Ctrl-C before the pipeline has started (``run`` and
``bench`` turn SIGINT/SIGTERM into a clean stop once it has). ``run`` then exits by mode (P2D-16,
``run_exit``): in video-clock mode ``EXIT_ALL_CHANNELS_FAILED`` (3) when every channel ended
'failed', ``EXIT_INCOMPLETE`` (4) when the run is otherwise incomplete (a channel that did not end
'finished', also one cut by a signal or ``--duration``, or lines lost, write errors or unemitted
results in status.json's server block), else 0; in live mode 3 when any channel ended 'failed',
else 0 (a stop by a signal or ``--duration`` is 0). With 3 or 4, stderr names every failed or
incomplete channel with its masked last error, then one summary line. ``eval`` keeps its own codes
(0 done, 1 gate failed, 2 bad input, 3 internal error); ``probe`` and ``selftest`` give 1 for a
source they cannot open or a failed check.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from .common.logging_setup import LOG_LEVELS, setup_logging
from .common.masking import mask_text, mask_url, register_url_secrets, safe_exc

if TYPE_CHECKING:  # pragma: no cover
    from .common.config import AppConfig

log = logging.getLogger("qsentry")

# 'run' (P2D-16; 1 is an unexpected error, 2 a config error, 130 Ctrl-C):
# 3: every channel ended 'failed' (a channel can fail after analysing part of its input); in live
#    mode already one channel that ended 'failed'.
EXIT_ALL_CHANNELS_FAILED = 3
# 4 (video-clock mode only): not every channel ended 'finished', or results or event lines were lost,
#    writes failed or results were left unemitted. The outputs do not cover the whole input.
EXIT_INCOMPLETE = 4
# status.json server counters that make a video-clock run incomplete, in the order of the summary line.
_INCOMPLETE_COUNTERS = (("results_lines_lost", "results lines lost"), ("results_write_errors", "results write errors"),
                        ("events_lines_lost", "events lines lost"), ("events_write_errors", "events write errors"),
                        ("results_unemitted", "results unemitted"))
# Why 'probe' and 'selftest' do not open an address that is given as an argument
_SECRET_ARGUMENT = ("not opened: this address holds, or looks as if it holds, a user name, a password or a key, and every "
                    "user of this computer can read the command line of a running program. ")


def __getattr__(name: str):
    # DEFAULT_MANIFEST: the same packaged default as a config file that leaves model.manifest out
    # (run, selftest, bench). Resolved on first use, so that importing the CLI stays stdlib-only.
    if name == "DEFAULT_MANIFEST":
        from .common.config import DEFAULT_MANIFEST

        return str(DEFAULT_MANIFEST)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _print_json(obj) -> None:
    print(mask_text(json.dumps(obj, ensure_ascii=False, indent=1)))


def _summary(status: dict) -> str:
    lines = [f"mode={status['mode']} layout={status.get('layout', 'single')} elapsed={status['elapsed_s']}s "
             f"cpu={status['process_cpu_s']}s (avg {status['cpu_cores_avg']} cores of {status['allowed_cpus']}) "
             f"model={status['model']['model_id']} precision={status['model']['precision_effective']} "
             f"tracker={'on' if status.get('tracker') else 'off'}"]
    rules_on = any(c.get("events") is not None for c in status["channels"])
    head = (f"{'channel':<12}{'E':>7}{'D':>7}{'S':>6}{'P':>6}{'late':>6}{'drop':>6}{'p50ms':>8}{'p95ms':>8}"
            f"{'p99ms':>8}{'trk ms':>8}")
    if rules_on:
        head += f"{'rule ms':>8}{'cand':>6}{'alarm':>6}"
    lines.append(head + "  status / analysis")
    for c in status["channels"]:
        lat = c["latency_ms"]
        trk = c.get("track_ms") or {}
        dropped = c["dropped_age"] + c["dropped_no_slot"] + c["dropped_rate"] + c.get("dropped_transport", 0)
        row = (f"{c['channel_id']:<12}{c['packets']:>7}{c['frames_decoded']:>7}{c['samples']:>6}{c['in_deadline']:>6}"
               f"{c['late']:>6}{dropped:>6}"
               f"{lat.get('p50', '-'):>8}{lat.get('p95', '-'):>8}{lat.get('p99', '-'):>8}{trk.get('p50', '-'):>8}")
        if rules_on:
            ev = c.get("events") or {}
            rules_ms = (c.get("rules_ms") or {}).get("p50", "-")
            row += f"{rules_ms:>8}{ev.get('candidates', '-'):>6}{ev.get('alarms', '-'):>6}"
        lines.append(row + f"  {c['status']} / {c['analysis_state']}")
    if status.get("events"):
        tot = status["events"].get("totals", {})
        lines.append(f"events: {tot.get('alarms', 0)} alarm(s), {tot.get('candidates', 0)} candidate(s), "
                     f"{tot.get('incidents_opened', 0)} incident(s); files: {_event_files(status)}")
    media = status.get("media")
    if media and media.get("layout") == "off":  # no media service: the retention sweep still runs
        lines.append(f"media: off (retention only) root={media.get('root')} "
                     f"deleted={(media.get('retention') or {}).get('deleted', 0)}")
    elif media:
        src = media.get("proxy") or media
        lines.append(f"media: root={media.get('root')} requests={src.get('requests', 0)} "
                     + ("" if media.get("proxy") else f"snapshots={media.get('snapshots_complete', 0)} "
                        f"clips complete/truncated/failed={media.get('clips_complete', 0)}/"
                        f"{media.get('clips_truncated', 0)}/{media.get('clips_failed', 0)}"))
    for w in status.get("workers") or []:
        lines.append(f"worker {w['worker']}: pid={w['pid']} state={w['state']} restarts={w['restarts']} "
                     f"cpu={w['cpu_s']}s rss={w['rss_mb']}MB channels={','.join(w['channels'])}")
    return "\n".join(lines)


def _event_files(status: dict) -> str:
    files = ((status.get("events") or {}).get("files") or {})
    return ", ".join(str((files.get(k) or {}).get("file")) for k in ("events", "candidates"))


def _run_pipeline(cfg: AppConfig, duration: float | None) -> dict:
    from .app import Pipeline

    pipeline = Pipeline(cfg)
    stop_requested = {"flag": False}

    def _on_signal(signum, _frame):
        # Once only: Event.set() takes a lock, and a second signal that comes while this thread is inside it (here
        # or in stop() below) would wait for that lock for ever.
        if not stop_requested["flag"]:
            stop_requested["flag"] = True
            pipeline.stop_event.set()

    old = {s: signal.signal(s, _on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        pipeline.start()
        pipeline.wait(duration)
    finally:
        stop_requested["flag"] = True  # stop() sets the event itself
        pipeline.stop()
        for s, h in old.items():
            signal.signal(s, h)
    status = pipeline.status()
    status["output_dir"] = str(pipeline.out_dir)
    status["status_path"] = str(pipeline.status_path)  # output.status_path may put it elsewhere
    return status


def all_channels_failed(status: dict) -> list[dict]:
    """The channel entries of a final status when every channel ended ``failed``, else []."""
    channels = status.get("channels") or []
    return list(channels) if channels and all(c.get("status") == "failed" for c in channels) else []


def _channel_line(c: dict) -> str:
    return f"channel {c.get('channel_id')} {c.get('status')}: {mask_text(str(c.get('last_error') or 'no error text'))}"


def run_exit(status: dict) -> tuple[int, list[str]]:
    """Exit code of ``run`` from the final status (P2D-16) and the stderr lines that go with it.

    Video-clock mode: 3 when every channel ended 'failed'; else 4 when a channel did not end
    'finished' or a server counter of ``_INCOMPLETE_COUNTERS`` is above 0 (an absent key reads 0);
    else 0. Live mode: 3 when at least one channel ended 'failed', else 0. With 3 or 4: one line per
    failed or incomplete channel (status order), then one summary line naming status.json."""
    channels = list(status.get("channels") or [])
    n = len(channels)
    failed = [c for c in channels if c.get("status") == "failed"]
    where = f"details in {status.get('status_path')}"
    if failed and len(failed) == n:
        return EXIT_ALL_CHANNELS_FAILED, ([_channel_line(c) for c in failed]
                                          + [f"run: every channel failed (exit {EXIT_ALL_CHANNELS_FAILED}); {where}"])
    if status.get("mode") == "live":
        if not failed:
            return 0, []
        return EXIT_ALL_CHANNELS_FAILED, ([_channel_line(c) for c in failed]
                                          + [f"run: {len(failed)} of {n} channel(s) failed "
                                             f"(exit {EXIT_ALL_CHANNELS_FAILED}); {where}"])
    unfinished = [c for c in channels if c.get("status") != "finished"]
    reasons = [f"{len(unfinished)} of {n} channel(s) not finished"] if unfinished else []
    server = status.get("server") or {}
    for key, label in _INCOMPLETE_COUNTERS:
        value = int(server.get(key) or 0)
        if value > 0:
            reasons.append(f"{label} {value}")
    if not reasons:
        return 0, []
    return EXIT_INCOMPLETE, ([_channel_line(c) for c in unfinished]
                             + [f"run: incomplete (exit {EXIT_INCOMPLETE}): {', '.join(reasons)}; {where}"])


def cmd_run(args) -> int:
    from .common.config import ConfigError, load_config

    try:
        cfg = load_config(args.config)
    except (ConfigError, OSError) as exc:
        print(f"config error: {mask_text(str(exc))}", file=sys.stderr)
        return 2
    try:
        status = _run_pipeline(cfg, args.duration)
    except ConfigError as exc:  # a refused output, status or run folder (P2D-10, P2D-13)
        print(f"config error: {mask_text(str(exc))}", file=sys.stderr)
        return 2
    print(_summary(status))
    results = (status.get("results") or {}).get("file")
    print(f"results: {status['output_dir']}/{results or '(off)'}  status: {status['status_path']}")
    # A script must not read failed or cut outputs as 'no alarms' (P2D-16).
    code, lines = run_exit(status)
    for text in lines:
        print(text, file=sys.stderr)
    return code


def _read_address() -> str:
    """The address for ``probe -``: a line of standard input. What is typed on a terminal is not shown."""
    text = ""
    if sys.stdin is not None and sys.stdin.isatty():
        import warnings
        from getpass import GetPassWarning, getpass

        from .common.config import ConfigError

        try:
            with warnings.catch_warnings():  # it only warns before it reads with the echo on
                warnings.simplefilter("error", GetPassWarning)
                text = getpass("camera address (not shown): ")
        except GetPassWarning:
            raise ConfigError("this terminal would show the address while it is typed. Give it through a pipe, or the "
                              "config with -c") from None
        except EOFError:
            pass
    elif sys.stdin is not None:  # None: started with a closed standard input
        text = sys.stdin.readline()
    return text.lstrip("\ufeff").strip()  # (Windows editors may begin a file with that mark)


def _probe_source(args) -> tuple[str, float, bool]:
    """(address, seconds to wait, whether the config plays it like a file) of ``probe``. ConfigError for a
    wrong or refused address."""
    from .common.config import MAX_TIMEOUT_S, ConfigError, RtspConfig, check_url, load_config

    if args.timeout is not None and not 0 < args.timeout <= MAX_TIMEOUT_S:  # also nan
        raise ConfigError(f"--timeout: seconds above 0, at most {MAX_TIMEOUT_S:.0f}")
    if (args.url is None) == (args.config is None) or (args.channel is not None and args.config is None):
        raise ConfigError("give either an address ('-': read it from standard input) or --config, "
                          "with --channel if it has more than one")
    if args.config is not None:
        cfg = load_config(args.config)
        found = [ch for ch in cfg.channels if (ch.enabled if args.channel is None else ch.id == args.channel)]
        if len(found) != 1:
            raise ConfigError(f"--channel: choose one of {', '.join(ch.id for ch in cfg.channels)}")
        return (found[0].url, cfg.rtsp.timeout_s if args.timeout is None else args.timeout,
                not found[0].is_camera(cfg.pipeline.mode == "live"))
    url = args.url
    if url == "-":
        try:
            url = _read_address()
        except UnicodeDecodeError:
            raise ConfigError("the address on standard input is not valid text in this terminal's encoding") from None
        if not url:
            raise ConfigError("no address on standard input")
        register_url_secrets(url)  # before any text about it
    elif mask_url(url) != url:
        raise ConfigError(_SECRET_ARGUMENT + "Give it in one of these ways:\n"
                          "  python3 -m qsentry probe -                        then type or paste it (it is not shown)\n"
                          "  python3 -m qsentry probe -c CONFIG --channel ID   the address in a config file\n"
                          "Through 'ssh HOST ...' or 'docker exec -i ...' what you type is shown, unless you add their option -t\n"
                          "Your shell may have kept this command in its history")
    check_url(url, "url", ".")
    return url, RtspConfig().timeout_s if args.timeout is None else args.timeout, False


def cmd_probe(args) -> int:
    """Open a stream, print what was found, and measure the GOP (MUST-01 AC5)."""
    from .common.config import ConfigError

    try:
        source = _probe_source(args)
    except (ConfigError, OSError) as exc:
        print(mask_text(str(exc)), file=sys.stderr)
        return 2
    # While FFmpeg waits for a camera it asks the clock in ingest.source, and PyAV drops what a signal handler
    # raises there: Ctrl-C would do nothing. (Not while the address is typed: getpass must show the typing again.)
    ctrl_c = (threading.current_thread() is threading.main_thread()
              and signal.getsignal(signal.SIGINT) is signal.default_int_handler)
    if ctrl_c:
        signal.signal(signal.SIGINT, lambda *_: os._exit(130))
    try:
        return _probe(*source, args.gop_seconds)
    finally:
        if ctrl_c:
            signal.signal(signal.SIGINT, signal.default_int_handler)


def _probe(url: str, timeout_s: float, ended_ok: bool, gop_seconds: float) -> int:
    import av

    from .common.config import ChannelConfig
    from .ingest.decoder import SoftwareDecoder
    from .ingest.source import GopMeter, SourceError, open_segment

    camera, quiet = ChannelConfig("probe", url).is_camera(live=True), threading.Event()
    for last in (False, True):
        try:
            seg = open_segment(url, 0, timeout_s, camera=camera, ended_ok=ended_ok, quiet=quiet)
            break
        except SourceError as exc:
            if last or not quiet.is_set():
                print(str(exc), file=sys.stderr)
                return 1
        # It sends few pictures, so it was opened twice, and refused the second time: it may serve one client only and
        # not have noticed yet that the first connection is gone
        time.sleep(timeout_s)
    gop = GopMeter()
    try:
        tb = float(seg.time_base)
        decoder = SoftwareDecoder(seg.stream)
        deadline = time.monotonic() + gop_seconds
        # Pictures without timestamps that FFmpeg had read while opening come at once: when they arrived is not
        # known, so they count for the frames of a GOP, but not for its time. A computer that is busy can hold
        # one up as if it had been waited for: the interval after it is too short, but not the next one
        keys, enough = 0, 3 if seg.untimed else 2
        try:
            for pkt in seg.packets():
                timed = not seg.untimed or (seg.t_wait is not None and time.monotonic_ns() - seg.t_wait > 5_000_000)
                ts = pkt.pts if pkt.pts is not None else pkt.dts
                gop.on_packet(bool(pkt.is_keyframe), ts * tb if timed and ts is not None else None)
                keys += timed and bool(pkt.is_keyframe)
                if gop.keyframes and not seg.probe.width and decoder.decode(pkt):
                    seg.update_probe()
                if (keys >= enough and gop.gop_s is not None) or time.monotonic() >= deadline:
                    break
        except (av.error.FFmpegError, OSError) as exc:
            print(f"reading for the GOP failed: {safe_exc(exc)}", file=sys.stderr)
        _print_json({"url": seg.safe_url, "probe": {**seg.probe.as_dict(), **gop.as_dict()}})
    finally:
        seg.close()
    return 0


def cmd_selftest(args) -> int:
    """ISA and precision, manifest integrity, model compile + one inference, decoder self-test."""
    from .common.config import ConfigError, check_url

    try:
        for option, given in (("--clip", args.clip or ""), ("--image", args.image or "")):
            # (FFmpeg opens 'rtsp:/user:password@...' and 'cache:http:/...?password=...' too)
            if mask_url(given) != given and not os.path.exists(given):
                raise ConfigError(_SECRET_ARGUMENT + "Give a file that exists")
            check_url(given, option, ".")
    except ConfigError as exc:
        print(mask_text(str(exc)), file=sys.stderr)
        return 2
    import numpy as np

    from .common.clock import LiveClock
    from .common.types import ResizeMode, SampleMeta
    from .infer.adapters import make_adapter
    from .infer.manifest import load_manifest
    from .infer.precision import choose_precision, isa_summary
    from .infer.runtime import OpenVINODetector
    from .ingest.decoder import SoftwareDecoder
    from .ingest.resize import Resizer

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    report: dict = {"isa": isa_summary(), "precision_auto": choose_precision("auto"),
                    "allowed_cpus": len(os.sched_getaffinity(0))}
    ok = True
    manifest = load_manifest(args.manifest)
    report["manifest"] = {"model": manifest.full_id, "sha256": manifest.sha256, "verified": True}
    adapter = make_adapter(manifest)
    clock = LiveClock()
    det = OpenVINODetector(manifest, adapter, clock_for=lambda m: clock, precision=args.precision)
    try:
        report["model"] = det.describe()
        h, w = manifest.preprocess.size_hw
        resizer = Resizer(w, h, manifest.preprocess.resize, manifest.preprocess.interpolation)

        if args.image:
            import av

            with av.open(args.image) as c:
                frame = next(c.decode(video=0))
            buf = np.empty((h, w, 3), np.uint8)
            info = resizer.resize_into(frame, buf)
            meta = SampleMeta("selftest", 0, 0, 0, 0.0, 0, 0, "recv", 0, info)
            t0 = time.perf_counter()
            dets = det.infer_sync(buf, meta)
            report["image"] = {"path": args.image, "detections": len(dets), "infer_ms": round((time.perf_counter() - t0) * 1e3, 2),
                               "classes": {int(c): int((dets.classes == c).sum()) for c in np.unique(dets.classes)}}
    finally:
        det.close()  # its request queue and compiled model (design 10장 30)
    if args.clip:
        import av

        with av.open(args.clip) as c:
            stream = c.streams.video[0]
            dec = SoftwareDecoder(stream)
            for pkt in c.demux(stream):
                if pkt.size == 0:
                    continue
                dec.decode(pkt)
                if dec.monitor.done:
                    break
            st = dec.describe()
        report["decoder_selftest"] = {"clip": args.clip, **st}
        ok = ok and bool(st["passed"])
    report["ok"] = ok
    _print_json(report)
    return 0 if ok else 1


def synthetic_rules(n_zones: int, dwell_s: float = 10.0) -> dict:
    """``--rules N`` of ``bench``: N zones in a grid over the frame (columns of two rows), a vertical
    line through each, and 3 rules per zone: ID-free intrusion, loitering (``dwell_s``) and a line
    crossing. For cost measurements; the zones mean nothing for the scene."""
    cols = max(1, (n_zones + 1) // 2)
    rows = 1 if n_zones == 1 else 2
    zones, lines, rules = [], [], []
    for k in range(n_zones):
        cx, cy = k % cols, k // cols
        x0, x1 = round(cx / cols + 0.005, 4), round((cx + 1) / cols - 0.005, 4)
        y0, y1 = round(cy / rows + 0.005, 4), round((cy + 1) / rows - 0.005, 4)
        zones.append({"id": f"z{k}", "polygon": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]})
        xm = round((x0 + x1) / 2, 4)
        lines.append({"id": f"l{k}", "points": [[xm, y0], [xm, y1]]})
        rules += [{"id": f"intr{k}", "type": "intrusion", "zone": f"z{k}"},
                  {"id": f"loit{k}", "type": "loitering", "zone": f"z{k}", "dwell_s": dwell_s},
                  {"id": f"cross{k}", "type": "line_crossing", "line": f"l{k}"}]
    return {"zones": zones, "lines": lines, "rules": rules}


def stagger_schedules(n_channels: int, first_s: float, step_s: float = 3.0, startup_s: float = 8.0) -> dict:
    """``--rules-stagger``: one schedule per channel that arms its rules ``first_s + k * step_s``
    seconds after the start (about ``startup_s`` after now, for the model compile), for an hour, so
    that alarms spread over the run (live mode; Asia/Seoul like the rule schedules)."""
    import datetime as dt

    from .rules.schedule import DEFAULT_TZ

    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(DEFAULT_TZ)
    except Exception:  # no tzdata: the rules fall back to fixed UTC+9 as well
        tz = dt.timezone(dt.timedelta(hours=9))
    t0 = dt.datetime.now(tz) + dt.timedelta(seconds=startup_s)
    out = {}
    for k in range(n_channels):
        arm = t0 + dt.timedelta(seconds=first_s + k * step_s)
        out[f"bench{k:02d}"] = {"daily": [f"{arm:%H:%M:%S}-{arm + dt.timedelta(hours=1):%H:%M:%S}"]}
    return out


def cmd_bench(args) -> int:
    from .common.config import ConfigError, parse_config

    channels = []
    rules = synthetic_rules(args.rules, args.rules_dwell) if args.rules > 0 else {}
    schedules = stagger_schedules(args.channels, args.rules_stagger) if args.rules > 0 and args.rules_stagger else None
    if schedules is not None and args.mode != "live":
        print("--rules-stagger needs --mode live (schedules follow the wall clock)", file=sys.stderr)
        return 2
    for i in range(args.channels):
        ch_rules = rules
        if schedules is not None:
            ch_rules = {**rules, "rules": [{**r, "schedule": f"bench{i:02d}"} for r in rules["rules"]]}
        ch = {"id": f"bench{i:02d}", "url": str(Path(args.clip).resolve()), **ch_rules}
        if args.mode == "video":
            ch["pacing"] = "asap"
        else:
            ch["loop"] = True
        channels.append(ch)
    raw = {
        "pipeline": {"mode": args.mode, "ingest_workers": args.workers},
        "model": {"manifest": str(Path(args.manifest).resolve()), "precision": args.precision},
        "output": {"dir": str(Path(args.out).resolve()), "include_perf": True, "status_interval_s": 5},
        "tracker": {"enabled": not args.no_track},
        "media": {"enabled": bool(args.media)},
        "channels": channels,
    }
    if schedules is not None:
        raw["schedules"] = schedules
    try:
        cfg = parse_config(raw, base_dir=Path.cwd())
        status = _run_pipeline(cfg, None if args.mode == "video" else args.seconds)
    except ConfigError as exc:  # also a refused output or run folder (P2D-10, P2D-13)
        print(f"config error: {mask_text(str(exc))}", file=sys.stderr)
        return 2
    print(_summary(status))
    if args.json_out:  # a new file 0640, never through a link or into a FIFO (P2D-10)
        from .common.safe_files import write_new_file

        try:
            write_new_file(args.json_out, mask_text(json.dumps(status, ensure_ascii=False, indent=1)).encode("utf-8"))
        except OSError as exc:
            print(f"cannot write --json-out {mask_text(str(args.json_out))}: {safe_exc(exc)}", file=sys.stderr)
            return 2
    if args.workers:
        import resource

        ru = resource.getrusage(resource.RUSAGE_CHILDREN)  # exact for the reaped worker processes
        print(f"ingest worker processes, CPU from getrusage(RUSAGE_CHILDREN): {ru.ru_utime + ru.ru_stime:.2f} s")
    return 0


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # quotes an argument it does not expect there, for example a camera URL
        super().error(mask_text(message))


def build_parser() -> argparse.ArgumentParser:
    from .common.config import DEFAULT_MANIFEST

    manifest = str(DEFAULT_MANIFEST)
    p = _Parser(prog="qsentry", description="Q-SENTRY CCTV analytics pipeline (development version)")
    p.add_argument("--log-level", default="INFO", type=str.upper, choices=LOG_LEVELS, metavar="LEVEL",
                   help=f"one of {', '.join(LOG_LEVELS)} (any case; default INFO)")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the pipeline from a YAML config")
    r.add_argument("-c", "--config", required=True)
    r.add_argument("--duration", type=float, default=None, help="stop after N seconds (default: until done or SIGINT)")
    r.set_defaults(func=cmd_run)

    pr = sub.add_parser("probe", help="open a stream or file and print what was found")
    pr.add_argument("url", nargs="?", metavar="address",
                    help="address or file; '-' reads the address from standard input and does not show it (through ssh only "
                         "with -t, through docker exec only with -it). An address with a password is refused here, because "
                         "every user can read a command line")
    pr.add_argument("-c", "--config", help="probe a channel of this config")
    pr.add_argument("--channel", metavar="ID", help="which channel of the config (not needed if only one is enabled)")
    pr.add_argument("--timeout", type=float, default=None,
                    help="seconds to wait for the camera (default 5, or rtsp.timeout_s of the config)")
    pr.add_argument("--gop-seconds", type=float, default=10.0, help="read at most this long to measure the GOP")
    pr.set_defaults(func=cmd_probe)

    s = sub.add_parser("selftest", help="ISA, precision, model integrity, one inference, decoder delay")
    s.add_argument("--manifest", default=manifest)
    s.add_argument("--precision", default="auto", choices=["auto", "bf16", "f32"])
    s.add_argument("--image", help="image for one inference")
    s.add_argument("--clip", help="clip for the decoder-delay self-test")
    s.set_defaults(func=cmd_selftest)

    b = sub.add_parser("bench", help="N channels from one clip; prints E/D/S/P and latency")
    b.add_argument("--clip", required=True)
    b.add_argument("--channels", type=int, default=4)
    b.add_argument("--seconds", type=float, default=30.0)
    b.add_argument("--mode", choices=["live", "video"], default="live")
    b.add_argument("--manifest", default=manifest)
    b.add_argument("--precision", default="auto", choices=["auto", "bf16", "f32"])
    b.add_argument("--out", default="out/bench")
    b.add_argument("--workers", type=int, default=0, help="ingest worker processes (0 = single process)")
    b.add_argument("--no-track", action="store_true", help="run without the tracker")
    b.add_argument("--rules", type=int, default=0, metavar="N",
                   help="synthetic rule set per channel: N zones x 3 rules (intrusion, loitering, line crossing)")
    b.add_argument("--rules-dwell", type=float, default=10.0, help="loitering T of the synthetic rules (s)")
    b.add_argument("--rules-stagger", type=float, default=0.0, metavar="S",
                   help="live mode: arm channel k's rules S + 3k s after the start (alarms spread over the run)")
    b.add_argument("--media", action="store_true",
                   help="with --rules: a snapshot and a clip for the first alarm of each incident, and for a "
                        "re-notification only new evidence (a snapshot of an evidence sample the incident has none "
                        "of; a clip when it lies outside the incident's clips)")
    b.add_argument("--json-out", help="also write the final status here")
    b.set_defaults(func=cmd_bench)

    e = sub.add_parser("eval", add_help=False, help="event-level evaluation against ground truth (qsentry.eval)")
    e.add_argument("eval_args", nargs=argparse.REMAINDER, help="arguments of python -m qsentry.eval (see --help)")
    e.set_defaults(func=cmd_eval)
    return p


def cmd_eval(args) -> int:
    """``qsentry eval ...`` = ``python -m qsentry.eval ...`` (exit 0 done, 1 gate failed, 2 bad input, 3 bug)."""
    from .eval.cli import main as eval_main

    return eval_main(list(args.eval_args))


def _is_log_level_option(name: str) -> bool:
    """``--log-level`` or a prefix of it that argparse accepts as its abbreviation (``--log``)."""
    return len(name) > 2 and "--log-level".startswith(name)


def _eval_argv(argv: list[str]) -> tuple[str, list[str]] | None:
    """(log level as given, arguments) when the command is ``eval``: its options go to qsentry.eval
    as they are (argparse would take them for options of this parser). Only ``--log-level`` (also
    ``--log-level=X`` and argparse's abbreviations) may come before ``eval``; anything else, such as
    ``--log-levelX``, is left to argparse, which rejects it."""
    level, i = "INFO", 0
    while i < len(argv):
        name, eq, value = argv[i].partition("=")
        if not _is_log_level_option(name):
            break
        if eq:
            level, i = value, i + 1
        elif i + 1 < len(argv):
            level, i = argv[i + 1], i + 2
        else:
            return None  # '--log-level' without its value: argparse reports it
    if i < len(argv) and argv[i] == "eval":
        return level, argv[i + 1:]
    return None


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    for arg in argv:
        register_url_secrets(arg)
    ev = _eval_argv(argv)
    if ev is not None:
        level = ev[0].upper()
        if level not in LOG_LEVELS:  # a bad argument (2), never Python's 1, which eval uses for 'gate failed'
            print(f"qsentry: error: argument --log-level: invalid choice: {mask_text(repr(ev[0]))} "
                  f"(choose from {', '.join(LOG_LEVELS)})", file=sys.stderr)
            return 2
        setup_logging(level, ffmpeg_level=None)  # the evaluation harness never loads PyAV (17장)
        from .eval.cli import main as eval_main

        return eval_main(ev[1])
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        log.error("%s", safe_exc(exc))
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
