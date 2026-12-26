"""Command line of the evaluation harness::

    python -m qsentry.eval --gt gt.json --events events.jsonl [--candidates candidates.jsonl]
        [--status status.json] [--map [RUN:]CHANNEL=CLIP ...] [--out report.json] [--window -2,10]
        [--iou 0.3] [--gate | --strict] [--fa-target 0.0125|none] [--ac5-gate on|none]
        [--types TYPE ...] [--direction LINE=a_to_b|b_to_a ...] [--skip-bad-lines]

Several runs: give several events files (and as many candidates files and status files, in the
same order); RUN in ``--map`` is the 1-based position of the events file. The readable tables go to
stdout, the JSON report to ``--out``. Exit status: 0 done, 1 a gate failed (only with ``--gate``
or ``--strict``), 2 invalid input or arguments (the message names the file, line or JSON path) or
an ``--out`` that cannot be written, 3 an internal error (a bug; the masked traceback goes to
stderr). Python's own status for an uncaught exception would be 1, which a CI script would read as
a failed gate.

Gates of ``--gate``: AC5 per type, FA/ch·h per type and for all types together ("all"; both
dropped by ``--fa-target none``) and specificity per type (only with ``--specificity-target``);
``--gate`` fails on a "fail" only (an "insufficient" or "n/a" verdict exits 0). ``--ac5-gate none``
drops the AC5 gate (its verdicts stay in the report): for a GT file of event-free footage only,
judged on FA/ch·h, where any false alarm would fail AC5 for want of positives. Keep AC5 data
(positives and hard negatives) and long event-free footage in separate GT files and runs of the
tool. ``--types`` gives configured rule types a row and an FA verdict even without data ("all"
is no type: it names the all-types total).

``--strict`` (implies the gate; it decides when ``--gate`` is given too) fails unless every gate
switched on reads "pass", and, when an FA/ch·h or specificity gate entry is judged on normal clips
(specificity is per type: without an evaluated type it has no entry), unless ``--status`` proves
their exposure (every normal clip's channel ended "finished"). Without
``--status`` the declared ``duration_s`` of the normal clips counts in full and a strict "pass" of
these gates reads "insufficient". The split workflow: the AC5 file with ``--strict --fa-target
none`` (``--types`` only for types it has positives for), the event-free file with ``--strict
--ac5-gate none --status ... --types <every configured type>``. hard_negatives ("unverified") is
never judged.

``--status``: the status.json of each run (one per events file): a normal clip counts the part its
channel analysed (``rules.observed / analysis_fps``) from ``start_s``. ``--direction LINE=DIR``:
the run alarms one crossing direction on LINE; the line_crossing GT events of the other direction
on that line are dropped before matching (every one on LINE must record its ``direction``).

``--out`` is created with mode 0640 (the umask can only narrow it) and never through a symbolic
link, a FIFO, another user's file or a file with other hard links (exit 2, the target untouched);
an existing own file keeps its mode. Only a regular file is written, so ``/dev/stdout`` (a link)
and ``/dev/null`` exit 2 too: leave ``--out`` out when no report file is wanted.

Every string of the report is masked (``mask_text``) before the JSON is written: masking the
finished JSON text could cut a ``\\"`` escape and leave an invalid file.
"""

from __future__ import annotations

import argparse
import errno
import json
import math
import os
import re
import stat
import sys
import traceback
from typing import Any, Sequence

from ..common.masking import mask_text, register_url_secrets, safe_exc
from .gt import DIRECTIONS, ID_RE, TYPE_KEY_TEXT, GtError, is_type_key, load_gt
from .inputs import MAX_BAD_LISTED, InputError, read_run, read_status
from .matching import PROFILES, EvalConfig, Targets, evaluate, parse_mapping
from .report import build_report, format_text

_NEGATIVE_VALUE = re.compile(r"^-\.?\d")
_TAKES_SIGNED = ("--window",)
OUT_MODE = 0o640  # a new --out file (the umask can only narrow it; decision P2D-10)
_OUT_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC  # never O_TRUNC here


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # usage errors exit with 2 like invalid input
        self.print_usage(sys.stderr)
        raise _UsageError(message)


class _UsageError(Exception):
    pass


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="python -m qsentry.eval", description="Event-level evaluation (analysis 8.3, MUST-13 AC3).")
    p.add_argument("--gt", required=True, help="ground-truth JSON (format: qsentry.eval.gt)")
    p.add_argument("--events", required=True, nargs="+", action="extend", metavar="EVENTS_JSONL",
                   help="events.jsonl of one or more runs")
    p.add_argument("--candidates", nargs="+", action="extend", default=[], metavar="CANDIDATES_JSONL",
                   help="candidates.jsonl of the same runs, in the same order (for the FNs suppressed or merged "
                        "into an alarm, MUST-05 AC2)")
    p.add_argument("--status", nargs="+", action="extend", default=[], metavar="STATUS_JSON",
                   help="status.json of the same runs, in the same order: normal clips count the part their "
                        "channel analysed (default: the declared duration_s)")
    p.add_argument("--map", nargs="+", action="extend", default=[], metavar="[RUN:]CHANNEL=CLIP",
                   help="run channel to GT clip channel (default: the same id)")
    p.add_argument("--out", help="write the JSON report to this regular file (created 0640)")
    p.add_argument("--window", default="-2,10", help="matching window around t_on, 'before,after' seconds (-2,10)")
    p.add_argument("--iou", type=float, default=0.3, help="IoU threshold of the person box test (0.3)")
    p.add_argument("--box-hold", type=float, default=0.5, help="GT box hold outside the sampled range, s (0.5)")
    p.add_argument("--zone-only", nargs="+", action="extend", metavar="TYPE",
                   help="event types matched by zone and time only (replaces the default: crowd)")
    p.add_argument("--profile", choices=sorted(PROFILES), default="kpi03",
                   help="AC5 targets: kpi03 = 0.90/0.90/0.90; basic_only = recall 0.90, precision 0.80, F1 0.84")
    p.add_argument("--target-recall", type=float)
    p.add_argument("--target-precision", type=float)
    p.add_argument("--target-f1", type=float)
    p.add_argument("--margin", type=float, help="Wilson lower bound must reach target - margin (0.10)")
    p.add_argument("--confidence", type=float, default=0.95, help="confidence of intervals and bounds (0.95)")
    p.add_argument("--unit-s", type=float, default=60.0,
                   help="specificity unit on normal clips, s; 0 = whole clips (60)")
    p.add_argument("--fa-target", default="0.0125", help="FA/ch·h target or 'none' (0.0125, a proposal)")
    p.add_argument("--specificity-target", type=float, help="specificity target (none by default)")
    p.add_argument("--ac5-gate", choices=("on", "none"), default="on",
                   help="'none': AC5 is reported but is no gate (a GT file of event-free footage only) (on)")
    p.add_argument("--types", nargs="+", action="extend", default=[], metavar="TYPE",
                   help="event types to report even without GT events or alarms (the configured rule types; "
                        "not 'all', the all-types total)")
    p.add_argument("--direction", nargs="+", action="extend", default=[], metavar="LINE=DIR",
                   help="the run alarms only DIR (a_to_b or b_to_a) on LINE: the GT crossings of the other "
                        "direction on LINE are dropped")
    p.add_argument("--allow-unmapped", action="store_true",
                   help="drop run channels that have alarms but no GT clip (listed in the report)")
    p.add_argument("--skip-bad-lines", action="store_true",
                   help=f"skip malformed JSONL lines instead of failing (all counted in the report, the first "
                        f"{MAX_BAD_LISTED} listed); a file without any valid line is still an error")
    p.add_argument("--gate", action="store_true", help="exit with 1 when any gate fails")
    p.add_argument("--strict", action="store_true",
                   help="exit with 1 unless every gate switched on passes with proven exposure (implies --gate)")
    p.add_argument("--quiet", action="store_true", help="do not print the tables")
    return p


def _join_signed_values(argv: Sequence[str]) -> list[str]:
    """``--window -2,10`` -> ``--window=-2,10`` (argparse would read -2,10 as an option)."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in _TAKES_SIGNED and i + 1 < len(argv) and _NEGATIVE_VALUE.match(argv[i + 1]):
            out.append(f"{a}={argv[i + 1]}")
            i += 2
            continue
        out.append(a)
        i += 1
    return out


def _window(text: str) -> tuple[float, float]:
    parts = text.split(",")
    try:
        if len(parts) != 2:
            raise ValueError
        w = (float(parts[0]), float(parts[1]))
    except ValueError:
        raise ValueError(f"--window {text!r}: expected 'before,after' seconds, e.g. -2,10") from None
    if not all(math.isfinite(x) for x in w):
        raise ValueError(f"--window {text!r}: values must be finite")
    return w


def config_from_args(args: argparse.Namespace) -> EvalConfig:
    base = PROFILES[args.profile]
    targets = Targets(
        recall=base.recall if args.target_recall is None else args.target_recall,
        precision=base.precision if args.target_precision is None else args.target_precision,
        f1=base.f1 if args.target_f1 is None else args.target_f1,
        margin=base.margin if args.margin is None else args.margin,
    )
    fa = None if str(args.fa_target).lower() == "none" else _float(args.fa_target, "--fa-target")
    zone_only = frozenset(args.zone_only) if args.zone_only is not None else EvalConfig().zone_only_types
    return EvalConfig(window_s=_window(args.window), iou=args.iou, box_hold_s=args.box_hold, zone_only_types=zone_only,
                      confidence=args.confidence, targets=targets, unit_s=args.unit_s, fa_target=fa,
                      specificity_target=args.specificity_target, ac5_gate=args.ac5_gate == "on",
                      types=_types(args.types), strict=bool(args.strict), directions=_directions(args.direction))


def _types(items: Sequence[str]) -> tuple[str, ...]:
    for t in items:
        if not is_type_key(t):
            raise ValueError(f"--types {t!r}: expected {TYPE_KEY_TEXT}")
    return tuple(items)


def _directions(items: Sequence[str]) -> dict[str, str]:
    """``LINE=DIR`` entries (DIR a_to_b or b_to_a; a line at most once)."""
    out: dict[str, str] = {}
    for item in items:
        line, sep, d = item.partition("=")
        if not sep or not ID_RE.fullmatch(line) or d not in DIRECTIONS:
            raise ValueError(f"--direction {item!r}: expected LINE={'|'.join(DIRECTIONS)} with LINE matching "
                             f"{ID_RE.pattern}")
        if line in out:
            raise ValueError(f"--direction {item!r}: line {line!r} is given twice")
        out[line] = d
    return out


def _float(text: str, name: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{name} {text!r}: expected a number") from None


def write_out(path: str | os.PathLike[str], data: bytes) -> None:
    """Write the report file (decision P2D-10): created 0640, never through a symbolic link
    (``O_NOFOLLOW``) and never blocking on a FIFO (``O_NONBLOCK``); the descriptor must be a
    regular file of this user with one link, else ``OSError`` and the target is left untouched.
    Only then is it truncated and written; an existing file keeps its mode."""
    fd = os.open(path, _OUT_FLAGS, OUT_MODE)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        if st.st_uid != os.geteuid():
            raise OSError(errno.EPERM, "the file belongs to another user")
        if st.st_nlink != 1:
            raise OSError(errno.EMLINK, "the file has other hard links")
        os.ftruncate(fd, 0)
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            if n <= 0:
                raise OSError(errno.EIO, "short write")
            view = view[n:]
    finally:
        os.close(fd)


def mask_strings(obj: Any) -> Any:
    """A copy of a JSON-ready value with every string (keys included) passed through ``mask_text``."""
    if isinstance(obj, str):
        return mask_text(obj)
    if isinstance(obj, dict):
        return {mask_strings(k): mask_strings(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [mask_strings(v) for v in obj]
    return obj


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    for arg in argv:  # an error text may quote a camera URL typed in the wrong place
        register_url_secrets(arg)
    try:
        args = parser.parse_args(_join_signed_values(argv))
    except _UsageError as exc:
        print(f"{parser.prog}: error: {mask_text(str(exc))}", file=sys.stderr)
        return 2
    try:
        return _run(args, parser.prog)
    except Exception as exc:  # a bug: keep status 1 for '--gate' failures
        print(f"{parser.prog}: internal error: {safe_exc(exc)}", file=sys.stderr)
        print(mask_text(traceback.format_exc()), file=sys.stderr, end="")
        return 3


def _run(args: argparse.Namespace, prog: str) -> int:
    try:
        cfg = config_from_args(args)
        if args.candidates and len(args.candidates) != len(args.events):
            raise InputError(f"{len(args.events)} events file(s) but {len(args.candidates)} candidates file(s); "
                             f"give one candidates file per events file, in the same order")
        if args.status and len(args.status) != len(args.events):
            raise InputError(f"{len(args.events)} events file(s) but {len(args.status)} status file(s); give one "
                             f"status.json per events file, in the same order")
        mapping = parse_mapping(args.map)
        gt = load_gt(args.gt)
        runs = [read_run(ev, args.candidates[i] if args.candidates else None, run=i + 1,
                         skip_bad_lines=args.skip_bad_lines) for i, ev in enumerate(args.events)]
        status = [read_status(path, run=i + 1) for i, path in enumerate(args.status)] if args.status else None
        evaluation = evaluate(gt, runs, cfg, mapping, allow_unmapped=args.allow_unmapped, status=status)
    except (GtError, InputError, ValueError) as exc:
        print(f"{prog}: error: {mask_text(str(exc))}", file=sys.stderr)
        return 2
    report = build_report(evaluation)
    if args.out:
        text = json.dumps(mask_strings(report), ensure_ascii=False, indent=1, allow_nan=False) + "\n"
        try:
            write_out(args.out, text.encode("utf-8"))
        except OSError as exc:
            print(f"{prog}: error: cannot write {mask_text(str(args.out))}: {safe_exc(exc)}", file=sys.stderr)
            return 2
    if not args.quiet:
        sys.stdout.write(mask_text(format_text(report)))
        sys.stdout.flush()
    gates = report["gates"]
    if cfg.strict:
        return 1 if gates["strict_fail"] else 0
    if args.gate and gates["any_fail"]:
        return 1
    return 0
