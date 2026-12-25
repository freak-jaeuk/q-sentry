"""Event-level evaluation harness (analysis 8.3, MUST-13 AC3, MUST-04 AC5/AC6, MUST-05 AC2).

Inputs: a ground-truth file (format in :mod:`.gt`) and the ``events.jsonl`` (alarms) and
``candidates.jsonl`` (suppressed candidates) of one or more runs (core keys of
``qsentry.common.event_types``), optionally their ``status.json`` (the exposure of the normal
clips, ``EVAL_STATUS_*`` keys). Matching rules in :mod:`.matching`, metrics in :mod:`.report`,
statistics in :mod:`.stats`, command line in :mod:`.cli`::

    from qsentry.eval import EvalConfig, build_report, evaluate, format_text, load_gt, read_run

    gt = load_gt("gt.json")
    runs = [read_run("out/events.jsonl", "out/candidates.jsonl", run=1)]
    report = build_report(evaluate(gt, runs, EvalConfig()))   # JSON-ready dict
    print(format_text(report))

    python -m qsentry.eval --gt gt.json --events out/events.jsonl --candidates out/candidates.jsonl

Standard library only (no numpy, no OpenVINO); everything is deterministic, so equal input files
give byte-identical reports. A video-clock run reproduces its lines per channel only (lines of
different channels interleave in the order the channels' results reach the incident layer,
``qsentry/events/processor.py``), so the report of a rerun of a multi-channel run can differ in the
whole-file line numbers (``line``) and file sha256 values while its metrics, gates and text tables
are equal; a single-channel rerun gives a byte-identical report.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from .gt import CONDITIONS, GroundTruth, GtClip, GtError, GtEvent, check_boxes, load_gt, parse_gt
from .inputs import (AlarmRecord, InputError, RunData, StatusChannel, StatusData, SuppressedRecord, read_run,
                     read_status)
from .matching import (PROFILES, ClipResult, EvalConfig, Evaluation, Targets, evaluate, filter_directions, iou,
                       match_clip, parse_mapping)
from .report import build_report, format_text, summarize
from .stats import (exposure_needed, percentile, poisson_upper, required_positives, wilson_bounds,
                    wilson_interval, z_value)

EXAMPLE_GT = Path(__file__).with_name("example_gt.json")


def evaluate_files(gt_path: str | Path, events: Sequence[str | Path], candidates: Sequence[str | Path] = (),
                   mapping: Iterable[str] = (), config: EvalConfig | None = None, *, allow_unmapped: bool = False,
                   skip_bad_lines: bool = False, status: Sequence[str | Path] = ()) -> dict[str, Any]:
    """Load, match and report in one call (the CLI without printing). ``candidates`` and ``status``
    are empty or one file per events file; ``mapping`` holds ``[RUN:]CHANNEL=CLIP`` strings."""
    if candidates and len(candidates) != len(events):
        raise InputError("give one candidates file per events file, in the same order")
    if status and len(status) != len(events):
        raise InputError(f"{len(events)} events file(s) but {len(status)} status file(s); give one status.json per "
                         f"events file, in the same order")
    gt = load_gt(gt_path)
    runs = [read_run(ev, candidates[i] if candidates else None, run=i + 1, skip_bad_lines=skip_bad_lines)
            for i, ev in enumerate(events)]
    st = [read_status(path, run=i + 1) for i, path in enumerate(status)] if status else None
    return build_report(evaluate(gt, runs, config, parse_mapping(mapping), allow_unmapped=allow_unmapped, status=st))


__all__ = [
    "CONDITIONS", "EXAMPLE_GT", "PROFILES", "AlarmRecord", "ClipResult", "EvalConfig", "Evaluation", "GroundTruth",
    "GtClip", "GtError", "GtEvent", "InputError", "RunData", "StatusChannel", "StatusData", "SuppressedRecord",
    "Targets", "build_report", "check_boxes", "evaluate", "evaluate_files", "exposure_needed", "filter_directions",
    "format_text", "iou", "load_gt", "match_clip", "parse_gt", "parse_mapping", "percentile", "poisson_upper",
    "read_run", "read_status", "required_positives", "summarize", "wilson_bounds", "wilson_interval", "z_value",
]
