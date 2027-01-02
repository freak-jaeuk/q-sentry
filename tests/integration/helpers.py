"""Helpers for integration tests: run a pipeline from a config dict and read its outputs."""

from __future__ import annotations

import json
import time
from pathlib import Path

from tests import ROOT
from qsentry.app import Pipeline
from qsentry.common.config import parse_config
from qsentry.sink.jsonl import rotated_files
# The synthetic clips (not in tests/data) and their check: a test needing a missing one is skipped
from tests.unit.test_media_helpers import SYNTH, require_clip  # noqa: F401  (re-exported)

MANIFEST = str(ROOT / "models/dfine-n-coco/manifest.json")
CLIPS = ROOT / "tests/data/clips"


def run_pipeline(raw: dict, out_dir: Path, duration: float | None = None, during=None) -> tuple[dict, list[dict]]:
    raw = dict(raw)
    raw.setdefault("model", {"manifest": MANIFEST})
    raw.setdefault("output", {})
    raw["output"] = {"dir": str(out_dir), "status_interval_s": 0, **raw["output"]}
    cfg = parse_config(raw, base_dir=ROOT)
    p = Pipeline(cfg)
    p.start()
    try:
        if during is not None:
            during(p)
        p.wait(duration)
    finally:
        p.stop()
    status = p.status()
    return status, read_results(out_dir)


def results_text(out_dir: Path) -> str:
    """All per-sample result files of a run: the rotated results-<UTC start>-<n>.jsonl files of
    live mode, oldest first by (start tag, number) as the sink's retention orders them (a name
    sort would put -10000 before -9999), then results.jsonl (video-clock mode)."""
    base = Path(out_dir) / "results.jsonl"
    files = rotated_files(base) + ([base] if base.is_file() else [])
    return "".join(f.read_text() for f in files)


def read_results(out_dir: Path) -> list[dict]:
    return [json.loads(x) for x in results_text(out_dir).splitlines()]


def channel(status: dict, cid: str) -> dict:
    return next(c for c in status["channels"] if c["channel_id"] == cid)


def wait_until(pred, timeout: float, step: float = 0.1) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


def hang_camera(cam, c, timeout: float, also=lambda: True) -> bool:
    """Stop the media of a simulated camera (TCP stays open) until channel ``c`` (its counters) has one
    more read error than before and ``also()`` holds, then resume it. An earlier read error does not count.

    A pause of fixed length can end too early: the reader gives up on a silent H.264 camera only
    after 2 x ``rtsp.timeout_s``, because at the first time limit FFmpeg just hands out the access
    unit it still holds (design doc ch. 4).
    """
    cam.pause_media(float("inf"))
    before = c.read_errors
    try:
        return wait_until(lambda: c.read_errors > before and also(), timeout)
    finally:
        cam.pause_media(0)
