"""Analysis liveness in a live pipeline (P2R-26, MUST-08 AC1/AC2; contract K11/K13).

A channel whose samples keep arriving but whose analysis produces nothing must read 'stopped'
(분석 중단) within about 10 s, in status() and in Prometheus, and leave it once results flow
again. Two ways the analysis stops: the emit thread blocks (here inside the tracker update, a
step that stays on the emit thread; a blocking sink would not, since the result writers have
threads of their own), and inference hangs (no infer request becomes free).
"""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.integration.helpers import CLIPS, MANIFEST, wait_until
from qsentry.app import Pipeline
from qsentry.common.config import parse_config

BLOCK_AFTER = 15  # samples analysed before the stall (3 s at 5 fps)


def live_raw(out: Path) -> dict:
    return {"pipeline": {"mode": "live"}, "model": {"manifest": MANIFEST},
            "output": {"dir": str(out), "status_interval_s": 0},
            "channels": [{"id": "cam0", "url": str(CLIPS / "people_720p25_ippp.mp4"), "loop": True}]}


class _BlockingTracker:
    """Wraps a channel tracker: its update number BLOCK_AFTER waits for the gate."""

    def __init__(self, inner, gate: threading.Event, blocked: list) -> None:
        self._inner, self._gate, self._blocked, self._calls = inner, gate, blocked, 0

    def update(self, *args, **kwargs):
        self._calls += 1
        if self._calls == BLOCK_AFTER:
            self._blocked.append(time.monotonic())
            self._gate.wait(60)
        return self._inner.update(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def block_emit_thread(p: Pipeline, gate: threading.Event, blocked: list) -> None:
    p.engine.trackers[0] = _BlockingTracker(p.engine.trackers[0], gate, blocked)


def hang_inference(p: Pipeline, gate: threading.Event, blocked: list) -> None:
    original, calls = p.detector.wait_idle, [0]

    def wait_idle():
        calls[0] += 1
        if calls[0] == BLOCK_AFTER:
            blocked.append(time.monotonic())
            gate.wait(60)
        return original()

    p.detector.wait_idle = wait_idle


class AnalysisStallTests(unittest.TestCase):
    def run_stall(self, install) -> list[tuple[float, str]]:
        gate, blocked = threading.Event(), []
        with tempfile.TemporaryDirectory() as d:
            p = Pipeline(parse_config(live_raw(Path(d)), base_dir=ROOT))
            install(p, gate, blocked)
            p.start()
            try:
                self.assertTrue(wait_until(lambda: blocked, 30), "the stall never started")
                t0, states = blocked[0], []
                while time.monotonic() < t0 + 13.0:
                    ch = p.status()["channels"][0]
                    states.append((round(time.monotonic() - t0, 2), ch["status"], ch["analysis_state"]))
                    if ch["analysis_state"] == "stopped":
                        break
                    time.sleep(0.2)
                stopped = [t for t, _, s in states if s == "stopped"]
                self.assertTrue(stopped, f"never 'stopped' while the analysis stalled: {states}")
                self.assertTrue(all(status == "streaming" for _, status, _ in states), states)  # samples go on
                self.assertGreater(stopped[0], 8.0, states)  # not before the 10 s window
                self.assertLess(stopped[0], 12.0, states)  # within about 10 s (MUST-08 AC2)
                self.assertIn('qsentry_channel_analysis_state{channel="cam0",state="stopped"} 1', p.prometheus_text())
                gate.set()
                self.assertTrue(wait_until(lambda: p.status()["channels"][0]["analysis_state"] != "stopped", 10),
                                "still 'stopped' after the analysis resumed")
            finally:
                gate.set()
                p.stop()
        return states

    def test_blocked_emit_thread_reads_stopped(self):
        self.run_stall(block_emit_thread)

    def test_hung_inference_reads_stopped(self):
        self.run_stall(hang_inference)


if __name__ == "__main__":
    unittest.main()
