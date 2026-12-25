"""Opt-in perf smoke of the emit path at the documented per-process capacity (P2R-61; design 11장/9장).

Skipped unless ``QSENTRY_PERF_SMOKE=1``: it needs two otherwise idle logical CPUs for about 25 s,
which the shared test budget does not have. Run it on demand, for example::

    QSENTRY_PERF_SMOKE=1 QSENTRY_TEST_CPUS=<2 cpus> tools/run_tests.sh tests.integration.test_p2fix_output_engine_perf

It drives the real ``InferEngine`` emit thread in live mode: per channel a tracker, a rule engine
with the bench rules (``qsentry bench --rules 8``: 8 zones, 8 lines, 24 rules) and the incident
layer, plus the results sink and the event files, for 64 channels x 5 fps = 320 results/s over 20 s.
Detections are synthetic (six people walking through the zones and two parked cars per channel); a
stand-in detector completes every frame at once, and the feeder does 0.75 ms of pure-Python work
per sample in place of the rest of the inference process (submit, callback decode). It asserts that
the emit thread keeps up (every sample emitted, at least 99 % of them in the deadline, and at the
start of every 200 ms tick at most one tick's samples, 64, not yet written, which a backlog growing
in the transport, the held-back samples or the result queue breaks) and prints the emit thread's CPU
share (``emit_cpu_cores``) and the largest reported emit backlog and age.

Measured on 2 logical CPUs (one core) of the shared server, 2026-11-28, three runs: 64 channels
P = S (7104/7104), emit_cpu_cores 0.30-0.31, lag at a tick start 0, latency p95 at most 66-70 ms,
emit_queue_depth up to 63-64 (a tick's 64 samples, read right after they were published: while the
emit thread is behind within a tick the engine holds them, not the transport queue); a copy at 128
channels fails (P 230 of 14208, late 11,295, dropped 2,683; lag 145, measured in round 2).
"""

from __future__ import annotations

import os
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from tests import ROOT
from tests.integration.helpers import CLIPS, MANIFEST
from qsentry.cli import synthetic_rules
from qsentry.common.clock import LiveClock
from qsentry.common.config import parse_config
from qsentry.common.types import Detections, InferResult, ResizeInfo, ResizeMode, ResultStatus, SampleMeta
from qsentry.events import EventLog, EventProcessor
from qsentry.infer.engine import InferEngine
from qsentry.metrics.counters import ChannelCounters
from qsentry.rules import ChannelRules
from qsentry.sink.jsonl import JsonlSink
from qsentry.transport.inproc import InProcTransport

CHANNELS, FPS, SECONDS = 64, 5.0, 20.0
CONTENDER_MS = 0.75  # Python work per sample outside the emit thread (submit + callback decode, 9장 scale)
W, H = 1280, 720
INFO = ResizeInfo(ResizeMode.STRETCH, W, H, 8, 8, 1.0, 1.0)


def scene(ch: int, seq: int) -> Detections:
    """Six people walking across the frame at different heights and speeds (two of them close
    together, one with a weak score) and two parked cars."""
    boxes, scores, classes = [], [], []
    for k in range(6):
        x = (80.0 + 37.0 * ch + (9.0 + 4.0 * k) * seq + (0.0 if k != 5 else -40.0)) % (W - 120)
        y = 100.0 + 95.0 * (k if k != 5 else 4)
        boxes.append([x, y, x + 70.0, y + 170.0])
        scores.append(0.9 if k != 3 else 0.4)
        classes.append(0)
    for k in range(2):
        boxes.append([200.0 + 600.0 * k, 520.0, 420.0 + 600.0 * k, 660.0])
        scores.append(0.8)
        classes.append(2)
    return Detections(np.array(boxes, np.float32), np.array(scores, np.float32), np.array(classes, np.int16))


class _Detector:
    model_id, model_sha256, precision, config_sha256 = "stand-in@0", "0" * 64, "f32", "0" * 64
    jobs = 8

    def __init__(self, clock) -> None:
        self.clock = clock
        self.results: queue.SimpleQueue = queue.SimpleQueue()

    def wait_idle(self) -> None:
        pass

    def submit(self, frame, m: SampleMeta, t_start_ns: int) -> None:
        self.results.put(InferResult(meta=m, status=ResultStatus.OK, detections=scene(m.channel_idx, m.seq),
                                     model_id=self.model_id, model_sha256=self.model_sha256,
                                     precision=self.precision, t_infer_start_ns=t_start_ns,
                                     t_infer_end_ns=self.clock.now_ns(), config_sha256=self.config_sha256))

    def wait_all(self) -> None:
        pass


def _spin(ms: float) -> None:
    end = time.perf_counter() + ms / 1e3
    x = 0
    while time.perf_counter() < end:
        x += 1


@unittest.skipUnless(os.environ.get("QSENTRY_PERF_SMOKE") == "1", "perf smoke: set QSENTRY_PERF_SMOKE=1")
class EmitCapacitySmoke(unittest.TestCase):
    def test_64_channels_at_5_fps_keep_up(self):
        rules = synthetic_rules(8)
        raw = {"pipeline": {"mode": "live"}, "model": {"manifest": MANIFEST},
               "tracker": {"enabled": True}, "events": {"snapshot": False, "clip": False},
               "media": {"enabled": False},
               "channels": [{"id": f"p{i:02d}", "url": str(CLIPS / "people_720p25_ippp.mp4"), **rules}
                            for i in range(CHANNELS)]}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            raw["output"] = {"dir": str(out)}
            cfg = parse_config(raw, base_dir=ROOT)
            clock = LiveClock()
            clocks = [clock] * CHANNELS
            counters = [ChannelCounters(c.id) for c in cfg.channels]
            ids = [c.id for c in cfg.channels]
            log = EventLog(out, True, rotate_bytes=64 << 20, rotate_s=86400.0)
            events = EventProcessor(ids, cfg.events, log, None, live=True)
            sink = JsonlSink(out / "results.jsonl", clocks, True, True, append=True, rotate_bytes=256 << 20,
                             rotate_s=3600.0)
            tr = InProcTransport((8, 8, 3), max(16, 4 * CHANNELS))
            det = _Detector(clock)
            eng = InferEngine(tr, det, clocks, counters, live=True, sinks=[sink], tracker_config=cfg.tracker,
                              rules=[ChannelRules(cid, i, cfg.rules[cid]) for i, cid in enumerate(ids)],
                              events=events)
            for c in counters:
                c.status = "streaming"
            stop = threading.Event()
            lag_max, depth_max, age_max = [0], [0], [0.0]

            def feed():
                period = 1.0 / FPS
                t_next = time.monotonic()
                seq = 0
                while not stop.is_set():
                    t_next += period
                    # Samples not written yet at the start of the tick, wherever they wait.
                    lag_max[0] = max(lag_max[0], sum(c.samples for c in counters) - eng.emitted)
                    for ch in range(CHANNELS):
                        now = clock.now_ns()
                        m = SampleMeta(ids[ch], ch, seq, int(seq * 18000), seq * period, now, now, "recv", now, INFO)
                        counters[ch].samples += 1
                        counters[ch].last_sample_ns = time.monotonic_ns()
                        lease = tr.acquire()
                        if lease is None:
                            counters[ch].dropped_no_slot += 1
                            tr.publish_drop(m)
                        else:
                            tr.publish(lease, m)
                        _spin(CONTENDER_MS)  # the rest of the process: submit, callback decode
                    depth, age = eng.emit_backlog()
                    depth_max[0], age_max[0] = max(depth_max[0], depth), max(age_max[0], age)
                    seq += 1
                    time.sleep(max(0.0, t_next - time.monotonic()))

            eng.start()
            feeder = threading.Thread(target=feed, daemon=True)
            feeder.start()
            time.sleep(2.0)
            eng.emit_cpu_cores()  # mark after the warm-up
            time.sleep(SECONDS)
            cores = eng.emit_cpu_cores()
            stop.set()
            feeder.join(10)
            self.assertTrue(eng.stop(timeout_s=10))
            events.stop()
            log.close()
            sink.close()
        samples = sum(c.samples for c in counters)
        in_deadline = sum(c.in_deadline for c in counters)
        late = sum(c.late for c in counters)
        dropped = sum(c.dropped_age + c.dropped_no_slot for c in counters)
        lat = [c.snapshot()["latency_ms"].get("p95") for c in counters]
        print(f"\nemit smoke: {CHANNELS} ch x {FPS:g} fps for {SECONDS:g} s: samples {samples}, P {in_deadline}, "
              f"late {late}, dropped {dropped}, emit_cpu_cores {cores}, lag at tick start max {lag_max[0]}, "
              f"emit_queue_depth max {depth_max[0]}, emit_oldest_age_s max {age_max[0]}, "
              f"latency p95 max {max(v for v in lat if v is not None)} ms")
        self.assertEqual(eng.emitted, samples)
        self.assertGreaterEqual(in_deadline, 0.99 * samples)
        self.assertLessEqual(lag_max[0], CHANNELS)  # the previous tick's samples are all written


if __name__ == "__main__":
    unittest.main()
