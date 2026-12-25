"""The real pipeline parts on both sides of the shared-memory transport (reference wiring).

A worker process runs ChannelRunner threads on a ShmProducer, as qs-ingest@N would; this process
runs the OpenVINO detector and InferEngine on a ShmConsumer, as qs-infer would. Channel counters
written in the worker reach this process as REPORT payloads (``ChannelCounters.ingest_report``)
and are merged per channel into the inference-side counters (``apply_ingest``): that is how
status.json gets E, D, S from the workers and P from the inference process. The video-clock run
must give the same results as the single-process pipeline (InProcTransport). The product wiring
of the same parts is ``Pipeline`` with ``pipeline.ingest_workers`` (tests/integration/test_multiprocess.py).
"""

from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

from tests import ROOT
from tests.integration.helpers import CLIPS, MANIFEST, run_pipeline
from tests.integration.test_shm_multiproc import MultiProcessCase, _child_main
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.config import parse_config
from qsentry.ingest.channel import ChannelRunner
from qsentry.ingest.resize import Resizer
from qsentry.metrics.counters import CounterRegistry
from qsentry.transport.shm import ShmConsumer, ShmProducer

_MODULE = "tests.integration.test_shm_pipeline"

def merge_channel(counters, ingest: dict) -> dict:
    """Inference-side counters plus the worker's ingest-owned fields, as the product merges them."""
    counters.apply_ingest(ingest)
    return counters.snapshot()


def _ingest_worker(cfg, commands, emit):
    """qs-ingest@N in miniature: channel threads feeding one ShmProducer, counters sent as REPORT."""
    app = parse_config(cfg["config"], base_dir=ROOT)
    live = app.pipeline.mode == "live"
    h, w = cfg["size_hw"]
    channels = list(zip(cfg["channel_idx"], app.channels))  # global channel_idx, as in the inference process
    producer = ShmProducer(cfg["socket"], cfg["instance"], cfg["worker"], (h, w, 3), max(16, 4 * len(channels)),
                           wait_for_slot_s=0.0 if live else None)
    registry = CounterRegistry()
    stop = threading.Event()
    live_clock = LiveClock() if live else None
    runners = [ChannelRunner(ch, idx, transport=producer, resizer=Resizer(w, h, cfg["resize"], cfg["interpolation"]),
                             clock=live_clock or VideoClock(), counters=registry.channel(ch.id), rtsp=app.rtsp,
                             sample_period_s=1.0 / app.pipeline.sample_fps, stop_event=stop)
               for idx, ch in channels]

    def report() -> None:
        snaps = {str(r.idx): registry.channel(r.cfg.id).ingest_report() for r in runners}
        producer.send_report(json.dumps({"worker": cfg["worker"], "pid": os.getpid(), "cpu_s": time.process_time(),
                                         "transport": producer.stats.as_dict(), "channels": snaps}).encode())

    drained = False
    try:
        if not producer.wait_connected(30):
            raise RuntimeError(f"no consumer: {producer.last_error}")
        for r in runners:
            r.start()
        emit({"ready": True})
        while not all(r.finished.is_set() for r in runners):
            try:
                cmd = commands.get(timeout=0.5)
            except queue.Empty:
                report()
                continue
            if cmd["op"] in ("stop", "close", "eof"):
                break
        stop.set()
        for r in runners:
            r.join(15)
        report()  # final counters; the consumer reads them before the BYE
        drained = producer.drain(10.0)
    finally:
        producer.close()
    emit({"done": True, "drained": drained, "transport": producer.stats.as_dict()})


class ShmPipelineTests(MultiProcessCase):
    def run_split(self, raw: dict, duration_s: float | None = None) -> tuple[dict, list[str], dict]:
        """Inference here, ingest in one worker process. Returns merged channel snapshots by id,
        the result lines and the worker's last report."""
        from qsentry.infer.adapters import make_adapter
        from qsentry.infer.engine import InferEngine
        from qsentry.infer.manifest import load_manifest
        from qsentry.infer.runtime import OpenVINODetector
        from qsentry.sink.jsonl import JsonlSink

        app = parse_config(raw, base_dir=ROOT)
        live = app.pipeline.mode == "live"
        manifest = load_manifest(MANIFEST)
        h, w = manifest.preprocess.size_hw
        clocks = [LiveClock()] * len(app.channels) if live else [VideoClock() for _ in app.channels]
        registry = CounterRegistry()
        counters = [registry.channel(c.id) for c in app.channels]
        consumer = ShmConsumer(self.sock, self.instance, (h, w, 3))
        self._objs.append(consumer)
        detector = OpenVINODetector(manifest, make_adapter(manifest), clock_for=lambda m: clocks[m.channel_idx])
        out_dir = tempfile.TemporaryDirectory(prefix="qsshm-out")
        self.addCleanup(out_dir.cleanup)
        sink = JsonlSink(Path(out_dir.name) / "results.jsonl", clocks, live, include_perf=True)
        engine = InferEngine(consumer, detector, clocks, counters, live, sinks=[sink], tracker_config=app.tracker)
        engine.start()
        try:
            worker = self.start("ingest_worker", module=_MODULE, worker=0, config=raw,
                                channel_idx=list(range(len(app.channels))), size_hw=[h, w],
                                resize=manifest.preprocess.resize.value,
                                interpolation=manifest.preprocess.interpolation)
            worker.message(60)
            if duration_s is not None:
                time.sleep(duration_s)
                worker.send("stop")
            done = worker.message(120)
        finally:
            engine.stop()
            sink.close()
            detector.close()  # after the engine stopped: its compiled model and threads go now
        self.assertTrue(done["drained"])
        end = time.monotonic() + 5
        while consumer.producers()[0].state != "closed":  # the engine has stopped polling; finish here
            self.assertIsNone(consumer.receive(0.05))
            self.assertLess(time.monotonic(), end)
        (info,) = consumer.producers()
        report = json.loads(info.report)
        merged = {c.channel_id: merge_channel(c, report["channels"][str(i)]) for i, c in enumerate(counters)}
        lines = (Path(out_dir.name) / "results.jsonl").read_text().splitlines()
        return merged, lines, report

    def test_video_clock_matches_single_process(self):
        clips = {"ippp": "people_720p25_ippp.mp4", "ibbp": "people_720p25_ibbp.mp4"}
        raw = {"pipeline": {"mode": "video"}, "model": {"manifest": MANIFEST},
               "channels": [{"id": cid, "url": str(CLIPS / name), "pacing": "asap"} for cid, name in clips.items()]}
        merged, lines, report = self.run_split(raw)
        rows = [json.loads(x) for x in lines]
        for cid in clips:
            c = merged[cid]
            self.assertEqual((c["packets"], c["frames_decoded"], c["samples"], c["in_deadline"]), (200, 200, 40, 40), cid)
            self.assertEqual(c["dropped_no_slot"] + c["dropped_age"] + c["infer_errors"] + c["seq_gaps"], 0, cid)
            self.assertEqual(c["kpi01"], {"decode_complete": True, "samples_complete": True}, cid)
            self.assertEqual([r["seq"] for r in rows if r["ch"] == cid], list(range(40)), cid)
        self.assertEqual(report["transport"]["dropped_no_slot"], 0)
        with tempfile.TemporaryDirectory() as d:
            _, reference = run_pipeline(dict(raw), Path(d))
            single = (Path(d) / "results.jsonl").read_text().splitlines()
        self.assertEqual(len(reference), 80)
        self.assertEqual(sorted(lines), sorted(single))  # byte-identical per line

    def test_live_mode_across_processes(self):
        raw = {"pipeline": {"mode": "live"}, "model": {"manifest": MANIFEST},
               "channels": [{"id": f"cam{i}", "url": str(CLIPS / "people_720p25_ippp.mp4"), "loop": True}
                            for i in range(2)]}
        merged, lines, report = self.run_split(raw, duration_s=5.0)
        rows = [json.loads(x) for x in lines]
        for i in range(2):
            cid = f"cam{i}"
            c = merged[cid]
            self.assertEqual(c["frames_decoded"], c["packets"], cid)
            self.assertGreaterEqual(c["samples"], 20, cid)
            # Every sample ends in exactly one bucket (KPI-01 accounting closes across processes).
            self.assertEqual(c["samples"], c["in_deadline"] + c["late"] + c["dropped_age"] + c["dropped_no_slot"]
                             + c["infer_errors"] + c["resize_errors"] + c["dropped_transport"], cid)
            self.assertGreaterEqual(c["in_deadline"], 0.9 * c["samples"], cid)
            mine = [r for r in rows if r["ch"] == cid]
            self.assertEqual([r["seq"] for r in mine], list(range(len(mine))), cid)
            # t_recv comes from the worker's CLOCK_MONOTONIC; ages measured here must be sane.
            ages = [r["perf"]["age_ms"] for r in mine if r["status"] == "ok"]
            self.assertTrue(ages and all(0 <= a < 300 for a in ages), (min(ages), max(ages)))
        self.assertEqual(report["transport"]["dropped_no_consumer"], 0)


if __name__ == "__main__":
    _child_main(sys.argv[1:], {"ingest_worker": _ingest_worker})
