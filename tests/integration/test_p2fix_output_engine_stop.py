"""Pipeline stop, emit backlog and status keys with the real engine and model (P2R-01, P2R-11,
P2R-12 status side, P2R-61; contracts K10, K13).

* An emit thread blocked for good: ``Pipeline.stop`` returns after the stall bound with one warning,
  and the final status.json accounts for every sample the engine received (results lines + lines
  lost + ``results_unemitted``). Before, stop joined 30 s, closed everything and counted nothing.
* A stop while the emit thread waits in a media request (video-clock mode waits for room behind a
  stalled snapshot) for longer than the old fixed join: the engine stop waits, and nothing is
  refused as closed (K10's media-stall test; the join is scaled down from 30 s to 1 s).
* A slow emit thread in video-clock mode: ingest leads the emit thread by at most the transport
  slots plus the engine's backlog bound (it ran ahead without bound), and every sample is written.
* A stuck writer (``writer_stalled_s`` above 1 s, I1a's stat) marks the channels degraded from the
  status thread and shows as the server gauge ``writer_stalled_s``; a status tick reads the stall
  once, so the gauge is the value the channels were marked with.
* status.json and Prometheus carry the emit keys of K13, and the 'engine' block and the server
  gauges come from one snapshot.

The emit thread is slowed or blocked inside the tracker update (it stays on the emit thread when the
writers get their own threads, K11).
"""

from __future__ import annotations

import itertools
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

from tests import ROOT
from tests.integration.helpers import CLIPS, MANIFEST, wait_until
import qsentry.infer.engine as engine_mod
import qsentry.media.worker as media_worker
from qsentry.app import Pipeline
from qsentry.common.config import parse_config
from qsentry.infer.engine import InferEngine
from qsentry.track import ChannelTracker

CLIP = str(CLIPS / "people_720p25_ippp.mp4")
ENGINE_KEYS = {"emit_queue_depth", "emit_oldest_age_s", "emit_alive", "emit_cpu_s", "emit_shed", "results_unemitted"}
SERVER_KEYS = {"emit_queue_depth", "emit_oldest_age_s", "emit_cpu_cores", "writer_stalled_s", "results_unemitted"}


def config(out: Path, **pipeline) -> dict:
    return {
        "pipeline": {"mode": "video", **pipeline},
        "model": {"manifest": MANIFEST},
        "output": {"dir": str(out), "status_interval_s": 0},
        "tracker": {"enabled": True},
        "channels": [{"id": "cam0", "url": CLIP, "pacing": "asap"}],
    }


def lines(path: Path) -> int:
    return len(path.read_bytes().splitlines()) if path.is_file() else 0


class PipelineStopTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out = Path(self._tmp.name) / "out"

    def test_emit_thread_blocked_for_good_stop_returns_and_accounts(self):
        release, blocked = threading.Event(), threading.Event()
        calls = [0]
        real = ChannelTracker.update

        def update(tracker, *a, **kw):  # the 10th tracker update never returns (until cleanup)
            calls[0] += 1
            if calls[0] == 10:
                blocked.set()
                release.wait(120)
            return real(tracker, *a, **kw)

        with mock.patch.object(ChannelTracker, "update", update), \
                mock.patch.object(engine_mod, "_EMIT_STALL_S", 1.0, create=True):
            p = Pipeline(parse_config(config(self.out), base_dir=ROOT))
            p.start()
            try:
                self.assertTrue(blocked.wait(60))
                time.sleep(0.5)  # the backlog builds up behind the stuck result
                t0 = time.monotonic()
                with self.assertLogs("qsentry.app", level="WARNING") as logs:
                    p.stop()
                stop_s = time.monotonic() - t0
                written = lines(self.out / "results.jsonl")
                st = json.loads((self.out / "status.json").read_text())
            finally:
                release.set()
                p.engine._emit_thread.join(60)
        self.assertLess(stop_s, 20.0)  # the stall bound, not a fixed 30 s join
        self.assertTrue(any("still running at stop" in line for line in logs.output), logs.output)
        eng, server = st["engine"], st["server"]
        self.assertTrue(eng["emit_alive"])
        self.assertGreater(eng["results_unemitted"], 0)
        self.assertEqual(server["results_unemitted"], eng["results_unemitted"])
        self.assertEqual(written, st["results"]["lines"])
        self.assertEqual(written + st["results"]["lines_lost"] + eng["results_unemitted"],
                         st["transport"]["received"])
        self.assertEqual(written, 9)  # the nine results before the stuck one

    def test_slow_emit_video_clock_lead_is_bounded_and_every_sample_written(self):
        real = ChannelTracker.update

        def update(tracker, *a, **kw):  # a slow emit thread: 50 ms per sample
            time.sleep(0.05)
            return real(tracker, *a, **kw)

        raw = config(self.out, transport_slots=4, sample_fps=10)  # 80 samples
        with mock.patch.object(ChannelTracker, "update", update):
            p = Pipeline(parse_config(raw, base_dir=ROOT))
            bound = p.transport.n_slots + max(8, 2 * p.detector.jobs) + 1
            leads: list[int] = []
            done = threading.Event()

            def watch():
                runner = p.runners[0]
                while not done.is_set():
                    leads.append(runner.next_seq - 1 - p.engine.emitted_seq(0))
                    time.sleep(0.005)

            watcher = threading.Thread(target=watch)
            p.start()
            watcher.start()
            try:
                p.wait(120)
            finally:
                done.set()
                watcher.join(5)
                p.stop()
        st = json.loads((self.out / "status.json").read_text())
        self.assertLessEqual(max(leads), bound, f"lead {max(leads)} > slots + backlog + 1 = {bound}")
        self.assertEqual(p.engine.emit_backlog_limit, max(8, 2 * p.detector.jobs))
        samples = st["channels"][0]["samples"]
        self.assertEqual(samples, 80)
        self.assertEqual(lines(self.out / "results.jsonl"), samples)
        self.assertEqual((st["engine"]["results_unemitted"], st["engine"]["emit_alive"]), (0, False))
        self.assertEqual(st["engine"]["emit_queue_depth"], 0)
        self.assertGreater(st["engine"]["emit_cpu_s"], 0.0)
        self.assertEqual(st["engine"]["emit_shed"], 0)  # video-clock mode never sheds

    def test_status_engine_block_and_server_gauges_share_one_snapshot(self):
        # R1-5: the engine block and the server gauges read the backlog once per status().
        p = Pipeline(parse_config(config(self.out), base_dir=ROOT))
        p.start()
        try:
            p.wait(120)
            calls = itertools.count(1)
            with mock.patch.object(InferEngine, "emit_backlog", lambda _eng: (next(calls), 0.5)):
                st = p.status()
        finally:
            p.stop()
        self.assertEqual(st["server"]["emit_queue_depth"], st["engine"]["emit_queue_depth"])
        self.assertEqual(next(calls), 2)  # read once
        final = json.loads((self.out / "status.json").read_text())
        for key in ("emit_queue_depth", "emit_oldest_age_s", "results_unemitted"):
            self.assertEqual(final["server"][key], final["engine"][key], key)


class MediaStallStopTests(unittest.TestCase):
    def test_stop_while_the_emit_thread_waits_for_media_refuses_nothing(self):
        # P2R-01 / K10 / R1-3: example_rules (video-clock mode, media on) with media.queue_size 1 and
        # a first snapshot that takes 5 s: the next alarm's request waits in the emit thread for room.
        # stop() comes while it waits. The engine's join is scaled down to 1 s (it was a fixed 30 s
        # against a 45 s stall in the review): before, the media service was closed under the waiting
        # request (refused_closed > 0, 'skipped refused' media lines).
        stall_s = 5.0
        raw = yaml.safe_load((ROOT / "configs/example_rules.yaml").read_text())
        raw["model"] = {"manifest": MANIFEST}
        raw["channels"][0]["url"] = CLIP
        raw["media"].update(min_free_mb=1, queue_size=1)
        real_snapshot, real_request, real_stop = (media_worker.make_snapshot, media_worker.MediaWorker.request,
                                                   InferEngine.stop)
        started = threading.Event()
        inside: dict[int, float] = {}  # thread -> when its request() call began
        seen: dict = {}

        def slow_snapshot(*a, **kw):
            if not started.is_set():
                started.set()
                time.sleep(stall_s)
            return real_snapshot(*a, **kw)

        def request(worker, req):
            inside[threading.get_ident()] = time.monotonic()
            try:
                return real_request(worker, req)
            finally:
                inside.pop(threading.get_ident(), None)

        def engine_stop(engine, timeout_s=30.0, **kw):
            t0 = time.monotonic()
            seen["ended"] = real_stop(engine, 1.0, **kw)
            seen["took_s"] = time.monotonic() - t0
            return seen["ended"]

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            raw["output"] = {"dir": str(out), "status_interval_s": 0}
            with mock.patch.object(media_worker, "make_snapshot", slow_snapshot), \
                    mock.patch.object(media_worker.MediaWorker, "request", request), \
                    mock.patch.object(InferEngine, "stop", engine_stop):
                p = Pipeline(parse_config(raw, base_dir=ROOT))
                p.start()
                try:
                    self.assertTrue(started.wait(60), "no snapshot started")
                    waited = wait_until(lambda: any(time.monotonic() - t > 0.3 for t in list(inside.values())),
                                        stall_s - 1.0, 0.02)
                finally:
                    p.stop()
            st = json.loads((out / "status.json").read_text())
            ev = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
        self.assertTrue(waited, "stop() did not come while a media request waited for room")
        media = st["media"]
        lines = [e for e in ev if e["kind"] == "media"]
        self.assertEqual(media["refused_closed"], 0, (media, lines))
        self.assertFalse([e for e in lines if e["state"] == "skipped"], lines)
        snapshots = [e for e in lines if e["media"] == "snapshot"]
        self.assertGreaterEqual(len(snapshots), 2)
        self.assertEqual({e["state"] for e in snapshots}, {"complete"})
        self.assertEqual(media["snapshots_complete"], len(snapshots))
        self.assertIs(seen["ended"], True)
        self.assertGreater(seen["took_s"], 1.0)  # it waited through the stall, past the scaled join


class WriterStallStatusTests(unittest.TestCase):
    RULES = {"zones": [{"id": "entry", "polygon": [[0.8, 0.35], [1.0, 0.35], [1.0, 0.6], [0.8, 0.6]]}],
             "rules": [{"id": "intr-entry", "type": "intrusion", "zone": "entry"}]}

    def run_pipeline(self, out: Path, stalled_s: float | None) -> tuple[dict, str]:
        raw = config(out)
        raw["output"]["status_interval_s"] = 0.2
        raw["channels"][0].update(pacing="realtime", **self.RULES)
        raw["media"] = {"enabled": False}
        p = Pipeline(parse_config(raw, base_dir=ROOT))
        self.assertIsNotNone(p.event_log)
        if stalled_s is not None:  # the event-log writer reports a write() stuck this long (K11)
            real = p.event_log.stats
            p.event_log.stats = lambda: {**real(), "writer_stalled_s": stalled_s}
        p.start()
        try:
            status_path = out / "status.json"
            self.assertTrue(wait_until(lambda: status_path.is_file() and json.loads(status_path.read_text())
                                       ["channels"][0]["samples"] >= 5, 20))
            time.sleep(0.5)
            st = json.loads(status_path.read_text())  # written by the status thread
            prom = p.prometheus_text()
        finally:
            p.stop()
        return st, prom

    def test_stuck_writer_marks_channels_degraded(self):
        with tempfile.TemporaryDirectory() as d:
            st, prom = self.run_pipeline(Path(d) / "out", 5.0)
        self.assertEqual(st["server"]["writer_stalled_s"], 5.0)
        self.assertEqual(st["channels"][0]["analysis_state"], "degraded")
        self.assertIn("qsentry_server_writer_stalled_s 5.0", prom)

    def test_control_without_a_stall_is_normal(self):
        with tempfile.TemporaryDirectory() as d:
            st, prom = self.run_pipeline(Path(d) / "out", None)
        self.assertEqual(st["server"]["writer_stalled_s"], 0.0)
        self.assertEqual(st["channels"][0]["analysis_state"], "normal")
        # K13 keys: engine block and server gauges (Prometheus exports the numbers).
        self.assertLessEqual(ENGINE_KEYS, set(st["engine"]))
        self.assertLessEqual(SERVER_KEYS, set(st["server"]))
        for key in ("emit_queue_depth", "emit_oldest_age_s", "writer_stalled_s", "results_unemitted"):
            self.assertIn(f"qsentry_server_{key} ", prom)

    def test_one_writer_stall_reading_per_status_tick(self):
        # R2-4: a status tick read the writers' stall twice (once to mark the channels, once for the
        # server gauge), so the two could differ. Now the gauge is the reading the tick marked with.
        class _OneTick:  # stands in for stop_event in _status_loop: one tick, then stop
            def __init__(self):
                self.calls = 0

            def wait(self, _timeout):
                self.calls += 1
                return self.calls > 1

        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out"
            p = Pipeline(parse_config(config(out), base_dir=ROOT))  # no status thread (interval 0)
            p.start()
            try:
                p.wait(120)
                readings = itertools.count(1)
                real_event, p.stop_event = p.stop_event, _OneTick()
                try:
                    with mock.patch.object(Pipeline, "_writer_stalled_s", lambda _p: float(next(readings))):
                        p._status_loop()
                finally:
                    p.stop_event = real_event
                st = json.loads((out / "status.json").read_text())  # written by that tick
                n_read = next(readings) - 1
            finally:
                p.stop()
        self.assertEqual(st["server"]["writer_stalled_s"], 1.0)
        self.assertEqual(n_read, 1)


if __name__ == "__main__":
    unittest.main()
