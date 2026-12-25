"""Integration-step fixes where two lanes' changes met (P2 fix round).

* I1b x I2 (P2R-11 / P2R-26): a record the engine sheds (live mode, emit thread behind) is an
  emitted result, so it stamps ``ChannelCounters.last_emit_ns`` like ``_emit``: a channel whose
  results are all shed reads 'degraded' (its drops), never 'stopped'.
* I1b x I2 (P2R-61 / P2R-59): ``Pipeline.server_metrics`` is called by the status writes and, since
  I2, by every Prometheus read: the emit thread's CPU share keeps a mark per caller (as
  ``process_cpu_cores`` does), and a Prometheus read never replaces the emit snapshot that
  ``status()`` puts into its 'engine' block.
* I1b x I3 (P2R-11): the video-clock ingest lead the warning compares with the 30 s margin is the
  transport slots plus the engine's emit backlog bound (I1b's back-pressure), not the slots alone.
* E1b x MB2 (P2R-16, K05): the error and reason texts of media lines are masked and cut to 1000
  characters in both layouts (the proxy already cut them), so events.jsonl is the same.
* I2 x IB and I3 x IB (P2R-25, P2R-14): the run summary names output.status_path, and says
  'media: off (retention only)' when no media service runs.
"""

import io
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_events_p2fix_b_support import Feed, Media
from tests.unit.test_p2fix_output_engine_emit import make, meta
from qsentry.app import Pipeline, warn_video_ingest_lead
from qsentry.common.config import parse_config
from qsentry.common.event_types import MediaState
from qsentry.common.types import ResultStatus
from qsentry.infer.engine import InferEngine
from qsentry.media import remote
from qsentry.metrics.counters import ChannelCounters

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")


class ShedLivenessTests(unittest.TestCase):
    def test_a_shed_record_stamps_the_emit_liveness(self):
        eng, _tr, _det, sink, counters, clock = make(True)
        c = counters[0]
        record = eng._result(meta(0, t_recv_ns=clock.now_ns()), ResultStatus.DROPPED_AGE, clock.now_ns())
        before = time.monotonic_ns()
        eng._shed(record)
        self.assertEqual((eng.emit_shed, len(sink.results)), (1, 1))
        self.assertGreaterEqual(c.last_emit_ns, before)

    def test_a_channel_whose_results_are_all_shed_is_not_stopped(self):
        eng, _tr, _det, _sink, counters, clock = make(True)
        c = counters[0]
        now = time.monotonic_ns()
        c.status, c.last_sample_ns = "streaming", now
        c.emit_watch_ns = now - 11_000_000_000  # streaming with fresh samples for 11 s
        c.last_emit_ns = now - 11_000_000_000  # the last full emit
        self.assertEqual(c.analysis_state(now), "stopped")
        eng._shed(eng._result(meta(0, t_recv_ns=clock.now_ns()), ResultStatus.DROPPED_AGE, clock.now_ns()))
        self.assertEqual(c.analysis_state(), "degraded")  # results keep coming out, as drops


class _Engine:
    def __init__(self) -> None:
        self.n = 0
        self.callers: list[str] = []

    def emit_status(self) -> dict:
        self.n += 1
        return {"emit_queue_depth": self.n, "emit_oldest_age_s": 0.0, "emit_alive": True, "emit_cpu_s": 0.0,
                "emit_shed": 0, "results_unemitted": 0}

    def emit_cpu_cores(self, caller: str = "status"):
        self.callers.append(caller)
        return None


class _Transport:
    def pending(self) -> int:
        return 0

    def free_slots(self) -> int:
        return 16


class ServerMetricsCallerTests(unittest.TestCase):
    def stand_in(self) -> Pipeline:
        p = Pipeline.__new__(Pipeline)
        p.out_dir = Path(ROOT)
        p.transport, p.sink, p.event_log, p.workers, p.live_clock, p._cpu_mark = _Transport(), None, None, None, None, None
        p.engine = _Engine()
        return p

    def test_a_prometheus_read_keeps_the_status_snapshot(self):
        p = self.stand_in()
        p.server_metrics()  # status()
        snapshot = p._emit_snapshot
        server = p.server_metrics("prometheus")  # another thread, between status()'s two reads
        self.assertIs(p._emit_snapshot, snapshot)
        self.assertEqual((snapshot["emit_queue_depth"], server["emit_queue_depth"]), (1, 2))
        self.assertEqual(p.engine.callers, ["status", "prometheus"])

    def test_the_emit_cpu_share_has_a_mark_per_caller(self):
        eng, *_ = make(False)
        self.assertIsNone(eng.emit_cpu_cores("status"))
        self.assertIsNone(eng.emit_cpu_cores("prometheus"))  # its own first read: no interval yet
        eng._emit_cpu_ns = 10_000_000
        time.sleep(0.02)
        status, prom = eng.emit_cpu_cores("status"), eng.emit_cpu_cores("prometheus")
        self.assertIsNotNone(status)
        self.assertIsNotNone(prom)
        self.assertGreater(prom, 0.0)  # the status read just before did not reset the Prometheus interval


class VideoLeadTests(unittest.TestCase):
    def config(self, **pipeline):
        raw = {"pipeline": {"mode": "video", **pipeline},
               "channels": [{"id": "c0", "url": CLIP, "pacing": "asap"}]}
        return parse_config(raw, ROOT)

    def test_the_lead_counts_the_emit_backlog(self):
        cfg = self.config(transport_slots=48, sample_fps=2)
        with self.assertNoLogs("qsentry.app", "WARNING"):
            self.assertIsNone(warn_video_ingest_lead(cfg, False, True))  # 48 slots alone: 24 s
        with self.assertLogs("qsentry.app", "WARNING") as logs:
            self.assertEqual(warn_video_ingest_lead(cfg, False, True, 16), 32.0)  # (48 + 16) x 0.5 s
        self.assertIn("48 transport slots + 16 samples of emit backlog", logs.output[0])

    def test_default_backlog_bound(self):
        self.assertEqual(InferEngine.default_backlog_limit(SimpleNamespace(jobs=2)), 8)
        self.assertEqual(InferEngine.default_backlog_limit(SimpleNamespace(jobs=8)), 16)
        self.assertEqual(InferEngine.default_backlog_limit(object()), 8)
        eng, *_ = make(False)
        self.assertEqual(eng.emit_backlog_limit, InferEngine.default_backlog_limit(eng.detector))


class MediaTextCapTests(unittest.TestCase):
    def test_error_and_reason_are_masked_and_cut_like_the_proxy(self):
        from qsentry.common.masking import mask_capped

        long = "decode failed at rtsp://admin:s3cret@cam/x " + "x" * 3000
        with __import__("tempfile").TemporaryDirectory() as d:
            media = Media()
            f = Feed(d, live=True, media=media, snapshot=True, clip=False)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1), t=10.0)
            (snap,) = media.requests
            media.push(media.result(snap, MediaState.FAILED, size_bytes=0, sha256="", start_t=None, end_t=None,
                                    error=long, detail={"reason": long}))
            f.step(active=True)
            (line,) = f.media_rows()
        self.assertEqual(line["error"], mask_capped(long))
        self.assertEqual(line["reason"], mask_capped(long))
        self.assertEqual(len(line["error"]), 1000)
        self.assertNotIn("s3cret", line["error"])
        # The multi-process layout: the proxy cuts the worker's text the same way; the line is equal.
        self.assertEqual(mask_capped(remote._mask_capped(long)), line["error"])


class RunSummaryTests(unittest.TestCase):
    STATUS = {"mode": "video", "layout": "single", "elapsed_s": 1, "process_cpu_s": 1, "cpu_cores_avg": 1,
              "allowed_cpus": 8, "model": {"model_id": "m", "precision_effective": "f32"}, "tracker": None,
              "channels": [{**ChannelCounters("c0").snapshot(), "status": "finished"}],
              "results": {"file": "results.jsonl"}, "output_dir": "/data/out",
              "status_path": "/run/qsentry/status.json"}

    def test_media_off_says_retention_only(self):
        from qsentry.cli import _summary

        status = {**self.STATUS, "media": {"layout": "off", "root": "/data/out/media",
                                           "retention": {"deleted": 3, "swept_at": "x"}}}
        text = _summary(status)
        self.assertIn("media: off (retention only) root=/data/out/media deleted=3", text)
        self.assertNotIn("requests=", text)

    def test_run_prints_the_status_path(self):
        from qsentry import cli

        with mock.patch("qsentry.common.config.load_config", return_value=object()), \
                mock.patch.object(cli, "_run_pipeline", return_value=dict(self.STATUS)):
            out = io.StringIO()
            with redirect_stdout(out):
                code = cli.cmd_run(SimpleNamespace(config="x.yaml", duration=None))
        self.assertEqual(code, 0)
        self.assertIn("status: /run/qsentry/status.json", out.getvalue())


if __name__ == "__main__":
    unittest.main()
