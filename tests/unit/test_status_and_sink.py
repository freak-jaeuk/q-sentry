"""Status, metrics and output: clock steps, KPI-01 flags, analysis state, Prometheus text, the
results sink (rotation, retention, disk full, lineage) and the small ingest helpers behind them
(rate controller, GOP meter, ingest-lag estimator)."""

import itertools
import json
import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.types import Detections, InferResult, ResizeInfo, ResizeMode, ResultStatus, SampleMeta
from qsentry.ingest.sampler import AnalysisRateController, PtsGridSampler
from qsentry.ingest.source import GopMeter, LagEstimator
from qsentry.metrics.counters import ChannelCounters, CounterRegistry
from qsentry.sink.jsonl import JsonlSink

INFO = ResizeInfo(ResizeMode.STRETCH, 1280, 720, 640, 640, 0.5, 640 / 720)


def result(seq: int, ch: int = 0, status: ResultStatus = ResultStatus.OK) -> InferResult:
    m = SampleMeta(f"c{ch}", ch, seq, seq * 3600, seq * 0.2, seq * 200_000_000, seq * 200_000_000, "recv", 0, INFO)
    return InferResult(meta=m, status=status, detections=Detections.empty(), model_id="m@1", model_sha256="a" * 64,
                       precision="f32", t_infer_start_ns=m.t_recv_ns, t_infer_end_ns=m.t_recv_ns,
                       config_sha256="b" * 64)


class ClockStepTests(unittest.TestCase):
    def test_wall_time_follows_a_clock_step_and_counts_it(self):
        # P-07: a wall-clock step after start-up is followed within the recheck interval
        clock = LiveClock(recheck_s=0.0)
        real = time.time_ns
        with mock.patch("time.time_ns", lambda: real() + 3600 * 10**9), \
                self.assertLogs("qsentry.common.clock", level="WARNING"):
            reported = clock.wall_ns(clock.now_ns())
            error_s = (time.time_ns() - reported) / 1e9
        self.assertLess(abs(error_s), 1.0)
        self.assertEqual(clock.steps, 1)
        self.assertAlmostEqual(clock.last_step_s, 3600.0, delta=1.0)

    def test_no_step_without_a_jump(self):
        clock = LiveClock(recheck_s=0.0)
        for _ in range(100):
            clock.wall_ns(clock.now_ns())
        self.assertEqual(clock.steps, 0)


class CounterSnapshotTests(unittest.TestCase):
    def test_kpi01_flags(self):
        c = ChannelCounters("c")
        c.packets, c.frames_decoded, c.pre_keyframe_packets = 200, 160, 40  # R-04: joined mid-GOP
        c.samples = c.in_deadline = 30
        self.assertEqual(c.snapshot()["kpi01"], {"decode_complete": True, "samples_complete": True})
        c.no_pts = 1  # R-14: a frame without PTS after the grid was anchored cannot be sampled
        self.assertFalse(c.snapshot()["kpi01"]["samples_complete"])
        c.no_pts, c.no_pts_leading = 0, 1  # the first RTSP frame of a session has none: no sample lost
        self.assertTrue(c.snapshot()["kpi01"]["samples_complete"])
        c.skip_nonref = True  # R-11: D = E cannot be judged
        self.assertIsNone(c.snapshot()["kpi01"]["decode_complete"])

    def test_analysis_state(self):
        # R-12 / P-01: stopped / degraded / normal from writer-side stamps; snapshot is read-only
        c = ChannelCounters("c")
        self.assertEqual(c.snapshot()["analysis_state"], "stopped")
        c.status = "streaming"
        c.last_sample_ns = time.monotonic_ns()
        self.assertEqual(c.snapshot()["analysis_state"], "normal")
        c.last_degrade_ns = time.monotonic_ns()
        self.assertEqual(c.snapshot()["analysis_state"], "degraded")
        c.last_degrade_ns = time.monotonic_ns() - 11 * 10**9
        self.assertEqual(c.snapshot()["analysis_state"], "normal")
        c.analysis_fps = 3.0  # lowered analysis rate (MUST-08 AC3)
        self.assertEqual(c.snapshot()["analysis_state"], "degraded")
        c.analysis_fps = 5.0
        c.last_sample_ns = time.monotonic_ns() - 11 * 10**9
        self.assertEqual(c.snapshot()["analysis_state"], "stopped")

    def test_prometheus_exports_new_counters_and_gauges(self):
        reg = CounterRegistry()
        c = reg.channel("cam1")
        c.status = "streaming"
        c.last_sample_ns = time.monotonic_ns()
        c.crashes, c.corrupt_frames, c.resize_errors, c.dropped_rate = 1, 2, 3, 4
        c.record_latency(50.0)
        c.record_age(20.0)
        c.record_ingest_lag(5.0)
        reg.server.update({"rss_mb": 100.5, "clock_steps": 0})
        text = reg.prometheus_text()
        for line in ('qsentry_channel_crashes_total{channel="cam1"} 1',
                     'qsentry_channel_corrupt_frames_total{channel="cam1"} 2',
                     'qsentry_channel_resize_errors_total{channel="cam1"} 3',
                     'qsentry_channel_dropped_rate_total{channel="cam1"} 4',
                     'qsentry_channel_analysis_state{channel="cam1",state="normal"} 1',
                     'qsentry_channel_frame_age_ms{channel="cam1",quantile="p95"} 20.0',
                     'qsentry_channel_ingest_lag_ms{channel="cam1"} 5.0',
                     "qsentry_server_rss_mb 100.5"):
            self.assertIn(line, text)


class JsonlSinkTests(unittest.TestCase):
    def test_video_mode_file_and_lineage_field(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            path.write_text("old run\n")
            sink = JsonlSink(path, [VideoClock()], live=False)
            sink(result(0))
            sink(result(1, status=ResultStatus.DROPPED_NO_SLOT))
            sink.close()
            rows = [json.loads(x) for x in path.read_text().splitlines()]
        self.assertEqual([r["seq"] for r in rows], [0, 1])  # truncated at start: one fresh file per run
        self.assertEqual(rows[0]["cfg"], "b" * 16)  # R-16
        self.assertEqual(rows[1]["status"], "dropped_no_slot")
        self.assertNotIn("t_recv", rows[0])

    def test_live_rotation_and_retention(self):
        # P-03: append, rotate by size, keep at most N files
        with tempfile.TemporaryDirectory() as d:
            stale = Path(d) / "results-20200101T000000Z-0000.jsonl"
            stale.write_text("x" * 100)
            sink = JsonlSink(Path(d) / "results.jsonl", [LiveClock()], live=True, rotate_bytes=2000,
                             retain_files=3, flush_interval_s=0.0)
            for seq in range(60):
                sink(result(seq))
            sink.close()
            files = sorted(Path(d).glob("results-*.jsonl"))
            sizes = [f.stat().st_size for f in files]
            rows = [json.loads(x) for f in files for x in f.read_text().splitlines()]
        self.assertEqual(len(files), 3)
        self.assertNotIn(stale, files)  # the oldest files go first
        self.assertTrue(all(size <= 2000 for size in sizes), sizes)
        seqs = [r["seq"] for r in rows]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(seqs[-1], 59)
        self.assertGreater(sink.files_deleted, 0)
        self.assertEqual(sink.lines, 60)

    def test_time_based_flush(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            sink = JsonlSink(path, [VideoClock()], live=False, flush_interval_s=0.2)
            sink(result(0))
            self.assertEqual(path.read_text(), "")  # buffered
            time.sleep(0.25)
            sink.tick()  # a wake only: the writer thread writes the line (P2R-12)
            end = time.monotonic() + 2.0
            while len(path.read_text().splitlines()) != 1 and time.monotonic() < end:
                time.sleep(0.005)
            self.assertEqual(len(path.read_text().splitlines()), 1)
            sink.close()

    def test_disk_full_is_counted_not_raised(self):
        # P-04: a failing results file is counted, never raised. A link planted at results.jsonl
        # (here to /dev/full): refused at open since P2D-10 (ELOOP; before, every write failed with
        # ENOSPC); counted either way. ENOSPC on write: test_p2d_s_files.SimulatedFullVolumeTests.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            path.symlink_to("/dev/full")
            with self.assertLogs("qsentry.sink.jsonl", level="WARNING") as logs:
                # the refused open already warns (since P2D-10); the later failures are rate-limited
                sink = JsonlSink(path, [VideoClock()], live=False, flush_interval_s=0.0)
                for seq in range(50):
                    sink(result(seq))
                sink.close()  # must not raise
        self.assertEqual(sink.lines, 0)
        self.assertEqual(sink.lines_lost, 50)
        self.assertGreaterEqual(sink.write_errors, 1)
        self.assertEqual(len(logs.output), 1)  # rate-limited


class RateControllerTests(unittest.TestCase):
    def test_steps_down_under_sustained_overload_and_back_up(self):
        # P-01 / MUST-08 AC3: 5 -> 3 -> 2 fps, then up again with hysteresis
        rc = AnalysisRateController(5.0, window_s=10.0, down_ratio=0.2, up_ratio=0.02, up_windows=3)
        t, outcomes, missed = 0.0, 0, 0
        self.assertEqual(rc.update(t, outcomes, missed), 0)

        def window(n, bad):
            nonlocal t, outcomes, missed
            t += 10.0
            outcomes += n
            missed += bad
            return rc.update(t, outcomes, missed)

        self.assertEqual(window(50, 5), 0)  # 10 % misses: no change
        self.assertEqual(window(50, 40), 1)
        self.assertEqual(rc.fps, 3.0)
        self.assertEqual(window(30, 25), 1)
        self.assertEqual(rc.fps, 2.0)
        self.assertEqual(window(20, 20), 0)  # already at the lowest level
        self.assertEqual([window(20, 0), window(20, 0)], [0, 0])
        self.assertEqual(window(20, 0), -1)
        self.assertEqual(rc.fps, 3.0)
        self.assertEqual(window(5, 5), 0)  # too few outcomes to judge

    def test_keep_spreads_the_reduced_rate_evenly(self):
        rc = AnalysisRateController(5.0)
        self.assertTrue(all(rc.keep() for _ in range(10)))
        rc.level = 1
        kept = [rc.keep() for _ in range(50)]
        self.assertEqual(sum(kept), 30)
        gaps = [j - i for i, j in zip([k for k, v in enumerate(kept) if v], [k for k, v in enumerate(kept) if v][1:])]
        self.assertLessEqual(max(gaps), 2)
        rc.level, rc._acc = 2, 0.0
        self.assertEqual(sum(rc.keep() for _ in range(50)), 20)

    def test_a_camera_in_a_hurry(self):
        # Its samples come up to 4 times as often: at most 1.5 times the base rate is analysed, after a second's worth at
        # once. Between two of them there are at most 3 intervals of the grid, as at the lowest level: the rules reckon
        # with that (see the check of their gaps in the config). Those that come as usual are none of that
        for (base_fps, level), times in itertools.product(((5.0, 0), (5.0, 1), (5.0, 2), (0.5, 0)), (1.2, 2, 3, 4)):
            with self.subTest(base_fps=base_fps, level=level, times=times):
                rc = AnalysisRateController(base_fps)
                rc.level = level
                self.assertEqual(sum(rc.keep() for _ in range(100)), 100 * rc.fps / base_fps)
                each = 1 / (base_fps * times)
                kept = [i for i in range(round(100 / each)) if rc.keep(1000.0 + i * each)]
                self.assertAlmostEqual(len(kept), min(times * 100 * rc.fps, max(2.0, base_fps) + 1.5 * 100 * base_fps), delta=2)
                self.assertLessEqual(max(b - a for a, b in zip(kept, kept[1:])), 3)
                self.assertLessEqual(sum(rc.keep(5000.0) for _ in range(100)), max(2.0, base_fps) + 34)  # after a pause
                self.assertAlmostEqual(sum(rc.keep() for _ in range(100)), 100 * rc.fps / base_fps, delta=1)

    def test_a_hurry_with_uneven_samples(self):
        # The number of pictures does not fit the grid, a read takes long now and then and the next samples come together, or
        # the level changes. There are no more than 3 intervals between two that are analysed all the same, nor more in a second
        for fps, levels, times, busy in itertools.product((6, 7, 12.5, 25), ((0,), (1,), (2,), (0, 1, 2, 1)), (2, 3, 4), (False, True)):
            with self.subTest(fps=fps, levels=levels, times=times, busy=busy):
                rng, rc, grid, now, samples, kept = random.Random(1), AnalysisRateController(5.0), PtsGridSampler(), 0.0, 0, []
                for i in range(round(600 * fps)):
                    now = max(now, i / fps / times) + (rng.uniform(0.02, 0.2) if busy and rng.random() < 0.05 else 0.0)
                    if grid.offer(i / fps):
                        samples += 1
                        rc.level = levels[samples // 50 % len(levels)]
                        if rc.keep(now):
                            kept.append(samples)
                self.assertLessEqual(max(b - a for a, b in zip(kept, kept[1:])), 3)
                self.assertLessEqual(len(kept), 5 + 1.5 * 5 * now + 2)


class IngestHelperTests(unittest.TestCase):
    def test_gop_meter(self):
        # R-18: frames and seconds between keyframes, None until the second keyframe
        g = GopMeter()
        g.on_packet(True, None)  # the first RTSP packet carries no timestamp
        for i in range(1, 50):
            g.on_packet(False, i / 25)
        self.assertEqual(g.as_dict(), {"gop_frames": None, "gop_s": None})
        self.assertTrue(g.on_packet(True, 2.0))
        self.assertEqual(g.gop_frames, 50)
        self.assertIsNone(g.gop_s)
        for i in range(1, 50):
            g.on_packet(False, 2.0 + i / 25)
        g.on_packet(True, 4.0)
        self.assertEqual(g.as_dict(), {"gop_frames": 50, "gop_s": 2.0})

    def test_lag_estimator(self):
        # R-06: a growing backlog shows as lag; a constant transit delay does not; a jump resets it
        lag = LagEstimator(window_s=30.0)
        t0 = 1_000_000_000_000
        for i in range(100):  # on time: read 15 ms after the media time
            self.assertEqual(lag.update(t0 + i * 40_000_000 + 15_000_000, i * 40_000_000), 0)
        late = lag.update(t0 + 100 * 40_000_000 + 515_000_000, 100 * 40_000_000)  # read 500 ms late
        self.assertEqual(late, 500_000_000)
        self.assertEqual(lag.update(t0 + 102 * 40_000_000 + 15_000_000, 0), 0)  # timestamps restarted


if __name__ == "__main__":
    unittest.main()
