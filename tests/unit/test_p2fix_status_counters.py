"""Channel counters after the P2 fix round (P2R-26, P2R-58, P2R-60; contract K13).

* Analysis state 'stopped' when a streaming channel with fresh samples emits nothing for 10 s,
  measured from the later of the last emit and the moment the state was first seen streaming
  (never from 0, so neither the start nor a reconnect reads as stopped); rule-engine failures are
  counted per channel and mark the channel 'degraded'; the inference-side fields never travel in
  an ingest report.
* Distributions cover the last 60 s (at most 2048 values), cost little per status write, and
  ``prometheus_text`` reuses the status write's summaries instead of computing them again.
* Prometheus families of the decoder self-test (MUST-08 AC5).
"""

import json
import time
import tracemalloc
import unittest
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.unit.test_tracking_stage import _Detector, meta, publish
from qsentry.common.clock import VideoClock
from qsentry.common.types import InferResult
from qsentry.infer.engine import InferEngine
from qsentry.metrics import counters
from qsentry.metrics.counters import ChannelCounters, CounterRegistry
from qsentry.rules import ChannelRules
from qsentry.track import TrackerConfig
from qsentry.transport.inproc import InProcTransport
from tests.unit.test_rules_wiring import rules_cfg

S = 10**9


def streaming(now: int) -> ChannelCounters:
    c = ChannelCounters("c0")
    c.status, c.last_sample_ns = "streaming", now
    return c


def state_line(text: str, channel: str, state: str) -> str:
    return next(line for line in text.splitlines()
                if line.startswith(f'qsentry_channel_analysis_state{{channel="{channel}",state="{state}"}}'))


class EmitLivenessTests(unittest.TestCase):
    """P2R-26: an analysis side that stops emitting reads 'stopped' (MUST-08 AC1/AC2)."""

    def test_no_emit_for_11_s_with_fresh_samples_reads_stopped(self):
        now = time.monotonic_ns()
        c = streaming(now)
        self.assertEqual(c.analysis_state(now - 12 * S), "normal")  # seen streaming 12 s ago
        c.last_emit_ns = now - 11 * S
        self.assertEqual(c.analysis_state(now), "stopped")
        snap = c.snapshot()
        self.assertEqual(snap["analysis_state"], "stopped")
        self.assertGreaterEqual(snap["last_emit_age_s"], 11.0)
        reg = CounterRegistry()
        reg._channels["c0"] = c
        self.assertTrue(state_line(reg.prometheus_text(), "c0", "stopped").endswith(" 1"))
        c.last_emit_ns = now - 9 * S  # an emit within the window
        self.assertEqual(c.analysis_state(now), "normal")

    def test_a_channel_that_just_turned_streaming_gets_the_window(self):
        for last_emit in (0, -60 * S):  # never emitted, or emitted long before a reconnect
            with self.subTest(last_emit=last_emit):
                t = time.monotonic_ns()
                c = streaming(t)
                c.last_emit_ns = t + last_emit if last_emit else 0
                self.assertEqual(c.analysis_state(t), "normal")
                c.last_sample_ns = t + 9_900_000_000
                self.assertEqual(c.analysis_state(t + 9_900_000_000), "normal")
                c.last_sample_ns = t + 10_500_000_000
                self.assertEqual(c.analysis_state(t + 10_500_000_000), "stopped")  # still nothing emitted
                c.last_emit_ns = t + 10_400_000_000
                self.assertEqual(c.analysis_state(t + 10_500_000_000), "normal")

    def test_a_reconnect_restarts_the_watch(self):
        t = time.monotonic_ns()
        c = streaming(t)
        c.last_emit_ns = t
        self.assertEqual(c.analysis_state(t), "normal")
        c.status = "reconnecting"
        self.assertEqual(c.analysis_state(t + 3 * S), "stopped")
        self.assertEqual(c.emit_watch_ns, 0)
        c.status, c.last_sample_ns = "streaming", t + 20 * S  # connected again, last emit 20 s old
        self.assertEqual(c.analysis_state(t + 20 * S), "normal")
        c.last_sample_ns = t + 30 * S
        self.assertEqual(c.analysis_state(t + 30 * S), "normal")
        self.assertEqual(c.analysis_state(t + 30_500_000_000), "stopped")

    def test_an_emit_stall_is_not_hidden_by_paused_or_degraded(self):
        now = time.monotonic_ns()
        c = streaming(now)
        c.analysis_state(now - 20 * S)
        c.last_emit_ns = now - 15 * S
        c.rules_paused = True
        c.last_degrade_ns = now
        self.assertEqual(c.analysis_state(now), "stopped")
        c.last_emit_ns = now
        self.assertEqual(c.analysis_state(now), "paused")

    def test_apply_ingest_leaves_the_inference_side_fields(self):
        worker = ChannelCounters("c0")
        worker.status, worker.last_sample_ns = "streaming", time.monotonic_ns()
        report = json.loads(json.dumps(worker.ingest_report()))
        for key in ("last_emit_ns", "emit_watch_ns", "rules_errors"):
            self.assertNotIn(key, report)
        main = ChannelCounters("c0")
        main.last_emit_ns, main.emit_watch_ns, main.rules_errors = 111, 222, 3
        forged = {**report, "last_emit_ns": 1, "emit_watch_ns": 1, "rules_errors": 99}
        main.apply_ingest(forged, base={"rules_errors": 5})
        self.assertEqual((main.last_emit_ns, main.emit_watch_ns, main.rules_errors), (111, 222, 3))
        self.assertIn("rules_errors", counters.INFER_COUNTERS)
        self.assertNotIn("rules_errors", counters.INGEST_COUNTERS)


class _Broken(ChannelRules):
    def update(self, **kw):
        raise RuntimeError("bug")


class EngineStampTests(unittest.TestCase):
    """P2R-26: the emit thread stamps last_emit_ns; rule failures count per channel and degrade."""

    def test_emit_stamp_and_rule_errors_per_channel(self):
        clock = VideoClock()
        tr = InProcTransport((8, 8, 3), 16)
        cs = [ChannelCounters("c0"), ChannelCounters("c1")]
        emitted: list[InferResult] = []
        eng = InferEngine(tr, _Detector(clock), [clock, clock], cs, live=False, sinks=[emitted.append],
                          tracker_config=TrackerConfig(), rules=[_Broken("c0", 0, rules_cfg()), None])
        for m in (meta(0, 0), meta(0, 1), meta(1, 0), meta(1, 1)):
            publish(tr, m)
        before = time.monotonic_ns()
        with self.assertLogs("qsentry.infer.engine", level="ERROR"):
            eng.start()
            deadline = time.monotonic() + 5
            while len(emitted) < 4 and time.monotonic() < deadline:
                time.sleep(0.01)
            eng.stop(timeout_s=5)
        self.assertEqual(len(emitted), 4)
        self.assertEqual((eng.rules_errors, cs[0].rules_errors, cs[1].rules_errors), (2, 2, 0))
        for c in cs:
            self.assertGreaterEqual(c.last_emit_ns, before)
            c.status, c.last_sample_ns = "streaming", time.monotonic_ns()
        self.assertGreater(cs[0].last_degrade_ns, 0)
        snaps = [c.snapshot() for c in cs]
        self.assertEqual([s["analysis_state"] for s in snaps], ["degraded", "normal"])
        self.assertEqual([s["rules_errors"] for s in snaps], [2, 0])
        self.assertTrue(all(0 <= s["last_emit_age_s"] < 5 for s in snaps))
        reg = CounterRegistry()
        reg._channels.update({"c0": cs[0], "c1": cs[1]})
        text = reg.prometheus_text()
        self.assertIn('qsentry_channel_rules_errors_total{channel="c0"} 2', text)
        self.assertIn('qsentry_channel_rules_errors_total{channel="c1"} 0', text)


class DistributionWindowTests(unittest.TestCase):
    """P2R-58: the distributions cover a fixed recent span, are cheap and computed once."""

    def test_p95_follows_a_recent_shift(self):
        clock = [10**12]
        c = ChannelCounters("c0")
        with mock.patch.object(counters.time, "monotonic_ns", lambda: clock[0]):
            for _ in range(1000):
                c.record_latency(2000.0)
                clock[0] += 10_000_000
            clock[0] += 61 * S  # a minute later the latency has dropped
            for _ in range(1500):
                c.record_latency(50.0)
                clock[0] += 10_000_000
            snap = c.snapshot()
        self.assertEqual((snap["latency_ms"]["p95"], snap["latency_ms"]["max"]), (50.0, 50.0))
        self.assertEqual(snap["latency_ms"]["n"], 1500)

    def test_at_most_2048_values(self):
        c = ChannelCounters("c0")
        for i in range(5000):
            c.record_track(float(i))
        snap = c.snapshot()["track_ms"]
        self.assertEqual(snap["n"], 2048)  # WINDOW_VALUES
        self.assertEqual(snap["max"], 4999.0)
        self.assertEqual(len(c.track_ms), 2048)

    def test_percentiles_match_numpy(self):
        import numpy as np

        c = ChannelCounters("c0")
        values = [((i * 7919) % 1000) / 7.0 for i in range(777)]
        for v in values:
            c.record_age(v)
        got = c.snapshot()["age_ms"]
        p50, p95, p99 = np.percentile(np.array(values), [50, 95, 99])
        self.assertEqual(got, {"n": 777, "p50": round(float(p50), 2), "p95": round(float(p95), 2),
                               "p99": round(float(p99), 2), "max": round(max(values), 2)})

    @staticmethod
    def _full_registry(n_channels: int, values: int) -> CounterRegistry:
        reg = CounterRegistry()
        for i in range(n_channels):
            c = reg.channel(f"cam{i:03d}")
            c.status, c.last_sample_ns = "streaming", time.monotonic_ns()
            for k in range(values):
                v = float(k % 97)
                c.record_latency(v)
                c.record_age(v)
                c.record_ingest_lag(v)
                c.record_track(v)
                c.record_rules(v)
                c.record_events(v)
        return reg

    def test_128_channels_snapshot_in_well_under_50_ms(self):
        reg = self._full_registry(128, 4000)  # every window full
        best = float("inf")
        for _ in range(3):
            t0 = time.thread_time()
            snaps = [c.snapshot() for c in reg.channels()]
            best = min(best, time.thread_time() - t0)
        self.assertLess(best, 0.05, f"128-channel snapshot took {best * 1e3:.1f} ms CPU")
        self.assertEqual(snaps[0]["rules_ms"]["n"], 2048)

    def test_memory_per_channel_is_bounded(self):
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            reg = self._full_registry(4, 20000)
            used = tracemalloc.get_traced_memory()[0] - before
        finally:
            tracemalloc.stop()
        self.assertEqual(len(reg.channels()), 4)
        self.assertLess(used / 4, 512 * 1024, f"{used / 4 / 1024:.0f} KiB per channel")

    def test_prometheus_reuses_the_status_summaries(self):
        reg = self._full_registry(3, 50)
        for c in reg.channels():
            c.snapshot()  # the status write
        with mock.patch.object(counters, "_percentiles", wraps=counters._percentiles) as pct, \
                mock.patch.object(ChannelCounters, "snapshot", autospec=True,
                                  side_effect=ChannelCounters.snapshot) as snap:
            text = reg.prometheus_text()
        self.assertEqual((pct.call_count, snap.call_count), (0, 0))
        self.assertIn('qsentry_channel_latency_ms{channel="cam000",quantile="p95"}', text)
        self.assertIn('qsentry_channel_events_ms{channel="cam002",quantile="p99"}', text)
        # Without a recent status write the summaries are computed once and then reused.
        for c in reg.channels():
            c._dists = None
        with mock.patch.object(counters, "_percentiles", wraps=counters._percentiles) as pct:
            first = reg.prometheus_text()
            n_first = pct.call_count
            self.assertEqual(reg.prometheus_text(), first)
        self.assertEqual(pct.call_count, n_first)
        self.assertGreater(n_first, 0)


class DecoderFamilyTests(unittest.TestCase):
    """P2R-60: decoder delay of the self-test in Prometheus (MUST-08 AC5)."""

    def test_selftest_families(self):
        reg = CounterRegistry()
        reg.channel("a").decoder_selftest = {"window": 100, "max_delay_frames": 2, "reorder_depth": 2, "passed": True}
        reg.channel("b").decoder_selftest = {"window": 100, "max_delay_frames": 3, "reorder_depth": 1, "passed": False}
        reg.channel("c").decoder_selftest = {"window": 100, "max_delay_frames": 0, "reorder_depth": 0, "passed": None}
        reg.channel("d")  # no self-test yet
        lines = reg.prometheus_text().splitlines()
        for line in ('qsentry_channel_decoder_delay_frames{channel="a"} 2',
                     'qsentry_channel_decoder_reorder_depth{channel="a"} 2',
                     'qsentry_channel_decoder_selftest_passed{channel="a"} 1',
                     'qsentry_channel_decoder_delay_frames{channel="b"} 3',
                     'qsentry_channel_decoder_reorder_depth{channel="b"} 1',
                     'qsentry_channel_decoder_selftest_passed{channel="b"} 0',
                     'qsentry_channel_decoder_delay_frames{channel="c"} 0',
                     "# TYPE qsentry_channel_decoder_delay_frames gauge",
                     "# TYPE qsentry_channel_decoder_reorder_depth gauge",
                     "# TYPE qsentry_channel_decoder_selftest_passed gauge"):
            self.assertIn(line, lines)
        self.assertFalse([x for x in lines if 'channel="d"' in x and "decoder" in x])
        self.assertFalse([x for x in lines if x.startswith('qsentry_channel_decoder_selftest_passed{channel="c"}')])

    def test_no_family_without_a_selftest(self):
        reg = CounterRegistry()
        reg.channel("a")
        self.assertNotIn("decoder_", reg.prometheus_text())


class ServerGaugeArgumentTests(unittest.TestCase):
    """P2R-59 (registry side): the caller's fresh server gauges replace the stored ones."""

    def test_server_argument(self):
        reg = CounterRegistry()
        reg.channel("a")
        reg.server.update({"rss_mb": 1.0})
        self.assertIn("qsentry_server_rss_mb 1.0", reg.prometheus_text())
        text = reg.prometheus_text(server={"rss_mb": 2.5, "process_cpu_cores": None, "status_write_errors": 0})
        self.assertIn("qsentry_server_rss_mb 2.5", text)
        self.assertIn("qsentry_server_status_write_errors 0", text)
        self.assertNotIn("process_cpu_cores", text)


if __name__ == "__main__":
    unittest.main()
