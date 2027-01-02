"""A stream with B-frames sends some pictures after others that are shown later. The decoder gives out a picture
only when it is its turn, so it waits for the camera, and that wait (``SampleMeta.reorder_ns``) is no sign
of a host that is too slow: latency, frame age and KPI-01 P are recorded with it, but what is too old to be
analysed, the analysis rate and the state 'degraded' are judged without it.

It used to count everywhere. A camera with B-frames at 25 pictures a second was analysed at 2 a second instead of 5
('sustained overload' on an idle host), and one with few pictures a second hardly or not at all.
"""

import itertools
import json
import tempfile
import time
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.unit.test_camera_ingest import START_NS, FakeCamera, Virtual, probe_info
from tests.unit.test_engine import INFO, _StandIn, publish
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.config import ChannelConfig, RtspConfig
from qsentry.common.types import Detections, InferResult, ResultStatus, SampleMeta
from qsentry.infer.engine import InferEngine
from qsentry.ingest.channel import ChannelRunner
from qsentry.ingest.source import LagEstimator, iter_packets
from qsentry.metrics.counters import ChannelCounters, CounterRegistry
from qsentry.sink.jsonl import JsonlSink
from qsentry.transport.inproc import InProcTransport

MS = 1_000_000
OK, TOO_OLD = ResultStatus.OK, ResultStatus.DROPPED_AGE
NOW = time.monotonic_ns()


class StandingClock(LiveClock):
    """Only the age that a test sets counts, and not what a busy machine adds to it."""

    def now_ns(self) -> int:
        return NOW


def meta(seq: int, age_ms: float, reorder_ms: float) -> SampleMeta:
    """A sample received ``age_ms`` ago, for ``reorder_ms`` of which the decoder kept it."""
    t_recv = NOW - int(age_ms * MS)
    return SampleMeta("c", 0, seq, seq, seq * 0.2, t_recv, t_recv, "recv", t_recv, INFO, reorder_ns=int(reorder_ms * MS))


class RtspCamera(FakeCamera):
    """An RTSP camera with B-frames: (arrival s, DTS s, PTS s) of its packets."""

    def __init__(self, packets) -> None:
        super().__init__(Virtual(), [(arrival_s, dts_s, False) for arrival_s, dts_s, _ in packets], rtsp=True, b_frames=True)
        self.pts_s = [pts_s for _, _, pts_s in packets]

    def packets(self, now_ns=None):
        for packet, pts_s in zip(super().packets(), self.pts_s):
            packet.pts = round(pts_s * 1000)
            yield packet


def pictures(seconds: float, fps: float, b_frames: tuple[int, ...], spread: float, one_late: bool, network=lambda t: t):
    """(arrival, DTS, PTS) of pictures with in turn so many B-frames between two others. Those are sent after the later one:
    at once (``spread`` 0), or all pictures evenly (1), or in between. ``one_late``: as FFmpeg hands them out, each when
    the next one begins to come."""
    out, shown, sizes = [], 0, itertools.cycle(b_frames)
    while shown < seconds * fps:
        n = next(sizes)
        later = shown + n  # the number of the picture that the n B-pictures need
        for number in (later, *range(shown, later)):
            sent = (1 - spread) * later + spread * (len(out) + max(b_frames))
            out.append((network(sent / fps + 0.05), (len(out) - 1) / fps, number / fps))
        shown = later + 1
    return [(b[0], dts, pts) for (_, dts, pts), b in zip(out, out[1:])] if one_late else out


def read(packets, work_s: float, b_frames: bool = True) -> list[SimpleNamespace]:
    """Each packet with the time it was read, its receive time, by how much ingest was behind and its frame age without
    the time the decoder waited (s), for a picture that comes out of the decoder with it."""
    camera = RtspCamera(packets)
    camera.probe = probe_info(b_frames)  # what FFmpeg found when it opened the stream
    clock, out = camera.clock, []
    for item, (arrival_s, dts_s, _) in zip(iter_packets(camera, clock, clock, "realtime"), packets):
        out.append(SimpleNamespace(t=(clock.t - START_NS) / 1e9, recv=(item.t_recv_ns - START_NS) / 1e9, lag=item.lag_ns / 1e9,
                                   age=(clock.t - item.t_recv_ns - item.early_ns) / 1e9, arrival=arrival_s, dts=dts_s))
        clock.t += int(work_s * 1e9)
    return out


CAMERAS = list(itertools.product((5, 10, 15, 25, 30), ((3,), (2,), (1,), (0, 1, 2, 3), (0,)), (0, 0.5, 1), (False, True)))


class LagTests(unittest.TestCase):
    """Real cameras send a picture and the B-pictures before it at once. By the DTS the first of them come late, with few
    pictures a second by more than the 300 ms at which a picture is too old; but it is not ingest that is late."""

    def test_no_way_to_send_b_frames_is_a_backlog(self):
        for fps, b_frames, spread, one_late in CAMERAS:
            with self.subTest(fps=fps, b_frames=b_frames, spread=spread, one_late=one_late):
                items = read(pictures(40, fps, b_frames, spread, one_late), work_s=0.005)[2 * fps:]
                self.assertLess(max(i.lag for i in items), 0.021)  # (up to four pictures at once, 5 ms of work on each)
                self.assertLess(max(abs(i.age - i.lag) for i in items), 1e-6)

    def test_the_receive_time_is_that_by_the_dts(self):  # latency and KPI-01 P stay as they are
        for fps, b_frames, spread, one_late in CAMERAS:
            with self.subTest(fps=fps, b_frames=b_frames, spread=spread, one_late=one_late):
                lag = LagEstimator()
                for i in read(pictures(10, fps, b_frames, spread, one_late), work_s=0.005):
                    by_dts = lag.update(int(i.t * 1e9), round(i.dts * 1000) * MS)  # (the camera's clock counts ms)
                    self.assertAlmostEqual(i.recv, i.t - by_dts / 1e9, delta=2e-6)

    def test_a_camera_clock_that_runs_slow(self):  # by 0.1 %: only the last 30 s count, or its pictures would seem later and later
        for fps, one_late in itertools.product((5, 10), (False, True)):
            with self.subTest(fps=fps, one_late=one_late):
                items = read(pictures(400, fps, (3,), 0, one_late, lambda t: 1.001 * t), work_s=0.005)
                self.assertLess(max(i.lag for i in items[2 * fps:]), 0.06)

    def test_an_overload_is_seen(self):
        for fps, b_frames, spread, one_late in CAMERAS:
            with self.subTest(fps=fps, b_frames=b_frames, spread=spread, one_late=one_late):
                items = read(pictures(20, fps, b_frames, spread, one_late), work_s=1.3 / fps)
                for i in items[2 * fps:]:
                    self.assertAlmostEqual(i.lag, i.t - i.arrival, delta=(max(b_frames) + 1) / fps + 0.01)
                self.assertGreater(items[-1].lag, 3)

    def test_what_comes_after_a_pause_of_the_network_is_old(self):
        for fps, b_frames, spread, one_late in CAMERAS:
            with self.subTest(fps=fps, b_frames=b_frames, spread=spread, one_late=one_late):
                network = lambda t: 12.0 if 9 <= t < 12 else t  # noqa: E731
                packets = pictures(20, fps, b_frames, spread, one_late, network)
                on_time = [a for a, _, _ in pictures(20, fps, b_frames, spread, one_late)]
                late = [(i, 12 - a) for i, a in zip(read(packets, work_s=0.0001), on_time) if 9 <= a < 12]
                for i, late_s in late[1:]:  # (ingest waited for the first one)
                    self.assertAlmostEqual(i.lag, late_s, delta=(max(b_frames) + 1) / fps + 0.05)
                self.assertGreater(late[1][1], 2)

    def test_a_jump_of_the_camera_clock(self):
        for jump_s, fps, one_late in itertools.product((-100, -3, -2.2, 30), (5, 10), (False, True)):
            with self.subTest(jump_s=jump_s, fps=fps, one_late=one_late):
                packets = [(a, d + jump_s * (a > 10), p + jump_s * (a > 10)) for a, d, p in pictures(20, fps, (3,), 0, one_late)]
                self.assertLess(max(i.lag for i in read(packets, work_s=0.005)[2 * fps:]), 0.021)

    def test_b_frames_that_begin_later(self):  # the encoder was set to them, and the connection stayed
        for fps, spread, one_late in itertools.product((5, 10, 15, 25), (0, 0.5, 1), (False, True)):
            with self.subTest(fps=fps, spread=spread, one_late=one_late):
                before = [(a, d + 1 / fps, p) for a, d, p in pictures(10, fps, (0,), 0, one_late)]
                after = [(a + 10, d + 10, p + 10) for a, d, p in pictures(20, fps, (3,), spread, one_late)]
                self.assertLess(max(i.lag for i in read(before + after, 0.005, b_frames=False)[12 * fps:]), 0.021)


class ChannelTests(unittest.TestCase):
    def runner(self, clock, transport=None) -> ChannelRunner:
        return ChannelRunner(ChannelConfig("c", "rtsp://192.0.2.10/s"), 0, transport=transport, clock=clock,
                             resizer=SimpleNamespace(resize_into=lambda frame, array: INFO, geometry=lambda w, h: INFO),
                             counters=ChannelCounters("c"), rtsp=RtspConfig())

    def test_how_long_the_decoder_kept_a_picture(self):
        # Its own packet came at `own` (None: not known any more), the one with which it came out at `last`
        for (clock, slot), (own, last, reorder) in itertools.product(
                ((LiveClock, True), (LiveClock, False), (VideoClock, True)),
                ((500, 500, 0), (500, 900, 400), (500, 400, 0), (None, 900, 0))):
            with self.subTest(clock=clock.__name__, slot=slot, own=own, last=last):
                sent = []
                transport = SimpleNamespace(acquire=lambda **kw: SimpleNamespace(array=None) if slot else None,
                                            publish=lambda lease, m: sent.append(m), publish_drop=sent.append)
                runner = self.runner(clock(), transport)
                runner._came_ns = last
                runner._on_frame(SimpleNamespace(pts=7, key_frame=False, width=64, height=64), 0.2, 0.0, 0,
                                 OrderedDict({} if own is None else {7: (own, 0)}), last)
                self.assertEqual([(m.t_recv_ns, m.reorder_ns) for m in sent],
                                 [(last if own is None else own, reorder if clock is LiveClock else 0)])

    def test_the_analysis_rate(self):
        for late, late_b_frames, dropped_age, no_slot, fps in (
                (0, 0, 0, 0, 5.0), (30, 30, 0, 0, 5.0), (30, 28, 0, 0, 5.0), (30, 22, 0, 0, 5.0), (30, 0, 0, 0, 3.0),
                (40, 25, 0, 0, 3.0), (30, 30, 20, 0, 3.0), (30, 30, 0, 20, 3.0)):
            with self.subTest(late=late, late_b_frames=late_b_frames, dropped_age=dropped_age, no_slot=no_slot):
                runner, now = self.runner(LiveClock()), 1_000_000 * MS
                runner._update_rate(now)
                c = runner.counters
                c.in_deadline, c.late, c.late_b_frames, c.dropped_age, c.dropped_no_slot = (
                    50 - late, late, late_b_frames, dropped_age, no_slot)
                with (self.assertLogs if fps < 5 else self.assertNoLogs)("qsentry.ingest.channel", "WARNING"):
                    runner._update_rate(now + 10_000 * MS)
                self.assertEqual((runner.rate.fps, c.analysis_fps), (fps, fps))


class EngineTests(unittest.TestCase):
    def engine(self, sinks=()) -> tuple[InferEngine, ChannelCounters]:
        clock, c = StandingClock(), ChannelCounters("c")
        return InferEngine(InProcTransport((8, 8, 3), 4), _StandIn(clock), [clock], [c], live=True, sinks=sinks), c

    def emitted(self, m: SampleMeta) -> tuple[ResultStatus, ChannelCounters]:
        out: list[InferResult] = []
        eng, c = self.engine([out.append])
        publish(eng.transport, m)
        eng.start()
        eng.stop(timeout_s=20)
        self.assertEqual(len(out), 1)
        return out[0].status, c

    def test_what_is_too_old(self):
        for age_ms, reorder_ms, status in ((1400, 1400, OK), (480, 400, OK), (800, 400, TOO_OLD), (400, 60, TOO_OLD), (400, 0, TOO_OLD)):
            with self.subTest(age_ms=age_ms, reorder_ms=reorder_ms):
                got, c = self.emitted(meta(0, age_ms, reorder_ms))
                self.assertIs(got, status)
                self.assertEqual((c.in_deadline, c.dropped_age, c.late, c.late_b_frames, c.last_degrade_ns > 0),
                                 (0, 0, 1, 1, False) if status is OK else (0, 1, 0, 0, True))

    def test_a_sample_that_the_engine_held_back(self):  # (results are written too slowly): too old, it is dropped at once
        eng, _ = self.engine()
        for seq, (age_ms, reorder_ms, status) in enumerate(((900, 850, OK), (900, 400, TOO_OLD))):
            publish(eng.transport, meta(seq, age_ms, reorder_ms))
            with mock.patch.object(eng.detector, "wait_idle") as wait_idle:
                eng._submit_item(eng.transport.receive(1), held=True)
            self.assertEqual(wait_idle.call_count, status is OK)
            self.assertIs(eng.detector.results.get(timeout=10).status, status)
            self.assertEqual(len(eng._to_shed), status is TOO_OLD)

    def test_late_results(self):
        # (latency without the decoder's wait, that wait) -> P, late, late_b_frames, degraded
        for latency_ms, reorder_ms, want in ((0, 0, (1, 0, 0, False)), (0, 90, (1, 0, 0, False)), (0, 250, (0, 1, 1, False)),
                                             (250, 0, (0, 1, 0, True)), (250, 90, (0, 1, 0, True)),
                                             (120, 100, (0, 1, 1, False)), (220, 400, (0, 1, 0, True))):
            with self.subTest(latency_ms=latency_ms, reorder_ms=reorder_ms):
                status, c = self.emitted(meta(0, latency_ms + reorder_ms, reorder_ms))
                self.assertIs(status, OK)
                self.assertEqual((c.in_deadline, c.late, c.late_b_frames, c.last_degrade_ns > 0), want)
                recorded = c.distributions()  # with the wait
                self.assertGreaterEqual(recorded["age_ms"]["max"], latency_ms + reorder_ms)
                self.assertGreaterEqual(recorded["latency_ms"]["max"], recorded["age_ms"]["max"])

    def test_how_long_the_oldest_sample_waits_for_the_engine(self):
        eng, _ = self.engine()
        self.assertTrue(eng._take(SimpleNamespace(meta=meta(0, 2500, 2000), slot=None)))
        depth, age_s = eng.emit_backlog()
        self.assertEqual(depth, 1)
        self.assertAlmostEqual(age_s, 0.5, delta=0.3)


class RecordTests(unittest.TestCase):
    def test_the_counters_and_the_state(self):
        registry = CounterRegistry()
        c = registry.channel("c")
        c.status, c.last_sample_ns, c.last_emit_ns = "streaming", time.monotonic_ns(), time.monotonic_ns()
        c.samples, c.in_deadline, c.late, c.late_b_frames = 50, 30, 20, 20
        snap = c.snapshot()
        self.assertEqual((snap["late"], snap["late_b_frames"], snap["analysis_state"]), (20, 20, "normal"))
        self.assertFalse(snap["kpi01"]["samples_complete"])  # KPI-01 counts them as missed
        self.assertIn('qsentry_channel_late_b_frames_total{channel="c"} 20\n', registry.prometheus_text())

    def test_the_rate_control_of_an_ingest_worker_gets_them(self):
        main, worker = ChannelCounters("c"), ChannelCounters("c")
        main.in_deadline, main.late, main.dropped_age, main.infer_errors, main.late_b_frames = 1, 2, 3, 4, 5
        worker.apply_feedback(json.loads(json.dumps(main.feedback())))
        self.assertEqual((worker.in_deadline, worker.late, worker.dropped_age, worker.infer_errors, worker.late_b_frames),
                         (1, 2, 3, 4, 5))
        self.assertNotIn("late_b_frames", worker.ingest_report())  # the inference process counts them

    def test_the_line_of_a_result(self):
        clock = LiveClock()
        with tempfile.TemporaryDirectory() as d:
            sink = JsonlSink(Path(d) / "results.jsonl", [clock], live=True)
            self.addCleanup(sink.close)
            for reorder_ms, want in ((0, None), (320, 320.0)):
                m = meta(0, 0, reorder_ms)
                start = m.t_recv_ns + 350 * MS
                r = InferResult(meta=m, status=OK, detections=Detections.empty(), model_id="m@1", model_sha256="a" * 64,
                                precision="f32", t_infer_start_ns=start, t_infer_end_ns=start + 20 * MS, config_sha256="b" * 64)
                r.t_emit_ns = start + 25 * MS
                perf = sink.record(r)["perf"]
                self.assertEqual((perf["age_ms"], perf["latency_ms"], perf.get("reorder_ms")), (350.0, 375.0, want))


if __name__ == "__main__":
    unittest.main()
