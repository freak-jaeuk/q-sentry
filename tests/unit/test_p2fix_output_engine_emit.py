"""InferEngine emit backlog, stop and accounting (P2R-01 (a), P2R-11, P2R-61; contracts K10, K13).

* P2R-11: the submit thread hands a sample on only while ``emit_backlog_limit`` samples are handed
  on and not emitted, in both modes, and holds the rest back with their transport slots; while it
  holds back it takes every pending sample from the transport. In video-clock mode the lead of
  ingest over the emit thread stays within the transport slots plus that bound (it grew without
  bound). In live mode the records made from held-back samples are shed (results line and
  counters, no rules, no incident layer), so the whole backlog stays bounded when a full emit
  costs several input intervals, also at 320 samples/s (it grew without bound: in the result
  queue, then in the held-back samples, then, at high input rates, in the transport queue, none of
  which a gauge showed). ``emit_backlog()`` and ``emit_status()`` report every sample taken from
  the transport and not emitted (held back included) and how long the first taken has been
  waiting (live mode: since its receive time).
* P2R-01 (a): ``stop()`` returns whether the emit thread ended. In video-clock mode it waits as
  long as results come out (also through one result that waits long, like a media request in
  video-clock mode) and gives up only after no progress for the stall bound; live mode keeps a
  bounded join. ``results_unemitted`` counts what the engine took from the transport and never
  emitted, held-back samples included.
* P2R-61: the emit thread's CPU time and share of a core.

No model files: a stand-in detector completes every frame at once.
"""

import queue
import threading
import time
import unittest
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
import qsentry.infer.engine as engine_mod
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.event_types import RuleOutput
from qsentry.common.types import Detections, InferResult, ResizeInfo, ResizeMode, ResultStatus, SampleMeta
from qsentry.infer.engine import InferEngine
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport

INFO = ResizeInfo(ResizeMode.STRETCH, 8, 8, 8, 8, 1.0, 1.0)


def meta(seq: int, t_recv_ns: int = 0, ch: int = 0) -> SampleMeta:
    return SampleMeta(f"c{ch}", ch, seq, seq, seq * 0.2, t_recv_ns, t_recv_ns, "recv", t_recv_ns, INFO)


class _Det:
    """Detector surface without OpenVINO: every frame completes at once (``delay`` holds chosen
    sequence numbers back for that long, as a request still in inference; ``lost`` never complete,
    as a callback that never runs; ``idle_gate``, once cleared, blocks ``wait_idle``)."""

    model_id, model_sha256, precision = "stand-in@0", "0" * 64, "f32"

    def __init__(self, clock, jobs: int = 2, delay: dict[int, float] | None = None, lost=()) -> None:
        self.clock = clock
        self.jobs = jobs
        self.delay = dict(delay or {})
        self.lost = set(lost)
        self.idle_gate = threading.Event()
        self.idle_gate.set()
        self.results: queue.SimpleQueue = queue.SimpleQueue()

    def wait_idle(self) -> None:
        self.idle_gate.wait(30)

    def _done(self, m: SampleMeta, t_start_ns: int) -> None:
        self.results.put(InferResult(meta=m, status=ResultStatus.OK, detections=Detections.empty(),
                                     model_id=self.model_id, model_sha256=self.model_sha256,
                                     precision=self.precision, t_infer_start_ns=t_start_ns,
                                     t_infer_end_ns=self.clock.now_ns()))

    def submit(self, frame, m: SampleMeta, t_start_ns: int) -> None:
        if m.seq in self.lost:
            return
        if m.seq in self.delay:
            threading.Timer(self.delay[m.seq], self._done, (m, t_start_ns)).start()
        else:
            self._done(m, t_start_ns)

    def wait_all(self) -> None:
        if self.delay:
            time.sleep(max(self.delay.values()) + 0.05)


class _Sink:
    """Result sink with a per-result delay; ``block_at`` blocks that result (0-based count) until
    ``release`` is set."""

    def __init__(self, delay_s: float = 0.0, block_at: int | None = None, block_s: float | None = None) -> None:
        self.delay_s = delay_s
        self.block_at = block_at
        self.block_s = block_s
        self.release = threading.Event()
        self.blocked = threading.Event()
        self.results: list[InferResult] = []

    def __call__(self, result: InferResult) -> None:
        if self.block_at is not None and len(self.results) == self.block_at:
            self.blocked.set()
            self.release.wait(self.block_s if self.block_s is not None else 60.0)
        if self.delay_s:
            time.sleep(self.delay_s)
        self.results.append(result)


class _SlowRules:
    """Rule-engine stand-in whose update costs ``cost_s`` on the emit thread (the emit path's
    expensive part, which a shed record skips). ``seen``: (seq, observed) of every update."""

    def __init__(self, cost_s: float, ch: int = 0) -> None:
        self.cost_s = cost_s
        self.ch = ch
        self.seen: list[tuple[int, bool]] = []

    def update(self, *, seq, t_s, wall_s, observed, **_kw) -> RuleOutput:
        time.sleep(self.cost_s)
        self.seen.append((seq, bool(observed)))
        return RuleOutput(f"c{self.ch}", self.ch, seq, t_s, wall_s, bool(observed))

    def stats(self) -> dict:
        return {}


def publish(tr: InProcTransport, m: SampleMeta) -> None:
    lease = tr.acquire()
    lease.array[:] = 0
    tr.publish(lease, m)


def publish_live(tr: InProcTransport, m: SampleMeta) -> None:
    """Live ingest: a slot if one is free, else a drop record."""
    lease = tr.acquire()
    if lease is None:
        tr.publish_drop(m)
    else:
        lease.array[:] = 0
        tr.publish(lease, m)


def wait_until(pred, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def make(live: bool, slots: int = 64, sink: _Sink | None = None, det: _Det | None = None, **kw):
    clock = LiveClock() if live else VideoClock()
    tr = InProcTransport((8, 8, 3), slots)
    counters = [ChannelCounters("c0")]
    det = det if det is not None else _Det(clock)
    sink = sink if sink is not None else _Sink()
    eng = InferEngine(tr, det, [clock], counters, live=live, frame_age_drop_ms=300, deadline_ms=200,
                      sinks=[sink], **kw)
    return eng, tr, det, sink, counters, clock


class StopTests(unittest.TestCase):
    def test_video_stop_waits_while_the_emit_thread_progresses(self):
        # 30 results at 50 ms each take 1.5 s; a 0.3 s join returned before (C022: lost tail).
        eng, tr, _det, sink, _c, _clock = make(False, sink=_Sink(delay_s=0.05))
        eng.start()
        for seq in range(30):
            publish(tr, meta(seq))
        ended = eng.stop(timeout_s=0.3)
        self.assertIs(ended, True)
        self.assertFalse(eng._emit_thread.is_alive())
        self.assertEqual([r.meta.seq for r in sink.results], list(range(30)))
        self.assertEqual(eng.results_unemitted, 0)

    def test_video_stop_waits_through_one_long_result(self):
        # One result waits 1.5 s (in video-clock mode a media request waits up to 120 s for room):
        # no progress for longer than timeout_s, but far below the stall bound.
        eng, tr, _det, sink, _c, _clock = make(False, sink=_Sink(block_at=3, block_s=1.5))
        eng.start()
        for seq in range(8):
            publish(tr, meta(seq))
        self.assertTrue(sink.blocked.wait(5))
        self.assertIs(eng.stop(timeout_s=0.3), True)
        self.assertEqual(len(sink.results), 8)

    def test_video_stop_gives_up_after_the_stall_bound_and_counts_unemitted(self):
        sink = _Sink(block_at=2)
        eng, tr, _det, _sink, _c, _clock = make(False, sink=sink)
        eng.start()
        try:
            for seq in range(10):
                publish(tr, meta(seq))
            self.assertTrue(sink.blocked.wait(5))
            with mock.patch.object(engine_mod, "_EMIT_STALL_S", 0.5, create=True):
                t0 = time.monotonic()
                ended = eng.stop(timeout_s=0.3)
                took = time.monotonic() - t0
            self.assertFalse(ended)
            self.assertLess(took, 5.0)
            # Received 10, emitted 2 (the third is stuck in its sink call): 8 never came out.
            self.assertEqual(eng.received, 10)
            self.assertEqual(eng.results_unemitted, 8)
            st = eng.emit_status()
            self.assertEqual((st["emit_alive"], st["results_unemitted"]), (True, 8))
            self.assertEqual(st["emit_queue_depth"], 8)  # 1 being emitted + 7 queued
        finally:
            sink.release.set()
            eng._emit_thread.join(10)
        self.assertEqual(eng.results_unemitted, 0)  # it caught up after all
        self.assertFalse(eng.emit_status()["emit_alive"])

    def test_unemitted_counts_held_back_samples_when_the_submit_thread_is_stuck_at_stop(self):
        # R1-8: the emit thread is stuck and the submit thread hangs in wait_idle at stop with
        # samples still held back: those were taken from the transport and must count too.
        sink = _Sink(block_at=0)
        eng, tr, det, _sink, _c, _clock = make(False, sink=sink)
        bound = eng.emit_backlog_limit
        eng.start()
        try:
            for seq in range(bound):
                publish(tr, meta(seq))
            self.assertTrue(sink.blocked.wait(5))
            self.assertTrue(wait_until(lambda: tr.pending() == 0, 5))
            det.idle_gate.clear()  # from now on wait_idle hangs (a busy or broken runtime)
            for seq in range(bound, bound + 4):
                publish(tr, meta(seq))
            self.assertTrue(wait_until(lambda: tr.pending() == 0, 5))
            time.sleep(0.1)
            with mock.patch.object(engine_mod, "_EMIT_STALL_S", 0.3, create=True):
                self.assertFalse(eng.stop(timeout_s=0.3))
            self.assertTrue(eng._submit_thread.is_alive())  # stuck in wait_idle
            self.assertEqual(eng.results_unemitted, bound + 4)  # nothing emitted, 4 of them held back
            self.assertEqual(eng.emit_status()["results_unemitted"], bound + 4)
        finally:
            det.idle_gate.set()
            sink.release.set()
            eng._submit_thread.join(10)
            eng._emit_thread.join(10)

    def test_live_stop_keeps_a_bounded_join(self):
        sink = _Sink(block_at=0)
        eng, tr, _det, _sink, _c, clock = make(True, sink=sink)
        eng.start()
        try:
            publish(tr, meta(0, t_recv_ns=clock.now_ns()))
            self.assertTrue(sink.blocked.wait(5))
            t0 = time.monotonic()
            self.assertIs(eng.stop(timeout_s=0.3), False)
            self.assertLess(time.monotonic() - t0, 3.0)
            self.assertEqual(eng.results_unemitted, 1)
        finally:
            sink.release.set()
            eng._emit_thread.join(10)

    def test_stall_bound_exceeds_the_media_video_wait(self):
        import inspect

        from qsentry.media.worker import MediaWorker

        wait = inspect.signature(MediaWorker.__init__).parameters["video_wait_s"].default
        self.assertGreater(engine_mod._EMIT_STALL_S, wait)


class BacklogTests(unittest.TestCase):
    def test_backlog_bound_follows_the_infer_requests(self):
        clock = VideoClock()
        tr = InProcTransport((8, 8, 3), 4)
        for jobs, bound in ((1, 8), (4, 8), (6, 12)):
            eng = InferEngine(tr, _Det(clock, jobs=jobs), [clock], [ChannelCounters("c0")], live=False)
            self.assertEqual(eng.emit_backlog_limit, bound)
        eng = InferEngine(tr, _Det(clock), [clock], [ChannelCounters("c0")], live=False, emit_backlog_limit=3)
        self.assertEqual(eng.emit_backlog_limit, 3)

    def test_video_clock_ingest_lead_stays_within_slots_plus_backlog(self):
        # C034 (x-det-5): a slow emit thread let ingest run ahead without bound (234 samples).
        slots, n = 4, 60
        eng, tr, det, sink, _c, _clock = make(False, slots=slots, sink=_Sink(delay_s=0.02))
        bound = slots + max(8, 2 * det.jobs) + 1
        leads: list[int] = []

        def ingest():  # video-clock ingest: number the sample, then wait for a slot
            for seq in range(n):
                leads.append(seq - eng.emitted_seq(0))
                lease = None
                while lease is None:
                    lease = tr.acquire(timeout_s=0.05)
                lease.array[:] = 0
                tr.publish(lease, meta(seq))

        eng.start()
        feeder = threading.Thread(target=ingest)
        feeder.start()
        feeder.join(30)
        ended = eng.stop(timeout_s=5)
        self.assertLessEqual(max(leads), bound, leads)
        self.assertIs(ended, True)
        self.assertEqual([r.meta.seq for r in sink.results], list(range(n)))
        self.assertEqual(eng.emit_shed, 0)  # video-clock mode never sheds: results depend on the input only

    def test_live_slow_emit_keeps_the_whole_backlog_bounded(self):
        # C034 (x-perf-3), R1-1/R1-2: live, a full emit costs 25 ms (40/s) against 100 samples/s.
        # Every sample cost a full emit before, so the backlog grew without bound (in the result
        # queue, then in the held-back samples), with queue_depth 0. Now the records made from
        # held-back samples are shed and only young samples are inferred and emitted in full.
        rules = _SlowRules(0.025)
        eng, tr, det, sink, counters, clock = make(True, slots=4, rules=[rules])
        n = 200
        lags, reported = [], []
        eng.start()
        try:
            for seq in range(n):
                publish_live(tr, meta(seq, t_recv_ns=clock.now_ns()))
                lags.append(seq + 1 - len(sink.results))  # samples not written yet, wherever they wait
                if hasattr(eng, "emit_backlog"):  # (absent on the start tree: the lag fails it first)
                    reported.append(eng.emit_backlog()[0])
                time.sleep(0.01)
        finally:
            ended = eng.stop(timeout_s=10)
        # 8 handed on plus what arrives while they are emitted in full (about 0.2 s of input) and
        # the slots; it reached about 120 in this scenario before the fix.
        self.assertLessEqual(max(lags), 60, lags)
        self.assertLessEqual(max(reported), 60, reported)
        self.assertIs(ended, True)
        self.assertEqual([r.meta.seq for r in sink.results], list(range(n)))  # one result per sample
        statuses = [r.status for r in sink.results]
        ok = [r.meta.seq for r in sink.results if r.status is ResultStatus.OK]
        self.assertTrue(ok)
        # Every observation still went through the rules; shed records did not.
        self.assertEqual([s for s, observed in rules.seen if observed], ok)
        self.assertGreater(eng.emit_shed, 0)
        self.assertEqual(len(rules.seen) + eng.emit_shed, n)
        self.assertEqual(counters[0].dropped_age, statuses.count(ResultStatus.DROPPED_AGE))
        self.assertEqual(eng.emitted, n)
        self.assertEqual(eng.emit_status()["emit_shed"], eng.emit_shed)

    def test_live_overload_at_320_samples_per_s_keeps_the_backlog_bounded_and_reported(self):
        # R2-1: 64 channels x 5 fps = 320 samples/s (the documented per-process capacity) against a
        # full emit of 10 ms (3.2 x the input interval; a sleep, so the test spends little CPU).
        # While holding back, the submit thread took one sample per wake: the rest waited in the
        # transport queue and were handed on with room, so their drop records cost full emits; the
        # lag grew by about 100 samples/s (over 1000 after 10 s) while emit_queue_depth read 16-17.
        n_ch, fps, ticks, cost_s = 64, 5.0, 30, 0.010
        clock = LiveClock()
        tr = InProcTransport((8, 8, 3), n_ch)  # one slot per channel: held samples make ingest drop too
        counters = [ChannelCounters(f"c{i}") for i in range(n_ch)]
        rules = [_SlowRules(cost_s, ch=i) for i in range(n_ch)]
        sink = _Sink()
        eng = InferEngine(tr, _Det(clock, jobs=8), [clock] * n_ch, counters, live=True, frame_age_drop_ms=300,
                          deadline_ms=200, sinks=[sink], rules=rules)
        lags, reported, published = [], [], 0
        eng.start()
        try:
            t_next = time.monotonic()
            for seq in range(ticks):
                # At each tick start: samples not written yet, wherever they wait, and the gauge.
                lags.append(published - len(sink.results))
                if hasattr(eng, "emit_backlog"):  # (absent on the start tree: the lag fails it first)
                    reported.append(eng.emit_backlog()[0])
                for ch in range(n_ch):
                    publish_live(tr, meta(seq, t_recv_ns=clock.now_ns(), ch=ch))
                    published += 1
                t_next += 1.0 / fps
                time.sleep(max(0.0, t_next - time.monotonic()))
        finally:
            ended = eng.stop(timeout_s=20)
        # About 16 handed on plus the samples of the age limit and of 16 full emits (0.46 s of
        # input, about 150), whatever the run time; the lag only grew before.
        self.assertLessEqual(max(lags), 300, lags)
        # The gauge covers the backlog: at a tick start only what the transport still holds is
        # outside it (it read 16-17 while the lag passed 1000).
        self.assertLessEqual(max(lag - rep for lag, rep in zip(lags, reported)), n_ch, list(zip(lags, reported)))
        self.assertIs(ended, True)
        self.assertEqual(len(sink.results), published)
        for ch in range(n_ch):  # one result per sample, in order; every observation went through the rules
            mine = [r for r in sink.results if r.meta.channel_idx == ch]
            self.assertEqual([r.meta.seq for r in mine], list(range(ticks)))
            ok = [r.meta.seq for r in mine if r.status is ResultStatus.OK]
            self.assertEqual([s for s, observed in rules[ch].seen if observed], ok)
        self.assertTrue(any(r.status is ResultStatus.OK for r in sink.results))
        self.assertGreater(eng.emit_shed, 0)
        self.assertEqual(sum(len(r.seen) for r in rules) + eng.emit_shed, published)

    def test_holding_back_takes_every_pending_sample(self):
        # R2-1: while holding back, the submit thread takes everything the transport has pending
        # into its held-back samples. It took one sample per 10 ms wake: 200 samples needed about
        # 2 s, and the rest waited in the transport queue, outside the backlog and its gauges.
        slots, extra = 256, 200
        sink = _Sink(block_at=0)
        eng, tr, _det, _sink, _c, _clock = make(False, slots=slots, sink=sink)
        bound = eng.emit_backlog_limit
        eng.start()
        try:
            for seq in range(bound):
                publish(tr, meta(seq))
            self.assertTrue(sink.blocked.wait(5))
            self.assertTrue(wait_until(lambda: tr.pending() == 0, 5))
            for seq in range(bound, bound + extra):
                publish(tr, meta(seq))
            self.assertTrue(wait_until(lambda: tr.pending() == 0, 1.0), f"{tr.pending()} still in the transport")
            self.assertEqual(eng.received, bound + extra)
            self.assertEqual(len(eng._parked), extra)
            self.assertEqual(eng.emit_backlog()[0], bound + extra)
            self.assertEqual(tr.free_slots(), slots - extra)  # held back with their slots
        finally:
            sink.release.set()
        self.assertTrue(eng.stop(timeout_s=10))
        self.assertEqual([r.meta.seq for r in sink.results], list(range(bound + extra)))
        self.assertEqual(tr.free_slots(), slots)

    def test_live_oldest_age_counts_from_the_receive_time(self):
        # R2-2: in live mode the oldest sample's age starts at its receive time (t_recv_ns, the
        # start of its age and latency), so a wait before the engine took it counts; it started
        # when the engine took it, which left the transport wait out.
        sink = _Sink(block_at=0)
        eng, tr, _det, _sink, _c, clock = make(True, sink=sink)
        eng.start()
        try:
            publish(tr, meta(0, t_recv_ns=clock.now_ns() - 250_000_000))  # received 0.25 s ago
            self.assertTrue(sink.blocked.wait(5))
            depth, age = eng.emit_backlog()
            self.assertEqual(depth, 1)
            self.assertGreaterEqual(age, 0.25)
            self.assertLess(age, 5.0)
            self.assertGreaterEqual(eng.emit_status()["emit_oldest_age_s"], 0.25)
        finally:
            sink.release.set()
        self.assertTrue(eng.stop(timeout_s=5))
        self.assertEqual(eng.emit_backlog(), (0, 0.0))

    def test_held_back_samples_count_in_the_reported_backlog(self):
        # R1-1: the samples the submit thread holds back are part of the emit backlog: depth and
        # age report them (they read the bound and the result queue's age before).
        sink = _Sink(block_at=0)
        eng, tr, _det, _sink, _c, clock = make(True, sink=sink)
        bound = eng.emit_backlog_limit
        eng.start()
        try:
            t0 = time.monotonic()
            for seq in range(bound + 6):
                publish(tr, meta(seq, t_recv_ns=clock.now_ns()))
            self.assertTrue(sink.blocked.wait(5))
            self.assertTrue(wait_until(lambda: len(eng._parked) == 6, 5))
            time.sleep(0.4)
            depth, age = eng.emit_backlog()
            st = eng.emit_status()
            self.assertEqual(depth, bound + 6)
            self.assertEqual(st["emit_queue_depth"], bound + 6)
            self.assertGreaterEqual(age, 0.35)
            self.assertLessEqual(age, time.monotonic() - t0 + 0.01)
        finally:
            sink.release.set()
        self.assertTrue(eng.stop(timeout_s=5))
        self.assertEqual([r.meta.seq for r in sink.results], list(range(bound + 6)))
        # The six held back passed the age limit while held: age-dropped and shed.
        self.assertEqual([r.status for r in sink.results[bound:]], [ResultStatus.DROPPED_AGE] * 6)
        self.assertEqual(eng.emit_shed, 6)
        self.assertEqual(eng.emit_backlog(), (0, 0.0))

    def test_backlog_reports_depth_and_oldest_age(self):
        sink = _Sink(block_at=0)
        eng, tr, _det, _sink, _c, _clock = make(False, sink=sink)
        self.assertEqual(eng.emit_backlog(), (0, 0.0))
        eng.start()
        try:
            for seq in range(5):
                publish(tr, meta(seq))
            self.assertTrue(sink.blocked.wait(5))
            self.assertTrue(wait_until(lambda: eng.received == 5, 5))
            time.sleep(0.4)
            depth, age = eng.emit_backlog()
            self.assertEqual(depth, 5)  # one being emitted, four queued
            self.assertGreaterEqual(age, 0.35)
            st = eng.emit_status()
            self.assertEqual(set(st), {"emit_queue_depth", "emit_oldest_age_s", "emit_alive", "emit_cpu_s",
                                       "emit_shed", "results_unemitted"})
            self.assertEqual((st["emit_alive"], st["results_unemitted"]), (True, 0))  # 0 until stop()
        finally:
            sink.release.set()
        self.assertTrue(eng.stop(timeout_s=5))
        self.assertEqual(eng.emit_backlog(), (0, 0.0))

    def test_samples_in_inference_and_held_for_order_count_in_the_backlog(self):
        # seq 0 is still in inference: 1 and 2 wait in the reorder buffer behind it.
        clock = VideoClock()
        det = _Det(clock, delay={0: 0.6})
        eng, tr, _det, sink, _c, _clock = make(False, det=det)
        eng.start()
        for seq in range(3):
            publish(tr, meta(seq))
        self.assertTrue(wait_until(lambda: eng.received == 3, 2))
        time.sleep(0.3)
        depth, age = eng.emit_backlog()
        self.assertEqual(depth, 3)
        self.assertGreaterEqual(age, 0.25)
        self.assertTrue(eng.stop(timeout_s=5))
        self.assertEqual([r.meta.seq for r in sink.results], [0, 1, 2])

    def test_holding_back_keeps_the_transport_loop_running(self):
        # The shm consumer has no thread of its own: receive() accepts producers and reads their
        # reports and command results. Held-back samples are taken and kept with their slots.
        class _Counting(InProcTransport):
            calls = 0

            def receive(self, timeout_s):
                type(self).calls += 1
                return super().receive(timeout_s)

        clock = VideoClock()
        tr = _Counting((8, 8, 3), 64)
        sink = _Sink(block_at=0)
        eng = InferEngine(tr, _Det(clock), [clock], [ChannelCounters("c0")], live=False, sinks=[sink])
        eng.start()
        try:
            for seq in range(eng.emit_backlog_limit + 4):
                publish(tr, meta(seq))
            self.assertTrue(sink.blocked.wait(5))
            self.assertTrue(wait_until(lambda: len(eng._parked) == 4, 5))
            self.assertEqual(eng._handed, eng.emit_backlog_limit)
            self.assertEqual(eng.received, eng.emit_backlog_limit + 4)  # held back ones included
            self.assertEqual(tr.free_slots(), 64 - 4)  # the held-back samples keep their slots
            before = _Counting.calls
            time.sleep(0.3)
            self.assertGreater(_Counting.calls - before, 5)
        finally:
            sink.release.set()
        self.assertTrue(eng.stop(timeout_s=5))
        self.assertEqual([r.meta.seq for r in sink.results], list(range(eng.emit_backlog_limit + 4)))
        self.assertEqual(tr.free_slots(), 64)

    def test_backpressure_gives_up_after_an_emit_stall_and_resumes(self):
        sink = _Sink(block_at=0)
        eng, tr, det, _sink, _c, _clock = make(False, sink=sink)
        bound = eng.emit_backlog_limit
        with mock.patch.object(engine_mod, "_EMIT_STALL_S", 0.8):
            eng.start()
            try:
                for seq in range(bound + 5):
                    publish(tr, meta(seq))
                self.assertTrue(sink.blocked.wait(5))
                time.sleep(0.2)
                self.assertEqual(eng._handed, bound)  # the rest held back
                with self.assertLogs("qsentry.infer.engine", level="WARNING") as logs:
                    self.assertTrue(wait_until(lambda: eng._handed == bound + 5, 5))
                self.assertTrue(any("no progress" in line and "behind a missing result: none" in line
                                    for line in logs.output), logs.output)
            finally:
                sink.release.set()
            self.assertTrue(wait_until(lambda: len(sink.results) == bound + 5, 5))
            publish(tr, meta(bound + 5))  # the next sample finds the backlog below the bound again
            self.assertTrue(wait_until(lambda: eng._handed == bound + 6, 5))
            self.assertFalse(eng._backpressure_off)  # holding back is armed again
            self.assertTrue(eng.stop(timeout_s=5))

    def test_a_lost_result_names_the_channel_held_for_order(self):
        # R1-7: a sample whose result never comes holds its channel's later results for order, and
        # with them the bound for every channel; the stall warning names the channel.
        clock = VideoClock()
        eng, tr, det, sink, _c, _clock = make(False, det=_Det(clock, lost={0}))
        bound = eng.emit_backlog_limit
        with mock.patch.object(engine_mod, "_EMIT_STALL_S", 0.5):
            eng.start()
            with self.assertLogs("qsentry.infer.engine", level="WARNING") as logs:
                for seq in range(bound + 3):
                    publish(tr, meta(seq))
                self.assertTrue(wait_until(lambda: eng._handed == bound + 3, 5))
            self.assertTrue(any(f"behind a missing result: {{'c0': {bound - 1}}}" in line for line in logs.output),
                            logs.output)
            self.assertEqual(eng.emit_backlog()[0], bound + 3)
            self.assertTrue(eng.stop(timeout_s=5))
        # At stop the held results come out of the gap; the lost sample stays unemitted.
        self.assertEqual([r.meta.seq for r in sink.results], list(range(1, bound + 3)))
        self.assertEqual(eng.results_unemitted, 1)


class EmitCpuTests(unittest.TestCase):
    def test_emit_cpu_seconds_and_cores(self):
        def busy(_result):
            end = time.thread_time() + 0.02
            while time.thread_time() < end:
                pass

        clock = VideoClock()
        tr = InProcTransport((8, 8, 3), 8)
        eng = InferEngine(tr, _Det(clock), [clock], [ChannelCounters("c0")], live=False, sinks=[busy])
        self.assertIsNone(eng.emit_cpu_cores())  # first call: no interval yet
        eng.start()
        for seq in range(5):
            publish(tr, meta(seq))
        self.assertTrue(eng.stop(timeout_s=5))
        self.assertGreaterEqual(eng.emit_status()["emit_cpu_s"], 0.09)
        cores = eng.emit_cpu_cores()
        self.assertIsInstance(cores, float)
        self.assertGreater(cores, 0.0)


if __name__ == "__main__":
    unittest.main()
