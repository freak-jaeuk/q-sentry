"""InferEngine and OpenVINODetector failure handling, age rule and drop records (no model files).

* C-04: one failed inference must become one ``error`` result; inference goes on, ``stop``
  returns and every sample gets exactly one result.
* C-08 / R-10: the age rule uses the real inference start (after waiting for a free request).
* R-07: a sample dropped at ingest for lack of a slot gets a ``dropped_no_slot`` record.
* R-12: age drops mark the channel 'degraded'; ages at inference start are recorded.
"""

import queue
import threading
import time
import unittest

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.types import Detections, InferResult, ResizeInfo, ResizeMode, ResultStatus, SampleMeta
from qsentry.infer.engine import InferEngine
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport

INFO = ResizeInfo(ResizeMode.STRETCH, 8, 8, 8, 8, 1.0, 1.0)


def meta(seq: int, t_recv_ns: int = 0, ch: int = 0) -> SampleMeta:
    return SampleMeta(f"c{ch}", ch, seq, seq, seq * 0.2, t_recv_ns, t_recv_ns, "recv", t_recv_ns, INFO)


def publish(transport: InProcTransport, m: SampleMeta) -> None:
    lease = transport.acquire()
    lease.array[:] = 0
    transport.publish(lease, m)


class _TinyAdapter:
    """Feeds a tiny OpenVINO model; inference of sample seq 3 fails inside the request."""

    thresholds: dict = {}

    def inputs(self, frame, m: SampleMeta) -> dict:
        return {"x": np.zeros(4 if m.seq == 3 else 6, np.float32)}  # 4 cannot be reshaped to [3, -1]

    def decode(self, outputs, m: SampleMeta) -> Detections:
        return Detections.empty()


def tiny_detector(clock):
    import openvino as ov
    import openvino.opset13 as ops

    from qsentry.infer.runtime import OpenVINODetector

    p = ops.parameter([-1], ov.Type.f32, name="x")
    r = ops.reshape(p, ops.constant(np.array([3, -1], np.int64)), special_zero=False)
    compiled = ov.Core().compile_model(ov.Model([ops.result(r)], [p], "tiny"), "CPU", {"INFERENCE_NUM_THREADS": 1})
    return OpenVINODetector.from_compiled(compiled, _TinyAdapter(), lambda m: clock, model_id="tiny@0",
                                          model_sha256="0" * 64, jobs=2, config_sha256="c" * 64)


class _StandIn:
    """Detector surface without OpenVINO: ``requests`` parallel slots of ``infer_s`` each.

    ``submit`` blocks while every request is busy, like ``AsyncInferQueue.start_async``;
    ``wait_idle`` blocks until one is free, like ``get_idle_request_id``.
    """

    model_id, model_sha256, precision = "stand-in@0", "0" * 64, "f32"

    def __init__(self, clock, infer_s: float = 0.0, requests: int = 4, lose: set[int] = frozenset(),
                 fail_wait_all: bool = False) -> None:
        self.clock = clock
        self.infer_s = infer_s
        self.results: queue.SimpleQueue = queue.SimpleQueue()
        self._sem = threading.Semaphore(requests)
        self._requests = requests
        self.lose = set(lose)
        self.fail_wait_all = fail_wait_all
        self.started: list[tuple[SampleMeta, int, int]] = []  # (meta, t_start passed in, real start)

    def wait_idle(self) -> None:
        self._sem.acquire()
        self._sem.release()

    def submit(self, frame, m: SampleMeta, t_start_ns: int) -> None:
        self._sem.acquire()
        self.started.append((m, t_start_ns, self.clock.now_ns()))

        def work():
            time.sleep(self.infer_s)
            if m.seq not in self.lose:
                self.results.put(InferResult(meta=m, status=ResultStatus.OK, detections=Detections.empty(),
                                             model_id=self.model_id, model_sha256=self.model_sha256,
                                             precision=self.precision, t_infer_start_ns=t_start_ns,
                                             t_infer_end_ns=self.clock.now_ns()))
            self._sem.release()

        threading.Thread(target=work, daemon=True).start()

    def wait_all(self) -> None:
        for _ in range(self._requests):
            self._sem.acquire()
        for _ in range(self._requests):
            self._sem.release()
        if self.fail_wait_all:
            raise RuntimeError("request queue poisoned")


class InferFailureTests(unittest.TestCase):
    def test_failed_request_becomes_one_error_result(self):
        clock = VideoClock()
        det = tiny_detector(clock)
        self.addCleanup(det.close)  # after eng.stop(): the queue and the compiled model, not kept to the end
        tr = InProcTransport((8, 8, 3), 16)
        counters = [ChannelCounters("c0")]
        emitted: list[InferResult] = []
        eng = InferEngine(tr, det, [clock], counters, live=False, sinks=[emitted.append])
        eng.start()
        for seq in range(10):
            publish(tr, meta(seq))
            time.sleep(0.02)
        deadline = time.monotonic() + 10
        while len(emitted) < 10 and time.monotonic() < deadline:
            time.sleep(0.05)
        submit_alive = eng._submit_thread.is_alive()
        eng.stop(timeout_s=10)
        self.assertTrue(submit_alive)
        self.assertFalse(eng._emit_thread.is_alive())
        self.assertEqual([r.meta.seq for r in emitted], list(range(10)))  # in order, each exactly once
        status = {r.meta.seq: r.status for r in emitted}
        self.assertEqual(status[3], ResultStatus.ERROR)
        self.assertTrue(all(status[s] is ResultStatus.OK for s in range(10) if s != 3), status)
        self.assertEqual(counters[0].infer_errors, 1)
        self.assertGreaterEqual(det.queue_rebuilds, 1)
        self.assertEqual(det.describe()["infer_failures"], 1)
        self.assertEqual(tr.free_slots(), 16)
        self.assertTrue(all(r.config_sha256 == "c" * 64 for r in emitted))

    def test_stop_survives_a_failing_wait_all_and_drains_the_reorder_buffer(self):
        clock = VideoClock()
        det = _StandIn(clock, lose={2}, fail_wait_all=True)  # seq 2 never completes
        tr = InProcTransport((8, 8, 3), 16)
        emitted: list[InferResult] = []
        eng = InferEngine(tr, det, [clock], [ChannelCounters("c0")], live=False, sinks=[emitted.append])
        eng.start()
        for seq in range(6):
            publish(tr, meta(seq))
        time.sleep(0.3)
        self.assertEqual([r.meta.seq for r in emitted], [0, 1])  # 3.. wait behind the hole
        with self.assertLogs("qsentry.infer.engine", level="WARNING"):
            eng.stop(timeout_s=5)
        self.assertFalse(eng._emit_thread.is_alive())
        self.assertEqual([r.meta.seq for r in emitted], [0, 1, 3, 4, 5])

    def test_submit_error_is_an_error_result_and_the_slot_returns(self):
        class _Broken(_StandIn):
            def submit(self, frame, m, t_start_ns):
                if m.seq == 1:
                    raise ValueError("adapter cannot build inputs")
                super().submit(frame, m, t_start_ns)

        clock = VideoClock()
        tr = InProcTransport((8, 8, 3), 4)
        counters = [ChannelCounters("c0")]
        emitted: list[InferResult] = []
        eng = InferEngine(tr, _Broken(clock), [clock], counters, live=False, sinks=[emitted.append])
        eng.start()
        for seq in range(3):
            publish(tr, meta(seq))
        time.sleep(0.3)
        eng.stop(timeout_s=5)
        self.assertEqual([(r.meta.seq, r.status.value) for r in emitted], [(0, "ok"), (1, "error"), (2, "ok")])
        self.assertEqual((counters[0].infer_errors, eng.submit_errors, tr.free_slots()), (1, 1, 4))


class AgeRuleTests(unittest.TestCase):
    def test_age_is_checked_at_the_real_inference_start(self):
        # C-08 / R-10: one request of 200 ms, three fresh frames at once. Without waiting for a free
        # request first, the third frame would start at about 400 ms although it was checked at 0 ms.
        clock = LiveClock()
        det = _StandIn(clock, infer_s=0.200, requests=1)
        tr = InProcTransport((8, 8, 3), 8)
        counters = [ChannelCounters("c0")]
        emitted: list[InferResult] = []
        eng = InferEngine(tr, det, [clock], counters, live=True, frame_age_drop_ms=300, deadline_ms=200,
                          sinks=[emitted.append])
        now = clock.now_ns()
        for seq in range(3):
            publish(tr, meta(seq, t_recv_ns=now))
        eng.start()
        time.sleep(1.0)
        eng.stop(timeout_s=5)
        real_ages = [(t_real - m.t_recv_ns) / 1e6 for m, _, t_real in det.started]
        self.assertEqual(counters[0].dropped_age + len(det.started), 3)
        self.assertGreaterEqual(counters[0].dropped_age, 1)
        self.assertTrue(all(a <= 305 for a in real_ages), real_ages)
        for m, t_start, t_real in det.started:  # perf.age_ms is the real start, not the check time
            self.assertLessEqual(abs(t_real - t_start) / 1e6, 5.0)
        self.assertEqual([r.meta.seq for r in emitted], [0, 1, 2])

    def test_age_drop_marks_channel_degraded_and_ages_are_recorded(self):
        # R-12: writer-side degradation stamp; age at inference start per OK result
        clock = LiveClock()
        det = _StandIn(clock)
        tr = InProcTransport((8, 8, 3), 8)
        c = ChannelCounters("c0")
        c.status = "streaming"
        c.last_sample_ns = time.monotonic_ns()
        eng = InferEngine(tr, det, [clock], [c], live=True, frame_age_drop_ms=300, deadline_ms=200)
        eng.start()
        publish(tr, meta(0, t_recv_ns=clock.now_ns()))
        time.sleep(0.2)
        self.assertEqual(c.snapshot()["analysis_state"], "normal")
        publish(tr, meta(1, t_recv_ns=clock.now_ns() - 400_000_000))  # 400 ms old on arrival
        time.sleep(0.2)
        eng.stop(timeout_s=5)
        snap = c.snapshot()
        self.assertEqual((snap["in_deadline"], snap["dropped_age"]), (1, 1))
        self.assertEqual(snap["analysis_state"], "degraded")
        self.assertEqual(snap["age_ms"]["n"], 1)
        self.assertLess(snap["age_ms"]["p50"], 100)


class DropRecordTests(unittest.TestCase):
    def test_slotless_item_becomes_a_dropped_no_slot_record(self):
        # R-07: one record per sequence number, in order; the emit thread counts nothing for it
        clock = VideoClock()
        tr = InProcTransport((8, 8, 3), 4)
        c = ChannelCounters("c0")
        emitted: list[InferResult] = []
        eng = InferEngine(tr, _StandIn(clock), [clock], [c], live=False, sinks=[emitted.append])
        eng.start()
        publish(tr, meta(0))
        tr.publish_drop(meta(1))
        publish(tr, meta(2))
        time.sleep(0.3)
        eng.stop(timeout_s=5)
        self.assertEqual([(r.meta.seq, r.status.value) for r in emitted],
                         [(0, "ok"), (1, "dropped_no_slot"), (2, "ok")])
        self.assertEqual((c.dropped_no_slot, c.in_deadline), (0, 2))  # ingest is the counter's writer
        self.assertEqual(tr.free_slots(), 4)

    def test_failing_sink_is_counted_and_logged_once(self):
        def bad_sink(_result):
            raise OSError(28, "No space left on device")

        clock = VideoClock()
        tr = InProcTransport((8, 8, 3), 8)
        eng = InferEngine(tr, _StandIn(clock), [clock], [ChannelCounters("c0")], live=False, sinks=[bad_sink])
        with self.assertLogs("qsentry.infer.engine", level="ERROR") as logs:
            eng.start()
            for seq in range(5):
                publish(tr, meta(seq))
            time.sleep(0.3)
            eng.stop(timeout_s=5)
        self.assertEqual(eng.sink_errors, 5)
        self.assertEqual(sum("result sink failed" in line for line in logs.output), 1)


if __name__ == "__main__":
    unittest.main()
