"""OpenVINODetector.close, InferEngine.submit_alive and the Pipeline's close helper (design 10장 30).

The detector hands its bound method ``_on_done`` to its AsyncInferQueue, which holds it on the
C++ side: a cycle Python's collector cannot see, so an unclosed detector, its compiled model and
its threads stay until the process ends. ``close`` waits for every request, detaches the callback
and drops the queue and the compiled model. Models are compiled here (no model files): a reshape
(fast; 4 floats fail inside the request, the technique of test_engine) or a chain of f32 matrix
products on one thread (slow, so requests are still running when the test goes on). A pin of
unchanged behaviour says so in its docstring and passes before the change too.
"""

import gc
import queue
import threading
import time
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.app import Pipeline
from qsentry.common.clock import VideoClock
from qsentry.common.types import Detections, InferResult, ResizeInfo, ResizeMode, ResultStatus, SampleMeta
from qsentry.infer import runtime
from qsentry.infer.engine import InferEngine
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport

INFO = ResizeInfo(ResizeMode.STRETCH, 8, 8, 8, 8, 1.0, 1.0)
FRAME = np.zeros((8, 8, 3), np.uint8)  # the adapter below ignores it
SIDE, PRODUCTS = 512, 100  # the slow model: 100 products of 512 x 512 f32 matrices, about 0.1 s per request


def meta(seq: int) -> SampleMeta:
    return SampleMeta("c0", 0, seq, seq, seq * 0.2, 0, 0, "recv", 0, INFO)


class _Adapter:
    """Inputs of ``size`` floats; a sample number in ``fail`` gets 4, which the reshape refuses
    inside the request (its callback never runs)."""

    thresholds: dict = {}

    def __init__(self, size: int, fail=frozenset()) -> None:
        self.size, self.fail = size, set(fail)

    def inputs(self, frame, m: SampleMeta) -> dict:
        return {"x": np.zeros(4 if m.seq in self.fail else self.size, np.float32)}

    def decode(self, outputs, m: SampleMeta) -> Detections:
        return Detections.empty()


def detector(clock, *, slow: bool = False, fail=frozenset(), jobs: int = 2) -> runtime.OpenVINODetector:
    import openvino as ov
    import openvino.opset13 as ops

    rows = SIDE if slow else 3
    x = ops.parameter([-1], ov.Type.f32, name="x")
    node = ops.reshape(x, ops.constant(np.array([rows, -1], np.int64)), special_zero=False)
    if slow:
        weight = ops.constant(np.full((SIDE, SIDE), 1e-3, np.float32))
        for _ in range(PRODUCTS):
            node = ops.matmul(node, weight, False, False)
    compiled = ov.Core().compile_model(ov.Model([ops.result(node)], [x], "tiny"), "CPU",
                                       {"INFERENCE_NUM_THREADS": 1, "INFERENCE_PRECISION_HINT": "f32"})
    adapter = _Adapter(SIDE * SIDE if slow else 6, fail)
    return runtime.OpenVINODetector.from_compiled(compiled, adapter, lambda m: clock, model_id="tiny@0",
                                                  model_sha256="0" * 64, jobs=jobs, config_sha256="c" * 64)


def taken(results: queue.SimpleQueue) -> list[InferResult]:
    out = []
    while True:
        try:
            out.append(results.get_nowait())
        except queue.Empty:
            return out


class DetectorCloseTests(unittest.TestCase):
    def test_a_closed_detector_is_collectable(self):
        det = detector(VideoClock())
        for seq in range(4):
            det.submit(FRAME, meta(seq), 0)
        det.wait_all()
        ref = weakref.ref(det)
        det.close()
        self.assertIsNone(det._queue)
        self.assertIsNone(det.compiled)
        del det
        gc.collect()
        self.assertIsNone(ref(), "a closed OpenVINODetector is still alive after gc.collect()")

    def test_an_unclosed_detector_is_not_collectable(self):
        """Pin (unchanged behaviour): without ``close`` the queue -> callback -> detector cycle on
        the C++ side keeps the detector alive through gc.collect(). If this fails, OpenVINO frees the
        cycle by itself now: update design 10장 30 and the runtime docstrings."""
        det = detector(VideoClock())
        det.submit(FRAME, meta(0), 0)
        det.wait_all()
        ref = weakref.ref(det)
        del det
        gc.collect()
        alive = ref()
        try:
            self.assertIsNotNone(alive, "an unclosed OpenVINODetector was collected: OpenVINO now frees the "
                                        "queue -> callback -> detector cycle itself; update design 10장 30")
        finally:
            if hasattr(alive, "close"):
                alive.close()
            elif alive is not None:  # before close() existed: dropping the queue breaks the cycle
                alive._queue = None

    def test_close_detaches_the_callback(self):
        """A request of the queue held elsewhere (say, by a traceback) keeps the queue's callback
        alive after close(). close() replaced it with a module-level no-op, so the closed detector
        is collectable even then; without the detach the held request keeps the detector."""
        det = detector(VideoClock())
        det.submit(FRAME, meta(0), 0)
        det.wait_all()
        held = det._queue[0]  # a stray reference to one request of the live queue
        try:
            ref = weakref.ref(det)
            det.close()
            del det
            gc.collect()
            self.assertIsNone(ref(), "a held request keeps the closed detector alive: close() did not detach the callback")
        finally:
            del held  # the queue and the compiled model go now

    def test_close_is_idempotent(self):
        det = detector(VideoClock())
        det.close()
        det.close()
        self.assertIsNone(det._queue)
        self.assertIsNone(det.compiled)

    def test_after_close(self):
        det = detector(VideoClock())
        det.submit(FRAME, meta(0), 5)
        det.wait_all()
        before = det.describe()
        det.close()
        rebuilds = det.queue_rebuilds
        never = AssertionError("called after close")
        with mock.patch.object(det, "_new_queue", side_effect=never), \
                mock.patch.object(det.adapter, "inputs", side_effect=never):
            with self.assertRaises(runtime.DetectorClosedError):  # before any work: no adapter call
                det.submit(FRAME, meta(1), 0)
            t0 = time.monotonic()
            det.wait_idle()
            det.wait_all()
            self.assertLess(time.monotonic() - t0, 1.0)  # both return at once
            with self.assertRaises(runtime.DetectorClosedError):
                det.infer_sync(FRAME, meta(2))
            with self.assertRaises(runtime.DetectorClosedError):  # a recovery never builds a queue after close
                det._recover(RuntimeError("a failed request"))
        self.assertFalse(issubclass(runtime.DetectorClosedError, RuntimeError))  # submit's except RuntimeError rebuilds
        self.assertEqual(det.queue_rebuilds, rebuilds)
        self.assertIsNone(det._queue)
        self.assertEqual(det.describe(), before)
        self.assertEqual([(r.meta.seq, r.status, r.t_infer_start_ns) for r in taken(det.results)],
                         [(0, ResultStatus.OK, 5)])  # results stay usable
        self.assertEqual((det.submitted, det.completed, det.failed), (1, 1, 0))

    def test_close_with_requests_in_flight_gives_every_frame_one_result(self):
        det = detector(VideoClock(), slow=True, jobs=3)
        for seq in range(3):  # three requests on one stream: about 0.1 s each
            det.submit(FRAME, meta(seq), 0)
        in_flight = det.submitted - det.completed
        det.close()
        self.assertGreaterEqual(in_flight, 2, "the requests ended before close(): the slow model is too fast here")
        results = taken(det.results)
        self.assertEqual(sorted(r.meta.seq for r in results), [0, 1, 2])  # each exactly once
        self.assertTrue(all(r.status is ResultStatus.OK for r in results), [r.error for r in results])
        self.assertEqual((det.completed, det.failed), (3, 0))
        self.assertIsNone(det.compiled)

    def test_close_with_a_failed_request_in_the_queue(self):
        det = detector(VideoClock(), fail={1})
        det.submit(FRAME, meta(0), 0)
        det.submit(FRAME, meta(1), 0)  # fails inside its request: its callback never runs
        time.sleep(0.3)  # both requests ended (tiny model)
        closer = threading.Thread(target=det.close, daemon=True)
        with mock.patch.object(det, "_new_queue", side_effect=AssertionError("a queue was built at close")), \
                self.assertLogs("qsentry.infer.runtime", "ERROR") as logs:
            closer.start()
            closer.join(60)
        self.assertFalse(closer.is_alive(), "close() hangs on a queue with a failed request")
        results = {r.meta.seq: r for r in taken(det.results)}
        self.assertEqual(sorted(results), [0, 1])
        self.assertIs(results[0].status, ResultStatus.OK)
        self.assertIs(results[1].status, ResultStatus.ERROR)
        self.assertTrue(results[1].error.startswith("inference failed: "), results[1].error)
        self.assertEqual((det.failed, det.describe()["infer_failures"], det.queue_rebuilds), (1, 1, 0))
        self.assertIsNone(det._queue)
        self.assertEqual(sum("never completed before the detector closed" in x for x in logs.output), 1, logs.output)

    def test_close_waits_for_the_requests_behind_a_failed_one(self):
        """The failed request is on the queue's first request slot, the healthy slow ones behind it.
        ``wait_all`` waits for the slots in order and raises at the failed one at once, while the
        healthy requests still run, so only the wait for each request lets their callbacks run
        before close() detaches the callback and reads what is still in flight; without it the
        healthy frames come out as errors. This cannot pass by chance under load: no healthy request
        had ended when close() began (asserted), and they run one after the other on the one stream
        this model gets (about 0.1 s or more each), so both would have to end in the microseconds
        between ``wait_all`` raising and the detach. That seq 0 is on slot 0 is asserted too: a fresh
        queue hands out its slots in order, as the queue's ``userdata`` (each slot's frame) shows."""
        det = detector(VideoClock(), slow=True, fail={0}, jobs=3)
        for seq in range(3):  # seq 0 fails at once on slot 0; 1 and 2 run behind it
            det.submit(FRAME, meta(seq), 0)
        slots = [u[0].seq if u else None for u in det._queue.userdata]
        completed = det.completed
        with self.assertLogs("qsentry.infer.runtime", "ERROR") as logs:
            det.close()
        self.assertEqual(slots, [0, 1, 2], "the failed frame is not on the first request slot")
        self.assertEqual(completed, 0, "a healthy request ended before close(): the slow model is too fast here")
        results = taken(det.results)
        self.assertEqual(sorted(r.meta.seq for r in results), [0, 1, 2])  # each exactly once
        self.assertEqual({r.meta.seq: r.status for r in results},
                         {0: ResultStatus.ERROR, 1: ResultStatus.OK, 2: ResultStatus.OK}, [r.error for r in results])
        self.assertEqual((det.failed, det.completed), (1, 2))
        self.assertEqual(sum("never completed before the detector closed" in x for x in logs.output), 1, logs.output)
        self.assertFalse(any("detaching the inference callback" in x for x in logs.output), logs.output)
        ref = weakref.ref(det)
        del det
        gc.collect()
        self.assertIsNone(ref(), "a closed OpenVINODetector is still alive after gc.collect()")

    def test_engine_with_a_closed_detector_makes_one_error_record(self):
        clock = VideoClock()
        det = detector(clock)
        det.close()
        tr = InProcTransport((8, 8, 3), 4)
        counters = [ChannelCounters("c0")]
        emitted: list[InferResult] = []
        eng = InferEngine(tr, det, [clock], counters, live=False, sinks=[emitted.append])
        with self.assertLogs("qsentry.infer.engine", "ERROR") as logs:
            eng.start()
            lease = tr.acquire()
            lease.array[:] = 0
            tr.publish(lease, meta(0))
            deadline = time.monotonic() + 10
            while not emitted and time.monotonic() < deadline:
                time.sleep(0.02)
            eng.stop(timeout_s=10)
        self.assertEqual(sum("inference submit failed: DetectorClosedError" in x for x in logs.output), 1, logs.output)
        self.assertEqual([(r.meta.seq, r.status) for r in emitted], [(0, ResultStatus.ERROR)])
        self.assertIn("DetectorClosedError", emitted[0].error)
        self.assertEqual((eng.submit_errors, counters[0].infer_errors, tr.free_slots()), (1, 1, 4))
        self.assertEqual((det.queue_rebuilds, det._queue), (0, None))  # stop's wait_all built no queue


class _Quick:
    """Detector surface for the engine without OpenVINO: every sample completes at once."""

    model_id, model_sha256, precision = "quick@0", "0" * 64, "f32"

    def __init__(self) -> None:
        self.results: queue.SimpleQueue = queue.SimpleQueue()

    def submit(self, frame, m: SampleMeta, t_start_ns: int) -> None:
        self.results.put(InferResult(meta=m, status=ResultStatus.OK, detections=Detections.empty(),
                                     model_id=self.model_id, model_sha256=self.model_sha256, precision=self.precision,
                                     t_infer_start_ns=t_start_ns, t_infer_end_ns=t_start_ns))

    def wait_all(self) -> None:
        pass


class SubmitAliveTests(unittest.TestCase):
    def test_submit_alive_follows_the_submit_thread(self):
        clock = VideoClock()
        eng = InferEngine(InProcTransport((8, 8, 3), 4), _Quick(), [clock], [ChannelCounters("c0")], live=False)
        self.assertIsInstance(InferEngine.__dict__["submit_alive"], property)
        self.assertIsNone(InferEngine.__dict__["submit_alive"].fset)  # read-only
        self.assertFalse(eng.submit_alive)  # not started
        eng.start()
        self.assertTrue(eng.submit_alive)
        eng.stop(timeout_s=10)
        self.assertFalse(eng.submit_alive)


class PipelineCloseDetectorTests(unittest.TestCase):
    """``Pipeline._close_detector``, the last step of ``stop`` (stand-in engine and detectors)."""

    def pipeline(self, det, submit_alive: bool | None = False) -> Pipeline:
        p = Pipeline.__new__(Pipeline)
        p.detector = det
        if submit_alive is not None:  # None: no engine yet (a failed __init__)
            p.engine = SimpleNamespace(submit_alive=submit_alive)
        return p

    def test_skipped_with_one_warning_while_the_submit_thread_runs(self):
        det = mock.Mock()
        with self.assertLogs("qsentry.app", "WARNING") as logs:
            self.pipeline(det, submit_alive=True)._close_detector()
        det.close.assert_not_called()
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertIn("submit thread is still running", logs.output[0])

    def test_closes_the_detector_once_the_submit_thread_ended(self):
        for submit_alive in (False, None):
            with self.subTest(engine="stopped" if submit_alive is False else "none (failed __init__)"):
                det = mock.Mock()
                with self.assertNoLogs("qsentry.app", "WARNING"):
                    self.pipeline(det, submit_alive)._close_detector()
                det.close.assert_called_once_with()

    def test_a_stand_in_without_close_is_left_alone(self):
        det = SimpleNamespace(results=queue.SimpleQueue())  # e.g. a scripted detector of a test
        with self.assertNoLogs("qsentry.app", "WARNING"):
            self.pipeline(det)._close_detector()

    def test_a_failing_close_is_logged_not_raised(self):
        det = mock.Mock()
        det.close.side_effect = RuntimeError("closing went wrong at rtsp://admin:s3cret@cam/stream")
        with self.assertLogs("qsentry.app", "ERROR") as logs:
            self.pipeline(det)._close_detector()
        self.assertTrue(any("closing the detector failed: RuntimeError" in x for x in logs.output), logs.output)
        self.assertFalse(any("s3cret" in x for x in logs.output), logs.output)  # safe_exc masks credentials


if __name__ == "__main__":
    unittest.main()
