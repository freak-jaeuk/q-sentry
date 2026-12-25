"""OpenVINO CPU runtime (analysis 6.2 추론, 전처리, 정밀도).

* Static shapes (batch 1) and the PrePostProcessor are applied before compiling, so the
  model takes uint8 BGR NHWC frames straight from the transport.
* ``PERFORMANCE_HINT=THROUGHPUT``; one ``AsyncInferQueue`` per process shared by all
  channels, sized to at least ``OPTIMAL_NUMBER_OF_INFER_REQUESTS``.
* Inputs are copied into the request at submit time, so the caller can release the transport
  slot as soon as ``submit`` returns. ``wait_idle`` blocks until a request is free; with a
  single submitting thread the following ``submit`` then starts at once.
* Callbacks run on an OpenVINO thread and complete out of order. They decode outputs with the
  adapter and hand ``InferResult`` objects to a queue; ordering is restored downstream.

Failed requests (measured with OpenVINO 2026.4.1): when inference fails inside a request, the
queue does not call the callback for it, and every later ``start_async`` or
``get_idle_request_id`` that reaches that request, and ``wait_all``, raises RuntimeError. The
detector therefore tracks every request in flight. On such a RuntimeError it builds a new
queue, waits for the healthy requests of the old one, reports the requests that never completed
as ``error`` results and retries the frame being submitted once on the new queue.

Closing (``close``, design 10장 30): the queue holds the bound method ``_on_done`` on the C++
side, a cycle Python's collector cannot see, so an unclosed detector, its compiled model and
stream threads, and everything its ``clock_for`` references stay until the process ends. The
owner closes it from its own thread once its last ``submit`` / ``wait_all`` returned
(``Pipeline.stop`` does, last). ``close`` waits for every request (``wait_all``, then each request:
both return once the request's callback has run; dropping a queue with requests still running
skips most of their callbacks), detaches the callback (a module-level no-op), reports a request
that failed as an ``error`` result, then drops the queue and the compiled model. Never close
or drop a queue from ``_on_done`` or any other OpenVINO callback, ``__del__``, a weakref
finalizer or a gc callback: releasing a queue on its own callback thread while other requests
run deadlocks, and the cyclic collector runs on that thread too (measured with OpenVINO
2026.4.1). Afterwards ``submit`` and ``infer_sync`` raise ``DetectorClosedError`` (not a
RuntimeError, which would make ``submit`` rebuild the queue), ``wait_idle`` and ``wait_all``
return at once, and ``results``, the counters and ``describe()`` keep working.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import threading
from typing import Callable

import numpy as np

from ..common.clock import Clock
from ..common.masking import safe_exc
from ..common.types import Detections, InferResult, ResultStatus, SampleMeta
from .adapters.base import DetectorAdapter
from .manifest import ModelManifest
from .precision import choose_precision

log = logging.getLogger(__name__)


class DetectorClosedError(Exception):
    """The detector was closed (``OpenVINODetector.close``). Not a RuntimeError on purpose: a
    RuntimeError inside ``submit`` means a failed request and makes it build a new queue."""


def _detached(request, userdata) -> None:
    """The queue's callback from ``close`` on: references nothing, so the queue no longer holds
    the detector."""


def _precision_name(value) -> str:
    text = str(value).lower()
    if "bf16" in text or "bfloat16" in text:
        return "bf16"
    if "f16" in text or "float16" in text:
        return "f16"
    if "f32" in text or "float32" in text:
        return "f32"
    if "i8" in text or "int8" in text:
        return "int8"
    return text


def detector_config_sha256(manifest_sha256: str, thresholds: dict) -> str:
    """Lineage of the detector configuration: manifest bytes plus the effective class thresholds."""
    h = hashlib.sha256()
    h.update(manifest_sha256.encode("ascii"))
    h.update(json.dumps({k: round(float(v), 6) for k, v in sorted(thresholds.items())}, sort_keys=True).encode())
    return h.hexdigest()


class OpenVINODetector:
    def __init__(
        self,
        manifest: ModelManifest,
        adapter: DetectorAdapter,
        clock_for: Callable[[SampleMeta], Clock],
        precision: str = "auto",
        num_streams: int | str = "auto",
        inference_threads: int = 0,
        extra_jobs: int = 0,
    ) -> None:
        import openvino as ov
        from openvino import preprocess as ppp_module

        core = ov.Core()
        model = core.read_model(str(manifest.xml), str(manifest.bin))
        model = adapter.configure_model(model, ppp_module)

        requested = choose_precision(precision)
        config: dict = {"PERFORMANCE_HINT": "THROUGHPUT", "INFERENCE_PRECISION_HINT": requested}
        if num_streams != "auto":
            config["NUM_STREAMS"] = str(int(num_streams))
        if inference_threads:
            config["INFERENCE_NUM_THREADS"] = int(inference_threads)
        compiled = core.compile_model(model, "CPU", config)
        optimal = int(compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS"))
        thresholds = dict(getattr(adapter, "thresholds", {}))
        self._setup(compiled, adapter, clock_for, model_id=manifest.full_id, model_sha256=manifest.sha256,
                    jobs=optimal + max(0, int(extra_jobs)), requested_precision=requested, manifest=manifest,
                    config_sha256=detector_config_sha256(manifest.manifest_sha256, thresholds))
        log.info("model %s compiled: precision=%s streams=%d requests=%d", self.model_id, self.precision,
                 self.num_streams, self.jobs)

    @classmethod
    def from_compiled(cls, compiled, adapter: DetectorAdapter, clock_for: Callable[[SampleMeta], Clock], *,
                      model_id: str, model_sha256: str, jobs: int, config_sha256: str = "") -> "OpenVINODetector":
        """Wrap an already compiled model (tools and tests); no manifest."""
        self = cls.__new__(cls)
        self._setup(compiled, adapter, clock_for, model_id=model_id, model_sha256=model_sha256, jobs=jobs,
                    requested_precision=_precision_name(compiled.get_property("INFERENCE_PRECISION_HINT")),
                    manifest=None, config_sha256=config_sha256)
        return self

    def _setup(self, compiled, adapter: DetectorAdapter, clock_for: Callable[[SampleMeta], Clock], *, model_id: str,
               model_sha256: str, jobs: int, requested_precision: str, manifest: ModelManifest | None,
               config_sha256: str) -> None:
        import openvino as ov

        self._ov = ov
        self.manifest = manifest
        self.adapter = adapter
        self._clock_for = clock_for
        self.compiled = compiled
        self.requested_precision = requested_precision
        self.precision = _precision_name(compiled.get_property("INFERENCE_PRECISION_HINT"))
        self.optimal_requests = int(compiled.get_property("OPTIMAL_NUMBER_OF_INFER_REQUESTS"))
        self.num_streams = int(compiled.get_property("NUM_STREAMS"))
        self.jobs = max(1, int(jobs))
        self._output_names: list[list[str]] = [sorted(port.get_names()) for port in compiled.outputs]
        self.results: queue.SimpleQueue = queue.SimpleQueue()
        self._inflight: dict[tuple[int, int], tuple[SampleMeta, int]] = {}
        self._inflight_lock = threading.Lock()
        self._closed = False
        self._queue = self._new_queue()
        self.submitted = 0
        self.completed = 0
        self.failed = 0
        self.queue_rebuilds = 0
        self.model_id = model_id
        self.model_sha256 = model_sha256
        self.config_sha256 = config_sha256

    def _new_queue(self):
        q = self._ov.AsyncInferQueue(self.compiled, self.jobs)
        q.set_callback(self._on_done)
        return q

    def describe(self) -> dict:
        m = self.manifest
        return {
            "model_id": self.model_id,
            "model_sha256": self.model_sha256,
            "precision_requested": self.requested_precision,
            "precision_effective": self.precision,
            "num_streams": self.num_streams,
            "infer_requests": self.jobs,
            "thresholds": {k: round(float(v), 6) for k, v in getattr(self.adapter, "thresholds", {}).items()},
            "class_map": {str(k): v.label for k, v in sorted(m.class_map.items())} if m else None,
            "max_detections": m.max_detections if m else None,
            "nms_iou": m.nms_iou if m else None,
            "detector_config_sha256": self.config_sha256,
            "infer_failures": self.failed,
            "queue_rebuilds": self.queue_rebuilds,
        }

    # ------------------------------------------------------------------ submit
    def wait_idle(self) -> None:
        """Block until an infer request is free (the next ``submit`` from this thread starts at once).
        Returns at once after ``close`` (the next ``submit`` raises DetectorClosedError)."""
        q = self._queue
        if q is None:  # closed
            return
        try:
            q.get_idle_request_id()
        except RuntimeError as exc:
            self._recover(exc)

    def submit(self, frame: np.ndarray, meta: SampleMeta, t_start_ns: int) -> None:
        """Start inference for one frame. Blocks while all requests are busy.

        A failed request of the queue is recovered here; the frame then gets one retry on the new
        queue and an ``error`` result if that fails too. Other exceptions (e.g. from the adapter)
        propagate to the caller. After ``close``: DetectorClosedError, before any work.
        """
        if self._closed:
            raise DetectorClosedError("the detector is closed")
        inputs = self.adapter.inputs(frame, meta)
        try:
            self._start(inputs, meta, t_start_ns)
            return
        except RuntimeError as exc:
            self._recover(exc)
        try:
            self._start(inputs, meta, t_start_ns)
        except RuntimeError as exc:
            self._fail(meta, t_start_ns, f"inference failed after queue rebuild: {safe_exc(exc)}")

    def _start(self, inputs: dict, meta: SampleMeta, t_start_ns: int) -> None:
        q = self._queue
        if q is None:  # closed
            raise DetectorClosedError("the detector is closed")
        key = (meta.channel_idx, meta.seq)
        with self._inflight_lock:
            self._inflight[key] = (meta, t_start_ns)
        try:
            q.start_async(inputs, (meta, t_start_ns))
        except BaseException:
            with self._inflight_lock:
                self._inflight.pop(key, None)  # it never started
            raise
        self.submitted += 1

    def _fail(self, meta: SampleMeta, t_start_ns: int, error: str) -> None:
        self.failed += 1
        t_end = self._clock_for(meta).now_ns()
        self.results.put(InferResult(
            meta=meta, status=ResultStatus.ERROR, detections=Detections.empty(), model_id=self.model_id,
            model_sha256=self.model_sha256, precision=self.precision, t_infer_start_ns=t_start_ns,
            t_infer_end_ns=t_end, error=error, config_sha256=self.config_sha256,
        ))

    def _recover(self, exc: BaseException) -> None:
        """Replace a queue with a failed request; report the requests that never completed. After
        ``close``: DetectorClosedError (no queue is built again)."""
        if self._closed:
            raise DetectorClosedError("the detector is closed") from exc
        old = self._queue
        self.queue_rebuilds += 1
        log.error("inference request failed (%s); rebuilding the request queue (#%d)", safe_exc(exc),
                  self.queue_rebuilds)
        self._queue = self._new_queue()
        for i in range(len(old)):  # let the healthy requests finish; their callbacks run as usual
            try:
                old[i].wait()
            except RuntimeError:
                pass
        with self._inflight_lock:
            lost = list(self._inflight.values())
            self._inflight.clear()
        for meta, t_start in lost:
            self._fail(meta, t_start, f"inference failed: {safe_exc(exc)}")

    # ------------------------------------------------------------------ completion
    def _on_done(self, request, userdata) -> None:
        meta, t_start = userdata
        with self._inflight_lock:
            entry = self._inflight.pop((meta.channel_idx, meta.seq), None)
        if entry is None:  # already reported as failed by _recover: never emit a second result
            log.warning("channel %s seq %d completed after it was reported as failed; result ignored",
                        meta.channel_id, meta.seq)
            return
        try:
            outputs: dict[str, np.ndarray] = {}
            for i, names in enumerate(self._output_names):
                data = request.get_output_tensor(i).data.copy()
                for name in names:
                    outputs[name] = data
            detections = self.adapter.decode(outputs, meta)
            status, error = ResultStatus.OK, None
        except Exception as exc:  # pragma: no cover - adapter bug or runtime failure
            detections, status, error = Detections.empty(), ResultStatus.ERROR, safe_exc(exc)
        t_end = self._clock_for(meta).now_ns()
        self.completed += 1
        self.results.put(InferResult(
            meta=meta, status=status, detections=detections, model_id=self.model_id,
            model_sha256=self.model_sha256, precision=self.precision,
            t_infer_start_ns=t_start, t_infer_end_ns=t_end, error=error, config_sha256=self.config_sha256,
        ))

    def infer_sync(self, frame: np.ndarray, meta: SampleMeta) -> Detections:
        """Blocking single inference (self-test and golden tests). After ``close``: DetectorClosedError."""
        if self._closed:
            raise DetectorClosedError("the detector is closed")
        request = self.compiled.create_infer_request()
        request.infer(self.adapter.inputs(frame, meta))
        outputs: dict[str, np.ndarray] = {}
        for i, names in enumerate(self._output_names):
            data = request.get_output_tensor(i).data.copy()
            for name in names:
                outputs[name] = data
        return self.adapter.decode(outputs, meta)

    def wait_all(self) -> None:
        """Wait for every request in flight; a failed request is recovered and reported (no retry).
        Returns at once after ``close``."""
        q = self._queue
        if q is None:  # closed: nothing in flight
            return
        try:
            q.wait_all()
        except RuntimeError as exc:
            self._recover(exc)

    def close(self) -> None:
        """Release the request queue and the compiled model (module docstring, design 10장 30).
        Idempotent.

        Call it from the owner's thread once its last ``submit`` / ``wait_all`` returned. Never
        from ``_on_done`` or any other OpenVINO callback, ``__del__``, a weakref finalizer or a gc
        callback: releasing a queue on its own callback thread deadlocks. Waits for every request
        (their callbacks run as usual), detaches the callback, reports each request still in
        flight then (it failed, so its callback never ran) as an ``error`` result through
        ``_fail``, as the recovery of ``wait_all`` does (``infer_failures`` counts it; never a new
        queue), then drops the queue and after it the compiled model (the queue's requests hold
        it). ``results``, the counters, ``adapter``, ``manifest`` and the cached fields stay, so
        ``describe()`` and the status keep working."""
        self._closed = True  # submit, infer_sync and _recover refuse from here on
        q, self._queue = self._queue, None  # and no request starts on the queue any more (_start)
        if q is None:  # closed before
            self.compiled = None
            return
        error = self._wait_requests(q)
        try:
            q.set_callback(_detached)  # releases self._on_done: the queue no longer holds the detector
        except Exception:  # 'Infer Request is busy': a request started after the waits (a concurrent submit)
            again = self._wait_requests(q)
            error = error or again
            try:
                q.set_callback(_detached)
            except Exception as exc:
                log.error("detaching the inference callback at close failed: %s", safe_exc(exc))
        with self._inflight_lock:
            lost = list(self._inflight.values())
            self._inflight.clear()
        if lost:
            log.error("%d inference request(s) never completed before the detector closed (%s); reported as "
                      "error results", len(lost), error or "no error reported")
        for meta, t_start in lost:
            self._fail(meta, t_start, f"inference failed: {error or 'the request never completed'}")
        del q  # the C++ queue and its requests go here, on this thread, with nothing in flight
        self.compiled = None

    @staticmethod
    def _wait_requests(q) -> str | None:
        """``close``: wait for every request of ``q``. ``wait_all`` stops at a failed request, so
        each request is waited for as well (only a failed one raises); both return once the
        request's callback has run. Any exception counts (one raised inside a callback comes back
        here as its own type). Returns the first error's text: an exception kept beyond its
        ``except`` would hold this frame and so the queue."""
        error = None
        try:
            q.wait_all()
        except Exception as exc:
            error = safe_exc(exc)
        for i in range(len(q)):
            try:
                q[i].wait()
            except Exception as exc:
                error = error or safe_exc(exc)
        return error
