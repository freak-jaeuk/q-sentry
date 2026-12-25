"""The tracker inside the pipeline and the bookkeeping of the multi-process layout (no model files).

* ChannelTracker: tentative tracks stay internal, detections get the id of the confirmed track they
  updated (or None), and only published ids are reported as removed.
* InferEngine: one tracker per channel on the emit thread; only ``ok`` results feed it (dropped
  and failed samples are no observation); the emit time is taken after tracking.
* results.jsonl: ``det_tid`` / ``trk`` / ``trk_removed`` fields, ``perf.track_ms`` in live mode,
  nothing with tracking off or ``include_tracks`` false.
* Configuration: the ``tracker`` section and the multi-process keys are validated.
* Counters of a worker process merge into the inference process (restart base, degradation
  stamps, ingest lag) and inference outcomes flow back (feedback).
* Reorder buffer: a channel first seen at a high sequence number costs one step.
"""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.config import ConfigError, parse_config
from qsentry.common.types import Detections, InferResult, ResizeInfo, ResizeMode, ResultStatus, SampleMeta
from qsentry.infer.engine import InferEngine
from qsentry.infer.reorder import ReorderBuffer
from qsentry.metrics.counters import FEEDBACK_FIELDS, INFER_COUNTERS, INGEST_COUNTERS, ChannelCounters
from qsentry.sink.jsonl import JsonlSink
from qsentry.track import ChannelTracker, TrackerConfig, TrackState
from qsentry.transport.inproc import InProcTransport

INFO = ResizeInfo(ResizeMode.STRETCH, 1280, 720, 8, 8, 1.0, 1.0)


def meta(seq: int, ch: int = 0, t_recv_ns: int = 0) -> SampleMeta:
    return SampleMeta(f"c{ch}", ch, seq, seq * 18000, seq * 0.2, t_recv_ns, t_recv_ns, "recv", t_recv_ns, INFO)


def walker(seq: int, extra: bool = False) -> Detections:
    """A person walking right at 20 px per sample, optionally plus a one-off car."""
    x = 100.0 + 20.0 * seq
    boxes, scores, classes = [[x, 200.0, x + 60.0, 380.0]], [0.9], [0]
    if extra:
        boxes.append([900.0, 400.0, 1100.0, 520.0])
        scores.append(0.8)
        classes.append(2)
    return Detections(np.array(boxes, np.float32), np.array(scores, np.float32), np.array(classes, np.int16))


class _Detector:
    """Detector stand-in: completes each frame at once with ``walker`` detections (seq 3 adds a car);
    the sequence numbers in ``fail`` end as errors."""

    model_id, model_sha256, precision = "stand-in@0", "0" * 64, "f32"

    def __init__(self, clock, fail: set[int] = frozenset()) -> None:
        self.clock = clock
        self.fail = set(fail)
        self.results = __import__("queue").SimpleQueue()

    def wait_idle(self) -> None:
        pass

    def submit(self, frame, m: SampleMeta, t_start_ns: int) -> None:
        status = ResultStatus.ERROR if m.seq in self.fail else ResultStatus.OK
        dets = Detections.empty() if status is ResultStatus.ERROR else walker(m.seq, extra=m.seq == 3)
        self.results.put(InferResult(meta=m, status=status, detections=dets, model_id=self.model_id,
                                     model_sha256=self.model_sha256, precision=self.precision,
                                     t_infer_start_ns=t_start_ns, t_infer_end_ns=self.clock.now_ns(),
                                     error="boom" if status is ResultStatus.ERROR else None))

    def wait_all(self) -> None:
        pass


def publish(tr: InProcTransport, m: SampleMeta) -> None:
    lease = tr.acquire()
    lease.array[:] = 0
    tr.publish(lease, m)


def run_engine(items, live=False, tracker=TrackerConfig(), n_channels=1):
    """Feed (kind, meta) items through an InferEngine with the stand-in detector; return results."""
    clock = LiveClock() if live else VideoClock()
    tr = InProcTransport((8, 8, 3), 16)
    counters = [ChannelCounters(f"c{i}") for i in range(n_channels)]
    emitted: list[InferResult] = []
    det = _Detector(clock, fail={kind_meta[1].seq for kind_meta in items if kind_meta[0] == "error"})
    eng = InferEngine(tr, det, [clock] * n_channels, counters, live=live, frame_age_drop_ms=300,
                      sinks=[emitted.append], tracker_config=tracker)
    for kind, m in items:
        if kind == "drop":
            tr.publish_drop(m)
        else:
            publish(tr, m)
    eng.start()
    deadline = time.monotonic() + 5
    while len(emitted) < len(items) and time.monotonic() < deadline:
        time.sleep(0.01)
    eng.stop(timeout_s=5)
    return eng, counters, emitted


class ChannelTrackerTests(unittest.TestCase):
    def test_report_hides_tentative_tracks_and_maps_detections(self):
        t = ChannelTracker(TrackerConfig())
        r0 = t.update(walker(0), 0.0, 0)
        self.assertEqual((r0.tracks, r0.det_track_ids), ((), (None,)))  # first sighting: tentative, internal
        r1 = t.update(walker(1), 0.2, 18000)
        (trk,) = r1.tracks
        self.assertEqual((trk.state, r1.det_track_ids), (TrackState.CONFIRMED, (trk.id,)))
        self.assertEqual(trk.first_seen_s, 0.0)
        self.assertGreaterEqual(r1.cpu_ms, 0.0)
        r2 = t.update(walker(2, extra=True), 0.4, 36000)  # the car starts a tentative track: no id yet
        self.assertEqual(r2.det_track_ids, (trk.id, None))
        self.assertEqual([o.id for o in r2.tracks], [trk.id])
        removed = []
        for k in range(3, 15):  # nothing detected for 2.4 s: the person's track is lost, then removed
            removed += t.update(Detections.empty(), 0.2 * k, 18000 * k).removed_ids
        self.assertEqual(removed, [trk.id])  # the car's tentative track ended unpublished
        self.assertEqual(t.live_tracks, 0)


class EngineTrackingTests(unittest.TestCase):
    def test_only_ok_results_feed_the_tracker(self):
        items = [("frame", meta(0)), ("frame", meta(1)), ("drop", meta(2)), ("error", meta(3)), ("frame", meta(4))]
        eng, counters, emitted = run_engine(items)
        self.assertEqual([(r.meta.seq, r.status.value) for r in emitted],
                         [(0, "ok"), (1, "ok"), (2, "dropped_no_slot"), (3, "error"), (4, "ok")])
        self.assertEqual([r.track is not None for r in emitted], [True, True, False, False, True])
        self.assertEqual(eng.tracker_status(0)["updates"], 3)
        tid = emitted[1].track.tracks[0].id
        # Seq 2 and 3 were no observation: the track bridges them (no miss counted against it).
        self.assertEqual(emitted[4].track.det_track_ids, (tid,))
        self.assertEqual(emitted[4].track.tracks[0].hits, 3)
        self.assertEqual(len(counters[0].track_ms), 3)

    def test_tracking_off(self):
        _, counters, emitted = run_engine([("frame", meta(0)), ("frame", meta(1))], tracker=None)
        self.assertTrue(all(r.track is None for r in emitted))
        self.assertEqual(len(counters[0].track_ms), 0)

    def test_channels_have_their_own_trackers(self):
        items = [("frame", meta(s, ch)) for s in range(3) for ch in (0, 1)]
        eng, _, emitted = run_engine(items, n_channels=2)
        ids = {ch: {o.id for r in emitted if r.meta.channel_idx == ch for o in r.track.tracks} for ch in (0, 1)}
        self.assertEqual(ids, {0: {1}, 1: {1}})  # ids are per channel
        self.assertEqual((eng.tracker_status(0)["updates"], eng.tracker_status(1)["updates"]), (3, 3))

    def test_emit_time_includes_tracking(self):
        _, _, emitted = run_engine([("frame", meta(0, t_recv_ns=time.monotonic_ns()))], live=True)
        (r,) = emitted
        self.assertGreaterEqual(r.t_emit_ns, r.t_infer_end_ns)

    def test_sample_of_an_unknown_channel_is_dropped(self):
        clock = VideoClock()
        tr = InProcTransport((8, 8, 3), 4)
        emitted: list[InferResult] = []
        eng = InferEngine(tr, _Detector(clock), [clock], [ChannelCounters("c0")], live=False, sinks=[emitted.append],
                          tracker_config=TrackerConfig())
        eng.start()
        with self.assertLogs("qsentry.infer.engine", level="ERROR"):
            publish(tr, meta(0, ch=5))  # a misconfigured worker
            publish(tr, meta(0, ch=0))
            time.sleep(0.2)
        eng.stop(timeout_s=5)
        self.assertEqual([r.meta.channel_idx for r in emitted], [0])
        self.assertEqual((eng.bad_channel, tr.free_slots()), (1, 4))


class SinkTrackFieldsTests(unittest.TestCase):
    def lines(self, live: bool, **kw) -> list[dict]:
        _, _, emitted = run_engine([("frame", meta(s, t_recv_ns=time.monotonic_ns())) for s in range(4)], live=live)
        with tempfile.TemporaryDirectory() as d:
            clock = LiveClock() if live else VideoClock()
            sink = JsonlSink(Path(d) / "results.jsonl", [clock], live, include_perf=True, **kw)
            for r in emitted:
                sink(r)
            sink.close()
            return [json.loads(x) for x in Path(sink.current_path).read_text().splitlines()]

    def test_track_fields(self):
        rows = self.lines(live=False)
        self.assertEqual((rows[0]["det_tid"], rows[0]["trk"]), ([None], []))  # first sighting: tentative
        self.assertNotIn("trk_removed", rows[0])  # only written when an id ended
        self.assertEqual(rows[1]["det_tid"], [1])
        self.assertEqual(rows[3]["det_tid"], [1, None])  # the car is tentative
        row = rows[1]["trk"][0]
        self.assertEqual(row[:3] + row[8:11], [1, "person", "confirmed", 0.0, 0.2, 2])
        self.assertTrue(all("perf" not in r for r in rows))  # video-clock mode: deterministic fields only

    def test_live_perf_and_switch(self):
        rows = self.lines(live=True)
        self.assertTrue(all(r["perf"]["track_ms"] >= 0 for r in rows))
        rows = self.lines(live=True, include_tracks=False)
        self.assertTrue(all("trk" not in r and "det_tid" not in r for r in rows))


class ConfigTests(unittest.TestCase):
    def base(self, **kw):
        raw = {"channels": [{"id": "c1", "url": "a.mp4"}, {"id": "c2", "url": "b.mp4"}]}
        raw.update(kw)
        return raw

    def test_tracker_section(self):
        self.assertEqual(parse_config(self.base()).tracker, TrackerConfig())  # on by default
        self.assertIsNone(parse_config(self.base(tracker={"enabled": False})).tracker)
        cfg = parse_config(self.base(tracker={"lost_buffer_s": 2, "class_groups": [["person"], ["car", "truck"]]}))
        self.assertEqual(cfg.tracker.lost_buffer_s, 2)
        self.assertEqual(cfg.tracker.class_groups, (("person",), ("car", "truck")))
        bad = {"buffer above 2 s": {"lost_buffer_s": 3.0}, "unknown key": {"track_buffer": 30},
               "quoted bool": {"enabled": "false"}, "string number": {"high_score": "0.4"},
               "unknown class": {"class_groups": [["pedestrian"]]}, "not a mapping": ["enabled"],
               "low above high": {"low_score": 0.6}}
        for name, section in bad.items():
            with self.subTest(name), self.assertRaises(ConfigError):
                parse_config(self.base(tracker=section))

    def test_multiprocess_keys(self):
        cfg = parse_config(self.base(pipeline={"ingest_workers": 2, "instance_id": "n0", "run_dir": "/tmp/x"}))
        self.assertEqual((cfg.pipeline.ingest_workers, cfg.pipeline.instance_id), (2, "n0"))
        for name, pipeline in {"negative": {"ingest_workers": -1}, "too many": {"ingest_workers": 65},
                               "bool": {"ingest_workers": True}, "bad instance": {"instance_id": "has_underscore"},
                               "slots per worker": {"ingest_workers": 1, "transport_slots": 300}}.items():
            with self.subTest(name), self.assertRaises(ConfigError):
                parse_config(self.base(pipeline=pipeline))
        with self.assertLogs("qsentry.common.config", level="WARNING"):
            parse_config(self.base(pipeline={"ingest_workers": 3}))  # more workers than channels


class CounterMergeTests(unittest.TestCase):
    def test_owners_partition_the_counters(self):
        names = set(ChannelCounters.__dataclass_fields__)
        self.assertTrue(set(INGEST_COUNTERS) | set(INFER_COUNTERS) <= names)
        self.assertFalse(set(INGEST_COUNTERS) & set(INFER_COUNTERS))
        self.assertTrue(set(FEEDBACK_FIELDS) <= set(INFER_COUNTERS))

    def test_worker_report_merges_with_a_restart_base(self):
        worker = ChannelCounters("c")
        worker.packets, worker.frames_decoded, worker.samples, worker.status = 50, 50, 10, "streaming"
        worker.last_sample_ns = time.monotonic_ns()
        worker.last_degrade_ns = time.monotonic_ns()
        worker.record_ingest_lag(12.5)
        worker.in_deadline = 99  # not the worker's to report
        report = json.loads(json.dumps(worker.ingest_report()))  # what travels in a REPORT
        self.assertNotIn("in_deadline", report)
        main = ChannelCounters("c")
        main.in_deadline = 30
        main.apply_ingest(report, base={"packets": 100, "frames_decoded": 100, "samples": 20})
        snap = main.snapshot()
        self.assertEqual((snap["packets"], snap["samples"], snap["in_deadline"]), (150, 30, 30))
        self.assertEqual(snap["kpi01"], {"decode_complete": True, "samples_complete": True})
        self.assertEqual(snap["analysis_state"], "degraded")  # the worker's degradation stamp counts
        self.assertEqual(snap["ingest_lag_ms"]["current"], 12.5)
        worker.apply_feedback(main.feedback())  # and the inference outcomes flow back
        self.assertEqual(worker.in_deadline, 30)


class ReorderFastSkipTests(unittest.TestCase):
    def test_first_frame_at_a_high_number(self):
        r: ReorderBuffer[int] = ReorderBuffer()
        t0 = time.perf_counter()
        self.assertEqual(r.skip_range(0, 0, 10**9) + r.push(0, 10**9, 7), [7])
        self.assertLess(time.perf_counter() - t0, 0.1)
        self.assertEqual(r.push(0, 10**9 + 2, 9) + r.skip_range(0, 10**9 + 1, 10**9 + 2), [9])

    def test_range_holding_a_waiting_item_is_marked_number_by_number(self):
        r: ReorderBuffer[int] = ReorderBuffer()
        self.assertEqual(r.push(0, 0, 0) + r.push(0, 3, 3), [0])
        self.assertEqual(r.skip_range(0, 1, 5), [3])  # 3 is kept, 1, 2 and 4 are skipped
        self.assertEqual(r.push(0, 5, 5), [5])


if __name__ == "__main__":
    unittest.main()
