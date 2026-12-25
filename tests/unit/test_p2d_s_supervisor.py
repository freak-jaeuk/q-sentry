"""P2D-13 in the supervisor, driven step by step with a fake clock.

* Report parsing, the measured defect: ``IngestWorkers._apply_report`` caught only ValueError around
  ``json.loads``, so one deeply nested REPORT (RecursionError) escaped ``poll()`` on every call and
  supervision stalled for good. Now a report is decoded and its top-level shape checked before
  anything is applied; any exception while decoding, checking or applying it rejects the report:
  it is never retried (``report_ns`` taken), the consumer quarantines the connection and counts
  ``bad_reports`` (``reject_report``), and a WARNING names the worker (at most once a minute).
* Values: a report with NaN, Infinity, a number beyond the float range or an integer outside the
  signed 64-bit range is rejected like any other bad report; a channel's entry is applied in full
  or not at all (``apply_ingest`` checks every new value, floats included, before it assigns any).
* Channel ownership: the channel split is given to the consumer (``set_channel_owners``) before any worker starts.
* Modes: the worker spec carries ``shm_mode`` 0600 for the built-in layout.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import unittest
import uuid
from pathlib import Path

from tests import ROOT  # noqa: F401
from qsentry import supervisor
from qsentry.common.config import parse_config
from qsentry.metrics.counters import ChannelCounters, CounterRegistry, Window
from qsentry.supervisor import IngestWorkers
from qsentry.transport.shm import ShmConsumer, ShmProducer
from tests.unit.test_shm import SHAPE
from tests.unit.test_shm_p2fix_supervisor import CLIP, MANIFEST, StandInConsumer, SupervisorCase

NESTED = b"[" * 20000 + b"]" * 20000


class RecordingConsumer(StandInConsumer):
    def __init__(self) -> None:
        super().__init__()
        self.owner_calls: list[tuple[dict, int]] = []  # (map, processes started before the call)
        self.rejected: list[tuple[int, str]] = []
        self.procs_seen = None

    def set_channel_owners(self, owners) -> None:
        self.owner_calls.append((dict(owners), len(self.procs_seen) if self.procs_seen is not None else -1))

    def reject_report(self, conn_id: int, reason: str) -> bool:
        self.rejected.append((conn_id, reason))
        return True


class Case(SupervisorCase):
    def setUp(self) -> None:
        super().setUp()
        self.rc = RecordingConsumer()
        self.rc.procs_seen = self.procs

    def two_channels(self) -> tuple[IngestWorkers, object]:
        iw, w = self.workers("live", loop=True, n=2, consumer=self.rc)
        self.connect(w)
        self.report(w, counters={"samples": 5, "packets": 25})
        iw.poll()
        self.assertEqual((w.state, self.counters[0].samples, self.counters[1].samples), ("running", 5, 5))
        return iw, w

    def put(self, w, payload: bytes) -> None:
        info = self.consumer.infos[w.worker_id]
        self.report_ns += 1
        info.report, info.report_ns = payload, self.report_ns

    def good(self, w, **extra) -> dict:
        return {"pid": w.pid, "final": False, "finished": False, "next_seq": {"0": 9, "1": 9},
                "channels": {"0": {"status": "streaming", "samples": 9}, "1": {"status": "streaming", "samples": 9}},
                **extra}


class ReportParseTests(Case):
    def test_a_deeply_nested_report_is_rejected_once_and_poll_returns(self):
        iw, w = self.two_channels()
        self.put(w, NESTED)
        with self.assertLogs("qsentry.supervisor", level="WARNING") as logs:
            iw.poll()  # returns: no RecursionError escapes
        self.assertEqual(len(self.rc.rejected), 1)
        self.assertEqual(self.rc.rejected[0][0], self.consumer.infos[0].conn_id)
        self.assertIn("ingest worker 0", logs.output[0])
        self.assertEqual(w.report_ns, self.report_ns)  # never retried
        for _ in range(3):
            self.advance(0.2)
            iw.poll()
        self.assertEqual(len(self.rc.rejected), 1)
        self.assertEqual((self.counters[0].samples, w.report["next_seq"]["0"]), (5, 0))  # nothing applied
        self.put(w, json.dumps(self.good(w)).encode())  # the next good report is applied as usual
        iw.poll()
        self.assertEqual((self.counters[0].samples, self.counters[1].samples), (9, 9))

    def test_reports_of_the_wrong_shape_change_nothing(self):
        cases = {
            "a JSON list": b"[1, 2, 3]",
            "not JSON": b"\xff{",
            "pid is text": None,
            "pid is a bool": None,
            "channels is a list": None,
            "a channel key that is no index": None,
            "a channel that is no object": None,
            "next_seq with text": None,
            "next_seq is a list": None,
            "rss_mb is text": None,
            "media is a list": None,
            "nested far too deep": None,
        }
        iw, w = self.two_channels()
        for name, payload in cases.items():
            with self.subTest(name):
                rep = self.good(w)
                if name == "pid is text":
                    rep["pid"] = str(w.pid)
                elif name == "pid is a bool":
                    rep["pid"] = True
                elif name == "channels is a list":
                    rep["channels"] = [{"samples": 1}]
                elif name == "a channel key that is no index":
                    rep["channels"] = {"x": {"samples": 1}}
                elif name == "a channel that is no object":
                    rep["channels"] = {"0": 7}
                elif name == "next_seq with text":
                    rep["next_seq"] = {"0": "9"}
                elif name == "next_seq is a list":
                    rep["next_seq"] = [9]
                elif name == "rss_mb is text":
                    rep["rss_mb"] = "much"
                elif name == "media is a list":
                    rep["media"] = []
                elif name == "nested far too deep":
                    deep: object = 1
                    for _ in range(200):
                        deep = [deep]
                    rep["transport"] = deep
                before = len(self.rc.rejected)
                self.put(w, payload if payload is not None else json.dumps(rep).encode())
                with self.assertLogs("qsentry.supervisor", level="WARNING"):
                    self.advance(61.0)  # past the warning's rate limit
                    iw.poll()
                    # status and Prometheus read the last good report only
                    iw.status()
                    iw.media_status()
                    iw.reported_next_seq()
                self.assertEqual(len(self.rc.rejected), before + 1)
                self.assertEqual(w.report_ns, self.report_ns)
                self.assertEqual(self.counters[0].samples, 5)
                self.assertEqual(w.report["next_seq"], {"0": 0, "1": 0})
                self.report(w, counters={"samples": 5, "packets": 25})  # a good one again: still running
                iw.poll()
                self.assertEqual(w.state, "running")

    def test_a_malformed_counter_value_stops_applying_without_rollback(self):
        iw, w = self.two_channels()
        rep = self.good(w)
        rep["channels"]["1"]["samples"] = [1, 2]  # int() of a list raises inside apply_ingest
        self.put(w, json.dumps(rep).encode())
        with self.assertLogs("qsentry.supervisor", level="WARNING"):
            iw.poll()
        self.assertEqual(len(self.rc.rejected), 1)
        self.assertEqual(self.counters[0].samples, 9)  # applied before the bad one: kept
        self.assertEqual(self.counters[1].samples, 5)
        self.assertEqual(w.report["next_seq"], {"0": 0, "1": 0})  # the last good report stays the report
        iw.poll()
        self.assertEqual(len(self.rc.rejected), 1)

    def test_a_rejected_entry_leaves_the_channel_as_it_was(self):
        # 'finished' with an analysis_fps that is no number: the entry is applied in full or not at
        # all, so the channel stays 'streaming' and a failed exit afterwards marks it failed
        iw, w = self.workers("video", loop=False, consumer=self.rc)
        self.connect(w)
        self.report(w, counters={"samples": 5, "packets": 25})
        iw.poll()
        self.assertEqual((w.state, self.c.status), ("running", "streaming"))
        rep = {"pid": w.pid, "final": False, "finished": False, "next_seq": {"0": 9},
               "channels": {"0": {"status": "finished", "samples": 9, "packets": 45, "analysis_fps": []}}}
        self.put(w, json.dumps(rep).encode())
        with self.assertLogs("qsentry.supervisor", level="WARNING"):
            iw.poll()
        self.assertEqual(len(self.rc.rejected), 1)
        self.assertEqual((self.c.status, self.c.samples, self.c.packets, self.c.analysis_fps),
                         ("streaming", 5, 25, 5.0))
        self.exit(w, 1)
        with self.assertLogs("qsentry.supervisor", level="WARNING"):
            iw.poll()
        self.assertEqual((w.state, self.c.status), ("failed", "failed"))
        self.assertEqual(self.c.last_error, "ingest worker 0 exited with code 1")

    def test_non_finite_numbers_reject_the_report(self):
        # json.loads takes NaN, Infinity and -Infinity, and turns 1e400 into inf; status.json would
        # then carry them, and the evaluation could not read the product's own status file
        iw, w = self.two_channels()
        cases = [(where, value) for where in ("rss_mb", "analysis_fps", "media")
                 for value in ("NaN", "Infinity", "-Infinity", "1e400", "-1e400")]
        for where, value in cases:
            with self.subTest(where=where, value=value):
                rep = self.good(w)
                if where == "rss_mb":
                    rep["rss_mb"] = "@@"
                elif where == "analysis_fps":
                    rep["channels"]["0"]["analysis_fps"] = "@@"
                else:
                    rep["media"] = {"snapshot_cpu_ms_max": "@@"}
                before = len(self.rc.rejected)
                self.put(w, json.dumps(rep).encode().replace(b'"@@"', value.encode()))
                with self.assertLogs("qsentry.supervisor", level="WARNING"):
                    self.advance(61.0)  # past the warning's rate limit
                    iw.poll()
                self.assertEqual(len(self.rc.rejected), before + 1)
                self.assertEqual((self.counters[0].samples, self.counters[1].samples), (5, 5))  # nothing applied
                self.assertEqual(self.counters[0].analysis_fps, 5.0)
                self.assertEqual(w.report["next_seq"], {"0": 0, "1": 0})
                self.assertNotIn("rss_mb", w.report)
                self.report(w, counters={"samples": 5, "packets": 25})  # a good one again
                iw.poll()
                self.assertEqual(w.state, "running")

    def test_integers_beyond_64_bits_reject_the_report(self):
        # A 401-digit rss_mb passed the check, and every later status write and Prometheus text
        # failed (int too large to convert to float). Counters and ns timestamps fit in 64 bits
        iw, w = self.two_channels()
        for where in ("rss_mb", "samples", "media"):
            for value in (10 ** 400, -(2 ** 63) - 1):
                with self.subTest(where=where, value=str(value)[:12]):
                    rep = self.good(w)
                    if where == "rss_mb":
                        rep["rss_mb"] = value
                    elif where == "samples":
                        rep["channels"]["0"]["samples"] = value
                    else:
                        rep["media"] = {"snapshot": {"bytes_written": value}}
                    before = len(self.rc.rejected)
                    self.put(w, json.dumps(rep).encode())
                    with self.assertLogs("qsentry.supervisor", level="WARNING"):
                        self.advance(61.0)  # past the warning's rate limit
                        iw.poll()
                    self.assertEqual(len(self.rc.rejected), before + 1)
                    self.assertEqual((self.counters[0].samples, self.counters[1].samples), (5, 5))  # nothing applied
                    self.assertEqual(w.report["next_seq"], {"0": 0, "1": 0})
                    self.assertNotIn("rss_mb", w.report)
                    self.report(w, counters={"samples": 5, "packets": 25})  # a good one again
                    iw.poll()
                    self.assertEqual(w.state, "running")
        # the largest 64-bit value is still a number like any other
        top = 2 ** 63 - 1
        rep = self.good(w, rss_mb=top, media={"snapshot": {"bytes_written": top}})
        rep["channels"]["0"]["packets"] = top
        before = len(self.rc.rejected)
        self.put(w, json.dumps(rep).encode())
        iw.poll()
        self.assertEqual(len(self.rc.rejected), before)
        self.assertEqual((self.counters[0].samples, self.counters[0].packets, w.report["rss_mb"]), (9, top, top))

    def test_the_signed_64_bit_range_is_accepted_to_its_lowest_value(self):
        # -(2**63) is a signed 64-bit value like 2**63-1; one step beyond either end is not
        iw, w = self.two_channels()
        low = -(2 ** 63)
        for value in (low - 1, 2 ** 63):
            with self.subTest(value=value):
                before = len(self.rc.rejected)
                self.put(w, json.dumps(self.good(w, media={"snapshot": {"bytes_written": value}})).encode())
                with self.assertLogs("qsentry.supervisor", level="WARNING"):
                    self.advance(61.0)  # past the warning's rate limit
                    iw.poll()
                self.assertEqual(len(self.rc.rejected), before + 1)
                self.assertEqual(self.counters[0].samples, 5)  # nothing applied
                self.assertNotIn("media", w.report)
                self.report(w, counters={"samples": 5, "packets": 25})  # a good one again
                iw.poll()
                self.assertEqual(w.state, "running")
        before = len(self.rc.rejected)
        self.put(w, json.dumps(self.good(w, media={"snapshot": {"bytes_written": low}})).encode())
        iw.poll()
        self.assertEqual(len(self.rc.rejected), before)
        self.assertEqual((self.counters[0].samples, w.report["media"]), (9, {"snapshot": {"bytes_written": low}}))
        self.assertEqual(iw.media_status()[0]["snapshot"], {"bytes_written": low})

    def test_an_exit_after_a_bad_report_is_finalized_from_the_last_good_one(self):
        for mode in ("live", "video"):
            with self.subTest(mode=mode):
                self.rc = RecordingConsumer()
                self.rc.procs_seen = self.procs
                iw, w = self.workers(mode, loop=False, n=2, consumer=self.rc)
                self.connect(w)
                self.report(w, next_seq=5, counters={"samples": 5})
                iw.poll()
                self.put(w, b'{"pid": %d, "final": true, "next_seq": {"0": "x"}}' % w.pid)
                self.exit(w, 0, bye=True)
                with self.assertLogs("qsentry.supervisor", level="WARNING"):
                    iw.poll()  # applies (rejects) the report, then finalizes: never raises
                self.assertEqual(w.state, "failed")  # no final report: the files did not finish
                self.assertEqual(self.counters[0].samples, 5)

    def test_the_warning_is_rate_limited_per_worker(self):
        iw, w = self.two_channels()
        with self.assertLogs("qsentry.supervisor", level="WARNING") as logs:
            for _ in range(5):
                self.put(w, NESTED)
                self.advance(0.5)
                iw.poll()
            self.advance(61.0)
            self.put(w, b"[]")
            iw.poll()
        self.assertEqual(len(self.rc.rejected), 6)
        self.assertEqual(len(logs.output), 2, logs.output)


class ApplyIngestTests(unittest.TestCase):
    """``ChannelCounters.apply_ingest`` checks every new value before it assigns any."""

    def channel(self) -> ChannelCounters:
        c = ChannelCounters("c0")
        c.status, c.samples, c.packets, c.ring_seconds = "streaming", 5, 25, 8.0
        c.last_sample_ns, c.remote_degrade_ns, c.ingest_lag_ms = 111, 222, 3.5
        return c

    @staticmethod
    def fields(c: ChannelCounters) -> dict:
        return {name: getattr(c, name) for name in c.__dataclass_fields__
                if not isinstance(getattr(c, name), Window)}

    def assert_refused(self, entry: dict) -> None:
        c = self.channel()
        before = self.fields(c)
        with self.assertRaises((TypeError, ValueError, OverflowError)):
            c.apply_ingest(entry, {"samples": 1, "packets": 1})
        self.assertEqual(self.fields(c), before)

    def test_an_entry_that_cannot_be_applied_changes_nothing(self):
        for bad in ({"analysis_fps": []}, {"base_fps": "x"}, {"last_sample_ns": [1]}, {"last_degrade_ns": "y"},
                    {"ingest_lag_ms": {"current": [1]}}, {"samples": [1, 2]}):
            with self.subTest(bad=bad):
                self.assert_refused({"status": "finished", "samples": 9, "packets": 45, **bad})

    def test_float_fields_must_be_finite(self):
        for value in (math.nan, math.inf, -math.inf):
            for bad in ({"analysis_fps": value}, {"base_fps": value}, {"ring_seconds": value},
                        {"ingest_lag_ms": {"current": value, "p95": 1.0, "n": 3}}):
                with self.subTest(bad=bad):
                    self.assert_refused({"status": "finished", "samples": 9, **bad})

    def test_a_good_entry_is_applied_in_full(self):
        c = self.channel()
        c.apply_ingest({"status": "finished", "samples": 9, "packets": 45, "analysis_fps": 3, "base_fps": 5.0,
                        "ring_seconds": None, "last_sample_ns": 7, "last_degrade_ns": 8,
                        "ingest_lag_ms": {"current": 1.25, "p95": 2.0, "n": 4}}, {"samples": 1, "packets": 1})
        self.assertEqual((c.status, c.samples, c.packets, c.analysis_fps, c.base_fps, c.ring_seconds),
                         ("finished", 10, 46, 3.0, 5.0, None))
        self.assertEqual((c.last_sample_ns, c.remote_degrade_ns, c.ingest_lag_ms, c.ingest_lag_remote),
                         (7, 8, 1.25, {"current": 1.25, "p95": 2.0, "n": 4}))


class SpecAndOwnerTests(Case):
    def test_the_channel_split_reaches_the_consumer_before_any_worker_starts(self):
        cfg = parse_config({"pipeline": {"mode": "live", "ingest_workers": 2}, "model": {"manifest": MANIFEST},
                            "channels": [{"id": f"cam{i}", "url": CLIP, "loop": True} for i in range(5)]},
                           base_dir=ROOT)
        channels = [c for c in cfg.channels if c.enabled]
        counters = [CounterRegistry().channel(c.id) for c in channels]
        iw = IngestWorkers(cfg, channels, counters, self.rc, socket_path=Path("/nonexistent/infer.sock"),
                           run_dir=Path("/nonexistent"), instance_id="t", frame_hw=(640, 640), resize="letterbox",
                           interpolation="linear")
        self.assertEqual(self.rc.owner_calls, [({0: 0, 1: 0, 2: 1, 3: 1, 4: 1}, 0)])
        iw.start()
        self.assertEqual(len(self.procs), 2)
        self.assertEqual(len(self.rc.owner_calls), 1)

    def test_the_spec_asks_for_owner_only_modes(self):
        iw, w = self.workers("video", loop=False, consumer=self.rc)
        self.assertEqual(iw._spec(w)["shm_mode"], 0o600)


class RealConsumerTests(Case):
    def test_a_nested_report_through_the_real_consumer(self):
        """The contract case: a worker REPORT of b'[' * 20000 + b']' * 20000 (40000 bytes, one record)."""
        tmp = tempfile.TemporaryDirectory(prefix="qssv")  # short: the socket path limit
        self.addCleanup(tmp.cleanup)
        instance = "s" + uuid.uuid4().hex[:12]
        sock = os.path.join(tmp.name, "infer.sock")
        events = []
        consumer = ShmConsumer(sock, instance, SHAPE, on_event=events.append)
        self.addCleanup(consumer.close)
        self.next_pids.append(os.getpid())  # the producer below runs in this process
        iw, w = self.workers("video", loop=False, consumer=consumer, socket_path=sock)
        producer = ShmProducer(sock, instance, 0, SHAPE, 4, lock_dir=tmp.name, reconnect_max_s=5.0)
        self.addCleanup(producer.close)
        end = time.monotonic() + 5.0
        while not producer.connected and time.monotonic() < end:
            consumer.receive(0.005)
        self.assertTrue(producer.connected)
        self.assertTrue(producer.send_report(NESTED))
        while consumer.producers()[0].report is None and time.monotonic() < end:
            consumer.receive(0.005)
        with self.assertLogs("qsentry.supervisor", level="WARNING"):
            iw.poll()  # returns normally
        consumer.receive(0.005)
        self.assertEqual([e.kind for e in events if e.kind == "quarantined"], ["quarantined"])
        self.assertEqual((consumer.stats.bad_reports, consumer.stats.protocol_errors), (1, 1))
        iw.poll()  # the same report is not tried again
        self.assertEqual(consumer.stats.bad_reports, 1)
        self.assertEqual(w.state, "starting")


if __name__ == "__main__":
    import unittest

    unittest.main()
