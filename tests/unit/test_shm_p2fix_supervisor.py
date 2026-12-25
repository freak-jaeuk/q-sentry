"""Supervision rules of the ingest workers (design 12장 '감독(최소한)'), driven step by step.

The real ``IngestWorkers`` runs against a stand-in for the ``ShmConsumer`` (it only reads
``producers()``) and a fake ``Popen``; a fake clock replaces ``time`` in ``qsentry.supervisor``, so
every delay is exact and no process is started.

* P2R-78 (C070): the restart backoff doubles 1, 2, 4, 8, 16, 30, 30 s and starts at 1 s again
  after a process that ran 60 s; channels go ``worker_stale`` when reports stop for more than 5 s
  and the next report clears it; a live worker whose finite files ended is not restarted; a worker
  killed with -9 (live with finite files, and video-clock mode) marks its channels ``failed`` with
  ``last_error``. Each test fails on one of the review's mutants A, B, D and E.
* P2R-09 (C020): a connected worker that has never reported (its REPORT could not be sent) also
  goes ``worker_stale`` after 5 s instead of staying 'starting' unnoticed.
* P2R-49 (C069): after a worker is killed between two reports, the samples it published since
  are added to S and each lands in its outcome bucket, so S equals the bucket sum.
* P2R-10 (review round 1, R1-1): the spec gives every worker a drain bound after SIGTERM that
  ends well before ``stop()``'s SIGKILL.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import tempfile
import time
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

from tests import ROOT
from qsentry import supervisor
from qsentry.common.config import parse_config
from qsentry.metrics.counters import CounterRegistry
from qsentry.supervisor import IngestWorkers
from qsentry.transport.shm import MAX_REPORT_BYTES, ProducerInfo, ShmConsumer, ShmProducer
from tests.unit.test_shm import SHAPE, fill, make_meta

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")
MANIFEST = str(ROOT / "models/dfine-n-coco/manifest.json")
_PID_BASE = 4_194_304  # Linux's largest pid_max: no /proc entry exists above it


def outcomes(c) -> int:
    """Every sample ends in exactly one bucket (KPI-01 accounting, design 7장)."""
    return (c.in_deadline + c.late + c.dropped_age + c.dropped_no_slot + c.dropped_rate + c.infer_errors
            + c.resize_errors + c.dropped_transport)


class FakeProc:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode: int | None = None
        self.stdin = io.BytesIO()
        self.signals: list[int] = []

    def poll(self) -> int | None:
        return self.returncode

    def send_signal(self, sig: int) -> None:
        self.signals.append(sig)

    def kill(self) -> None:
        self.returncode = -9

    def wait(self, timeout=None) -> int | None:
        return self.returncode


class StandInConsumer:
    """The part of ``ShmConsumer`` the supervisor uses: the newest connection per worker, FEEDBACK
    with the real consumer's size limit (``ShmConsumer.send_feedback``), the channel split
    (``set_channel_owners``) and rejected reports (``reject_report``, P2D-13)."""

    def __init__(self) -> None:
        self.infos: dict[int, ProducerInfo] = {}
        self.feedback: list[tuple[int, bytes]] = []
        self.owners: dict[int, int] | None = None
        self.rejected: list[tuple[int, str]] = []

    def producers(self) -> list[ProducerInfo]:
        return [info.copy() for info in self.infos.values()]

    def set_channel_owners(self, owners) -> None:
        self.owners = dict(owners)

    def reject_report(self, conn_id: int, reason: str) -> bool:
        self.rejected.append((conn_id, reason))
        return True

    def send_feedback(self, worker_id: int, payload: bytes) -> bool:
        if len(payload) > MAX_REPORT_BYTES:
            raise ValueError(f"feedback of {len(payload)} bytes exceeds {MAX_REPORT_BYTES}")
        self.feedback.append((worker_id, payload))
        return True


class SupervisorCase(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 1000.0
        self.procs: list[FakeProc] = []
        self.next_pids: list[int] = []  # pids for the next fake processes (default: none in /proc)
        self.report_ns = 0
        fake_time = types.SimpleNamespace(monotonic=lambda: self.now, sleep=self.advance)
        fake_subprocess = types.SimpleNamespace(Popen=self.popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL,
                                                TimeoutExpired=subprocess.TimeoutExpired)
        for name, value in (("time", fake_time), ("subprocess", fake_subprocess)):
            patcher = mock.patch.object(supervisor, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def popen(self, args, **kwargs) -> FakeProc:
        proc = FakeProc(self.next_pids.pop(0) if self.next_pids else _PID_BASE + 1 + len(self.procs))
        self.procs.append(proc)
        return proc

    def workers(self, mode: str = "live", loop: bool = True, n: int = 1, consumer=None,
                socket_path: str = "/nonexistent/infer.sock") -> tuple[IngestWorkers, object]:
        cfg = parse_config({"pipeline": {"mode": mode, "ingest_workers": 1}, "model": {"manifest": MANIFEST},
                            "channels": [{"id": f"cam{i}", "url": CLIP, "loop": loop} for i in range(n)]},
                           base_dir=ROOT)
        channels = [c for c in cfg.channels if c.enabled]
        self.counters = [CounterRegistry().channel(c.id) for c in channels]
        self.c = self.counters[0]
        self.consumer = consumer if consumer is not None else StandInConsumer()
        iw = IngestWorkers(cfg, channels, self.counters, self.consumer, socket_path=Path(socket_path),
                           run_dir=Path(socket_path).parent, instance_id="t", frame_hw=(640, 640), resize="letterbox",
                           interpolation="linear")
        iw.start()
        return iw, iw.workers[0]

    def connect(self, w) -> ProducerInfo:
        """The consumer accepted the HELLO of the worker's current process."""
        info = ProducerInfo(conn_id=w.starts, worker_id=w.worker_id, generation=w.starts, pid=w.pid, uid=os.getuid(),
                            segment=f"qs_t_w{w.worker_id}_g{w.starts}", n_slots=w.n_slots,
                            connected_ns=int(self.now * 1e9))
        self.consumer.infos[w.worker_id] = info
        return info

    def report(self, w, *, final: bool = False, finished: bool = False, status: str = "streaming",
               next_seq: int = 0, counters: dict | None = None) -> None:
        """A new REPORT of the worker's current process, as the consumer keeps it."""
        info = self.consumer.infos[w.worker_id]
        rep = {"pid": w.pid, "final": final, "finished": finished,
               "next_seq": {str(idx): next_seq for idx, _ in w.channels},
               "channels": {str(idx): {"status": status, **(counters or {})} for idx, _ in w.channels}}
        self.report_ns += 1
        info.report, info.report_ns = json.dumps(rep).encode(), self.report_ns

    def exit(self, w, code: int, bye: bool = False) -> None:
        """The process exits; the consumer has read the end of its connection."""
        w.proc.returncode = code
        info = self.consumer.infos.get(w.worker_id)
        if info is not None and info.pid == w.pid:
            info.state = "closed" if bye else "lost"


class RestartTests(SupervisorCase):
    def test_backoff_doubles_to_30_s_and_starts_over_after_a_healthy_run(self):
        iw, w = self.workers("live", loop=True)
        delays = []
        for _ in range(7):
            self.connect(w)
            self.report(w)
            iw.poll()
            self.assertEqual(w.state, "running")
            self.advance(0.5)  # every process lives half a second
            self.exit(w, -9)
            iw.poll()
            self.assertEqual((w.state, self.c.status), ("restarting", "worker_lost"))
            exited, starts = self.now, w.starts
            while w.starts == starts:
                self.advance(0.25)
                iw.poll()
                self.assertLess(self.now - exited, 60.0, "never restarted")
            delays.append(self.now - exited)
        self.assertEqual(delays, [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0])
        self.assertEqual((w.restarts, len(self.procs)), (7, 8))
        # A process that ran 60 s or more resets the backoff.
        self.connect(w)
        self.report(w)
        iw.poll()
        self.advance(61.0)
        self.report(w)
        iw.poll()
        self.exit(w, -9)
        iw.poll()
        self.assertEqual((w.state, w.restart_at_s - self.now), ("restarting", 1.0))

    def test_live_worker_whose_finite_files_ended_is_not_restarted(self):
        iw, w = self.workers("live", loop=False)
        self.connect(w)
        self.report(w)
        iw.poll()
        self.report(w, final=True, finished=True, status="finished")
        self.exit(w, 0, bye=True)
        iw.poll()
        self.assertEqual((w.state, self.c.status, self.c.last_error), ("finished", "finished", None))
        self.advance(120.0)
        iw.poll()
        self.assertEqual((w.state, w.starts, len(self.procs)), ("finished", 1, 1))
        self.assertTrue(iw.finished())

    def test_killed_finite_worker_marks_its_channels_failed(self):
        for mode in ("live", "video"):
            with self.subTest(mode=mode):
                iw, w = self.workers(mode, loop=False)
                before = len(self.procs)
                self.connect(w)
                self.report(w)
                iw.poll()
                self.advance(0.3)
                self.exit(w, -9)
                iw.poll()
                self.assertEqual((w.state, self.c.status), ("failed", "failed"))
                self.assertEqual(self.c.last_error, "ingest worker 0 exited with code -9")
                self.advance(120.0)
                iw.poll()
                self.assertEqual((w.state, len(self.procs) - before), ("failed", 0))  # never restarted
                self.assertTrue(iw.finished())


class StaleTests(SupervisorCase):
    def test_reports_stopping_for_5_s_mark_the_channels_stale_until_the_next(self):
        iw, w = self.workers("live", loop=True)
        self.connect(w)
        self.report(w)
        iw.poll()
        self.assertEqual((w.state, self.c.status), ("running", "streaming"))
        self.advance(5.0)
        iw.poll()
        self.assertEqual(self.c.status, "streaming")  # exactly 5 s is not yet stale
        self.advance(0.5)
        iw.poll()
        self.assertEqual(self.c.status, "worker_stale")
        self.report(w)
        iw.poll()
        self.assertEqual(self.c.status, "streaming")

    def test_connected_worker_that_never_reported_goes_stale(self):
        iw, w = self.workers("live", loop=True)
        self.advance(10.0)  # not connected yet (the process may still be importing): not stale
        iw.poll()
        self.assertEqual((w.state, self.c.status), ("starting", "starting"))
        self.connect(w)
        self.advance(5.0)
        iw.poll()
        self.assertEqual(self.c.status, "starting")
        self.advance(0.5)
        iw.poll()
        self.assertEqual((w.state, self.c.status), ("starting", "worker_stale"))
        self.report(w)
        iw.poll()
        self.assertEqual((w.state, self.c.status), ("running", "streaming"))


class FeedbackTests(SupervisorCase):
    def test_feedback_of_a_worker_with_2000_channels_goes_in_several_records(self):
        """P2R-09 lifts the report size limit, so one worker may run thousands of channels. Their
        FEEDBACK (some 40 bytes per channel with large counters) is over one record at about 1500:
        ``send_feedback`` refused it with ValueError, out of every poll. Now it goes in several
        records, each with whole channels, every channel exactly once."""
        n = 2000
        iw, w = self.workers("live", loop=True, n=n)
        for i, c in enumerate(self.counters):
            c.in_deadline, c.late, c.dropped_age, c.infer_errors = 3_000_000_000 + i, 1_000_000 + i, 10_000 + i, 7
        self.connect(w)
        self.report(w)
        iw.poll()
        self.assertEqual(w.state, "running")
        self.consumer.feedback.clear()
        self.advance(1.0)
        iw.poll()
        payloads = [p for worker, p in self.consumer.feedback if worker == w.worker_id]
        self.assertGreater(len(payloads), 1)
        seen: dict[str, list[int]] = {}
        for payload in payloads:
            self.assertLessEqual(len(payload), MAX_REPORT_BYTES)
            part = json.loads(payload)
            self.assertFalse(set(part) & set(seen), "a channel came twice")
            seen.update(part)
        self.assertEqual(seen, {str(i): c.feedback() for i, c in enumerate(self.counters)})


class PurgedAfterByeTests(SupervisorCase):
    def test_frames_discarded_at_the_end_of_a_clean_exit_count_as_lost_in_transport(self):
        """P2R-10 (C021): a worker whose drain gave up sends its final report and BYE while frames
        still wait in the consumer's queue. The consumer discards them unread: they are in the
        reported S, but no outcome reaches the engine. They now count per channel in
        ``dropped_transport`` (they used to show only in the transport's 'discarded'), so S
        still equals the bucket sum. A real ShmConsumer and ShmProducer in this process."""
        tmp = tempfile.TemporaryDirectory(prefix="qssv")  # short: the socket path limit
        self.addCleanup(tmp.cleanup)
        instance = "s" + uuid.uuid4().hex[:12]
        sock = os.path.join(tmp.name, "infer.sock")
        consumer = ShmConsumer(sock, instance, SHAPE)
        self.addCleanup(consumer.close)
        self.next_pids.append(os.getpid())  # the producer below runs in this process
        iw, w = self.workers("video", loop=False, consumer=consumer, socket_path=sock)
        producer = ShmProducer(sock, instance, 0, SHAPE, 16, lock_dir=tmp.name)
        self.addCleanup(producer.close)
        end = time.monotonic() + 5.0
        while not producer.connected and time.monotonic() < end:
            consumer.receive(0.005)
        self.assertTrue(producer.connected)
        for seq in range(10):
            lease = producer.acquire()
            fill(lease.array, 0, seq)
            self.assertTrue(producer.publish(lease, make_meta(0, seq)))
        for _ in range(7):  # the engine takes frames 0..6; 7, 8 and 9 still wait when the worker leaves
            item = None
            while item is None and time.monotonic() < end:
                item = consumer.receive(0.05)
            self.assertIsNotNone(item)
            self.c.in_deadline += 1
            consumer.release(item.slot)
        rep = {"pid": os.getpid(), "final": True, "finished": True, "next_seq": {"0": 10},
               "channels": {"0": {"status": "finished", "samples": 10}}}
        self.assertTrue(producer.send_report(json.dumps(rep).encode()))
        producer.close()  # BYE
        while consumer.producers()[0].state == "active" and time.monotonic() < end:
            self.assertIsNone(consumer.receive(0.02))  # the end of the connection comes first: nothing more
        self.assertEqual((consumer.producers()[0].state, consumer.stats.discarded), ("closed", 3))
        w.proc.returncode = 0
        iw.poll()
        c = self.c
        self.assertEqual((w.state, c.status), ("finished", "finished"))
        self.assertEqual((c.samples, c.in_deadline, c.dropped_transport), (10, 7, 3))
        self.assertEqual(c.samples, outcomes(c))


class StopBoundTests(SupervisorCase):
    def test_workers_end_their_drain_safely_before_the_sigkill(self):
        """P2R-10, review round 1 R1-1: after SIGTERM a worker drains at most ``stop_drain_s``
        (from its spec), which leaves time for the final report, the BYE and the exit before
        ``stop()`` SIGKILLs it."""
        import inspect

        iw, w = self.workers("video", loop=False)
        timeout_s = inspect.signature(iw.stop).parameters["timeout_s"].default
        self.assertEqual(timeout_s, supervisor.STOP_TIMEOUT_S)
        drain_s = iw._spec(w)["stop_drain_s"]
        self.assertGreater(drain_s, 0.0)
        self.assertLessEqual(drain_s + 3.0, timeout_s)


class KillAccountingTests(SupervisorCase):
    def test_samples_after_the_last_report_land_in_their_buckets(self):
        from qsentry.transport.shm import ChannelSeqs

        iw, w = self.workers("live", loop=False)
        info = self.connect(w)
        # Seqs 0..9 before the last report (drop records 3 and 7: no slot), 10..16 after it: frames
        # 10, 11, 15, 16, drop records 12 and 13, 14 never published (a resize error). The engine
        # received the frames up to seq 8 (7 in deadline); 9, 10, 11, 15 and 16 were still queued
        # when the worker was killed, and the consumer discarded them unread.
        self.report(w, next_seq=10, counters={"samples": 10, "dropped_no_slot": 2})
        iw.poll()
        self.c.in_deadline = 7  # the engine's count (inference process)
        info.last_seq = {0: 16}
        info.seqs = {0: ChannelSeqs(first=0, last=16, drops=(3, 7, 12, 13), gaps=((14, 15),),
                                    discarded=(9, 10, 11, 15, 16))}
        self.advance(0.3)
        self.exit(w, -9)
        iw.poll()
        self.assertEqual(w.state, "failed")
        c = self.c
        self.assertEqual((c.samples, c.dropped_no_slot, c.dropped_transport, c.in_deadline), (17, 4, 6, 7))
        self.assertEqual(c.samples, outcomes(c))


if __name__ == "__main__":
    unittest.main()
