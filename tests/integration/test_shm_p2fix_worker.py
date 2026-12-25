"""Ingest worker processes against a real ``ShmConsumer`` (no model): P2R-09, P2R-10, P2R-49.

* P2R-09 (C020): a worker with 100 channels used to send no REPORT at all (its counters alone
  were over one record), so the supervisor never saw it run. Its reports now arrive.
* P2R-10 (C021): a video-clock worker without media left after a fixed 10 s drain although the
  engine was still releasing frames; the consumer then discarded the rest, and no report came
  during the drain (``worker_stale``). Now the drain lasts while frames keep coming back, reports
  go on meanwhile, and every published frame is received; at the end of its files a video-clock
  worker also waits while the engine takes none of its frames for longer than 10 s.
* P2R-49 (C069): a worker killed between two reports: the supervisor puts the samples it
  published since then into their buckets from what the consumer read (drop records, a number
  never published, a frame discarded unread), so S equals the bucket sum.

Channels are a tiny synthetic clip (64x64, made here); frames are 16x16 or 8x8.
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import uuid
from pathlib import Path
from unittest import mock

import av
import numpy as np

from tests import ROOT
from qsentry import supervisor
from qsentry.common.config import parse_config
from qsentry.metrics.counters import CounterRegistry
from qsentry.supervisor import IngestWorkers
from qsentry.transport.shm import SHM_DIR, ShmConsumer, sweep_locks, sweep_segments

MANIFEST = str(ROOT / "models/dfine-n-coco/manifest.json")
SRC = str(ROOT / "src")


def make_tiny_clip(path: Path, seconds: float, fps: int = 10) -> Path:
    """A synthetic H.264 clip, 64x64, keyframe every second, no B-frames (test data only)."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width = stream.height = 64
        stream.pix_fmt = "yuv420p"
        stream.options = {"g": str(fps), "bf": "0"}
        for i in range(int(round(seconds * fps))):
            img = np.full((64, 64, 3), (i * 12) % 255, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return path


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            return fh.read().rsplit(b")", 1)[1].split()[0] != b"Z"
    except OSError:
        return False


class WorkerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.clips = tempfile.TemporaryDirectory(prefix="qsclip")
        cls.clip2 = str(make_tiny_clip(Path(cls.clips.name) / "tiny_2s.mp4", 2.0))
        cls.clip10 = str(make_tiny_clip(Path(cls.clips.name) / "tiny_10s.mp4", 10.0))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.clips.cleanup()

    def setUp(self) -> None:
        self.instance = "p" + uuid.uuid4().hex[:12]
        self.tmp = tempfile.TemporaryDirectory(prefix="qswk")  # short: the socket path limit
        self.run_dir = self.tmp.name
        self.sock = os.path.join(self.run_dir, "infer.sock")
        self.procs: list[subprocess.Popen] = []
        self.consumer: ShmConsumer | None = None

    def tearDown(self) -> None:
        for proc in self.procs:  # only processes this test started
            if proc.poll() is None:
                proc.kill()
                proc.wait(10)
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    stream.close()
        if self.consumer is not None:
            self.consumer.close()
        sweep_segments(self.instance, self.run_dir)  # what a killed producer left
        sweep_locks(self.instance, self.run_dir)
        rest = sorted(n for n in os.listdir(self.run_dir) if not n.endswith(".log"))
        self.tmp.cleanup()
        self.assertEqual([n for n in os.listdir(SHM_DIR) if n.startswith(f"qs_{self.instance}_")], [])
        self.assertEqual(rest, [], "files left in the run directory")

    def spec(self, mode: str, channels: list[dict], n_slots: int, frame_hw=(16, 16)) -> dict:
        cfg = parse_config({"pipeline": {"mode": mode, "ingest_workers": 1}, "model": {"manifest": MANIFEST},
                            "channels": channels}, base_dir=ROOT)
        return {"worker_id": 0, "instance_id": self.instance, "socket": self.sock, "run_dir": self.run_dir,
                "n_slots": n_slots, "frame_hw": list(frame_hw), "resize": "stretch", "interpolation": "bilinear",
                "mode": mode, "sample_fps": 5.0, "frame_age_drop_ms": 300.0, "overload_step_down": False,
                "rtsp": dataclasses.asdict(cfg.rtsp), "report_interval_s": 0.5, "log_level": "INFO",
                "parent_pid": os.getpid(),
                "channels": [{"idx": i, "seq_start": 0, "config": dataclasses.asdict(ch)}
                             for i, ch in enumerate(cfg.channels)],
                "media": None, "media_root": "", "media_ring_min_s": 0.0, "linger": False}

    def start_worker(self, spec: dict) -> subprocess.Popen:
        env = dict(os.environ, PYTHONPATH=SRC, CUDA_VISIBLE_DEVICES="")
        with open(os.path.join(self.run_dir, "worker.log"), "wb") as log_file:
            proc = subprocess.Popen([sys.executable, "-m", "qsentry.ingest.worker"], stdin=subprocess.PIPE,
                                    stdout=subprocess.DEVNULL, stderr=log_file, env=env)
        self.procs.append(proc)
        proc.stdin.write(json.dumps(spec).encode())
        proc.stdin.close()
        return proc

    def worker_log(self) -> str:
        try:
            with open(os.path.join(self.run_dir, "worker.log"), "rb") as fh:
                return fh.read(20_000).decode("utf-8", "replace")
        except OSError:
            return ""

    def stop_worker(self, proc: subprocess.Popen, timeout_s: float = 30.0) -> int:
        """SIGTERM, and keep the consumer reading so the worker's drain can end."""
        proc.send_signal(signal.SIGTERM)
        end = time.monotonic() + timeout_s
        while (proc.poll() is None or any(i.state == "active" for i in self.consumer.producers())) \
                and time.monotonic() < end:
            item = self.consumer.receive(0.02)
            if item is not None and item.slot is not None:
                self.consumer.release(item.slot)
        self.assertIsNotNone(proc.poll(), "the worker did not stop")
        return proc.returncode


class ManyChannelsTests(WorkerCase):
    def test_worker_with_100_channels_reports(self):
        self.consumer = ShmConsumer(self.sock, self.instance, (16, 16, 3))
        channels = [{"id": f"c{i:03d}", "url": self.clip2, "loop": True} for i in range(100)]
        proc = self.start_worker(self.spec("live", channels, n_slots=256))
        connected = None
        report = None
        end = time.monotonic() + 30.0
        while report is None and time.monotonic() < end:
            item = self.consumer.receive(0.02)
            if item is not None and item.slot is not None:
                self.consumer.release(item.slot)
            infos = self.consumer.producers()
            if infos and connected is None:
                connected = time.monotonic()
            if infos and infos[0].report is not None:
                report, delay = infos[0].report, time.monotonic() - connected
            if connected is not None and time.monotonic() - connected > 10.0:
                break
        self.assertIsNotNone(connected, "the worker never connected:\n" + self.worker_log())
        self.assertIsNotNone(report, "no REPORT within 10 s of connecting:\n" + self.worker_log())
        # The first report comes one report interval (0.5 s) after the channels started.
        self.assertLess(delay, 2.0, f"first REPORT {delay:.2f} s after connecting")
        rep = json.loads(report)
        self.assertEqual(sorted(rep["channels"]), sorted(str(i) for i in range(100)))
        self.assertEqual(rep["transport"]["reports_too_big"], 0)
        self.assertGreater(len(report), 60_000)  # it did not fit into one record
        self.assertGreaterEqual(self.consumer.stats.reports_joined, 1)
        self.assertEqual(self.stop_worker(proc), 0)
        self.assertNotIn("report too large", self.worker_log())


class DrainTests(WorkerCase):
    def test_video_drain_lasts_while_the_engine_releases_frames(self):
        """48 slots in flight when the file ends, an engine that takes 0.3 s per frame: the drain
        needs about 14 s, more than the 10 s the old fixed drain allowed."""
        self.consumer = ShmConsumer(self.sock, self.instance, (16, 16, 3))
        spec = self.spec("video", [{"id": "c0", "url": self.clip10, "pacing": "asap"}], n_slots=48)
        proc = self.start_worker(spec)
        received = 0
        arrivals: list[float] = []  # when each new REPORT was seen
        last_ns = 0
        t0 = time.monotonic()
        while time.monotonic() - t0 < 120:
            item = self.consumer.receive(0.05)
            if item is not None and item.slot is not None:
                received += 1
                time.sleep(0.3)  # a slow, steady engine
                self.consumer.release(item.slot)
            infos = self.consumer.producers()
            if infos and infos[0].report_ns != last_ns:
                last_ns = infos[0].report_ns
                arrivals.append(time.monotonic())
            if proc.poll() is not None and not any(i.state == "active" for i in infos):
                break
        self.assertEqual(proc.returncode, 0, self.worker_log())
        (info,) = self.consumer.producers()
        rep = json.loads(info.report)
        self.assertTrue(rep["final"])
        published = rep["next_seq"]["0"]
        self.assertGreaterEqual(published, 48)
        self.assertEqual(rep["channels"]["0"]["samples"], published)
        self.assertEqual((received, self.consumer.stats.published, self.consumer.stats.discarded, info.discarded),
                         (published, published, 0, 0))
        self.assertEqual(info.seqs[0].discarded, ())
        gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
        self.assertLess(max(gaps), 2.0, f"no report for {max(gaps):.1f} s while frames were in flight")
        self.assertNotIn("still in flight at exit", self.worker_log())

    def latest_report(self) -> dict | None:
        """Read the socket without handing out frames (as while the engine works on other
        workers' frames) and return the newest REPORT."""
        time.sleep(0.25)
        self.consumer.poll_command_results()  # reads by itself when receive() has not run for 0.2 s
        infos = self.consumer.producers()
        return json.loads(infos[0].report) if infos and infos[0].report else None

    def test_video_drain_waits_while_the_engine_serves_other_workers(self):
        """The consumer serves every worker's frames in arrival order, so with several workers
        and many slots the last frames of one worker can wait behind the others' for longer than
        10 s without any release (seen with 4 workers x 256 slots on two logical CPUs: 24 frames
        lost, 'no release for 10 s'). A video-clock worker whose files ended must still hand
        every frame to the engine (MUST-13 AC2): here nothing is taken for 12 s."""
        self.consumer = ShmConsumer(self.sock, self.instance, (16, 16, 3))
        proc = self.start_worker(self.spec("video", [{"id": "c0", "url": self.clip10, "pacing": "asap"}], n_slots=48))
        end = time.monotonic() + 30.0
        while self.consumer.stats.published < 48 and time.monotonic() < end:
            self.latest_report()
        self.assertEqual(self.consumer.stats.published, 48, self.worker_log())  # every slot in flight
        for _ in range(2):  # room for the last two samples: the file ends
            item = self.consumer.receive(1.0)
            self.consumer.release(item.slot)
        received = 2
        while not (self.latest_report() or {}).get("finished") and time.monotonic() < end:
            pass
        self.assertTrue(self.latest_report()["finished"], self.worker_log())
        pause_end = time.monotonic() + 12.0  # the engine is busy elsewhere: nothing taken, nothing released
        while time.monotonic() < pause_end:
            self.latest_report()
        self.assertIsNone(proc.poll(), "the worker left while its frames waited:\n" + self.worker_log())
        end = time.monotonic() + 30.0
        while (proc.poll() is None or any(i.state == "active" for i in self.consumer.producers())) \
                and time.monotonic() < end:
            item = self.consumer.receive(0.02)
            if item is not None and item.slot is not None:
                received += 1
                self.consumer.release(item.slot)
        self.assertEqual(proc.returncode, 0, self.worker_log())
        (info,) = self.consumer.producers()
        rep = json.loads(info.report)
        self.assertEqual((rep["final"], rep["next_seq"]["0"]), (True, 50))
        self.assertEqual((received, self.consumer.stats.published, self.consumer.stats.discarded), (50, 50, 0))
        log_text = self.worker_log()
        self.assertIn("still waiting for the engine", log_text)
        self.assertNotIn("still in flight at exit", log_text)

    def test_a_sigterm_ends_a_long_drain_at_the_stop_bound_with_a_clean_exit(self):
        """A stop with a long backlog: 48 frames in flight at the SIGTERM, an engine that takes
        one every 0.3 s (14 s of work). The drain reports while frames come back and ends
        ``stop_drain_s`` (4 s here; the supervisor passes 15 s) after the signal, safely before the
        supervisor's SIGKILL; the worker sends its final report and BYE and exits 0, and the
        frames still queued are discarded and noted per channel (dropped_transport). Before, it
        drained as long as releases came (round 1: SIGKILLed after 20 s) or for a fixed 10 s
        without a report (start tree)."""
        self.consumer = ShmConsumer(self.sock, self.instance, (16, 16, 3))
        spec = dict(self.spec("video", [{"id": "c0", "url": self.clip10, "pacing": "asap"}], n_slots=48),
                    stop_drain_s=4.0)
        proc = self.start_worker(spec)
        end = time.monotonic() + 30.0
        while self.consumer.stats.published < 48 and time.monotonic() < end:
            self.latest_report()
        self.assertEqual(self.consumer.stats.published, 48, self.worker_log())  # every slot in flight
        proc.send_signal(signal.SIGTERM)
        t_term = time.monotonic()
        received = 0
        arrivals: list[float] = []
        last_ns = self.consumer.producers()[0].report_ns
        exited_s = None
        while time.monotonic() - t_term < 40.0:
            item = self.consumer.receive(0.05)
            if item is not None and item.slot is not None:
                received += 1
                time.sleep(0.3)  # a slow, steady engine
                self.consumer.release(item.slot)
            infos = self.consumer.producers()
            if infos[0].report_ns != last_ns:
                last_ns = infos[0].report_ns
                arrivals.append(time.monotonic())
            if exited_s is None and proc.poll() is not None:
                exited_s = time.monotonic() - t_term
            if exited_s is not None and infos[0].state != "active":
                break
        self.assertIsNotNone(exited_s, "the worker did not stop:\n" + self.worker_log())
        self.assertEqual(proc.returncode, 0, self.worker_log())
        self.assertGreaterEqual(exited_s, 4.0 - 0.6)  # it drained while frames came back ...
        self.assertLess(exited_s, 4.0 + 3.0, self.worker_log())  # ... and stopped at the bound
        (info,) = self.consumer.producers()
        self.assertEqual(info.state, "closed")  # a BYE, not a lost connection
        rep = json.loads(info.report)
        self.assertTrue(rep["final"])
        self.assertEqual((self.consumer.stats.published, info.last_seq[0]), (48, 47))
        left = 48 - received
        self.assertGreater(left, 0)  # the backlog was longer than the bound
        self.assertEqual((self.consumer.stats.discarded, info.discarded, len(info.seqs[0].discarded)),
                         (left, left, left))
        # What the supervisor adds to the channel's dropped_transport (the report covers them all).
        self.assertEqual(info.seqs[0].discarded_before(rep["next_seq"]["0"]), left)
        gaps = [b - a for a, b in zip([t_term] + arrivals, arrivals)]
        self.assertTrue(gaps, "no report during the drain")
        self.assertLess(max(gaps), 2.0, f"no report for {max(gaps):.1f} s while frames were in flight")
        self.assertIn("4 s after SIGTERM", self.worker_log())


# A stand-in ingest worker for the kill test: the real ShmProducer, a scripted sequence of samples.
# It reads the supervisor's spec from stdin like qsentry.ingest.worker does.
_KILL_CHILD = r"""
import sys
sys.modules.setdefault("openvino.tools.ovc", None)
import json, os, time
from qsentry.common.types import ResizeInfo, ResizeMode, SampleMeta
from qsentry.transport.shm import ShmProducer

spec = json.loads(sys.stdin.read())
p = ShmProducer(spec["socket"], spec["instance_id"], spec["worker_id"], (8, 8, 3), 4, lock_dir=spec["run_dir"])
if not p.wait_connected(10):
    sys.exit(3)
RESIZE = ResizeInfo(ResizeMode.STRETCH, 8, 8, 8, 8, 1.0, 1.0)

def meta(seq):
    t = 1_000_000_000 + seq * 200_000_000
    return SampleMeta("cam0", 0, seq, seq * 18000, seq * 0.2, t, t, "recv", t, RESIZE)

def frame(seq):
    lease = None
    while lease is None:
        lease = p.acquire(timeout_s=1.0)
    lease.array[...] = seq % 256
    assert p.publish(lease, meta(seq))

for seq in range(10):  # before the last report: drop records 3 and 7 (no slot)
    if seq in (3, 7):
        assert p.publish_drop(meta(seq))
    else:
        frame(seq)
ch = {"samples": 10, "dropped_no_slot": 2, "status": "streaming"}
assert p.send_report(json.dumps({"worker": spec["worker_id"], "pid": os.getpid(), "final": False, "finished": False,
                                 "next_seq": {"0": 10}, "channels": {"0": ch}}).encode())
frame(10)
frame(11)
assert p.publish_drop(meta(12)) and p.publish_drop(meta(13))
# 14 is a resize error: its number is never published
frame(15)
print("ready", flush=True)
time.sleep(120)
"""


class KillAccountingTests(WorkerCase):
    def test_killed_worker_keeps_the_s_sum(self):
        self.consumer = ShmConsumer(self.sock, self.instance, (8, 8, 3))
        cfg = parse_config({"pipeline": {"mode": "live", "ingest_workers": 1}, "model": {"manifest": MANIFEST},
                            "channels": [{"id": "cam0", "url": self.clip2, "loop": False}]}, base_dir=ROOT)
        channels = [c for c in cfg.channels if c.enabled]
        counters = [CounterRegistry().channel(c.id) for c in channels]
        c = counters[0]
        engine_last: dict[int, int] = {}
        ready = threading.Event()

        def popen(args, **kwargs):
            with open(os.path.join(self.run_dir, "child.log"), "wb") as log_file:
                proc = subprocess.Popen([sys.executable, "-c", _KILL_CHILD], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=log_file, env=kwargs.get("env"),
                                        start_new_session=True)
            self.procs.append(proc)
            threading.Thread(target=lambda: proc.stdout.readline() == b"ready\n" and ready.set(), daemon=True).start()
            return proc

        fake_subprocess = types.SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL,
                                                TimeoutExpired=subprocess.TimeoutExpired)
        with mock.patch.object(supervisor, "subprocess", fake_subprocess):
            iw = IngestWorkers(cfg, channels, counters, self.consumer, socket_path=Path(self.sock),
                               run_dir=Path(self.run_dir), instance_id=self.instance, frame_hw=(8, 8),
                               resize="stretch", interpolation="bilinear",
                               last_received_seq=lambda idx: engine_last.get(idx, -1))
            iw.start()
            w = iw.workers[0]
            proc = self.procs[0]
            # The engine's part: count each frame in deadline, leave drop records to the worker;
            # stop reading once drop record 13 came (frame 15 stays queued in the consumer).
            end = time.monotonic() + 20.0
            while engine_last.get(0, -1) < 13 and time.monotonic() < end:
                item = self.consumer.receive(0.02)
                if item is not None:
                    engine_last[0] = max(engine_last.get(0, -1), item.meta.seq)
                    if item.slot is not None:
                        c.in_deadline += 1
                        self.consumer.release(item.slot)
                iw.poll()
            self.assertEqual(engine_last.get(0), 13, self.worker_log())
            self.assertTrue(ready.wait(10.0))
            iw.poll()
            self.assertEqual(w.state, "running")
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(10)
            # The engine has stopped polling: the consumer reads the end of the connection itself
            # (poll_command_results does when receive() has not run for 0.2 s) and discards frame 15.
            end = time.monotonic() + 10.0
            while self.consumer.producers()[0].state == "active" and time.monotonic() < end:
                time.sleep(0.25)
                self.consumer.poll_command_results()
            self.assertEqual(self.consumer.producers()[0].state, "lost")
            iw.poll()
        self.assertEqual(w.state, "failed")
        self.assertEqual(self.consumer.stats.discarded, 1)
        self.assertEqual((c.samples, c.in_deadline, c.dropped_no_slot, c.dropped_transport), (16, 10, 4, 2))
        buckets = (c.in_deadline + c.late + c.dropped_age + c.dropped_no_slot + c.dropped_rate + c.infer_errors
                   + c.resize_errors + c.dropped_transport)
        self.assertEqual(c.samples, buckets)


if __name__ == "__main__":
    unittest.main()
