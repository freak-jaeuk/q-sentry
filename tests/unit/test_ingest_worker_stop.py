"""The ingest worker process (``ingest.worker.run``) with a stand-in for the shared memory: a thread that cannot be
started, and a stop signal that comes while the stop event is being set or waited for."""
import dataclasses
import signal
import tempfile
import threading
import types
import unittest
from unittest import mock

from qsentry.ingest import channel, worker
from qsentry.media.config import MediaConfig
from qsentry.transport import shm


class FakeProducer:
    """Connected from the start; notes the reports and ``close``."""

    last: "FakeProducer"
    generation, last_error = 1, None

    def __init__(self, *args, **kwargs):
        self.stats = types.SimpleNamespace(as_dict=dict, released=0)
        self.reports, self.closed = [], False
        FakeProducer.last = self

    def wait_connected(self, timeout_s):
        return True

    def send_report(self, payload):
        self.reports.append(payload)

    def drain(self, timeout_s):
        return True

    def in_flight(self):
        return 0

    def open_commands(self):
        return 0

    def close(self):
        self.closed = True


class WorkerCase(unittest.TestCase):
    def setUp(self):
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        for target, name, new in ((shm, "ShmProducer", FakeProducer), (worker, "_JOIN_S", 2.0)):
            patch = mock.patch.object(target, name, new)
            patch.start()
            self.addCleanup(patch.stop)

    def spec(self, mode="live", media=None, root=""):
        return {"worker_id": 0, "instance_id": "x", "socket": "", "run_dir": "", "n_slots": 2, "frame_hw": [8, 8],
                "resize": "stretch", "interpolation": "bilinear", "mode": mode, "sample_fps": 5.0,
                "frame_age_drop_ms": 300.0, "overload_step_down": False, "rtsp": {}, "report_interval_s": 0.05,
                "channels": [{"idx": i, "config": {"id": f"cam{i}", "url": "missing.mp4"}} for i in (0, 1)],
                "media": media, "media_root": root}


class FailedStartTests(WorkerCase):
    def start_fails_at(self, name):
        real = threading.Thread.start

        def start(thread):
            if thread.name == name:
                raise RuntimeError("can't start new thread")
            real(thread)

        with tempfile.TemporaryDirectory() as root, mock.patch.object(threading.Thread, "start", start), \
                self.assertLogs("qsentry", "ERROR") as logs:
            code = worker.run(self.spec(media=dataclasses.asdict(MediaConfig()), root=root))
        self.assertEqual(code, worker.EXIT_ERROR)
        self.assertIn("can't start new thread", "\n".join(logs.output))
        self.assertNotIn("cannot join thread", "\n".join(logs.output))
        self.assertTrue(FakeProducer.last.closed)  # the segment is unlinked, and the consumer gets the BYE
        self.assertIn(b'"final":true', FakeProducer.last.reports[-1])

    def test_the_error_is_shown_and_the_worker_closes(self):
        for name in ("media", "media-bridge", "ingest-cam0", "ingest-cam1"):
            with self.subTest(thread=name):
                self.start_fails_at(name)


class StopEvent(threading.Event):
    """Gets one more SIGTERM inside every ``set`` and ``wait``, and counts a call inside a call: the real event holds
    a lock there that its thread cannot take twice, and hangs."""

    inside, nested = False, 0

    def guarded(self, call, *args):
        if threading.current_thread() is not threading.main_thread():
            return call(*args)
        if self.inside:
            self.nested += 1
            return True
        self.inside = True
        try:
            signal.raise_signal(signal.SIGTERM)
            return call(*args)
        finally:
            self.inside = False

    def set(self):
        self.guarded(super().set)

    def wait(self, timeout=None):
        return self.guarded(super().wait, timeout)


class StopSignalTests(WorkerCase):
    def run_worker(self, mode, signal_at_start):
        events = []

        class FakeRunner(threading.Thread):
            def __init__(self, cfg, idx, **kwargs):
                super().__init__(daemon=True)
                self.cfg, self.idx, self.next_seq, self.finished = cfg, idx, 0, threading.Event()

            def start(self):
                super().start()
                if signal_at_start:
                    signal.raise_signal(signal.SIGTERM)

            def run(self):
                self.finished.set()

        def event():
            events.append(StopEvent())
            return events[-1]

        with mock.patch.object(channel, "ChannelRunner", FakeRunner), \
                mock.patch.object(worker, "threading", types.SimpleNamespace(Event=event)):
            self.assertEqual(worker.run(self.spec(mode)), worker.EXIT_OK)
        self.assertTrue(events[0].is_set())
        self.assertEqual([e.nested for e in events], [0] * len(events))
        self.assertTrue(FakeProducer.last.closed)

    def test_second_signal_while_the_first_one_is_handled(self):
        self.run_worker("live", signal_at_start=True)

    def test_first_signal_while_the_worker_leaves_by_itself(self):  # its files ended just then
        self.run_worker("video", signal_at_start=False)


if __name__ == "__main__":
    unittest.main()
