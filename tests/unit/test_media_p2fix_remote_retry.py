"""P2R-22: in video-clock mode the media proxy waits for the transport instead of refusing.

The shared-memory consumer refuses a command while the worker has 256 commands without a final
result (or the result inbox or the send queue is full). Before the fix ``RemoteMediaService``
turned every such refusal into a final refusal, also in video-clock mode, and sent the close op only
once, so which media lines existed depended on timing (C012). Now, in video-clock mode:

* ``request()`` takes the results that arrived meanwhile, waits about 20 ms and sends again, for up to
  ``video_wait_s``; it returns TRANSPORT at once when the worker is not connected and after the
  wait; a worker whose wait ran out is refused at once until a send to it gets through again.
* It never holds the proxy's lock while it waits: ``stats()``, ``pending()``, ``poll_results()``
  and ``close()`` return at once, and ``close()`` makes it return CLOSED.
* ``close()`` sends the close op again while the transport refuses it, until it is accepted or
  the worker is gone, so it still waits for every result.

Live mode keeps refusing at once (FULL while connected, TRANSPORT when not; tests/unit/test_media_remote.py).
The last case runs the real ``ShmConsumer``/``ShmProducer`` pair with its 256-command limit.
"""

import threading
import time
import unittest
from collections import deque

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_remote import FakeLink, req
from tests.unit.test_shm import ShmCase
from qsentry.common.event_types import MediaKind, MediaRefusal, MediaResult, MediaState
from qsentry.media.remote import MediaCommandBridge, RemoteMediaService

SHAPE = (8, 8, 3)


class LimitedLink(FakeLink):
    """FakeLink with the consumer's bound: no new command while ``max_open`` are without a final result."""

    def __init__(self, max_open: int = 256) -> None:
        super().__init__()
        self.max_open = max_open
        self.refused = 0

    def send_command(self, worker_id, payload):
        with self._lock:
            full = len(self._open) >= self.max_open
        if full:
            self.refused += 1
            return None
        return super().send_command(worker_id, payload)


class QueueMedia:
    """Video-clock MediaWorker stand-in: a 64-entry queue that request() waits on, a media thread
    that handles one request every ``per_request_s`` (snapshot COMPLETE, clip GENERATING then
    COMPLETE), and close() that handles what is queued."""

    def __init__(self, per_request_s: float = 0.002, queue_size: int = 64) -> None:
        self.per_request_s = per_request_s
        self.queue_size = queue_size
        self._cond = threading.Condition()
        self._queue: deque = deque()
        self._results: list[MediaResult] = []
        self._closing = False
        self.handled = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def request(self, r) -> bool:
        with self._cond:
            while len(self._queue) >= self.queue_size and not self._closing:
                self._cond.wait(0.5)
            if self._closing:
                return False
            self._queue.append(r)
            self._cond.notify_all()
        return True

    def _handle(self, r) -> None:
        if r.kind is MediaKind.CLIP:
            self._results.append(MediaResult(r.request_id, r.kind, r.channel_idx, r.event_id,
                                             MediaState.GENERATING, r.rel_path, start_t=r.t_s))
        self._results.append(MediaResult(r.request_id, r.kind, r.channel_idx, r.event_id, MediaState.COMPLETE,
                                         r.rel_path, size_bytes=10, sha256="ab" * 32, start_t=r.t_s, end_t=r.t_s))
        self.handled += 1

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closing:
                    self._cond.wait(0.5)
                if not self._queue:
                    return
                r = self._queue[0]
            time.sleep(self.per_request_s)
            with self._cond:
                self._queue.popleft()
                self._handle(r)
                self._cond.notify_all()

    def poll_results(self):
        with self._cond:
            out, self._results = self._results, []
        return out

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        self._thread.join(30)

    def stats(self) -> dict:
        return {}


def requests(n: int) -> list:
    return [req(MediaKind.CLIP if i % 2 else MediaKind.SNAPSHOT, n=i) for i in range(n)]


class VideoClockRetryTests(unittest.TestCase):
    def wired(self, link, media):
        bridge = MediaCommandBridge(media)
        bridge.attach(link)
        link.on_command = bridge.on_command
        bridge.start()
        self.addCleanup(bridge.close)
        return RemoteMediaService(link, {0: 3}.get, live=False)

    def test_400_requests_are_all_sent_and_the_close_op_waits(self):
        link = LimitedLink(256)
        p = self.wired(link, QueueMedia(per_request_s=0.002))
        got = []
        for r in requests(400):
            outcome = p.request(r)
            self.assertIs(outcome, True, (r.request_id, outcome, p.stats()))
            got += p.poll_results()
        self.assertGreater(link.refused, 0)  # the 256-command window was full: the case of C012
        p.close(timeout_s=30)
        got += p.poll_results()
        st = p.stats()
        self.assertEqual((st["refused_transport"], st["close_ops"], st["close_timeouts"], st["pending"]), (0, 1, 0, 0))
        self.assertGreater(st["send_retries"], 0)
        finals = sorted(r.request_id for r in got if r.state is MediaState.COMPLETE)
        self.assertEqual(finals, sorted(r.request_id for r in requests(400)))
        self.assertEqual(sum(r.state is MediaState.GENERATING for r in got), 200)

    def test_waiting_request_never_blocks_the_proxy_and_close_ends_it(self):
        link = FakeLink()
        link.refuse = True  # connected, but every command is refused (256 open, inbox full)
        link.on_command = lambda cmd: None
        p = RemoteMediaService(link, {0: 3}.get, live=False)
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("r", p.request(req(MediaKind.SNAPSHOT))), daemon=True)
        t.start()
        time.sleep(0.3)
        self.assertTrue(t.is_alive(), out)  # still waiting for the transport, not refused
        for call in (p.stats, p.pending, p.poll_results):
            t0 = time.monotonic()
            call()
            self.assertLess(time.monotonic() - t0, 0.05, call.__name__)
        t0 = time.monotonic()
        p.close(timeout_s=0.5)  # its close op is refused too: close gives up after 0.5 s
        t.join(1.0)
        self.assertFalse(t.is_alive())
        self.assertIs(out["r"], MediaRefusal.CLOSED)
        st = p.stats()
        self.assertEqual((st["refused_closed"], st["refused_transport"], st["sent"]), (1, 0, 0))
        self.assertGreater(st["send_retries"], 3)
        self.assertGreater(st["close_retries"], 3)
        self.assertEqual((st["close_ops"], st["close_timeouts"]), (0, 1))

    def test_results_that_arrive_while_waiting_are_kept(self):
        link = LimitedLink(1)
        link.on_command = lambda cmd: None  # the test answers
        p = RemoteMediaService(link, {0: 3}.get, live=False)
        a, b = req(MediaKind.SNAPSHOT, n=1), req(MediaKind.SNAPSHOT, n=2)
        self.assertIs(p.request(a), True)
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("r", p.request(b)), daemon=True)
        t.start()
        time.sleep(0.2)
        self.assertTrue(t.is_alive())
        link._answer(1, MediaResult(a.request_id, a.kind, 0, a.event_id, MediaState.COMPLETE, a.rel_path).to_json(),
                     True)  # frees the window; the waiting request takes this result and sends
        t.join(2.0)
        self.assertIs(out.get("r"), True)
        self.assertEqual([(r.request_id, r.state) for r in p.poll_results()], [(a.request_id, MediaState.COMPLETE)])
        self.assertEqual(p.pending(), 1)

    def test_not_connected_and_wait_ran_out(self):
        link = FakeLink()
        link.on_command = lambda cmd: None
        p = RemoteMediaService(link, {0: 3}.get, live=False)
        p.video_wait_s = 0.3
        link.connected = False
        t0 = time.monotonic()
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, n=1)), MediaRefusal.TRANSPORT)  # at once
        self.assertLess(time.monotonic() - t0, 0.2)
        link.connected = True
        link.refuse = True
        t0 = time.monotonic()
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, n=2)), MediaRefusal.TRANSPORT)  # after video_wait_s
        self.assertGreaterEqual(time.monotonic() - t0, 0.3)
        t0 = time.monotonic()
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, n=3)), MediaRefusal.TRANSPORT)  # stuck worker: at once
        self.assertLess(time.monotonic() - t0, 0.2)
        link.refuse = False
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, n=4)), True)  # it takes commands again
        link.refuse = True
        t0 = time.monotonic()
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, n=5)), MediaRefusal.TRANSPORT)  # waits again
        self.assertGreaterEqual(time.monotonic() - t0, 0.3)
        st = p.stats()
        self.assertEqual((st["refused_transport"], st["sent"]), (4, 1))

    def test_worker_lost_while_waiting(self):
        link = FakeLink()
        link.refuse = True
        link.on_command = lambda cmd: None
        p = RemoteMediaService(link, {0: 3}.get, live=False)
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("r", p.request(req(MediaKind.SNAPSHOT))), daemon=True)
        t.start()
        time.sleep(0.2)
        link.connected = False
        t.join(1.0)
        self.assertIs(out.get("r"), MediaRefusal.TRANSPORT)

    def test_close_op_is_sent_again_until_accepted(self):
        link = LimitedLink(1)
        closes = []

        def on_command(cmd):
            if cmd.payload.startswith(b'{"op"'):
                closes.append(cmd.remote_id)
                link._answer(cmd.remote_id, b"{}", True)

        link.on_command = on_command
        p = RemoteMediaService(link, {0: 3}.get, live=False)
        a = req(MediaKind.CLIP, n=1)
        self.assertIs(p.request(a), True)  # cmd 1 stays open: the window (1) is full
        done = threading.Event()
        t = threading.Thread(target=lambda: (p.close(timeout_s=5), done.set()), daemon=True)
        t.start()
        time.sleep(0.3)
        self.assertFalse(done.is_set())  # it waits: the close op was refused, not dropped
        link._answer(1, MediaResult(a.request_id, a.kind, 0, a.event_id, MediaState.COMPLETE, a.rel_path).to_json(),
                     True)
        self.assertTrue(done.wait(2.0))
        st = p.stats()
        self.assertEqual((st["close_ops"], st["close_timeouts"], len(closes)), (1, 0, 1))
        self.assertGreater(st["close_retries"], 0)
        self.assertEqual([r.state for r in p.poll_results()], [MediaState.COMPLETE])

    def test_close_gives_up_on_a_worker_that_is_gone(self):
        link = LimitedLink(1)
        link.on_command = lambda cmd: None
        p = RemoteMediaService(link, {0: 3}.get, live=False)
        self.assertIs(p.request(req(MediaKind.CLIP, n=1)), True)
        done = threading.Event()
        threading.Thread(target=lambda: (p.close(timeout_s=10), done.set()), daemon=True).start()
        time.sleep(0.2)
        link.lose_worker()  # the consumer fails the open command; the close op is not sent any more
        self.assertTrue(done.wait(2.0))
        got = p.poll_results()
        self.assertEqual([(r.state, "worker lost" in (r.error or "")) for r in got], [(MediaState.FAILED, True)])
        self.assertEqual((p.stats()["close_timeouts"], p.stats()["close_ops"]), (0, 0))


class RealTransportTests(ShmCase):
    """The real consumer refuses at 256 open commands (shm MAX_PENDING_COMMANDS)."""

    def test_400_requests_over_shared_memory(self):
        consumer = self.consumer(SHAPE)
        media = QueueMedia(per_request_s=0.002)
        bridge = MediaCommandBridge(media)
        producer = self.producer(0, 2, SHAPE, on_command=bridge.on_command)
        bridge.attach(producer)
        bridge.start()
        self.addCleanup(bridge.close)
        self.connect(consumer, producer)
        p = RemoteMediaService(consumer, {0: 0}.get, live=False)
        got = []
        for r in requests(400):
            outcome = p.request(r)
            self.assertIs(outcome, True, (r.request_id, outcome, p.stats()))
            got += p.poll_results()
        p.close(timeout_s=60)
        got += p.poll_results()
        st = p.stats()
        self.assertGreater(consumer.stats.commands_refused, 0)  # the window was full at least once
        self.assertEqual((st["refused_transport"], st["close_ops"], st["close_timeouts"], st["pending"]), (0, 1, 0, 0))
        finals = sorted(r.request_id for r in got if r.state is MediaState.COMPLETE)
        self.assertEqual(finals, sorted(r.request_id for r in requests(400)))
        bridge.close()
        self.assertEqual(bridge.stats()["results_dropped"], 0)


if __name__ == "__main__":
    unittest.main()
