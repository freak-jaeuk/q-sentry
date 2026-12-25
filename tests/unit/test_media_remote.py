"""Media requests across processes (``qsentry.media.remote``) with in-process stand-ins for the
shared-memory consumer and producer and for the ingest worker's MediaWorker.

* A request travels to the worker that owns the channel; GENERATING and the final state come back
  as MediaResults; the command id never leaves the proxy.
* Every accepted request ends in a final state: a refusal by the media worker is SKIPPED (marked
  with the refusal), a command that ended with an error (worker lost) or a malformed command is
  FAILED, and in live mode a request without a final result in time is FAILED (later results are
  ignored). Refusals of the proxy itself return a ``MediaRefusal``.
* ``close()`` reaches every connected worker after its requests; the worker closes its media,
  sends the results and only then answers; the proxy keeps those results for ``poll_results``.
  ``CloseOrderTests`` pin that order with a media close that takes time and with result sends
  that fail once while the command stays open (P2R-67).

More proxy and bridge cases: tests/unit/test_media_p2fix_remote_*.py.
"""

import json
import threading
import time
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import MediaKind, MediaRefusal, MediaRequest, MediaResult, MediaState
from qsentry.media.remote import CLOSE_OP, MediaCommandBridge, RemoteMediaService
from qsentry.transport.shm import Command, CommandResult


class FakeLink:
    """ShmConsumer and ShmProducer of one worker in one process: commands go to the producer's
    ``on_command`` at once; results come back in ``poll_command_results``."""

    def __init__(self, worker_id: int = 3) -> None:
        self.worker_id = worker_id
        self.on_command = None
        self.connected = True
        self.refuse = False
        self._lock = threading.Lock()
        self._next = 0
        self._open: set[int] = set()
        self._results: list[CommandResult] = []
        self.sent: list[bytes] = []

    # consumer side
    def send_command(self, worker_id: int, payload: bytes):
        if worker_id != self.worker_id or not self.connected or self.refuse:
            return None
        with self._lock:
            self._next += 1
            cmd_id = self._next
            self._open.add(cmd_id)
        self.sent.append(payload)
        try:
            self.on_command(Command(cmd_id + 1000, payload, cmd_id))  # producer-local id differs
        except Exception as exc:  # the real producer answers with an error result
            self._answer(cmd_id, b"", True, f"command handler failed: {type(exc).__name__}")
        return cmd_id

    def poll_command_results(self):
        with self._lock:
            out, self._results = self._results, []
        return out

    def producers(self):
        return [type("Info", (), {"worker_id": self.worker_id, "state": "active" if self.connected else "gone"})()]

    def lose_worker(self) -> None:  # the consumer fails every open command when a connection ends
        self.connected = False
        for cmd_id in sorted(self._open):
            self._answer(cmd_id, b"", True, "worker lost: end of stream")

    def _answer(self, cmd_id, payload, final, error=None):
        with self._lock:
            if cmd_id not in self._open:
                return False
            if final:
                self._open.discard(cmd_id)
            self._results.append(CommandResult(self.worker_id, cmd_id, payload, final, error))
            return True

    # producer side (ids are the producer's own)
    def send_command_result(self, cmd_id: int, payload: bytes, final: bool) -> bool:
        return self.connected and self._answer(cmd_id - 1000, payload, final)

    def command_open(self, cmd_id: int) -> bool:
        return self.connected and (cmd_id - 1000) in self._open


class FakeMedia:
    """MediaWorker stand-in: snapshots complete at once, clips report GENERATING then COMPLETE."""

    def __init__(self, refuse: set[str] = frozenset()) -> None:
        self.refuse = set(refuse)
        self.closed = False
        self.requests: list[MediaRequest] = []
        self._results: list[MediaResult] = []
        self._lock = threading.Lock()

    def request(self, req: MediaRequest) -> bool:
        if self.closed or req.request_id in self.refuse:
            return False
        self.requests.append(req)
        with self._lock:
            if req.kind is MediaKind.CLIP:
                self._results.append(self._result(req, MediaState.GENERATING))
            self._results.append(self._result(req, MediaState.COMPLETE))
        return True

    def _result(self, req, state):
        return MediaResult(req.request_id, req.kind, req.channel_idx, req.event_id, state, req.rel_path,
                           size_bytes=10 if state is MediaState.COMPLETE else 0, sha256="ab" * 32 if state is
                           MediaState.COMPLETE else "", start_t=req.t_s, end_t=req.t_s)

    def poll_results(self):
        with self._lock:
            out, self._results = self._results, []
        return out

    def close(self) -> None:
        self.closed = True

    def stats(self) -> dict:
        return {}


def req(kind: MediaKind, n: int = 1, channel_idx: int = 0, pre_s: float = 10.0, post_s: float = 20.0) -> MediaRequest:
    return MediaRequest(f"ev{n}:{kind.value}", kind, f"cam{channel_idx}", channel_idx, f"ev{n}", 2.4, 2400,
                        f"cam{channel_idx}/19700101/ev{n}_{kind.value}.x", pre_s=pre_s, post_s=post_s)


def collect(proxy: RemoteMediaService, n: int, timeout: float = 5.0) -> list[MediaResult]:
    got: list[MediaResult] = []
    end = time.monotonic() + timeout
    while len(got) < n and time.monotonic() < end:
        got += proxy.poll_results()
        time.sleep(0.01)
    return got


class RemoteMediaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.link = FakeLink()
        self.media = FakeMedia(refuse={"ev9:snapshot"})
        self.bridge = MediaCommandBridge(self.media)
        self.bridge.attach(self.link)
        self.link.on_command = self.bridge.on_command
        self.bridge.start()
        self.owner = {0: 3, 1: 3}

    def tearDown(self) -> None:
        self.bridge.close()

    def proxy(self, live: bool = False, **kw) -> RemoteMediaService:
        return RemoteMediaService(self.link, self.owner.get, live=live, **kw)

    def test_round_trip(self):
        p = self.proxy()
        self.assertTrue(p.request(req(MediaKind.SNAPSHOT)))
        self.assertTrue(p.request(req(MediaKind.CLIP)))
        got = collect(p, 3)
        self.assertEqual([(r.request_id, r.state) for r in got],
                         [("ev1:snapshot", MediaState.COMPLETE), ("ev1:clip", MediaState.GENERATING),
                          ("ev1:clip", MediaState.COMPLETE)])
        self.assertEqual(self.media.requests[0], req(MediaKind.SNAPSHOT))  # the request as sent
        self.assertEqual(p.pending(), 0)
        self.assertEqual(json.loads(self.link.sent[0])["request_id"], "ev1:snapshot")
        st = p.stats()
        self.assertEqual((st["sent"], st["results"], st["pending"]), (2, 3, 0))

    def test_refusals(self):
        # Live mode: a transport refusal is FULL while the worker is connected (the incident layer
        # may retry), TRANSPORT when it is not. Video-clock mode waits instead (test_media_p2fix_remote_retry).
        p = self.proxy(live=True)
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, channel_idx=7)), MediaRefusal.UNKNOWN_CHANNEL)  # no worker
        self.link.refuse = True
        self.assertIs(p.request(req(MediaKind.SNAPSHOT)), MediaRefusal.FULL)  # the transport refused: full
        self.link.refuse = False
        self.link.connected = False
        self.assertIs(p.request(req(MediaKind.SNAPSHOT)), MediaRefusal.TRANSPORT)  # not connected
        self.link.connected = True
        self.assertIs(p.request("not a request"), MediaRefusal.INVALID)  # never raises
        self.assertTrue(p.request(req(MediaKind.SNAPSHOT, n=9)))  # the media worker refuses: SKIPPED, final
        got = collect(p, 1)
        self.assertEqual([(r.request_id, r.state, r.detail["reason"]) for r in got],
                         [("ev9:snapshot", MediaState.SKIPPED, "refused by the media worker")])
        st = p.stats()
        self.assertEqual((st["refused_no_worker"], st["refused_transport"], st["refused_invalid"]), (1, 2, 1))

    def test_lost_worker_fails_open_requests(self):
        self.bridge.close()  # nothing answers any more: requests stay open
        p = self.proxy()
        self.assertTrue(p.request(req(MediaKind.CLIP)))
        self.link.lose_worker()
        got = collect(p, 1)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].state, MediaState.FAILED)
        self.assertIn("worker lost", got[0].error)
        self.assertEqual((got[0].request_id, got[0].event_id, got[0].rel_path),
                         ("ev1:clip", "ev1", "cam0/19700101/ev1_clip.x"))

    def test_malformed_command_is_failed(self):
        # Payloads the bridge cannot parse: the producer answers them with an error result at once.
        for payload in (b'{"op": "reboot"}', b"{not json", b'{"kind": "snapshot"}'):
            self.assertIsNotNone(self.link.send_command(3, payload))
            res = self.link.poll_command_results()
            self.assertEqual(len(res), 1, payload)
            self.assertTrue(res[0].final and "command handler failed" in res[0].error, payload)
        p = self.proxy()  # the bridge serves the next request normally
        self.assertTrue(p.request(req(MediaKind.SNAPSHOT)))
        self.assertEqual(collect(p, 1)[0].state, MediaState.COMPLETE)

    def test_unreadable_result_is_failed(self):
        p = self.proxy()
        self.bridge.close()
        self.assertTrue(p.request(req(MediaKind.SNAPSHOT)))
        self.link._answer(1, b"garbage", True)
        got = collect(p, 1)
        self.assertEqual((got[0].state, got[0].error), (MediaState.FAILED, "unreadable result from the ingest worker"))

    def test_close_keeps_the_results(self):
        p = self.proxy()
        for n in range(3):
            self.assertTrue(p.request(req(MediaKind.CLIP, n=n)))
        p.close(timeout_s=5)
        self.assertTrue(self.media.closed)
        self.assertEqual(self.link.sent[-1], CLOSE_OP)
        self.assertFalse(p.request(req(MediaKind.SNAPSHOT, n=5)))  # closed
        got = p.poll_results()
        finals = [r for r in got if r.state is MediaState.COMPLETE]
        self.assertEqual(sorted(r.request_id for r in finals), [f"ev{n}:clip" for n in range(3)])
        self.assertEqual(p.stats()["close_timeouts"], 0)

    def test_live_deadline(self):
        self.bridge.close()
        p = self.proxy(live=True, deadline_margin_s=0.05)
        self.assertTrue(p.request(req(MediaKind.CLIP, pre_s=0.0, post_s=0.0)))
        time.sleep(0.1)
        got = p.poll_results()
        self.assertEqual([(r.state, r.error) for r in got],
                         [(MediaState.FAILED, "no result from the ingest worker in time")])
        self.link._answer(1, MediaResult("ev1:clip", MediaKind.CLIP, 0, "ev1", MediaState.COMPLETE, "p").to_json(),
                          True)
        self.assertEqual(p.poll_results(), [])  # late: ignored
        st = p.stats()
        self.assertEqual((st["expired"], st["unknown"]), (1, 1))


class CloseHandlesQueue(FakeMedia):
    """Like the video-clock MediaWorker: requests wait in its queue, and close() handles them, which
    takes a while; the results appear only then."""

    def request(self, r):
        if self.closed:
            return False
        self.requests.append(r)
        return True

    def close(self):
        time.sleep(0.3)
        with self._lock:
            for r in self.requests:
                if r.kind is MediaKind.CLIP:
                    self._results.append(self._result(r, MediaState.GENERATING))
                self._results.append(self._result(r, MediaState.COMPLETE))
        self.closed = True


class FullOnceLink(FakeLink):
    """The producer's result queue is full once for every media result: the first send of each
    result fails while its command stays open (results backed up behind a full socket)."""

    def __init__(self):
        super().__init__()
        self._refused = set()

    def send_command_result(self, cmd_id, payload, final):
        key = (cmd_id, payload, final)
        if payload != b"{}" and key not in self._refused:
            self._refused.add(key)
            return False
        return super().send_command_result(cmd_id, payload, final)


class CloseOrderTests(unittest.TestCase):
    """P2R-67 (design 16장 영상 시계 모드 (2)): the worker closes its media, sends every result and only
    then answers the close op, so every final result is there when ``close()`` returns."""

    def run_case(self, link):
        media = CloseHandlesQueue()
        bridge = MediaCommandBridge(media)
        bridge.attach(link)
        link.on_command = bridge.on_command
        bridge.start()
        try:
            p = RemoteMediaService(link, {0: 3}.get, live=False)
            for n in range(3):
                self.assertTrue(p.request(req(MediaKind.CLIP, n=n)))
            p.close(timeout_s=5)
            got = p.poll_results()  # close() returned: every result of the worker must be here
            finals = sorted(r.request_id for r in got if r.state is MediaState.COMPLETE)
            self.assertEqual(finals, [f"ev{n}:clip" for n in range(3)], [(r.request_id, r.state) for r in got])
            self.assertEqual(p.pending(), 0)
            self.assertEqual(p.stats()["close_timeouts"], 0)
        finally:
            bridge.close()

    def test_results_before_close_answer_slow_media_close(self):
        self.run_case(FakeLink())

    def test_results_before_close_answer_result_queue_full_once(self):
        self.run_case(FullOnceLink())


if __name__ == "__main__":
    unittest.main()
