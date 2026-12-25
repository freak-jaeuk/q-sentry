"""P2R-35 and P2R-36 (media side): refusals in the multi-process layout look like in-process ones.

* ``MediaCommandBridge`` answers a request its ``MediaWorker`` refused with a final SKIPPED result
  marked with the refusal (``detail["refused"]``, ``REFUSED_KEY``: the ``MediaRefusal`` value;
  'closed' once the bridge closed its media), and the proxy passes the marker on unchanged, so the
  incident layer can write the same refusal line and counter as for a refused ``request()``.
* ``RemoteMediaService`` knows the media config's kind switches: a request of a kind switched off
  is refused at once with ``MediaRefusal.OFF`` (``refused_disabled``) and no command is sent, as
  ``MediaWorker.request`` does in the single-process layout.
* ``request()`` returns the ``MediaRefusal`` codes of contract K04, and ``stats()`` reads only the
  proxy's own counters (it never calls the consumer).
"""

import time
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_remote import FakeLink, FakeMedia, collect, req
from qsentry.common.event_types import (REFUSED_KEY, MediaKind, MediaRefusal, MediaRequest, MediaResult, MediaState,
                                        result_refusal)
from qsentry.media.remote import MediaCommandBridge, RemoteMediaService


class RefusingMedia(FakeMedia):
    """MediaWorker stand-in whose request() returns a fixed outcome for every request."""

    def __init__(self, outcome) -> None:
        super().__init__()
        self.outcome = outcome

    def request(self, r):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome


class Wired(unittest.TestCase):
    def wire(self, media, live=True, **kw) -> tuple[FakeLink, RemoteMediaService]:
        link = FakeLink()
        bridge = MediaCommandBridge(media)
        bridge.attach(link)
        link.on_command = bridge.on_command
        bridge.start()
        self.addCleanup(bridge.close)
        return link, RemoteMediaService(link, {0: 3, 1: 3}.get, live=live, **kw)


class BridgeRefusalTests(Wired):
    def test_marked_refusals(self):
        cases = [(MediaRefusal.FULL, "full"), (MediaRefusal.OFF, "off"), (MediaRefusal.CLOSED, "closed"),
                 (MediaRefusal.UNKNOWN_CHANNEL, "unknown_channel"), (MediaRefusal.INVALID, "invalid"),
                 (False, "unspecified"), (None, "unspecified"), (RuntimeError("boom"), "unspecified")]
        for outcome, value in cases:
            for live in (True, False):
                with self.subTest(outcome=outcome, live=live):
                    link, p = self.wire(RefusingMedia(outcome), live=live)
                    r = req(MediaKind.CLIP, n=7)
                    self.assertIs(p.request(r), True)  # the proxy sent it; the far side refused
                    (got,) = collect(p, 1)
                    self.assertEqual((got.request_id, got.state), (r.request_id, MediaState.SKIPPED))
                    self.assertEqual(got.detail, {"reason": "refused by the media worker", REFUSED_KEY: value})
                    self.assertIs(result_refusal(got), MediaRefusal(value))
                    self.assertEqual(p.pending(), 0)

    def test_refusal_after_the_media_was_closed(self):
        link, p = self.wire(FakeMedia())
        p.close(timeout_s=5)  # the bridge closed its media on the close op
        cmd_id = link.send_command(3, req(MediaKind.SNAPSHOT, n=2).to_json())  # a late command
        self.assertIsNotNone(cmd_id)
        res = []
        for _ in range(200):
            res += link.poll_command_results()
            if res:
                break
            time.sleep(0.01)
        (one,) = res
        got = MediaResult.from_json(one.payload)
        self.assertEqual((got.state, got.detail), (MediaState.SKIPPED, {"reason": "media closed", REFUSED_KEY: "closed"}))
        self.assertIs(result_refusal(got), MediaRefusal.CLOSED)

    def test_accepted_requests_are_unchanged(self):
        link, p = self.wire(FakeMedia())
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, n=1)), True)
        (got,) = collect(p, 1)
        self.assertEqual(got.state, MediaState.COMPLETE)
        self.assertNotIn(REFUSED_KEY, got.detail)
        self.assertIsNone(result_refusal(got))


class KindSwitchTests(Wired):
    def test_clip_switched_off(self):
        media = FakeMedia()
        link, p = self.wire(media, live=False, clip=False)
        self.assertIs(p.request(req(MediaKind.CLIP, n=1)), MediaRefusal.OFF)
        self.assertEqual(link.sent, [])  # no command
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, n=1)), True)
        self.assertEqual(len(link.sent), 1)
        st = p.stats()
        self.assertEqual((st["refused_disabled"], st["sent"], st["requests"]), (1, 1, 2))

    def test_snapshot_switched_off(self):
        link, p = self.wire(FakeMedia(), live=True, snapshot=False)
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, n=1)), MediaRefusal.OFF)
        self.assertEqual(link.sent, [])
        self.assertIs(p.request(req(MediaKind.CLIP, n=1)), True)
        self.assertEqual(p.stats()["refused_disabled"], 1)

    def test_both_off_and_order_of_checks(self):
        link, p = self.wire(FakeMedia(), live=False, snapshot=False, clip=False)
        self.assertIs(p.request("not a request"), MediaRefusal.INVALID)  # invalid before the switches
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, channel_idx=7)), MediaRefusal.OFF)  # switches before the channel
        p.close(timeout_s=5)
        self.assertIs(p.request(req(MediaKind.CLIP)), MediaRefusal.CLOSED)  # closed first
        self.assertEqual(link.sent[-1:], [b'{"op":"close"}'])
        st = p.stats()
        self.assertEqual((st["refused_invalid"], st["refused_disabled"], st["refused_closed"], st["sent"]), (1, 1, 1, 0))


class RequestCodeTests(Wired):
    def test_codes(self):
        link, p = self.wire(FakeMedia(), live=True)
        self.assertIs(p.request(req(MediaKind.SNAPSHOT, channel_idx=9)), MediaRefusal.UNKNOWN_CHANNEL)
        big = MediaRequest("ev1:snapshot", MediaKind.SNAPSHOT, "cam0", 0, "ev1", 1.0, 100, "cam0/x.jpg",
                           labels=("x" * 70_000,))
        self.assertIs(p.request(big), MediaRefusal.INVALID)  # over the transport's payload limit
        for bad in (object(), None, "x"):
            self.assertIs(p.request(bad), MediaRefusal.INVALID)
        self.assertEqual(link.sent, [])
        st = p.stats()
        self.assertEqual((st["refused_no_worker"], st["refused_invalid"]), (1, 4))
        for out in (MediaRefusal.UNKNOWN_CHANNEL, MediaRefusal.INVALID):
            self.assertFalse(out)  # callers test truthiness

    def test_stats_never_calls_the_consumer(self):
        class Untouchable:
            def __getattr__(self, name):
                raise AssertionError(f"stats() called consumer.{name}")

        p = RemoteMediaService(Untouchable(), lambda idx: None, live=False, snapshot=False)
        self.assertIs(p.request(req(MediaKind.SNAPSHOT)), MediaRefusal.OFF)
        self.assertIs(p.request(req(MediaKind.CLIP)), MediaRefusal.UNKNOWN_CHANNEL)
        st = p.stats()
        for key in ("refused_disabled", "send_retries", "close_retries", "results_rejected", "non_final_dropped"):
            self.assertIsInstance(st[key], int, key)
        self.assertEqual((st["refused_disabled"], st["refused_no_worker"], st["pending"], st["kind"]),
                         (1, 1, 0, "remote"))


if __name__ == "__main__":
    unittest.main()
