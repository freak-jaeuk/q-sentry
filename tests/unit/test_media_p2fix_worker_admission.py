"""P2 fix round, media worker: admission, refusal codes, handling order and per-channel statistics.

* P2R-21 (contracts K04, K13): in live mode one channel's burst could take every slot of the
  process-wide queue, so another channel's first alarm lost its snapshot and clip; each channel now
  has a share of the queue (FULL beyond it), requests are served round-robin over the channels with
  snapshots first (video-clock mode keeps FIFO), and stats() reports refusals and queued requests per
  channel and the live request wait.
* K04: request() returns a MediaRefusal code instead of False, and a request() waiting for room in
  video-clock mode returns CLOSED promptly once close() was called.
"""

import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import IPPP, FakeChannel, ring_packets, wait_results
from qsentry.common.event_types import MediaKind, MediaRefusal, MediaRequest, MediaState
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker


def req(ch, n, kind, t_s=7.0):
    ext = "jpg" if kind is MediaKind.SNAPSHOT else "mp4"
    return MediaRequest(f"{ch}-{n}-{kind.value}", kind, f"cam{ch:02d}", ch, f"e{ch}-{n}", t_s, None,
                        f"cam{ch:02d}/e{n}_{kind.value}.{ext}", boxes=((100.0, 100.0, 200.0, 300.0),),
                        labels=("person",), pre_s=5.0, post_s=0.5)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "media"
        self.workers = []

    def tearDown(self):
        for w in self.workers:
            w.close(timeout_s=5)
        self._tmp.cleanup()

    def worker(self, n_channels=2, live=True, feed=True, **kw) -> MediaWorker:
        """A worker over ``n_channels`` rings of the people clip (8 s, fed completely); not started."""
        base = dict(min_free_mb=0.0, fsync=False)  # otherwise the default MediaConfig
        base.update(kw)
        w = MediaWorker(MediaConfig(**base), self.root, live=live)
        self.workers.append(w)
        for i in range(n_channels):
            ch = FakeChannel(w, idx=i, channel_id=f"cam{i:02d}", keep_s=30.0)
            ch.segment(IPPP)
            if feed:
                ch.feed(ring_packets(IPPP))
        return w


class ShareTests(Base):
    def test_c056_one_channels_burst_leaves_room_for_another_channels_first_alarm(self):
        w = self.worker()  # default queue_size 64, two channels: a share of 32 each
        accepted = sum(bool(w.request(req(0, n, kind))) for n in range(32)
                       for kind in (MediaKind.SNAPSHOT, MediaKind.CLIP))  # cam00: 32 alarms in one sample
        second = [w.request(req(1, 0, kind)) for kind in (MediaKind.SNAPSHOT, MediaKind.CLIP)]
        self.assertEqual(second, [True, True])
        self.assertEqual(accepted, 32)
        st = w.stats()
        self.assertEqual(st["queued_by_channel"], {"cam00": 32, "cam01": 2})
        self.assertEqual(st["refused_by_channel"], {"cam00": 32})
        self.assertEqual(st["refused_full"], 32)
        w.start()
        results = wait_results(w, 34, timeout_s=120)
        cam01 = {r.kind: r.state for r in results if r.channel_idx == 1 and r.state is not MediaState.GENERATING}
        self.assertEqual(cam01, {MediaKind.SNAPSHOT: MediaState.COMPLETE, MediaKind.CLIP: MediaState.COMPLETE})
        st = w.stats()
        self.assertEqual(st["queued_by_channel"], {})
        self.assertEqual(st["request_wait_ms"]["n"], 34)
        self.assertIsInstance(st["request_wait_ms"]["p95"], float)
        self.assertGreaterEqual(st["request_wait_ms"]["max"], st["request_wait_ms"]["p95"])

    def test_share_and_total(self):
        w = self.worker(n_channels=5, queue_size=8)  # share max(2, 8 // 5) = 2
        got = [w.request(req(0, n, MediaKind.SNAPSHOT)) for n in range(3)]
        self.assertEqual(got, [True, True, MediaRefusal.FULL])  # the queue has room, the share is used
        got = [w.request(req(ch, n, MediaKind.SNAPSHOT)) for ch in (1, 2, 3) for n in range(2)]
        self.assertEqual(got, [True] * 6)
        self.assertIs(w.request(req(4, 0, MediaKind.SNAPSHOT)), MediaRefusal.FULL)  # 8 queued: the total binds
        st = w.stats()
        self.assertEqual(st["refused_by_channel"], {"cam00": 1, "cam04": 1})
        self.assertEqual(st["queued_by_channel"], {"cam00": 2, "cam01": 2, "cam02": 2, "cam03": 2})
        self.assertTrue(all(type(v) is int for d in (st["refused_by_channel"], st["queued_by_channel"])
                            for v in d.values()))

    def test_video_clock_mode_has_no_share(self):
        w = self.worker(n_channels=2, live=False, queue_size=4)
        self.assertEqual([w.request(req(0, n, MediaKind.SNAPSHOT)) for n in range(4)], [True] * 4)
        self.assertEqual(w.stats()["request_wait_ms"], {"n": 0, "p95": None, "max": None})


class OrderTests(Base):
    def handling_order(self, live):
        w = self.worker(live=live)
        order = [(0, 0, MediaKind.CLIP), (0, 1, MediaKind.SNAPSHOT), (0, 2, MediaKind.SNAPSHOT),
                 (1, 0, MediaKind.CLIP), (1, 1, MediaKind.SNAPSHOT)]
        for ch, n, kind in order:
            self.assertTrue(w.request(req(ch, n, kind)))
        w.start()
        results = wait_results(w, len(order), timeout_s=60)
        first = []
        for r in results:  # the media thread answers each request first when it handles it
            if r.request_id not in first:
                first.append(r.request_id)
        return first

    def test_live_round_robin_snapshots_first(self):
        self.assertEqual(self.handling_order(True),
                         ["0-1-snapshot", "1-1-snapshot", "0-2-snapshot", "0-0-clip", "1-0-clip"])

    def test_video_clock_mode_keeps_arrival_order(self):
        self.assertEqual(self.handling_order(False),
                         ["0-0-clip", "0-1-snapshot", "0-2-snapshot", "1-0-clip", "1-1-snapshot"])


class RefusalCodeTests(Base):
    def test_each_refusal_path_returns_its_code(self):
        w = self.worker(n_channels=1, queue_size=2)
        self.assertIs(w.request(req(0, 0, MediaKind.SNAPSHOT)), True)
        self.assertIs(w.request(req(0, 1, MediaKind.SNAPSHOT)), True)
        self.assertIs(w.request(req(0, 2, MediaKind.SNAPSHOT)), MediaRefusal.FULL)
        self.assertIs(w.request(req(5, 0, MediaKind.SNAPSHOT)), MediaRefusal.UNKNOWN_CHANNEL)
        bad_id = MediaRequest("x", MediaKind.SNAPSHOT, "other", 0, "e", 1.0, None, "cam00/x.jpg")
        self.assertIs(w.request(bad_id), MediaRefusal.UNKNOWN_CHANNEL)
        self.assertIs(w.request(None), MediaRefusal.INVALID)  # type: ignore[arg-type]
        self.assertIs(w.request(MediaRequest("m", "movie", "cam00", 0, "e", 1.0, None, "cam00/m.mp4")),  # type: ignore[arg-type]
                      MediaRefusal.INVALID)
        off = self.worker(n_channels=1, snapshot=False)
        self.assertIs(off.request(req(0, 0, MediaKind.SNAPSHOT)), MediaRefusal.OFF)
        w.close()
        self.assertIs(w.request(req(0, 3, MediaKind.SNAPSHOT)), MediaRefusal.CLOSED)
        c = w.counters
        self.assertEqual((c.refused_full, c.refused_unknown_channel, c.refused_invalid, c.refused_closed),
                         (1, 2, 2, 1))
        self.assertEqual(off.counters.refused_disabled, 1)

    def test_waiting_request_returns_closed_promptly_after_close(self):
        w = self.worker(n_channels=1, live=False, queue_size=1)  # not started: nothing drains the queue
        self.assertIs(w.request(req(0, 0, MediaKind.SNAPSHOT)), True)
        out = {}

        def waiting():
            out["result"] = w.request(req(0, 1, MediaKind.CLIP))
            out["at"] = time.monotonic()

        t = threading.Thread(target=waiting)
        t.start()
        time.sleep(0.3)
        self.assertTrue(t.is_alive(), "request() waits for room in video-clock mode")
        closed_at = time.monotonic()
        w.close()
        t.join(5)
        self.assertIs(out.get("result"), MediaRefusal.CLOSED)
        self.assertLess(out["at"] - closed_at, 1.0)
        self.assertEqual(w.counters.refused_closed, 1)
        self.assertEqual(w._channels[0].writers, ())  # the refused clip's buffer is not left registered


if __name__ == "__main__":
    unittest.main()
