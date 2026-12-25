"""P2R-21 (events side, contract K04): in live mode a FULL refusal (synchronous, or a SKIPPED result
marked ``refused: full`` by the far-side bridge) keeps the request and resubmits it from later
``process()`` calls, outside the processor lock, until it is accepted, another refusal comes, the
alarm channel's incident clock or the monotonic clock has passed the retry window, or ``stop()``.
Only then is the refusal line written. Video-clock mode never retries. Once a resubmission of a
channel is refused FULL again, the channel's other retries are not asked in that call (review R1-3:
the cost of a burst stays one refused request() per channel and call)."""

import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_events_p2fix_b_support import Feed, Media, finals
from tests.unit.test_media_helpers import IPPP, FakeChannel, demux, ring_packets
from qsentry.common.event_types import MediaKind, MediaRefusal, MediaState
from qsentry.events import processor as processor_mod
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker

FULL = MediaRefusal.FULL


class RetryTests(unittest.TestCase):
    def test_full_refusal_is_resubmitted_and_completes(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media(outcomes=[FULL, True, FULL, True], auto=True)  # snapshot refused twice, clip accepted
            f = Feed(d, live=True, media=media)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1))
            self.assertEqual(f.proc.stats_all()["media_pending_retry"], 1)
            for _ in range(3):
                f.step(active=True)
            rows = f.media_rows()
            s, s_all = f.proc.stats(0), f.proc.stats_all()
        snaps = [r for r in media.requests if r.kind is MediaKind.SNAPSHOT]
        self.assertEqual(len(snaps), 3)
        self.assertTrue(all(r == snaps[0] for r in snaps))  # the same request id and payload
        self.assertEqual(sorted((r["media"], r["state"]) for r in rows),
                         [("clip", "complete"), ("clip", "generating"), ("snapshot", "complete")])
        self.assertEqual((s["media_requested"], s["media_retries"], s["media_refused"], s["media_refused_by"]),
                         (2, 2, 0, {}))
        self.assertEqual(s_all["media_pending_retry"], 0)

    def test_far_side_full_refusal_is_retried(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media()
            f = Feed(d, live=True, media=media)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1))
            snap = media.requests[0]
            media.push(media.result(snap, MediaState.SKIPPED, size_bytes=0, sha256="", start_t=None, end_t=None,
                                    detail={"reason": "refused by the media worker", "refused": "full"}))
            f.step(active=True)  # takes the marked refusal: kept for a retry (no line) and resubmits it
            self.assertEqual(f.media_rows(), [])
            f.step(active=True)
            self.assertEqual([r.request_id for r in media.requests], [snap.request_id, media.requests[1].request_id,
                                                                    snap.request_id])
            media.push(media.result(snap, MediaState.COMPLETE))
            f.step(active=True)
            rows = f.media_rows()
            s = f.proc.stats(0)
        self.assertEqual([(r["media"], r["state"]) for r in rows], [("snapshot", "complete")])
        self.assertEqual((s["media_retries"], s["media_refused"], s["media_results"]), (1, 0, {"complete": 1}))

    def test_video_clock_full_refusal_is_final(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media(outcomes=[FULL], auto=True)
            f = Feed(d, live=False, media=media)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1))
            for _ in range(3):
                f.step(active=True)
            f.proc.stop()
            rows = f.media_rows()
            s = f.proc.stats(0)
        self.assertEqual(len(media.requests), 2)  # never resubmitted
        self.assertEqual([(r["media"], r["state"], r.get("refused")) for r in rows],
                         [("snapshot", "skipped", "full"), ("clip", "generating", None), ("clip", "complete", None)])
        self.assertEqual((s["media_retries"], s["media_refused"], s["media_refused_by"]), (0, 1, {"full": 1}))

    def test_another_refusal_ends_the_retry(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media(outcomes=[FULL, True, MediaRefusal.CLOSED], auto=True)
            f = Feed(d, live=True, media=media)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1))
            for _ in range(3):
                f.step(active=True)
            snap = media.requests[0]
            lines = finals(f.media_rows(), snap.request_id)
        self.assertEqual([(r["state"], r["reason"], r["refused"]) for r in lines], [("skipped", "refused", "closed")])
        self.assertEqual(sum(r.kind is MediaKind.SNAPSHOT for r in media.requests), 2)

    def test_retry_is_given_up_on_the_incident_clock(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media(outcomes=[FULL, True] + [FULL] * 100, auto=True)
            f = Feed(d, live=True, media=media)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1))  # alarm at t=0 (incident clock 0)
            for _ in range(25):  # up to t=5.0: still within the 5 s window
                f.step(active=True)
            self.assertEqual(finals(f.media_rows(), media.requests[0].request_id), [])
            f.step(active=True)  # t=5.2: given up
            lines = finals(f.media_rows(), media.requests[0].request_id)
            s, s_all = f.proc.stats(0), f.proc.stats_all()
        self.assertEqual([(r["state"], r["refused"]) for r in lines], [("skipped", "full")])
        self.assertEqual((s["media_retries"], s["media_refused_by"]), (25, {"full": 1}))
        self.assertEqual(s_all["media_pending_retry"], 0)

    def test_retry_of_a_channel_without_samples_is_given_up_on_the_monotonic_clock(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(processor_mod, "_RETRY_WINDOW_S", 0.3):
            media = Media(outcomes=[FULL, True], default=FULL)
            f = Feed(d, live=True, media=media, channels=("c0", "c1"))
            self.addCleanup(f.log.close)
            f.step(dict(tid=1), idx=0)  # c0 alarms, then produces no more samples
            f.step(active=False, idx=1)
            f.step(active=False, idx=1)
            self.assertEqual(f.media_rows(), [])
            time.sleep(0.4)
            f.step(active=False, idx=1, dt=0.0)
            lines = f.media_rows()
            s = f.proc.stats(0)
        self.assertEqual([(r["ch"], r["media"], r["refused"]) for r in lines], [("c0", "snapshot", "full")])
        self.assertEqual(s["media_retries"], 2)

    def test_pending_retry_is_given_up_at_stop(self):
        for timeout in (0.0, None):
            with self.subTest(timeout=timeout), tempfile.TemporaryDirectory() as d:
                media = Media(outcomes=[FULL, True], auto=True, default=FULL)
                f = Feed(d, live=True, media=media)
                self.addCleanup(f.log.close)
                f.step(dict(tid=1))
                f.step(active=True)
                f.proc.stop(media_timeout_s=timeout)
                snap = media.requests[0]
                lines = finals(f.media_rows(), snap.request_id)
                s = f.proc.stats_all()
                self.assertEqual([(r["state"], r["reason"], r["refused"]) for r in lines],
                                 [("skipped", "refused", "full")])
                self.assertEqual((s["media_pending_retry"], s["media_unresolved"]), (0, 0))

    def test_a_channel_refused_full_again_is_asked_once_per_call(self):
        """Once a resubmission of a channel is refused FULL again, that channel's other retries wait
        for the next call (no request() each): oldest request first, and another channel's retries
        are still asked. When room comes, every pending retry is resubmitted in the order made."""
        with tempfile.TemporaryDirectory() as d:
            media = Media(default=FULL)
            f = Feed(d, live=True, media=media, channels=("c0", "c1"), clip=False)
            self.addCleanup(f.log.close)
            asked = []  # (channel, request id) of the request() calls of each step

            def step(*cands, **kw):
                n = len(media.requests)
                f.step(*cands, **kw)
                asked.append([(r.channel_id, r.request_id) for r in media.requests[n:]])

            f.step(*[dict(tid=k + 1, zone=f"z{k}") for k in range(6)], idx=0)  # 6 snapshots, all refused FULL
            c0 = [r.request_id for r in media.requests]
            step(*[dict(tid=k + 1, zone=f"z{k}") for k in range(2)], idx=1)  # 2 more on c1, refused FULL
            c1 = [r.request_id for r in media.requests[-2:]]
            self.assertEqual(f.proc.stats_all()["media_pending_retry"], 8)
            for _ in range(3):
                step(idx=1, active=False)
            media.outcomes = [True, True]  # room for two requests, then FULL again
            step(idx=1, active=False)
            media.default = True  # room for all
            step(idx=1, active=False)
            step(idx=1, active=False)
            s0, s1, s_all = f.proc.stats(0), f.proc.stats(1), f.proc.stats_all()
            rows = f.media_rows()
        # c0's oldest retry (refused FULL again: c0's other 5 are not asked), then c1's new requests
        self.assertEqual(asked[0], [("c0", c0[0]), ("c1", c1[0]), ("c1", c1[1])])
        for call in asked[1:4]:  # each channel's oldest retry once, refused FULL: the others are not asked
            self.assertEqual(call, [("c0", c0[0]), ("c1", c1[0])])
        self.assertEqual(asked[4], [("c0", c0[0]), ("c0", c0[1]), ("c0", c0[2]), ("c1", c1[0])])
        self.assertEqual(asked[5], [("c0", x) for x in c0[2:]] + [("c1", x) for x in c1])
        self.assertEqual(asked[6], [])
        self.assertEqual((s0["media_requested"], s0["media_retries"], s0["media_refused"]), (6, 1 + 3 + 3 + 4, 0))
        self.assertEqual((s1["media_requested"], s1["media_retries"], s1["media_refused"]), (2, 3 + 1 + 2, 0))
        self.assertEqual((s_all["media_pending_retry"], s_all["media_outstanding"]), (0, 8))
        self.assertEqual(rows, [])  # no refusal line: every request was accepted in the end

    def test_no_resubmission_once_stop_began(self):
        """A process() call whose resubmission is still in request() when stop() begins asks no
        further retry: stop() gives the rest up (K04 'or stop()'), one final line per request."""
        with tempfile.TemporaryDirectory() as d:
            entered, gate = threading.Event(), threading.Event()

            class Gated(Media):
                hold = False

                def request(self, req):
                    self.requests.append(req)
                    if self.hold and req.channel_id == "c0":
                        entered.set()
                        gate.wait(5.0)
                    return FULL

            media = Gated()
            f = Feed(d, live=True, media=media, channels=("c0", "c1"), clip=False)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1), idx=0)  # c0's snapshot: FULL, pending
            f.step(dict(tid=1), idx=1)  # c0's retry FULL again; c1's snapshot FULL, pending
            self.assertEqual(f.proc.stats_all()["media_pending_retry"], 2)
            media.hold = True
            t = threading.Thread(target=f.step, kwargs=dict(idx=1, active=False), daemon=True)
            t.start()
            self.assertTrue(entered.wait(2.0))  # c0's resubmission waits in request()
            n = len(media.requests)
            s = threading.Thread(target=f.proc.stop, kwargs=dict(media_timeout_s=5.0), daemon=True)
            s.start()
            deadline = time.monotonic() + 5.0
            while not f.proc._stopped and time.monotonic() < deadline:
                time.sleep(0.01)
            gate.set()
            t.join(5.0)
            s.join(5.0)
            self.assertFalse(t.is_alive() or s.is_alive())
            rows = f.media_rows()
            st = f.proc.stats_all()
        self.assertEqual(len(media.requests), n)  # c1's pending retry was not asked after stop() began
        self.assertEqual(sorted((r["ch"], r["state"], r["refused"]) for r in rows),
                         [("c0", "skipped", "full"), ("c1", "skipped", "full")])
        self.assertEqual((st["media_pending_retry"], st["media_unresolved"], st["after_stop"]), (0, 0, 0))

    def test_retry_window_is_the_live_ring_margin(self):
        text = (Path(processor_mod.__file__).parents[1] / "app.py").read_text()
        margin = float(re.search(r"^_MEDIA_MARGIN_LIVE_S = ([0-9.]+)", text, re.M).group(1))
        self.assertEqual(processor_mod._RETRY_WINDOW_S, margin)


class FullWorker(MediaWorker):
    """The in-process MediaWorker, answering a full queue with MediaRefusal.FULL (contract K04)."""

    def request(self, req):
        before = self.counters.refused_full
        ok = super().request(req)
        if not ok and self.counters.refused_full > before:
            return MediaRefusal.FULL
        return ok


class BurstTests(unittest.TestCase):
    def test_burst_beyond_the_queue_ends_with_every_snapshot_complete(self):
        """80 first alarms in one sample against the default 64-entry live queue (C055/C056)."""
        with tempfile.TemporaryDirectory() as d:
            worker = FullWorker(MediaConfig(min_free_mb=0.0, fsync=False), Path(d) / "media", live=True)
            self.addCleanup(worker.close, 5.0)
            ch = FakeChannel(worker, idx=0, channel_id="cam1", keep_s=10.0)
            ch.segment(IPPP)
            ch.feed(ring_packets(IPPP))
            worker.start()
            f = Feed(d, live=True, media=worker, clip=False)
            self.addCleanup(f.log.close)
            tb = float(demux(IPPP)[0].time_base)
            t0 = 4.0  # a keyframe of the clip; the evidence fields carry its PTS in the clip's time base
            f.step(*[dict(tid=k + 1, zone=f"z{k}", evidence=(t0, int(round(t0 / tb)), 0)) for k in range(80)],
                   t=t0, dt=0.02)
            self.assertGreater(worker.counters.refused_full, 0)
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                rows = f.media_rows()
                if len([r for r in rows if r["state"] in ("complete", "failed", "skipped")]) >= 80:
                    break
                f.step(active=True, dt=0.02)
                time.sleep(0.02)
            rows = f.media_rows()
            s = f.proc.stats(0)
        self.assertEqual(sorted({(r["media"], r["state"]) for r in rows}), [("snapshot", "complete")])
        self.assertEqual(len(rows), 80)
        self.assertGreater(s["media_retries"], 0)
        self.assertEqual((s["media_requested"], s["media_refused"]), (80, 0))
        self.assertTrue(all((r["start_t"], r["exact"]) == (t0, True) for r in rows), rows[:2])


if __name__ == "__main__":
    unittest.main()
