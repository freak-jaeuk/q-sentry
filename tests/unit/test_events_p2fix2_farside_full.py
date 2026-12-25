"""Fix round 2, G04 (P2R-21, review point A:A-2): live retries of far-side FULL refusals.

In the multi-process live layout ``RemoteMediaService.request()`` accepts a request (one shm
command) and the ingest worker's bridge answers a full media queue later, with a SKIPPED result
marked ``refused: full``. That refusal arrives after ``request()`` returned, so it never holds the
channel's other retries back (only a FULL returned by ``request()`` itself does, for the rest of
that call): every retry whose far-side FULL has arrived is resubmitted in the next ``process()``
call, of any channel, so while the far side keeps refusing at once each pending retry is
resubmitted once per call until its 5 s retry window ends. A resubmission is not repeated before
its own result has come back. These tests pin that behaviour (the integrated tree's).

Round 2 first throttled such a channel to one resubmission per call; that throttle gave up
retries that this behaviour completes (a far side that frees room for several requests between
two calls), so it was reverted. The throttle's own tests were removed with it."""

from __future__ import annotations

import tempfile
import unittest
from collections import deque

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_events_p2fix_b_support import Feed, Media
from qsentry.common.event_types import MediaKind, MediaRefusal, MediaState

REFUSED = {"reason": "refused by the media worker", "refused": "full"}


def far_full(m, req):
    """The bridge's answer to a request the media worker refused FULL."""
    return m.result(req, MediaState.SKIPPED, detail=REFUSED, size_bytes=0, sha256="", start_t=None, end_t=None)


class FarSide(Media):
    """Accepts every request; the far side answers each with a SKIPPED result marked refused 'full'
    after ``delay`` polls, while ``full`` is true, else COMPLETE (a snapshot)."""

    def __init__(self, delay=0):
        super().__init__()
        self.delay = delay
        self.full = True
        self._later = []  # [polls to wait, result]

    def request(self, req):
        self.requests.append(req)
        r = far_full(self, req) if self.full else self.result(req, MediaState.COMPLETE)
        if self.delay:
            self._later.append([self.delay, r])
        else:
            self.push(r)
        return True

    def poll_results(self):
        for item in self._later:
            item[0] -= 1
        due = [r for n, r in self._later if n <= 0]
        self._later = [item for item in self._later if item[0] > 0]
        self.push(*due)
        return super().poll_results()


class QueueFarSide(Media):
    """The far side holds at most ``cap`` requests and finishes one every ``period`` polls: a request
    that finds it full is answered FULL (marked SKIPPED) at the next poll; an accepted one gets no
    result until it leaves the queue (COMPLETE). ``fulls``: the FULL answers of each poll."""

    def __init__(self, cap, period):
        super().__init__()
        self.cap, self.period = cap, period
        self.queue, self.answers, self.polls, self.fulls = deque(), [], 0, []

    def request(self, req):
        self.requests.append(req)
        if len(self.queue) >= self.cap:
            self.answers.append(far_full(self, req))
        else:
            self.queue.append(req)
        return True

    def poll_results(self):
        self.polls += 1
        out, self.answers = self.answers, []
        self.fulls.append(len(out))
        if self.queue and self.polls % self.period == 0:
            out.append(self.result(self.queue.popleft(), MediaState.COMPLETE))
        return out


def burst(f, n):
    f.step(*[dict(tid=i + 1, zone=f"z{i}") for i in range(n)], dt=0.0)


def asked_per_call(f, m, calls, dt=0.0, idx=0):
    """The request ids each of ``calls`` samples of channel ``idx`` asked the media service."""
    asked = []
    for _ in range(calls):
        n0 = len(m.requests)
        f.step(idx=idx, active=False, dt=dt)
        asked.append([r.request_id for r in m.requests[n0:]])
    return asked


class FarSideFullRetryTests(unittest.TestCase):
    def feed(self, d, media, **kw):
        f = Feed(d, live=True, media=media, clip=False, **kw)
        self.addCleanup(f.log.close)
        return f

    def test_each_pending_far_side_retry_is_resubmitted_once_per_call_until_its_window_ends(self):
        # the far side stays full and refuses at once: every pending retry, in every call, oldest first
        with tempfile.TemporaryDirectory() as d:
            m = FarSide()
            f = self.feed(d, m)
            burst(f, 16)  # 16 first alarms at t = 0 on one channel
            made = [r.request_id for r in m.requests]
            asked = asked_per_call(f, m, 30, dt=0.2)  # samples at t = 0.0, 0.2, ..., 5.8
            rows = f.media_rows()
            s, s_all = f.proc.stats(0), f.proc.stats_all()
        self.assertEqual(len(made), 16)
        self.assertEqual(asked[:26], [made] * 26)  # up to t = 5.0: inside the 5 s window
        self.assertEqual(asked[26:], [[]] * 4)  # from t = 5.2: the window gave all 16 up
        self.assertEqual(sorted((r["request_id"], r["state"], r["refused"]) for r in rows),
                         sorted((rid, "skipped", "full") for rid in made))
        self.assertEqual((s["media_retries"], s["media_refused_by"]), (16 * 26, {"full": 16}))
        self.assertEqual(s_all["media_pending_retry"], 0)

    def test_a_far_side_that_stays_full_costs_one_request_per_pending_retry_and_call(self):
        # the review's case: 128 first alarms on one channel, the far side stays full, 20 calls
        with tempfile.TemporaryDirectory() as d:
            m = FarSide()
            f = self.feed(d, m)
            burst(f, 128)
            made = [r.request_id for r in m.requests]
            for _ in range(20):
                f.proc.process(f.out(active=False, dt=0.0), f.ctx())
            s_all = f.proc.stats_all()
        self.assertEqual(len(made), 128)
        self.assertEqual([r.request_id for r in m.requests[128:]], made * 20)  # 2560 request() calls
        # all 128 resubmitted in the last call, waiting for the far side's answer
        self.assertEqual((s_all["media_pending_retry"], s_all["media_outstanding"]), (0, 128))

    def test_a_slow_far_side_retry_is_resubmitted_in_the_call_its_refusal_arrives(self):
        # the refusals come back three polls later: no resubmission while one is still unanswered
        with tempfile.TemporaryDirectory() as d:
            m = FarSide(delay=3)
            f = self.feed(d, m)
            burst(f, 64)
            made = [r.request_id for r in m.requests]
            asked = asked_per_call(f, m, 30)
        self.assertEqual(asked, [[], [], made] * 10)

    def test_the_retries_of_every_channel_are_resubmitted_in_any_channels_call(self):
        with tempfile.TemporaryDirectory() as d:
            m = FarSide()
            f = self.feed(d, m, channels=("c0", "c1"))
            f.step(*[dict(tid=i + 1, zone=f"z{i}") for i in range(4)], idx=0, dt=0.0)
            c0 = [("c0", r.request_id) for r in m.requests]
            n1 = len(m.requests)
            f.step(*[dict(tid=i + 1, zone=f"z{i}") for i in range(3)], idx=1, dt=0.0)
            second = [(r.channel_id, r.request_id) for r in m.requests[n1:]]
            c1 = second[-3:]
            n0 = len(m.requests)
            for _ in range(5):
                f.step(idx=0, active=False, dt=0.0)  # samples of c0 only
            asked = [(r.channel_id, r.request_id) for r in m.requests[n0:]]
        self.assertEqual([c for c, _ in c1], ["c1"] * 3)
        self.assertEqual(second, c0 + c1)  # c1's sample resubmits c0's retries, then makes its own
        self.assertEqual(asked, (c0 + c1) * 5)  # in the order made

    def test_far_side_full_retries_complete_once_the_far_side_has_room(self):
        with tempfile.TemporaryDirectory() as d:
            m = FarSide()
            f = self.feed(d, m)
            burst(f, 8)
            for _ in range(3):
                f.step(active=False, dt=0.0)
            m.full = False  # the queue drained: the next resubmissions are accepted (COMPLETE)
            for _ in range(3):
                f.step(active=False, dt=0.0)
            rows = f.media_rows()
            s, s_all = f.proc.stats(0), f.proc.stats_all()
        self.assertEqual(sorted(r["state"] for r in rows), ["complete"] * 8)
        self.assertEqual((s_all["media_pending_retry"], s["media_refused"]), (0, 0))
        # 8 first requests, then all 8 in each of 3 calls (refused), then all 8 once more (accepted)
        self.assertEqual((s["media_requested"], s["media_retries"]), (8, 3 * 8 + 8))
        self.assertEqual(len(m.requests), 8 + 3 * 8 + 8)

    def test_a_queue_that_frees_room_gets_every_retry_inside_the_window(self):
        # an accepted retry stays unanswered until the far side made it; each call resubmits exactly
        # the retries whose far-side FULL arrived in its poll, so each reaches the far side when it
        # has room again
        for cap, period, n, dt, total in ((16, 1, 40, 0.2, 340), (8, 4, 30, 0.05, 1020)):
            with self.subTest(cap=cap, period=period, burst=n), tempfile.TemporaryDirectory() as d:
                m = QueueFarSide(cap, period)
                f = self.feed(d, m)
                burst(f, n)
                m.fulls.clear()  # the burst's own poll came before its requests
                asked = asked_per_call(f, m, int(round(8.0 / dt)), dt=dt)  # 8 s on the incident clock
                counts = [len(a) for a in asked]
                fulls = m.fulls[:len(counts)]
                f.proc.stop(media_timeout_s=0.0)
                rows = f.media_rows()
                s = f.proc.stats(0)
                self.assertEqual(sorted(r["state"] for r in rows), ["complete"] * n)
                self.assertEqual(s["media_refused"], 0)
                self.assertEqual(counts, fulls)
                self.assertEqual(len(m.requests), total)  # request() calls: n first + resubmissions

    def test_retries_are_still_given_up_after_the_window(self):
        with tempfile.TemporaryDirectory() as d:
            m = FarSide()
            f = self.feed(d, m)
            burst(f, 4)
            for _ in range(30):  # 6 s on the incident clock: past the 5 s window
                f.step(active=False)
            rows = f.media_rows()
            s = f.proc.stats(0)
        self.assertEqual(sorted((r["state"], r["refused"]) for r in rows), [("skipped", "full")] * 4)
        self.assertEqual((s["media_refused"], s["media_refused_by"]), (4, {"full": 4}))
        self.assertEqual(f.proc.stats_all()["media_pending_retry"], 0)

    def test_a_synchronous_full_of_a_resubmission_defers_the_channels_other_retries(self):
        # the proxy itself refuses the resubmissions FULL (the transport is full): one per call, the oldest
        class Mixed(FarSide):
            def request(self, req):
                if len(self.requests) >= 4:
                    self.requests.append(req)
                    return MediaRefusal.FULL
                return super().request(req)

        with tempfile.TemporaryDirectory() as d:
            m = Mixed()
            f = self.feed(d, m)
            burst(f, 4)  # 4 far-side FULL refusals
            oldest = m.requests[0].request_id
            asked = asked_per_call(f, m, 4)
            pending = f.proc.stats_all()["media_pending_retry"]
        self.assertEqual(asked, [[oldest]] * 4)
        self.assertEqual(pending, 4)
        self.assertTrue(all(r.kind is MediaKind.SNAPSHOT for r in m.requests))

    def test_a_synchronous_refusal_other_than_full_ends_each_retry(self):
        # the ingest worker is lost after the far side refused FULL: request() answers TRANSPORT at
        # once, a final refusal that does not hold the channel's other retries back
        class Lost(FarSide):
            lost = False

            def request(self, req):
                if self.lost:
                    self.requests.append(req)
                    return MediaRefusal.TRANSPORT
                return super().request(req)

        with tempfile.TemporaryDirectory() as d:
            m = Lost()
            f = self.feed(d, m)
            burst(f, 6)  # 6 far-side FULL refusals
            f.step(active=False, dt=0.0)  # all 6 resubmitted (far-side FULL again)
            m.lost = True
            counts = [len(a) for a in asked_per_call(f, m, 4)]
            rows = f.media_rows()
            s = f.proc.stats(0)
        self.assertEqual(counts, [6, 0, 0, 0])
        self.assertEqual(sorted((r["state"], r["refused"]) for r in rows), [("skipped", "transport")] * 6)
        self.assertEqual((s["media_refused_by"], f.proc.stats_all()["media_pending_retry"]), ({"transport": 6}, 0))


if __name__ == "__main__":
    unittest.main()
