"""P2R-12 (events side, contract K12) and the stop rules of K10: the incident layer never calls the
media service or the event log while it holds the lock that ``stats()``/``stats_all()`` (the
status thread) take. Lines made under the lock are handed to the event log after it is released,
in call order; media requests are submitted after the lock is released. A ``stop()`` that meets a
``process()`` blocked in ``request()`` ends every request with exactly one final line and writes
nothing after its flush."""

import tempfile
import threading
import time
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_events_p2fix_b_support import STOP_ERROR, Feed, Media, RecordingLog, finals
from qsentry.common.event_types import MediaKind, MediaRefusal

FAST_S = 0.2  # K12 asks for 50 ms; the margin keeps a busy shared host from failing the test (the defect is 2 s)


class BlockingMedia(Media):
    """``request()`` of the kinds in ``block`` waits until released (or ``hold_s``), then answers ``answer``;
    ``close()`` releases it and later calls return CLOSED (a MediaWorker closed by the app)."""

    def __init__(self, block=(MediaKind.SNAPSHOT,), hold_s=2.0, answer=True, **kw):
        super().__init__(**kw)
        self.block = set(block)
        self.hold_s = hold_s
        self.answer_value = answer
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = False

    def request(self, req):
        self.requests.append(req)
        if self.closed:
            return MediaRefusal.CLOSED
        if req.kind in self.block:
            self.entered.set()
            self.release.wait(self.hold_s)
            if self.closed:
                return MediaRefusal.CLOSED
        return self.answer_value

    def close(self):
        self.closed = True
        self.release.set()


class BlockingLog(RecordingLog):
    """event() of an alarm line waits (video-clock back-pressure of a stalled writer, K11)."""

    def __init__(self, *a, hold_s=2.0, **kw):
        super().__init__(*a, **kw)
        self.hold_s = hold_s
        self.entered = threading.Event()
        self.release = threading.Event()

    def event(self, rec):
        if rec.get("kind") == "alarm":
            self.entered.set()
            self.release.wait(self.hold_s)
        super().event(rec)


class LockTests(unittest.TestCase):
    def _timed_stats_while(self, feed, entered):
        t = threading.Thread(target=feed.step, args=(dict(tid=1),), daemon=True)
        t.start()
        self.assertTrue(entered.wait(5.0))
        t0 = time.monotonic()
        stats = feed.proc.stats_all()
        stats0 = feed.proc.stats(0)
        took = time.monotonic() - t0
        return t, took, stats, stats0

    def test_stats_all_does_not_wait_for_a_blocked_media_request(self):
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                media = BlockingMedia(hold_s=2.0)
                f = Feed(d, live=live, media=media)
                self.addCleanup(f.log.close)
                t, took, stats, _ = self._timed_stats_while(f, media.entered)
                media.release.set()
                t.join(5.0)
                self.assertLess(took, FAST_S, "stats_all() waited behind media.request()")
                self.assertEqual(stats["totals"]["alarms"], 1)  # the alarm was recorded before the request
                self.assertEqual(stats["media_outstanding"], 2)  # both requests registered, one being submitted

    def test_stats_all_does_not_wait_for_a_blocked_event_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = BlockingLog(d, False, flush_interval_s=3600.0, hold_s=2.0)
            f = Feed(d, live=False, media=Media(), log=log)
            self.addCleanup(f.log.close)
            t, took, _, _ = self._timed_stats_while(f, log.entered)
            log.release.set()
            t.join(5.0)
        self.assertLess(took, FAST_S, "stats_all() waited behind EventLog.event()")

    def test_no_event_log_or_media_call_under_the_processor_lock(self):
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                held = []

                class Checking(Media):
                    def request(self, req):
                        held.append(f.proc._lock.locked())
                        return super().request(req)

                log = RecordingLog(d, live, flush_interval_s=3600.0)
                f = Feed(d, live=live, media=Checking(outcomes=[True, MediaRefusal.OFF], auto=True), log=log)
                self.addCleanup(f.log.close)
                f.step(dict(tid=1))
                for _ in range(5):
                    f.step(active=False)
                f.step(dict(tid=1, zone="z2"))
                f.proc.stop()
                self.assertEqual(held, [False, False, False, False])
                under = [c for c in log.calls if c[2]]
                self.assertEqual(under, [], "EventLog called while the processor lock was held")
                kinds = [c[1] for c in log.calls if c[0] == "event"]
                self.assertIn("alarm", kinds)
                self.assertIn("media", kinds)

    def test_refusal_line_follows_its_alarm_line_in_live_mode(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media(outcomes=[True, MediaRefusal.OFF, True, MediaRefusal.OFF])
            f = Feed(d, live=True, media=media, channels=("c0", "c1"))
            self.addCleanup(f.log.close)
            f.step(dict(tid=1), idx=0)
            f.step(dict(tid=1), idx=1)
            rows = f.rows()
        for ch in ("c0", "c1"):
            mine = [(r["kind"], r.get("media"), r.get("state")) for r in rows if r["ch"] == ch]
            self.assertEqual(mine, [("alarm", None, None), ("media", "clip", "skipped")])
        self.assertEqual([r["ch"] for r in rows], ["c0", "c0", "c1", "c1"])


class NeverRaisesTests(unittest.TestCase):
    def test_a_media_answer_whose_truth_value_raises_is_an_unspecified_refusal(self):
        """process() never raises (InferEngine._run_rules relies on it), also when the answer of a
        buggy media service cannot be read: the request is refused (unspecified), media_errors
        counts it and nothing stays 'submitting' (review R1-2)."""

        class Ambiguous:
            def __bool__(self):
                raise ValueError("ambiguous truth value rtsp://u:pw@h/x")

        class Odd(Media):
            def request(self, req):
                self.requests.append(req)
                return Ambiguous()

        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                f = Feed(d, live=live, media=Odd())
                self.addCleanup(f.log.close)
                with self.assertLogs("qsentry.events.processor", level="ERROR") as logs:
                    f.step(dict(tid=1))  # must not raise
                f.step(active=True)
                f.proc.stop()
                rows = f.rows()
                s, s_all = f.proc.stats(0), f.proc.stats_all()
                self.assertEqual([r["kind"] for r in rows], ["alarm", "media", "media", "end"] if live
                                 else ["alarm", "end", "media", "media"])
                self.assertEqual([(r["media"], r["state"], r["reason"], r["refused"]) for r in rows
                                  if r["kind"] == "media"],
                                 [("snapshot", "skipped", "refused", "unspecified"),
                                  ("clip", "skipped", "refused", "unspecified")])
                self.assertEqual((s["media_refused"], s["media_refused_by"]), (2, {"unspecified": 2}))
                self.assertEqual(f.proc.media_errors, 2)
                self.assertEqual((s_all["media_outstanding"], s_all["media_unresolved"], f.proc._post_lock), (0, 0, 0))
                self.assertNotIn("pw", "".join(logs.output))


class StopDuringRequestTests(unittest.TestCase):
    def test_stop_while_request_is_blocked_until_the_media_service_closes(self):
        """The app closes the media service before events.stop(): a request() waiting for room
        returns CLOSED and stop() then writes exactly one final line per request."""
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                media = BlockingMedia(hold_s=30.0)
                log = RecordingLog(d, live, flush_interval_s=3600.0)
                f = Feed(d, live=live, media=media, log=log)
                self.addCleanup(f.log.close)
                t = threading.Thread(target=f.step, args=(dict(tid=1),), daemon=True)
                t.start()
                self.assertTrue(media.entered.wait(5.0))
                threading.Timer(0.3, media.close).start()
                t0 = time.monotonic()
                f.proc.stop(media_timeout_s=10.0)
                took = time.monotonic() - t0
                t.join(5.0)
                self.assertFalse(t.is_alive())
                rows = f.rows()
                eid = f.rows("alarm")[0]["event_id"]
                for kind in ("snapshot", "clip"):
                    lines = finals(rows, f"{eid}:{kind}")
                    self.assertEqual(len(lines), 1, (kind, lines))
                    self.assertEqual((lines[0]["state"], lines[0]["reason"], lines[0]["refused"]),
                                     ("skipped", "refused", "closed"))
                self.assertEqual(log.after_flush, [])
                self.assertLess(took, 5.0)
                self.assertEqual(f.proc.stats_all()["media_unresolved"], 0)

    def test_stop_gives_up_on_a_request_blocked_past_its_timeout(self):
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                media = BlockingMedia(hold_s=2.5)  # then accepted, but no result ever comes
                log = RecordingLog(d, live, flush_interval_s=3600.0)
                f = Feed(d, live=live, media=media, log=log)
                self.addCleanup(f.log.close)
                t = threading.Thread(target=f.step, args=(dict(tid=1),), daemon=True)
                t.start()
                self.assertTrue(media.entered.wait(5.0))
                t0 = time.monotonic()
                with self.assertLogs("qsentry.events.processor", level="WARNING"):
                    f.proc.stop(media_timeout_s=0.3)
                took = time.monotonic() - t0
                t.join(10.0)
                self.assertFalse(t.is_alive())
                rows = f.rows()
                eid = f.rows("alarm")[0]["event_id"]
                for kind in ("snapshot", "clip"):
                    lines = finals(rows, f"{eid}:{kind}")
                    self.assertEqual(len(lines), 1, (kind, lines))
                    self.assertEqual((lines[0]["state"], lines[0]["error"]), ("failed", STOP_ERROR))
                self.assertLess(took, 2.0, "stop() waited for the blocked request()")
                self.assertEqual(log.after_flush, [])
                s = f.proc.stats_all()
                self.assertEqual(s["media_unresolved"], 2)
                # the late outcome of the snapshot; the clip was never submitted after stop's lines
                self.assertEqual(s["after_stop"], 2)
                self.assertEqual([r.kind for r in media.requests], [MediaKind.SNAPSHOT])

    def test_process_after_stop_writes_and_submits_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media(auto=True)
            log = RecordingLog(d, True, flush_interval_s=3600.0)
            f = Feed(d, live=True, media=media, log=log)
            self.addCleanup(f.log.close)
            f.proc.stop()
            f.step(dict(tid=1))
            self.assertEqual(log.after_flush, [])
            self.assertEqual(media.requests, [])
            self.assertEqual(f.proc.after_stop, 1)
            self.assertEqual(f.rows(), [])


class GateLog(RecordingLog):
    """event() of an 'end' line waits until ``gate`` is set (a writer that applies back-pressure)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.gate = threading.Event()
        self.blocked = threading.Event()

    def event(self, rec):
        if rec.get("kind") == "end" and not self.gate.is_set():
            self.blocked.set()
            self.gate.wait(10.0)
        super().event(rec)


class StopWaitsForAHandOverTests(unittest.TestCase):
    """Fix round 2, G10 (review point D1:D1-2, K12/K10): a process() call still inside its hand-over
    (writing an 'end' line into a blocked event log) when stop() runs, with stop() itself holding no
    line: stop's last hand-over waits for it before the flush, so no line comes after the flush."""

    def test_no_line_after_the_flush(self):
        with tempfile.TemporaryDirectory() as d:
            log = GateLog(d, True, flush_interval_s=3600.0)
            f = Feed(d, live=True, media=Media(auto=True), log=log, clip=False, release_s=0.0, merge_window_s=0.0)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1), t=10.0)  # the alarm, handed over at once
            a = threading.Thread(target=lambda: f.step(active=False), daemon=True)  # ends it: 'end' blocks
            a.start()
            self.assertTrue(log.blocked.wait(5.0))
            release = threading.Timer(1.0, log.gate.set)
            release.start()
            try:
                t0 = time.monotonic()
                f.proc.stop(media_timeout_s=0.2)
                took = time.monotonic() - t0
            finally:
                log.gate.set()
                release.join(5.0)
                a.join(5.0)
            self.assertFalse(a.is_alive())
            self.assertEqual(log.after_flush, [])  # without the wait: ['end'] (written after the flush)
            self.assertGreater(took, 0.5)  # it waited for the blocked hand-over (released at 1 s)
            self.assertEqual([r["kind"] for r in f.rows()], ["alarm", "media", "end"])


if __name__ == "__main__":
    unittest.main()
