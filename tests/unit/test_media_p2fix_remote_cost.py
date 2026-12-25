"""P2R-16, round 2 (review R1-1): the proxy's checks of a worker's results have a bounded cost.

``mask_text`` (common/masking.py) cost O(n^2) on a long run of letters then (it is linear now), and
one result of an ingest worker may carry 60 kB of text. Round 1 masked every worker string in full
before cutting it to 1000 characters, and it parsed and masked non-final results that it then
dropped, all under the proxy lock on the emit thread: one 58 kB error string took about 3 s, five
58 kB progress lines about 15 s, and ``stats()`` waited behind them. Now:

* a long string is cut before it is masked, and the cut is moved so that it never leaves a
  credential half unmasked (a URL whose user information runs across the cut, a registered secret
  cut in two); an honest worker's text, masked already, comes out as its first 1000 characters;
* only the first non-final result of a clip command is parsed; every other one is dropped unparsed;
* at most 2048 characters of detail strings are masked per result (later string entries are
  dropped), and an unknown state is rejected without quoting it.

The time bounds are 0.1 s: about 30 times the cost measured on two hyperthreads, and far below the
cost before the fix. The worker side is a ``HeldLink`` whose producer holds every command.
"""

import json
import threading
import time
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_p2fix_remote_results import HeldLink, answer_bytes, with_fields
from tests.unit.test_media_remote import req
from qsentry.common.event_types import MediaKind, MediaState
from qsentry.common.masking import register_secret
from qsentry.media.remote import RemoteMediaService

BOUND_S = 0.1
PAD = "x" * 58_000  # one run of letters: the old mask_text's worst case; a result stays under 60,000 bytes
UNREADABLE = "unreadable result from the ingest worker"
SECRET = "Mb2CutSecret-7d1f"  # registered for this process only; no other test uses it


class StatsWatcher:
    """The status thread: calls ``stats()`` while the emit thread polls and records the longest call."""

    def __init__(self, proxy):
        self.proxy = proxy
        self.worst = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            t0 = time.perf_counter()
            self.proxy.stats()
            self.worst = max(self.worst, time.perf_counter() - t0)
            time.sleep(0.001)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


class CostTests(unittest.TestCase):
    def setUp(self):
        self.link = HeldLink()
        self.p = RemoteMediaService(self.link, {0: 3}.get, live=False)

    def timed_poll(self):
        with StatsWatcher(self.p) as watcher:
            t0 = time.perf_counter()
            got = self.p.poll_results()
            took = time.perf_counter() - t0
        self.assertLess(took, BOUND_S, f"poll_results took {took:.3f} s")
        self.assertLess(watcher.worst, BOUND_S, f"stats() waited {watcher.worst:.3f} s")
        return got

    def test_long_error_string(self):
        r = req(MediaKind.SNAPSHOT, n=1)
        self.assertTrue(self.p.request(r))
        text = "open rtsp://***@10.0.0.5/stream failed: " + PAD
        payload = with_fields(r, state="failed", error=text)
        self.assertLessEqual(len(payload), 60_000)
        self.link._answer(1, payload, True)
        (g,) = self.timed_poll()
        self.assertEqual((g.state, g.error), (MediaState.FAILED, text[:1000]))

    def test_progress_lines_beyond_the_first_are_not_parsed(self):
        clip = req(MediaKind.CLIP, n=1)
        self.assertTrue(self.p.request(clip))
        gen = answer_bytes(clip, MediaState.GENERATING, start_t=2.0, detail={"pad": PAD})
        for _ in range(5):
            self.link._answer(1, gen, False)
        got = self.timed_poll()
        self.assertEqual([(g.state, len(g.detail["pad"])) for g in got], [(MediaState.GENERATING, 1000)])
        self.assertEqual(self.p.stats()["non_final_dropped"], 4)

    def test_bad_progress_lines_are_not_parsed_either(self):
        """The first non-final result is rejected (a final state sent as non-final); the next four are
        dropped unparsed, so none of their 58 kB strings is masked."""
        clip = req(MediaKind.CLIP, n=1)
        self.assertTrue(self.p.request(clip))
        bad = answer_bytes(clip, MediaState.COMPLETE, detail={"pad": PAD})
        for _ in range(5):
            self.link._answer(1, bad, False)
        self.assertEqual(self.timed_poll(), [])
        st = self.p.stats()
        self.assertEqual((st["results_rejected"], st["non_final_dropped"], st["pending"]), (1, 4, 1))

    def test_long_unknown_state(self):
        r = req(MediaKind.SNAPSHOT, n=1)
        self.assertTrue(self.p.request(r))
        self.link._answer(1, with_fields(r, state=PAD), True)
        (g,) = self.timed_poll()
        self.assertEqual((g.state, g.error), (MediaState.FAILED, UNREADABLE))

    def test_detail_strings_are_masked_up_to_a_budget(self):
        r = req(MediaKind.SNAPSHOT, n=1)
        self.assertTrue(self.p.request(r))
        detail = {"frame_t": 1.5}
        detail.update({f"s{i:02d}": "x" * 1400 for i in range(40)})
        detail.update(reason="short", exact=True)
        payload = answer_bytes(r, detail=detail)
        self.assertLessEqual(len(payload), 60_000)
        self.link._answer(1, payload, True)
        (g,) = self.timed_poll()
        strings = {k: len(v) for k, v in g.detail.items() if isinstance(v, str)}
        # s00 costs 1256 of the 2048 characters; s01..s39 (1256 each) do not fit, "short" does
        self.assertEqual(strings, {"s00": 1000, "reason": 5})
        self.assertEqual((g.state, g.detail["frame_t"], g.detail["exact"]), (MediaState.COMPLETE, 1.5, True))


class CutTests(unittest.TestCase):
    """A long text is cut before it is masked; the cut must never leave a credential half unmasked.
    Each text (under 30,000 characters) goes through the proxy as the error and as ``detail.reason``
    of one final result."""

    @classmethod
    def setUpClass(cls):
        register_secret(SECRET)

    def through_proxy(self, text):
        link = HeldLink()
        p = RemoteMediaService(link, {0: 3}.get, live=False)
        r = req(MediaKind.SNAPSHOT, n=1)
        self.assertTrue(p.request(r))
        payload = with_fields(r, state="failed", error=text, detail={"reason": text})
        self.assertLessEqual(len(payload), 60_000)
        link._answer(1, payload, True)
        (g,) = p.poll_results()
        self.assertEqual(g.error, g.detail["reason"])
        self.assertLessEqual(len(g.error), 1000)
        return g.error

    def test_user_information_that_runs_across_the_cut(self):
        """The URL starts at character 900 and its 400-character password runs past character 1256,
        where a plain cut would fall: the cut text has no '@', so masking would not see the URL."""
        text = "ab " * 300 + "rtsp://admin:" + "P" * 400 + "@cam/stream " + "ab " * 9000
        out = self.through_proxy(text)
        self.assertNotIn("admin", out)
        self.assertNotIn("PPPP", out)
        self.assertTrue(out.startswith(text[:900]), out[:40])  # nothing before the URL is lost or changed

    def test_registered_secret_cut_in_two_after_the_text_shrank(self):
        """A masked URL with a long user information shrinks the text by 597 characters, so what lay
        just before the cut (11 characters of the secret) is inside the first 1000 characters of the
        masked text."""
        text = "rtsp://" + "u" * 600 + "@h/ " + "z " * 317 + SECRET + " end " + "ab " * 9000
        self.assertLess(text.index(SECRET), 1256)
        self.assertGreater(text.index(SECRET) + len(SECRET), 1256)
        out = self.through_proxy(text)
        self.assertNotIn("Mb2", out)
        self.assertNotIn("uuuu", out)
        self.assertTrue(out.startswith("rtsp://***@h/ z z "), out[:40])

    def test_password_value_across_the_cut(self):
        text = "ab " * 410 + "password=" + "Q" * 300 + " " + "ab " * 9000
        out = self.through_proxy(text)
        self.assertNotIn("QQQ", out)

    def test_unmasked_credentials_everywhere(self):
        """A worker that did not mask: every URL keeps its credentials hidden, wherever the cut falls."""
        text = "rtsp://admin:pw9@cam/s " * 1200
        out = self.through_proxy(text)
        self.assertNotIn("admin", out)
        self.assertNotIn("pw9", out)
        self.assertIn("rtsp://***@cam/s ", out)

    def test_honest_text_keeps_its_first_1000_characters(self):
        """An honest worker's text is masked already: the result is its first 1000 characters, as a
        plain cut of the fully masked text gives."""
        for text in ("open rtsp://***@10.0.0.5/stream failed: " + "ab " * 9000,
                     "clip writer failed: OSError: [Errno 28] No space left on device: '/media/x' " * 350,
                     "rtsp://***@cam/s " * 1600):
            with self.subTest(text[:30]):
                self.assertEqual(self.through_proxy(text), text[:1000])


if __name__ == "__main__":
    unittest.main()
