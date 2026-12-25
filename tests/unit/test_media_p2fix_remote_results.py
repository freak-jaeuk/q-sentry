"""P2R-16 (media side): the media proxy does not trust the ingest worker's results.

``RemoteMediaService`` checks every command result against its own pending request, one by one:

* A malformed result (a number out of range, NaN or Infinity, deep nesting, not an object) costs
  only its own request (FAILED 'unreadable result from the ingest worker'); the other results of
  the same poll come through, also during ``close()``.
* The result passed on is built from the request (request id, kind, channel, event, path); a
  result naming another channel, event, kind or path is FAILED. From the worker only the state,
  an int size >= 0, an empty or 64-hex sha256, finite times, a masked and capped error and a
  reduced detail (scalars only, masked, capped) are taken.
* At most one non-final result per command, and only a GENERATING of a clip, is passed on. Only
  the first non-final result of a clip command is looked at; every other one is dropped unparsed
  (round 2, R1-1: an excess progress line costs no parsing and no masking).

The worker side is a ``FakeLink`` whose producer holds every command; the test answers them.
No peer authentication is done (decision P2D-13): the control socket is private to the service user (0600).
"""

import json
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_remote import FakeLink, FakeMedia, collect, req
from qsentry.common.event_types import MediaKind, MediaResult, MediaState
from qsentry.media.remote import CLOSE_OP, MediaCommandBridge, RemoteMediaService

UNREADABLE = "unreadable result from the ingest worker"


def answer_bytes(r, state=MediaState.COMPLETE, **kw) -> bytes:
    """An honest worker's result for request ``r``."""
    if state is MediaState.COMPLETE:
        kw.setdefault("size_bytes", 10)
        kw.setdefault("sha256", "ab" * 32)
    return MediaResult(r.request_id, r.kind, r.channel_idx, r.event_id, state, r.rel_path, **kw).to_json()


def with_fields(r, **fields) -> bytes:
    """The honest answer to ``r`` with some JSON fields replaced (raw values, no checks)."""
    d = json.loads(answer_bytes(r))
    d.update(fields)
    return json.dumps(d).encode()


def raw_answer(r, field: str, raw: str) -> bytes:
    """The honest answer with one field's JSON text replaced verbatim (1e999, NaN, huge ints)."""
    d = json.loads(answer_bytes(r))
    d[field] = "@@RAW@@"
    return json.dumps(d).replace('"@@RAW@@"', raw).encode()


class HeldLink(FakeLink):
    """The worker takes every command and answers nothing by itself; the test answers. A close op is
    answered at once after ``on_close`` ran (the poison of the close case goes there)."""

    def __init__(self):
        super().__init__()
        self.on_close = None
        self.on_command = self._hold

    def _hold(self, cmd):
        if cmd.payload == CLOSE_OP:
            if self.on_close is not None:
                self.on_close()
            self._answer(cmd.remote_id, b"{}", True)


class ResultCheckTests(unittest.TestCase):
    def setUp(self):
        self.link = HeldLink()
        self.p = RemoteMediaService(self.link, {0: 3, 1: 3}.get, live=False)

    def send(self, *requests):
        for r in requests:
            self.assertTrue(self.p.request(r))

    def states(self, got):
        return [(r.request_id, r.state, r.error) for r in got]

    def test_poison_next_to_a_valid_result(self):
        """C029: before the fix poll_results raised (OverflowError, RecursionError) and every result of
        the poll was lost; NaN went through as a time."""
        r1, r2 = req(MediaKind.SNAPSHOT, n=1), req(MediaKind.SNAPSHOT, n=2)
        poisons = {
            "channel_idx 1e999": raw_answer(r1, "channel_idx", "1e999"),
            "channel_idx Infinity": raw_answer(r1, "channel_idx", "Infinity"),
            "size_bytes 1e999": raw_answer(r1, "size_bytes", "1e999"),
            "start_t 400 digits": raw_answer(r1, "start_t", "7" * 400),
            "start_t NaN": raw_answer(r1, "start_t", "NaN"),
            "end_t -Infinity": raw_answer(r1, "end_t", "-Infinity"),
            "nested 25000": with_fields(r1, detail="@@").replace(b'"@@"', b"[" * 25_000 + b"]" * 25_000),
            "not utf-8": b'{"request_id": "\xff\xfe"}',
            "array": b"[1, 2, 3]",
            "empty": b"",
        }
        for name, poison in poisons.items():
            with self.subTest(name):
                self.assertLessEqual(len(poison), 60_000)
                link = HeldLink()
                p = RemoteMediaService(link, {0: 3}.get, live=False)
                self.assertTrue(p.request(r1))
                self.assertTrue(p.request(r2))
                link._answer(1, poison, True)
                link._answer(2, answer_bytes(r2), True)
                got = p.poll_results()  # one poll takes both
                self.assertEqual(self.states(got), [(r1.request_id, MediaState.FAILED, UNREADABLE),
                                                    (r2.request_id, MediaState.COMPLETE, None)])
                self.assertEqual(p.pending(), 0)
                st = p.stats()
                self.assertEqual((st["results_rejected"], st["failed_unreadable"], st["results"]), (1, 1, 2))

    def test_poison_during_close_keeps_the_other_results(self):
        """C029 case C: a poison that arrives while close() waits must not make close() raise before
        the close answer, and the honest results stay available."""
        r1, r2 = req(MediaKind.CLIP, n=1), req(MediaKind.SNAPSHOT, n=2)
        self.send(r1, r2)
        self.link._answer(2, answer_bytes(r2), True)
        self.link.on_close = lambda: self.link._answer(1, raw_answer(r1, "channel_idx", "1e999"), True)
        self.p.close(timeout_s=5)
        got = self.p.poll_results()
        self.assertEqual(sorted(self.states(got)), [(r1.request_id, MediaState.FAILED, UNREADABLE),
                                                    (r2.request_id, MediaState.COMPLETE, None)])
        self.assertEqual((self.p.pending(), self.p.stats()["close_timeouts"], self.p.stats()["close_ops"]), (0, 0, 1))

    def test_forged_fields_are_failed(self):
        """C030: a worker answered its cam01 snapshot with a COMPLETE clip of cam00's incident at a path
        outside the media root; the proxy passed those fields on."""
        r = req(MediaKind.SNAPSHOT, n=1, channel_idx=1)
        forged = {
            "everything": answer_bytes(r, MediaState.COMPLETE)
            .replace(b'"kind":"snapshot"', b'"kind":"clip"').replace(b'"channel_idx":1', b'"channel_idx":0')
            .replace(b'"event_id":"ev1"', b'"event_id":"ev0"')
            .replace(r.rel_path.encode(), b"../../../../home/someone/.ssh/id_rsa"),
            "channel_idx": with_fields(r, channel_idx=0),
            "channel_idx as float": with_fields(r, channel_idx=1.0),
            "event_id": with_fields(r, event_id="another-incident"),
            "kind": with_fields(r, kind="clip"),
            "rel_path": with_fields(r, rel_path="../x"),
            "request_id": with_fields(r, request_id="ev2:snapshot"),
        }
        for name, payload in forged.items():
            with self.subTest(name):
                link = HeldLink()
                p = RemoteMediaService(link, {1: 3}.get, live=False)
                self.assertTrue(p.request(r))
                link._answer(1, payload, True)
                got = p.poll_results()
                self.assertEqual(len(got), 1)
                g = got[0]
                self.assertEqual((g.request_id, g.kind, g.channel_idx, g.event_id, g.rel_path),
                                 (r.request_id, r.kind, r.channel_idx, r.event_id, r.rel_path))
                self.assertEqual((g.state, g.error, g.sha256, g.size_bytes), (MediaState.FAILED, UNREADABLE, "", 0))

    def test_field_values_are_checked(self):
        r = req(MediaKind.SNAPSHOT, n=1)
        bad = {
            "size_bytes -1": {"size_bytes": -1}, "size_bytes text": {"size_bytes": "10"},
            "size_bytes bool": {"size_bytes": True}, "size_bytes 2**64": {"size_bytes": 2 ** 64},
            "size_bytes float": {"size_bytes": 1.5},
            "sha256 upper case": {"sha256": "AB" * 32}, "sha256 short": {"sha256": "ab"},
            "sha256 not hex": {"sha256": "zz" * 32}, "sha256 int": {"sha256": 5},
            "start_t text": {"start_t": "1.0"}, "end_t bool": {"end_t": True},
            "error int": {"error": 5}, "state unknown": {"state": "done"}, "state null": {"state": None},
            "detail list": {"detail": [1, 2]}, "detail text": {"detail": "x"},
        }
        for name, fields in bad.items():
            with self.subTest(name):
                link = HeldLink()
                p = RemoteMediaService(link, {0: 3}.get, live=False)
                self.assertTrue(p.request(r))
                link._answer(1, with_fields(r, **fields), True)
                self.assertEqual(self.states(p.poll_results()), [(r.request_id, MediaState.FAILED, UNREADABLE)])
        # Allowed: null size and sha256 (an older worker), integer times, an empty sha256.
        link = HeldLink()
        p = RemoteMediaService(link, {0: 3}.get, live=False)
        self.assertTrue(p.request(r))
        link._answer(1, with_fields(r, size_bytes=None, sha256=None, start_t=2, end_t=None, detail=None), True)
        (g,) = p.poll_results()
        self.assertEqual((g.state, g.size_bytes, g.sha256, g.start_t, g.end_t, g.detail),
                         (MediaState.COMPLETE, 0, "", 2.0, None, {}))
        self.assertIsInstance(g.start_t, float)

    def test_one_non_final_result_per_clip_command(self):
        """C031: 100 GENERATING for one clip used to come back as 100 results (each an events line)."""
        r = req(MediaKind.CLIP, n=1)
        self.send(r)
        gen = answer_bytes(r, MediaState.GENERATING, start_t=2.4)
        for _ in range(100):
            self.link._answer(1, gen, False)
        got = self.p.poll_results()
        self.assertEqual([g.state for g in got], [MediaState.GENERATING])
        self.link._answer(1, gen, False)  # later polls: still none
        self.link._answer(1, answer_bytes(r), True)
        got = self.p.poll_results()
        self.assertEqual([g.state for g in got], [MediaState.COMPLETE])
        st = self.p.stats()
        self.assertEqual((st["non_final_dropped"], st["results_rejected"], st["pending"]), (100, 0, 0))

    def test_non_final_results_of_a_snapshot_and_bad_ones_are_dropped(self):
        snap, clip, clip2 = req(MediaKind.SNAPSHOT, n=1), req(MediaKind.CLIP, n=2), req(MediaKind.CLIP, n=3)
        self.send(snap, clip, clip2)
        self.link._answer(1, answer_bytes(snap, MediaState.GENERATING), False)  # a snapshot never generates
        self.link._answer(2, b"garbage", False)  # unreadable progress line: dropped, no made-up GENERATING
        self.link._answer(2, answer_bytes(clip, MediaState.GENERATING, start_t=1.0), False)  # not looked at
        self.link._answer(3, answer_bytes(clip2, MediaState.COMPLETE), False)  # final state sent as non-final
        self.link._answer(1, answer_bytes(snap), True)
        self.link._answer(2, answer_bytes(clip), True)
        self.link._answer(3, answer_bytes(clip2), True)
        got = self.p.poll_results()
        self.assertEqual([(g.request_id, g.state) for g in got],
                         [(snap.request_id, MediaState.COMPLETE), (clip.request_id, MediaState.COMPLETE),
                          (clip2.request_id, MediaState.COMPLETE)])
        st = self.p.stats()
        self.assertEqual((st["non_final_dropped"], st["results_rejected"], st["failed_unreadable"]), (2, 2, 0))

    def test_error_and_detail_are_masked_and_capped(self):
        r = req(MediaKind.CLIP, n=1)
        self.send(r)
        secret = "open rtsp://admin:Secr3tPw@10.0.0.5/stream failed "
        detail = {"reason": secret + "y" * 5000, "shortfall_s": 1.5, "exact": True, "decode_errors": 2,
                  "partial_file_left": None, "refused": "full", "nested": {"a": 1}, "list": [1], "k" * 65: 1,
                  "big": 2 ** 70}
        detail.update({f"extra{i:02d}": i for i in range(80)})
        payload = with_fields(r, state="failed", error=secret + "x" * 5000, detail=detail)
        self.link._answer(1, payload, True)
        (g,) = self.p.poll_results()
        self.assertEqual(g.state, MediaState.FAILED)
        self.assertNotIn("Secr3tPw", g.error)
        self.assertTrue(g.error.startswith("open rtsp://***@10.0.0.5/stream failed "), g.error[:60])
        self.assertEqual(len(g.error), 1000)
        d = g.detail
        self.assertNotIn("Secr3tPw", d["reason"])
        self.assertEqual(len(d["reason"]), 1000)
        self.assertEqual({k: d[k] for k in ("shortfall_s", "exact", "decode_errors", "partial_file_left", "refused")},
                         {"shortfall_s": 1.5, "exact": True, "decode_errors": 2, "partial_file_left": None,
                          "refused": "full"})
        for dropped in ("nested", "list", "k" * 65, "big"):
            self.assertNotIn(dropped, d)
        self.assertEqual(len(d), 64)
        self.assertEqual(list(d)[:6], ["reason", "shortfall_s", "exact", "decode_errors", "partial_file_left",
                                       "refused"])  # the worker's order

    def test_honest_results_pass_unchanged(self):
        """Through the real bridge: the result equals what the media worker made, detail included."""
        link = FakeLink()
        media = FakeMedia()
        bridge = MediaCommandBridge(media)
        bridge.attach(link)
        link.on_command = bridge.on_command
        bridge.start()
        try:
            p = RemoteMediaService(link, {0: 3}.get, live=False)
            r = req(MediaKind.CLIP, n=4)
            made = []
            original = media._result

            def result(q, state):
                res = original(q, state)
                res = MediaResult(res.request_id, res.kind, res.channel_idx, res.event_id, res.state, res.rel_path,
                                  res.size_bytes, res.sha256, res.start_t, res.end_t, None,
                                  {"requested_start_t": -7.6, "shortfall_s": 0.5, "packets": 61, "exact": False})
                made.append(res)
                return res

            media._result = result
            self.assertTrue(p.request(r))
            got = collect(p, 2)
            self.assertEqual(got, made)
            self.assertEqual(p.stats()["results_rejected"], 0)
        finally:
            bridge.close()


if __name__ == "__main__":
    unittest.main()
