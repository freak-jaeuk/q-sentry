"""Shared declarations of the P2 fix round (contracts K01-K06, K08).

These pin the declarations every lane builds on: defaults that keep existing positional
construction working, JSON codecs that read payloads written before the new keys existed, the
falsy refusal reasons of ``MediaService.request`` and the declared members with safe defaults.
They must keep passing after every lane's merge.
"""

import dataclasses
import inspect
import json
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import (MEDIA_LINE_DETAIL_KEYS, REFUSED_KEY, RETRYABLE_REFUSALS, Candidate,
                                        MediaKind, MediaRefusal, MediaRequest, MediaResult, MediaState,
                                        NullMediaService, RuleOutput, RuleType, Trigger, refusal_of,
                                        result_refusal)


def _candidate(**kw) -> Candidate:
    # positional, in the order of the fields that existed before the fix round
    return Candidate("cam0", 0, 41, 4100, 8.2, "r1", RuleType.LOITERING, "front", Trigger.TRACK, "track:7", 1.0, 2,
                     "0123456789abcdef", **kw)


def _request(**kw) -> MediaRequest:
    return MediaRequest("e1:snapshot", MediaKind.SNAPSHOT, "cam0", 0, "e1", 8.2, 4100, "cam0/20260101/e1_snapshot.jpg",
                        **kw)


class CandidateEvidenceTests(unittest.TestCase):
    """K02: the evidence sample of a candidate (P2R-45)."""

    def test_defaults_mean_the_firing_sample(self):
        c = _candidate(track_ids=(7,), boxes=((1.0, 2.0, 3.0, 4.0),))
        self.assertIsNone(c.evidence_t_s)
        self.assertIsNone(c.evidence_pts)
        self.assertIsNone(c.evidence_seq)
        self.assertEqual((c.ev_t_s, c.ev_pts, c.ev_seq), (8.2, 4100, 41))

    def test_an_older_evidence_sample(self):
        c = _candidate(evidence_t_s=6.8, evidence_pts=3400, evidence_seq=34)
        self.assertEqual((c.ev_t_s, c.ev_pts, c.ev_seq), (6.8, 3400, 34))
        self.assertEqual((c.t_s, c.pts, c.seq), (8.2, 4100, 41))  # the firing sample is unchanged

    def test_evidence_time_is_the_switch(self):
        # An evidence time without a known PTS or sequence number: those are unknown (None), never the
        # firing sample's (they would name another picture).
        c = _candidate(evidence_t_s=6.8)
        self.assertEqual((c.ev_t_s, c.ev_pts, c.ev_seq), (6.8, None, None))

    def test_new_fields_come_last_with_defaults(self):
        names = [f.name for f in dataclasses.fields(Candidate)]
        self.assertEqual(names[-3:], ["evidence_t_s", "evidence_pts", "evidence_seq"])
        self.assertEqual(names.index("capture_source"), len(names) - 4)
        for f in dataclasses.fields(Candidate)[-3:]:
            self.assertIsNone(f.default)


class RuleOutputCaptureTests(unittest.TestCase):
    """K03: the capture time of the sample a RuleOutput is for (P2R-46)."""

    def test_defaults(self):
        out = RuleOutput("cam0", 0, 41, 8.2, 1_700_000_000.0, True)
        self.assertIsNone(out.t_capture_ns)
        self.assertIsNone(out.capture_source)
        self.assertFalse(out.paused)
        self.assertEqual(out.candidates, ())

    def test_filled(self):
        out = RuleOutput("cam0", 0, 41, 8.2, 1.0, False, t_capture_ns=123, capture_source="pts")
        self.assertEqual((out.t_capture_ns, out.capture_source), (123, "pts"))

    def test_new_fields_come_last(self):
        names = [f.name for f in dataclasses.fields(RuleOutput)]
        self.assertEqual(names[-2:], ["t_capture_ns", "capture_source"])


class MediaRequestSeqTests(unittest.TestCase):
    """K01: the sample sequence number of a media request (P2R-07)."""

    OLD = {"request_id": "e1:snapshot", "kind": "snapshot", "channel_id": "cam0", "channel_idx": 0,
           "event_id": "e1", "t_s": 8.2, "pts": 4100, "rel_path": "cam0/20260101/e1_snapshot.jpg",
           "boxes": [], "labels": [], "pre_s": 10.0, "post_s": 20.0}

    def test_default_is_unknown_and_the_payload_is_unchanged(self):
        req = _request()
        self.assertIsNone(req.seq)
        self.assertEqual(req.to_json(), json.dumps(self.OLD, separators=(",", ":")).encode())

    def test_round_trip(self):
        req = _request(boxes=((1.0, 2.0, 3.0, 4.0),), labels=("person",), seq=34)
        data = req.to_json()
        self.assertEqual(json.loads(data)["seq"], 34)
        self.assertEqual(MediaRequest.from_json(data), req)
        self.assertEqual(MediaRequest.from_json(data.decode()), req)

    def test_old_payloads_read_as_unknown(self):
        self.assertIsNone(MediaRequest.from_json(json.dumps(self.OLD)).seq)
        self.assertIsNone(MediaRequest.from_json(json.dumps({**self.OLD, "seq": None})).seq)
        self.assertEqual(MediaRequest.from_json(json.dumps({**self.OLD, "seq": 7})).seq, 7)

    def test_seq_comes_last(self):
        self.assertEqual(dataclasses.fields(MediaRequest)[-1].name, "seq")


class MediaRefusalTests(unittest.TestCase):
    """K04: why a media service refused, and the far-side refusal marker (P2R-21, P2R-22, P2R-35)."""

    def test_members_are_falsy_strings(self):
        for r in MediaRefusal:
            self.assertFalse(r)
            self.assertIsInstance(r.value, str)
        self.assertEqual({r.value for r in MediaRefusal},
                         {"off", "full", "closed", "unknown_channel", "transport", "invalid", "unspecified"})
        self.assertEqual(RETRYABLE_REFUSALS, frozenset({MediaRefusal.FULL}))

    def test_refusal_of(self):
        self.assertIsNone(refusal_of(True))
        self.assertIs(refusal_of(False), MediaRefusal.UNSPECIFIED)
        self.assertIs(refusal_of(None), MediaRefusal.UNSPECIFIED)
        self.assertIs(refusal_of(MediaRefusal.FULL), MediaRefusal.FULL)

    def test_null_service_refuses_as_off(self):
        out = NullMediaService().request(_request())
        self.assertFalse(out)
        self.assertIs(refusal_of(out), MediaRefusal.OFF)
        self.assertEqual(NullMediaService().poll_results(), [])

    def test_result_marker(self):
        def res(state, detail):
            return MediaResult("e1:clip", MediaKind.CLIP, 0, "e1", state, "cam0/x_clip.mp4", detail=detail)

        marked = res(MediaState.SKIPPED, {"reason": "refused by the media worker", REFUSED_KEY: "full"})
        self.assertIs(result_refusal(marked), MediaRefusal.FULL)
        again = MediaResult.from_json(marked.to_json())  # the marker survives the bridge's JSON
        self.assertIs(result_refusal(again), MediaRefusal.FULL)
        self.assertIsNone(result_refusal(res(MediaState.SKIPPED, {"reason": "too many overlapping clips"})))
        self.assertIsNone(result_refusal(res(MediaState.SKIPPED, {REFUSED_KEY: "no-such-reason"})))
        self.assertIsNone(result_refusal(res(MediaState.FAILED, {REFUSED_KEY: "full"})))
        self.assertIsNone(result_refusal(res(MediaState.COMPLETE, {})))

    def test_media_line_detail_keys(self):
        for key in ("reason", "requested_start_t", "requested_end_t", "shortfall_s", "exact", "frame_t",
                    "corrupt", "decode_errors", "partial_file_left"):
            self.assertIn(key, MEDIA_LINE_DETAIL_KEYS)
        for key in ("free_mb", "min_free_mb", REFUSED_KEY):
            self.assertNotIn(key, MEDIA_LINE_DETAIL_KEYS)


class DeclaredMembersTests(unittest.TestCase):
    """K01, K06, K08: members declared in other lanes' files with safe defaults."""

    def test_packet_ring_sample_generations(self):
        from qsentry.ingest.packet_ring import PacketRing

        ring = PacketRing(keep_s=10.0)
        self.assertIsNone(ring.mark_sample(0))
        self.assertIsNone(ring.mark_sample(1, ring.generation))
        self.assertIsNone(ring.generation_of(None))
        self.assertIsNone(ring.generation_of(10_000))  # never marked: unknown

    def test_remote_media_service_kind_switches(self):
        from qsentry.media.remote import RemoteMediaService

        p = RemoteMediaService(object(), lambda idx: None, live=True, snapshot=False, clip=True)
        self.assertEqual(p.stats()["refused_disabled"], 0)
        self.assertEqual((p.snapshot, p.clip), (False, True))
        q = RemoteMediaService(object(), lambda idx: None, live=False)
        self.assertEqual((q.snapshot, q.clip), (True, True))

    def test_channel_rules_pause_boundary_signature(self):
        from qsentry.rules.engine import ChannelRules

        for name in ("pause", "resume"):
            param = inspect.signature(getattr(ChannelRules, name)).parameters["at_wall_s"]
            self.assertIs(param.default, None)


if __name__ == "__main__":
    unittest.main()
