"""events.jsonl media lines (contract K05): P2R-35 (detail keys, refusal lines and counters),
P2R-16 (events side: a line is built from the request entry, never from the worker's fields; at
most one GENERATING line per request; results for unknown requests are not written; the live
forgotten map) and P2R-32 (one FAILED line per request still without a final result at stop)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_events_p2fix_b_support import STOP_ERROR, Feed, Media, finals
from qsentry.common.event_types import (MEDIA_LINE_DETAIL_KEYS, MediaKind, MediaRefusal, MediaResult,
                                        MediaState)

CORE = ["kind", "event_id", "ch", "media", "state", "path", "sha256", "start_t", "end_t", "request_id",
        "size_bytes", "error"]


def _without_ids(rows):
    """Rows with the incident's and candidates' ids replaced by placeholders (they are UUIDv7 in live mode)."""
    ids = {r["event_id"]: f"<event{i}>" for i, r in enumerate(x for x in rows if x["kind"] == "alarm")}
    out = []
    for r in rows:
        clean = {}
        for k, v in r.items():
            if k in ("candidate_id", "fired_at"):
                continue
            if isinstance(v, str):
                for eid, name in ids.items():
                    v = v.replace(eid, name)
            clean[k] = v
        out.append(clean)
    return out


class Stuck(Media):
    """Accepts every request; a clip reports GENERATING once, then nothing more comes (a media
    thread hung in a write on a stalled media volume, C047)."""

    def request(self, req):
        ok = super().request(req)
        if ok and req.kind is MediaKind.CLIP:
            self.push(self.result(req, MediaState.GENERATING, start_t=req.t_s - req.pre_s, end_t=None))
        return ok


class StopLineTests(unittest.TestCase):
    def test_b16_unresolved_lines(self):
        """One final line per request at stop, live and video, with the exact K05 shape."""
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                f = Feed(d, live=live, media=Stuck(), merge_window_s=0.0, release_s=0.0)
                self.addCleanup(f.log.close)
                f.step(dict(tid=1))
                f.step(active=True)
                with self.assertLogs("qsentry.events.processor", level="WARNING"):
                    f.proc.stop(media_timeout_s=0.0)
                rows = f.rows()
                eid = f.rows("alarm")[0]["event_id"]
                for kind in ("snapshot", "clip"):
                    rid = f"{eid}:{kind}"
                    lines = finals(rows, rid)
                    self.assertEqual(len(lines), 1, (kind, lines))
                    self.assertEqual(list(lines[0]), CORE + ["reason"])
                    self.assertEqual(lines[0], {
                        "kind": "media", "event_id": eid, "ch": "cam1", "media": kind, "state": "failed", "path": None,
                        "sha256": None, "start_t": None, "end_t": None, "request_id": rid, "size_bytes": 0,
                        "error": STOP_ERROR, "reason": STOP_ERROR})
                media = [(r["media"], r["state"]) for r in rows if r["kind"] == "media"]
                self.assertEqual(media, [("clip", "generating"), ("snapshot", "failed"), ("clip", "failed")] if live
                                 else [("snapshot", "failed"), ("clip", "generating"), ("clip", "failed")])
                self.assertEqual(f.proc.stats_all()["media_unresolved"], 2)

    def test_stop_lines_are_sorted_by_channel_incident_and_kind(self):
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                f = Feed(d, live=live, media=Media(), channels=("c0", "c1"), merge_window_s=0.0, release_s=0.0)
                self.addCleanup(f.log.close)
                f.step(dict(tid=1), idx=1)
                f.step(dict(tid=1, zone="z2"), idx=1)
                f.step(dict(tid=1), idx=0)
                with self.assertLogs("qsentry.events.processor", level="WARNING"):
                    f.proc.stop(media_timeout_s=0.0)
                alarms = {(r["ch"], r["zone"]): r["event_id"] for r in f.rows("alarm")}
                got = [r["request_id"] for r in f.media_rows()]
                order = [("c0", "z1"), ("c1", "z1"), ("c1", "z2")]  # made in the order c1/z1, c1/z2, c0/z1
                self.assertEqual(got, [f"{alarms[k]}:{kind}" for k in order for kind in ("snapshot", "clip")])


class DetailKeyTests(unittest.TestCase):
    def test_deterministic_detail_keys_reach_the_lines(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media()
            f = Feed(d, live=True, media=media, snapshot=True, clip=True)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1), t=10.0)
            snap, clip = media.requests
            media.push(
                media.result(snap, MediaState.COMPLETE, detail={
                    "exact": False, "frame_t": 9.96, "corrupt": False, "decode_errors": 0, "wall_ms": 51.2,
                    "cpu_ms": 49.0, "free_mb": 123.4}),
                media.result(clip, MediaState.GENERATING, start_t=0.0, end_t=None, detail={
                    "requested_start_t": 0.0, "requested_end_t": 30.0, "shortfall_s": 0.0}),
                media.result(clip, MediaState.TRUNCATED, start_t=2.0, end_t=8.0, detail={
                    "requested_start_t": -7.2, "requested_end_t": 22.8, "shortfall_s": 7.2, "packets": 200,
                    "keyframes": 4, "reason": "stream ended rtsp://admin:s3cret@cam/x", "partial_file_left": False,
                    "malformed_packets": 1}))
            f.step(active=True)
            f.step(dict(tid=2, zone="z2"))
            snap2, clip2 = media.requests[2:]
            media.push(media.result(snap2, MediaState.SKIPPED, size_bytes=0, sha256="", start_t=None, end_t=None,
                                    detail={"reason": "disk below watermark", "free_mb": 219276.1,
                                            "min_free_mb": 999999999.0}),
                       media.result(clip2, MediaState.SKIPPED, size_bytes=0, sha256="", start_t=None, end_t=None,
                                    detail={"reason": "too many overlapping clips on the channel", "limit": 1}))
            f.step(active=True)
            lines = {(r["request_id"], r["state"]): r for r in f.media_rows()}
        s = lines[(snap.request_id, "complete")]
        self.assertEqual({k: s[k] for k in ("exact", "frame_t", "corrupt", "decode_errors")},
                         {"exact": False, "frame_t": 9.96, "corrupt": False, "decode_errors": 0})
        g = lines[(clip.request_id, "generating")]
        self.assertEqual((g["requested_start_t"], g["requested_end_t"], g["shortfall_s"]), (0.0, 30.0, 0.0))
        c = lines[(clip.request_id, "truncated")]
        self.assertEqual({k: c[k] for k in ("requested_start_t", "requested_end_t", "shortfall_s", "partial_file_left",
                                            "malformed_packets")},
                         {"requested_start_t": -7.2, "requested_end_t": 22.8, "shortfall_s": 7.2,
                          "partial_file_left": False, "malformed_packets": 1})
        self.assertEqual(c["reason"], "stream ended rtsp://***@cam/x")  # masked (MUST-01 AC6)
        self.assertEqual(lines[(snap2.request_id, "skipped")]["reason"], "disk below watermark")
        self.assertEqual(lines[(clip2.request_id, "skipped")]["reason"], "too many overlapping clips on the channel")
        allowed = set(CORE) | set(MEDIA_LINE_DETAIL_KEYS)
        for line in lines.values():
            self.assertEqual(list(line)[:len(CORE)], CORE)
            self.assertLessEqual(set(line), allowed, line)  # never free_mb, min_free_mb, timings, packets, limit
            self.assertNotIn("refused", line)


class RefusalLineTests(unittest.TestCase):
    def _run(self, d, live, far_side):
        if far_side:  # the bridge of the multi-process layout: accepted here, refused by the worker's MediaWorker
            media = Media()
        else:
            media = Media(outcomes=[True, MediaRefusal.CLOSED])
        f = Feed(d, live=live, media=media)
        self.addCleanup(f.log.close)
        f.step(dict(tid=1))
        if far_side:
            clip = media.requests[1]
            media.push(media.result(clip, MediaState.SKIPPED, size_bytes=0, sha256="", start_t=None, end_t=None,
                                    detail={"reason": "media closed", "refused": "closed"}))
        media.push(media.result(media.requests[0], MediaState.COMPLETE))
        f.step(active=True)
        f.proc.stop()
        f.log.close()
        names = sorted(p.name for p in Path(d).glob("events*.jsonl"))
        data = b"".join((Path(d) / n).read_bytes() for n in names)
        return data, f.proc.stats(0), f.proc.stats_all()

    def test_marked_far_side_refusal_gives_the_in_process_line_and_counters(self):
        for live in (False, True):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
                ev_a, ch_a, all_a = self._run(a, live, far_side=False)
                ev_b, ch_b, all_b = self._run(b, live, far_side=True)
                rows_a = [json.loads(x) for x in ev_a.splitlines()]
                rows_b = [json.loads(x) for x in ev_b.splitlines()]
                if not live:
                    self.assertEqual(ev_a, ev_b)  # byte-identical (video-clock ids are deterministic)
                self.assertEqual(_without_ids(rows_a), _without_ids(rows_b))  # live ids are UUIDv7
                refused = [r for r in rows_b if r["kind"] == "media" and r["state"] == "skipped"]
                self.assertEqual(len(refused), 1)
                self.assertEqual(refused[0], {
                    "kind": "media", "event_id": refused[0]["event_id"], "ch": "cam1", "media": "clip",
                    "state": "skipped", "path": None, "sha256": None, "start_t": None, "end_t": None,
                    "request_id": refused[0]["request_id"], "size_bytes": 0, "error": None, "reason": "refused",
                    "refused": "closed"})
                for ch in (ch_a, ch_b):
                    self.assertEqual((ch["media_requested"], ch["media_refused"], ch["media_refused_by"]),
                                     (2, 1, {"closed": 1}))
                    self.assertEqual(ch["media_results"], {"complete": 1})  # not counted as 'skipped'

    def test_plain_false_and_an_exception_are_unspecified_refusals(self):
        class Raising(Media):
            def request(self, req):
                if req.kind is MediaKind.CLIP:
                    raise RuntimeError("bug rtsp://u:pw@h/x")
                return False

        with tempfile.TemporaryDirectory() as d:
            f = Feed(d, live=True, media=Raising())
            self.addCleanup(f.log.close)
            with self.assertLogs("qsentry.events.processor", level="ERROR") as logs:
                f.step(dict(tid=1))
            rows = f.media_rows()
            s = f.proc.stats(0)
        self.assertEqual([(r["media"], r["reason"], r["refused"]) for r in rows],
                         [("snapshot", "refused", "unspecified"), ("clip", "refused", "unspecified")])
        self.assertEqual((s["media_refused"], s["media_refused_by"]), (2, {"unspecified": 2}))
        self.assertEqual(f.proc.media_errors, 1)
        self.assertNotIn("pw", "".join(logs.output))


class ResultTrustTests(unittest.TestCase):
    def test_forged_result_fields_do_not_change_the_line(self):
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                media = Media()
                f = Feed(d, live=live, media=media, channels=("cam00", "cam01"))
                self.addCleanup(f.log.close)
                f.step(dict(tid=1), idx=0)
                snap, clip = media.requests
                media.push(media.result(snap, MediaState.COMPLETE, kind=MediaKind.CLIP, channel_idx=1,
                                        event_id="forged-event", rel_path="../../../../home/u/.ssh/id_rsa"),
                           media.result(clip, MediaState.FAILED, channel_idx=1, event_id="forged-event",
                                        rel_path="../x.mp4", error="boom"))
                f.step(active=True, idx=0)
                if not live:
                    f.proc.stop()
                lines = {r["request_id"]: r for r in f.media_rows()}
                eid = f.rows("alarm")[0]["event_id"]
                self.assertEqual(len(lines), 2)
                s, c = lines[snap.request_id], lines[clip.request_id]
                self.assertEqual((s["ch"], s["event_id"], s["media"], s["state"], s["path"]),
                                 ("cam00", eid, "snapshot", "complete", snap.rel_path))
                self.assertEqual((c["ch"], c["event_id"], c["media"], c["state"], c["path"]),
                                 ("cam00", eid, "clip", "failed", None))
                self.assertEqual(f.proc.stats(0)["media_results"], {"complete": 1, "failed": 1})
                self.assertEqual(f.proc.stats(1)["media_results"], {})

    def test_one_generating_line_per_request(self):
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                media = Media()
                f = Feed(d, live=live, media=media)
                self.addCleanup(f.log.close)
                f.step(dict(tid=1))
                clip = media.requests[1]
                media.push(*[media.result(clip, MediaState.GENERATING, start_t=-10.0, end_t=None)
                             for _ in range(100)])
                f.step(active=True)
                media.push(media.result(clip, MediaState.GENERATING, start_t=-10.0, end_t=None),
                           media.result(clip, MediaState.COMPLETE, start_t=-10.0, end_t=20.0),
                           media.result(media.requests[0], MediaState.COMPLETE))
                f.step(active=True)
                f.proc.stop(media_timeout_s=0.0)
                states = [(r["media"], r["state"]) for r in f.media_rows()]
                s = f.proc.stats_all()
                self.assertEqual(sorted(states),
                                 [("clip", "complete"), ("clip", "generating"), ("snapshot", "complete")])
                self.assertEqual(s["media_nonfinal_dropped"], 100)
                self.assertEqual(s["channels"]["cam1"]["media_results"], {"generating": 1, "complete": 2})

    def test_result_for_a_request_never_made_or_already_final_is_not_written(self):
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                media = Media()
                f = Feed(d, live=live, media=media)
                self.addCleanup(f.log.close)
                f.step(dict(tid=1))
                snap = media.requests[0]
                media.push(MediaResult("x:snapshot", MediaKind.SNAPSHOT, 0, "x", MediaState.FAILED, "cam1/x.jpg",
                                       error="decode failed"),
                           media.result(snap, MediaState.COMPLETE),
                           media.result(media.requests[1], MediaState.FAILED, error="no keyframe"))
                f.step(active=True)
                media.push(media.result(snap, MediaState.FAILED, error="second final"))
                f.step(active=True)
                if not live:
                    f.proc.stop()
                rows = f.media_rows()
                s = f.proc.stats_all()
                self.assertEqual([(r["request_id"], r["state"]) for r in rows if r["media"] == "snapshot"],
                                 [(snap.request_id, "complete")])
                self.assertEqual(s["media_unknown_results"], 2)

    def test_final_result_of_a_forgotten_request_is_still_written(self):
        with tempfile.TemporaryDirectory() as d, mock.patch("qsentry.events.processor._MAX_OUTSTANDING", 3):
            media = Media()
            f = Feed(d, live=True, media=media, merge_window_s=0.0, release_s=0.0)
            self.addCleanup(f.log.close)
            for _ in range(5):  # 5 alarms, 10 requests: 7 forgotten (requests 0-6); the map keeps the newest 3
                f.step(dict(tid=1))
                f.step(active=False)
            s = f.proc.stats_all()
            self.assertEqual((s["media_forgotten"], s["media_outstanding"]), (7, 3))
            reqs = media.requests
            media.push(media.result(reqs[5], MediaState.COMPLETE, kind=MediaKind.SNAPSHOT, channel_idx=7,
                                    event_id="forged"),  # forgotten, still in the map: written from the entry
                       media.result(reqs[0], MediaState.COMPLETE))  # dropped from the map: unknown
            f.step(active=False)
            media.push(media.result(reqs[5], MediaState.COMPLETE))  # already final: unknown
            f.step(active=False)
            rows = f.media_rows()
            s = f.proc.stats_all()
        self.assertEqual([(r["request_id"], r["ch"], r["media"], r["event_id"]) for r in rows],
                         [(reqs[5].request_id, "cam1", "clip", reqs[5].event_id)])
        self.assertEqual(s["media_unknown_results"], 2)


if __name__ == "__main__":
    unittest.main()
