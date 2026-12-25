"""Rules, incidents and media in the real pipeline (MUST-04, MUST-05 AC2, MUST-06, MUST-13 AC2/AC3).

The zones, the line and the rules are chosen from what D-FINE-N and the tracker see in the people
test clips (8 s, 1280x720; the four clips show the same scene in four encodings):

* ``entry`` (x 0.8-1.0, y 0.35-0.6): people enter from the right from 2.4 s on (bottom centres at
  y 0.46-0.48). ID-free intrusion fires at 2.8 s (2 of 3 samples, onset 2.4 s); the track trigger
  fires when the first confirmed track enters.
* ``front`` (x 0.55-0.95, y 0.8-1.0, drawn to the bottom border): the tall person walks along the
  bottom border (boxes clipped at y = 720) through the whole clip; loitering with T = 2 s fires at
  entry + 2 s.
* ``door`` (vertical line x = 0.9, y 0.3-0.65): the people from the right cross it leftwards
  (``b_to_a``) at about 6 s.

Clip windows: ``events.clip_pre_s`` 2, ``clip_post_s`` 3, so clips of early alarms are COMPLETE
inside the 8 s file and the line-crossing clip (6 s + 3 s) is TRUNCATED at the end of the file.

(a) video-clock: events.jsonl and candidates.jsonl byte-identical per channel across two runs and
    between the single-process layout and 2 ingest workers; snapshots and clips exist and match
    the media lines. (b) media disk failures: results complete, media lines failed or skipped.
(c) paused rules: no candidates while paused. (d) ``qsentry eval`` on the produced events.
(e) live mode, in-process and 2 workers, and a worker killed while a clip is recording.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import signal
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import av

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.integration.helpers import CLIPS, channel, read_results, run_pipeline, wait_until
from tests.integration.test_multiprocess import MultiProcessCase, outcomes, per_channel
from qsentry.app import Pipeline
from qsentry.cli import main as cli_main
from qsentry.common.config import parse_config
from qsentry.events.records import iso_ms
from qsentry.sink.jsonl import rotated_files

FILES = {"ippp": "people_720p25_ippp.mp4", "ibbp": "people_720p25_ibbp.mp4",
         "p30": "people_720p30_ippp.mp4", "ntsc": "people_720p2997_ippp.mp4"}
ZONES = [{"id": "entry", "polygon": [[0.8, 0.35], [1.0, 0.35], [1.0, 0.6], [0.8, 0.6]]},
         {"id": "front", "polygon": [[0.55, 0.8], [0.95, 0.8], [0.95, 1.0], [0.55, 1.0]]}]
LINES = [{"id": "door", "points": [[0.9, 0.3], [0.9, 0.65]]}]
RULES = [{"id": "intr-entry", "type": "intrusion", "zone": "entry"},
         {"id": "intr-entry-trk", "type": "intrusion", "zone": "entry", "trigger": "track"},
         {"id": "loit-front", "type": "loitering", "zone": "front", "dwell_s": 2},
         {"id": "cross-door", "type": "line_crossing", "line": "door"}]
PRE_S, POST_S = 2.0, 3.0
GOP_S = 2.0  # the test clips: a keyframe every 2 s (status probe gop_s)


def video_config(workers: int = 0, files=FILES, rules=RULES, media: dict | None = None) -> dict:
    return {"pipeline": {"mode": "video", "ingest_workers": workers},
            "events": {"clip_pre_s": PRE_S, "clip_post_s": POST_S},
            "media": {"min_free_mb": 0, **(media or {})},
            "channels": [{"id": cid, "url": str(CLIPS / name), "pacing": "asap", "zones": ZONES, "lines": LINES,
                          "rules": rules} for cid, name in files.items()]}


def lines_of(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def live_files(out: Path, stem: str) -> str:
    """The rotated live files of a kind, oldest first as the writers' retention orders them."""
    return "".join(f.read_text() for f in rotated_files(out / f"{stem}.jsonl"))


def read_clip(path: Path) -> dict:
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        frames = [(f.key_frame, f.time) for f in c.decode(v)]
        return {"frames": frames, "audio": len(c.streams.audio), "width": v.codec_context.width,
                "height": v.codec_context.height}


class VideoClockRulesTests(MultiProcessCase):
    """(a) Reproducible candidates, events and media in both layouts."""

    def run_video(self, name: str, workers: int) -> tuple[dict, Path]:
        out = self.out / name
        status, _ = run_pipeline(video_config(workers), out, during=self.register)
        return status, out

    def test_reproducible_across_runs_and_layouts(self):
        runs = {name: self.run_video(name, w) for name, w in (("a", 0), ("b", 0), ("mp", 2))}
        texts = {name: {f: per_channel((out / f).read_text()) for f in ("events.jsonl", "candidates.jsonl",
                                                                         "results.jsonl")}
                 for name, (_, out) in runs.items()}
        for f in ("events.jsonl", "candidates.jsonl", "results.jsonl"):
            self.assertEqual(texts["a"][f], texts["b"][f], f)  # two runs
            self.assertEqual(texts["a"][f], texts["mp"][f], f)  # single process and 2 ingest workers
        status, out = runs["a"]
        self.assertEqual(runs["mp"][0]["layout"], "multiprocess")
        self.assertEqual(runs["mp"][0]["media"]["layout"], "remote")
        for cid in FILES:
            c = channel(status, cid)
            self.assertEqual((c["samples"], c["in_deadline"]), (40, 40), cid)
            self.assertEqual(c["rules"]["observed"], 40, cid)
            self.assertEqual(c["probe"]["gop_frames"] in (50, 60), True, cid)
            # raised for the media pre-roll: events.clip_pre_s + video-clock margin 30 s + the GOP (P2D-14:
            # no media.pre_s floor of 10 s any more, so 34 s and not 40 s; ntsc: a 60-frame GOP is 2.002 s)
            self.assertAlmostEqual(c["ring_seconds"], PRE_S + 30.0 + GOP_S, delta=0.01, msg=cid)
            self.check_channel(cid, out)
        # Media files of the two layouts are the same bytes (their sha256 is in the media lines).
        for path in (out / "media").rglob("*.*"):
            twin = runs["mp"][1] / "media" / path.relative_to(out / "media")
            self.assertEqual(path.read_bytes(), twin.read_bytes(), path.name)
        self.assertEqual(self.own_segments(), [])

    def check_channel(self, cid: str, out: Path) -> None:
        events = [e for e in lines_of(out / "events.jsonl") if e["ch"] == cid]
        cands = [c for c in lines_of(out / "candidates.jsonl") if c["ch"] == cid]
        alarms = {e["rule"]: e for e in events if e["kind"] == "alarm"}
        self.assertEqual(sorted(alarms), sorted(r["id"] for r in RULES), cid)
        # KPI-04 accounting: every candidate is an alarm or suppressed with a reason.
        self.assertEqual(sum(1 for c in cands if not c["suppressed"]), len(alarms), cid)
        self.assertTrue(all(c["reason"] for c in cands if c["suppressed"]), cid)
        a = alarms["intr-entry"]
        self.assertEqual((a["type"], a["zone"], a["trigger"]), ("intrusion", "entry", "id_free"))
        self.assertTrue(2.4 <= a["onset_t"] < a["t"] <= 3.4, a)
        self.assertEqual(alarms["intr-entry-trk"]["trigger"], "track")
        lo = alarms["loit-front"]
        self.assertEqual((lo["type"], lo["zone"]), ("loitering", "front"))
        self.assertAlmostEqual(lo["t"] - lo["onset_t"], 2.0, delta=0.2 + 1e-6)  # dwell T = 2 s, one sample
        self.assertGreaterEqual(lo["dwell_s"], 2.0)
        cr = alarms["cross-door"]
        self.assertEqual((cr["type"], cr["direction"]), ("line_crossing", "b_to_a"))
        self.assertTrue(cr["boxes"] and cr["track_ids"], cr)
        media = [e for e in events if e["kind"] == "media"]
        for rule, alarm in alarms.items():
            mine = [m for m in media if m["event_id"] == alarm["event_id"]]
            snap = [m for m in mine if m["media"] == "snapshot"]
            clip = [m for m in mine if m["media"] == "clip"]
            self.assertEqual([m["state"] for m in snap], ["complete"], (cid, rule))
            self.assertEqual([m["state"] for m in clip][0], "generating", (cid, rule))
            final = clip[-1]
            self.assertIn(final["state"], ("complete", "truncated"), (cid, rule))
            self.check_snapshot(out, snap[0], alarm)
            self.check_clip(out, final, alarm)

    def check_snapshot(self, out: Path, line: dict, alarm: dict) -> None:
        data = (out / "media" / line["path"]).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), line["sha256"])
        self.assertEqual(len(data), line["size_bytes"])
        self.assertEqual(line["start_t"], alarm["t"])  # the alarm frame itself
        with av.open(io.BytesIO(data)) as c:
            frame = next(c.decode(video=0)).to_ndarray(format="rgb24")
        self.assertEqual(frame.shape, (720, 1280, 3))  # source resolution
        x1, y1, x2, y2 = (int(round(v)) for v in alarm["boxes"][0])
        x1, y1, y2 = max(x1, 1), max(y1, 0), min(y2, 719)

        def yellow(x: int) -> float:  # share of yellow pixels in column x along the box's left edge
            col = frame[y1 + 2:y2 - 2, x].astype(int)
            return float(((col[:, 0] > 150) & (col[:, 1] > 150) & (col[:, 2] < col[:, 0] - 60)).mean())

        self.assertGreater(max(yellow(x) for x in range(x1 - 1, x1 + 3)), 0.8, (line["path"], alarm["boxes"][0]))
        self.assertLess(yellow(x1 + 8), 0.3, (line["path"], alarm["boxes"][0]))  # the outline, not the scene

    def check_clip(self, out: Path, line: dict, alarm: dict) -> None:
        path = out / "media" / line["path"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), line["sha256"])
        info = read_clip(path)
        self.assertEqual(info["audio"], 0)
        self.assertEqual((info["width"], info["height"]), (1280, 720))
        self.assertTrue(info["frames"] and info["frames"][0][0], "first frame is a keyframe")
        t, want_start, want_end = alarm["t"], alarm["t"] - PRE_S, alarm["t"] + POST_S
        start, end = line["start_t"], line["end_t"]
        if want_start >= 0:  # covers the window start within one GOP
            self.assertTrue(want_start - GOP_S - 1e-6 <= start <= want_start + 1e-6, (start, want_start))
        else:
            self.assertEqual(start, 0.0)
        if line["state"] == "complete":
            self.assertGreaterEqual(end + 0.05, want_end, (end, want_end))
            self.assertLessEqual(end, want_end + GOP_S)
        else:  # truncated at the end of the 8 s file
            self.assertGreater(want_end, 8.0 - 1e-6, (t, line))
            self.assertAlmostEqual(end, 8.0, delta=0.05)
            self.assertEqual(line.get("reason"), "stream ended", line)  # P2R-68: the media line says why
        times = [ft for _, ft in info["frames"]]
        n = len(times)
        covered = (times[-1] - times[0]) * n / (n - 1)  # n frames at the clip's frame step
        self.assertAlmostEqual(covered, end - start, delta=0.1)


class MediaFailureTests(MultiProcessCase):
    """(b) A failing media disk never stops detection: results complete, media lines failed/skipped."""

    def test_disk_full_while_writing(self):
        def full(*_a, **_k):
            raise OSError(errno.ENOSPC, "No space left on device")

        out = self.out / "full"
        with mock.patch("qsentry.media.storage.MediaStore.write_atomic", side_effect=full), \
                mock.patch("qsentry.media.clip.ClipWriter.write", side_effect=full):
            status, rows = run_pipeline(video_config(0, files={"ippp": FILES["ippp"], "ibbp": FILES["ibbp"]}), out)
        for cid in ("ippp", "ibbp"):
            c = channel(status, cid)
            self.assertEqual((c["samples"], c["in_deadline"], c["kpi01"]["samples_complete"]), (40, 40, True))
            self.assertEqual(len([r for r in rows if r["ch"] == cid]), 40)
        events = lines_of(out / "events.jsonl")
        alarms = [e for e in events if e["kind"] == "alarm"]
        finals = [e for e in events if e["kind"] == "media" and e["state"] != "generating"]
        self.assertEqual(len(alarms), 8)
        self.assertEqual(len(finals), 16)  # a snapshot and a clip per alarm
        self.assertTrue(all(e["state"] == "failed" and "No space left" in e["error"] for e in finals), finals[:2])
        self.assertEqual(status["media"]["snapshots_failed"], 8)
        self.assertFalse(any(p.suffix in (".jpg", ".mp4") for p in (out / "media").rglob("*")))

    def test_disk_below_watermark_in_the_workers(self):
        out = self.out / "watermark"
        status, rows = run_pipeline(video_config(2, media={"min_free_mb": 1e9}), out, during=self.register)
        for cid in FILES:
            c = channel(status, cid)
            self.assertEqual((c["samples"], c["in_deadline"]), (40, 40), cid)
        events = lines_of(out / "events.jsonl")
        media = [e for e in events if e["kind"] == "media"]
        alarms = [e for e in events if e["kind"] == "alarm"]
        self.assertEqual(len(media), 2 * len(alarms))
        self.assertTrue(alarms and all(e["state"] == "skipped" for e in media), media[:2])
        skipped = sum(w.get("skipped_watermark", 0) for w in status["media"]["workers"])
        self.assertEqual(skipped, len(media))
        self.assertEqual(self.own_segments(), [])


class PauseTests(unittest.TestCase):
    """(c) MUST-04 AC7: no candidates while a channel's rules are paused."""

    def test_no_candidates_while_paused(self):
        pause_at, resume_at = 8, 30
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            raw = video_config(0, files={"ippp": FILES["ippp"], "ibbp": FILES["ibbp"]})
            raw["model"] = {"manifest": str(ROOT / "models/dfine-n-coco/manifest.json")}
            raw["output"] = {"dir": d, "status_interval_s": 0}
            p = Pipeline(parse_config(raw, base_dir=ROOT))
            rules = p.rules[0]  # channel ippp
            original = rules.update

            def update(**kw):  # deterministic: pause and resume at given samples (emit thread)
                if kw["seq"] == pause_at:
                    self.assertTrue(p.pause_rules("ippp", "ptz_moving"))
                elif kw["seq"] == resume_at:
                    self.assertTrue(p.resume_rules("ippp", "ptz_moving"))
                return original(**kw)

            rules.update = update
            p.start()
            try:
                p.wait()
            finally:
                p.stop()
            status = p.status()
            cands = lines_of(out / "candidates.jsonl")
            mine = [c for c in cands if c["ch"] == "ippp"]
            other = [c for c in cands if c["ch"] == "ibbp"]
            self.assertFalse([c for c in mine if pause_at <= c["seq"] < resume_at], mine)
            self.assertTrue([c for c in other if pause_at <= c["seq"] < resume_at])  # the other channel fired
            self.assertTrue([c for c in mine if c["seq"] >= resume_at])  # fresh subjects after resuming
            r = channel(status, "ippp")["rules"]
            self.assertEqual((r["paused_samples"], r["paused"]), (resume_at - pause_at, False))

    def test_pause_api_in_live_mode(self):
        with tempfile.TemporaryDirectory() as d:
            raw = {"pipeline": {"mode": "live"}, "media": {"enabled": False},
                   "channels": [{"id": "cam0", "url": str(CLIPS / FILES["ippp"]), "loop": True, "zones": ZONES,
                                 "lines": LINES, "rules": RULES[:1]}],
                   "model": {"manifest": str(ROOT / "models/dfine-n-coco/manifest.json")},
                   "output": {"dir": d, "status_interval_s": 0}}
            p = Pipeline(parse_config(raw, base_dir=ROOT))
            self.assertTrue(p.pause_rules("cam0", "tamper"))
            self.assertFalse(p.pause_rules("nope", "tamper"))
            p.start()
            try:
                self.assertTrue(wait_until(lambda: p.counters[0].samples >= 20, 20))
                time.sleep(0.5)
                snap = p.status()
                self.assertEqual(snap["channels"][0]["analysis_state"], "paused")
                self.assertEqual(snap["channels"][0]["events"]["candidates"], 0)
                self.assertIn('qsentry_channel_rules_paused{channel="cam0"} 1', p.prometheus_text())
                self.assertTrue(p.rules_paused("cam0"))
                p.resume_rules("cam0")
                self.assertTrue(wait_until(lambda: p.events.stats(0)["candidates"] > 0, 20))
                states: list[tuple[str, str]] = []

                def resumed() -> bool:  # judged while the channel streams: after stop() it reads 'stopped'
                    ch = p.status()["channels"][0]
                    states.append((ch["status"], ch["analysis_state"]))
                    return ch["status"] == "streaming" and ch["analysis_state"] != "paused"

                self.assertTrue(wait_until(resumed, 3), states)
                self.assertIn('qsentry_channel_analysis_state{channel="cam0",state="paused"} 0', p.prometheus_text())
                self.assertFalse(p.rules_paused("cam0"))
            finally:
                p.stop()
            status = p.status()
            self.assertEqual(status["channels"][0]["analysis_state"], "stopped")
            self.assertIn("qsentry_channel_alarms_total", p.prometheus_text())


class ExampleConfigTests(unittest.TestCase):
    """configs/example_rules.yaml runs as documented: the 'night' schedule arms 3 s into the clip
    (video_start 21:59:57 KST), so its track intrusion fires only from then on (MUST-04 AC4)."""

    def test_example_rules_config(self):
        import yaml

        path = ROOT / "configs/example_rules.yaml"
        raw = yaml.safe_load(path.read_text())
        with tempfile.TemporaryDirectory() as d:
            raw["output"] = {"dir": d, "status_interval_s": 0}
            raw["media"]["min_free_mb"] = 0
            cfg = parse_config(raw, base_dir=path.parent)
            self.assertEqual(cfg.video_origin_ns(cfg.channels[0]), 1_799_067_597 * 10**9)
            p = Pipeline(cfg)
            p.start()
            try:
                p.wait()
            finally:
                p.stop()
            status = p.status()
            cands = lines_of(Path(d) / "candidates.jsonl")
            night = [c for c in cands if c["rule"] == "intr-entry-night"]
            self.assertTrue(night and all(c["t"] >= 3.0 for c in night), night)
            self.assertTrue(any(c["rule"] == "intr-entry" and c["t"] < 3.0 for c in cands))
            alarms = [e for e in lines_of(Path(d) / "events.jsonl") if e["kind"] == "alarm"]
            self.assertEqual({a["rule"] for a in alarms}, {"intr-entry", "intr-entry-night", "cross-door"})
            # wall time follows video_start (12:59:57Z + PTS); the media folder is its UTC day. P2R-47:
            # in video-clock mode the capture time is the PTS itself, to the millisecond.
            self.assertTrue(all(a["frame_capture_at"][:16] in ("2027-01-04T12:59", "2027-01-04T13:00") for a in alarms),
                            [a["frame_capture_at"] for a in alarms])
            origin = cfg.video_origin_ns(cfg.channels[0])
            self.assertEqual([(a["frame_capture_at"], a["capture_clock"]) for a in alarms],
                             [(iso_ms(origin + int(round(a["t"] * 1e9))), "pts") for a in alarms])
            self.assertTrue(list((Path(d) / "media/cam01/20270104").glob("*_snapshot.jpg")))
            self.assertEqual(channel(status, "cam01")["rules"]["disarmed"], [])  # armed at the end


class EvalTests(unittest.TestCase):
    """(d) ``qsentry eval`` on events the pipeline produced, against a small hand-written GT."""

    def test_eval_counts(self):
        rules = [RULES[0], RULES[2]]  # ID-free intrusion in 'entry', loitering (T 2 s) in 'front'
        gt = {"version": 1, "clips": [{
            "channel": "ippp", "duration_s": 8.0, "source": "people test clip, hand-labelled for this test",
            "events": [
                # The first person to enter from the right (its box at 2.4-3.2 s): matched -> TP.
                {"id": "ippp-intrusion-1", "type": "intrusion", "zone": "entry", "t_on": 2.4, "t_off": 7.8,
                 "boxes": [{"t": 2.4, "box": [1236, 70, 1280, 328]}, {"t": 3.2, "box": [1232, 72, 1280, 330]}]},
                # An intrusion of the 'front' zone that no intrusion rule watches -> FN.
                {"id": "ippp-intrusion-2", "type": "intrusion", "zone": "front", "t_on": 1.0, "t_off": 7.8,
                 "boxes": [{"t": 1.0, "box": [800, 120, 1200, 720]}]},
            ]}]}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            run_pipeline(video_config(0, files={"ippp": FILES["ippp"]}, rules=rules, media={"enabled": False}), out)
            gt_path = out / "gt.json"
            gt_path.write_text(json.dumps(gt))
            report_path = out / "report.json"
            code = cli_main(["eval", "--gt", str(gt_path), "--events", str(out / "events.jsonl"), "--candidates",
                             str(out / "candidates.jsonl"), "--out", str(report_path), "--quiet"])
            self.assertEqual(code, 0)
            types = json.loads(report_path.read_text())["summary"]["types"]
            self.assertEqual((types["intrusion"]["tp"], types["intrusion"]["fp"], types["intrusion"]["fn"]), (1, 0, 1))
            # The loitering alarm (T = 2 s) has no GT event: a false positive.
            self.assertEqual((types["loitering"]["tp"], types["loitering"]["fp"], types["loitering"]["fn"]), (0, 1, 0))


class LiveSmokeTests(MultiProcessCase):
    """(e) Live mode with rules and media, in-process and with 2 ingest workers; a worker killed
    while one of its clips is recording."""

    def live_config(self, workers: int, out: Path) -> dict:
        return {"pipeline": {"mode": "live", "ingest_workers": workers},
                "events": {"clip_pre_s": PRE_S, "clip_post_s": 20.0},
                "media": {"min_free_mb": 0},
                "model": {"manifest": str(ROOT / "models/dfine-n-coco/manifest.json")},
                "output": {"dir": str(out), "status_interval_s": 1},
                "channels": [{"id": f"cam{i}", "url": str(CLIPS / FILES["ippp"]), "loop": True, "zones": ZONES,
                              "lines": LINES, "rules": RULES} for i in range(2)]}

    def media_lines(self, out: Path) -> list[dict]:
        return [json.loads(x) for x in live_files(out, "events").splitlines() if '"kind":"media"' in x]

    def test_in_process_and_two_workers(self):
        for workers in (0, 2):
            out = self.out / f"live{workers}"
            status, rows = run_pipeline(self.live_config(workers, out), out, duration=9.0, during=self.register)
            for cid in ("cam0", "cam1"):
                c = channel(status, cid)
                self.assertEqual(c["samples"], outcomes(c), (workers, cid))
                self.assertGreater(c["events"]["alarms"], 0, (workers, cid))
                self.assertGreaterEqual(c["in_deadline"], c["samples"] - 3, (workers, cid))
            media = self.media_lines(out)
            snaps = [m for m in media if m["media"] == "snapshot"]
            clips = [m for m in media if m["media"] == "clip" and m["state"] != "generating"]
            self.assertTrue(snaps and all(m["state"] == "complete" for m in snaps), workers)
            self.assertTrue(clips and all(m["state"] in ("complete", "truncated") for m in clips), workers)
            for m in snaps + clips:
                self.assertTrue((out / "media" / m["path"]).is_file(), m)
            self.assertTrue(list(out.glob("events-*.jsonl")) and list(out.glob("candidates-*.jsonl")))
            self.assertTrue(all("fired_at" in json.loads(x) for x in live_files(out, "candidates").splitlines()))
        self.assert_clean()

    def test_worker_killed_while_a_clip_records(self):
        out = self.out / "kill"
        p = Pipeline(parse_config(self.live_config(2, out), base_dir=ROOT))
        self.register(p)
        p.start()
        try:
            self.pids = [w.proc.pid for w in p.workers.workers if w.proc is not None]

            def generating_on_cam0() -> bool:
                p.event_log.flush()
                return any(m["ch"] == "cam0" and m["media"] == "clip" and m["state"] == "generating"
                           for m in self.media_lines(out))

            self.assertTrue(wait_until(generating_on_cam0, 25), "no clip started on cam0")
            victim = p.workers.workers[0]
            os.kill(victim.proc.pid, signal.SIGKILL)
            self.assertTrue(wait_until(lambda: victim.restarts == 1 and victim.state == "running", 20))
            self.pids += [victim.proc.pid]
            samples = p.counters[0].in_deadline + p.counters[0].late
            self.assertTrue(wait_until(lambda: p.counters[0].in_deadline + p.counters[0].late > samples + 5, 20))
        finally:
            p.stop()
        status = p.status()
        media = self.media_lines(out)
        clip_ids = {m["request_id"] for m in media if m["ch"] == "cam0" and m["media"] == "clip"}
        for rid in clip_ids:
            states = [m["state"] for m in media if m["request_id"] == rid]
            self.assertIn(states[-1], ("truncated", "failed", "complete"), (rid, states))
        lost = [m for m in media if m["ch"] == "cam0" and m["state"] == "failed"]
        self.assertTrue(lost and all("worker lost" in m["error"] for m in lost), lost)
        for cid in ("cam0", "cam1"):
            c = channel(status, cid)
            self.assertEqual(c["samples"], outcomes(c), cid)
        self.assertEqual(status["workers"][0]["restarts"], 1)
        self.assertEqual(status["workers"][1]["restarts"], 0)
        self.assert_clean()


if __name__ == "__main__":
    unittest.main()
