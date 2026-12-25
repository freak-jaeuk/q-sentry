"""P2 fix round, lane I3: app wiring in the real pipeline (real model, test clips).

* P2R-36: media kinds from the effective incident settings (rule overrides) crossed with the media
  switches; a kind that is not made is never requested, so events.jsonl is the same in both layouts.
* P2R-14: retention runs with capture off (media off, kinds off, events off, no rules).
* P2R-02/P2R-15: a sweep that raised shows as an error report in status.json, never the old counts.
* P2R-24: a confirmed alarm (live, confirm_s 20) still finds its snapshot in the packet ring.
* P2R-11: the video-clock ingest-lead warning at construction.
* P2R-48: Pipeline.pause_rules/resume_rules pass the sample-clock boundary through.
* P2R-17: the long-path fallback run directory is private, and a planted one is refused.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.integration.helpers import CLIPS, MANIFEST, channel, run_pipeline, wait_until
from tests.integration.test_multiprocess import MultiProcessCase, per_channel
from qsentry.app import Pipeline
from qsentry.common.config import parse_config
from qsentry.media import SweepReport
from qsentry.transport.shm import ShmTransportError

PEOPLE = str(CLIPS / "people_720p25_ippp.mp4")
ZONES = [{"id": "entry", "polygon": [[0.8, 0.35], [1.0, 0.35], [1.0, 0.6], [0.8, 0.6]]}]
LINES = [{"id": "door", "points": [[0.9, 0.3], [0.9, 0.65]]}]
RULES = [{"id": "intr-entry", "type": "intrusion", "zone": "entry"},
         {"id": "cross-door", "type": "line_crossing", "line": "door"}]
FULL = [{"id": "all", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}]
DAY_S = 86400


def video_config(events=None, media=None, workers=0, rules=RULES, **pipeline) -> dict:
    ch = {"id": "cam0", "url": PEOPLE, "pacing": "asap", "zones": ZONES, "lines": LINES}
    if rules:
        ch["rules"] = rules
    return {"pipeline": {"mode": "video", "ingest_workers": workers, **pipeline},
            "events": {"clip_pre_s": 2, "clip_post_s": 3, **(events or {})},
            "media": {"min_free_mb": 0, **(media or {})},
            "channels": [ch]}


def lines_of(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def live_lines(out: Path, stem: str) -> list[dict]:
    return [json.loads(x) for f in sorted(out.glob(f"{stem}*.jsonl")) for x in f.read_text().splitlines()]


def build(raw: dict, out: Path) -> Pipeline:
    raw = {**raw, "model": {"manifest": MANIFEST}, "output": {"dir": str(out), "status_interval_s": 0}}
    return Pipeline(parse_config(raw, base_dir=ROOT))


def run(p: Pipeline, during=None, duration: float | None = None) -> dict:
    p.start()
    try:
        if during is not None:
            during(p)
        p.wait(duration)
    finally:
        p.stop()
    return p.status()


class MediaKindTests(MultiProcessCase):
    """P2R-36: media_on and the request settings follow the rule overrides and the media switches."""

    def run_video(self, name: str, **kw) -> tuple[dict, list[dict], Pipeline]:
        out = self.out / name
        seen: list[Pipeline] = []

        def during(p):
            self.register(p)
            seen.append(p)

        status, _ = run_pipeline(video_config(**kw), out, during=during)
        return status, lines_of(out / "events.jsonl"), seen[0]

    def test_a_rule_override_alone_gets_its_snapshot(self):
        status, events, _ = self.run_video("override", events={"snapshot": False, "clip": False,
                                                               "rule_overrides": {"intr-entry": {"snapshot": True}}})
        alarms = {e["event_id"]: e["rule"] for e in events if e["kind"] == "alarm"}
        self.assertEqual(sorted(set(alarms.values())), ["cross-door", "intr-entry"])
        media = [(alarms[m["event_id"]], m["media"], m["state"]) for m in events if m["kind"] == "media"]
        self.assertEqual(media, [("intr-entry", "snapshot", "complete")])  # was ('skipped', refused): no media service
        self.assertEqual(status["media"]["layout"], "in-process")

    def test_media_off_with_an_override_requests_nothing(self):
        status, events, _ = self.run_video("off", media={"enabled": False},
                                           events={"rule_overrides": {"intr-entry": {"snapshot": True}}})
        self.assertTrue([e for e in events if e["kind"] == "alarm"])
        self.assertEqual([e for e in events if e["kind"] == "media"], [])  # 15장: media off, nothing requested
        self.assertEqual(channel(status, "cam0")["events"]["media_requested"], 0)
        self.assertEqual(status["media"]["layout"], "off")

    def test_crossed_switches_start_no_media_service(self):
        status, events, p = self.run_video("crossed", events={"clip": False}, media={"snapshot": False})
        self.assertTrue([e for e in events if e["kind"] == "alarm"])
        self.assertEqual([e for e in events if e["kind"] == "media"], [])  # was 'snapshot skipped refused'
        self.assertIsNone(p.media)
        self.assertEqual(channel(status, "cam0")["ring_seconds"], 10.0)  # not raised for nothing

    def test_both_layouts_write_the_same_events_with_a_kind_switched_off(self):
        for kind, other in (("clip", "snapshot"), ("snapshot", "clip")):
            with self.subTest(kind):
                texts, layouts, proxy = {}, {}, None
                for workers in (0, 1):
                    status, _, p = self.run_video(f"{kind}{workers}", media={kind: False}, workers=workers)
                    texts[workers] = per_channel((self.out / f"{kind}{workers}" / "events.jsonl").read_text())
                    layouts[workers] = status["media"]["layout"]
                    proxy = p.media if workers else proxy
                self.assertEqual(layouts, {0: "in-process", 1: "remote"})
                self.assertEqual(texts[0], texts[1])  # was different from the first refused media line
                self.assertEqual((getattr(proxy, kind), getattr(proxy, other)), (False, True))  # K06 switches
                media = [json.loads(x) for x in texts[0]["cam0"] if '"kind":"media"' in x]
                self.assertTrue(media)
                self.assertEqual({m["media"] for m in media}, {other})
        self.assertEqual(self.own_segments(), [])


def plant_expired_clip(out: Path) -> Path:
    clip = out / "media/cam0/20261001/0190a1b2-0000-7000-8000-000000000001_clip.mp4"
    clip.parent.mkdir(parents=True)
    # P2D-11: a media root that exists before the run is swept only once its hold file exists (the
    # operator writes the empty one once; a root the product makes gets it at creation)
    (out / "media/legal_hold.json").write_text('{"event_ids": [], "paths": []}\n')
    clip.write_bytes(b"\x00\x00\x00\x18ftypiso5" + b"\x00" * 64)
    old = time.time() - 40 * DAY_S
    os.utime(clip, (old, old))
    return clip


class RetentionTests(unittest.TestCase):
    """P2R-14: capture switches never stop the destruction of expired media (MUST-06 AC4)."""

    def test_expired_media_is_destroyed_with_capture_off(self):
        no_rules = video_config(rules=None)
        cases = {
            "media disabled": video_config(media={"enabled": False}),
            "kinds off": video_config(events={"snapshot": False, "clip": False}),
            "events disabled": video_config(events={"enabled": False}),
            "no rules": no_rules,
        }
        import tempfile

        for name, raw in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory(prefix="qsret") as d:
                out = Path(d)
                clip = plant_expired_clip(out)
                status = run(build(raw, out))
                self.assertFalse(clip.exists(), name)
                records = lines_of(out / "media/destruction_log.jsonl")
                self.assertEqual([r["path"] for r in records], [clip.relative_to(out / "media").as_posix()])
                self.assertEqual(records[0]["reason"], "retention period expired")
                media = status["media"]
                self.assertEqual((media["layout"], media["root"]), ("off", str(out / "media")))
                self.assertEqual((media["retention"]["deleted"], media["retention"]["error"]), (1, None))
                retention = media["retention"]
                self.assertEqual((retention["hold_file_present"], retention["holds_loaded"]), (True, 0))


class _FlakySweeper:
    """Raises on calls 1, 2 and 4; records status.json media.retention before each of the first 6 calls."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.p: Pipeline | None = None
        self.calls = 0
        self.seen: list = []

    def sweep(self) -> SweepReport:
        self.calls += 1
        if self.calls <= 6:
            self.seen.append(self.p.status()["media"]["retention"])
        if self.calls in (1, 2, 4):
            raise OSError(errno.EACCES, "Permission denied: rtsp://u:secret@h/x")
        return SweepReport(scanned=7, expired=7, deleted=7, bytes_freed=700)


class RetentionReportTests(unittest.TestCase):
    """P2R-02/P2R-15: a sweep that raised replaces media.retention with an error report."""

    def test_failed_sweeps_are_reported(self):
        import tempfile

        with tempfile.TemporaryDirectory(prefix="qsrep") as d:
            p = build(video_config(media={"sweep_interval_s": 0.02}), Path(d))
            stub = _FlakySweeper(Path(d) / "media")
            stub.p, p.sweeper = p, stub
            status = run(p, during=lambda p: self.assertTrue(wait_until(lambda: stub.calls >= 7, 30)))
        before_1, fail_1, fail_2, ok_3, fail_4, ok_5 = stub.seen
        self.assertIsNone(before_1)
        for rep, n in ((fail_1, 1), (fail_2, 2)):
            self.assertEqual(set(rep), {"error", "failed_at", "consecutive_failures", "last_success_at"}, rep)
            self.assertEqual((rep["consecutive_failures"], rep["last_success_at"]), (n, None))
            self.assertIn("PermissionError", rep["error"])
            self.assertNotIn("secret", rep["error"])
            self.assertRegex(rep["failed_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertEqual((ok_3["deleted"], ok_3["scanned"], ok_3["error"], ok_3["consecutive_failures"]), (7, 7, None, 0))
        self.assertRegex(ok_3["swept_at"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$")
        self.assertNotIn("deleted", fail_4)  # never the previous counts
        self.assertEqual((fail_4["consecutive_failures"], fail_4["last_success_at"]), (1, ok_3["swept_at"]))
        self.assertEqual(ok_5["deleted"], 7)
        self.assertEqual(status["media"]["retention"]["consecutive_failures"], 0)


class ConfirmedAlarmRingTests(unittest.TestCase):
    """P2R-24: live mode, confirm_s 20: the confirmed alarm's snapshot is taken at its evidence
    sample about 20 s back, which the packet ring must still hold (35 s + GOP, not 15 s + GOP)."""

    def test_confirmed_snapshot_is_complete(self):
        import tempfile

        raw = {"pipeline": {"mode": "live"},
               "events": {"confirm_s": 20},  # clip_pre_s 10: ring minimum 10 + 20 + 5 s
               "media": {"min_free_mb": 0, "clip": False},
               "channels": [{"id": "cam0", "url": PEOPLE, "loop": True, "zones": FULL,
                             "rules": [{"id": "intr", "type": "intrusion", "zone": "all"}]}]}
        with tempfile.TemporaryDirectory(prefix="qsconf") as d:
            out = Path(d)
            p = build(raw, out)

            def during(p):
                def snapshot_done():
                    s = p.media.stats()
                    return s["snapshots_complete"] + s["snapshots_failed"] >= 1

                self.assertTrue(wait_until(snapshot_done, 60, 0.2))

            status = run(p, during=during, duration=0.0)  # a looping file: stop once the snapshot is done
            events = live_lines(out, "events")
            alarm = next(e for e in events if e["kind"] == "alarm")
            self.assertEqual(alarm["cause"], "confirmed")
            self.assertGreaterEqual(alarm["t"] - alarm["evidence_t"], 19.9)
            snaps = [m for m in events if m["kind"] == "media" and m["media"] == "snapshot"]
            self.assertEqual([(m["event_id"], m["state"]) for m in snaps], [(alarm["event_id"], "complete")], snaps)
            self.assertGreaterEqual(p.media_ring_min_s, 35.0)
            self.assertGreaterEqual(channel(status, "cam0")["ring_seconds"], 37.0)


class VideoLeadWarningTests(unittest.TestCase):
    """P2R-11: warned at construction when (transport slots + emit backlog bound) x sample interval exceed
    the 30 s margin."""

    def test_warning_at_construction(self):
        import tempfile

        with tempfile.TemporaryDirectory(prefix="qslead") as d:
            with self.assertLogs("qsentry.app", "WARNING") as logs:
                p = build(video_config(transport_slots=64, sample_fps=2), Path(d))
            # The lead counts the engine's emit backlog bound too (I1b's back-pressure; integration
            # step): 64 slots plus emit_backlog_limit samples, 0.5 s each.
            lead = (64 + p.engine.emit_backlog_limit) / 2
            self.assertTrue(any("ahead of the emit thread" in x and f"{lead:.1f} s" in x for x in logs.output),
                            logs.output)
            run(p)
        with tempfile.TemporaryDirectory(prefix="qslead") as d:
            with self.assertNoLogs("qsentry.app", "WARNING"):
                p = build(video_config(transport_slots=16, sample_fps=2), Path(d))
            run(p)


class PauseApiTests(unittest.TestCase):
    """P2R-48: the boundary on the sample clock reaches ChannelRules (K08)."""

    def test_at_wall_s_is_passed_through(self):
        import tempfile

        with tempfile.TemporaryDirectory(prefix="qspause") as d:
            p = build(video_config(), Path(d))
            rules = p.rules[0]
            with mock.patch.object(rules, "pause", wraps=rules.pause) as pause, \
                    mock.patch.object(rules, "resume", wraps=rules.resume) as resume:
                self.assertTrue(p.pause_rules("cam0", "ptz_moving", at_wall_s=1_800_000_010.0))
                self.assertTrue(p.resume_rules("cam0", "ptz_moving", at_wall_s=1_800_000_010.83))
                self.assertTrue(p.pause_rules("cam0"))
                self.assertTrue(p.resume_rules("cam0"))
                self.assertFalse(p.pause_rules("nope", at_wall_s=1.0))
            self.assertEqual(pause.call_args_list, [mock.call("ptz_moving", at_wall_s=1_800_000_010.0),
                                                    mock.call("operator", at_wall_s=None)])
            self.assertEqual(resume.call_args_list, [mock.call("ptz_moving", at_wall_s=1_800_000_010.83),
                                                     mock.call(None, at_wall_s=None)])
            run(p)


class FallbackRunDirTests(MultiProcessCase):
    """P2R-17: the run directory for a too deep output folder lies in the shared temporary folder
    under a computable name: it is created private, and a planted one is refused before any socket,
    lock file or segment exists."""

    def setUp(self):
        super().setUp()
        self.base = self.out / "tmp"
        self.base.mkdir()
        self.deep = self.out / ("d" * 100) / "out"
        run_dir = (self.deep / "run").resolve()
        tag = hashlib.sha256(str(run_dir).encode()).hexdigest()[:12]
        self.fallback = self.base / f"qsentry-{os.getuid()}-{tag}"
        # The fallback lies below the test's temporary folder: with a long TMPDIR its socket path itself
        # exceeds the Unix limit, and the pipeline refuses it for that reason before any check here.
        socket_path = self.fallback / "infer.sock"
        if len(os.fsencode(str(socket_path))) > 107:
            self.tmp.cleanup()  # tearDown does not run after a skip in setUp
            self.skipTest(f"TMPDIR too long for this test: {socket_path} is longer than 107 bytes "
                          "(use a shorter TMPDIR)")

    def build(self) -> Pipeline:
        raw = {"pipeline": {"mode": "video", "ingest_workers": 1},
               "channels": [{"id": "cam0", "url": PEOPLE, "pacing": "asap"}]}
        with mock.patch("qsentry.app.tempfile.gettempdir", return_value=str(self.base)):
            return build(raw, self.deep)

    def test_planted_fallback_dirs_are_refused(self):
        self.fallback.mkdir()
        self.fallback.chmod(0o777)
        with self.assertRaisesRegex(ShmTransportError, "pipeline.run_dir"):
            self.build()
        self.assertEqual(list(self.fallback.iterdir()), [])  # no infer.sock.lock, no socket
        self.fallback.rmdir()
        target = self.base / "elsewhere"
        target.mkdir(mode=0o700)
        self.fallback.symlink_to(target)
        with self.assertRaisesRegex(ShmTransportError, "not a directory"):
            self.build()
        self.assertEqual(list(target.iterdir()), [])

    def test_fallback_dir_is_created_private(self):
        modes: list[int] = []

        def during(p):
            self.register(p)
            self.assertEqual(p.run_dir, self.fallback)
            modes.append(stat.S_IMODE(os.lstat(self.fallback).st_mode))

        status = run(self.build(), during=during)
        self.assertEqual(modes[0] & 0o077, 0, oct(modes[0]))  # created 0700
        self.assertEqual(channel(status, "cam0")["samples"], 40)
        self.assertFalse(self.fallback.exists())  # removed at stop
        self.assertEqual(self.own_segments(), [])


if __name__ == "__main__":
    unittest.main()
