"""Rules, incidents and media wired into the pipeline (no model files).

* Configuration: top-level ``schedules``, ``events`` (with ``rule_overrides``) and ``media``;
  per-channel ``zones``, ``lines`` and ``rules`` parsed with the tracker's class groups and
  ``dedup_iou``; rules that need tracks rejected with tracking off or a too short trajectory;
  ``video_start``; whole-string channel ids and huge integers.
* InferEngine: one ``ChannelRules`` per channel right after the tracker, for every result (not
  ``ok`` = ``observed`` False), wall time from the channel clock (video-clock mode: PTS at the
  clock's origin), source size from ``ResizeInfo``; its output reaches the incident layer; cost
  and pause state reach the counters (analysis state ``paused``, and back after a resume),
  results.jsonl and Prometheus.
* EventLog rotation and retention in live mode; ``qsentry bench --rules``; ``qsentry eval`` routing.
"""

import json
import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.unit.test_tracking_stage import INFO, _Detector, meta, publish
from qsentry.cli import _eval_argv, _summary, synthetic_rules
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.config import ConfigError, parse_config
from qsentry.common.event_types import RuleOutput
from qsentry.common.types import InferResult, ResultStatus
from qsentry.events import EventLog, EventProcessor, EventsConfig
from qsentry.infer.engine import InferEngine
from qsentry.metrics.counters import ChannelCounters, CounterRegistry
from qsentry.rules import ChannelRules
from qsentry.sink.jsonl import JsonlSink
from qsentry.track import TrackerConfig
from qsentry.transport.inproc import InProcTransport

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")
ZONES = [{"id": "z", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}]


def base(**channel) -> dict:
    return {"pipeline": {"mode": "video"},
            "channels": [{"id": "c0", "url": CLIP, "pacing": "asap", "zones": ZONES,
                          "rules": [{"id": "i", "type": "intrusion", "zone": "z"}], **channel}]}


class ConfigTests(unittest.TestCase):
    def test_sections_are_parsed(self):
        raw = base(lines=[{"id": "l", "points": [[0.5, 0.0], [0.5, 1.0]]}],
                   rules=[{"id": "i", "type": "intrusion", "zone": "z", "schedule": "night"},
                          {"id": "x", "type": "line_crossing", "line": "l"}])
        raw.update(schedules={"night": {"daily": ["22:00-06:00"]}}, tracker={"dedup_iou": 0.8},
                   events={"release_s": 3, "rule_overrides": {"c0/x": {"confirm_s": 0}, "i": {"clip_post_s": 5}}},
                   media={"jpeg_quality": 70})
        cfg = parse_config(raw, ROOT)
        rules = cfg.rules["c0"]
        self.assertEqual([r.id for r in rules.rules], ["i", "x"])
        self.assertEqual((rules.dedup_iou, rules.class_groups), (0.8, cfg.tracker.class_groups))
        self.assertEqual([s.id for s in rules.schedules], ["night"])
        self.assertEqual((cfg.events.release_s, cfg.media.jpeg_quality), (3.0, 70))
        self.assertEqual(cfg.event_overrides, {"c0/x": {"confirm_s": 0}, "i": {"clip_post_s": 5}})
        self.assertTrue(cfg.analysis_on and cfg.media_on)

    def test_without_rules_nothing_runs(self):
        raw = base()
        del raw["channels"][0]["zones"], raw["channels"][0]["rules"]
        cfg = parse_config(raw, ROOT)
        self.assertEqual(cfg.rules, {})
        self.assertFalse(cfg.analysis_on or cfg.media_on)
        cfg = parse_config({**base(), "events": {"enabled": False}}, ROOT)
        self.assertFalse(cfg.analysis_on)
        cfg = parse_config({**base(), "media": {"enabled": False}}, ROOT)
        self.assertTrue(cfg.analysis_on)
        self.assertFalse(cfg.media_on)
        cfg = parse_config(base(rules=[{"id": "i", "type": "intrusion", "zone": "z", "enabled": False}]), ROOT)
        self.assertFalse(cfg.analysis_on)

    def test_dedup_off_and_tracking_off(self):
        cfg = parse_config({**base(), "tracker": {"dedup_iou": 0}}, ROOT)
        self.assertIsNone(cfg.rules["c0"].dedup_iou)
        cfg = parse_config({**base(), "tracker": {"enabled": False}}, ROOT)  # ID-free intrusion needs no tracks
        self.assertIsNone(cfg.tracker)
        self.assertEqual(cfg.rules["c0"].dedup_iou, 0.9)

    def test_errors(self):
        cases = {
            "tracks": ({**base(rules=[{"id": "lo", "type": "loitering", "zone": "z"}]), "tracker": {"enabled": False}},
                       "need tracks"),
            "trajectory": ({**base(rules=[{"id": "t", "type": "intrusion", "zone": "z", "trigger": "both"}]),
                            "tracker": {"trajectory_s": 3.0}}, "trajectory_s"),
            "override rule": ({**base(), "events": {"rule_overrides": {"nope": {"release_s": 1}}}}, "no rule"),
            "override channel": ({**base(), "events": {"rule_overrides": {"c9/i": {"release_s": 1}}}}, "no rule"),
            "override key": ({**base(), "events": {"rule_overrides": {"i": {"max_alarms_per_hour": 1}}}},
                             "not overridable"),
            "schedule": (base(rules=[{"id": "i", "type": "intrusion", "zone": "z", "schedule": "night"}]), "schedule"),
            "zone": (base(rules=[{"id": "i", "type": "intrusion", "zone": "q"}]), "no zone"),
            "newline id": (base(id="c0\n"), "channels[0].id"),
            "huge": (base(ring_seconds=10**400), "out of range"),
            "nan": (base(ring_seconds=float("nan")), "finite"),
            "huge tracker": ({**base(), "tracker": {"lost_buffer_s": 10**400}}, "lost_buffer_s"),
            "video_start tz": (base(video_start="2027-01-04T21:59:00"), "UTC offset"),
            "video_start text": (base(video_start="tomorrow"), "ISO 8601"),
            "top": ({**base(), "rule": {}}, "unknown top-level"),
            "media key": ({**base(), "media": {"pre": 1}}, "unknown key"),
            # was OverflowError (on media.pre_s, a key P2D-14 removed; the same check covers the float keys)
            "media huge": ({**base(), "media": {"retention_days": 10**400}}, "media.retention_days"),
            "media removed": ({**base(), "media": {"pre_s": 10}}, "media.pre_s was removed"),
            "dedup range": ({**base(), "tracker": {"dedup_iou": 1.5}}, "dedup_iou"),
            "events value": ({**base(), "events": {"release_s": "5"}}, "events.release_s"),
        }
        for name, (raw, text) in cases.items():
            with self.subTest(name), self.assertRaises(ConfigError) as ctx:
                parse_config(raw, ROOT)
            self.assertIn(text, str(ctx.exception), name)
        live = base(video_start="2027-01-04T21:59:00+09:00")
        live["pipeline"] = {"mode": "live"}
        live["channels"][0].update(pacing="realtime")
        with self.assertRaises(ConfigError):
            parse_config(live, ROOT)

    def test_video_start(self):
        cfg = parse_config(base(video_start="2027-01-04T21:59:00+09:00"), ROOT)
        self.assertEqual(cfg.video_origin_ns(cfg.channels[0]), 1_799_067_540 * 10**9)  # 12:59:00Z
        self.assertEqual(cfg.video_origin_ns(parse_config(base(), ROOT).channels[0]), 0)

    def test_synthetic_bench_rules_are_valid(self):
        for n in (1, 3, 8):
            rules = synthetic_rules(n, dwell_s=4.0)
            cfg = parse_config({"pipeline": {"mode": "video"},
                                "channels": [{"id": "b", "url": CLIP, "pacing": "asap", **rules}]}, ROOT)
            self.assertEqual(len(cfg.rules["b"].rules), 3 * n)
            self.assertEqual(len(cfg.rules["b"].zones), n)

    def test_staggered_bench_schedules_are_valid(self):
        from qsentry.cli import stagger_schedules

        schedules = stagger_schedules(3, 10.0)
        rules = synthetic_rules(2)
        channels = [{"id": f"bench{k:02d}", "url": CLIP, "loop": True, **rules,
                     "rules": [{**r, "schedule": f"bench{k:02d}"} for r in rules["rules"]]} for k in range(3)]
        cfg = parse_config({"schedules": schedules, "channels": channels}, ROOT)
        self.assertEqual(sorted(s.id for s in cfg.rules["bench02"].schedules), ["bench02"])
        self.assertEqual(len(schedules["bench00"]["daily"]), 1)

    def test_eval_command_line_routing(self):
        self.assertEqual(_eval_argv(["eval", "--gt", "g", "--window", "-2,10"]), ("INFO", ["--gt", "g", "--window", "-2,10"]))
        self.assertEqual(_eval_argv(["--log-level", "DEBUG", "eval", "-h"]), ("DEBUG", ["-h"]))
        self.assertEqual(_eval_argv(["--log-level=WARNING", "eval"]), ("WARNING", []))
        self.assertIsNone(_eval_argv(["run", "-c", "x.yaml"]))


def rules_cfg(**rule):
    raw = base(rules=[{"id": "i", "type": "intrusion", "zone": "z", **rule}])
    return parse_config(raw, ROOT).rules["c0"]


class _Recorder(ChannelRules):
    """ChannelRules that records the arguments of every update."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.calls: list[dict] = []

    def update(self, **kw) -> RuleOutput:
        self.calls.append(kw)
        return super().update(**kw)


class EngineTests(unittest.TestCase):
    def run_engine(self, items, live=False, clock=None, rules=None, events=None, sinks=None, tracker=TrackerConfig()):
        clock = clock or (LiveClock() if live else VideoClock())
        tr = InProcTransport((8, 8, 3), 16)
        counters = [ChannelCounters("c0")]
        emitted: list[InferResult] = []
        det = _Detector(clock, fail={m.seq for kind, m in items if kind == "error"})
        eng = InferEngine(tr, det, [clock], counters, live=live, sinks=[emitted.append] + (sinks or []),
                          tracker_config=tracker, rules=rules, events=events)
        for kind, m in items:
            if kind == "drop":
                tr.publish_drop(m)
            else:
                publish(tr, m)
        eng.start()
        deadline = time.monotonic() + 5
        while len(emitted) < len(items) and time.monotonic() < deadline:
            time.sleep(0.01)
        eng.stop(timeout_s=5)
        return eng, counters[0], emitted

    def test_rules_see_every_result_with_clock_wall_time(self):
        clock = VideoClock(origin_wall_ns=1_799_067_540 * 10**9)
        rules = _Recorder("c0", 0, rules_cfg())
        items = [("ok", meta(0)), ("ok", meta(1)), ("drop", meta(2)), ("error", meta(3)), ("ok", meta(4))]
        eng, c, emitted = self.run_engine(items, clock=clock, rules=[rules])
        self.assertEqual([k["seq"] for k in rules.calls], [0, 1, 2, 3, 4])
        self.assertEqual([k["observed"] for k in rules.calls], [True, True, False, False, True])
        self.assertTrue(all(k["detections"] is None and k["tracks"] is None for k in rules.calls if not k["observed"]))
        self.assertTrue(all(k["tracks"] is not None for k in rules.calls if k["observed"]))  # after the tracker
        for k in rules.calls:
            self.assertEqual((k["src_w"], k["src_h"]), (INFO.src_w, INFO.src_h))
            self.assertAlmostEqual(k["wall_s"], 1_799_067_540 + k["t_s"], places=6)  # video: PTS at the origin
        self.assertTrue(all(isinstance(r.rules, RuleOutput) and r.rules_ms is not None for r in emitted))
        self.assertEqual(c.snapshot()["rules_ms"]["n"], 5)
        self.assertEqual(eng.rules_status(0)["updates"], 5)
        self.assertEqual(eng.emitted_seq(0), 4)

    def test_live_wall_time_is_the_capture_time(self):
        clock = LiveClock()
        rules = _Recorder("c0", 0, rules_cfg())
        now = clock.now_ns()
        self.run_engine([("ok", meta(0, t_recv_ns=now))], live=True, clock=clock, rules=[rules])
        self.assertAlmostEqual(rules.calls[0]["wall_s"], clock.wall_ns(now) / 1e9, places=3)
        self.assertEqual(rules.calls[0]["t_capture_ns"], now)

    def test_events_get_the_rule_output_and_write_candidates(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False)
            events = EventProcessor(["c0"], EventsConfig(), log, live=False)
            rules = ChannelRules("c0", 0, rules_cfg())
            items = [("ok", meta(i)) for i in range(6)]
            _, c, _ = self.run_engine(items, rules=[rules], events=events)
            events.stop()
            log.close()
            cands = [json.loads(x) for x in (Path(d) / "candidates.jsonl").read_text().splitlines()]
            alarms = [json.loads(x) for x in (Path(d) / "events.jsonl").read_text().splitlines()]
            self.assertEqual([x["rule"] for x in cands], ["i"])  # 2 of 3 samples: fires at seq 1
            self.assertEqual((cands[0]["seq"], cands[0]["model"]), (1, "stand-in@0"))
            # No media service here: both requests of the first alarm are refused and recorded as skipped.
            self.assertEqual([a["kind"] for a in alarms], ["alarm", "end", "media", "media"])
            self.assertEqual([a["state"] for a in alarms[2:]], ["skipped", "skipped"])
            self.assertEqual(events.stats(0)["samples"], 6)
            self.assertEqual(c.snapshot()["events_ms"]["n"], 6)

    def test_channels_without_rules_and_a_failing_rule_engine(self):
        eng, c, emitted = self.run_engine([("ok", meta(0))], rules=[None])
        self.assertIsNone(eng.rules)
        self.assertIsNone(emitted[0].rules)
        self.assertNotIn("rules_ms", c.snapshot())

        class Broken(ChannelRules):
            def update(self, **kw):
                raise RuntimeError("bug")

        with self.assertLogs("qsentry.infer.engine", level="ERROR"):
            eng, c, emitted = self.run_engine([("ok", meta(0)), ("ok", meta(1))], rules=[Broken("c0", 0, rules_cfg())])
        self.assertEqual((len(emitted), eng.rules_errors), (2, 2))  # results still flow

    def test_pause_state_reaches_counters_and_prometheus(self):
        rules = ChannelRules("c0", 0, rules_cfg())
        rules.pause("tamper")
        _, c, emitted = self.run_engine([("ok", meta(0)), ("ok", meta(1))], live=True, rules=[rules])
        self.assertTrue(all(r.rules.paused for r in emitted))
        self.assertTrue(c.rules_paused)
        c.status, c.last_sample_ns = "streaming", time.monotonic_ns()
        self.assertEqual(c.snapshot()["analysis_state"], "paused")
        reg = CounterRegistry()
        reg._channels["c0"] = c
        text = reg.prometheus_text()
        self.assertIn('qsentry_channel_analysis_state{channel="c0",state="paused"} 1', text)
        self.assertIn('qsentry_channel_rules_ms{channel="c0",quantile="p50"}', text)

    def test_resume_on_the_emit_thread_leaves_paused(self):
        """P2R-82: a resume between two samples clears the counters' paused flag at the next one."""

        class ResumeAtOne(ChannelRules):
            def update(self, **kw):
                if kw["seq"] == 1:
                    self.resume()  # on the emit thread, before the rules see seq 1
                return super().update(**kw)

        rules = ResumeAtOne("c0", 0, rules_cfg())
        rules.pause("tamper")
        _, c, emitted = self.run_engine([("ok", meta(0)), ("ok", meta(1))], rules=[rules])
        self.assertEqual([r.rules.paused for r in emitted], [True, False])
        self.assertFalse(c.rules_paused)
        c.status, c.last_sample_ns = "streaming", time.monotonic_ns()
        self.assertEqual(c.snapshot()["analysis_state"], "normal")
        reg = CounterRegistry()
        reg._channels["c0"] = c
        self.assertIn('qsentry_channel_analysis_state{channel="c0",state="paused"} 0', reg.prometheus_text())

    def test_results_carry_rules_ms_in_live_mode(self):
        with tempfile.TemporaryDirectory() as d:
            clock = LiveClock()
            sink = JsonlSink(Path(d) / "results.jsonl", [clock], True, True)
            rules = ChannelRules("c0", 0, rules_cfg())
            self.run_engine([("ok", meta(0, t_recv_ns=clock.now_ns()))], live=True, clock=clock, rules=[rules],
                            sinks=[sink])
            sink.close()
            row = json.loads((Path(d) / "results.jsonl").read_text())
            self.assertIn("rules_ms", row["perf"])

    def test_summary_shows_alarms_and_candidates(self):
        status = {"mode": "video", "layout": "single", "elapsed_s": 1, "process_cpu_s": 1, "cpu_cores_avg": 1,
                  "allowed_cpus": 8, "model": {"model_id": "m", "precision_effective": "f32"}, "tracker": {},
                  "channels": [{**ChannelCounters("c0").snapshot(), "rules_ms": {"p50": 0.2},
                                "events": {"candidates": 7, "alarms": 3}}],
                  "events": {"totals": {"alarms": 3, "candidates": 7, "incidents_opened": 2},
                             "files": {"events": {"file": "events.jsonl"}, "candidates": {"file": "candidates.jsonl"}}}}
        text = _summary(status)
        self.assertIn("cand", text)
        self.assertIn("alarm", text)
        self.assertIn("3 alarm(s), 7 candidate(s)", text)
        row = next(x for x in text.splitlines() if x.startswith("c0"))
        self.assertEqual(row.split()[12:14], ["7", "3"])


class EventLogRotationTests(unittest.TestCase):
    def test_live_files_rotate_and_are_capped(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=True, rotate_bytes=300, retain_files=2, flush_interval_s=0)
            for i in range(40):
                log.event({"kind": "update", "n": i, "pad": "x" * 30})
                log.candidate({"ch": "c", "n": i})
            log.close()
            events = sorted(Path(d).glob("events-*.jsonl"))
            self.assertEqual(len(events), 2)  # older files deleted
            self.assertTrue(all(len(p.read_bytes()) <= 300 for p in events))
            lines = [json.loads(x) for p in events for x in p.read_text().splitlines()]
            self.assertEqual(lines[-1]["n"], 39)
            self.assertEqual([x["n"] for x in lines], sorted(x["n"] for x in lines))  # in order, no gap inside
            self.assertGreater(log.stats()["files_deleted"], 0)
            self.assertFalse((Path(d) / "events.jsonl").exists())
            self.assertTrue(sorted(Path(d).glob("candidates-*.jsonl")))

    def test_rotation_by_age_and_video_mode_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=True, rotate_s=0.05, flush_interval_s=0)
            log.event({"kind": "alarm", "n": 1})
            time.sleep(0.1)
            log.event({"kind": "alarm", "n": 2})
            log.close()
            self.assertEqual(len(list(Path(d).glob("events-*.jsonl"))), 2)
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False)  # video-clock mode: one plain pair, never rotated
            log.event({"kind": "alarm"})
            log.close()
            self.assertEqual(sorted(p.name for p in Path(d).iterdir()), ["candidates.jsonl", "events.jsonl"])


if __name__ == "__main__":
    unittest.main()
