"""Integration-step tests of the P2 fix round: behaviour that only the code of several lanes
together gives, so no single lane could run these.

* IT-1 (contract K01, P2R-07; lanes IB, MB1a, MB1b, E1b): video-clock runs of
  configs/example_rules.yaml on a file with a forward PTS gap and on a TS file whose PTS jump back
  give the same per-channel outputs and media with 2 and with 64 transport slots (how far ingest
  runs ahead of the emit thread), and every snapshot and clip comes from its alarm's own timeline.
* IT-2 (K04, P2R-21; MB1a, E1b): an EventProcessor with a real live MediaWorker (default queue)
  and an 80-alarm burst ends with every snapshot COMPLETE through the resubmission of FULL
  refusals.
* P2R-12 (K11, K12; I1a, E1b): with the real EventLog whose events.jsonl write hangs, the
  incident layer's stats() and stats_all() answer at once, live and video-clock (back-pressure).
* P2R-05 / C064 (K07; E1a, V1): a second person entering an occupied zone under the default
  ID-free trigger, through the real tracker, rules, incident layer and evaluation: an FN explained
  by merging (missed_suppressed 1).
* P2R-38 (K05; MB1b, E1b): a damaged AVCC packet inside a clip window gives a clip that is not
  FAILED and a media line with ``malformed_packets``.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import av
import numpy as np
import yaml

from tests import ROOT
from tests.integration.helpers import CLIPS, MANIFEST
from tests.unit.test_media_helpers import FakeChannel, demux, ring_packets
from qsentry.app import Pipeline
from qsentry.common.config import parse_config
from qsentry.common.event_types import Candidate, RuleOutput, RuleState, RuleType, Trigger
from qsentry.common.types import Detections
from qsentry.eval import build_report, evaluate, read_run
from qsentry.eval.gt import parse_gt
from qsentry.events import EventLog, EventProcessor, EventsConfig, make_context
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker
from qsentry.rules import ChannelRules, parse_channel_rules, parse_schedules
from qsentry.track import ChannelTracker, TrackerConfig

IPPP = CLIPS / "people_720p25_ippp.mp4"
EXAMPLE = ROOT / "configs/example_rules.yaml"
ORIGIN_NS = 1_795_651_200_000_000_000  # 2026-11-26T00:00:00Z
CTX = {"model_id": "m@1", "model_sha256": "a" * 64, "precision": "f32", "config_sha256": "b" * 64,
       "wall_of": lambda ns: int(ns) + ORIGIN_NS}


# ---------------------------------------------------------------------------------- test inputs
def _source_packets() -> tuple[Fraction, list[tuple[int, int, bool, bytes, int]]]:
    """(time base, [(pts, dts, keyframe, data, duration)]) of the IPPP people clip, decode order."""
    with av.open(str(IPPP)) as src:
        s = src.streams.video[0]
        return s.time_base, [(p.pts, p.dts, bool(p.is_keyframe), bytes(p), p.duration)
                             for p in src.demux(s) if p.size]


def _mux(dst: Path, fmt: str, packets) -> None:
    tb, _ = _source_packets()
    with av.open(str(IPPP)) as src, av.open(str(dst), "w", format=fmt) as out:
        o = out.add_stream_from_template(src.streams.video[0])
        for pts, dts, key, data, dur in packets:
            q = av.Packet(data)
            q.stream = o
            q.time_base = tb
            q.pts, q.dts, q.duration, q.is_keyframe = pts, dts, dur, key
            out.mux(q)


def make_gap_file(dst: Path, gap_s: float = 10.0) -> Path:
    """The clip twice by stream copy, the second pass starting ``gap_s`` after the first ends: a
    forward PTS jump beyond the packet ring's 5 s, so the ring starts a new timeline generation."""
    tb, packets = _source_packets()
    span = max(p[0] for p in packets) - min(p[0] for p in packets) + packets[0][4] + int(round(gap_s / tb))
    _mux(dst, "mp4", [(pts + k * span, dts + k * span, key, data, dur)
                      for k in range(2) for pts, dts, key, data, dur in packets])
    return dst


def make_backjump_ts(dst: Path) -> Path:
    """MPEG-TS: the clip (0-8 s), then its four 2-s GOPs in reverse order re-timed to 0-8 s. The PTS
    jump back at 8 s, and at every media time part 2 shows another picture than part 1."""
    tb, packets = _source_packets()
    gop = int(round(2.0 / tb))
    gops: list[list] = [[] for _ in range(4)]
    for p in packets:
        gops[min(3, p[0] // gop)].append(p)
    part2 = []
    for i, g in enumerate(reversed(gops)):
        shift = i * gop - g[0][0]
        part2 += [(pts + shift, dts + shift, key, data, dur) for pts, dts, key, data, dur in g]
    blobs = []
    for k, pk in enumerate((packets, part2)):
        part = dst.with_name(f"{dst.stem}.part{k}.ts")
        _mux(part, "mpegts", pk)
        blobs.append(part.read_bytes())
        part.unlink()
    dst.write_bytes(b"".join(blobs))
    return dst


def damaged_copy(dst: Path, index: int = 120) -> Path:
    """The clip with packet ``index`` (a P-frame at 4.8 s) given a second NAL length past the packet."""
    data = bytearray(IPPP.read_bytes())
    with av.open(str(IPPP)) as c:
        s = c.streams.video[0]
        layout = [(p.pos, p.size) for p in c.demux(s) if p.size]
    pos, size = layout[index]
    first = int.from_bytes(data[pos:pos + 4], "big")
    assert 4 + first + 4 <= size, "the packet has a second NAL unit"
    data[pos + 4 + first:pos + 8 + first] = b"\xff\xff\xff\xff"
    dst.write_bytes(bytes(data))
    return dst


def example_config(url: Path, out: Path, **pipeline) -> dict:
    raw = yaml.safe_load(EXAMPLE.read_text())
    raw["channels"][0]["url"] = str(url)
    raw["output"] = {"dir": str(out), "status_interval_s": 0}
    raw["model"] = {"manifest": MANIFEST}
    raw["media"]["min_free_mb"] = 0
    raw["pipeline"].update(pipeline)
    return raw


def run(raw: dict) -> dict:
    p = Pipeline(parse_config(raw, base_dir=EXAMPLE.parent))
    p.start()
    try:
        p.wait()
    finally:
        p.stop()
    return p.status()


def lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def media_files(out: Path) -> dict[str, str]:
    root = out / "media"
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.suffix in (".jpg", ".mp4")}


def timelines(results: list[dict]) -> tuple[dict[int, int], dict[int, tuple[float, float]]]:
    """seq -> timeline index (a new one at every PTS jump back or of more than 5 s forward) and
    timeline index -> (first, last) sample time, from results.jsonl."""
    of, span, k, last = {}, {}, 0, None
    for r in sorted(results, key=lambda r: r["seq"]):
        if last is not None and (r["t"] < last - 1.0 or r["t"] > last + 5.0):
            k += 1
        of[r["seq"]] = k
        lo, hi = span.get(k, (r["t"], r["t"]))
        span[k] = (min(lo, r["t"]), max(hi, r["t"]))
        last = r["t"]
    return of, span


def thumbnails(path: Path) -> dict[tuple[int, float], np.ndarray]:
    """(timeline index, frame time) -> grey 320x180 image of every frame of ``path``."""
    out, k, last = {}, 0, None
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        for f in c.decode(s):
            if f.pts is None:
                continue
            t = round(float(f.pts * s.time_base), 3)
            if last is not None and t < last - 1.0:
                k += 1
            last = t
            out[(k, t)] = f.reformat(width=320, height=180, format="gray").to_ndarray().astype(np.float32)
    return out


def thumbnail_of_jpeg(path: Path) -> np.ndarray:
    with av.open(str(path)) as c:
        f = next(c.decode(video=0))
        return f.reformat(width=320, height=180, format="gray").to_ndarray().astype(np.float32)


# ---------------------------------------------------------------------------------- IT-1
class TimelineGenerationTests(unittest.TestCase):
    """IT-1 (K01, P2R-07): video-clock media near a PTS jump depend on the PTS only. The same
    file runs once with 2 transport slots and once with 64 slots and an emit thread slowed by
    0.1 s per sample, so that ingest is close behind in the first run and as far ahead as it may
    be in the second (past the jump when the first alarms' media are requested). Both runs give
    byte-identical results, candidates and events and the same media files; no media line is
    FAILED and each lies on its alarm's own timeline, and each snapshot shows its own timeline's
    picture. Before the fix the clip of the t=6 alarm, whose window crosses the jump, was FAILED
    ('stream restarted'), and requests made after ingest had crossed the jump were cut from the
    other timeline or failed, depending on the lead."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def runs(self, src: Path) -> dict[int, Path]:
        outs = {}
        process = EventProcessor.process

        def slow(proc, out, context=None):  # the emit thread behind: ingest runs ahead up to its bound
            time.sleep(0.1)
            return process(proc, out, context)

        for slots in (2, 64):
            out = self.dir / f"{src.stem}-{slots}"
            raw = example_config(src, out, transport_slots=slots)
            if slots == 64:
                with mock.patch.object(EventProcessor, "process", slow):
                    run(raw)
            else:
                run(raw)
            outs[slots] = out
        return outs

    def check_crossing(self, rows) -> None:
        """The scenario: a clip whose requested window runs past the end of its timeline."""
        self.assertTrue(any(m["media"] == "clip" and (m.get("requested_end_t") or 0.0) > hi + 1.0
                            for m, _k, (_lo, hi) in rows), [m for m, _, _ in rows])

    def check_same(self, outs: dict[int, Path]) -> None:
        a, b = outs[2], outs[64]
        for name in ("events.jsonl", "candidates.jsonl", "results.jsonl"):
            self.assertEqual((a / name).read_bytes(), (b / name).read_bytes(), name)
        self.assertEqual(media_files(a), media_files(b))
        files = media_files(a)
        for m in (e for e in lines(a / "events.jsonl") if e["kind"] == "media" and e["sha256"]):
            self.assertEqual(files.get(m["path"]), m["sha256"], m)  # the line names the bytes on disk

    def media_by_timeline(self, out: Path) -> list[tuple[dict, int, tuple[float, float]]]:
        """(final media line, its alarm's evidence timeline, that timeline's time span)."""
        of, span = timelines(lines(out / "results.jsonl"))
        events = lines(out / "events.jsonl")
        first = {e["event_id"]: e for e in events if e["kind"] == "alarm" and e["notify"] == "first"}
        out_rows = []
        for m in events:
            if m["kind"] != "media" or m["state"] == "generating":
                continue
            k = of[first[m["event_id"]]["evidence_seq"]]
            out_rows.append((m, k, span[k]))
        self.assertTrue(out_rows)
        return out_rows

    def test_gap_file(self):
        src = make_gap_file(self.dir / "gap.mp4")
        outs = self.runs(src)
        self.check_same(outs)
        rows = self.media_by_timeline(outs[64])
        self.check_crossing(rows)
        for m, k, (lo, hi) in rows:
            self.assertIn(m["state"], ("complete", "truncated"), m)
            times = [m["start_t"], m["end_t"]] + ([m["frame_t"]] if "frame_t" in m else [])
            self.assertTrue(all(lo - 0.05 <= x <= hi + 0.25 for x in times), (m, k, lo, hi))

    def test_back_jump_ts(self):
        src = make_backjump_ts(self.dir / "backjump.ts")
        outs = self.runs(src)
        self.check_same(outs)
        rows = self.media_by_timeline(outs[64])
        self.check_crossing(rows)
        frames = thumbnails(src)
        snaps = [(m, k) for m, k, _ in rows if m["media"] == "snapshot"]
        self.assertTrue(snaps)
        for m, k in snaps:
            self.assertEqual(m["state"], "complete", m)
            img = thumbnail_of_jpeg(outs[64] / "media" / m["path"])
            t = round(m["frame_t"], 3)
            own = float(np.abs(img - frames[(k, t)]).mean())
            other = float(np.abs(img - frames[(1 - k, t)]).mean())
            self.assertLess(own, other, (m["path"], k, t, own, other))  # the picture of its own timeline
        for m, k, (lo, hi) in rows:
            self.assertIn(m["state"], ("complete", "truncated"), m)
            self.assertTrue(lo - 0.05 <= m["start_t"] <= m["end_t"] <= hi + 0.25, (m, k, lo, hi))


# ---------------------------------------------------------------------------------- IT-2
def _cand(seq: int, t: float, pts: int, k: int) -> Candidate:
    box = (20.0 + 15 * k, 100.0, 60.0 + 15 * k, 220.0)
    return Candidate(channel_id="cam1", channel_idx=0, seq=seq, pts=pts, t_s=t, rule_id="r1",
                     rule_type=RuleType.INTRUSION, zone_id=f"z{k}", trigger=Trigger.TRACK, subject=f"track:{k + 1}",
                     onset_s=t, severity=3, ruleset_id="0123456789abcdef", track_ids=(k + 1,), boxes=(box,),
                     classes=(0,), count=1, t_capture_ns=int(round(t * 1e9)), capture_source="recv")


class LiveBurstTests(unittest.TestCase):
    """IT-2 (K04, P2R-21): 80 first alarms in one sample against the live MediaWorker's default
    64-entry queue. Before the fix about 16 of them were refused for good ('skipped', refused);
    now a FULL refusal is resubmitted by later samples until the queue has room."""

    def test_burst_of_80_first_alarms_ends_with_every_snapshot_complete(self):
        with tempfile.TemporaryDirectory() as d:
            worker = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), Path(d) / "media", live=True)
            self.addCleanup(worker.close, 5.0)
            ch = FakeChannel(worker, idx=0, channel_id="cam1", keep_s=10.0)
            ch.segment(IPPP)
            ch.feed(ring_packets(IPPP))
            worker.start()
            log = EventLog(Path(d), True, flush_interval_s=3600.0)
            self.addCleanup(log.close)
            proc = EventProcessor(["cam1"], EventsConfig(max_alarms_per_hour=0, clip=False), log, worker, live=True)
            tb = float(demux(IPPP)[0].time_base)
            t0, n = 4.0, 80  # 4.0 s: a keyframe of the clip
            cands = tuple(_cand(0, t0, int(round(t0 / tb)), k) for k in range(n))
            states = (RuleState("r1", True, True, n, tuple(range(1, n + 1))),)
            proc.process(RuleOutput("cam1", 0, 0, t0, t0, True, False, cands, states), CTX)
            seq, t = 1, t0
            deadline = time.monotonic() + 60.0
            rows: list[dict] = []
            while time.monotonic() < deadline:
                log.flush()
                rows = [r for r in lines(Path(d) / "events.jsonl") if r["kind"] == "media"]
                if len(rows) >= n:
                    break
                t = round(t + 0.02, 6)
                proc.process(RuleOutput("cam1", 0, seq, t, t, True, False, (), states), CTX)
                seq += 1
                time.sleep(0.02)
            stats = proc.stats(0)
            proc.stop()
        self.assertEqual(len(rows), n)
        self.assertEqual(sorted({(r["media"], r["state"]) for r in rows}), [("snapshot", "complete")], rows[:3])
        self.assertTrue(all(r["start_t"] == t0 for r in rows), rows[:2])
        self.assertEqual((stats["media_requested"], stats["media_refused"]), (n, 0))
        self.assertGreater(stats["media_retries"], 0)  # the burst did exceed the queue


# ---------------------------------------------------------------------------------- P2R-12
class _HangingFile:
    """A file object whose write() waits for ``gate`` (a hung volume), then writes."""

    def __init__(self, fh, gate: threading.Event, entered: threading.Event) -> None:
        self._fh, self._gate, self._entered = fh, gate, entered

    def write(self, data):
        self._entered.set()
        self._gate.wait(5.0)
        return self._fh.write(data)

    def __getattr__(self, name):
        return getattr(self._fh, name)


class BlockedEventLogTests(unittest.TestCase):
    """P2R-12 (E1b handoff R1-4): the processor hands its lines over outside its lock (K12) and the
    EventLog writes on its own thread (K11), so a hung events.jsonl write never makes the status
    thread's stats()/stats_all() wait: in live mode the line is queued, in video-clock mode the emit
    thread waits for room outside the processor lock. Before the fix both waited for the write."""

    def check(self, live: bool) -> None:
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(Path(d), live, flush_interval_s=0.0)
            writer = getattr(log, "_writer", None)
            if writer is not None and not live:
                writer.max_lines = 1  # the queue is full at once: the emit thread meets back-pressure
            gate, entered = threading.Event(), threading.Event()
            self.assertIsNotNone(log.events.fh)  # the files are opened at construction
            log.events.fh = _HangingFile(log.events.fh, gate, entered)
            proc = EventProcessor(["cam1"], EventsConfig(max_alarms_per_hour=0, snapshot=False, clip=False), log,
                                  None, live=live)
            done = threading.Event()

            def emit():
                for seq in range(4):  # 5 alarms per sample: more lines than the queue holds
                    t = 1.0 + 0.2 * seq
                    cands = tuple(_cand(seq, t, int(round(t * 90000)), 5 * seq + k) for k in range(5))
                    proc.process(RuleOutput("cam1", 0, seq, t, t, True, False, cands, ()), CTX)
                done.set()

            th = threading.Thread(target=emit, name="emit", daemon=True)
            th.start()
            self.assertTrue(entered.wait(5.0), "the events.jsonl write was reached")
            time.sleep(0.3)  # the emit thread runs into the full queue (video-clock mode)
            t0 = time.monotonic()
            proc.stats(0)
            t1 = time.monotonic()
            proc.stats_all()
            t2 = time.monotonic()
            hung = not done.is_set()
            gate.set()
            th.join(10.0)
            proc.stop()
            log.close()
            alarms = [r for r in lines(Path(d) / "events.jsonl") if r["kind"] == "alarm"]
        if not live:
            self.assertTrue(hung, "the emit thread waited for room while the write hung")
        self.assertLess(t1 - t0, 0.05, "stats(0) waited for the hung write")
        self.assertLess(t2 - t1, 0.05, "stats_all() waited for the hung write")
        self.assertEqual(len(alarms), 20)  # nothing lost once the write went on

    def test_live(self):
        self.check(True)

    def test_video_clock_back_pressure(self):
        self.check(False)


# ---------------------------------------------------------------------------------- P2R-05
P_A = (100.0, 100.0, 200.0, 300.0)
P_B = (500.0, 100.0, 600.0, 300.0)


class _Result:
    model_id, model_sha256, precision, config_sha256 = "m@1", "a" * 64, "f32", "b" * 64

    def __init__(self, track):
        self.track = track


class _Clock:
    def wall_ns(self, ns):
        return int(ns) + ORIGIN_NS


class IdFreeNewcomerEvalTests(unittest.TestCase):
    """P2R-05 / C064 end to end (V1 handoff): the default ID-free intrusion, the real tracker, rules
    and incident layer (video-clock), then read_run and evaluate. Person A enters at 10 s, B at
    12 s, both leave at 20 s. B brings no candidate (one ID-free firing per occupancy episode), so
    B is an FN; the incident layer's update new_person line (via 'state', with B's box) explains it
    as missed because of merging. Before the fix the line had no boxes: missed_suppressed 0."""

    def test_second_person_is_missed_because_of_merging(self):
        raw = {"zones": [{"id": "z1", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}],
               "rules": [{"id": "r1", "type": "intrusion", "zone": "z1"}]}  # trigger: the default (id_free)
        rules = ChannelRules("c1", 0, parse_channel_rules(raw, parse_schedules({}), "channels[0]"))
        self.assertEqual(rules.cfg.rules[0].trigger, "id_free")
        tracker = ChannelTracker(TrackerConfig())
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(Path(d), False)
            proc = EventProcessor(["c1"], EventsConfig(snapshot=False, clip=False), log, None, live=False)
            for k in range(121):  # 0..24 s at 5 fps
                t = round(k * 0.2, 6)
                boxes = ([P_A] if 10.0 - 1e-9 <= t < 20.0 else []) + ([P_B] if 12.0 - 1e-9 <= t < 20.0 else [])
                det = Detections(np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), 0.9, np.float32),
                                 np.zeros(len(boxes), np.int16))
                report = tracker.update(det, t, int(round(t * 90000)))
                out = rules.update(seq=k, pts=int(round(t * 90000)), t_s=t, wall_s=t, src_w=1000, src_h=1000,
                                   detections=det, tracks=report, observed=True, t_capture_ns=int(round(t * 1e9)))
                proc.process(out, make_context(_Result(report), _Clock()))
            proc.stop()
            log.close()
            ev_path, c_path = Path(d) / "events.jsonl", Path(d) / "candidates.jsonl"
            events = lines(ev_path)
            gt = parse_gt({"version": 1, "clips": [{
                "channel": "c1", "duration_s": 24.0, "normal": False, "events": [
                    {"id": "A", "type": "intrusion", "zone": "z1", "t_on": 10.0, "t_off": 20.0,
                     "boxes": [{"t": 10.0, "box": list(P_A)}, {"t": 20.0, "box": list(P_A)}]},
                    {"id": "B", "type": "intrusion", "zone": "z1", "t_on": 12.0, "t_off": 20.0,
                     "boxes": [{"t": 12.0, "box": list(P_B)}, {"t": 20.0, "box": list(P_B)}]}]}]})
            report = build_report(evaluate(gt, [read_run(ev_path, c_path)]))
        self.assertEqual([e["kind"] for e in events if e["kind"] == "alarm"], ["alarm"])  # B raised none
        block = report["summary"]["types"]["intrusion"]
        self.assertEqual((block["tp"], block["fn"]), (1, 1))
        self.assertEqual(block["missed_suppressed"], 1)
        self.assertEqual(block["missed_merged_into_alarm"], 1)
        missed = {e["id"]: e.get("missed_by") for e in report["clips"][0]["events"]}
        self.assertIsNone(missed["A"])
        self.assertEqual((missed["B"]["reason"], missed["B"]["source"]), ("merged", "events"), missed["B"])


# ---------------------------------------------------------------------------------- P2R-38
class DamagedPacketPipelineTests(unittest.TestCase):
    """P2R-38 end to end (MB1b handoff): example_rules on a copy of the people clip whose P-frame
    at 4.8 s has a NAL length past its end. The clips whose window covers it are written without
    that packet (not FAILED, file kept) and their media lines say ``malformed_packets``: 1 (K05).
    Before the fix such a clip was FAILED and deleted, and media lines carried no detail keys."""

    def test_damaged_p_frame_is_skipped_and_reported(self):
        with tempfile.TemporaryDirectory() as d:
            src = damaged_copy(Path(d) / "damaged.mp4")
            out = Path(d) / "out"
            raw = example_config(src, out)
            raw["events"].update(clip_pre_s=4.0, clip_post_s=3.0)  # windows that end inside the 8 s file
            run(raw)
            clips = [e for e in lines(out / "events.jsonl")
                     if e["kind"] == "media" and e["media"] == "clip" and e["state"] != "generating"]
            files = media_files(out)
        self.assertTrue(clips)
        covering = [c for c in clips if c["start_t"] is not None and c["start_t"] <= 4.8 <= c["end_t"]]
        self.assertTrue(covering, clips)
        for c in covering:
            self.assertIn(c["state"], ("complete", "truncated"), c)
            self.assertEqual(c.get("malformed_packets"), 1, c)
            self.assertEqual(files.get(c["path"]), c["sha256"], c)
        self.assertTrue(any(c["state"] == "complete" for c in covering), covering)


if __name__ == "__main__":
    unittest.main()
