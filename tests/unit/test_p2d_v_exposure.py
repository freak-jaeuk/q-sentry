"""P2D-08: exposure of normal clips from the runs' status.json.

With ``--status`` (one status.json per events file) a normal clip's exposure is min(analysed,
declared), analysed = rules.observed / analysis_fps, anchored at start_s; hours and specificity
units come from that span. Clips analysed more than 1 s shorter than declared are listed. Without
``--status`` the declared duration is used, with a note. The status.json keys the eval reads are a
declared contract (common/event_types.EVAL_STATUS_CHANNEL_KEYS / EVAL_STATUS_RULES_KEYS).

Also pinned: the 1 s tolerance of the short-analysis list; a mapping entry that brings a normal
clip its status evidence is used (an event-free run has no lines); the note on alarms outside a
clip's span names the analysed part when ``--status`` is given; a deeply nested status.json is an
input error (exit 2); with ``--status`` the note on GT clips without lines leaves out the normal
clips that have status evidence; a clip's lines and its status evidence must come from the same run
channel (exit 2 otherwise); an ``analysis_fps`` above 1000 and a clip shorter than 1 ms are input
errors (exit 2), not an infinite FA rate.
"""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import EVAL_STATUS_CHANNEL_KEYS, EVAL_STATUS_RULES_KEYS
from tests.unit.test_eval_cli import run_cli
from tests.unit.test_eval_support import FAR, alarm_line, cand_line, clip, write_json, write_jsonl


def channel(ch: str, observed: int | None, status: str = "finished", fps: float = 5.0) -> dict:
    d = {"channel_id": ch, "status": status, "analysis_fps": fps, "samples": observed or 0, "last_error": None}
    d["rules"] = None if observed is None else {"observed": observed, "paused_samples": 0, "by_rule": {}}
    return d


class _Files(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.n = 0

    def tearDown(self):
        self._tmp.cleanup()

    def status(self, *channels: dict, extra: dict | None = None) -> Path:
        self.n += 1
        return write_json(self.d / f"status{self.n}.json", {"server": {"uptime_s": 1.0}, "channels": list(channels),
                                                            **(extra or {})})

    def go(self, clips: list[dict], lines=(), *argv, events=None) -> tuple[int, dict | None, str, str]:
        g = write_json(self.d / "gt.json", {"version": 1, "clips": clips})
        if events is None:
            events = [write_jsonl(self.d / "events.jsonl", list(lines))]
        out = self.d / "report.json"
        if out.exists():
            out.unlink()
        code, text, err = run_cli("--gt", g, "--events", *events, "--out", out, *argv)
        return code, (json.loads(out.read_text()) if out.exists() else None), text, err


class StatusExposureTests(_Files):
    def test_a_half_analysed_clip_counts_its_analysed_part(self):
        # the C088 product run: the truncated copy ran to 'finished' with 21 observed samples at 5 fps
        st = self.status(channel("half", 21), channel("full", 40))
        code, r, text, err = self.go([clip("half", duration_s=8.0), clip("full", duration_s=8.0)], [], "--status", st)
        self.assertEqual(code, 0, err)
        n = r["summary"]["normal"]
        self.assertAlmostEqual(n["hours"], (4.2 + 8.0) / 3600.0, places=6)
        self.assertEqual(n["units"], 2)
        clips = {c["channel"]: c for c in r["clips"]}
        self.assertEqual((clips["half"]["exposure_s"], clips["half"]["analysed_s"], clips["half"]["channel_status"]),
                         (4.2, 4.2, "finished"))
        self.assertEqual((clips["full"]["exposure_s"], clips["full"]["analysed_s"]), (8.0, 8.0))
        inputs = r["inputs"]
        self.assertEqual(inputs["exposure"], "status")
        self.assertEqual(inputs["clips_short_analysis"], [{"clip": "half", "declared_s": 8.0, "analysed_s": 4.2}])
        self.assertEqual(inputs["normal_channels_not_finished"], [])
        self.assertEqual(inputs["status_files"],
                         [{"run": 1, "path": str(st), "sha256": hashlib.sha256(st.read_bytes()).hexdigest()}])
        self.assertIn("half", next(x for x in text.splitlines() if "analysed" in x and x.startswith("note:")))

    def test_units_and_ignore_spans_come_from_the_analysed_span(self):
        # 600 s declared, 300 s analysed from start_s 100: units of [100, 400); the span [350, 500]
        # is clipped to [350, 400] and drops the last unit
        c = clip("n1", duration_s=600.0, start_s=100.0, ignore=[{"t0": 350.0, "t1": 500.0, "note": "review"}])
        code, r, _, err = self.go([c], [alarm_line(150.0, ch="n1", boxes=[FAR])], "--status",
                                   self.status(channel("n1", 1500)))
        self.assertEqual(code, 0, err)
        n = r["summary"]["normal"]
        self.assertEqual((n["units"], n["units_with_alarm"], n["fp"]), (4, 1, 1))
        self.assertAlmostEqual(n["hours"], 250.0 / 3600.0, places=6)
        self.assertEqual(r["clips"][0]["exposure_s"], 300.0)

    def test_analysed_longer_than_declared_is_capped(self):
        code, r, _, err = self.go([clip("n1", duration_s=60.0)], [], "--status", self.status(channel("n1", 400)))
        self.assertEqual(code, 0, err)
        self.assertEqual((r["clips"][0]["exposure_s"], r["clips"][0]["analysed_s"]), (60.0, 80.0))
        self.assertEqual(r["inputs"]["clips_short_analysis"], [])

    def test_no_evidence_gives_no_hours(self):
        # n2 has no status entry, n3 runs no rules (rules null): both 0 s, listed; false alarms still count
        st = self.status(channel("n1", 300), channel("n3", None))
        clips = [clip("n1"), clip("n2"), clip("n3")]
        code, r, text, err = self.go(clips, [alarm_line(10.0, ch="n2", boxes=[FAR])], "--status", st)
        self.assertEqual(code, 0, err)
        n = r["summary"]["normal"]
        self.assertEqual((n["hours"], n["units"], n["fp"], n["units_with_alarm"]), (round(60.0 / 3600.0, 6), 1, 1, 0))
        self.assertEqual(r["inputs"]["clips_short_analysis"],
                         [{"clip": "n2", "declared_s": 60.0, "analysed_s": None},
                          {"clip": "n3", "declared_s": 60.0, "analysed_s": 0.0}])
        self.assertEqual(r["inputs"]["normal_channels_not_finished"], [{"clip": "n2", "status": None}])
        by = {c["channel"]: c for c in r["clips"]}
        self.assertEqual((by["n2"]["exposure_s"], by["n2"]["analysed_s"], by["n2"]["channel_status"]), (0.0, None, None))
        self.assertEqual((by["n3"]["exposure_s"], by["n3"]["analysed_s"], by["n3"]["channel_status"]),
                         (0.0, 0.0, "finished"))

    def test_mapping_like_lines(self):
        a = write_jsonl(self.d / "a.jsonl", [])
        b = write_jsonl(self.d / "b.jsonl", [alarm_line(5.0, ch="cam01", boxes=[FAR])])
        s1, s2 = self.status(channel("cam01", 100)), self.status(channel("cam01", 200))
        clips = [clip("A", duration_s=60.0), clip("B", duration_s=60.0)]
        code, r, _, err = self.go(clips, (), "--status", s1, s2, "--map", "1:cam01=A", "2:cam01=B", events=[a, b])
        self.assertEqual(code, 0, err)
        by = {c["channel"]: c for c in r["clips"]}
        self.assertEqual((by["A"]["analysed_s"], by["B"]["analysed_s"]), (20.0, 40.0))
        self.assertEqual([x["run"] for x in r["inputs"]["status_files"]], [1, 2])
        # an unqualified map sends both runs' cam01 to A: several runs claim it
        code, r, text, err = self.go(clips, (), "--status", s1, s2, "--map", "cam01=A", "--allow-unmapped",
                                      events=[a, a])
        self.assertEqual((code, text), (2, ""))
        self.assertIn("clip A has status evidence from several runs; give --map", err)

    def test_lines_and_status_evidence_of_a_clip_come_from_one_run(self):
        # Run 1 has a false alarm on camera1 but no camera1 in its status.json; run 2's status.json
        # has camera1 finished after 100 h. Combined, run 1's alarm would be divided by run 2's hours
        a = write_jsonl(self.d / "a.jsonl", [alarm_line(5.0, ch="camera1", boxes=[FAR])])
        b = write_jsonl(self.d / "b.jsonl", [])
        s1, s2 = self.status(), self.status(channel("camera1", 100 * 3600 * 5))
        clips = [clip("camera1", duration_s=100 * 3600.0)]
        code, r, text, err = self.go(clips, (), "--status", s1, s2, events=[a, b])
        self.assertEqual((code, text, r), (2, "", None), err)
        self.assertIn("clip camera1 has its lines from run 1 channel 'camera1' but its status evidence from run 2 "
                      "channel 'camera1'; give each run's status.json in the same order as its events file, or use "
                      "--map", err)
        # the status files in the order of their events files: one run, accepted
        code, r, _, err = self.go(clips, (), "--status", s2, s1, events=[a, b])
        self.assertEqual(code, 0, err)
        self.assertEqual((r["clips"][0]["analysed_s"], r["summary"]["normal"]["fp"]), (360000.0, 1))

    def test_lines_and_status_evidence_of_a_clip_come_from_one_run_channel(self):
        # One run, two run channels mapped to clip X: the alarm is on camA, the status.json lists
        # camB but not camA. camB's 100 h must not be paired with camA's alarm
        a = write_jsonl(self.d / "a.jsonl", [alarm_line(5.0, ch="camA", boxes=[FAR])])
        st = self.status(channel("camB", 100 * 3600 * 5))
        clips = [clip("X", duration_s=100 * 3600.0)]
        code, r, text, err = self.go(clips, (), "--status", st, "--map", "1:camA=X", "1:camB=X", events=[a])
        self.assertEqual((code, text, r), (2, "", None), err)
        self.assertIn("clip X has its lines from run 1 channel 'camA' but its status evidence from run 1 channel "
                      "'camB'; give each run's status.json in the same order as its events file, or use --map", err)

    def test_valid_runs_keep_their_status_evidence(self):
        # Inputs where a clip's lines and its status entry come from the same run channel
        n1, n2 = (write_jsonl(self.d / f"{ch}.jsonl", [alarm_line(5.0, ch=ch, boxes=[FAR])]) for ch in ("n1", "n2"))
        empty = write_jsonl(self.d / "empty.jsonl", [])
        late = write_jsonl(self.d / "late.jsonl", [alarm_line(5.0, ch="cam01", boxes=[FAR])])
        cands = write_jsonl(self.d / "cands.jsonl", [cand_line(5.0, ch="n1", boxes=[FAR])])
        cases = {
            # one clip per run, each under its own channel id
            "same ids": ([clip("n1"), clip("n2")], ["--status", self.status(channel("n1", 300)),
                                                    self.status(channel("n2", 150))], [n1, n2], [60.0, 30.0]),
            # an unqualified --map, lines only in run 2
            "unqualified map": ([clip("A")], ["--status", self.status(channel("other", 300)),
                                              self.status(channel("cam01", 150)), "--map", "cam01=A"],
                                [empty, late], [30.0]),
            # a run whose only line for the clip is a suppressed candidate
            "candidates only": ([clip("n1")], ["--status", self.status(channel("n1", 300)), "--candidates", cands],
                                [empty], [60.0]),
        }
        for name, (clips, argv, events, analysed) in cases.items():
            with self.subTest(name):
                code, r, _, err = self.go(clips, (), *argv, events=events)
                self.assertEqual(code, 0, err)
                self.assertEqual([c["analysed_s"] for c in r["clips"]], analysed)

    def test_a_clip_shorter_than_a_millisecond_is_an_input_error(self):
        # 1e-310 s and one false alarm made the FA rate infinite, and the report could not be written
        lines = [alarm_line(0.0, ch="n1", boxes=[FAR])]
        code, r, text, err = self.go([clip("n1", duration_s=1e-310)], lines)
        self.assertEqual((code, text, r), (2, "", None), err)
        self.assertIn("clips[0].duration_s: must be > 0 (at least 0.001 s) and at most 1e+09 s (clip n1)", err)
        code, r, _, err = self.go([clip("n1", duration_s=0.001)], lines)
        self.assertEqual(code, 0, err)
        self.assertEqual((r["summary"]["normal"]["fp"], r["clips"][0]["exposure_s"]), (1, 0.001))
        from qsentry.eval.gt import MIN_DURATION_S
        self.assertEqual(MIN_DURATION_S, 0.001)

    def test_the_short_analysis_tolerance_is_one_second(self):
        # 8 s clips analysed 6.8 s, 7.0 s and 7.2 s (34, 35, 36 samples at 5 fps): only the first
        # is more than 1 s short
        st = self.status(channel("a", 34), channel("b", 35), channel("c", 36))
        clips = [clip(ch, duration_s=8.0) for ch in ("a", "b", "c")]
        code, r, _, err = self.go(clips, [], "--status", st)
        self.assertEqual(code, 0, err)
        self.assertEqual(r["inputs"]["clips_short_analysis"], [{"clip": "a", "declared_s": 8.0, "analysed_s": 6.8}])
        self.assertEqual([c["exposure_s"] for c in r["clips"]], [6.8, 7.0, 7.2])

    def test_a_mapping_used_only_by_status_evidence_is_used(self):
        # The event-free split workflow: one-clip runs without lines, mapped per run
        a, b = write_jsonl(self.d / "a.jsonl", []), write_jsonl(self.d / "b.jsonl", [])
        s1, s2 = self.status(channel("cam01", 300)), self.status(channel("cam01", 150))
        clips = [clip("A"), clip("B")]
        code, r, text, err = self.go(clips, (), "--status", s1, s2, "--map", "1:cam01=A", "2:cam01=B", events=[a, b])
        self.assertEqual(code, 0, err)
        self.assertEqual([c["analysed_s"] for c in r["clips"]], [60.0, 30.0])
        self.assertEqual(r["inputs"]["unused_mapping"], [])
        self.assertNotIn("mapping entries", text)
        # an entry that brings neither lines nor evidence is still listed
        code, r, text, err = self.go(clips, (), "--status", s1, s2, "--map", "1:cam01=A", "2:cam01=B", "1:cam09=B",
                                      events=[a, b])
        self.assertEqual(code, 0, err)
        self.assertEqual(r["inputs"]["unused_mapping"], ["1:cam09=B"])
        self.assertIn("note: mapping entries without lines or status evidence: 1:cam09=B", text.splitlines())

    def test_the_outside_span_note_names_the_span_in_use(self):
        lines = [alarm_line(100.0, ch="n1", boxes=[FAR])]  # 40 s after the end of a 60 s clip
        code, r, text, err = self.go([clip("n1")], lines, "--status", self.status(channel("n1", 300)))
        self.assertEqual((code, r["inputs"]["alarms_outside_span"]), (0, [{"clip": "n1", "alarms": 1}]), err)
        self.assertIn("hours and units of normal clips use the analysed part from start_s", text)
        self.assertNotIn("use the declared span", text)
        code, r, text, err = self.go([clip("n1")], lines)
        self.assertEqual(code, 0, err)
        self.assertIn("(check duration_s and start_s; hours and units use the declared span)", text)

    def test_the_no_lines_note_leaves_out_normal_clips_with_status_evidence(self):
        # With --status a clean normal clip with evidence was processed (its status and
        # analysed time are checked on their own), so the 'no lines' note leaves it out; a normal
        # clip without evidence and a positive clip without lines stay listed. The report key keeps
        # every clip without lines
        positive = clip("p1", [{"id": "e", "type": "intrusion", "zone": "z1", "t_on": 1.0, "t_off": 2.0,
                                "boxes": [{"t": 1.0, "box": [0, 0, 10, 10]}]}])
        clips = [clip("n0"), clip("n1"), clip("n2"), positive]
        st = self.status(channel("n0", 300), channel("n1", 300, status="stopped"))
        code, r, text, err = self.go(clips, [], "--status", st)
        self.assertEqual(code, 0, err)
        self.assertEqual(r["inputs"]["clips_without_lines"], ["n0", "n1", "n2", "p1"])
        self.assertIn("note: 2 GT clip(s) have no lines in the runs (no alarms: check that they were processed; "
                      "normal clips with --status evidence are not listed): n2, p1", text.splitlines())
        self.assertIn("note: 2 normal clip(s) whose channel did not end 'finished': n1 stopped, n2 no evidence",
                      text.splitlines())
        # every clean normal clip has evidence: no 'no lines' note at all
        st = self.status(channel("n0", 300), channel("n1", 300))
        code, r, text, err = self.go([clip("n0"), clip("n1")], [], "--status", st)
        self.assertEqual(code, 0, err)
        self.assertEqual(r["inputs"]["clips_without_lines"], ["n0", "n1"])
        self.assertNotIn("have no lines", text)
        # without --status the note lists every clip without lines, as before
        code, r, text, err = self.go(clips, [])
        self.assertEqual(code, 0, err)
        self.assertIn("note: 4 GT clip(s) have no lines in the runs (no alarms: check that they were processed): "
                      "n0, n1, n2, p1", text.splitlines())

    def test_one_status_file_per_events_file(self):
        st = self.status(channel("n1", 300))
        code, _, text, err = self.go([clip("n1")], [], "--status", st, st)
        self.assertEqual((code, text), (2, ""))
        self.assertIn("1 events file(s) but 2 status file(s); give one status.json per events file, in the same order",
                      err)

    def test_without_status_the_declared_duration_counts_and_a_note_says_so(self):
        code, r, text, err = self.go([clip("n1", duration_s=8.0), clip("p1", [{"id": "e", "type": "intrusion",
                                       "zone": "z1", "t_on": 1.0, "t_off": 2.0,
                                       "boxes": [{"t": 1.0, "box": [0, 0, 10, 10]}]}])], [])
        self.assertEqual(code, 0, err)
        self.assertEqual(r["inputs"]["exposure"], "declared")
        self.assertEqual((r["inputs"]["status_files"], r["inputs"]["clips_short_analysis"],
                          r["inputs"]["normal_channels_not_finished"]), ([], [], []))
        by = {c["channel"]: c for c in r["clips"]}
        self.assertEqual((by["n1"]["exposure_s"], by["n1"]["analysed_s"], by["n1"]["channel_status"]), (8.0, None, None))
        self.assertNotIn("exposure_s", by["p1"])
        self.assertAlmostEqual(r["summary"]["normal"]["hours"], 8.0 / 3600.0, places=6)
        self.assertIn("note: FA/ch·h and specificity use the declared duration_s of the normal clips (no --status "
                      "given); a partly analysed clip counts in full", text)
        # no normal clip: no note
        code, r, text, err = self.go([clip("p1", [{"id": "e", "type": "intrusion", "zone": "z1", "t_on": 1.0,
                                                    "t_off": 2.0, "boxes": [{"t": 1.0, "box": [0, 0, 10, 10]}]}])], [])
        self.assertNotIn("declared duration_s", text)


class StatusReaderTests(_Files):
    def bad(self, path: Path, needle: str) -> None:
        code, _, text, err = self.go([clip("n1")], [], "--status", path)
        self.assertEqual((code, text), (2, ""), needle)
        self.assertIn(needle, err)
        self.assertIn(str(path), err)

    def test_shapes_that_are_refused(self):
        cases = [
            ([1, 2], "a JSON object"),
            ({"server": {}}, "channels"),
            ({"channels": {}}, "channels"),
            ({"channels": [5]}, "channels[0]"),
            ({"channels": [{"status": "finished", "analysis_fps": 5.0}]}, "channels[0].channel_id"),
            ({"channels": [dict(channel("n1", 3), channel_id=7)]}, "channels[0].channel_id"),
            ({"channels": [dict(channel("n1", 3), status=None)]}, "channels[0].status"),
            ({"channels": [dict(channel("n1", 3), analysis_fps=0)]}, "channels[0].analysis_fps"),
            ({"channels": [dict(channel("n1", 3), analysis_fps=True)]}, "channels[0].analysis_fps"),
            ({"channels": [dict(channel("n1", 3), analysis_fps="5")]}, "channels[0].analysis_fps"),
            ({"channels": [dict(channel("n1", 3), rules="x")]}, "channels[0].rules"),
            ({"channels": [dict(channel("n1", 3), rules={})]}, "channels[0].rules.observed"),
            ({"channels": [dict(channel("n1", 3), rules={"observed": -1})]}, "channels[0].rules.observed"),
            ({"channels": [dict(channel("n1", 3), rules={"observed": 2.0})]}, "channels[0].rules.observed"),
            ({"channels": [dict(channel("n1", 3), rules={"observed": True})]}, "channels[0].rules.observed"),
            ({"channels": [dict(channel("n1", 3), rules={"observed": 10 ** 400})]}, "channels[0].rules.observed"),
            ({"channels": [dict(channel("n1", 3), rules={"observed": 1 << 53}, analysis_fps=1e-300)]},
             "rules.observed / analysis_fps is not a finite number"),
            ({"channels": [channel("n1", 3), channel("n1", 4)]}, "channels[1].channel_id"),
        ]
        for i, (obj, needle) in enumerate(cases):
            with self.subTest(needle=needle, i=i):
                self.bad(write_json(self.d / f"bad{i}.json", obj), needle)
        p = self.d / "nan.json"
        p.write_text('{"channels": [{"channel_id": "n1", "status": "finished", "analysis_fps": NaN, "rules": null}]}')
        self.bad(p, "channels[0].analysis_fps")
        p = self.d / "text.json"
        p.write_text("{not json")
        self.bad(p, "not valid JSON")
        p = self.d / "latin.json"
        p.write_bytes(b'{"channels": [], "x": "\xff"}')
        self.bad(p, "UTF-8")

    def test_deep_nesting_is_an_input_error_not_a_crash(self):
        # json.loads raises RecursionError on deep nesting (the class of the P2D-13
        # supervisor stall); a status.json like that is an input error (exit 2), not an internal
        # error (exit 3). The GT file and an events line were caught before P2D (pins)
        deep = "[" * 200_000 + "]" * 200_000
        p = self.d / "nested.json"
        p.write_text('{"channels": ' + deep + "}")
        self.bad(p, "not valid JSON")
        g = self.d / "gt_nested.json"
        g.write_text('{"version": 1, "clips": ' + deep + "}")
        code, text, err = run_cli("--gt", g, "--events", write_jsonl(self.d / "e.jsonl", []))
        self.assertEqual((code, text), (2, ""))
        self.assertIn("is not valid JSON", err)
        e = self.d / "events_nested.jsonl"
        e.write_text('{"kind": "alarm", "x": ' + deep + "}\n")
        code, _, text, err = self.go([clip("n1")], [], events=[e])
        self.assertEqual((code, text), (2, ""))
        self.assertIn("events_nested.jsonl:1: not JSON", err)

    def test_files_that_are_refused(self):
        self.bad(self.d / "missing.json", "cannot read")
        folder = self.d / "folder"
        folder.mkdir()
        self.bad(folder, "not a regular file")
        fifo = self.d / "fifo"
        os.mkfifo(fifo)
        self.bad(fifo, "not a regular file")  # refused without waiting for a writer
        big = self.d / "big.json"
        with open(big, "wb") as f:
            f.write(b'{"channels": [], "pad": "')
            f.truncate((16 << 20) + 10)
        self.bad(big, "16 MiB")

    def test_other_keys_and_constants_elsewhere_are_ignored(self):
        p = self.d / "nan_elsewhere.json"
        p.write_text('{"server": {"x": NaN}, "channels": [{"channel_id": "n1", "status": "finished", '
                     '"analysis_fps": 5.0, "rules": {"observed": 300, "cpu_ms_max": Infinity}, "y": [1]}]}')
        code, r, _, err = self.go([clip("n1")], [], "--status", p)
        self.assertEqual(code, 0, err)
        self.assertEqual(r["clips"][0]["exposure_s"], 60.0)

    def test_an_implausible_analysis_fps_is_an_input_error(self):
        # 1e308 samples per second would leave about 1e-308 s of exposure and an infinite FA rate
        lines = [alarm_line(10.0, ch="n1", boxes=[FAR])]
        p = write_json(self.d / "fast.json", {"channels": [channel("n1", 300, fps=1e308)]})
        code, _, text, err = self.go([clip("n1")], lines, "--status", p)
        self.assertEqual((code, text), (2, ""), err)
        self.assertIn(f"status file {p}: channels[0].analysis_fps: expected a finite number > 0 and at most 1000",
                      err)
        # the product samples at 0.5..30 per second (pipeline.sample_fps): accepted
        ok = write_json(self.d / "ok.json", {"channels": [channel("n1", 300, fps=30.0)]})
        code, r, _, err = self.go([clip("n1")], lines, "--status", ok)
        self.assertEqual(code, 0, err)
        self.assertEqual((r["clips"][0]["exposure_s"], r["summary"]["normal"]["fp"]), (10.0, 1))
        from qsentry.eval.inputs import MAX_ANALYSIS_FPS, InputError, read_status
        self.assertEqual(MAX_ANALYSIS_FPS, 1000.0)
        edge = read_status(write_json(self.d / "edge.json", {"channels": [channel("n1", 300, fps=1000.0)]}))
        self.assertEqual(edge.channels[0].analysis_fps, 1000.0)
        with self.assertRaises(InputError):
            read_status(write_json(self.d / "above.json", {"channels": [channel("n1", 300, fps=1000.001)]}))

    def test_the_declared_keys_are_the_ones_read(self):
        self.assertEqual(EVAL_STATUS_CHANNEL_KEYS, ("channel_id", "status", "analysis_fps"))
        self.assertEqual(EVAL_STATUS_RULES_KEYS, ("observed",))
        from qsentry.eval import inputs
        self.assertEqual((inputs.STATUS_CHANNEL_KEYS, inputs.STATUS_RULES_KEYS),
                         (EVAL_STATUS_CHANNEL_KEYS, EVAL_STATUS_RULES_KEYS))


if __name__ == "__main__":
    unittest.main()
