"""The gates of the evaluation (decisions P2D-06, P2D-07, P2D-08).

* P2D-06: the all-types FA/ch·h total is a gate (``gates.fa["all"]``, in ``any_fail``); the
  per-type FA gates stay and specificity stays per type. ``--types`` gives a configured type a row
  and an FA verdict although it has no data.
* P2D-07: AC5 counts positive clips; its gate has three states: 'fail' only when a point
  estimate misses its target, 'insufficient' when a Wilson lower bound or the sample clause (67
  positive clips, 1 night IR positive clip; proposals) is unmet, else 'pass'. Hard negatives are
  'unverified'. ``--gate`` fails only on 'fail'.
* Strict mode (P2D-07, P2D-08): ``--strict`` judges exactly the gates switched on and fails on
  anything but 'pass'; the split workflow (an AC5 file and an event-free file with ``--status``) can
  pass strictly; hard negatives are never judged.
* Also pinned: the sample clause counts clips also when every clip holds two events
  and the night IR clause holds; "all" is no event type (it names the all-types total); a strict
  run that judged nothing says so.
* And: the night IR clause counts only the type's own positive clips; the
  strict rewrite of an unproven 'pass' reaches every by_condition subset; a strict run judges
  exposure only when it judges an FA or specificity gate entry (specificity without an evaluated
  type has none), so a run that judges nothing passes also with --specificity-target.
"""

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import EvalConfig, build_report, format_text
from tests.unit.test_eval_cli import run_cli
from tests.unit.test_eval_support import (FAR, P1, P2, alarm, alarm_line, clip, ev, evaluate_one, person, write_json,
                                          write_jsonl)

STRICT_NOTHING = "strict: pass (no gate entry was judged: every gate is switched off or has no type)"

HOUR = 3600.0
TYPES3 = ("intrusion", "line_crossing", "loitering")


def positive_clips(n: int, hits: int, *, night_ir: int = 0, per_clip: int = 1) -> tuple[list[dict], list[dict]]:
    """``n`` clips with ``per_clip`` intrusion events each (people P1, P2 at t_on 10 and 30 s); the
    first ``hits`` clips get a matching alarm per event; the first ``night_ir`` clips are night IR."""
    clips, lines = [], []
    for i in range(n):
        ch = f"p{i:03d}"
        events = [ev(f"{ch}-e1", 10.0, 12.0, boxes=person(P1))]
        if per_clip == 2:
            events.append(ev(f"{ch}-e2", 30.0, 32.0, boxes=person(P2)))
        cond = {"time": "night_ir" if i < night_ir else "day"}
        clips.append(clip(ch, events, conditions=cond))
        if i < hits:
            lines.append(alarm_line(10.5, ch=ch, boxes=[P1]))
            if per_clip == 2:
                lines.append(alarm_line(30.5, ch=ch, boxes=[P2]))
    return clips, lines


def records(lines: list[dict]):
    """The AlarmRecords of hand-written alarm lines (for build_report without files)."""
    return [alarm(x["t"], ch=x["ch"], type=x["type"], zone=x["zone"], boxes=x["boxes"]) for x in lines]


def status_file(path: Path, entries: list[tuple[str, str, int]], fps: float = 5.0) -> Path:
    """A status.json with the keys the eval reads (channel_id, status, analysis_fps, rules.observed)."""
    chans = [{"channel_id": ch, "status": st, "analysis_fps": fps, "rules": {"observed": obs}, "samples": obs}
             for ch, st, obs in entries]
    return write_json(path, {"server": {}, "channels": chans})


class _Dir(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def cli(self, gt: dict, lines: list[dict], *argv) -> tuple[int, dict | None, str, str]:
        g = write_json(self.d / "gt.json", gt)
        events = write_jsonl(self.d / "events.jsonl", lines)
        out = self.d / "report.json"
        if out.exists():
            out.unlink()
        code, text, err = run_cli("--gt", g, "--events", events, "--out", out, *argv)
        return code, (json.loads(out.read_text()) if out.exists() else None), text, err


# ---------------------------------------------------------------------- P2D-06
class FaTotalGateTests(_Dir):
    """C086 case A: 650 event-free hours, 3 false alarms of each of 3 types. Each type reads 0.004615
    FA/ch·h (upper bound 0.011929, 'pass'); the operator gets 9 / 650 = 0.013846 (upper 0.024162),
    above the 0.0125 target. Before P2D-06, --gate exited 0."""

    def case_a(self) -> tuple[dict, list[dict]]:
        clips = [clip(f"n{i:02d}", duration_s=65 * HOUR) for i in range(10)]
        lines = [alarm_line(100.0 + j, ch=f"n{3 * k + j:02d}", type=typ, boxes=[FAR])
                 for k, typ in enumerate(TYPES3) for j in range(3)]
        return {"version": 1, "clips": clips}, lines

    def test_case_a_fails_on_the_total(self):
        gt, lines = self.case_a()
        code, r, text, err = self.cli(gt, lines, "--gate", "--ac5-gate", "none")
        self.assertNotEqual(code, 2, err)
        for typ in TYPES3:
            n = r["summary"]["types"][typ]["normal"]
            self.assertEqual((n["fp"], n["fa_per_ch_h"], n["fa_upper"], n["fa_gate"]), (3, 0.004615, 0.011929, "pass"))
        al = r["summary"]["normal"]
        self.assertEqual((al["fp"], al["fa_per_ch_h"], al["fa_upper"], al["fa_gate"]), (9, 0.013846, 0.024162, "fail"))
        self.assertEqual(r["gates"]["fa"], {"intrusion": "pass", "line_crossing": "pass", "loitering": "pass",
                                            "all": "fail"})
        self.assertEqual(list(r["gates"]["fa"]), ["intrusion", "line_crossing", "loitering", "all"])
        self.assertTrue(r["gates"]["any_fail"])
        self.assertEqual(code, 1)
        self.assertIn("FA/ch-h intrusion pass, line_crossing pass, loitering pass, all fail", text)
        self.assertIn("gates: FAIL", text)

    def test_specificity_stays_per_type(self):
        # 100 one-minute clips, one false alarm of each type on its own clip: 0.99 per type, 0.97 in
        # total. The total is reported, but only the per-type verdicts are gates (pin; as before).
        clips = [clip(f"n{i:03d}", duration_s=60.0) for i in range(100)]
        lines = [alarm_line(10.0, ch=f"n{k:03d}", type=typ, boxes=[FAR]) for k, typ in enumerate(TYPES3)]
        code, r, _, err = self.cli({"version": 1, "clips": clips}, lines, "--gate", "--ac5-gate", "none",
                                   "--fa-target", "none", "--specificity-target", "0.99")
        self.assertEqual(code, 0, err)
        self.assertEqual(r["summary"]["normal"]["specificity_gate"], "fail")
        self.assertEqual(r["gates"]["specificity"], {t: "pass" for t in TYPES3})
        self.assertNotIn("all", r["gates"]["specificity"])
        self.assertEqual(r["gates"]["fa"], {})

    def test_the_total_is_n_a_without_normal_hours(self):
        clips, lines = positive_clips(3, 3)
        r = build_report(evaluate_one(clips, records(lines)))
        self.assertEqual(r["gates"]["fa"], {"intrusion": "n/a", "all": "n/a"})
        r = build_report(evaluate_one(clips, records(lines), config=EvalConfig(fa_target=None)))
        self.assertEqual(r["gates"]["fa"], {})


class TypesOptionTests(_Dir):
    """A configured rule type without data still gets a row and an FA verdict (``--types``)."""

    def test_a_clean_event_free_file_gets_rows_and_verdicts(self):
        gt = {"version": 1, "clips": [clip("n1", duration_s=240 * HOUR)]}
        code, r, text, err = self.cli(gt, [], "--gate", "--ac5-gate", "none", "--types", "intrusion", "loitering")
        self.assertEqual(code, 0, err)
        self.assertEqual(r["config"]["types"], ["intrusion", "loitering"])
        self.assertEqual(sorted(r["summary"]["types"]), ["intrusion", "loitering"])
        for typ in ("intrusion", "loitering"):
            b = r["summary"]["types"][typ]
            self.assertEqual((b["gt_events"], b["tp"], b["fp"], b["fn"], b["gate"]["overall"]), (0, 0, 0, 0, "n/a"))
            self.assertEqual((b["normal"]["fp"], b["normal"]["hours"], b["normal"]["fa_gate"]), (0, 240.0, "pass"))
        self.assertEqual(r["gates"]["fa"], {"intrusion": "pass", "loitering": "pass", "all": "pass"})
        rows = [x.split()[0] for x in text.splitlines() if x.startswith(("intrusion", "loitering"))]
        self.assertIn("intrusion", rows)
        self.assertIn("loitering", rows)

    def test_listed_types_join_the_types_found(self):
        gt = {"version": 1, "clips": [clip("n1", duration_s=HOUR)]}
        code, r, _, err = self.cli(gt, [alarm_line(10.0, ch="n1", boxes=[FAR])], "--types", "loitering",
                                   "--types", "line_crossing", "loitering")
        self.assertEqual(code, 0, err)
        self.assertEqual(list(r["summary"]["types"]), ["intrusion", "line_crossing", "loitering"])
        self.assertEqual(r["config"]["types"], ["line_crossing", "loitering"])
        self.assertEqual(r["summary"]["types"]["intrusion"]["fp"], 1)

    def test_bad_type_keys(self):
        gt = {"version": 1, "clips": [clip("n1", duration_s=HOUR)]}
        for bad in ("Intrusion", "line-crossing", "x" * 40):
            code, _, text, err = self.cli(gt, [], "--types", bad)
            self.assertEqual((code, text), (2, ""), bad)
            self.assertIn("--types", err, bad)
        for bad in ("intrusion", ["Intrusion"], [3]):
            with self.assertRaises(ValueError, msg=bad):
                EvalConfig(types=bad)
        self.assertEqual(EvalConfig(types=["loitering", "intrusion", "loitering"]).types, ("intrusion", "loitering"))


class TotalKeyIsNoTypeTests(_Dir):
    """The name "all" names the all-types total (``gates.fa["all"]``); a type of that name would put
    its per-type verdict and the total under one key, so it is refused wherever a type is named."""

    def test_types_option_and_config(self):
        gt = {"version": 1, "clips": [clip("n1", duration_s=HOUR)]}
        code, r, text, err = self.cli(gt, [], "--types", "all")
        self.assertEqual((code, r, text), (2, None, ""))
        self.assertIn("--types 'all'", err)
        self.assertIn("other than 'all' (the all-types total)", err)
        with self.assertRaises(ValueError):
            EvalConfig(types=["intrusion", "all"])
        self.assertEqual(EvalConfig(types=["all_zones"]).types, ("all_zones",))  # only the whole key is reserved

    def test_gt_events_and_ignore_spans(self):
        bad_event = {"version": 1, "clips": [clip("c1", [ev("e1", 10.0, type="all")])]}
        code, _, text, err = self.cli(bad_event, [])
        self.assertEqual((code, text), (2, ""))
        self.assertIn("clips[0].events[0].type", err)
        bad_span = {"version": 1, "clips": [clip("n1", ignore=[{"t0": 0.0, "t1": 5.0, "note": "r", "type": "all"}])]}
        code, _, text, err = self.cli(bad_span, [])
        self.assertEqual((code, text), (2, ""))
        self.assertIn("clips[0].ignore[0].type", err)

    def test_an_alarm_line_of_type_all_is_malformed(self):
        gt = {"version": 1, "clips": [clip("n1", duration_s=240 * HOUR)]}
        lines = [alarm_line(10.0, ch="n1", type="all", boxes=[FAR]) for _ in range(6)]
        code, _, text, err = self.cli(gt, lines + [alarm_line(20.0, ch="n1", boxes=[FAR])], "--types", "intrusion")
        self.assertEqual((code, text), (2, ""))
        self.assertIn("events.jsonl:1: 'type' must not be 'all'", err)
        code, r, _, err = self.cli(gt, lines + [alarm_line(20.0, ch="n1", boxes=[FAR])], "--skip-bad-lines")
        self.assertEqual(code, 0, err)
        self.assertEqual(list(r["gates"]["fa"]), ["intrusion", "all"])
        self.assertEqual((r["summary"]["normal"]["fp"], r["inputs"]["runs"][0]["bad_lines_total"]), (1, 6))


# ---------------------------------------------------------------------- P2D-07
class Ac5ThreeStateTests(unittest.TestCase):
    def block(self, n: int, hits: int, **kw):
        clips, lines = positive_clips(n, hits, **kw)
        r = build_report(evaluate_one(clips, records(lines)))
        return r["summary"]["types"]["intrusion"], r

    def test_20_of_20_is_insufficient(self):
        b, r = self.block(20, 20)
        self.assertEqual(b["recall_ci"][0], 0.838875)
        self.assertEqual(b["gate"], {"recall": "pass", "precision": "pass", "f1": "pass", "sample": "insufficient",
                                     "hard_negatives": "unverified", "overall": "insufficient"})
        self.assertEqual((b["positive_clips"], b["night_ir_positive_clips"], b["positives_ac5"]), (20, 0, False))
        self.assertEqual(r["gates"]["ac5"], {"intrusion": "insufficient"})
        self.assertFalse(r["gates"]["any_fail"])

    def test_19_and_18_of_20_are_insufficient_not_failed(self):
        for hits, recall in ((19, 0.95), (18, 0.9)):
            b, r = self.block(20, hits)
            self.assertEqual(b["recall"], recall)
            self.assertLess(b["recall_ci"][0], 0.80)
            self.assertEqual((b["gate"]["recall"], b["gate"]["overall"]), ("insufficient", "insufficient"), hits)
            self.assertFalse(r["gates"]["any_fail"], hits)

    def test_a_point_estimate_miss_stays_fail(self):
        b, r = self.block(20, 17)  # 0.85 < 0.90
        self.assertEqual((b["gate"]["recall"], b["gate"]["overall"]), ("fail", "fail"))
        self.assertTrue(r["gates"]["any_fail"])

    def test_clips_are_counted_not_events(self):
        b, r = self.block(34, 34, per_clip=2)
        self.assertEqual((b["gt_events"], b["positive_clips"], b["positives_enough"], b["positives_ac5"]),
                         (68, 34, True, False))
        self.assertEqual(b["gate"]["sample"], "insufficient")
        self.assertIn("MUST-04 AC5 asks for at least 67 positive clips per rule (at least 1 night IR); fewer: "
                      "intrusion 34 clip(s) (night IR 0)", format_text(r))

    def test_two_events_per_clip_do_not_make_the_sample(self):
        # 34 clips x 2 events, one of them night IR. Counted in GT events (68 >= 67) the
        # sample clause would pass with the night IR clause, and the gate with it (the false pass
        # P2D-07 removes); counted in clips (34 < 67) it stays 'insufficient'
        b, r = self.block(34, 34, per_clip=2, night_ir=1)
        self.assertEqual((b["gt_events"], b["positive_clips"], b["night_ir_positive_clips"]), (68, 34, 1))
        self.assertEqual(b["gate"], {"recall": "pass", "precision": "pass", "f1": "pass", "sample": "insufficient",
                                     "hard_negatives": "unverified", "overall": "insufficient"})
        self.assertEqual(r["gates"]["ac5"], {"intrusion": "insufficient"})
        self.assertIn("fewer: intrusion 34 clip(s) (night IR 1)", format_text(r))

    def test_67_clips_with_a_night_ir_clip_pass(self):
        b, r = self.block(67, 67, night_ir=1)
        self.assertEqual((b["positive_clips"], b["night_ir_positive_clips"], b["positives_ac5"]), (67, 1, True))
        self.assertEqual(b["gate"], {"recall": "pass", "precision": "pass", "f1": "pass", "sample": "pass",
                                     "hard_negatives": "unverified", "overall": "pass"})
        self.assertEqual(r["gates"]["ac5"], {"intrusion": "pass"})
        text = format_text(r)
        self.assertNotIn("AC5 asks", text)
        self.assertIn("AC5 hard negatives: unverified (the GT cannot mark them)", text)
        night = r["by_condition"]["time"]["night_ir"]["types"]["intrusion"]
        self.assertEqual((night["positive_clips"], night["night_ir_positive_clips"]), (1, 1))

    def test_without_a_night_ir_clip_it_is_insufficient(self):
        b, r = self.block(67, 67)
        self.assertEqual((b["gate"]["sample"], b["gate"]["overall"]), ("insufficient", "insufficient"))
        self.assertIn("fewer: intrusion 67 clip(s) (night IR 0)", format_text(r))

    def test_night_ir_counts_only_the_types_own_positive_clips(self):
        # 67 day intrusion positives, all detected, and one night IR clip that is no
        # intrusion positive (a normal clip, or a loitering positive with its alarm). Counted over
        # every clip, that night IR clip would satisfy the intrusion clause and give the false
        # 'pass' P2D-07 removes; counted over the type's positive clips, intrusion has none
        for extra in ("normal", "loitering"):
            with self.subTest(extra=extra):
                clips, lines = positive_clips(67, 67)
                if extra == "normal":
                    clips.append(clip("n000", conditions={"time": "night_ir"}))
                else:
                    clips.append(clip("l000", [ev("l000-e1", 10.0, 12.0, type="loitering", boxes=person(P1))],
                                      conditions={"time": "night_ir"}))
                    lines.append(alarm_line(10.5, ch="l000", type="loitering", boxes=[P1]))
                r = build_report(evaluate_one(clips, records(lines)))
                b = r["summary"]["types"]["intrusion"]
                self.assertEqual((b["tp"], b["positive_clips"], b["night_ir_positive_clips"]), (67, 67, 0))
                self.assertEqual(b["gate"], {"recall": "pass", "precision": "pass", "f1": "pass",
                                             "sample": "insufficient", "hard_negatives": "unverified",
                                             "overall": "insufficient"})
                self.assertEqual(r["gates"]["ac5"]["intrusion"], "insufficient")
                self.assertIn("fewer: intrusion 67 clip(s) (night IR 0)", format_text(r))
                if extra == "loitering":
                    lo = r["summary"]["types"]["loitering"]
                    self.assertEqual((lo["tp"], lo["positive_clips"], lo["night_ir_positive_clips"]), (1, 1, 1))
                    self.assertEqual(lo["gate"]["sample"], "insufficient")  # 1 clip < 67, its night IR clause holds

    def test_config_of_the_sample_clause(self):
        self.assertEqual(EvalConfig().ac5_night_ir_clips, 1)
        clips, lines = positive_clips(20, 20)
        cfg = EvalConfig(ac5_positives=20, ac5_night_ir_clips=0)
        b = build_report(evaluate_one(clips, records(lines), config=cfg))["summary"]["types"]["intrusion"]
        self.assertEqual(b["gate"]["overall"], "pass")
        for bad in (-1, 1.5, True, "1"):
            with self.assertRaises(ValueError, msg=bad):
                EvalConfig(ac5_night_ir_clips=bad)

    def test_the_note_has_no_night_ir_clause_when_none_is_asked(self):
        clips, lines = positive_clips(20, 20)
        r = build_report(evaluate_one(clips, records(lines), config=EvalConfig(ac5_night_ir_clips=0)))
        note = next(x for x in format_text(r).splitlines() if x.startswith("MUST-04 AC5"))
        self.assertEqual(note, "MUST-04 AC5 asks for at least 67 positive clips per rule; fewer: intrusion 20 clip(s).")


class Ac5ExitCodeTests(_Dir):
    def test_default_gate_fails_only_on_fail_and_strict_on_anything_else(self):
        for hits, gate_code in ((20, 0), (19, 0), (18, 0), (17, 1)):
            clips, lines = positive_clips(20, hits)
            code, r, _, err = self.cli({"version": 1, "clips": clips}, lines, "--gate", "--quiet")
            self.assertEqual(code, gate_code, (hits, err))
            code, r, _, err = self.cli({"version": 1, "clips": clips}, lines, "--strict", "--quiet")
            self.assertEqual(code, 1, (hits, err))
            self.assertTrue(r["gates"]["strict_fail"], hits)
            self.assertIs(r["config"]["strict"], True)

    def test_two_events_per_clip_pass_the_gate_and_fail_strict(self):
        # The 34-clip case on the command line: 'insufficient' (34 positive clips) exits 0 with --gate, 1 with --strict
        clips, lines = positive_clips(34, 34, per_clip=2, night_ir=1)
        code, r, _, err = self.cli({"version": 1, "clips": clips}, lines, "--gate", "--quiet", "--fa-target", "none")
        self.assertEqual((code, r["gates"]["ac5"]), (0, {"intrusion": "insufficient"}), err)
        code, r, _, err = self.cli({"version": 1, "clips": clips}, lines, "--strict", "--quiet", "--fa-target", "none")
        self.assertEqual((code, r["gates"]["strict_reasons"]), (1, ["AC5 intrusion insufficient"]), err)


# ---------------------------------------------------------------------- strict mode
class StrictTests(_Dir):
    def ac5_file(self, *argv):
        clips, lines = positive_clips(67, 67, night_ir=1)
        return self.cli({"version": 1, "clips": clips}, lines, "--quiet", *argv)

    def test_every_judged_gate_passes_although_hard_negatives_are_unverified(self):
        code, r, _, err = self.ac5_file("--strict", "--fa-target", "none")
        self.assertEqual(code, 0, err)
        self.assertEqual(r["summary"]["types"]["intrusion"]["gate"]["hard_negatives"], "unverified")
        self.assertEqual((r["gates"]["strict"], r["gates"]["strict_fail"], r["gates"]["strict_reasons"]),
                         (True, False, []))
        self.assertNotIn("hard", json.dumps(r["gates"]))

    def test_a_listed_type_without_positives_fails_strict_on_the_ac5_file(self):
        code, r, _, err = self.ac5_file("--strict", "--fa-target", "none", "--types", "intrusion", "loitering")
        self.assertEqual(code, 1, err)
        self.assertEqual(r["gates"]["ac5"], {"intrusion": "pass", "loitering": "n/a"})
        self.assertEqual(r["gates"]["strict_reasons"], ["AC5 loitering n/a"])

    def test_the_fa_gate_with_default_target_fails_strict_on_the_ac5_file(self):
        code, r, _, err = self.ac5_file("--strict")
        self.assertEqual(code, 1, err)
        self.assertEqual(r["gates"]["strict_reasons"], ["FA/ch-h intrusion n/a", "FA/ch-h all n/a"])
        code, r, _, err = self.ac5_file("--gate")
        self.assertEqual(code, 0, err)  # 'n/a' is no failure without --strict

    def test_strict_without_exposure_evidence(self):
        gt = {"version": 1, "clips": [clip("n000", duration_s=240 * HOUR)]}
        code, r, text, err = self.cli(gt, [], "--gate", "--ac5-gate", "none")
        self.assertEqual(code, 0, err)
        self.assertEqual(r["gates"]["fa"], {"all": "pass"})
        self.assertFalse(r["gates"]["strict"])
        self.assertIn("use the declared duration_s of the normal clips (no --status given)", text)
        code, r, text, err = self.cli(gt, [], "--strict", "--ac5-gate", "none")
        self.assertEqual(code, 1, err)
        self.assertEqual(r["gates"]["fa"], {"all": "insufficient"})  # an unproven 'pass'
        self.assertEqual(r["summary"]["normal"]["fa_gate"], "insufficient")
        self.assertEqual(r["gates"]["strict_reasons"], ["FA/ch-h all insufficient", "exposure: no --status evidence"])
        self.assertFalse(r["gates"]["any_fail"])

    def test_the_unproven_rewrite_reaches_every_condition_subset(self):
        # Without exposure evidence a strict run reads every FA and specificity 'pass' as
        # 'insufficient': the type blocks and the all-types block of the summary and of every
        # by_condition subset, not only the gates
        gt = {"version": 1, "clips": [clip("n000", duration_s=240 * HOUR, conditions={"time": "day"}),
                                      clip("n001", duration_s=240 * HOUR, conditions={"time": "night_ir"})]}
        argv = ("--ac5-gate", "none", "--types", "intrusion", "--specificity-target", "0.9")
        for mode, want in (("--gate", "pass"), ("--strict", "insufficient")):
            with self.subTest(mode=mode):
                code, r, _, err = self.cli(gt, [], mode, *argv)
                self.assertEqual(code, 0 if mode == "--gate" else 1, err)
                blocks = {"summary": r["summary"]}
                blocks.update({f"time={v}": sub for v, sub in r["by_condition"]["time"].items()})
                self.assertEqual(sorted(blocks), ["summary", "time=day", "time=night_ir"])
                for name, sub in blocks.items():
                    for label, n in (("all", sub["normal"]), ("intrusion", sub["types"]["intrusion"]["normal"])):
                        self.assertEqual((n["fa_gate"], n["specificity_gate"]), (want, want), (name, label))
                self.assertEqual((r["gates"]["fa"], r["gates"]["specificity"]),
                                 ({"intrusion": want, "all": want}, {"intrusion": want}))

    def test_strict_with_a_normal_clip_that_did_not_finish(self):
        gt = {"version": 1, "clips": [clip("n000", duration_s=200 * HOUR), clip("n001", duration_s=40 * HOUR)]}
        st = status_file(self.d / "status.json", [("n000", "finished", 200 * 3600 * 5),
                                                    ("n001", "stopped", 40 * 3600 * 5)])
        code, r, _, err = self.cli(gt, [], "--strict", "--ac5-gate", "none", "--status", st)
        self.assertEqual(code, 1, err)
        self.assertEqual(r["gates"]["fa"], {"all": "pass"})
        self.assertEqual(r["inputs"]["normal_channels_not_finished"], [{"clip": "n001", "status": "stopped"}])
        self.assertEqual(r["gates"]["strict_reasons"], ["normal clip n001 channel stopped"])

    def test_strict_with_a_normal_clip_without_status_evidence(self):
        # n001 has no entry in the status file: no exposure, and strict names it 'no evidence'
        gt = {"version": 1, "clips": [clip("n000", duration_s=240 * HOUR), clip("n001", duration_s=HOUR)]}
        st = status_file(self.d / "status.json", [("n000", "finished", 240 * 3600 * 5)])
        code, r, text, err = self.cli(gt, [], "--strict", "--ac5-gate", "none", "--status", st)
        self.assertEqual(code, 1, err)
        self.assertEqual(r["gates"]["fa"], {"all": "pass"})
        self.assertEqual(r["inputs"]["normal_channels_not_finished"], [{"clip": "n001", "status": None}])
        self.assertEqual(r["gates"]["strict_reasons"], ["normal clip n001 channel no evidence"])
        self.assertIn("strict: FAIL (normal clip n001 channel no evidence)", text.splitlines())

    def test_a_strict_run_that_judges_nothing_says_so(self):
        # Every gate switched off: nothing can fail, and the text says that nothing was judged
        gt = {"version": 1, "clips": [clip("n000", duration_s=HOUR)]}
        lines = [alarm_line(10.0, ch="n000", boxes=[FAR]) for _ in range(6)]
        code, r, text, err = self.cli(gt, lines, "--strict", "--ac5-gate", "none", "--fa-target", "none")
        self.assertEqual((code, r["gates"]["strict_fail"]), (0, False), err)
        self.assertEqual((r["gates"]["ac5"], r["gates"]["fa"], r["gates"]["specificity"]), ({}, {}, {}))
        self.assertIn(STRICT_NOTHING, text.splitlines())
        # a strict run that judged its gates passes with the plain line
        clips, lines = positive_clips(67, 67, night_ir=1)
        code, r, text, err = self.cli({"version": 1, "clips": clips}, lines, "--strict", "--fa-target", "none")
        self.assertEqual(code, 0, err)
        self.assertIn("strict: pass", text.splitlines())
        self.assertNotIn(STRICT_NOTHING, text)

    def test_specificity_without_an_evaluated_type_judges_nothing(self):
        # --specificity-target on an event-free file without --types: specificity has no
        # entry (it is per type, no total) and FA is off, so nothing is judged; no exposure evidence
        # and no channel status is asked for, and the run passes and says so (before: exit 1 with
        # 'exposure: no --status evidence', a verdict about no gate entry)
        gt = {"version": 1, "clips": [clip("n0", duration_s=HOUR), clip("n1", duration_s=HOUR)]}
        argv = ("--strict", "--ac5-gate", "none", "--fa-target", "none", "--specificity-target", "0.9")
        code, r, text, err = self.cli(gt, [], *argv)
        self.assertEqual((code, r["gates"]["strict_fail"], r["gates"]["strict_reasons"]), (0, False, []), err)
        self.assertEqual((r["gates"]["ac5"], r["gates"]["fa"], r["gates"]["specificity"]), ({}, {}, {}))
        self.assertEqual(r["summary"]["normal"]["specificity_gate"], "pass")  # not judged, so not rewritten
        self.assertIn(STRICT_NOTHING, text.splitlines())
        st = status_file(self.d / "status.json", [("n0", "finished", 3600 * 5), ("n1", "stopped", 1800 * 5)])
        code, r, text, err = self.cli(gt, [], *argv, "--status", st)
        self.assertEqual((code, r["gates"]["strict_reasons"]), (0, []), err)
        self.assertEqual(r["inputs"]["normal_channels_not_finished"], [{"clip": "n1", "status": "stopped"}])
        self.assertIn("note: 1 normal clip(s) whose channel did not end 'finished': n1 stopped", text.splitlines())
        self.assertIn(STRICT_NOTHING, text.splitlines())
        # with a type to judge, the same run needs the evidence again
        code, r, _, err = self.cli(gt, [], *argv, "--types", "intrusion")
        self.assertEqual(code, 1, err)
        self.assertEqual(r["gates"]["strict_reasons"], ["specificity intrusion insufficient",
                                                        "exposure: no --status evidence"])
        code, r, _, err = self.cli(gt, [], *argv, "--types", "intrusion", "--status", st)
        self.assertEqual((code, r["gates"]["strict_reasons"]), (1, ["normal clip n1 channel stopped"]), err)

    def test_the_split_workflow_passes_strictly(self):
        code, r, _, err = self.ac5_file("--strict", "--fa-target", "none")  # the AC5 file
        self.assertEqual(code, 0, err)
        gt = {"version": 1, "clips": [clip(f"n{i:03d}", duration_s=24 * HOUR) for i in range(10)]}
        st = status_file(self.d / "status.json", [(f"n{i:03d}", "finished", 24 * 3600 * 5) for i in range(10)])
        code, r, text, err = self.cli(gt, [], "--strict", "--ac5-gate", "none", "--status", st,
                                      "--types", "intrusion", "line_crossing", "loitering")  # the event-free file
        self.assertEqual(code, 0, err)
        self.assertEqual(r["gates"]["fa"], {"intrusion": "pass", "line_crossing": "pass", "loitering": "pass",
                                            "all": "pass"})
        self.assertEqual((r["gates"]["strict_fail"], r["gates"]["strict_reasons"]), (False, []))
        self.assertEqual(r["inputs"]["exposure"], "status")

    def test_strict_judges_specificity_only_when_asked(self):
        gt = {"version": 1, "clips": [clip(f"n{i:03d}", duration_s=60.0) for i in range(100)]}
        st = status_file(self.d / "status.json", [(f"n{i:03d}", "finished", 300) for i in range(100)])
        lines = [alarm_line(10.0, ch="n000", boxes=[FAR])]
        code, r, _, err = self.cli(gt, lines, "--strict", "--ac5-gate", "none", "--fa-target", "none",
                                   "--status", st)
        self.assertEqual((code, r["gates"]["strict_reasons"]), (0, []), err)  # nothing judged: nothing fails
        code, r, _, err = self.cli(gt, lines, "--strict", "--ac5-gate", "none", "--fa-target", "none",
                                   "--status", st, "--specificity-target", "0.995")
        self.assertEqual((code, r["gates"]["strict_reasons"]), (1, ["specificity intrusion fail"]), err)
        code, r, _, err = self.cli(gt, lines, "--strict", "--ac5-gate", "none", "--fa-target", "none",
                                   "--specificity-target", "0.98")
        self.assertEqual(code, 1, err)  # a 'pass' without exposure evidence reads 'insufficient'
        self.assertEqual(r["gates"]["specificity"], {"intrusion": "insufficient"})
        self.assertEqual(r["gates"]["strict_reasons"], ["specificity intrusion insufficient",
                                                        "exposure: no --status evidence"])


if __name__ == "__main__":
    unittest.main()
