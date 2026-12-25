"""P2 fix round, P2R-51: an ignore span records the review of one alarm (MUST-04 AC6), and FA/ch·h
is counted per rule (analysis 7.1). A span may name the reviewed alarm's ``type`` (and ``zone``,
``event_id``): it then sets aside only alarms of that type and takes its time and specificity units
out of that type only, so reviewing a real intrusion keeps a loitering false alarm and its unit. A
span without ``type`` keeps its old meaning (every alarm, every type). A span narrowed by ``zone``
or ``event_id`` keeps the units (and their time) that hold a false alarm of its type it did not set
aside (review round 1, R1-2)."""

import json
import math
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import EvalConfig, GtError, build_report, parse_gt
from tests.unit.test_eval_cli import run_cli
from tests.unit.test_eval_support import FAR, P1, alarm, alarm_line, clip, evaluate_one, match_one, write_json, write_jsonl

DAY = 86400.0
REVIEW = "review: a real person crossed the fence"


def day_clip(*spans: dict) -> dict:
    return clip("n1", duration_s=DAY, ignore=list(spans))


def span(t0: float = 70.0, t1: float = 80.0, **scope) -> dict:
    return {"t0": t0, "t1": t1, "note": REVIEW, **scope}


class ScopedSpanCliTests(unittest.TestCase):
    """C089 variant A through the command line: a 24 h normal clip, a reviewed real intrusion at
    72 s and a loitering false alarm at 75 s (far box) inside the reviewed span."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.write_events()

    def write_events(self, intrusion_fa: bool = False) -> None:
        """The reviewed intrusion and the loitering false alarm; with ``intrusion_fa`` also an
        intrusion false alarm an hour later, so the intrusion type has a block of its own."""
        lines = [alarm_line(72.0, ch="n1", zone="fence", boxes=[P1], event_id="inc-72"),
                 alarm_line(75.0, ch="n1", type="loitering", zone="gate", boxes=[FAR], event_id="inc-75")]
        if intrusion_fa:
            lines.append(alarm_line(3600.0, ch="n1", zone="fence", boxes=[FAR], event_id="inc-3600"))
        self.events = write_jsonl(self.d / "events.jsonl", lines)

    def tearDown(self):
        self._tmp.cleanup()

    def run_eval(self, *spans: dict, extra=()) -> tuple[int, dict]:
        g = write_json(self.d / "gt.json", {"version": 1, "clips": [day_clip(*spans)]})
        out = self.d / "report.json"
        code, _, err = run_cli("--gt", g, "--events", self.events, "--out", out, "--gate", "--quiet", *extra)
        self.assertNotEqual(code, 2, err)
        return code, json.loads(out.read_text())

    def test_a_typed_span_keeps_the_other_rules_false_alarm_and_unit(self):
        self.write_events(intrusion_fa=True)
        code, r = self.run_eval(span(type="intrusion", zone="fence"))
        self.assertEqual(code, 1)  # the loitering false alarm fails the FA gate
        ignored = r["clips"][0]["ignored"]
        self.assertEqual([(x["type"], x["t"], x["note"]) for x in ignored], [("intrusion", 72.0, REVIEW)])
        lo = r["summary"]["types"]["loitering"]
        self.assertEqual((lo["fp"], lo["normal"]["fp"], lo["normal"]["units"], lo["normal"]["units_with_alarm"]),
                         (1, 1, 1440, 1))
        self.assertEqual(lo["normal"]["hours"], 24.0)
        self.assertEqual(r["gates"]["fa"]["loitering"], "fail")
        self.assertTrue(r["gates"]["any_fail"])
        it = r["summary"]["types"]["intrusion"]["normal"]  # the reviewed type loses the span's time and unit
        self.assertEqual((it["fp"], it["units"], it["units_with_alarm"]), (1, 1439, 1))
        self.assertAlmostEqual(it["hours"], (DAY - 10.0) / 3600.0, places=6)
        al = r["summary"]["normal"]  # all types: spans without type only
        self.assertEqual((al["fp"], al["units"], al["units_with_alarm"], al["hours"]), (2, 1440, 2, 24.0))
        self.write_events()  # without the later intrusion alarm the intrusion type has no counted alarm
        code, r = self.run_eval(span(type="intrusion", zone="fence"))
        self.assertEqual((code, sorted(r["summary"]["types"])), (1, ["loitering"]))
        self.assertEqual(r["gates"]["fa"], {"loitering": "fail", "all": "fail"})

    def test_an_instant_typed_span_drops_the_unit_of_its_type_only(self):
        # C089 variant C: a span at the alarm's instant dropped the 60 s unit for every type
        self.write_events(intrusion_fa=True)
        code, r = self.run_eval(span(72.0, 72.0, type="intrusion"))
        self.assertEqual(code, 1)
        self.assertEqual(r["summary"]["types"]["loitering"]["normal"]["units"], 1440)
        self.assertEqual(r["summary"]["types"]["intrusion"]["normal"]["units"], 1439)

    def test_an_event_id_names_the_reviewed_alarm(self):
        # C089 variant D: both alarms in one sample; only the reviewed incident is set aside
        events = write_jsonl(self.d / "events.jsonl", [
            alarm_line(72.0, ch="n1", zone="fence", boxes=[P1], event_id="inc-a"),
            alarm_line(72.0, ch="n1", zone="fence", boxes=[FAR], event_id="inc-b")])
        self.events = events
        code, r = self.run_eval(span(type="intrusion", event_id="inc-a"))
        self.assertEqual(code, 1)
        self.assertEqual([x["event_id"] for x in r["clips"][0]["ignored"]], ["inc-a"])
        self.assertEqual([x["event_id"] for x in r["clips"][0]["false_alarms"]], ["inc-b"])

    def test_a_span_without_type_keeps_its_meaning(self):
        code, r = self.run_eval(span())
        self.assertEqual(code, 0)  # every alarm in the span is set aside, as before
        self.assertEqual(len(r["clips"][0]["ignored"]), 2)
        self.assertEqual(r["summary"]["normal"]["units"], 1439)
        self.assertEqual(r["gates"]["fa"], {"all": "insufficient"})  # no type left; the total of P2D-06 stays


class ScopedSpanMatchingTests(unittest.TestCase):
    def test_zone_narrows_a_typed_span(self):
        c = clip("n1", duration_s=600.0, ignore=[span(type="intrusion", zone="fence")])
        res = match_one(c, [alarm(72.0, ch="n1", zone="fence"), alarm(73.0, ch="n1", zone="gate"),
                            alarm(74.0, ch="n1", type="loitering", zone="fence")])
        self.assertEqual([(x.alarm.type, x.alarm.zone) for x in res.ignored], [("intrusion", "fence")])
        self.assertEqual([(f.alarm.type, f.alarm.zone) for f in res.false_alarms],
                         [("intrusion", "gate"), ("loitering", "fence")])

    def test_typed_spans_on_a_clip_with_events_still_never_take_a_tp(self):
        from tests.unit.test_eval_support import ev, person
        c = clip("c1", [ev("e1", 10.0, 15.0, boxes=person(P1))], duration_s=60.0,
                 ignore=[span(9.0, 30.0, type="intrusion")])
        res = match_one(c, [alarm(10.5, boxes=[P1]), alarm(28.0, boxes=[FAR]), alarm(29.0, type="loitering")])
        self.assertEqual(len(res.matches), 1)
        self.assertEqual([x.alarm.t for x in res.ignored], [28.0])
        self.assertEqual([(f.alarm.type, f.reason) for f in res.false_alarms], [("loitering", "no_gt")])

    def test_spans_per_type_in_the_report(self):
        c = clip("n1", duration_s=180.0, ignore=[span(70.0, 80.0, type="intrusion"), span(130.0, 140.0)])
        alarms = [alarm(20.0, ch="n1"), alarm(75.0, ch="n1"), alarm(76.0, ch="n1", type="loitering")]
        r = build_report(evaluate_one([c], alarms))
        s = r["summary"]
        it, lo = s["types"]["intrusion"]["normal"], s["types"]["loitering"]["normal"]
        # units [0, 60), [60, 120), [120, 180]: intrusion drops the second (typed span) and the third
        # (untyped span); loitering and all types drop only the third
        self.assertEqual((it["fp"], it["units"], it["units_with_alarm"]), (1, 1, 1))
        self.assertAlmostEqual(it["hours"], 160.0 / 3600.0, places=6)
        self.assertEqual((lo["fp"], lo["units"], lo["units_with_alarm"]), (1, 2, 1))
        self.assertAlmostEqual(lo["hours"], 170.0 / 3600.0, places=6)
        self.assertEqual((s["normal"]["fp"], s["normal"]["units"], s["normal"]["units_with_alarm"]), (2, 2, 2))
        self.assertAlmostEqual(s["normal"]["hours"], 170.0 / 3600.0, places=6)


def reference_exposure(duration: float, unit_s: float, spans: list[dict], alarms: list[tuple[float, str, str]],
                       keep_held: bool = True):
    """Brute force, unit by unit, for one normal clip from 0 s and type intrusion: (fp, units,
    units with an alarm, seconds). An alarm (t, zone, event_id) is set aside by a span that holds t
    and applies to it; a span narrowed by zone or event_id leaves out the units that hold a kept
    false alarm, any other span drops every unit it overlaps; time is removed where a span meets a
    unit it drops. ``keep_held`` False: narrowed spans drop every unit too (the round-1 rule)."""
    n = 1 if unit_s == 0 else max(1, math.floor(duration / unit_s + 1e-9))
    step = duration if unit_s == 0 else unit_s
    bounds = [(i * step, duration if i == n - 1 else (i + 1) * step) for i in range(n)]

    def applies(sp, zone, eid):
        return (sp.get("type") in (None, "intrusion") and sp.get("zone") in (None, zone)
                and sp.get("event_id") in (None, eid))

    kept = [t for t, zone, eid in alarms
            if not any(sp["t0"] - 1e-6 <= t <= sp["t1"] + 1e-6 and applies(sp, zone, eid) for sp in spans)]
    held = {0 if unit_s == 0 else min(n - 1, math.floor(t / unit_s)) for t in kept}
    dropped, pieces = set(), []
    for sp in spans:
        if sp.get("type") not in (None, "intrusion"):  # another type's span removes nothing here
            continue
        narrowed = "zone" in sp or "event_id" in sp
        for i, (a, b) in enumerate(bounds):
            if sp["t0"] < b and sp["t1"] > a and not (keep_held and narrowed and i in held):
                dropped.add(i)
                pieces.append((max(a, sp["t0"]), min(b, sp["t1"])))
    removed, end = 0.0, 0.0
    for a, b in sorted(pieces):
        a = max(a, end)
        if b > a:
            removed += b - a
            end = b
    return len(kept), n - len(dropped), len(held - dropped), duration - removed


class NarrowedSpanExposureTests(unittest.TestCase):
    """Review round 1 (R1-2): a span narrowed by ``zone`` or ``event_id`` sets aside only the
    reviewed alarm, so another alarm of its type in its time stays a false alarm. That alarm keeps
    its unit and the unit's time; before, the span removed them, so a false alarm could sit in no
    exposure at all (fp 1 with 0 hours read FA 'n/a', exit 0)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        # the reviewed real intrusion at the fence and an intrusion false alarm in the yard (far box)
        self.events = write_jsonl(self.d / "events.jsonl", [
            alarm_line(72.0, ch="n1", zone="fence", boxes=[P1], event_id="inc-72"),
            alarm_line(75.0, ch="n1", zone="yard", boxes=[FAR], event_id="inc-75")])

    def tearDown(self):
        self._tmp.cleanup()

    def run_eval(self, *spans: dict, extra=()) -> tuple[int, dict]:
        g = write_json(self.d / "gt.json", {"version": 1, "clips": [day_clip(*spans)]})
        out = self.d / "report.json"
        code, _, err = run_cli("--gt", g, "--events", self.events, "--out", out, "--quiet", *extra)
        self.assertNotEqual(code, 2, err)
        return code, json.loads(out.read_text())

    def intrusion(self, r: dict) -> tuple:
        n = r["summary"]["types"]["intrusion"]["normal"]
        return n["fp"], n["units"], n["units_with_alarm"], n["hours"]

    def test_a_day_long_narrowed_span_keeps_the_false_alarms_unit(self):
        code, r = self.run_eval(span(0.0, DAY, type="intrusion", zone="fence"), extra=("--gate", "--ac5-gate", "none"))
        self.assertEqual([x["event_id"] for x in r["clips"][0]["ignored"]], ["inc-72"])
        # every unit but [60, 120) is dropped; that one holds the yard false alarm and keeps its 60 s
        self.assertEqual(self.intrusion(r), (1, 1, 1, round(60.0 / 3600.0, 6)))
        self.assertEqual((r["gates"]["fa"], code), ({"intrusion": "fail", "all": "fail"}, 1))

    def test_zone_event_id_and_instant_spans_keep_the_unit(self):
        gate = ("--gate", "--ac5-gate", "none", "--fa-target", "none", "--specificity-target", "0.9999")
        for sp in (span(60.0, 120.0, type="intrusion", zone="fence"),
                   span(70.0, 80.0, type="intrusion", event_id="inc-72"),
                   span(72.0, 72.0, type="intrusion", zone="fence")):
            code, r = self.run_eval(sp, extra=gate)
            self.assertEqual(len(r["clips"][0]["ignored"]), 1, sp)
            self.assertEqual(self.intrusion(r), (1, 1440, 1, 24.0), sp)
            self.assertEqual((r["gates"]["specificity"], code), ({"intrusion": "fail"}, 1), sp)

    def test_a_narrowed_span_away_from_the_false_alarms_still_removes_its_exposure(self):
        code, r = self.run_eval(span(3000.0, 3010.0, type="intrusion", zone="fence"))
        self.assertEqual(self.intrusion(r), (2, 1439, 1, round((DAY - 10.0) / 3600.0, 6)))  # both in [60, 120)

    def test_a_span_of_type_only_is_used_whole_as_before(self):
        # it sets aside both alarms in its time; a false alarm later in the same unit stays a false
        # alarm and the unit is dropped, as a span without type does
        self.events = write_jsonl(self.d / "events.jsonl", [
            alarm_line(72.0, ch="n1", zone="fence", boxes=[P1], event_id="inc-72"),
            alarm_line(100.0, ch="n1", zone="yard", boxes=[FAR], event_id="inc-100"),
            alarm_line(3600.0, ch="n1", zone="yard", boxes=[FAR], event_id="inc-3600")])
        _, r = self.run_eval(span(70.0, 80.0, type="intrusion"))
        self.assertEqual(self.intrusion(r), (2, 1439, 1, round((DAY - 10.0) / 3600.0, 6)))
        _, r = self.run_eval(span(70.0, 80.0, type="intrusion", zone="fence"))  # narrowed: the unit stays
        self.assertEqual(self.intrusion(r), (2, 1440, 2, 24.0))

    def test_a_long_narrowed_span_is_cut_around_the_held_unit(self):
        c = clip("n1", duration_s=600.0, ignore=[span(0.0, 300.0, type="intrusion", zone="fence")])
        alarms = [alarm(30.0, ch="n1", zone="fence"), alarm(130.0, ch="n1", zone="yard"),
                  alarm(150.0, ch="n1", zone="yard")]
        n = build_report(evaluate_one([c], alarms))["summary"]["types"]["intrusion"]["normal"]
        # units [0,60) [60,120) [180,240) [240,300) dropped with their 240 s; [120,180) holds the yard alarms
        self.assertEqual((n["fp"], n["units"], n["units_with_alarm"]), (2, 6, 1))
        self.assertAlmostEqual(n["hours"], 360.0 / 3600.0, places=6)
        one = build_report(evaluate_one([c], alarms, config=EvalConfig(unit_s=0.0)))  # one unit per clip
        n = one["summary"]["types"]["intrusion"]["normal"]
        self.assertEqual((n["fp"], n["units"], n["units_with_alarm"], n["hours"]), (2, 1, 1, round(600.0 / 3600.0, 6)))

    def test_random_spans_match_the_unit_by_unit_reference(self):
        rng = random.Random(20261128)
        checked = cut = 0
        for case in range(300):
            duration = float(rng.choice([45, 60, 150, 400, 610]))
            unit_s = rng.choice([60.0, 60.0, 30.0, 0.0])
            spans = []
            for k in range(rng.randint(1, 3)):
                t0 = float(rng.randint(-20, int(duration) + 20))
                t1 = t0 + float(rng.choice([0, 1, 10, 45, 90, 400]))
                sp = {"t0": t0, "t1": t1, "note": "r"}
                scope = rng.choice(["none", "type", "zone", "event_id", "other_type"])
                if scope != "none":
                    sp["type"] = "loitering" if scope == "other_type" else "intrusion"
                if scope == "zone":
                    sp["zone"] = "fence"
                if scope == "event_id":
                    sp["event_id"] = "inc-rev"
                spans.append(sp)
            raw = [(rng.randint(0, int(duration * 2) - 1) / 2.0 + 0.25, rng.choice(["fence", "yard"]),
                    rng.choice(["inc-rev", "inc-x"])) for _ in range(rng.randint(0, 6))]
            raw = [(min(t, duration - 0.25), z, e) for t, z, e in raw]
            alarms = [replace(alarm(t, ch="n1", zone=z, boxes=[FAR]), event_id=e) for t, z, e in raw]
            c = clip("n1", duration_s=duration, ignore=spans)
            r = build_report(evaluate_one([c], alarms, config=EvalConfig(unit_s=unit_s)))
            block = r["summary"]["types"].get("intrusion")
            fp, units, with_alarm, seconds = reference_exposure(duration, unit_s, spans, raw)
            if block is None:  # no counted intrusion alarm: no type block
                self.assertEqual(fp, 0, (case, spans, raw))
                continue
            n = block["normal"]
            msg = (case, duration, unit_s, spans, raw)
            self.assertEqual((n["fp"], n["units"], n["units_with_alarm"]), (fp, units, with_alarm), msg)
            self.assertAlmostEqual(n["hours"], seconds / 3600.0, places=6, msg=msg)
            checked += 1
            if reference_exposure(duration, unit_s, spans, raw, keep_held=False) != (fp, units, with_alarm, seconds):
                cut += 1
        self.assertGreater(checked, 100)
        self.assertGreater(cut, 20)  # the cut around held units happened often enough to be tested


class ScopedSpanGtTests(unittest.TestCase):
    def test_scope_keys_are_parsed(self):
        g = parse_gt({"clips": [day_clip(span(type="intrusion", zone="fence", event_id="inc-1"), span())]})
        s, plain = g.clips[0].ignore
        self.assertEqual((s.type, s.zone, s.event_id), ("intrusion", "fence", "inc-1"))
        self.assertEqual((plain.type, plain.zone, plain.event_id), (None, None, None))
        self.assertIs(g.clips[0].ignored(75.0, "intrusion", "fence", "inc-1"), s)
        self.assertIs(g.clips[0].ignored(75.0, "loitering", "fence", "inc-1"), plain)
        self.assertIsNone(parse_gt({"clips": [day_clip(span(type="intrusion"))]}).clips[0].ignored(75.0))

    def test_invalid_scopes_are_rejected(self):
        cases = [(span(zone="fence"), "add the reviewed alarm's 'type'"),
                 (span(event_id="inc-1"), "add the reviewed alarm's 'type'"),
                 (span(type="Intrusion"), "ignore[0].type"),
                 (span(type="intrusion", zone="fence\n"), "ignore[0].zone"),
                 (span(type="intrusion", event_id=7), "ignore[0].event_id"),
                 (span(type="intrusion", event_id=""), "ignore[0].event_id"),
                 (span(typ="intrusion"), "unknown key 'typ'")]
        for raw, needle in cases:
            with self.assertRaises(GtError, msg=raw) as cm:
                parse_gt({"clips": [day_clip(raw)]})
            self.assertIn(needle, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
