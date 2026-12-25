"""Evaluation metrics and report: per-type rates with Wilson intervals and the AC5 gate (MUST-04
AC5, C.12 profile), normal-clip specificity, FA/ch·h with its Poisson upper bound and gate
(MUST-04 AC6), condition breakdowns (MUST-13 AC3), run-to-clip mapping and determinism."""

import json
import math
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import PROFILES, EvalConfig, InputError, build_report, evaluate, format_text, parse_mapping
from tests.unit.test_eval_support import FAR, alarm, clip, ev, evaluate_one, gt, run_of


def positives(n_events: int, n_hits: int, n_fp: int = 0, latency: float = 0.5):
    """One clip per event (t_on 10, t_off 12); the first n_hits events get a matching alarm; n_fp
    extra alarms at 40 s on the last clips, after the duplicate interval [8, 22] (FP, 'window')."""
    clips, alarms = [], []
    for i in range(n_events):
        ch = f"p{i:03d}"
        clips.append(clip(ch, [ev(f"{ch}-e", 10.0, 12.0)]))
        if i < n_hits:
            alarms.append(alarm(10.0 + latency, ch=ch))
    for j in range(n_fp):
        alarms.append(alarm(40.0, ch=f"p{n_events - 1 - j:03d}", boxes=[FAR]))
    return clips, alarms


class GateTests(unittest.TestCase):
    def test_27_of_30_is_insufficient_on_recall(self):
        # the point estimate meets 0.90, the Wilson bound misses 0.80: 'insufficient' since P2D-07
        # (it was 'fail'); 30 positive clips < 67: the sample clause is 'insufficient' too
        clips, alarms = positives(30, 27)
        b = build_report(evaluate_one(clips, alarms))["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["fp"], b["fn"]), (27, 0, 3))
        self.assertEqual(b["recall"], 0.9)
        self.assertEqual(b["recall_ci"], [0.743789, 0.9654])
        self.assertEqual(b["precision"], 1.0)
        self.assertEqual(b["precision_ci"], [0.875445, 1.0])
        self.assertAlmostEqual(b["f1"], 54 / 57, places=6)
        self.assertEqual(b["gate"], {"recall": "insufficient", "precision": "pass", "f1": "pass",
                                     "sample": "insufficient", "hard_negatives": "unverified",
                                     "overall": "insufficient"})
        self.assertFalse(b["positives_enough"])  # 30 < 62

    def test_56_of_62_passes_recall_and_precision(self):
        clips, alarms = positives(62, 56)
        report = build_report(evaluate_one(clips, alarms))
        b = report["summary"]["types"]["intrusion"]
        self.assertAlmostEqual(b["recall"], 56 / 62, places=6)
        self.assertGreaterEqual(b["recall_ci"][0], 0.80)
        self.assertEqual((b["gate"]["recall"], b["gate"]["precision"]), ("pass", "pass"))
        # 62 positive clips < 67: the AC5 sample clause reads 'insufficient' (P2D-07), no failure
        self.assertEqual((b["gate"]["sample"], b["gate"]["overall"]), ("insufficient", "insufficient"))
        self.assertTrue(b["positives_enough"])
        self.assertEqual(report["gates"], {"ac5": {"intrusion": "insufficient"}, "fa": {"intrusion": "n/a", "all": "n/a"},
                                           "specificity": {}, "any_fail": False, "strict": False,
                                           "strict_fail": False, "strict_reasons": []})  # no normal footage
        self.assertEqual(report["sample_size"]["recall"]["min_n"], 62)
        self.assertEqual(report["sample_size"]["recall"]["min_n_whole_counts_bound_3_decimals"], 67)

    def test_precision_profiles(self):
        # 40 events, 40 TP, 8 FP: precision 40/48 = 0.833 (lower bound 0.704), F1 = 80/88 = 0.909
        clips, alarms = positives(40, 40, n_fp=8)
        b = build_report(evaluate_one(clips, alarms))["summary"]["types"]["intrusion"]
        self.assertAlmostEqual(b["precision"], 40 / 48, places=6)
        self.assertEqual(b["gate"]["precision"], "fail")
        cfg = EvalConfig(targets=PROFILES["basic_only"])
        b = build_report(evaluate_one(clips, alarms, config=cfg))["summary"]["types"]["intrusion"]
        self.assertGreaterEqual(b["precision_ci"][0], 0.70)
        self.assertEqual(b["gate"], {"recall": "pass", "precision": "pass", "f1": "pass", "sample": "insufficient",
                                     "hard_negatives": "unverified", "overall": "insufficient"})  # 40 clips < 67

    def test_undefined_rates(self):
        # alarms of a type without GT events: recall undefined, precision 0
        r = evaluate_one([clip("c1", [ev("e1", 10.0)])], [alarm(10.5), alarm(30.0, type="loitering")])
        b = build_report(r)["summary"]["types"]["loitering"]
        self.assertEqual((b["recall"], b["recall_ci"], b["precision"], b["f1"]), (None, None, 0.0, 0.0))
        self.assertEqual(b["gate"], {"recall": "n/a", "precision": "fail", "f1": "fail", "sample": "insufficient",
                                     "hard_negatives": "unverified", "overall": "fail"})
        self.assertIsNone(b["duplicates_per_tp"])
        self.assertIsNone(b["latency_s"]["p50"])


class DistributionTests(unittest.TestCase):
    def test_latency_and_duplicate_ratio(self):
        clips, alarms = [], []
        for i, lat in enumerate((0.4, 0.6, 1.0, 1.45)):
            ch = f"c{i}"
            clips.append(clip(ch, [ev(f"{ch}-e", 20.0, 25.0)]))
            alarms.append(alarm(20.0 + lat, ch=ch))
        # duplicate interval [18, 35]: 26, 27 and 19 (no box test for duplicates) are duplicates, 50 is an FP
        alarms += [alarm(26.0, ch="c0"), alarm(27.0, ch="c1"), alarm(19.0, ch="c2", boxes=[FAR]), alarm(50.0, ch="c3")]
        b = build_report(evaluate_one(clips, alarms))["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["duplicates"], b["fp"]), (4, 3, 1))
        lat = b["latency_s"]
        self.assertEqual((lat["n"], lat["min"], lat["p50"], lat["max"]), (4, 0.4, 0.8, 1.45))
        self.assertAlmostEqual(lat["p95"], 1.3825, places=6)
        self.assertAlmostEqual(lat["mean"], 0.8625, places=6)
        self.assertAlmostEqual(b["duplicate_ratio"], 3 / 8, places=6)
        self.assertEqual(b["duplicates_per_tp"], 0.75)


class NormalFootageTests(unittest.TestCase):
    def test_specificity_units(self):
        clips = [clip("a"), clip("b"), clip("c", duration_s=8.0), clip("d", duration_s=150.0)]
        alarms = [alarm(30.0, ch="a"), alarm(10.0, ch="d"), alarm(140.0, ch="d"), alarm(150.5, ch="d")]
        n = build_report(evaluate_one(clips, alarms))["summary"]["normal"]
        # units: a 1 (alarm), b 1, c 1 (short clip), d 2 ([0, 60) alarm, [60, 150] alarms) -> 2 of 5 clean
        self.assertEqual((n["clips"], n["units"], n["units_with_alarm"], n["fp"]), (4, 5, 3, 4))
        self.assertEqual(n["specificity"], 0.4)
        lo, hi = n["specificity_ci"]
        self.assertAlmostEqual(lo, 0.117621, places=5)
        self.assertAlmostEqual(hi, 0.769276, places=5)
        whole = build_report(evaluate_one(clips, alarms, config=EvalConfig(unit_s=0)))["summary"]["normal"]
        self.assertEqual((whole["units"], whole["units_with_alarm"], whole["specificity"]), (4, 2, 0.5))

    def test_ignore_spans_remove_time_and_units(self):
        c = clip("n1", duration_s=180.0, ignore=[{"t0": 70.0, "t1": 80.0, "note": "review: real event"}])
        n = build_report(evaluate_one([c], [alarm(75.0, ch="n1"), alarm(150.0, ch="n1")]))["summary"]["normal"]
        self.assertEqual((n["units"], n["units_with_alarm"], n["fp"]), (2, 1, 1))  # [60, 120) is dropped
        self.assertAlmostEqual(n["hours"], 170.0 / 3600.0, places=6)
        self.assertAlmostEqual(n["fa_per_ch_h"], 3600.0 / 170.0, places=5)

    def fa(self, hours: float, n_fp: int, **cfg):
        c = clip("n1", duration_s=hours * 3600.0)
        alarms = [alarm(100.0 + i, ch="n1") for i in range(n_fp)]
        return build_report(evaluate_one([c], alarms, config=EvalConfig(**cfg)))["summary"]["normal"]

    def test_fa_rate_upper_bound_and_gate(self):
        n = self.fa(24.0, 0)
        self.assertEqual((n["fa_per_ch_h"], n["fp"]), (0.0, 0))
        self.assertAlmostEqual(n["fa_upper"], -math.log(0.05) / 24.0, places=6)  # 0.124822, '0.125'
        self.assertEqual(n["fa_gate"], "insufficient")
        self.assertAlmostEqual(n["hours_needed"], 239.659, places=3)
        n = self.fa(240.0, 0)
        self.assertAlmostEqual(n["fa_upper"], 0.012482, places=6)
        self.assertEqual(n["fa_gate"], "pass")
        n = self.fa(10.0, 1)
        self.assertAlmostEqual(n["fa_per_ch_h"], 0.1)
        self.assertAlmostEqual(n["fa_upper"], 0.474386, places=6)
        self.assertEqual(n["fa_gate"], "fail")
        n = self.fa(200.0, 2)  # rate 0.01 below the target, bound 6.2958 / 200 above it
        self.assertAlmostEqual(n["fa_upper"], 0.031479, places=6)
        self.assertEqual(n["fa_gate"], "insufficient")
        n = self.fa(10.0, 0, fa_target=None)
        self.assertNotIn("fa_gate", n)

    def test_fa_per_type_and_all_types(self):
        c = clip("n1", duration_s=7200.0)
        alarms = [alarm(10.0, ch="n1"), alarm(20.0, ch="n1", type="loitering"), alarm(30.0, ch="n1", type="loitering")]
        report = build_report(evaluate_one([c], alarms))
        s = report["summary"]
        self.assertEqual(s["types"]["intrusion"]["normal"]["fa_per_ch_h"], 0.5)
        self.assertEqual(s["types"]["loitering"]["normal"]["fa_per_ch_h"], 1.0)
        self.assertEqual(s["normal"]["fa_per_ch_h"], 1.5)
        self.assertEqual(s["types"]["loitering"]["normal"]["units_with_alarm"], 1)  # both in [0, 60)
        self.assertEqual(report["gates"]["fa"], {"intrusion": "fail", "loitering": "fail", "all": "fail"})
        self.assertTrue(report["gates"]["any_fail"])

    def test_specificity_gate(self):
        clips = [clip("a"), clip("b")]
        cfg = EvalConfig(specificity_target=0.5)
        report = build_report(evaluate_one(clips, [alarm(1.0, ch="a")], config=cfg))
        self.assertEqual(report["summary"]["normal"]["specificity_gate"], "pass")
        cfg = EvalConfig(specificity_target=0.6)
        report = build_report(evaluate_one(clips, [alarm(1.0, ch="a")], config=cfg))
        self.assertEqual(report["gates"]["specificity"], {"intrusion": "fail"})


class ConditionTests(unittest.TestCase):
    def test_breakdown(self):
        clips = [
            clip("d1", [ev("d1-e", 10.0)], conditions={"time": "day", "distance": "near"}),
            clip("n1", [ev("n1-e", 10.0)], conditions={"time": "night_ir", "distance": "far"}),
            clip("n2", conditions={"time": "night_ir"}),
            clip("x1", [ev("x1-e", 10.0)]),
        ]
        alarms = [alarm(10.5, ch="d1"), alarm(10.5, ch="n2"), alarm(10.5, ch="x1")]
        report = build_report(evaluate_one(clips, alarms))
        by = report["by_condition"]
        self.assertEqual(list(by), ["time", "distance"])  # no clip has a weather tag
        self.assertEqual(list(by["time"]), ["day", "night_ir", "unspecified"])
        day, night, rest = by["time"]["day"], by["time"]["night_ir"], by["time"]["unspecified"]
        self.assertEqual(day["types"]["intrusion"]["recall"], 1.0)
        self.assertEqual((night["clips"], night["normal_clips"]), (2, 1))
        it = night["types"]["intrusion"]
        self.assertEqual((it["tp"], it["fn"], it["fp"], it["recall"], it["precision"]), (0, 1, 1, 0.0, 0.0))
        self.assertEqual(night["normal"]["specificity"], 0.0)
        self.assertEqual(rest["types"]["intrusion"]["recall"], 1.0)
        self.assertEqual(list(by["distance"]), ["near", "far", "unspecified"])
        self.assertEqual(by["distance"]["unspecified"]["clips"], 2)
        overall = report["summary"]["types"]["intrusion"]
        self.assertEqual((overall["tp"], overall["fn"], overall["fp"]), (2, 1, 1))
        text = format_text(report)
        self.assertIn("time=night_ir: 2 clips (1 normal)", text)


class MappingTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_mapping(["cam01=A", "2:cam01=B"]), {(None, "cam01"): "A", (2, "cam01"): "B"})
        for bad in ("cam01", "x:cam01=A", "0:cam01=A", "cam 01=A", "cam01=", "=A"):
            with self.assertRaises(InputError, msg=bad):
                parse_mapping([bad])
        with self.assertRaises(InputError):
            parse_mapping(["a=A", "a=B"])

    def test_two_runs_with_the_same_channel_id(self):
        g = gt(clip("A", [ev("a-e", 10.0)]), clip("B", [ev("b-e", 10.0)]))
        runs = [run_of([alarm(10.5, ch="cam01", run=1)], run=1), run_of([alarm(10.7, ch="cam01", run=2)], run=2)]
        ev_ = evaluate(g, runs, EvalConfig(), parse_mapping(["1:cam01=A", "2:cam01=B"]))
        self.assertEqual([(r.clip.channel, len(r.matches), r.sources) for r in ev_.clips],
                         [("A", 1, [(1, "cam01")]), ("B", 1, [(2, "cam01")])])
        self.assertEqual(ev_.mapping, [(1, "cam01", "A"), (2, "cam01", "B")])
        with self.assertRaises(InputError) as cm:  # both would land on clip A
            evaluate(g, runs, EvalConfig(), parse_mapping(["cam01=A"]))
        self.assertIn("would get run 1 channel 'cam01' and run 2 channel 'cam01'", str(cm.exception))

    def test_identity_default_and_unknown_targets(self):
        g = gt(clip("cam01", [ev("e", 10.0)]))
        ev_ = evaluate(g, [run_of([alarm(10.5, ch="cam01")])])
        self.assertEqual(len(ev_.clips[0].matches), 1)
        with self.assertRaises(InputError):
            evaluate(g, [run_of([alarm(10.5, ch="cam01")])], mapping=parse_mapping(["cam01=nope"]))
        with self.assertRaises(InputError):
            evaluate(g, [run_of([alarm(10.5, ch="cam01")])], mapping=parse_mapping(["3:cam01=cam01"]))

    def test_unmapped_channels(self):
        g = gt(clip("cam01", [ev("e", 10.0)]))
        runs = [run_of([alarm(10.5, ch="cam01"), alarm(3.0, ch="cam09")])]
        with self.assertRaises(InputError) as cm:
            evaluate(g, runs)
        self.assertIn("channel 'cam09' has 1 alarm(s) but no GT clip", str(cm.exception))
        ev_ = evaluate(g, runs, allow_unmapped=True, mapping=parse_mapping(["cam05=cam01"]))
        self.assertEqual(ev_.unmapped, [(1, "cam09", 1)])
        self.assertEqual(ev_.unused_mapping, ["cam05=cam01"])
        report = build_report(ev_)
        self.assertEqual(report["inputs"]["unmapped"], [{"run": 1, "channel": "cam09", "alarms": 1}])
        self.assertIn("cam09 has no GT clip", format_text(report))


class DeterminismTests(unittest.TestCase):
    def test_same_input_same_bytes(self):
        clips, alarms = positives(10, 8, n_fp=2)
        clips.append(clip("n1", duration_s=3600.0, conditions={"time": "night_ir"}))
        alarms.append(alarm(5.0, ch="n1"))
        texts = set()
        for order in (alarms, list(reversed(alarms))):
            report = build_report(evaluate_one(clips, order))
            texts.add(json.dumps(report, allow_nan=False, sort_keys=False))
            texts.add(format_text(report))
        self.assertEqual(len(texts), 2)  # one JSON text and one table, whatever the input order

    def test_config_validation(self):
        for bad in (dict(window_s=(10.0, -2.0)), dict(window_s=(0.0,)), dict(window_s=("a", 1)), dict(iou=1.5),
                    dict(confidence=1.0), dict(unit_s=-1.0), dict(fa_target=0.0), dict(specificity_target=2.0),
                    dict(zone_only_types="crowd"), dict(zone_only_types={"Crowd"})):
            with self.assertRaises(ValueError, msg=str(bad)):
                EvalConfig(**bad)
        self.assertEqual(EvalConfig(window_s=[-1, 5]).window_s, (-1.0, 5.0))


if __name__ == "__main__":
    unittest.main()
