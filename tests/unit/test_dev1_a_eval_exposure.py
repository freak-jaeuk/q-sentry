"""FA/ch·h and its upper bound stay finite for every input the evaluation accepts (decision P2D-08).

``report._normal_block`` divides the false alarms (and their Poisson upper bound) by the channel-hours
when the hours are > 0, and the CLI writes the report with ``allow_nan=False``: an infinite rate would
end the run with exit 3. The question was whether some ground truth or event input can still make
the hours positive but so small that the division overflows, for example a subnormal gap between two
ignore spans, many clips, the units kept for false alarms of a narrowed span, or a type's own spans.

It cannot (these tests pin it). A normal clip counts ``seconds = duration - ignored`` with the
(exposed) duration at least ``gt.MIN_DURATION_S`` (1 ms) or, with ``--status``, at least
``1 / MAX_ANALYSIS_FPS`` (observed >= 1 sample at most 1000 per second: 1 ms) or exactly 0. Two
doubles that are both at least 0.0005 differ by 0 or by a multiple of 2**-63 (about 1.1e-19), and when
``ignored`` is below half the duration ``seconds`` is above 0.0005. So the positive seconds of a clip,
and of a sum over clips, are at least 2**-63; the hours at least 3e-23; FA/ch·h at most fp x 3.4e22,
and the upper bound (a finite number of the order of fp plus a multiple of its square root, for any
accepted confidence) over the same hours: finite for every number of alarms a file can hold. A gap of a subnormal width (only possible near time 0) is absorbed
when ``ignored`` is summed against a 1 ms clip: the hours are exactly 0, so no rate and the FA gate
"n/a", as for any clip without exposure. Units come from ``unit_s`` (0 or at least 1 s), never from
the span edges.

The extreme inputs below use the validators' own bounds (``gt.MIN_DURATION_S``,
``inputs.MAX_ANALYSIS_FPS``), so a looser bound turns them into an infinite rate and these tests fail.

Found on the way, not ground truth or event input, and fixed in ``EvalConfig`` by the integration
of dev batch 1 (tests/unit/test_dev1_i_followups.py): an ``--fa-target`` below about 1.7e-308 (for
example 1e-308 or 1e-320) made ``hours_needed`` infinite, so writing the report (``--out``) ended the
run with exit 3; and ``--confidence 0.9999999999999999`` (the largest double below 1) made the
Wilson intervals raise (``z_value``: 0.5 + c / 2 rounds to 1.0), exit 3. Both are input errors (2)
now.
"""

from __future__ import annotations

import json
import math
import random
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import EvalConfig, build_report, evaluate, parse_gt
from qsentry.eval import gt as gt_mod
from qsentry.eval import inputs as inputs_mod
from qsentry.eval.inputs import AlarmRecord, RunData, StatusChannel, StatusData
from qsentry.eval.stats import poisson_upper
from tests.unit.test_eval_support import FAR, alarm_line, clip
from tests.unit.test_p2d_v_exposure import _Files, channel

MIN_S = gt_mod.MIN_DURATION_S
TOP_FPS = inputs_mod.MAX_ANALYSIS_FPS
# The highest confidence the report can use: EvalConfig refuses the largest double below 1, for which
# 0.5 + c / 2 rounds to 1.0 and the Wilson intervals would fail (see the module docstring)
TOP_CONFIDENCE = math.nextafter(math.nextafter(1.0, 0.0), 0.0)
TINY = 5e-324  # the smallest subnormal


def below(x: float) -> float:
    return math.nextafter(x, -math.inf)


def strict_loads(text: str):
    def no_constant(name):
        raise AssertionError(f"report holds {name}")
    return json.loads(text, parse_constant=no_constant)


def normal_blocks(report: dict):
    """Every normal-footage block of a report: all types, each type, and the same per condition."""
    groups = [report["summary"]] + [g for by in report["by_condition"].values() for g in by.values()]
    for g in groups:
        yield "all", g["normal"]
        for typ, block in g["types"].items():
            yield typ, block["normal"]


class _Case(_Files):
    def run_ok(self, clips, lines, *argv) -> dict:
        code, report, text, err = self.go(clips, lines, *argv)
        self.assertEqual(code, 0, err[-3000:])
        self.assertIsNotNone(report)
        strict_loads((self.d / "report.json").read_text())  # no NaN or Infinity anywhere
        for typ, block in normal_blocks(report):
            for key in ("fa_per_ch_h", "fa_upper", "hours", "specificity"):
                v = block[key]
                self.assertTrue(v is None or math.isfinite(v), (typ, key, v))
        return report


class ExtremeExposureTests(_Case):
    def test_a_clip_of_the_minimum_duration_with_a_false_alarm(self):
        r = self.run_ok([clip("n1", duration_s=MIN_S)], [alarm_line(MIN_S / 2, ch="n1", boxes=[FAR])])
        n = r["summary"]["normal"]
        self.assertEqual(n["fp"], 1)
        self.assertAlmostEqual(n["fa_per_ch_h"] / (3600.0 / MIN_S), 1.0, places=9)
        self.assertEqual(r["gates"]["fa"]["all"], "fail")

    def test_the_smallest_positive_exposure_of_a_clip(self):
        # an ignore span that leaves one ulp of a 1 ms clip: 2**-62 s, the smallest positive exposure
        # of a 1 ms clip (the alarm lies outside the span, after the clip)
        gap = MIN_S - below(MIN_S)
        self.assertGreater(gap, 0.0)
        c = clip("n1", duration_s=MIN_S, ignore=[{"t0": 0.0, "t1": below(MIN_S), "note": "review"}])
        r = self.run_ok([c], [alarm_line(5.0, ch="n1", boxes=[FAR])], "--confidence", repr(TOP_CONFIDENCE))
        n = r["summary"]["normal"]
        self.assertEqual(n["fp"], 1)
        self.assertAlmostEqual(n["fa_per_ch_h"] / (3600.0 / gap), 1.0, places=9)
        self.assertAlmostEqual(n["fa_upper"] / (poisson_upper(1, TOP_CONFIDENCE) * 3600.0 / gap), 1.0, places=9)
        self.assertEqual(r["gates"]["fa"]["all"], "fail")  # a rate far above any target
        # without a false alarm: the upper bound alone, for the 0 alarms
        r = self.run_ok([c], [alarm_line(5.0, ch="other", boxes=[FAR])], "--allow-unmapped")
        n = r["summary"]["normal"]
        self.assertEqual((n["fp"], n["fa_per_ch_h"]), (0, 0.0))
        self.assertTrue(math.isfinite(n["fa_upper"]) and n["fa_upper"] > 1e20)
        self.assertEqual(r["gates"]["fa"]["all"], "insufficient")

    def test_subnormal_gaps_between_ignore_spans_leave_no_exposure(self):
        # gaps of subnormal width exist only near time 0; summed against a 1 ms clip they vanish
        layouts = {
            "at the start": [(-1.0, 0.0), (TINY, 1.0)],
            "between two spans": [(-1.0, 1e-310), (2e-310, 1.0)],
            "around zero": [(-1.0, -TINY), (TINY, 1.0)],
            "many": [(i * 2e-310, i * 2e-310 + 1e-310) for i in range(50)] + [(1e-308, 1.0), (-1.0, 0.0)],
        }
        for name, spans in layouts.items():
            for start in (0.0, -MIN_S / 2, TINY, -TINY):
                with self.subTest(layout=name, start=start):
                    c = clip("n1", duration_s=MIN_S, start_s=start,
                             ignore=[{"t0": a, "t1": b, "note": "review"} for a, b in spans])
                    r = self.run_ok([c], [alarm_line(5.0, ch="n1", boxes=[FAR])])
                    n = r["summary"]["normal"]
                    if n["fa_per_ch_h"] is None:  # no exposure: no rate, the FA gate cannot judge
                        self.assertEqual((n["hours"], n["fa_upper"], r["gates"]["fa"]["all"]), (0.0, None, "n/a"))
                    else:  # what is left is far wider than a subnormal gap
                        self.assertLess(n["fa_per_ch_h"], 3600.0 / 1e-20)

    def test_many_clips_with_the_smallest_exposure(self):
        n_clips = 300
        clips = [clip(f"n{i}", duration_s=MIN_S, start_s=float(i),
                      ignore=[{"t0": float(i), "t1": below(i + MIN_S), "note": "review"}]) for i in range(n_clips)]
        lines = [alarm_line(i + 0.5, ch=f"n{i}", boxes=[FAR]) for i in range(n_clips)]
        r = self.run_ok(clips, lines)
        n = r["summary"]["normal"]
        self.assertEqual(n["fp"], n_clips)
        self.assertGreater(n["fa_per_ch_h"], 1e15)
        self.assertEqual(r["gates"]["fa"]["all"], "fail")

    def test_units_kept_for_false_alarms_of_a_narrowed_span(self):
        # A span narrowed by zone keeps the unit that holds a false alarm it did not set aside; the
        # alarm after the clip holds the last unit. A whole span then leaves one ulp of that unit.
        c = clip("n1", duration_s=3.0, ignore=[
            {"t0": 0.0, "t1": 3.0, "note": "review", "type": "intrusion", "zone": "z1"},
            {"t0": 2.0, "t1": below(3.0), "note": "review"}])
        r = self.run_ok([c], [alarm_line(5.0, ch="n1", zone="z2", boxes=[FAR])], "--unit-s", "1")
        block = r["summary"]["types"]["intrusion"]["normal"]
        gap = 3.0 - below(3.0)
        self.assertEqual((block["fp"], block["units"]), (1, 0))  # the whole span drops the kept unit
        self.assertAlmostEqual(block["fa_per_ch_h"] / (3600.0 / gap), 1.0, places=9)
        self.assertEqual(r["gates"]["fa"]["intrusion"], "fail")
        # the all-types block uses the span without type only
        self.assertAlmostEqual(r["summary"]["normal"]["hours"], (2.0 + gap) / 3600.0, places=6)

    def test_each_type_counts_its_own_spans(self):
        c = clip("n1", duration_s=MIN_S, ignore=[
            {"t0": 0.0, "t1": below(MIN_S), "note": "review", "type": "intrusion"},
            {"t0": -1.0, "t1": 1.0, "note": "review", "type": "loitering"}])
        lines = [alarm_line(5.0, ch="n1", boxes=[FAR]), alarm_line(6.0, ch="n1", type="loitering", boxes=[FAR])]
        r = self.run_ok([c], lines, "--types", "line_crossing")
        types = r["summary"]["types"]
        self.assertGreater(types["intrusion"]["normal"]["fa_per_ch_h"], 1e20)
        self.assertEqual(r["gates"]["fa"]["intrusion"], "fail")
        self.assertEqual((types["loitering"]["normal"]["fa_per_ch_h"], r["gates"]["fa"]["loitering"]), (None, "n/a"))
        self.assertEqual(types["line_crossing"]["normal"]["fa_per_ch_h"], 0.0)  # no alarm, the whole 1 ms
        self.assertAlmostEqual(r["summary"]["normal"]["fa_per_ch_h"], 2 * 3600.0 / MIN_S, delta=1.0)

    def test_status_exposure_at_its_bounds(self):
        # one observed sample at the highest analysis rate the evaluation takes: 1 ms of exposure
        st = self.status(channel("n1", 1, fps=TOP_FPS), channel("n2", 1, fps=TOP_FPS))
        exposed = 1 / TOP_FPS
        c1 = clip("n1", duration_s=60.0)
        c2 = clip("n2", duration_s=60.0, ignore=[{"t0": 0.0, "t1": below(exposed), "note": "review"}])
        lines = [alarm_line(10.0, ch="n1", boxes=[FAR]), alarm_line(10.0, ch="n2", boxes=[FAR])]
        r = self.run_ok([c1, c2], lines, "--status", st)
        clips = {x["channel"]: x for x in r["clips"]}
        self.assertEqual((clips["n1"]["exposure_s"], clips["n2"]["exposure_s"]), (exposed, exposed))
        n = r["summary"]["normal"]
        self.assertEqual(n["fp"], 2)
        self.assertTrue(math.isfinite(n["fa_per_ch_h"]) and n["fa_per_ch_h"] > 1e6)

    def test_huge_start_times(self):
        clips = [clip(f"n{i}", duration_s=MIN_S, start_s=s, ignore=[{"t0": s - 1.0, "t1": s + 1.0, "note": "review"}])
                 for i, s in enumerate((1e300, -1e300, 1e15, 1.7e308))]
        lines = [alarm_line(0.0, ch=f"n{i}", boxes=[FAR]) for i in range(4)]
        r = self.run_ok(clips, lines)
        self.assertEqual(r["summary"]["normal"]["fp"], 4)


class RandomExtremesTests(unittest.TestCase):
    """Seeded search over the edges the validators allow: clip starts near 0 and huge, durations at
    the minimum, span edges one ulp off the clip edges, subnormal edges, narrowed and typed spans,
    false alarms inside, outside and at the edges, every unit size and the highest confidence."""

    CASES = 400

    def test_no_input_makes_the_report_non_finite(self):
        rng = random.Random(20261221)
        checked = 0
        for k in range(self.CASES):
            clips, alarms, cfg, status = self.case(rng)
            with self.subTest(case=k):
                gt = parse_gt({"version": 1, "clips": clips})
                run = RunData(run=1, events_path="events.jsonl", alarms=alarms)
                report = build_report(evaluate(gt, [run], cfg, allow_unmapped=True, status=status))
                strict_loads(json.dumps(report, allow_nan=False))
                for typ, block in normal_blocks(report):
                    for key in ("fa_per_ch_h", "fa_upper"):
                        v = block[key]
                        self.assertTrue(v is None or math.isfinite(v), (typ, key, v))
                    self.assertIn(block["fa_gate"], ("pass", "fail", "insufficient", "n/a"))
                checked += 1
        self.assertEqual(checked, self.CASES)

    @staticmethod
    def case(rng: random.Random):
        starts = (0.0, TINY, -TINY, -MIN_S / 2, 1e-300, 1.0, 123456.789, 1e15, 1e300, -1e300)
        durations = (MIN_S, math.nextafter(MIN_S, 1.0), 0.0015, 1.0, 3.0, 60.0, 61.5, gt_mod.MAX_DURATION_S)
        clips, alarms, entries = [], [], []
        line = 0
        for i in range(rng.randint(1, 4)):
            ch = f"n{i}"
            s, d = rng.choice(starts), rng.choice(durations)
            lo, hi = s, s + d
            edges = [lo, hi, below(lo), below(hi), math.nextafter(lo, math.inf), math.nextafter(hi, math.inf),
                     (lo + hi) / 2, below((lo + hi) / 2), TINY, -TINY, 1e-310, 0.0, lo - 1.0, hi + 1.0]
            spans = []
            for _ in range(rng.randint(0, 5)):
                a, b = sorted((rng.choice(edges), rng.choice(edges)))
                span = {"t0": a, "t1": b, "note": "review"}
                scope = rng.random()
                if scope < 0.3:
                    span["type"] = rng.choice(("intrusion", "loitering"))
                if scope < 0.15:
                    span["zone" if rng.random() < 0.5 else "event_id"] = rng.choice(("z1", "inc-1"))
                spans.append(span)
            clips.append(clip(ch, duration_s=d, start_s=s, ignore=spans))
            for _ in range(rng.randint(0, 4)):
                line += 1
                t = rng.choice(edges + [hi + 5.0, lo - 5.0])
                typ = rng.choice(("intrusion", "loitering"))
                alarms.append(AlarmRecord(run=1, line=line, channel=ch, type=typ, zone=rng.choice(("z1", "z2")), t=t,
                                          box_t=t, boxes=(tuple(FAR),), event_id=rng.choice(("inc-1", f"inc-{line}"))))
            observed = rng.choice((None, 0, 1, 2, 7, 1 << 20))
            entries.append(StatusChannel(ch, "finished", TOP_FPS if rng.random() < 0.7 else 5.0, observed))
        cfg = EvalConfig(unit_s=rng.choice((0.0, 1.0, 60.0)),
                         confidence=rng.choice((0.5, 0.95, TOP_CONFIDENCE)), types=("intrusion", "loitering"))
        status = [StatusData(run=1, path="status.json", sha256="0" * 64, channels=tuple(entries))] \
            if rng.random() < 0.4 else None
        return clips, alarms, cfg, status


if __name__ == "__main__":
    unittest.main()
