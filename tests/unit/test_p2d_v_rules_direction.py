"""P2D-09: several rules on one key, negative latency and the GT crossing direction.

The evaluation protocol is one rule per (type, zone or line) per evaluation run. The report warns
when a clip's (type, zone) has alarms of two or more rules (``inputs.multi_rule_keys`` and a note)
and counts true positives whose alarm came before t_on (``negative_latency_tps``). A line_crossing
GT event may record its ``direction``; ``--direction LINE=DIR`` keeps, per line, only the GT
events of one direction for a one-direction rule run. Matching itself never tests direction.

Scene (C066): one person crosses line X a->b at 1.2 s, b->a at 3.0 s and a->b at 5.0 s.
"""

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import GtError, build_report, parse_gt, read_run
from tests.unit.test_eval_cli import run_cli
from tests.unit.test_eval_support import P1, alarm, alarm_line, clip, ev, evaluate_one, person, write_json, write_jsonl

CROSSINGS = (("s3-1", 1.2, "a_to_b"), ("s3-2", 3.0, "b_to_a"), ("s3-3", 5.0, "a_to_b"))


def crossing(id: str, t: float, direction: str | None = None, line: str = "X") -> dict:
    d = {"id": id, "type": "line_crossing", "zone": line, "t_on": t, "t_off": t, "boxes": person(P1, 0.0, 8.0)}
    if direction is not None:
        d["direction"] = direction
    return d


def c066_gt(with_direction: bool = True) -> dict:
    events = [crossing(i, t, d if with_direction else None) for i, t, d in CROSSINGS]
    return {"version": 1, "clips": [{"channel": "c1", "duration_s": 8.0, "events": events}]}


def cross(t: float, rule: str, direction: str, **extra) -> dict:
    return alarm_line(t, type="line_crossing", zone="X", boxes=[P1], rule=rule, direction=direction,
                      event_id=f"inc-{rule}-{t}", **extra)


class _Files(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def run_eval(self, gt: dict, lines: list[dict], *argv) -> tuple[int, dict | None, str, str]:
        g = write_json(self.d / "gt.json", gt)
        events = write_jsonl(self.d / "events.jsonl", lines)
        out = self.d / "report.json"
        if out.exists():
            out.unlink()
        code, text, err = run_cli("--gt", g, "--events", events, "--out", out, *argv)
        return code, (json.loads(out.read_text()) if out.exists() else None), text, err


class MultiRuleWarningTests(_Files):
    def test_any_ab_ba_with_the_third_crossing_lost(self):
        # 'any' and 'ab' alarm at 1.2, 'ba' at 3.0; the second crossing was merged into 'any', the
        # third lost by the tracker: the spare alarms are credited to the next crossings at -1.8 s
        # and -2.0 s (recall 1.0 against a true 2/3). The report names the root condition.
        lines = [cross(1.2, "any", "a_to_b"), cross(1.2, "ab", "a_to_b"), cross(3.0, "ba", "b_to_a")]
        code, r, text, err = self.run_eval(c066_gt(False), lines)
        self.assertEqual(code, 0, err)
        b = r["summary"]["types"]["line_crossing"]
        self.assertEqual((b["tp"], b["fn"], b["recall"], b["latency_s"]["min"]), (3, 0, 1.0, -2.0))
        self.assertEqual(b["negative_latency_tps"], 2)
        self.assertEqual(r["inputs"]["multi_rule_keys"],
                         [{"clip": "c1", "type": "line_crossing", "zone": "X", "rules": ["ab", "any", "ba"]}])
        notes = [x for x in text.splitlines() if x.startswith("note:")]
        self.assertTrue(any("one rule per (type, zone or line) per evaluation run" in x and "c1 line_crossing X" in x
                            for x in notes), notes)
        self.assertTrue(any("line_crossing" in x and "2 true positive(s)" in x and "before t_on" in x for x in notes),
                        notes)

    def test_one_rule_gives_no_warning(self):
        lines = [cross(1.2, "any", "a_to_b"), cross(5.0, "any", "a_to_b")]
        code, r, text, err = self.run_eval(c066_gt(False), lines)
        self.assertEqual(code, 0, err)
        self.assertEqual(r["inputs"]["multi_rule_keys"], [])
        self.assertEqual(r["summary"]["types"]["line_crossing"]["negative_latency_tps"], 0)
        self.assertNotIn("one rule per", text)

    def test_ignored_and_false_alarms_count_and_null_rules_do_not(self):
        # two intrusion rules on zone 'entry' of an event-free clip: one alarm in a reviewed span
        gt = {"version": 1, "clips": [{"channel": "n1", "duration_s": 600.0, "normal": True,
                                       "ignore": [{"t0": 0.0, "t1": 20.0, "note": "review"}]}]}
        lines = [alarm_line(10.0, ch="n1", zone="entry", rule="intr-a"),
                 alarm_line(300.0, ch="n1", zone="entry", rule="intr-b"),
                 alarm_line(400.0, ch="n1", zone="gate", rule="intr-a"),
                 alarm_line(410.0, ch="n1", zone="gate", rule=None)]
        code, r, _, err = self.run_eval(gt, lines)
        self.assertEqual(code, 0, err)
        self.assertEqual(r["inputs"]["multi_rule_keys"],
                         [{"clip": "n1", "type": "intrusion", "zone": "entry", "rules": ["intr-a", "intr-b"]}])

    def test_the_rule_key_is_read_leniently(self):
        p = write_jsonl(self.d / "e.jsonl", [cross(1.2, "any", "a_to_b"), dict(cross(2.0, "x", "a_to_b"), rule=5),
                                             {k: v for k, v in cross(3.0, "x", "a_to_b").items() if k != "rule"}])
        self.assertEqual([a.rule for a in read_run(p).alarms], ["any", None, None])


class NegativeLatencySlackTests(unittest.TestCase):
    def test_an_alarm_within_a_microsecond_of_t_on_is_no_negative_latency(self):
        # Times carry 6 decimals, so a TP 0.5 us before t_on is rounding, 2 us before is not
        clips = [clip("c1", [ev("e1", 10.0)]), clip("c2", [ev("e2", 10.0)])]
        b = build_report(evaluate_one(clips, [alarm(10.0 - 5e-7, ch="c1"), alarm(10.0 - 2e-6, ch="c2")]))
        b = b["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["negative_latency_tps"]), (2, 1))


class GtDirectionTests(unittest.TestCase):
    def parse(self, **event) -> list:
        e = dict(crossing("e1", 1.0), **event)
        return parse_gt({"version": 1, "clips": [{"channel": "c1", "duration_s": 8.0, "events": [e]}]}).clips[0].events

    def test_line_crossing_events_may_record_their_direction(self):
        self.assertEqual(self.parse(direction="a_to_b")[0].direction, "a_to_b")
        self.assertEqual(self.parse(direction="b_to_a")[0].direction, "b_to_a")
        self.assertIsNone(self.parse()[0].direction)

    def test_other_values_and_types_are_refused(self):
        for bad in ("any", "A_TO_B", "", None, 1, ["a_to_b"]):
            with self.assertRaises(GtError, msg=repr(bad)) as cm:
                self.parse(direction=bad)
            self.assertIn("events[0].direction", str(cm.exception))
        with self.assertRaises(GtError) as cm:
            self.parse(type="intrusion", direction="a_to_b")
        self.assertIn("line_crossing", str(cm.exception))


class DirectionFilterTests(_Files):
    def test_a_one_direction_run_against_a_gt_of_all_crossings(self):
        # the 'ab' rule alone, nothing lost: it alarms at 1.2 and 5.0 (a->b)
        lines = [cross(1.2, "ab", "a_to_b"), cross(5.0, "ab", "a_to_b")]
        code, r, _, err = self.run_eval(c066_gt(), lines, "--direction", "X=a_to_b")
        self.assertEqual(code, 0, err)
        b = r["summary"]["types"]["line_crossing"]
        self.assertEqual((b["gt_events"], b["tp"], b["fn"], b["recall"]), (2, 2, 0, 1.0))
        self.assertEqual((b["latency_s"]["min"], b["latency_s"]["max"]), (0.0, 0.0))
        self.assertEqual([e["id"] for e in r["clips"][0]["events"]], ["s3-1", "s3-3"])
        self.assertEqual(r["config"]["directions"], {"X": "a_to_b"})
        self.assertEqual(r["inputs"]["direction_filter"], {"X": {"direction": "a_to_b", "kept": 2, "dropped": 1}})
        self.assertEqual(r["inputs"]["gt"]["events"], 3)  # the input as given
        # without the filter all three crossings are evaluated
        code, r, _, err = self.run_eval(c066_gt(), lines)
        self.assertEqual(code, 0, err)
        b = r["summary"]["types"]["line_crossing"]
        self.assertEqual((b["gt_events"], b["tp"], b["fn"]), (3, 2, 1))
        self.assertEqual((r["config"]["directions"], r["inputs"]["direction_filter"]), ({}, {}))

    def test_other_lines_and_types_are_untouched(self):
        gt = c066_gt()
        gt["clips"][0]["events"] += [crossing("y1", 2.0, "b_to_a", line="Y"),
                                     {"id": "i1", "type": "intrusion", "zone": "X", "t_on": 2.0, "t_off": 3.0,
                                      "boxes": person(P1, 0.0, 8.0)}]
        code, r, _, err = self.run_eval(gt, [], "--direction", "X=b_to_a")
        self.assertEqual(code, 0, err)
        self.assertEqual([e["id"] for e in r["clips"][0]["events"]], ["i1", "y1", "s3-2"])  # (t_on, id) order
        self.assertEqual(r["inputs"]["direction_filter"], {"X": {"direction": "b_to_a", "kept": 1, "dropped": 2}})

    def test_an_event_without_direction_on_a_filtered_line_is_an_input_error(self):
        gt = c066_gt()
        del gt["clips"][0]["events"][1]["direction"]
        code, r, text, err = self.run_eval(gt, [], "--direction", "X=a_to_b")
        self.assertEqual((code, text, r), (2, "", None))
        self.assertIn("--direction needs every line_crossing event on line X to record its direction: event s3-2", err)
        code, _, _, err = self.run_eval(gt, [], "--direction", "Y=a_to_b")  # another line: no problem
        self.assertEqual(code, 0, err)

    def test_bad_direction_options(self):
        for argv in (["X=any"], ["X"], ["X=a_to_b", "X=b_to_a"], ["bad line=a_to_b"], ["=a_to_b"]):
            code, _, text, err = self.run_eval(c066_gt(), [], "--direction", *argv)
            self.assertEqual((code, text), (2, ""), argv)
            self.assertIn("--direction", err, argv)


if __name__ == "__main__":
    unittest.main()
