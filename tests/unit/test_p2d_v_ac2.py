"""P2D-15 (a'): the MUST-05 AC2 figure and its neighbours.

The name ``missed_merging`` is retired. ``missed_merged_into_alarm`` (by reason) is the AC2 figure:
FNs explained by a suppressed record (a candidate line or an update new_person line) whose incident
has an alarm line in the run. ``missed_suppressed`` (by reason) is every FN explained by a
suppressed record, and ``missed_suppressed_without_alarm_by_reason`` the remainder. The second
per-type text table names the columns 'merged into alarm (AC2)' and 'suppressed, no alarm' and is
as wide as its cells; the report format is qsentry-eval/2.
"""

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import build_report, evaluate, format_text, read_run
from qsentry.eval.inputs import SuppressedRecord
from qsentry.eval.report import REPORT_FORMAT
from tests.unit.test_eval_support import (FAR, P1, P2, P3, alarm, alarm_line, cand_line, clip, ev, evaluate_one, gt,
                                          person, write_jsonl)

NEW_KEYS = ("missed_merged_into_alarm", "missed_merged_into_alarm_by_reason", "missed_suppressed",
            "missed_suppressed_by_reason", "missed_suppressed_without_alarm_by_reason")


def suppressed(t: float, box, reason: str, alarmed: bool, line: int) -> SuppressedRecord:
    return SuppressedRecord(run=1, line=line, channel="c1", type="intrusion", zone="z1", t=t, boxes=(tuple(box),),
                            reason=reason, event_id=f"inc-{line}", alarmed=alarmed)


def type_blocks(report: dict):
    yield report["summary"]["types"]
    for group in report["by_condition"].values():
        for sub in group.values():
            yield sub["types"]


class SceneTests(unittest.TestCase):
    def files(self, d: Path, events: list[dict], cands: list[dict]):
        return read_run(write_jsonl(d / "events.jsonl", events), write_jsonl(d / "candidates.jsonl", cands))

    def test_scene_p_a_dropped_pending_confirmation(self):
        # confirm_s 3: one person in the zone for 2 s, the pending incident is never confirmed, so
        # events.jsonl has no alarm and the person's candidate is suppressed 'pending'
        with tempfile.TemporaryDirectory() as d:
            run = self.files(Path(d), [{"kind": "channel", "ch": "c1", "t": 0.0, "state": "normal"}],
                             [dict(cand_line(10.2, boxes=[P1], reason="pending"), event_id="inc-P")])
        report = build_report(evaluate(gt(clip("c1", [ev("quick", 10.0, 12.0, boxes=person(P1))],
                                               conditions={"time": "day"})), [run]))
        b = report["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["fn"]), (0, 1))
        self.assertEqual((b["missed_merged_into_alarm"], b["missed_merged_into_alarm_by_reason"]), (0, {}))
        self.assertEqual((b["missed_suppressed"], b["missed_suppressed_by_reason"]), (1, {"pending": 1}))
        self.assertEqual(b["missed_suppressed_without_alarm_by_reason"], {"pending": 1})
        for blocks in type_blocks(report):
            for block in blocks.values():
                self.assertEqual([k for k in block if k.startswith("missed_merging")], [])
                for key in NEW_KEYS:
                    self.assertIn(key, block)
        self.assertFalse(report["clips"][0]["events"][0]["missed_by"]["into_alarm"])
        self.assertEqual((report["format"], REPORT_FORMAT), ("qsentry-eval/2", "qsentry-eval/2"))

    def test_a_merge_into_a_notified_incident_is_the_ac2_figure(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.files(Path(d), [alarm_line(10.0, boxes=[P1], event_id="inc-A")],
                             [dict(cand_line(10.0, suppressed=False), event_id="inc-A"),
                              dict(cand_line(12.2, boxes=[P2], reason="merged"), event_id="inc-A")])
        report = build_report(evaluate(gt(clip("c1", [ev("A", 10.0, 20.0, boxes=person(P1)),
                                                      ev("B", 12.0, 20.0, boxes=person(P2))])), [run]))
        b = report["summary"]["types"]["intrusion"]
        self.assertEqual((b["tp"], b["fn"]), (1, 1))
        self.assertEqual((b["missed_merged_into_alarm"], b["missed_merged_into_alarm_by_reason"]), (1, {"merged": 1}))
        self.assertEqual((b["missed_suppressed"], b["missed_suppressed_by_reason"]), (1, {"merged": 1}))
        self.assertEqual(b["missed_suppressed_without_alarm_by_reason"], {})

    def test_the_identity_and_null_reasons(self):
        c = clip("c1", [ev(f"e{i}", 10.0 + 20 * i, 15.0 + 20 * i, boxes=person(P1)) for i in range(5)], duration_s=200.0)
        recs = [suppressed(10.2, P1, "merged", True, 1), suppressed(30.2, P1, "merged", False, 2),
                suppressed(50.2, P1, None, True, 3), suppressed(70.2, P1, "cooldown", False, 4),
                suppressed(90.2, P1, "rate_cap", True, 5)]
        b = build_report(evaluate_one([c], [], recs))["summary"]["types"]["intrusion"]
        self.assertEqual((b["missed_suppressed"], b["missed_suppressed_by_reason"]),
                         (5, {"cooldown": 1, "merged": 2, "null": 1, "rate_cap": 1}))
        self.assertEqual((b["missed_merged_into_alarm"], b["missed_merged_into_alarm_by_reason"]),
                         (3, {"merged": 1, "null": 1, "rate_cap": 1}))
        self.assertEqual(b["missed_suppressed_without_alarm_by_reason"], {"cooldown": 1, "merged": 1})
        self.assertEqual(b["missed_suppressed"], b["missed_merged_into_alarm"]
                         + sum(b["missed_suppressed_without_alarm_by_reason"].values()))


class TextTableTests(unittest.TestCase):
    def test_scene_s_row_stays_inside_its_column(self):
        # scene S of the P2D-15 brief: B merged into a silent incident (merged), A's new incident
        # capped (rate_cap): '2 (merged 1, rate_cap 1)' with no alarm; an FP outside every window
        c = clip("c1", [ev("C", 10.0, 20.0, boxes=person(P1)), ev("A", 100.0, 110.0, boxes=person(P2)),
                        ev("B", 102.0, 110.0, boxes=person(P3))], duration_s=300.0)
        recs = [suppressed(100.2, P2, "rate_cap", False, 1), suppressed(102.2, P3, "merged", False, 2)]
        report = build_report(evaluate_one([c], [alarm(10.2, boxes=[P1]), alarm(250.0, boxes=[FAR])], recs))
        lines = format_text(report).splitlines()
        i = next(k for k, x in enumerate(lines) if x.startswith("type") and "latency n" in x)
        head, row = lines[i], lines[i + 1]
        cells = [x for x in head.split("  ") if x.strip()]
        self.assertEqual([x.strip() for x in cells], ["type", "latency n", "p50", "p95", "max", "dup ratio",
                                                      "merged into alarm (AC2)", "suppressed, no alarm", "FP reasons"])
        self.assertNotIn("missed (merging)", "\n".join(lines))
        for col, value in (("merged into alarm (AC2)", "0"), ("suppressed, no alarm", "2 (merged 1, rate_cap 1)"),
                           ("FP reasons", "window 1")):
            at = head.index(col)
            self.assertEqual(row[at:at + len(value)], value, (col, row))
            self.assertTrue(at == 0 or row[at - 2:at] == "  ", (col, row))

    def test_long_type_names_and_reasons_never_touch(self):
        typ = "a" * 32
        c = clip("c1", [ev(f"e{i}", 10.0 + 20 * i, 15.0 + 20 * i, type=typ, boxes=person(P1)) for i in range(3)],
                 duration_s=200.0)
        recs = [SuppressedRecord(1, k + 1, "c1", typ, "z1", 10.2 + 20 * k, ((*P1,),), reason=r, alarmed=a)
                for k, (r, a) in enumerate((("a_very_long_reason_name", True), ("another_long_reason", True),
                                            ("x", False)))]
        lines = format_text(build_report(evaluate_one([c], [], recs))).splitlines()
        i = next(k for k, x in enumerate(lines) if x.startswith("type") and "latency n" in x)
        head, row = lines[i], lines[i + 1]
        starts = [head.index(c) for c in ("latency n", "dup ratio", "merged into alarm (AC2)", "suppressed, no alarm",
                                          "FP reasons")]
        for at in starts:
            self.assertEqual(row[at - 2:at], "  ", row)
        self.assertTrue(row.startswith(typ + "  "))
        self.assertIn("2 (a_very_long_reason_name 1, another_long_reason 1)", row)

    def test_long_type_names_keep_the_fixed_width_tables_aligned(self):
        # The first per-type table and the normal-footage table widen their type column
        typ = "b" * 32
        clips = [clip("c1", [ev("e1", 10.0, type=typ)]), clip("n1")]
        report = build_report(evaluate_one(clips, [alarm(10.2, type=typ), alarm(30.0, ch="n1", type=typ, boxes=[FAR])]))
        lines = format_text(report).splitlines()
        head = next(x for x in lines if x.startswith("type") and "recall [95% CI]" in x)
        row = lines[lines.index(head) + 1]
        self.assertEqual(row[:len(typ) + 1], typ + " ")
        self.assertEqual(row[:head.index("GT") + 2].split()[-1], "1")  # GT events, under its header
        head = next(x for x in lines if x.startswith("type") and "specificity [95% CI]" in x)
        rows = lines[lines.index(head) + 1:lines.index(head) + 3]
        self.assertEqual([x[:head.index("units") + 5].split()[-1] for x in rows], ["1", "1"])
        self.assertEqual([x.split()[0] for x in rows], [typ, "all"])
        # short names keep the 16-character column of earlier reports
        short = format_text(build_report(evaluate_one([clip("c1", [ev("e1", 10.0)])], [alarm(10.2)]))).splitlines()
        self.assertTrue(any(x.startswith("intrusion" + " " * 7 + "    1") for x in short), short)


if __name__ == "__main__":
    unittest.main()
