"""Readers of events.jsonl and candidates.jsonl (contract core keys): alarm lines, evidence time,
unusable boxes, malformed lines (rejected with file and line, or skipped and listed on request)."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import InputError, read_run
from tests.unit.test_eval_support import P1, alarm_line, cand_line, write_jsonl


class ReadRunTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_alarm_lines_and_other_kinds(self):
        events = write_jsonl(self.dir / "events.jsonl", [
            alarm_line(10.0, onset_t=9.0),
            {"kind": "update", "event_id": "x", "ch": "c1", "t": 11.0, "count": 2, "dup_count": 1, "track_ids": [1]},
            alarm_line(20.0, notify="renotify", evidence_t=18.5, boxes=[P1, [None, 1, 2, 3], [5, 5, 5, 9]]),
            {"kind": "end", "event_id": "x", "ch": "c1", "t": 30.0, "reason": "released", "dup_count": 1,
             "duration_s": 20.0},
            {"kind": "channel", "ch": "c1", "t": 31.0, "state": "noisy"},
        ])
        with events.open("a") as f:
            f.write("\n   \n")  # blank lines are skipped
        run = read_run(events, run=3)
        self.assertEqual(run.run, 3)
        self.assertEqual(run.kinds, {"alarm": 2, "update": 1, "end": 1, "channel": 1})
        a1, a2 = run.alarms
        self.assertEqual((a1.run, a1.line, a1.channel, a1.type, a1.zone, a1.t, a1.box_t),
                         (3, 1, "c1", "intrusion", "z1", 10.0, 10.0))
        self.assertEqual(a1.onset_t, 9.0)
        self.assertEqual(a1.boxes, (tuple(P1),))
        self.assertEqual((a2.line, a2.t, a2.box_t, a2.notify), (3, 20.0, 18.5, "renotify"))
        self.assertEqual(a2.boxes, (tuple(P1),))
        self.assertEqual(a2.bad_boxes, 2)  # a null coordinate and a box without area
        self.assertEqual(run.events_sha256, hashlib.sha256(events.read_bytes()).hexdigest())
        self.assertEqual(run.channels(), ["c1"])

    def test_candidates_keep_the_suppressed_ones(self):
        events = write_jsonl(self.dir / "events.jsonl", [alarm_line(10.0)])
        cands = write_jsonl(self.dir / "candidates.jsonl", [
            cand_line(10.0, suppressed=False), cand_line(12.0, reason="merged"), cand_line(13.0, reason=None),
            cand_line(14.0, ch="c2", reason="rate_cap")])
        run = read_run(events, cands)
        self.assertEqual(run.candidate_lines, 4)
        self.assertEqual([(s.line, s.channel, s.t, s.reason) for s in run.suppressed],
                         [(2, "c1", 12.0, "merged"), (3, "c1", 13.0, None), (4, "c2", 14.0, "rate_cap")])
        self.assertEqual(run.channels(), ["c1", "c2"])
        self.assertEqual(len(run.candidates_sha256), 64)

    def test_malformed_lines_name_file_and_line(self):
        cases = [
            ('{"kind": "alarm"', "not JSON"),
            ("[1, 2]", "not a JSON object"),
            ('{"ch": "c1", "t": 1}', "no 'kind'"),
            (json.dumps(dict(alarm_line(1.0), t="1.0")), "'t' must be a finite number"),
            ('{"kind": "alarm", "ch": "c1", "type": "intrusion", "zone": "z1", "t": NaN, "boxes": []}', "not JSON"),
            (json.dumps(alarm_line(1.0, ch="")), "'ch' must be a non-empty string"),
            (json.dumps(alarm_line(1.0, boxes=[[1, 2, 3]])), "[x1, y1, x2, y2]"),
            (json.dumps(alarm_line(1.0, boxes=[[1, 2, "3", 4]])), "numbers or null"),
            (json.dumps({k: v for k, v in alarm_line(1.0).items() if k != "boxes"}), "'boxes' must be a list"),
            (json.dumps(alarm_line(1.0, evidence_t="x")), "'evidence_t'"),
            (json.dumps(alarm_line(1.0, event_id=5)), "'event_id'"),
        ]
        for text, needle in cases:
            path = self.dir / "events.jsonl"
            path.write_text(json.dumps(alarm_line(0.5)) + "\n" + text + "\n", encoding="utf-8")
            with self.assertRaises(InputError, msg=text) as cm:
                read_run(path)
            self.assertIn(f"{path}:2:", str(cm.exception))
            self.assertIn(needle, str(cm.exception))
        path.write_bytes(b'{"kind": "alarm"}\n\xff\xfe\n')
        with self.assertRaises(InputError) as cm:
            read_run(path)
        self.assertIn("events.jsonl:1:", str(cm.exception))  # the first line lacks keys

    def test_wrong_file_kinds(self):
        events = write_jsonl(self.dir / "events.jsonl", [alarm_line(1.0)])
        cands = write_jsonl(self.dir / "candidates.jsonl", [cand_line(1.0)])
        with self.assertRaises(InputError) as cm:
            read_run(cands)
        self.assertIn("events.jsonl file", str(cm.exception))
        with self.assertRaises(InputError) as cm:
            read_run(events, events)
        self.assertIn("candidates.jsonl file", str(cm.exception))
        with self.assertRaises(InputError) as cm:
            read_run(self.dir / "missing.jsonl")
        self.assertIn("cannot read", str(cm.exception))

    def test_skip_bad_lines(self):
        path = self.dir / "events.jsonl"
        lines = [json.dumps(alarm_line(1.0)), '{"kind": "ala', json.dumps(alarm_line(2.0))]  # a write cut short
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        run = read_run(path, skip_bad_lines=True)
        self.assertEqual([a.t for a in run.alarms], [1.0, 2.0])
        self.assertEqual(len(run.bad_lines), 1)
        self.assertIn(":2: not JSON", run.bad_lines[0])


if __name__ == "__main__":
    unittest.main()
