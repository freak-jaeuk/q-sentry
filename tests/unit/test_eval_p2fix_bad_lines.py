"""P2 fix round, P2R-53: ``--skip-bad-lines`` is for a run whose file has a broken line (a write
cut off by a full disk), not for the wrong file. A file whose every line was skipped (results.jsonl
given as --events, or lines of the right kind that all lack a required key) is invalid input
(exit 2) also under the flag, and the skipped lines are counted in full but listed only up to
``MAX_BAD_LISTED``, so a wrong file cannot blow up the report."""

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import InputError, inputs, read_run
from tests.unit.test_eval_cli import run_cli
from tests.unit.test_eval_support import alarm_line, cand_line, clip, ev, write_json, write_jsonl


def results_like(n: int, ch: str = "cam01") -> list[dict]:
    """Lines shaped like results.jsonl (sink/jsonl.py): no 'kind'."""
    return [{"ch": ch, "seq": i, "pts": i * 18000, "t": round(i * 0.2, 6), "src": [1280, 720], "status": "ok",
             "detections": []} for i in range(n)]


class WrongFileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_results_file_as_events_is_rejected_under_the_flag(self):
        path = write_jsonl(self.d / "results.jsonl", results_like(80))
        with self.assertRaises(InputError) as cm:
            read_run(path, skip_bad_lines=True)
        self.assertIn(f"{path}: none of its lines is a valid events.jsonl line (80 malformed)", str(cm.exception))

    def test_an_events_file_as_candidates_is_rejected_under_the_flag(self):
        events = write_jsonl(self.d / "events.jsonl", [alarm_line(1.0)])
        with self.assertRaises(InputError) as cm:
            read_run(events, events, skip_bad_lines=True)
        self.assertIn(f"{events}: none of its lines is a valid candidates.jsonl line (1 malformed)", str(cm.exception))
        # the events file's own bad lines do not count against the candidates file, and vice versa
        mixed = write_jsonl(self.d / "mixed.jsonl", [alarm_line(1.0), {"no": "kind"}])
        cands = write_jsonl(self.d / "candidates.jsonl", [cand_line(1.0), {"no": "suppressed"}])
        run = read_run(mixed, cands, skip_bad_lines=True)
        self.assertEqual((len(run.alarms), len(run.suppressed), run.bad_line_count), (1, 1, 2))

    def test_empty_files_are_runs_without_lines(self):
        events = self.d / "events.jsonl"
        events.write_text("\n  \n", encoding="utf-8")
        cands = write_jsonl(self.d / "candidates.jsonl", [])
        run = read_run(events, cands, skip_bad_lines=True)
        self.assertEqual((run.alarms, run.suppressed, run.bad_line_count, run.kinds), ([], [], 0, {}))

    def test_cli_exits_2_for_the_wrong_file(self):
        # normal footage: with the right (empty) events file the FA gate is judged; with results.jsonl
        # and --skip-bad-lines the tool used to evaluate zero alarms and exit 0
        gt = write_json(self.d / "gt.json", {"version": 1, "clips": [clip("cam01", duration_s=3600.0)]})
        results = write_jsonl(self.d / "results.jsonl", results_like(50))
        code, text, err = run_cli("--gt", gt, "--events", results, "--skip-bad-lines", "--gate", "--quiet")
        self.assertEqual((code, text), (2, ""))
        self.assertIn("none of its lines is a valid events.jsonl line (50 malformed); is this the right file?", err)
        code, _, err = run_cli("--gt", gt, "--events", results, "--gate", "--quiet")  # without the flag, as before
        self.assertEqual(code, 2)
        self.assertIn("results.jsonl:1: no 'kind' string", err)


def alarm_without_zone_and_boxes(i: int) -> dict:
    """An alarm line of the right kind that lacks required keys (``zone``, ``boxes``)."""
    return {"kind": "alarm", "event_id": f"inc-{i}", "ch": "cam01", "type": "intrusion", "t": float(i)}


def suppressed_without_ch(i: int) -> dict:
    """A suppressed candidates.jsonl line that lacks ``ch``."""
    line = cand_line(float(i), ch="cam01")
    del line["ch"]
    return line


class MalformedLinesOnlyTests(unittest.TestCase):
    """Review round 1 (R1-1): a line is valid only once it was read without a problem. A line with
    a ``kind`` string or a boolean ``suppressed`` that then fails (a missing key) does not make the
    file valid, so a file of such lines is rejected like a results.jsonl."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_alarm_lines_that_all_lack_a_key_are_rejected(self):
        path = write_jsonl(self.d / "bad_alarms.jsonl", [alarm_without_zone_and_boxes(i) for i in range(50)])
        with self.assertRaises(InputError) as cm:
            read_run(path, skip_bad_lines=True)
        self.assertIn(f"{path}: none of its lines is a valid events.jsonl line (50 malformed)", str(cm.exception))
        # one valid line (of any kind) keeps the file: the malformed lines are skipped and counted
        ok = write_jsonl(self.d / "one_ok.jsonl", [alarm_without_zone_and_boxes(i) for i in range(50)]
                         + [{"kind": "end", "event_id": "inc-0", "ch": "cam01", "t": 60.0}])
        run = read_run(ok, skip_bad_lines=True)
        self.assertEqual((run.alarms, run.bad_line_count, run.kinds), ([], 50, {"alarm": 50, "end": 1}))

    def test_an_update_line_that_fails_as_merge_evidence_is_not_valid(self):
        bad = {"kind": "update", "cause": "new_person", "type": "intrusion", "ch": "cam01", "zone": "z1",
               "t": 5.0, "event_id": "inc", "boxes": [[1, 2, 3]]}
        path = write_jsonl(self.d / "bad_updates.jsonl", [bad, bad])
        with self.assertRaises(InputError) as cm:
            read_run(path, skip_bad_lines=True)
        self.assertIn("none of its lines is a valid events.jsonl line (2 malformed)", str(cm.exception))

    def test_suppressed_lines_that_all_lack_a_key_are_rejected(self):
        events = write_jsonl(self.d / "events.jsonl", [alarm_line(1.0, ch="cam01")])
        cands = write_jsonl(self.d / "candidates.jsonl", [suppressed_without_ch(i) for i in range(20)])
        with self.assertRaises(InputError) as cm:
            read_run(events, cands, skip_bad_lines=True)
        self.assertIn(f"{cands}: none of its lines is a valid candidates.jsonl line (20 malformed)",
                      str(cm.exception))
        ok = write_jsonl(self.d / "candidates_ok.jsonl", [suppressed_without_ch(i) for i in range(20)]
                         + [cand_line(30.0, ch="cam01", suppressed=False)])
        run = read_run(events, ok, skip_bad_lines=True)
        self.assertEqual((len(run.alarms), run.suppressed, run.bad_line_count, run.candidate_lines),
                         (1, [], 20, 21))

    def test_cli_exits_2_under_the_gate(self):
        # the review's case: on normal footage these lines used to read as zero alarms, exit 0
        gt = write_json(self.d / "gt.json", {"version": 1, "clips": [clip("cam01", duration_s=3600.0)]})
        events = write_jsonl(self.d / "bad_alarms.jsonl", [alarm_without_zone_and_boxes(i) for i in range(50)])
        code, text, err = run_cli("--gt", gt, "--events", events, "--skip-bad-lines", "--gate", "--quiet")
        self.assertEqual((code, text), (2, ""), err)
        self.assertIn("none of its lines is a valid events.jsonl line (50 malformed); is this the right file?", err)
        good = write_jsonl(self.d / "events.jsonl", [alarm_line(1.0, ch="cam01")])
        cands = write_jsonl(self.d / "candidates.jsonl", [suppressed_without_ch(i) for i in range(20)])
        code, text, err = run_cli("--gt", gt, "--events", good, "--candidates", cands, "--skip-bad-lines",
                                  "--quiet")
        self.assertEqual((code, text), (2, ""), err)
        self.assertIn("none of its lines is a valid candidates.jsonl line (20 malformed)", err)


class BadLineCapTests(unittest.TestCase):
    def test_messages_are_capped_and_the_total_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "events.jsonl"
            path.write_text(json.dumps(alarm_line(10.4, ch="cam01")) + "\n" + "{oops\n" * 1000, encoding="utf-8")
            run = read_run(path, skip_bad_lines=True)
            self.assertEqual((len(run.alarms), len(run.bad_lines)), (1, 100))
            self.assertEqual((run.bad_line_count, getattr(inputs, "MAX_BAD_LISTED", None)), (1000, 100))
            self.assertIn(f"{path}:2: not JSON", run.bad_lines[0])
            self.assertIn(f"{path}:101: not JSON", run.bad_lines[-1])
            gt = write_json(Path(d) / "gt.json", {"version": 1, "clips": [clip("cam01", [ev("e1", 10.0)])]})
            out = Path(d) / "report.json"
            code, text, _ = run_cli("--gt", gt, "--events", path, "--skip-bad-lines", "--out", out)
            self.assertEqual(code, 0)
            self.assertIn("1000 malformed line(s) skipped", text)
            runs = json.loads(out.read_text())["inputs"]["runs"]
            self.assertEqual((runs[0]["bad_lines_total"], len(runs[0]["bad_lines"])), (1000, 100))


if __name__ == "__main__":
    unittest.main()
