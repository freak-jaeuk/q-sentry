"""A worker REPORT whose channel values status.json cannot carry for the evaluation is rejected
(supervisor, decision P2D-13; the follow-up of the signed 64-bit report check).

``qsentry eval --status`` (``eval.inputs.read_status``, decision P2D-08) refuses with exit 2 a
status.json whose ``channels[].analysis_fps`` is not a number > 0 and at most ``MAX_ANALYSIS_FPS``
(1000), or whose ``channels[].status`` is not a string. The supervisor copied a report's channel
values into the counters as they came, so one report with analysis_fps 5000, 0 or -3, or status 7,
made the product write a status.json that its own evaluation refused. Such a report is now rejected
like every other unusable report (``_checked_report``): it is never tried again, the consumer
quarantines the connection and counts ``bad_reports``, a warning names the worker, nothing of the
report is applied and the last good report stays the worker's report.

* analysis_fps: a JSON number (not a boolean) whose value as status.json writes it (rounded to 3
  decimals by ``ChannelCounters.snapshot``) is > 0 and at most the evaluation's bound. The bound is
  one constant in ``common/event_types`` that the evaluation and the supervisor both import.
* status: one of the statuses a channel has (those the ingest thread writes, the counters' initial
  ``starting`` and the supervisor's own ``worker_stale`` and ``worker_lost``).
* Unchanged: reports without these keys, every status the ingest thread writes, the rates the
  product can have (``pipeline.sample_fps`` 0.5..30 stepped down to 0.4 of it: 0.2..30 per second)
  and the bound itself (1000 is accepted, as by the evaluation).
"""

from __future__ import annotations

import ast
import io
import json
import re
import tempfile
import tokenize
import unittest
from pathlib import Path

from tests import ROOT
from qsentry import supervisor
from qsentry.common import event_types
from qsentry.eval import inputs as eval_inputs
from qsentry.eval.inputs import InputError, read_status
from qsentry.metrics.counters import ChannelCounters
from tests.unit.test_p2d_s_supervisor import Case

# Values a report may not carry, each refused by the evaluation once status.json holds it
REFUSED_FPS = (5000, 0, -3, 1000.001, 0.0004, 1e-300, -0.0, 5e-324)
REFUSED_STATUS = (7, None, True, ["finished"], {"state": "finished"}, 0.5)
# Strings the evaluation reads (a channel that did not finish), but no channel has such a status
NO_SUCH_STATUS = ("bogus", "", "FINISHED", "finished ", "worker")
# The product's own rates and the evaluation's bound: accepted
GOOD_FPS = (0.2, 0.5, 1, 3, 5, 5.0, 12.0, 18.0, 30, 30.000000000000004, 0.001, 999.9999, 1000, 1000.0)


def status_file(directory: Path, counters: ChannelCounters) -> Path:
    """A status.json with the counters' snapshot as its only channel (the keys the eval reads)."""
    path = directory / f"status_{len(list(directory.iterdir()))}.json"
    snap = counters.snapshot()
    path.write_text(json.dumps({"channels": [{"channel_id": snap["channel_id"], "status": snap["status"],
                                              "analysis_fps": snap["analysis_fps"],
                                              "rules": {"observed": 10}}]}))
    return path


class _Base(Case):
    def setUp(self) -> None:
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.d = Path(self._tmp.name)

    def assert_rejected(self, iw, w, rep: dict, label: str) -> None:
        before = len(self.rc.rejected)
        self.advance(61.0)  # past the warning's rate limit
        self.report(w, counters={"samples": 5, "packets": 25})  # a good report just now: the worker is not stale
        iw.poll()
        self.put(w, json.dumps(rep).encode())
        with self.assertLogs("qsentry.supervisor", level="WARNING") as logs:
            iw.poll()  # returns normally
        self.assertEqual(len(self.rc.rejected), before + 1, f"{label}: not rejected")
        self.assertEqual(self.rc.rejected[-1][0], self.consumer.infos[0].conn_id)
        self.assertIn("ingest worker 0", logs.output[0])
        self.assertEqual(w.report_ns, self.report_ns)  # taken: never tried again
        # nothing of the report is applied: channel 0 was good, channel 1 carried the bad value
        self.assertEqual((self.counters[0].samples, self.counters[1].samples), (5, 5), label)
        self.assertEqual((self.counters[1].status, self.counters[1].analysis_fps), ("streaming", 5.0), label)
        self.assertEqual(w.report["next_seq"], {"0": 0, "1": 0}, label)  # the last good report stays
        iw.poll()
        self.assertEqual(len(self.rc.rejected), before + 1, f"{label}: tried again")
        self.report(w, counters={"samples": 5, "packets": 25})  # a good one again: applied as usual
        iw.poll()
        self.assertEqual((w.state, len(self.rc.rejected)), ("running", before + 1), label)

    def assert_applied(self, iw, w, entry: dict, label: str) -> None:
        before = len(self.rc.rejected)
        rep = self.good(w)
        rep["channels"]["1"].update(entry)
        self.put(w, json.dumps(rep).encode())
        iw.poll()
        self.assertEqual(len(self.rc.rejected), before, f"{label}: rejected")
        self.assertEqual((self.counters[0].samples, self.counters[1].samples), (9, 9), label)
        for key, value in entry.items():
            self.assertEqual(getattr(self.counters[1], key), value, label)


class RejectedChannelValuesTests(_Base):
    def test_an_analysis_fps_the_evaluation_refuses_rejects_the_report(self):
        iw, w = self.two_channels()
        for value in REFUSED_FPS:
            with self.subTest(analysis_fps=value):
                rep = self.good(w)
                rep["channels"]["1"]["analysis_fps"] = value
                self.assert_rejected(iw, w, rep, f"analysis_fps {value!r}")

    def test_an_analysis_fps_that_is_no_number_rejects_the_report(self):
        iw, w = self.two_channels()
        for value in (True, False, "5", None, [5.0], {"fps": 5.0}):
            with self.subTest(analysis_fps=value):
                rep = self.good(w)
                rep["channels"]["1"]["analysis_fps"] = value
                self.assert_rejected(iw, w, rep, f"analysis_fps {value!r}")

    def test_a_status_no_channel_has_rejects_the_report(self):
        iw, w = self.two_channels()
        for value in REFUSED_STATUS + NO_SUCH_STATUS:
            with self.subTest(status=value):
                rep = self.good(w)
                rep["channels"]["1"]["status"] = value
                self.assert_rejected(iw, w, rep, f"status {value!r}")

    def test_the_warning_says_which_value(self):
        iw, w = self.two_channels()
        rep = self.good(w)
        rep["channels"]["1"]["analysis_fps"] = 5000
        self.put(w, json.dumps(rep).encode())
        with self.assertLogs("qsentry.supervisor", level="WARNING") as logs:
            iw.poll()
        self.assertIn("analysis_fps", logs.output[0])
        self.assertIn("channel 1", self.rc.rejected[-1][1])
        rep = self.good(w)
        rep["channels"]["0"]["status"] = 7
        self.put(w, json.dumps(rep).encode())
        with self.assertLogs("qsentry.supervisor", level="WARNING"):
            self.advance(61.0)
            iw.poll()
        self.assertIn("status", self.rc.rejected[-1][1])
        self.assertIn("channel 0", self.rc.rejected[-1][1])

    def test_a_huge_status_text_is_cut_in_the_reason(self):
        iw, w = self.two_channels()
        rep = self.good(w)
        rep["channels"]["1"]["status"] = "x" * 100_000
        self.put(w, json.dumps(rep).encode())
        with self.assertLogs("qsentry.supervisor", level="WARNING") as logs:
            iw.poll()
        self.assertEqual(len(self.rc.rejected), 1)
        self.assertLessEqual(len(self.rc.rejected[0][1]), 300)
        self.assertLess(len(logs.output[0]), 1000)


class AcceptedChannelValuesTests(_Base):
    def test_the_product_rates_and_the_bound_are_applied(self):
        iw, w = self.two_channels()
        for value in GOOD_FPS:
            with self.subTest(analysis_fps=value):
                self.assert_applied(iw, w, {"analysis_fps": value}, f"analysis_fps {value!r}")

    def test_every_status_the_product_writes_is_applied(self):
        # the ingest thread's assignments (ingest/channel.py), the counters' initial value and the
        # supervisor's own: a report carrying any of them is a valid report
        found = set()
        for rel in ("src/qsentry/ingest/channel.py", "src/qsentry/supervisor.py"):
            found |= set(re.findall(r"\.status\s*=\s*\"([a-z_]+)\"", (ROOT / rel).read_text(encoding="utf-8")))
        found.add(ChannelCounters("c").status)
        self.assertTrue({"starting", "streaming", "reconnecting", "finished", "failed", "stopped", "worker_stale",
                         "worker_lost"} <= found, found)
        iw, w = self.two_channels()
        for value in sorted(found):
            with self.subTest(status=value):
                self.assert_applied(iw, w, {"status": value}, f"status {value!r}")

    def test_a_report_without_these_keys_keeps_the_values(self):
        iw, w = self.two_channels()
        self.counters[1].analysis_fps = 3.0
        rep = self.good(w)
        del rep["channels"]["1"]["status"]
        self.put(w, json.dumps(rep).encode())
        iw.poll()
        self.assertEqual(self.rc.rejected, [])
        self.assertEqual((self.counters[1].samples, self.counters[1].status, self.counters[1].analysis_fps),
                         (9, "streaming", 3.0))

    def test_a_real_worker_report_is_applied(self):
        # what a worker sends: ChannelCounters.ingest_report() of its own counters
        iw, w = self.two_channels()
        for fps, status in ((30.0, "streaming"), (0.2, "reconnecting"), (5.0, "finished")):
            with self.subTest(fps=fps, status=status):
                c = ChannelCounters("x")
                c.status, c.base_fps, c.analysis_fps, c.samples = status, fps, fps, 11
                rep = {"pid": w.pid, "final": False, "finished": False, "next_seq": {"0": 1, "1": 1},
                       "channels": {"0": c.ingest_report(), "1": c.ingest_report()}}
                before = len(self.rc.rejected)
                self.put(w, json.dumps(rep).encode())
                iw.poll()
                self.assertEqual(len(self.rc.rejected), before)
                self.assertEqual((self.counters[1].status, self.counters[1].analysis_fps), (status, fps))


class StatusFileTests(_Base):
    """What the supervisor accepts, status.json carries and the evaluation reads; what it rejects
    would have made the evaluation refuse the product's status.json."""

    def test_accepted_values_give_a_status_file_the_evaluation_reads(self):
        iw, w = self.two_channels()
        for value in GOOD_FPS:
            with self.subTest(analysis_fps=value):
                self.assert_applied(iw, w, {"analysis_fps": value}, f"analysis_fps {value!r}")
                read_status(status_file(self.d, self.counters[1]))  # no InputError

    def test_each_refused_value_would_break_the_status_file(self):
        for entry in [{"analysis_fps": v} for v in REFUSED_FPS] + [{"status": v} for v in REFUSED_STATUS]:
            with self.subTest(entry=entry):
                c = ChannelCounters("c1")
                c.status = "finished"
                c.apply_ingest(entry)  # as the supervisor applied it before the check
                with self.assertRaises(InputError):
                    read_status(status_file(self.d, c))

    def test_the_bound_is_the_one_shared_constant(self):
        bound = event_types.EVAL_STATUS_MAX_ANALYSIS_FPS
        self.assertEqual(bound, 1000.0)
        self.assertIs(eval_inputs.MAX_ANALYSIS_FPS, bound)
        self.assertIs(supervisor.EVAL_STATUS_MAX_ANALYSIS_FPS, bound)
        # no second copy of the number in the code of either reader
        for rel in ("src/qsentry/supervisor.py", "src/qsentry/eval/inputs.py"):
            src = (ROOT / rel).read_text(encoding="utf-8")
            numbers = [t.string for t in tokenize.generate_tokens(io.StringIO(src).readline)
                       if t.type == tokenize.NUMBER and ast.literal_eval(t.string) == bound]
            self.assertEqual(numbers, [], rel)

    def test_the_supervisor_and_the_evaluation_draw_the_line_at_the_same_place(self):
        iw, w = self.two_channels()
        bound = event_types.EVAL_STATUS_MAX_ANALYSIS_FPS
        self.assert_applied(iw, w, {"analysis_fps": bound}, "the bound")
        read_status(status_file(self.d, self.counters[1]))
        rep = self.good(w)
        rep["channels"]["1"]["analysis_fps"] = bound + 0.001
        self.put(w, json.dumps(rep).encode())
        with self.assertLogs("qsentry.supervisor", level="WARNING"):
            self.advance(61.0)
            iw.poll()
        self.assertEqual(len(self.rc.rejected), 1)
        c = ChannelCounters("c1")
        c.apply_ingest({"analysis_fps": bound + 0.001})
        with self.assertRaises(InputError):
            read_status(status_file(self.d, c))


if __name__ == "__main__":
    unittest.main()
