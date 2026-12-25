"""Prometheus export of P2D-02 and P2D-11.

* P2D-02: the incident layer's per-cause alarm counts (status.json ``channels[].events.alarms_by_cause``)
  are exported as one labelled counter family right after the per-channel event metrics, five lines
  per channel in ``ALARM_CAUSES`` order; a key missing from an older stats dict reads 0.
* P2D-11: retention health as gauges after the media block, once a sweep has been attempted (with
  media on or off): ``qsentry_retention_hold_error`` (1 while the report has a hold_error),
  ``qsentry_retention_errors`` and ``qsentry_retention_consecutive_failures`` (0 when absent, as in
  the report of a sweep that raised).

The Pipeline is a stand-in without a model, as in test_p2fix_status_write.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401
from qsentry.common.event_types import ALARM_CAUSES
from qsentry.metrics.counters import CounterRegistry
from tests.unit.test_p2fix_status_write import stand_in


class StubEvents:
    def __init__(self, channels: dict) -> None:
        self.channels = channels

    def stats_all(self) -> dict:
        return {"channels": self.channels, "totals": {}}


def events_stats(alarms_by_cause: dict | None) -> dict:
    st = {"alarms": 4, "candidates": 6, "incidents_opened": 2, "incidents_open": 1, "noisy": 0,
          "suppressed": {"merged": 2}}
    if alarms_by_cause is not None:
        st["alarms_by_cause"] = alarms_by_cause
    return st


class Case(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        p = stand_in(Path(self._tmp.name))
        p.registry = CounterRegistry()
        p.channels, p.counters = [], []
        p.events = p.rules = p.media = p.sweeper = None
        p._retention_report = None
        self.p = p

    def lines(self) -> list[str]:
        return self.p.prometheus_text().splitlines()


class AlarmsByCauseTests(Case):
    def test_five_lines_per_channel_in_cause_order(self):
        self.p.events = StubEvents({
            "cam01": events_stats({"candidate": 3, "confirmed": 1, "periodic": 0, "new_person_candidate": 2,
                                   "new_person_state": 5}),
            "cam02": events_stats({"candidate": 1}),  # an older stats dict: the other causes read 0
            "cam03": events_stats(None),
        })
        lines = self.lines()
        head = lines.index("# TYPE qsentry_channel_alarms_by_cause_total counter")
        body = lines[head + 1:head + 1 + 15]
        expected = []
        for cid, values in (("cam01", (3, 1, 0, 2, 5)), ("cam02", (1, 0, 0, 0, 0)), ("cam03", (0, 0, 0, 0, 0))):
            for cause, n in zip(ALARM_CAUSES, values):
                expected.append(f'qsentry_channel_alarms_by_cause_total{{channel="{cid}",cause="{cause}"}} {n}')
        self.assertEqual(body, expected)
        self.assertLess(lines.index("# TYPE qsentry_channel_suppressed_total counter"), head)
        self.assertIn('qsentry_channel_alarms_total{channel="cam01"} 4', lines)  # unchanged

    def test_no_family_without_the_incident_layer(self):
        self.assertFalse(any("alarms_by_cause" in x for x in self.lines()))


class RetentionGaugeTests(Case):
    def gauges(self) -> dict[str, str]:
        out = {}
        for line in self.lines():
            if line.startswith("qsentry_retention_"):
                name, value = line.split(" ")
                out[name] = value
        return out

    def test_hold_error_errors_and_failures(self):
        self.p.sweeper = object()  # media off: the sweeper still runs (design 16장)
        self.assertEqual(self.gauges(), {})  # before the first sweep attempt
        self.p._retention_report = {"deleted": 0, "errors": 2, "hold_error": "legal hold file not found: x",
                                    "error": None, "consecutive_failures": 0}
        self.assertEqual(self.gauges(), {"qsentry_retention_hold_error": "1", "qsentry_retention_errors": "2",
                                         "qsentry_retention_consecutive_failures": "0"})
        text = self.p.prometheus_text()
        for name in ("hold_error", "errors", "consecutive_failures"):
            self.assertIn(f"# TYPE qsentry_retention_{name} gauge\nqsentry_retention_{name} ", text)
        self.p._retention_report = {"deleted": 3, "errors": 0, "hold_error": None, "error": None,
                                    "consecutive_failures": 0}
        self.assertEqual(self.gauges()["qsentry_retention_hold_error"], "0")
        # a sweep that raised: no counts in the report
        self.p._retention_report = {"error": "OSError: boom", "failed_at": "x", "consecutive_failures": 3,
                                    "last_success_at": None}
        self.assertEqual(self.gauges(), {"qsentry_retention_hold_error": "0", "qsentry_retention_errors": "0",
                                         "qsentry_retention_consecutive_failures": "3"})

    def test_after_the_media_block(self):
        class Media:
            def stats(self):
                return {"requests": 2, "clips_complete": 1}

        self.p.media = Media()
        self.p.sweeper = object()
        self.p._retention_report = {"errors": 0, "hold_error": None, "consecutive_failures": 0}
        lines = self.lines()
        self.assertLess(lines.index("qsentry_media_requests 2"), lines.index("qsentry_retention_hold_error 0"))


if __name__ == "__main__":
    unittest.main()
