"""Shared declarations of the P2D implementation (decisions P2D-02, P2D-08, P2D-12).

These pin the names that several parts of the code rely on: the per-cause alarm counter keys
(P2D-02), the media line detail keys gop_s and preroll_within_gop (P2D-12) and the status.json keys
the evaluation reads (P2D-08), together with the producers that write them.
"""

import math
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import (ALARM_CAUSES, EVAL_STATUS_CHANNEL_KEYS, EVAL_STATUS_RULES_KEYS,
                                        MEDIA_LINE_DETAIL_KEYS, REFUSED_KEY)


class AlarmCauseKeysTests(unittest.TestCase):
    """P2D-02: the keys of status.json channels[].events.alarms_by_cause, in this order."""

    def test_the_five_causes(self):
        self.assertEqual(ALARM_CAUSES, ("candidate", "confirmed", "periodic", "new_person_candidate",
                                        "new_person_state"))


class MediaLineDetailKeysTests(unittest.TestCase):
    """P2D-12: gop_s and preroll_within_gop are copied into media lines; the older keys keep their order."""

    def test_keys_and_order(self):
        self.assertEqual(MEDIA_LINE_DETAIL_KEYS[:10],
                         ("reason", "requested_start_t", "requested_end_t", "shortfall_s", "exact", "frame_t",
                          "corrupt", "decode_errors", "malformed_packets", "partial_file_left"))
        self.assertEqual(MEDIA_LINE_DETAIL_KEYS[10:], ("gop_s", "preroll_within_gop"))
        for key in ("free_mb", "min_free_mb", REFUSED_KEY, "preroll_shortfalls"):
            self.assertNotIn(key, MEDIA_LINE_DETAIL_KEYS)

    def test_the_incident_layer_copies_them(self):
        from qsentry.events.processor import EventProcessor

        out = EventProcessor._detail_keys({"shortfall_s": 4.0, "gop_s": 2.0, "preroll_within_gop": False,
                                           "free_mb": 3.0})
        self.assertEqual(out, {"shortfall_s": 4.0, "gop_s": 2.0, "preroll_within_gop": False})
        out = EventProcessor._detail_keys({"gop_s": None, "preroll_within_gop": None})
        self.assertEqual(out, {"gop_s": None, "preroll_within_gop": None})
        out = EventProcessor._detail_keys({"gop_s": math.inf, "preroll_within_gop": True})
        self.assertEqual(out, {"gop_s": None, "preroll_within_gop": True})  # never a non-finite number


class EvalStatusKeysTests(unittest.TestCase):
    """P2D-08: the status.json keys qsentry eval --status reads, and the producers that write them."""

    def test_declared_keys(self):
        self.assertEqual(EVAL_STATUS_CHANNEL_KEYS, ("channel_id", "status", "analysis_fps"))
        self.assertEqual(EVAL_STATUS_RULES_KEYS, ("observed",))

    def test_channel_snapshot_has_them(self):
        from qsentry.metrics.counters import CounterRegistry

        snap = CounterRegistry().channel("cam01").snapshot()
        for key in EVAL_STATUS_CHANNEL_KEYS:
            self.assertIn(key, snap)
        self.assertEqual(snap["channel_id"], "cam01")
        self.assertIsInstance(snap["status"], str)
        self.assertIsInstance(snap["analysis_fps"], (int, float))

    def test_rule_engine_stats_have_them(self):
        from qsentry.common.config import parse_config
        from qsentry.rules import ChannelRules

        raw = {"channels": [{"id": "c0", "url": str(ROOT / "tests/data/clips/people_720p25_ippp.mp4"),
                             "zones": [{"id": "z", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}],
                             "rules": [{"id": "i", "type": "intrusion", "zone": "z"}]}]}
        stats = ChannelRules("c0", 0, parse_config(raw, ROOT).rules["c0"]).stats()
        for key in EVAL_STATUS_RULES_KEYS:
            self.assertIn(key, stats)
            self.assertIsInstance(stats[key], int)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
