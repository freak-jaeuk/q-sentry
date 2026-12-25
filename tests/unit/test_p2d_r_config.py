"""ENGINE_VERSION rules-2 and the per-line key ``band_min_h`` (decisions P2D-01, P2D-05).

* ``rules.config.ENGINE_VERSION`` is "rules-2": one bump for P2D-01, P2D-05 and the rule
  changes of the P2 review fixes (P2R items); it is part of every ruleset_id.
* ``band_min_h`` (per entry of ``lines``): a number 0..1 (not a bool, not a string), default 0.05
  (proposal); part of ``asdict(LineConfig)`` and so of ruleset_id. Before the decision the key was
  unknown (ConfigError).
"""

from __future__ import annotations

import copy
import unittest
from dataclasses import asdict, fields
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.config import ConfigError
from qsentry.rules import ENGINE_VERSION, LineConfig, parse_channel_rules, parse_schedules, ruleset_id
from qsentry.rules import config as rules_config

FENCE = {"id": "fence", "points": [[0.5, 0.1], [0.5, 0.9]]}
RAW = {"lines": [FENCE], "rules": [{"id": "x", "type": "line_crossing", "line": "fence"}]}


def parse(line_update: dict | None = None):
    raw = copy.deepcopy(RAW)
    raw["lines"][0].update(line_update or {})
    return parse_channel_rules(raw, parse_schedules(None), "channels[0]")


class EngineVersionTests(unittest.TestCase):
    def test_engine_version_is_rules_2(self):
        self.assertEqual(ENGINE_VERSION, "rules-2")
        self.assertEqual(rules_config.ENGINE_VERSION, "rules-2")

    def test_engine_version_is_part_of_the_ruleset_id(self):
        cfg = parse()
        rid = ruleset_id(cfg)
        with mock.patch.object(rules_config, "ENGINE_VERSION", "rules-1"):
            self.assertNotEqual(ruleset_id(cfg), rid)
        self.assertEqual(ruleset_id(cfg), rid)


class BandMinHTests(unittest.TestCase):
    def test_default_and_field(self):
        line = parse().lines[0]
        self.assertEqual(line.band_min_h, 0.05)
        self.assertEqual(asdict(line)["band_min_h"], 0.05)
        # Keyword construction without the new key keeps working, and the old fields keep their order.
        self.assertEqual(LineConfig(id="a", points=((0.0, 0.0), (1.0, 1.0))).band_min_h, 0.05)
        names = [f.name for f in fields(LineConfig)]
        self.assertEqual(names[:8], ["id", "points", "band", "classes", "min_height", "max_height", "min_score",
                                     "preset"])

    def test_accepted_values(self):
        for value, want in ((0, 0.0), (0.0, 0.0), (0.1, 0.1), (1, 1.0), (1.0, 1.0)):
            with self.subTest(value=value):
                got = parse({"band_min_h": value}).lines[0].band_min_h
                self.assertEqual(got, want)
                self.assertIsInstance(got, float)

    def test_rejected_values(self):
        for value in (True, False, "0.05", None, [0.05], -0.01, 1.01, float("nan"), float("inf"), 10 ** 400):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ConfigError, r"channels\[0\]\.lines\[0\]\.band_min_h"):
                    parse({"band_min_h": value})

    def test_not_a_zone_key(self):
        raw = {"zones": [{"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]],
                          "band_min_h": 0.05}],
               "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]}
        with self.assertRaisesRegex(ConfigError, r"unknown key"):
            parse_channel_rules(raw, parse_schedules(None), "channels[0]")

    def test_part_of_the_ruleset_id(self):
        rid = ruleset_id(parse())
        self.assertEqual(rid, ruleset_id(parse({"band_min_h": 0.05})))  # an explicit default: the same ruleset
        self.assertNotEqual(rid, ruleset_id(parse({"band_min_h": 0.1})))
        self.assertNotEqual(rid, ruleset_id(parse({"band_min_h": 0})))


if __name__ == "__main__":
    unittest.main()
