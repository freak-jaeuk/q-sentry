"""Adversarial tests of the rule configuration (qsentry.rules.config) from the branch's tester. Each
test reproduces a validation hole found in review:

* an integer too large for a float raised OverflowError instead of ConfigError;
* ids with a trailing newline passed (``re.match`` with ``$``), and time ranges in other scripts'
  digits passed (``\\d``);
* a schedule with ``holiday_ranges`` but no ``holidays`` (and nothing else) passed although it can
  never arm its rules;
* ``min_score`` on a line passed although lines are crossed by tracks and the key had no effect.
"""

from __future__ import annotations

import copy
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.config import ConfigError
from qsentry.rules import parse_channel_rules, parse_schedules
from qsentry.rules.schedule import wall_seconds

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}
FENCE = {"id": "fence", "points": [[0.5, 0.1], [0.5, 0.9]]}
BASE = {"zones": [GATE], "lines": [FENCE],
        "rules": [{"id": "i", "type": "intrusion", "zone": "gate"},
                  {"id": "t", "type": "intrusion", "zone": "gate", "trigger": "track",
                   "heading": {"deg": 0, "tol_deg": 30}},
                  {"id": "l", "type": "loitering", "zone": "gate"},
                  {"id": "x", "type": "line_crossing", "line": "fence"}]}
HUGE = 10 ** 400  # YAML reads a long digit string as an int that no float can hold


def parse(raw: dict, schedules: dict | None = None):
    return parse_channel_rules(raw, parse_schedules(schedules), "channels[0]")


def mutated(fn) -> dict:
    raw = copy.deepcopy(BASE)
    fn(raw)
    return raw


class HugeIntegerTests(unittest.TestCase):
    def test_every_number_field_reports_a_config_error(self):
        cases = {
            "dwell_s": lambda r: r["rules"][2].update(dwell_s=HUGE),
            "max_gap_s": lambda r: r["rules"][0].update(max_gap_s=HUGE),
            "heading.deg": lambda r: r["rules"][1]["heading"].update(deg=HUGE),
            "heading.tol_deg": lambda r: r["rules"][1]["heading"].update(tol_deg=-HUGE),
            "band": lambda r: r["lines"][0].update(band=HUGE),
            "min_height": lambda r: r["zones"][0].update(min_height=HUGE),
            "polygon": lambda r: r["zones"][0]["polygon"][0].__setitem__(0, HUGE),
            "points": lambda r: r["lines"][0]["points"][1].__setitem__(1, -HUGE),
            "severity": lambda r: r["rules"][0].update(severity=HUGE),
            "enter_n": lambda r: r["zones"][0].update(enter_n=HUGE),
        }
        for name, fn in cases.items():
            with self.subTest(name):
                with self.assertRaises(ConfigError):
                    parse(mutated(fn))
        with self.assertRaises(ConfigError):
            parse_channel_rules(copy.deepcopy(BASE), {}, "channels[0]", dedup_iou=HUGE)

    def test_non_finite_numbers(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value):
                with self.assertRaisesRegex(ConfigError, r"dwell_s: expected a"):
                    parse(mutated(lambda r: r["rules"][2].update(dwell_s=value)))


class IdAndTextTests(unittest.TestCase):
    def test_ids_with_a_trailing_newline(self):
        cases = {
            "zone": lambda r: (r["zones"][0].update(id="gate\n"), [x.update(zone="gate\n") for x in r["rules"][:3]]),
            "line": lambda r: (r["lines"][0].update(id="fence\n"), r["rules"][3].update(line="fence\n")),
            "rule": lambda r: r["rules"][0].update(id="i\n"),
        }
        for name, fn in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(ConfigError, r"id must match"):
                    parse(mutated(fn))
        with self.assertRaisesRegex(ConfigError, r"id 'night\\n' must match"):
            parse_schedules({"night\n": {"daily": ["22:00-06:00"]}})
        # ordinary ids still pass
        self.assertEqual([r.id for r in parse(copy.deepcopy(BASE)).rules], ["i", "t", "l", "x"])

    def test_times_and_dates_take_ascii_digits_only(self):
        for bad in ("٢٢:٠٠-٠٦:٠٠", "２２:００-０６:００", "22:00-06:00\n22:00"):
            with self.subTest(bad):
                with self.assertRaises(ConfigError):
                    parse_schedules({"night": {"daily": [bad]}})
        with self.assertRaises(ConfigError):
            parse_schedules({"night": {"daily": ["22:00-06:00"], "holidays": ["٢٠٢٧-٠١-٠١"]}})
        sch = parse_schedules({"night": {"daily": [" 22:00-06:00 "], "holidays": ["2027-01-01"]}})
        self.assertEqual(sch["night"].daily, ("22:00-06:00",))


class ScheduleCanArmTests(unittest.TestCase):
    def test_holiday_ranges_without_holidays_never_arm(self):
        with self.assertRaisesRegex(ConfigError, r"never arm"):
            parse_schedules({"h": {"holiday_ranges": ["00:00-24:00"]}})
        with self.assertRaisesRegex(ConfigError, r"never arm"):
            parse_schedules({"h": {"holidays": [], "holiday_ranges": ["00:00-24:00"], "weekly": {"sat": []}}})

    def test_holiday_only_schedule_is_valid_and_arms_on_holidays(self):
        sch = parse_schedules({"h": {"holidays": ["2027-01-01"], "holiday_ranges": ["09:00-18:00"]}})
        s = sch["h"].compile()
        self.assertTrue(s.active(wall_seconds(2027, 1, 1, 12, 0, 0)))
        self.assertFalse(s.active(wall_seconds(2027, 1, 1, 18, 0, 0)))
        self.assertFalse(s.active(wall_seconds(2027, 1, 2, 12, 0, 0)))  # not a holiday: no ranges


class LineGateTests(unittest.TestCase):
    def test_min_score_on_a_line_is_rejected(self):
        with self.assertRaisesRegex(ConfigError, r"lines\[0\]\.min_score applies to zones only"):
            parse(mutated(lambda r: r["lines"][0].update(min_score=0.5)))
        # the other gates stay valid on lines
        cfg = parse(mutated(lambda r: r["lines"][0].update(classes=["person", "bicycle"], min_height=0.1,
                                                           max_height=0.9, preset=3)))
        line = cfg.lines[0]
        self.assertEqual((line.classes, line.min_height, line.max_height, line.preset, line.min_score),
                         (("person", "bicycle"), 0.1, 0.9, 3, 0.0))


if __name__ == "__main__":
    unittest.main()
