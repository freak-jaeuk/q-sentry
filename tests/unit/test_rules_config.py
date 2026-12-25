"""Rule configuration (qsentry.rules.config): the documented YAML, strict validation, ruleset_id."""

from __future__ import annotations

import copy
import unittest

import yaml

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.config import ConfigError
from qsentry.common.event_types import RuleType
from qsentry.rules import ChannelRules, parse_channel_rules, parse_schedules, ruleset_id

EXAMPLE = """
schedules:
  night: {tz: Asia/Seoul, daily: ['22:00-06:00'], weekly: {sat: ['00:00-24:00']}, holidays: ['2027-01-01'],
          holiday_ranges: ['00:00-24:00']}
  unused: {daily: ['08:00-09:00']}
channels:
  - id: cam01
    url: rtsp://user:pw@10.0.0.5/stream2
    zones:
      - {id: gate, polygon: [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]], anchor: bottom_center, enter_n: 1,
         exit_m: 3, classes: [person]}
      - {id: yard, polygon: [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]], anchor: overlap, overlap_ratio: 0.3,
         classes: [car, truck, bus], min_height: 0.05, preset: 2}
    lines:
      - {id: fence, points: [[0.5, 0.2], [0.5, 0.9]]}
    rules:
      - {id: intr-gate, type: intrusion, zone: gate, severity: 3, schedule: night}
      - {id: loit-gate, type: loitering, zone: gate, dwell_s: 10}
      - {id: cross-fence, type: line_crossing, line: fence, direction: a_to_b}
      - {id: intr-yard, type: intrusion, zone: yard, trigger: track, heading: {deg: 90, tol_deg: 45}, enabled: false}
"""


def example() -> tuple[dict, dict]:
    raw = yaml.safe_load(EXAMPLE)
    return raw["channels"][0], raw["schedules"]


def parse(ch: dict, schedules: dict | None = None):
    return parse_channel_rules(ch, parse_schedules(schedules), "channels[0]")


class ExampleTests(unittest.TestCase):
    def test_documented_example_parses(self):
        ch, sch = example()
        cfg = parse(ch, sch)
        self.assertEqual([z.id for z in cfg.zones], ["gate", "yard"])
        gate, yard = cfg.zones
        self.assertEqual(gate.anchor, "bottom_center")
        self.assertIsNone(gate.overlap_ratio)
        self.assertEqual((gate.enter_n, gate.exit_m, gate.classes), (1, 3, ("person",)))
        self.assertEqual((yard.anchor, yard.overlap_ratio, yard.classes, yard.preset), ("overlap", 0.3,
                                                                                        ("car", "truck", "bus"), 2))
        self.assertEqual(cfg.lines[0].band, 0.02)
        intr, loit, cross, yard_rule = cfg.rules
        self.assertEqual((intr.type, intr.trigger, intr.window, intr.min_hits, intr.max_gap_s, intr.severity),
                         (RuleType.INTRUSION, "id_free", 3, 2, 1.0, 3))
        self.assertEqual((loit.dwell_s, loit.occupancy, loit.stitch), (10.0, False, False))
        self.assertEqual((cross.line, cross.direction), ("fence", "a_to_b"))
        self.assertFalse(yard_rule.enabled)
        h = yard_rule.heading
        self.assertEqual((h.deg, h.tol_deg, h.min_speed), (90.0, 45.0, 0.2))
        self.assertEqual([s.id for s in cfg.schedules], ["night"])  # only the schedules in use
        self.assertEqual([r.id for r in cfg.enabled_rules], ["intr-gate", "loit-gate", "cross-fence"])
        rules = ChannelRules("cam01", 0, cfg)
        self.assertEqual(len(rules.stats()["by_rule"]), 3)

    def test_channel_without_rules(self):
        cfg = parse({"id": "cam02", "url": "x.mp4"})
        self.assertEqual((cfg.zones, cfg.lines, cfg.rules), ((), (), ()))
        rules = ChannelRules("cam02", 1, cfg)
        out = rules.update(seq=0, pts=0, t_s=0.0, wall_s=0.0, src_w=1280, src_h=720, detections=None, tracks=None,
                           observed=True)
        self.assertEqual((out.candidates, out.states), ((), ()))

    def test_config_error_is_the_common_class(self):
        with self.assertRaises(ConfigError):
            parse({"zones": "nope"})
        with self.assertRaises(ValueError):  # ConfigError is a ValueError
            parse({"zones": "nope"})


class RejectionTests(unittest.TestCase):
    def assert_rejected(self, mutate, pattern: str = "", schedules_mutate=None):
        ch, sch = example()
        mutate(ch)
        if schedules_mutate:
            schedules_mutate(sch)
        with self.assertRaises(ConfigError) as cm:
            parse(ch, sch)
        if pattern:
            self.assertRegex(str(cm.exception), pattern)
        return str(cm.exception)

    def test_unknown_keys(self):
        self.assert_rejected(lambda c: c["zones"][0].update(colour="red"), r"unknown key.*colour")
        self.assert_rejected(lambda c: c["lines"][0].update(width=3), r"unknown key.*width")
        self.assert_rejected(lambda c: c["rules"][0].update(sevrity=3), r"unknown key.*sevrity")
        self.assert_rejected(lambda c: c["rules"][3]["heading"].update(speed=1), r"unknown key.*speed")
        self.assert_rejected(lambda c: None, r"unknown key.*daily_ranges",
                             schedules_mutate=lambda s: s["night"].update(daily_ranges=[]))

    def test_keys_of_another_rule_type(self):
        self.assert_rejected(lambda c: c["rules"][0].update(dwell_s=5), r"do not apply to intrusion")
        self.assert_rejected(lambda c: c["rules"][1].update(window=3), r"do not apply to loitering")
        self.assert_rejected(lambda c: c["rules"][2].update(zone="gate"), r"do not apply to line_crossing")

    def test_wrong_types(self):
        cases = [
            (lambda c: c["zones"][0].update(enter_n=True), r"enter_n: expected an integer"),
            (lambda c: c["zones"][0].update(enter_n=1.5), r"enter_n: expected an integer"),
            (lambda c: c["zones"][0].update(exit_m="3"), r"exit_m: expected an integer"),
            (lambda c: c["zones"][0].update(min_height=True), r"min_height: expected a number"),
            (lambda c: c["rules"][0].update(severity=True), r"severity: expected an integer"),
            (lambda c: c["rules"][0].update(severity="3"), r"severity: expected an integer"),
            (lambda c: c["rules"][1].update(dwell_s="10"), r"dwell_s: expected a number"),
            (lambda c: c["rules"][1].update(dwell_s=False), r"dwell_s: expected a number"),
            (lambda c: c["rules"][1].update(occupancy="false"), r"occupancy: expected true or false"),
            (lambda c: c["rules"][1].update(stitch=1), r"stitch: expected true or false"),
            (lambda c: c["rules"][0].update(enabled="yes"), r"enabled: expected true or false"),
            (lambda c: c["lines"][0].update(band="0.02"), r"band: expected a number"),
            (lambda c: c["zones"][0].update(classes="person"), r"classes must be a list"),
            (lambda c: c["zones"][1].update(preset=1.5), r"preset must be"),
            (lambda c: c["rules"][3].update(heading=[90, 45]), r"heading must be a mapping"),
        ]
        for mutate, pattern in cases:
            with self.subTest(pattern):
                self.assert_rejected(mutate, pattern)

    def test_values_and_references(self):
        cases = [
            (lambda c: c["rules"][0].update(severity=0), r"severity must be within 1..5"),
            (lambda c: c["rules"][0].update(severity=6), r"severity must be within 1..5"),
            (lambda c: c["rules"][0].update(window=2, min_hits=3), r"min_hits must not exceed window"),
            (lambda c: c["rules"][0].update(trigger="ids"), r"trigger must be one of"),
            (lambda c: c["rules"][2].update(direction="left"), r"direction must be one of"),
            (lambda c: c["rules"][0].update(type="fall"), r"type must be one of"),
            (lambda c: c["rules"][0].update(zone="nowhere"), r"no zone 'nowhere'"),
            (lambda c: c["rules"][2].update(line="nowhere"), r"no line 'nowhere'"),
            (lambda c: c["rules"][0].update(zone=["gate"]), r"no zone"),
            (lambda c: c["rules"][0].update(schedule="weekend"), r"no schedule 'weekend'"),
            (lambda c: c["rules"][1].update(dwell_s=0), r"dwell_s must be > 0"),
            (lambda c: c["rules"][0].update(max_gap_s=-1), r"max_gap_s must be > 0"),
            (lambda c: c["zones"][0].update(anchor="center"), r"anchor must be one of"),
            (lambda c: c["zones"][0].update(overlap_ratio=0.5), r"overlap_ratio applies to anchor 'overlap' only"),
            (lambda c: c["zones"][1].update(overlap_ratio=0), r"overlap_ratio must be > 0"),
            (lambda c: c["zones"][0].update(classes=["person", "dog"]), r"unknown class 'dog'"),
            (lambda c: c["zones"][0].update(classes=[]), r"at least one class"),
            (lambda c: c["zones"][0].update(classes=["person", "Person"]), r"listed twice"),
            (lambda c: c["zones"][0].update(min_height=0.5, max_height=0.4), r"max_height must be greater"),
            (lambda c: c["zones"][0].update(enter_n=0), r"enter_n must be within"),
            (lambda c: c["lines"][0].update(band=0.6), r"band must be <= 0.5"),
            (lambda c: c["zones"][0].update(polygon=[[0.1, 0.1], [0.2, 0.2]]), r"at least 3"),
            (lambda c: c["zones"][0].update(polygon=[[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]]),
             r"self-intersecting"),
            (lambda c: c["zones"][0].update(polygon=[[0.1, 0.1], [1.5, 0.1], [0.5, 0.5]]), r"within \[0, 1\]"),
            (lambda c: c["zones"][0].update(polygon=[[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]),
             r"zero area|self-intersecting"),
            (lambda c: c["zones"][0].update(polygon=[[0.1, 0.1], [0.1005, 0.1], [0.1, 0.1005]]), r"zero area"),
            (lambda c: c["lines"][0].update(points=[[0.5, 0.5], [0.5, 0.5]]), r"zero length"),
            (lambda c: c["zones"].append(dict(c["zones"][0])), r"duplicate zone id 'gate'"),
            (lambda c: c["lines"].append({"id": "gate", "points": [[0.1, 0.1], [0.2, 0.2]]}), r"duplicate id 'gate'"),
            (lambda c: c["rules"].append(dict(c["rules"][0])), r"duplicate rule id 'intr-gate'"),
            (lambda c: c["rules"][0].update(id="bad id!"), r"id must match"),
            (lambda c: c["rules"][0].update(heading={"deg": 0, "tol_deg": 30}), r"heading needs trigger 'track'"),
            (lambda c: c["rules"][1].update(occupancy=True, heading={"deg": 0, "tol_deg": 30}),
             r"cannot be combined with occupancy"),
            (lambda c: c["rules"][3].update(heading={"deg": 0, "tol_deg": 0}), r"tol_deg must be > 0"),
            (lambda c: c["rules"][3].update(heading={"deg": 0}), r"needs 'deg' and 'tol_deg'"),
            (lambda c: c["rules"][0].pop("zone"), r"needs 'zone'"),
            (lambda c: c["zones"][0].pop("polygon"), r"needs 'id' and 'polygon'"),
            (lambda c: c.update(rules={"a": 1}), r"rules must be a list"),
        ]
        for mutate, pattern in cases:
            with self.subTest(pattern):
                self.assert_rejected(mutate, pattern)

    def test_schedule_errors(self):
        cases = [
            ({"night": {"daily": ["25:00-06:00"]}}, r"daily\[0\].*HH:MM|invalid time"),
            ({"night": {"daily": ["22:00-22:00"]}}, r"empty"),
            ({"night": {"weekly": {"sunday": ["22:00-06:00"]}}}, r"unknown weekday"),
            ({"night": {"daily": ["22:00-06:00"], "holidays": ["2027-13-01"]}}, r"not a valid date"),
            ({"night": {"daily": ["22:00-06:00"], "holidays": ["2027/01/01"]}}, r"ISO date"),
            ({"night": {"holidays": ["2027-01-01"]}}, r"no time ranges"),
            ({"night": {"tz": "Mars/Olympus", "daily": ["22:00-06:00"]}}, r"unknown time zone"),
            ({"night": {"tz": 9, "daily": ["22:00-06:00"]}}, r"tz must be a time zone name"),
            ({"night": {"daily": "22:00-06:00"}}, r"daily must be a list"),
            ({"bad id!": {"daily": ["22:00-06:00"]}}, r"id 'bad id!'"),
            ({"night": ["22:00-06:00"]}, r"must be a mapping"),
        ]
        for sch, pattern in cases:
            with self.subTest(pattern):
                with self.assertRaises(ConfigError) as cm:
                    parse_schedules(sch)
                self.assertRegex(str(cm.exception), pattern)
        with self.assertRaises(ConfigError):
            parse_schedules(["night"])


class RulesetIdTests(unittest.TestCase):
    def test_stable_and_sensitive(self):
        ch, sch = example()
        rid = ruleset_id(parse(ch, sch))
        self.assertRegex(rid, r"^[0-9a-f]{16}$")
        self.assertEqual(rid, ruleset_id(parse(copy.deepcopy(ch), copy.deepcopy(sch))))
        self.assertEqual(rid, ChannelRules("cam01", 0, parse(ch, sch)).ruleset_id)

        def changed(mutate=None, smutate=None) -> str:
            c, s = example()
            if mutate:
                mutate(c)
            if smutate:
                smutate(s)
            return ruleset_id(parse(c, s))

        self.assertNotEqual(rid, changed(lambda c: c["zones"][0]["polygon"][0].__setitem__(0, 0.11)))
        self.assertNotEqual(rid, changed(lambda c: c["rules"][1].update(dwell_s=12)))
        self.assertNotEqual(rid, changed(lambda c: c["lines"][0].update(band=0.03)))
        self.assertNotEqual(rid, changed(smutate=lambda s: s["night"].update(daily=["21:00-06:00"])))
        # a schedule no rule uses is not part of the channel's ruleset
        self.assertEqual(rid, changed(smutate=lambda s: s["unused"].update(daily=["07:00-09:00"])))
        # an explicit default is the same ruleset
        self.assertEqual(rid, changed(lambda c: c["rules"][1].update(occupancy=False)))
        dedup_off = parse_channel_rules(ch, parse_schedules(sch), "channels[0]", dedup_iou=None)
        self.assertNotEqual(rid, ruleset_id(dedup_off))


if __name__ == "__main__":
    unittest.main()
