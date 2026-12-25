"""P2R-75 (C079): daily and weekly ranges of one schedule add up, and a rule that a schedule re-arms
starts fresh with the subjects already present.

* For a local date D the ranges of D are ``daily`` plus ``weekly[weekday of D]`` (design 14장:
  "`daily`와 `weekly` 구간을 합치고"; MUST-04 AC4); a midnight-crossing range belongs to its start
  day. The only earlier daily + weekly test had a weekly 00:00-24:00 range that covers the daily
  one, so weekly ranges replacing the daily ones passed it, and would disarm the shipped example
  schedule 'night' (daily 22:00-06:00, weekly sat/sun 00:00-24:00) on Monday 00:00-06:00.
* After re-arming, subjects already present start fresh (design 14장: "다시 무장되면 이미 있던
  사람도 처음부터 본다"): the track intrusion fires again with onset at the first armed sample and
  loitering measures its dwell from there, not across the disarmed time.

2027-01-04 is a Monday, 2027-01-09 a Saturday (Asia/Seoul).
"""

from __future__ import annotations

import unittest

import yaml

from tests import ROOT
from qsentry.rules import parse_schedules
from qsentry.rules.schedule import Schedule, wall_seconds
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules, state

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
IN = foot_box(250, 700)


def at(y, mo, d, h, mi, s=0.0) -> float:
    return wall_seconds(y, mo, d, h, mi, s)


class DailyPlusWeeklyTests(unittest.TestCase):
    def test_weekly_ranges_add_to_the_daily_ones(self):
        s = Schedule("s", daily=["22:00-06:00"], weekly={"sat": ["10:00-18:00"]})
        self.assertTrue(s.active(at(2027, 1, 9, 12, 0)))        # Saturday: the weekly range
        self.assertTrue(s.active(at(2027, 1, 9, 22, 0)))        # Saturday: the daily range as well
        self.assertTrue(s.active(at(2027, 1, 9, 23, 30)))
        self.assertTrue(s.active(at(2027, 1, 10, 5, 59, 59)))   # Sunday morning: Saturday's daily range
        self.assertTrue(s.active(at(2027, 1, 9, 3, 0)))         # Saturday morning: Friday's daily range
        self.assertFalse(s.active(at(2027, 1, 9, 9, 59, 59)))
        self.assertFalse(s.active(at(2027, 1, 9, 18, 0)))
        self.assertFalse(s.active(at(2027, 1, 10, 6, 0)))
        self.assertFalse(s.active(at(2027, 1, 6, 12, 0)))       # Wednesday noon: no weekly range

    def test_example_night_schedule_covers_monday_early_morning(self):
        raw = yaml.safe_load((ROOT / "configs" / "example_rules.yaml").read_text(encoding="utf-8"))["schedules"]
        night = parse_schedules(raw)["night"].compile()
        self.assertTrue(night.active(at(2027, 1, 4, 3, 0)))      # Sunday's daily range spills into Monday
        self.assertTrue(night.active(at(2027, 1, 4, 5, 59, 59)))
        self.assertFalse(night.active(at(2027, 1, 4, 6, 0)))
        self.assertFalse(night.active(at(2027, 1, 4, 12, 0)))
        self.assertTrue(night.active(at(2027, 1, 9, 12, 0)))     # Saturday: the whole day
        self.assertTrue(night.active(at(2027, 1, 5, 23, 0)))     # Tuesday night: daily


class RearmFreshStartTests(unittest.TestCase):
    def test_subject_present_through_a_disarmed_span_starts_fresh(self):
        # UTC schedule armed 0-2 s and 4-10 s (wall_s = t); a person stands in the zone throughout.
        sched = {"s": {"tz": "UTC", "daily": ["00:00:00-00:00:02", "00:00:04-00:00:10"]}}
        rules = make_rules({"zones": [GATE], "rules": [
            {"id": "t", "type": "intrusion", "zone": "gate", "trigger": "track", "schedule": "s"},
            {"id": "l", "type": "loitering", "zone": "gate", "dwell_s": 3.0, "schedule": "s"}]}, sched)
        d = Driver(rules)
        st = ScriptedTracks()
        for _ in range(50):
            d.step(dets(IN), st.report(d.t, {1: IN}))
        got = [(c.rule_id, c.t_s, c.onset_s, None if c.dwell_s is None else round(c.dwell_s, 6)) for c in d.candidates]
        self.assertEqual(got, [("t", 0.0, 0.0, None), ("t", 4.0, 4.0, None), ("l", 7.0, 4.0, 3.0)])
        armed = [state(o, "l").armed for o in d.outputs]
        self.assertEqual(armed, [True] * 10 + [False] * 10 + [True] * 30)
        self.assertFalse(any(state(o, "l").active for o in d.outputs[:35]))
        self.assertTrue(state(d.outputs[35], "l").active)


if __name__ == "__main__":
    unittest.main()
