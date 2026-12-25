"""Schedules (analysis MUST-04 AC4): KST weekly ranges, midnight crossing, holidays, boundary times
21:59:59 / 22:00:00 / 05:59:59 / 06:00:00, time zone fallback."""

from __future__ import annotations

import unittest
import zoneinfo
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.rules import schedule as sched
from qsentry.rules.schedule import Schedule, parse_range, wall_seconds


def at(y, mo, d, h, mi, s=0.0, tz="Asia/Seoul") -> float:
    return wall_seconds(y, mo, d, h, mi, s, tz)


class RangeTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_range("22:00-06:00"), (79200, 21600))
        self.assertEqual(parse_range("08:00:30 - 08:00:45"), (28830, 28845))
        self.assertEqual(parse_range("00:00-24:00"), (0, 86400))
        for bad in ("25:00-06:00", "22:00-22:00", "24:00-06:00", "22:60-23:00", "22:00-24:01", "2200-0600",
                    "22:00", "7:00-8:00", 2200, None):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_range(bad)


class BoundaryTests(unittest.TestCase):
    """2027-01-04 is a Monday."""

    def test_night_range_boundaries(self):
        s = Schedule("night", daily=["22:00-06:00"])
        self.assertFalse(s.active(at(2027, 1, 4, 21, 59, 59)))
        self.assertTrue(s.active(at(2027, 1, 4, 22, 0, 0)))
        self.assertTrue(s.active(at(2027, 1, 5, 5, 59, 59)))
        self.assertFalse(s.active(at(2027, 1, 5, 6, 0, 0)))
        self.assertTrue(s.active(at(2027, 1, 4, 23, 59, 59.999)))
        self.assertTrue(s.active(at(2027, 1, 5, 0, 0, 0)))
        self.assertFalse(s.active(at(2027, 1, 5, 12, 0, 0)))
        # sub-second just before the start and the end
        self.assertFalse(s.active(at(2027, 1, 4, 21, 59, 59.999)))
        self.assertTrue(s.active(at(2027, 1, 5, 5, 59, 59.999)))

    def test_boundaries_are_kst(self):
        s = Schedule("night", tz="Asia/Seoul", daily=["22:00-06:00"])
        # 22:00 KST is 13:00 UTC
        self.assertTrue(s.active(at(2027, 1, 4, 13, 0, 0, tz="UTC")))
        self.assertFalse(s.active(at(2027, 1, 4, 12, 59, 59, tz="UTC")))

    def test_sunday_night_into_monday(self):
        s = Schedule("sun", weekly={"sun": ["22:00-06:00"]})
        self.assertFalse(s.active(at(2027, 1, 3, 21, 59, 59)))  # Sunday
        self.assertTrue(s.active(at(2027, 1, 3, 22, 0, 0)))
        self.assertTrue(s.active(at(2027, 1, 4, 5, 59, 59)))     # Monday
        self.assertFalse(s.active(at(2027, 1, 4, 6, 0, 0)))
        self.assertFalse(s.active(at(2027, 1, 4, 22, 30, 0)))   # Monday night: not scheduled
        self.assertFalse(s.active(at(2027, 1, 2, 23, 0, 0)))    # Saturday night

    def test_range_belongs_to_its_start_day(self):
        # Monday 22:00-06:00 runs into Tuesday even though Tuesday has no range of its own.
        s = Schedule("mon", weekly={"mon": ["22:00-06:00"]})
        self.assertTrue(s.active(at(2027, 1, 5, 3, 0, 0)))      # Tuesday 03:00
        self.assertFalse(s.active(at(2027, 1, 4, 3, 0, 0)))     # Monday 03:00 (Sunday had none)

    def test_seconds_and_half_open(self):
        s = Schedule("x", daily=["08:00:30-08:00:45"])
        self.assertFalse(s.active(at(2027, 1, 4, 8, 0, 29.999)))
        self.assertTrue(s.active(at(2027, 1, 4, 8, 0, 30)))
        self.assertTrue(s.active(at(2027, 1, 4, 8, 0, 44.999)))
        self.assertFalse(s.active(at(2027, 1, 4, 8, 0, 45)))

    def test_whole_day_and_until_midnight(self):
        s = Schedule("x", weekly={"sat": ["00:00-24:00"]}, daily=["22:00-24:00"])
        self.assertTrue(s.active(at(2027, 1, 2, 0, 0, 0)))      # Saturday 00:00
        self.assertTrue(s.active(at(2027, 1, 2, 23, 59, 59)))
        self.assertFalse(s.active(at(2027, 1, 3, 0, 0, 0)))     # Sunday 00:00: '22:00-24:00' does not spill
        self.assertTrue(s.active(at(2027, 1, 3, 22, 0, 0)))


class HolidayTests(unittest.TestCase):
    def test_midnight_crossing_into_a_holiday(self):
        # 2026-12-31 (Thursday) 22:00-06:00 runs into the holiday 2027-01-01, which has no ranges.
        s = Schedule("night", daily=["22:00-06:00"], holidays=["2027-01-01"], holiday_ranges=[])
        self.assertTrue(s.active(at(2026, 12, 31, 23, 0, 0)))
        self.assertTrue(s.active(at(2027, 1, 1, 0, 30, 0)))
        self.assertTrue(s.active(at(2027, 1, 1, 5, 59, 59)))
        self.assertFalse(s.active(at(2027, 1, 1, 6, 0, 0)))
        self.assertFalse(s.active(at(2027, 1, 1, 22, 0, 0)))    # the holiday itself: no ranges
        self.assertFalse(s.active(at(2027, 1, 2, 0, 30, 0)))    # nothing spills out of the holiday
        self.assertTrue(s.active(at(2027, 1, 2, 22, 0, 0)))     # back to the daily range

    def test_holiday_ranges_replace_the_day(self):
        # 2027-01-02 is a Saturday: normally armed all day; as a holiday only 10:00-11:00.
        s = Schedule("x", weekly={"sat": ["00:00-24:00"]}, holidays=["2027-01-02"], holiday_ranges=["10:00-11:00"])
        self.assertFalse(s.active(at(2027, 1, 2, 9, 0, 0)))
        self.assertTrue(s.active(at(2027, 1, 2, 10, 30, 0)))
        self.assertFalse(s.active(at(2027, 1, 2, 11, 0, 0)))
        self.assertTrue(s.active(at(2027, 1, 9, 9, 0, 0)))      # the next Saturday is not a holiday

    def test_holiday_range_crossing_midnight(self):
        s = Schedule("x", daily=["09:00-10:00"], holidays=["2027-01-01"], holiday_ranges=["20:00-02:00"])
        self.assertTrue(s.active(at(2027, 1, 1, 21, 0, 0)))
        self.assertTrue(s.active(at(2027, 1, 2, 1, 59, 59)))    # spill of the holiday's range
        self.assertFalse(s.active(at(2027, 1, 2, 2, 0, 0)))
        self.assertFalse(s.active(at(2027, 1, 1, 9, 30, 0)))    # daily replaced on the holiday
        self.assertTrue(s.active(at(2027, 1, 2, 9, 30, 0)))


class TimeZoneTests(unittest.TestCase):
    def test_fallback_without_tzdata(self):
        def missing(name):
            raise zoneinfo.ZoneInfoNotFoundError(name)

        sched._warned.discard("tz:Asia/Seoul")
        with mock.patch.object(sched.zoneinfo, "ZoneInfo", side_effect=missing):
            with self.assertLogs("qsentry.rules.schedule", level="WARNING") as logs:
                tz = sched.resolve_tz("Asia/Seoul")
                sched.resolve_tz("Asia/Seoul")
            self.assertEqual(len(logs.records), 1)  # logged once
            s = Schedule("night", daily=["22:00-06:00"])
            with self.assertRaises(ValueError):
                sched.resolve_tz("Europe/Paris")
        self.assertEqual(tz.utcoffset(None).total_seconds(), 9 * 3600)
        self.assertTrue(s.active(at(2027, 1, 4, 22, 0, 0)))
        self.assertFalse(s.active(at(2027, 1, 4, 21, 59, 59)))

    def test_unknown_zone_and_dst_zone(self):
        with self.assertRaises(ValueError):
            sched.resolve_tz("Mars/Olympus")
        with self.assertRaises(ValueError):
            sched.resolve_tz("../etc/passwd")
        s = Schedule("x", tz="Europe/Berlin", daily=["08:00-09:00"])
        self.assertTrue(s.active(at(2027, 1, 15, 8, 30, 0, tz="Europe/Berlin")))   # CET
        self.assertTrue(s.active(at(2027, 7, 15, 8, 30, 0, tz="Europe/Berlin")))   # CEST: local wall clock
        self.assertFalse(s.active(at(2027, 7, 15, 7, 30, 0, tz="Europe/Berlin")))

    def test_invalid_wall_time_counts_as_armed(self):
        s = Schedule("x", daily=["22:00-06:00"])
        sched._warned.discard("wall:x")
        with self.assertLogs("qsentry.rules.schedule", level="WARNING"):
            self.assertTrue(s.active(float("nan")))


if __name__ == "__main__":
    unittest.main()
