"""Incident and event layer, building blocks: the JSONL writer (EventLog), event and candidate ids
(UUIDv7 live, deterministic UUIDv8 in video-clock mode), the ``events:`` configuration and the record
field formatting."""

import json
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.config import ConfigError
from qsentry.events import EventIdFactory, EventLog, EventsConfig, parse_events_config, uuid8_from
from qsentry.events.records import box_labels, iso_ms, num, safe_component, utc_day


def _eventually(pred, timeout: float = 2.0) -> bool:
    """True once ``pred()`` holds (the event log's writer thread writes the lines)."""
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() >= end:
            return False
        time.sleep(0.005)
    return True


class EventLogTests(unittest.TestCase):
    def test_video_mode_truncates_and_live_mode_appends(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("events.jsonl", "candidates.jsonl"):
                (Path(d) / name).write_text("old run\n")
            log = EventLog(d, live=False)
            log.event({"kind": "end", "t": 1.0})
            log.candidate({"ch": "c", "seq": 1})
            log.close()
            self.assertEqual((Path(d) / "events.jsonl").read_text(), '{"kind":"end","t":1.0}\n')
            self.assertEqual((Path(d) / "candidates.jsonl").read_text(), '{"ch":"c","seq":1}\n')
            log = EventLog(d, live=True)
            log.event({"kind": "end", "t": 2.0})
            log.close()
            self.assertEqual((Path(d) / "events.jsonl").read_text().splitlines(),
                             ['{"kind":"end","t":1.0}', '{"kind":"end","t":2.0}'])
            self.assertEqual(log.stats()["events"], {"file": "events.jsonl", "lines": 1, "lines_lost": 0,
                                                     "write_errors": 0})

    def test_buffered_until_the_interval_and_written_by_tick(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False, flush_interval_s=0.2)
            path = Path(d) / "events.jsonl"
            log.event({"kind": "update"})
            self.assertEqual(path.read_text(), "")  # buffered
            log.tick()
            self.assertEqual(path.read_text(), "")  # not due yet
            time.sleep(0.25)
            log.tick()  # a wake only: the writer thread writes the line (P2R-12)
            self.assertTrue(_eventually(lambda: len(path.read_text().splitlines()) == 1))
            log.close()

    def test_alarm_lines_are_written_at_once_in_live_mode(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=True, flush_interval_s=3600.0)
            path = Path(d) / "events.jsonl"
            log.event({"kind": "update"})
            self.assertEqual(path.read_text(), "")
            log.event({"kind": "alarm"})  # urgent: the buffered update goes out with it, in order
            # The writer thread writes it at once (P2R-12: the caller only queues it), not after the hour.
            self.assertTrue(_eventually(lambda: len(path.read_text().splitlines()) == 2, timeout=1.0))
            self.assertEqual([json.loads(x)["kind"] for x in path.read_text().splitlines()], ["update", "alarm"])
            log.close()
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False, flush_interval_s=3600.0)  # video-clock mode: no urgency
            log.event({"kind": "alarm"})
            self.assertEqual((Path(d) / "events.jsonl").read_text(), "")
            log.close()

    def test_unencodable_record_is_counted(self):
        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False)
            with self.assertLogs("qsentry.events.log", level="WARNING"):
                log.event({"kind": "alarm", "t": float("nan")})  # NaN is not JSON
                log.event({"kind": "alarm", "x": object()})
            log.event({"kind": "end"})
            log.close()
            self.assertEqual((log.encode_errors, log.lines_lost, log.events.lines), (2, 2, 1))

    def test_write_cut_inside_a_line_does_not_swallow_the_next_line(self):
        class ShortDisk:
            """Writes 30 bytes, then fails once with ENOSPC; afterwards everything succeeds."""

            def __init__(self):
                self.data = b""
                self.failed = False

            def write(self, b):
                b = bytes(b)
                if not self.failed:
                    if len(self.data) + len(b) > 30:
                        k = 30 - len(self.data)
                        self.data += b[:k]
                        if k == 0:
                            self.failed = True
                            raise OSError(28, "No space left on device")
                        return k
                self.data += b
                return len(b)

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as d:
            log = EventLog(d, live=False, flush_interval_s=3600.0)
            disk = ShortDisk()
            log.events.fh.close()
            log.events.fh = disk
            with self.assertLogs("qsentry.events.log", level="WARNING"):
                log.event({"kind": "update", "n": 1})  # 24 bytes with the line break
                log.event({"kind": "update", "n": 2})  # cut after 6 of 24 bytes
                log.flush()
            log.event({"kind": "update", "n": 3})
            log.flush()
            lines = disk.data.decode().split("\n")
            log.close()
        self.assertEqual(lines[0], '{"kind":"update","n":1}')
        self.assertEqual(lines[1], '{"kind')  # the broken line ends here ...
        self.assertEqual(json.loads(lines[2]), {"kind": "update", "n": 3})  # ... and the next one is intact
        self.assertEqual((log.events.lines, log.events.lines_lost, log.events.write_errors), (2, 1, 1))

    def test_unwritable_directory_is_counted_not_raised(self):
        with tempfile.TemporaryDirectory() as d:
            blocker = Path(d) / "file"
            blocker.write_text("x")
            with self.assertLogs("qsentry.events.log", level="WARNING") as logs:
                log = EventLog(blocker / "sub", live=True, flush_interval_s=0.0)  # a file where the dir should be
                for _ in range(5):
                    log.event({"kind": "alarm"})
                    log.candidate({"ch": "c"})
                log.close()
        self.assertEqual(log.lines_lost, 10)
        self.assertGreaterEqual(log.write_errors, 2)
        self.assertEqual(len(logs.output), 1)


class IdTests(unittest.TestCase):
    def test_uuid7_layout_and_strict_order(self):
        clock = [1_795_651_200_123_000_000]
        f = EventIdFactory(True, time_ns=lambda: clock[0])
        ids = [f.uuid7() for _ in range(5000)]  # all in the same millisecond: counter, then the next ms
        clock[0] -= 10**9  # the wall clock steps back one second
        ids += [f.uuid7() for _ in range(10)]
        parsed = [uuid.UUID(i) for i in ids]
        self.assertTrue(all(u.version == 7 and u.variant == uuid.RFC_4122 for u in parsed))
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(parsed[0].int >> 80, 1_795_651_200_123)  # 48-bit Unix milliseconds
        self.assertGreater(parsed[-1].int >> 80, 1_795_651_200_123)  # counter overflow moved to the next ms

    def test_uuid7_randomness_comes_from_urandom(self):
        f = EventIdFactory(True, time_ns=lambda: 0, urandom=lambda n: b"\xff" * n)
        u = uuid.UUID(f.uuid7())
        self.assertEqual(u.int & ((1 << 62) - 1), (1 << 62) - 1)  # rand_b

    def test_uuid8_is_deterministic_and_distinct(self):
        a = EventIdFactory(False).event_id("cam1", "r1", "z1", 1, 2.4)
        self.assertEqual(a, EventIdFactory(False).event_id("cam1", "r1", "z1", 1, 2.4000000001))  # 6 decimals
        others = {EventIdFactory(False).event_id(*args) for args in (("cam2", "r1", "z1", 1, 2.4),
                                                                     ("cam1", "r2", "z1", 1, 2.4),
                                                                     ("cam1", "r1", "z2", 1, 2.4),
                                                                     ("cam1", "r1", "z1", 2, 2.4),
                                                                     ("cam1", "r1", "z1", 1, 2.6))}
        self.assertEqual(len(others), 5)
        self.assertNotIn(a, others)
        u = uuid.UUID(a)
        self.assertEqual((u.version, u.variant), (8, uuid.RFC_4122))
        # fields are separated, so ("ab", "c") and ("a", "bc") differ
        self.assertNotEqual(uuid8_from("ab", "c"), uuid8_from("a", "bc"))


class ConfigTests(unittest.TestCase):
    def test_defaults_are_the_proposals(self):
        c = parse_events_config(None)
        self.assertEqual((c.merge_window_s, c.release_s, c.confirm_s, c.renotify_s, c.renotify_new_person,
                          c.max_alarms_per_hour, c.snapshot, c.clip, c.clip_pre_s, c.clip_post_s),
                         (30.0, 5.0, 0.0, 0.0, False, 60, True, True, 10.0, 20.0))
        self.assertEqual(parse_events_config({"release_s": 3}).release_s, 3.0)
        self.assertIsInstance(parse_events_config({"release_s": 3}).release_s, float)

    def test_strict_values(self):
        bad = [
            {"renotify_new_person": "false"},  # a quoted boolean is a non-empty string
            {"release_s": "5"},
            {"release_s": True},
            {"max_alarms_per_hour": 1.5},
            {"merge_window_s": -1},
            {"confirm_s": 61},
            {"renotify_s": 0.5},
            {"clip_pre_s": float("nan")},
            {"merge_window": 30},  # unknown key
            {"switch_window_s": 11},
        ]
        for raw in bad:
            with self.subTest(raw=raw), self.assertRaises(ConfigError):
                parse_events_config(raw)
        with self.assertRaises(ConfigError):
            parse_events_config(["release_s", 5])

    def test_rule_overrides(self):
        c = EventsConfig()
        o = c.override({"renotify_new_person": True, "release_s": 8})
        self.assertEqual((o.renotify_new_person, o.release_s, o.max_alarms_per_hour), (True, 8.0, 60))
        self.assertIs(c.override(None), c)
        for raw in ({"max_alarms_per_hour": 10}, {"enabled": False}, {"release_s": "8"}):
            with self.subTest(raw=raw), self.assertRaises(ConfigError):
                c.override(raw)


class RecordFieldTests(unittest.TestCase):
    def test_iso_ms_is_exact_and_utc(self):
        self.assertEqual(iso_ms(0), "1970-01-01T00:00:00.000Z")
        self.assertEqual(iso_ms(1_795_651_200_999_999_999), "2026-11-26T00:00:00.999Z")  # truncated, never rounded up
        self.assertEqual(iso_ms(1_795_651_201_234_000_000), "2026-11-26T00:00:01.234Z")
        self.assertIsNone(iso_ms(None))
        self.assertIsNone(iso_ms(10**30))  # out of range: null, not an exception
        self.assertEqual(utc_day(1_795_651_200_000_000_000), "20261126")
        self.assertEqual(utc_day(None), "19700101")

    def test_safe_component(self):
        cases = {"cam01": "cam01", "..": "_.", ".": "_", "a/b": "a_b", "": "_", "카메라1": "___1",
                 "x" * 80: "x" * 64, ".hidden": "_hidden"}
        for raw, want in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(safe_component(raw), want)

    def test_numbers_and_labels(self):
        self.assertIsNone(num(float("inf"), 3))
        self.assertIsNone(num(True, 3))
        self.assertEqual(num(1.23456789, 6), 1.234568)
        self.assertEqual(box_labels(((0, 0, 1, 1), (0, 0, 2, 2)), (0, 2)), ("person", "car"))
        self.assertEqual(box_labels(((0, 0, 1, 1),), ()), ("",))


if __name__ == "__main__":
    unittest.main()
