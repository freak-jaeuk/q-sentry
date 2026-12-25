"""Status surfaces of a live pipeline after the P2 fix round (P2R-59, P2R-60, P2R-25).

* Prometheus server gauges are read when the text is made: present with status_interval_s 0 and
  before any status write, process_cpu_cores included, and not frozen between status writes
  (MUST-08 AC5, design 7장 'qsentry_server_<이름>').
* The decoder self-test (delay, reorder depth, passed) is exported once the channel has one.
* output.status_path puts status.json elsewhere; each status carries a UTC written_at.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.integration.helpers import CLIPS, MANIFEST, wait_until
from qsentry.app import Pipeline
from qsentry.common.config import parse_config


def live_raw(out: Path, clip: str = "people_720p25_ibbp.mp4", **output) -> dict:
    return {"pipeline": {"mode": "live"}, "model": {"manifest": MANIFEST},
            "output": {"dir": str(out), "status_interval_s": 0, **output},
            "channels": [{"id": "cam0", "url": str(CLIPS / clip), "loop": True}]}


def gauge(text: str, name: str) -> float | None:
    m = re.search(rf"(?m)^qsentry_server_{name} (\S+)$", text)
    return float(m.group(1)) if m else None


class PrometheusServerGaugeTests(unittest.TestCase):
    def test_gauges_without_a_status_thread_and_decoder_families(self):
        with tempfile.TemporaryDirectory() as d:
            p = Pipeline(parse_config(live_raw(Path(d)), base_dir=ROOT))
            p.start()
            try:
                time.sleep(1.5)
                text = p.prometheus_text()  # no status was written yet
                for name in ("rss_mb", "disk_free_mb", "queue_depth", "free_slots", "process_cpu_cores",
                             "results_lines_lost", "status_write_errors"):
                    self.assertIsNotNone(gauge(text, name), f"qsentry_server_{name} missing")
                self.assertGreater(gauge(text, "rss_mb"), 0)
                self.assertGreater(gauge(text, "process_cpu_cores"), 0)
                self.assertEqual(gauge(text, "status_write_errors"), 0)
                # The self-test window is 100 packets (4 s at 25 fps).
                self.assertTrue(wait_until(lambda: (p.counters[0].decoder_selftest or {}).get("passed") is not None,
                                           20))
                st = p.counters[0].decoder_selftest
                self.assertIsNotNone(p.status()["server"]["process_cpu_cores"])  # a status write in between
                text = p.prometheus_text()
                self.assertIsNotNone(gauge(text, "process_cpu_cores"))  # each caller has its own interval
                self.assertIsNotNone(gauge(text, "rss_mb"))
                for line in (f'qsentry_channel_decoder_delay_frames{{channel="cam0"}} {st["max_delay_frames"]}',
                             f'qsentry_channel_decoder_reorder_depth{{channel="cam0"}} {st["reorder_depth"]}',
                             f'qsentry_channel_decoder_selftest_passed{{channel="cam0"}} {int(st["passed"])}'):
                    self.assertIn(line, text)
                self.assertGreaterEqual(st["max_delay_frames"], 1)  # the IBBP clip holds frames back
            finally:
                p.stop()


class StatusPathTests(unittest.TestCase):
    def test_status_at_its_own_path_with_written_at(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as s:
            path = Path(s) / "run" / "status.json"
            raw = live_raw(Path(d), clip="people_720p25_ippp.mp4", status_interval_s=0.5, status_path=str(path))
            p = Pipeline(parse_config(raw, base_dir=ROOT))
            p.start()
            try:
                self.assertTrue(wait_until(path.exists, 10))
                first = json.loads(path.read_text())["written_at"]
                self.assertTrue(wait_until(lambda: json.loads(path.read_text())["written_at"] != first, 5))
                written = dt.datetime.strptime(json.loads(path.read_text())["written_at"], "%Y-%m-%dT%H:%M:%S.%fZ")
                age = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - written
                self.assertLess(abs(age.total_seconds()), 5.0)
                self.assertFalse((Path(d) / "status.json").exists())
            finally:
                p.stop()
            final = json.loads(path.read_text())
            self.assertEqual(final["server"]["status_write_errors"], 0)
            self.assertEqual(final["channels"][0]["channel_id"], "cam0")
            self.assertEqual(sorted(x.name for x in path.parent.iterdir()), ["status.json"])
            self.assertEqual(p.status_path, path)


if __name__ == "__main__":
    unittest.main()
