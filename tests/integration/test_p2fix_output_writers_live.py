"""P2R-12 and P2R-13 through the pipeline and the integration helpers.

P2R-12: a live run whose results, events and candidates files stall for 3 s (every write() on
them blocks) keeps emitting results and keeps rewriting status.json, and loses no line. Before the
fix the emit thread blocked in the sink's or the event log's write() and the status thread in
sink.tick(): emitted and status.json froze for the length of the stall.

P2R-13: tests.integration.helpers.results_text reads rotated result files in the sink's order.
"""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.integration.helpers import CLIPS, channel, results_text, run_pipeline, wait_until

STALL_S = 3.0
ZONES = [{"id": "entry", "polygon": [[0.8, 0.35], [1.0, 0.35], [1.0, 0.6], [0.8, 0.6]]}]
RULES = [{"id": "intr-entry", "type": "intrusion", "zone": "entry"}]


class StalledFile:
    """Wraps an open output file: write() blocks until ``released`` is set (a hung volume)."""

    def __init__(self, fh, released: threading.Event):
        self.fh = fh
        self.released = released

    def write(self, b):
        self.released.wait(30.0)
        return self.fh.write(b)

    def tell(self):
        return self.fh.tell()

    def close(self):
        self.fh.close()


class LiveWriteStallTests(unittest.TestCase):
    def test_emit_and_status_go_on_while_the_output_files_stall(self):
        seen: dict = {}

        def during(p):
            self.assertTrue(wait_until(lambda: p.engine.emitted >= 5 and p.sink.lines > 0, 20.0))
            released = threading.Event()
            p.sink._fh = StalledFile(p.sink._fh, released)
            p.event_log.events.fh = StalledFile(p.event_log.events.fh, released)
            p.event_log.candidates.fh = StalledFile(p.event_log.candidates.fh, released)
            status = Path(p.cfg.resolve(p.cfg.output.dir)) / "status.json"
            try:
                e0, s0 = p.engine.emitted, json.loads(status.read_text())["elapsed_s"]
                time.sleep(STALL_S)
                e1 = p.engine.emitted
                s1 = json.loads(status.read_text())["elapsed_s"]
                seen.update(emitted=e1 - e0, status_advanced_s=s1 - s0,
                            stalled_s=p.sink.stats().get("writer_stalled_s"))
            finally:
                released.set()

        raw = {"pipeline": {"mode": "live"}, "output": {"status_interval_s": 0.25},
               "media": {"enabled": False},
               "channels": [{"id": "cam1", "url": str(CLIPS / "people_720p25_ippp.mp4"), "zones": ZONES,
                             "rules": RULES}]}
        with tempfile.TemporaryDirectory() as d:
            status, rows = run_pipeline(raw, Path(d), during=during)
        c = channel(status, "cam1")
        # 5 fps for 3 s: about 15 results; before the fix the emit thread stopped at the first write
        self.assertGreaterEqual(seen["emitted"], 10, seen)
        self.assertGreaterEqual(seen["status_advanced_s"], STALL_S - 1.0, seen)  # status.json kept being written
        self.assertGreaterEqual(seen["stalled_s"], 1.0, seen)  # the stall is visible in stats()
        self.assertEqual(status["results"]["lines_lost"], 0)
        self.assertEqual(status["events"]["files"]["lines_lost"], 0)
        self.assertEqual(len(rows), c["samples"])  # every sample reached results.jsonl after the stall
        self.assertEqual(sorted(r["seq"] for r in rows), [r["seq"] for r in rows])


class ResultsTextOrderTests(unittest.TestCase):
    def test_rotated_files_are_read_in_the_sinks_order(self):
        with tempfile.TemporaryDirectory() as d:
            names = ["results-20250101T000000Z-10000.jsonl", "results-20250101T000000Z-9999.jsonl",
                     "results-20240101T000000Z-00000007.jsonl", "results-20261128T000000Z-00000000.jsonl"]
            for n in names:
                (Path(d) / n).write_text(n.split("-")[-1].split(".")[0] + "\n")
            (Path(d) / "results-notes.jsonl").write_text("ignored\n")
            text = results_text(Path(d))
        self.assertEqual(text.splitlines(), ["00000007", "9999", "10000", "00000000"])


if __name__ == "__main__":
    unittest.main()
