"""RTSP ingest against the simulated camera: streaming, outages, credentials (MUST-01 AC2, AC6)."""

import io
import json
import logging
import tempfile
import time
import unittest
from pathlib import Path

from tests.integration.helpers import CLIPS, channel, results_text, run_pipeline, wait_until
from qsentry.common.masking import MaskingFilter
from rtsp_sim_camera import SimCamera

PASSWORD = "Cam-Pa55-9f3a"


class RtspTests(unittest.TestCase):
    def setUp(self):
        self.cam = SimCamera(str(CLIPS / "people_720p25_ibbp.mp4"), user="operator", password=PASSWORD).start()
        self.log_buffer = io.StringIO()
        self.handler = logging.StreamHandler(self.log_buffer)
        self.handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
        self.handler.addFilter(MaskingFilter())
        root = logging.getLogger()
        root.addHandler(self.handler)
        self._old_level = root.level
        root.setLevel(logging.INFO)

    def tearDown(self):
        self.cam.stop()
        root = logging.getLogger()
        root.removeHandler(self.handler)
        root.setLevel(self._old_level)

    def config(self, **rtsp):
        return {
            "pipeline": {"mode": "live"},
            "rtsp": {"timeout_s": 2, "backoff_initial_s": 0.5, "backoff_max_s": 2, **rtsp},
            "channels": [{"id": "rtsp1", "url": self.cam.url("cam1")}],
        }

    def test_stream_outage_and_recovery(self):
        timeline = {}

        def scenario(p):
            c = p.counters[0]
            self.assertTrue(wait_until(lambda: c.samples >= 10, 20), "no samples from RTSP")
            timeline["before"] = c.samples
            self.cam.stop()  # camera off the network
            t_off = time.monotonic()
            self.assertTrue(wait_until(lambda: c.status == "reconnecting", 10), "outage not noticed")
            timeline["noticed_s"] = time.monotonic() - t_off
            time.sleep(4)
            port = self.cam.port
            self.cam.port = port
            self.cam.start()  # back on the same port
            t_on = time.monotonic()
            self.assertTrue(wait_until(lambda: c.status == "streaming" and c.samples > timeline["before"] + 5, 20),
                            "no recovery")
            timeline["recovered_s"] = time.monotonic() - t_on
            time.sleep(1)

        with tempfile.TemporaryDirectory() as d:
            status, lines = run_pipeline(self.config(), Path(d), duration=0, during=scenario)
            status_text = (Path(d) / "status.json").read_text()
            all_results = results_text(Path(d))
        c = channel(status, "rtsp1")
        self.assertGreaterEqual(c["reconnects"], 1)
        self.assertGreater(c["samples"], timeline["before"])
        self.assertLess(timeline["recovered_s"], 2.0 * 1.2 + 2 + 1.5)  # backoff cap + jitter + timeout + slack
        people = sum(1 for r in lines if any(x[0] == "person" for x in r["dets"]))
        self.assertGreater(people, 5)
        for text in (status_text, all_results, self.log_buffer.getvalue(), json.dumps(status)):
            self.assertNotIn(PASSWORD, text)
        print(f"\n[rtsp] outage noticed after {timeline['noticed_s']:.2f}s, recovered {timeline['recovered_s']:.2f}s "
              f"after the camera returned; samples={c['samples']} reconnects={c['reconnects']} "
              f"latency p50/p95={c['latency_ms'].get('p50')}/{c['latency_ms'].get('p95')} ms")

    def test_hung_camera_read_timeout(self):
        def scenario(p):
            c = p.counters[0]
            self.assertTrue(wait_until(lambda: c.samples >= 5, 20))
            # TCP stays open but no media. The pause is fixed on purpose: the cut (after 2 x 2 s) must come before
            # it ends, and the first reconnect attempt meets a camera that is still silent.
            self.cam.pause_media(6)
            self.assertTrue(wait_until(lambda: c.read_errors + c.reconnects >= 1, 10), "read timeout did not fire")
            before = c.samples
            self.assertTrue(wait_until(lambda: c.samples > before + 5, 25), "no recovery after hang")

        with tempfile.TemporaryDirectory() as d:
            status, _ = run_pipeline(self.config(), Path(d), duration=0, during=scenario)
        c = channel(status, "rtsp1")
        self.assertGreaterEqual(c["read_errors"] + c["reconnects"], 1)

    def test_wrong_password_never_logged(self):
        url = self.cam.url("cam1").replace(PASSWORD, "Wrong-Secret-77")
        raw = {"pipeline": {"mode": "live"}, "rtsp": {"timeout_s": 2, "backoff_initial_s": 0.3, "backoff_max_s": 0.6},
               "channels": [{"id": "bad", "url": url}]}

        def scenario(p):
            c = p.counters[0]
            self.assertTrue(wait_until(lambda: c.connect_failures >= 2, 10))

        with tempfile.TemporaryDirectory() as d:
            status, _ = run_pipeline(raw, Path(d), duration=0, during=scenario)
            status_text = (Path(d) / "status.json").read_text()
        c = channel(status, "bad")
        self.assertEqual(c["samples"], 0)
        self.assertIn("open failed", c["last_error"])
        for text in (status_text, self.log_buffer.getvalue()):
            self.assertNotIn("Wrong-Secret-77", text)
            self.assertNotIn(PASSWORD, text)


if __name__ == "__main__":
    unittest.main()
