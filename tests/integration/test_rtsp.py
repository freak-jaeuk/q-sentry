"""RTSP ingest against the simulated camera: streaming, outages, credentials (MUST-01 AC2, AC6), B-frames."""

import io
import json
import logging
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import av

from tests.integration.helpers import CLIPS, channel, results_text, run_pipeline, wait_until
from tests.integration.test_events_p2fix_a_pipeline import ScriptedDetector
from qsentry.common.masking import MaskingFilter
from http_sim_camera import HttpCamera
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


def slower(clip: Path, fps: int, out: Path) -> str:
    """The clip (25 pictures a second) with so many pictures a second."""
    with av.open(str(clip)) as src, av.open(str(out), "w") as dst:
        video = dst.add_stream_from_template(src.streams.video[0])
        for p in src.demux(video=0):
            if p.size:
                p.pts, p.dts, p.duration = p.pts * 25 // fps, p.dts * 25 // fps, p.duration * 25 // fps
                p.stream = video
                dst.mux(p)
    return str(out)


class BFrameTests(unittest.TestCase):
    @mock.patch("qsentry.app.OpenVINODetector", ScriptedDetector)  # finds nobody, at once: a busy host is too slow for the model
    @mock.patch("tests.integration.test_events_p2fix_a_pipeline.script", lambda *_: [])
    def test_the_wait_for_a_later_picture_is_no_overload(self):
        # The decoder gives a picture out only when the B-frames before it have come. With 10 pictures a second that takes
        # 0.4 s for every third one. They used to be thrown away as too old, and counted as overload. The same when a
        # camera sends several pictures at once: by their timestamps the first ones seem to come late (by 0.4 s with 5 a second)
        with tempfile.TemporaryDirectory() as d:
            ten, five = (slower(CLIPS / "people_720p25_ibbp.mp4", fps, Path(d) / f"{fps}.mp4") for fps in (10, 5))
            cams = {"rtsp": SimCamera(ten).start(), "at_once": SimCamera(five, at_once=True).start(),
                    "ts": HttpCamera(ten, "ts").start()}
            for cam in cams.values():
                self.addCleanup(cam.stop)
            seen = []

            def scenario(p):
                for samples in (25, 75):  # a busy host is late at the start: FFmpeg hands out at once what it has looked at
                    self.assertTrue(wait_until(lambda: min(c.samples for c in p.counters) >= samples, 40), "no samples")
                    seen.append({c["channel_id"]: c for c in p.status()["channels"]})

            raw = {"pipeline": {"mode": "live", "overload_step_down": False},  # (for a slow start it would go down here too)
                   "channels": [{"id": name, "url": cam.url()} for name, cam in cams.items()]}
            _, lines = run_pipeline(raw, Path(d) / "out", duration=0, during=scenario)
        for name in cams:
            with self.subTest(camera=name):
                c = {key: seen[1][name][key] - seen[0][name][key]
                     for key in ("samples", "late", "late_b_frames", "dropped_age", "dropped_no_slot")}
                self.assertLessEqual(c["dropped_age"] + c["dropped_no_slot"] + c["late"] - c["late_b_frames"], c["samples"] // 5, c)
                self.assertGreater(c["late_b_frames"], c["samples"] // 10, c)  # the deadline counts from the receipt all the same
                waits = [x["perf"].get("reorder_ms", 0) for x in lines if x["ch"] == name and x["status"] == "ok"]
                self.assertGreater(max(waits), 350)


if __name__ == "__main__":
    unittest.main()
