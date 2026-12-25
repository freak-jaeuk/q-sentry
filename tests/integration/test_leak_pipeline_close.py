"""A stopped or failed Pipeline releases its detector (design 10장 30; the real model, video-clock mode).

The detector's request queue holds the detector's callback on the C++ side, a cycle Python's
collector cannot see: without ``OpenVINODetector.close`` every pipeline of a process, with its
compiled model and stream threads, stayed until the process ended. ``Pipeline.stop`` closes the
detector last, in both layouts, so the stopped pipeline and its detector can be collected. A
construction that fails after the detector exists closes it too, wherever it fails: before the
results sink, inside the block whose failure releases the run folder, the files and the media
worker, and after that block's former end (the channel runners and the retention sweeper, which
it covers now, so their failure also ends the writer threads of the results and the event log).
A KeyboardInterrupt there is handled the same way.
"""

import contextlib
import gc
import os
import tempfile
import threading
import unittest
import weakref
from pathlib import Path
from unittest import mock

from tests import ROOT
from tests.integration.helpers import CLIPS, MANIFEST, wait_until
from qsentry import app as app_module
from qsentry.app import Pipeline
from qsentry.common.config import ConfigError, parse_config
from qsentry.events.log import EventLog
from qsentry.media.worker import MediaWorker
from qsentry.sink.jsonl import JsonlSink

WRITERS = ("results-writer", "events-writer")
RULES = {"zones": [{"id": "entry", "polygon": [[0.8, 0.35], [1.0, 0.35], [1.0, 0.6], [0.8, 0.6]]}],
         "rules": [{"id": "intr-entry", "type": "intrusion", "zone": "entry"}]}


def raw_config(out: Path, workers: int = 0, rules: bool = False) -> dict:
    channel = {"id": "cam0", "url": str(CLIPS / "people_720p25_ippp.mp4"), "pacing": "asap", **(RULES if rules else {})}
    return {"pipeline": {"mode": "video", "ingest_workers": workers}, "model": {"manifest": MANIFEST},
            "output": {"dir": str(out), "status_interval_s": 0}, "channels": [channel]}


def boom(*args, **kwargs):
    raise OSError(28, "No space left on device (planted)")


def interrupt(*args, **kwargs):
    raise KeyboardInterrupt("planted")


class StopClosesTheDetectorTests(unittest.TestCase):
    def run_and_drop(self, workers: int) -> None:
        with tempfile.TemporaryDirectory(prefix="qsleak") as d:
            p = Pipeline(parse_config(raw_config(Path(d) / "out", workers), base_dir=ROOT))
            p.start()
            try:
                p.wait(120)
            finally:
                with self.assertLogs("qsentry.app", "INFO") as logs:
                    p.stop()
            det = p.detector
            self.assertIsNone(det._queue, "the request queue is still held after stop()")
            self.assertIsNone(det.compiled, "the compiled model is still held after stop()")
            self.assertEqual(logs.records[-1].getMessage(), "pipeline stopped")  # still the last line
            status = p.status()  # describe() keeps working after close()
            self.assertEqual((status["model"]["model_id"], status["channels"][0]["samples"]), (det.model_id, 40))
            refs = weakref.ref(p), weakref.ref(det)
            del p, det, logs, status
            gc.collect()
            self.assertEqual([r() is None for r in refs], [True, True], "the Pipeline or its detector survived")

    def test_single_process(self):
        self.run_and_drop(0)

    def test_multi_process(self):
        self.run_and_drop(1)


class FailedBuildClosesTheDetectorTests(unittest.TestCase):
    def build_fails(self, raw: dict, error: type, *patches) -> list[threading.Thread]:
        """``Pipeline(cfg)`` raises ``error`` with ``patches`` applied; its detector must be
        collectable then. Returns the result and event-log writer threads it left running."""
        cfg = parse_config(raw, base_dir=ROOT)
        made, real = [], app_module.OpenVINODetector

        def make(*args, **kwargs):
            det = real(*args, **kwargs)
            made.append(weakref.ref(det))
            return det

        before = set(threading.enumerate())
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(app_module, "OpenVINODetector", make))
            for patch in patches:
                stack.enter_context(patch)
            with self.assertRaises(error):
                Pipeline(cfg)
        wait_until(lambda: not [t for t in threading.enumerate() if t not in before and t.name in WRITERS], 5)
        writers = [t for t in threading.enumerate() if t not in before and t.name in WRITERS]
        gc.collect()
        self.assertEqual(len(made), 1)
        self.assertIsNone(made[0](), "the detector of a failed Pipeline() survived gc.collect()")
        return writers

    def test_refused_output_folder(self):
        # Before the results sink: _checked_folder refuses an output folder that others can write.
        with tempfile.TemporaryDirectory(prefix="qsleak") as d:
            out = Path(d) / "out"
            out.mkdir()
            os.chmod(out, 0o777)
            self.build_fails(raw_config(out), ConfigError)
            self.assertEqual(os.listdir(out), [])

    def test_step_inside_the_release_block_fails(self):
        with tempfile.TemporaryDirectory(prefix="qsleak") as d:
            writers = self.build_fails(raw_config(Path(d) / "out", rules=True), OSError,
                                       mock.patch.object(app_module, "warn_video_ingest_lead", boom))
            self.assertEqual(writers, [])

    def test_late_step_fails_single_process(self):
        # The channel runners or the retention sweeper: the sink, the event log and the media worker
        # are closed exactly once, and no writer thread is left.
        for name, patch in (("make_sweeper", mock.patch("qsentry.media.make_sweeper", boom)),
                            ("ChannelRunner", mock.patch.object(app_module, "ChannelRunner", boom))):
            with self.subTest(failing=name), tempfile.TemporaryDirectory(prefix="qsleak") as d:
                closes = [mock.patch.object(cls, "close", autospec=True, side_effect=cls.close)
                          for cls in (JsonlSink, EventLog, MediaWorker)]
                with closes[0] as sink_close, closes[1] as log_close, closes[2] as media_close:
                    writers = self.build_fails(raw_config(Path(d) / "out", rules=True), OSError, patch)
                self.assertEqual(writers, [], "writer threads left running")
                self.assertEqual((sink_close.call_count, log_close.call_count, media_close.call_count), (1, 1, 1))

    def test_an_interrupt_in_a_late_step_closes_the_detector_too(self):
        # A KeyboardInterrupt is not an Exception: the same releases, each once, and the detector is
        # closed before it goes on (build_fails expects it, so it never reaches the test runner).
        with tempfile.TemporaryDirectory(prefix="qsleak") as d:
            closes = [mock.patch.object(cls, "close", autospec=True, side_effect=cls.close)
                      for cls in (JsonlSink, EventLog, MediaWorker)]
            with closes[0] as sink_close, closes[1] as log_close, closes[2] as media_close:
                writers = self.build_fails(raw_config(Path(d) / "out", rules=True), KeyboardInterrupt,
                                           mock.patch("qsentry.media.make_sweeper", interrupt))
            self.assertEqual(writers, [], "writer threads left running")
            self.assertEqual((sink_close.call_count, log_close.call_count, media_close.call_count), (1, 1, 1))

    def test_late_step_fails_multi_process(self):
        # The run folder <output.dir>/run and the consumer's socket and lock files are released.
        with tempfile.TemporaryDirectory(prefix="qsleak") as d:
            out = Path(d) / "out"
            writers = self.build_fails(raw_config(out, workers=1), OSError, mock.patch("qsentry.media.make_sweeper", boom))
            self.assertEqual(writers, [])
            self.assertFalse(os.path.lexists(out / "run"), sorted(os.listdir(out)))


if __name__ == "__main__":
    unittest.main()
