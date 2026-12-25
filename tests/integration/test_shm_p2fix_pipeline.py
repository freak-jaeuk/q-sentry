"""Multi-process pipelines in video-clock mode with many channels per worker (P2R-09, P2R-10).

* P2R-09 (C020): one ingest worker with 90 channels and media on. Its REPORT used to be too large
  to send, so the worker never counted as running, ``channels_done`` never held and ``wait()``
  only returned at its cap (``qsentry run`` would hang). Now it returns once the files ended,
  and every channel ends 'finished' with its counters.
* P2R-10 (C021): 4 workers with 256 slots each and media off. Each worker used to leave after a
  fixed 10 s drain while the engine was still working through its 256 frames, so every channel
  lost its last samples (different ones on each run) and ended 'worker_stale'. Now the outputs
  equal the single-process run's, channel by channel.

The channels are a tiny synthetic clip (64x64, no people): the model's cost per sample is that of
any clip, decoding is nearly free.
"""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT
from tests.integration.helpers import MANIFEST, channel, run_pipeline
from tests.integration.test_multiprocess import MultiProcessCase, per_channel
from tests.integration.test_shm_p2fix_worker import make_tiny_clip
from qsentry.app import Pipeline
from qsentry.common.config import parse_config


class ManyChannelsPipelineTests(MultiProcessCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.clips = tempfile.TemporaryDirectory(prefix="qsclip")
        cls.clip1 = str(make_tiny_clip(Path(cls.clips.name) / "tiny_1s.mp4", 1.0))
        cls.clip8 = str(make_tiny_clip(Path(cls.clips.name) / "tiny_8s.mp4", 8.0))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.clips.cleanup()

    def test_one_worker_with_90_channels_and_media_ends_by_itself(self):
        zones = [{"id": "z", "polygon": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]}]
        rules = [{"id": "intr", "type": "intrusion", "zone": "z"}]
        out = self.out / "w1"
        raw = {"pipeline": {"mode": "video", "ingest_workers": 1}, "model": {"manifest": MANIFEST},
               "media": {"min_free_mb": 0, "fsync": False}, "output": {"dir": str(out), "status_interval_s": 0},
               "channels": [{"id": f"cam{i:03d}", "url": self.clip1, "pacing": "asap", "zones": zones,
                             "rules": rules} for i in range(90)]}
        p = Pipeline(parse_config(raw, base_dir=ROOT))
        p.start()
        try:
            self.register(p)
            self.assertTrue(p.media_on)
            t0 = time.monotonic()
            p.wait(60.0)
            waited = time.monotonic() - t0
            reported = p.workers.workers[0].last_report is not None
        finally:
            p.stop()
        status = p.status()
        self.assertTrue(reported, "the worker never reported")
        self.assertLess(waited, 30.0)
        self.assertIn(status["workers"][0]["state"], ("finished", "stopped"))  # stop() ends a lingering worker
        for i in range(90):
            c = channel(status, f"cam{i:03d}")
            self.assertEqual(c["status"], "finished", c["channel_id"])
            self.assertEqual(c["samples"], 5, c["channel_id"])
            self.assertEqual(c["frames_decoded"], c["packets"], c["channel_id"])
            self.assertGreater(c["packets"], 0, c["channel_id"])
        self.assertEqual(len((out / "results.jsonl").read_text().splitlines()), 450)
        self.assert_clean_run(out)

    def test_four_workers_with_256_slots_match_the_single_process_pipeline(self):
        ids = [f"cam{i:02d}" for i in range(28)]  # 1120 samples: every slot fills
        lines, statuses = {}, {}
        for workers in (0, 4):
            out = self.out / f"w{workers}"
            raw = {"pipeline": {"mode": "video", "ingest_workers": workers, "transport_slots": 256},
                   "channels": [{"id": cid, "url": self.clip8, "pacing": "asap"} for cid in ids]}
            statuses[workers], _ = run_pipeline(raw, out, during=self.register)
            lines[workers] = per_channel((out / "results.jsonl").read_text())
        multi, single = statuses[4], statuses[0]
        self.assertEqual([w["state"] for w in multi["workers"]], ["finished"] * 4)
        self.assertEqual(multi["transport"]["discarded"], 0)
        for cid in ids:
            m, s = channel(multi, cid), channel(single, cid)
            self.assertEqual(s["samples"], 40, cid)
            for key in ("samples", "in_deadline", "dropped_no_slot", "dropped_transport", "seq_gaps", "status"):
                self.assertEqual(m[key], s[key], (cid, key))
            self.assertEqual(m["status"], "finished", cid)
            self.assertEqual(lines[4][cid], lines[0][cid], cid)  # byte-identical per channel
        self.assert_clean_run(self.out / "w4")

    def assert_clean_run(self, out: Path) -> None:
        self.assertEqual(self.own_segments(), [], "segments left in /dev/shm")
        self.assertFalse((out / "run").exists(), "run directory left behind")


if __name__ == "__main__":
    unittest.main()
