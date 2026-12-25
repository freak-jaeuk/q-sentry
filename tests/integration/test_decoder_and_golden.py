"""Decoder self-test (MUST-01 AC3) and golden-image adapter contract (MUST-02 AC3)."""

import json
import unittest

import av
import numpy as np

from tests import ROOT
from tests.integration.helpers import CLIPS, MANIFEST, SYNTH, require_clip
from qsentry.common.clock import LiveClock
from qsentry.common.types import SampleMeta
from qsentry.infer.adapters import make_adapter
from qsentry.infer.manifest import load_manifest
from qsentry.infer.nms import box_iou
from qsentry.infer.precision import choose_precision
from qsentry.infer.runtime import OpenVINODetector
from qsentry.ingest.decoder import SoftwareDecoder
from qsentry.ingest.resize import Resizer
from qsentry.ingest.source import open_segment


def decoder_selftest(path) -> dict:
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        dec = SoftwareDecoder(s)
        for pkt in c.demux(s):
            if pkt.size:
                dec.decode(pkt)
            if dec.monitor.done:
                break
        return dec.monitor.as_dict()


class DecoderTests(unittest.TestCase):
    # A missing synthetic clip is reported as a skipped subTest naming it (require_clip), never passed
    def test_ippp_has_no_decoder_delay(self):
        for clip in (CLIPS / "people_720p25_ippp.mp4", SYNTH / "h264_720p25_night_cbr2M.mp4", SYNTH / "h265_720p25_night_1M.mp4"):
            with self.subTest(clip=clip.name):
                st = decoder_selftest(require_clip(clip))
                self.assertEqual(st["max_delay_frames"], 0, clip.name)
                self.assertTrue(st["passed"], clip.name)

    def test_bframes_delay_within_reorder_depth(self):
        for clip in (CLIPS / "people_720p25_ibbp.mp4", SYNTH / "h264_720p25_night_cbr2M_bf2.mp4"):
            with self.subTest(clip=clip.name):
                st = decoder_selftest(require_clip(clip))
                self.assertGreaterEqual(st["reorder_depth"], 1, clip.name)
                self.assertLessEqual(st["max_delay_frames"], st["reorder_depth"], clip.name)
                self.assertTrue(st["passed"], clip.name)

    def test_probe(self):
        seg = open_segment(str(CLIPS / "people_720p25_ibbp.mp4"), 0)
        try:
            p = seg.probe
            self.assertEqual((p.codec, p.width, p.height), ("h264", 1280, 720))
            self.assertAlmostEqual(p.fps, 25.0)
            self.assertTrue(p.has_b_frames)
            self.assertFalse(p.has_audio)
        finally:
            seg.close()


class GoldenTests(unittest.TestCase):
    """Detections on fixed images must match the stored expectations of the same precision.

    Confident detections (score >= 0.45) must match one-to-one: same class, IoU >= 0.85 and a
    score difference <= 0.05. Detections near the 0.35 threshold may appear or disappear.
    """

    @classmethod
    def setUpClass(cls):
        cls.expected = json.loads((ROOT / "tests/data/golden/expected.json").read_text())
        cls.manifest = load_manifest(MANIFEST)
        cls.adapter = make_adapter(cls.manifest)
        h, w = cls.manifest.preprocess.size_hw
        cls.resizer = Resizer(w, h, cls.manifest.preprocess.resize, cls.manifest.preprocess.interpolation)
        cls.size = (h, w)

    def run_precision(self, precision: str):
        self.assertEqual(self.expected["model_sha256"], self.manifest.sha256, "model changed: regenerate expected.json")
        clock = LiveClock()
        det = OpenVINODetector(self.manifest, self.adapter, clock_for=lambda m: clock, precision=precision)
        self.addCleanup(det.close)  # its compiled model and threads, not kept until the process ends
        self.assertEqual(det.precision, precision)
        h, w = self.size
        for name, per in self.expected["images"].items():
            if precision not in per:
                continue
            with av.open(str(ROOT / "tests/data/golden" / name)) as c:
                frame = next(c.decode(video=0))
            buf = np.empty((h, w, 3), np.uint8)
            info = self.resizer.resize_into(frame, buf)
            got = det.infer_sync(buf, SampleMeta("g", 0, 0, 0, 0.0, 0, 0, "recv", 0, info))
            exp = np.array(per[precision], dtype=np.float64).reshape(-1, 6)
            self.compare(name, precision, exp, got)

    def compare(self, name, precision, exp, got):
        strong_exp = exp[exp[:, 1] >= 0.45]
        strong_got = np.flatnonzero(got.scores >= 0.45)
        used = set()
        for row in strong_exp:
            cls, score, box = int(row[0]), row[1], row[2:6]
            cand = [i for i in range(len(got)) if int(got.classes[i]) == cls and i not in used]
            self.assertTrue(cand, f"{name}/{precision}: missing class {cls} score {score}")
            ious = box_iou(box[None].astype(np.float32), got.boxes[cand])[0]
            j = int(np.argmax(ious))
            self.assertGreaterEqual(float(ious[j]), 0.85, f"{name}/{precision}: box moved")
            self.assertLessEqual(abs(float(got.scores[cand[j]]) - score), 0.05, f"{name}/{precision}: score drifted")
            used.add(cand[j])
        extra = [i for i in strong_got if i not in used]
        self.assertFalse(extra, f"{name}/{precision}: unexpected confident detections {extra}")

    def test_f32(self):
        self.run_precision("f32")

    def test_bf16(self):
        if choose_precision("auto") != "bf16":
            self.skipTest("no AMX on this host")
        self.run_precision("bf16")


if __name__ == "__main__":
    unittest.main()
