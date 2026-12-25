"""A test that needs a synthetic clip skips visibly, naming the clip, when the clip is missing.

The synthetic clips (``analysis/scratch_throughput/clips``, made by the throughput study) are not part
of tests/data: a copy of the project without analysis/ (CI, a handover) lacks them. The decoder
self-test checks skipped such a clip with ``continue`` and passed without testing it; the media tests
failed with an error from the demuxer. Now every test that needs one reports a missing one as skipped
(``unittest.SkipTest`` with the clip's name; per clip in a ``subTest`` where a test checks several
clips), through ``tests.unit.test_media_helpers.require_clip``, which ``demux`` (and so
``ring_packets`` and ``FakeChannel.segment``) calls. A missing clip of tests/data still fails.

The synthetic folder is hidden here by pointing ``SYNTH`` of the helper modules at an empty folder.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.integration import helpers as integration_helpers
from tests.integration import test_decoder_and_golden
from tests.unit import test_media_helpers
from tests.unit.test_media_helpers import CLIPS, FakeChannel, demux, ring_packets

SYNTH_NAMES = ("h264_720p25_night_cbr2M.mp4", "h265_720p25_night_1M.mp4", "h264_720p25_night_cbr2M_bf2.mp4")


class SyntheticClipSkipTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.empty = Path(tmp.name) / "clips"
        self.empty.mkdir()
        for mod in (test_media_helpers, integration_helpers, test_decoder_and_golden):
            patcher = mock.patch.object(mod, "SYNTH", self.empty)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_media_helpers_skip_a_missing_synthetic_clip(self):
        clip = self.empty / SYNTH_NAMES[0]
        calls = {"demux": lambda: demux(clip), "ring_packets": lambda: ring_packets(clip),
                 "FakeChannel.segment": lambda: FakeChannel().segment(clip)}
        for name, call in calls.items():
            with self.subTest(call=name):
                with self.assertRaises(unittest.SkipTest) as cm:
                    call()
                self.assertIn(SYNTH_NAMES[0], str(cm.exception))

    def test_a_missing_clip_of_the_test_data_still_fails(self):
        with self.assertRaises(FileNotFoundError):
            demux(CLIPS / "no_such_clip.mp4")

    def test_the_decoder_self_test_checks_report_missing_synthetic_clips_as_skipped(self):
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_decoder_and_golden.DecoderTests)
        result = unittest.TestResult()
        suite.run(result)
        self.assertEqual((result.failures, result.errors), ([], []))
        self.assertEqual(result.testsRun, 3)
        reasons = [reason for _, reason in result.skipped]
        for name in SYNTH_NAMES:
            self.assertEqual(sum(name in r for r in reasons), 1, (name, reasons))


if __name__ == "__main__":
    unittest.main()
