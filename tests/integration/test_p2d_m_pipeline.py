"""Decisions P2D-11 and P2D-12 in a real video-clock run.

* A run that creates its media root also creates ``legal_hold.json`` there (the empty hold file,
  0640), so retention keeps deleting on schedule; a pre-existing media root without the file deletes
  nothing and says why in status.json ``media.retention`` (``hold_error``, ``hold_file_present``).
* Clip media lines carry ``gop_s`` (the test clips have a keyframe every 2 s) and
  ``preroll_within_gop`` in their GENERATING and final lines; an alarm less than clip_pre_s after the
  stream start counts in ``preroll_shortfalls_stream_start``, not in ``preroll_shortfalls``.
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.integration.helpers import CLIPS, run_pipeline
from qsentry.common.config import parse_config
from qsentry.media import make_sweeper

EID = "0190a1b2-0000-7000-8000-00000000abcd"
# The entry zone of configs/example_rules.yaml: its ID-free intrusion alarms at about 2.8 s, after the
# clip's second keyframe (2.0 s), so the clip has a measured GOP.
ENTRY = [{"id": "entry", "polygon": [[0.8, 0.35], [1.0, 0.35], [1.0, 0.6], [0.8, 0.6]], "anchor": "bottom_center",
          "classes": ["person"]}]
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'


def raw_config(media: dict) -> dict:
    return {"pipeline": {"mode": "video"},
            "events": {"clip_post_s": 3.0},  # clip_pre_s 10 (default): the alarm comes early in the 8 s clip
            "media": {"min_free_mb": 0, **media},
            "channels": [{"id": "cam01", "url": str(CLIPS / "people_720p25_ippp.mp4"), "pacing": "asap",
                          "zones": ENTRY,
                          "rules": [{"id": "in", "type": "intrusion", "zone": "entry", "trigger": "id_free"}]}]}


class MediaRootPipelineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        self._tmp.cleanup()

    def test_product_made_root_and_clip_lines(self):
        out = self.base / "out"
        status, _ = run_pipeline(raw_config({}), out)
        root = out / "media"
        hold = root / "legal_hold.json"
        self.assertTrue(hold.is_file(), "the run made the media root without a hold file")
        self.assertEqual(hold.read_bytes(), EMPTY_HOLD)
        self.assertEqual(stat.S_IMODE(os.lstat(hold).st_mode), 0o640)

        events = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
        clips = [e for e in events if e["kind"] == "media" and e["media"] == "clip"]
        self.assertTrue(clips)
        self.assertLessEqual({e["state"] for e in clips} - {"generating"}, {"complete", "truncated"})
        for e in clips:
            self.assertGreaterEqual(e["requested_start_t"] + 10.0, 2.0)  # the alarm is after the 2nd keyframe
            self.assertEqual((e["gop_s"], e["preroll_within_gop"]), (2.0, True), e)
            self.assertGreater(e["shortfall_s"], 0.0)  # the requested start lies before the stream start
            self.assertEqual(list(e)[-2:], ["gop_s", "preroll_within_gop"])  # last keys of the line
        snaps = [e for e in events if e["kind"] == "media" and e["media"] == "snapshot"]
        self.assertTrue(all("gop_s" not in e for e in snaps))
        finals = [e for e in clips if e["state"] != "generating"]
        media = status["media"]
        self.assertEqual((media["preroll_shortfalls"], media["preroll_shortfalls_stream_start"]), (0, len(finals)))

        # Retention on the product-made root: the empty hold file is read, deletion goes on.
        cfg = parse_config({**raw_config({}), "output": {"dir": str(out)},
                            "model": {"manifest": str(ROOT / "models/dfine-n-coco/manifest.json")}}, ROOT)
        old = root / "cam01" / "20261001" / f"{EID}_clip.mp4"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"old product clip")
        t = time.time() - 40 * 86400
        os.utime(old, (t, t))
        report = make_sweeper(cfg.media, out).sweep()
        self.assertEqual((report.hold_error, report.hold_file_present, report.holds_loaded, report.deleted),
                         (None, True, 0, 1))
        self.assertFalse(old.exists())

    def test_pre_existing_root_without_the_hold_file_deletes_nothing(self):
        share = self.base / "share"
        planted = share / "cam02" / "20261001" / f"{EID}_clip.mp4"
        planted.parent.mkdir(parents=True)
        planted.write_bytes(b"old product clip")
        t = time.time() - 60 * 86400
        os.utime(planted, (t, t))
        status, _ = run_pipeline(raw_config({"dir": str(share)}), self.base / "out")
        self.assertTrue(planted.exists(), "the start-up sweep deleted media although the hold file is absent")
        retention = status["media"]["retention"]
        self.assertTrue(retention["hold_error"].startswith("legal hold file not found"), retention)
        self.assertEqual((retention["hold_file_present"], retention["holds_loaded"], retention["deleted"]),
                         (False, 0, 0))
        self.assertGreaterEqual(retention["errors"], 1)
        self.assertFalse(os.path.lexists(share / "legal_hold.json"))  # an existing root never gets one
        self.assertFalse((share / "destruction_log.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
