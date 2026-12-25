"""Retention scope and linked folders in a real video-clock run (P2R-03, review C016; P2R-18, review
C017; MUST-06 AC4). Before the fix the start-up sweep deleted every old .mp4 below media.dir (a VMS
export Q-SENTRY never wrote) with a false destruction record, and the snapshot and clip of a channel
whose folder is a link to another disk were written outside the media root, where the sweep never
looked and reported nothing.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.integration.helpers import CLIPS, run_pipeline

EID = "0190a1b2-0000-7000-8000-00000000abcd"
FULL = [{"id": "all", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}]


class RetentionScopePipelineTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()

    def tearDown(self):
        self._tmp.cleanup()

    def old_file(self, path: Path, data: bytes) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        t = time.time() - 60 * 86400
        os.utime(path, (t, t))
        return path

    def test_start_up_sweep_and_media_of_a_linked_channel_folder(self):
        share = self.base / "share"
        foreign = self.old_file(share / "VMS_export" / "cam07_20260901.mp4", b"not Q-SENTRY media")
        planted = self.old_file(share / "cam02" / "20261001" / f"{EID}_clip.mp4", b"old product clip")
        # P2D-11: an existing media root is swept only once its hold file exists (operator, once)
        (share / "legal_hold.json").write_text('{"event_ids": [], "paths": []}\n')
        disk2 = self.base / "disk2" / "cam01"
        disk2.mkdir(parents=True)
        (share / "cam01").symlink_to(disk2)
        out = self.base / "out"
        raw = {"pipeline": {"mode": "video"},
               "events": {"clip_pre_s": 2.0, "clip_post_s": 3.0},
               "media": {"dir": str(share), "min_free_mb": 0},
               "channels": [{"id": "cam01", "url": str(CLIPS / "people_720p25_ippp.mp4"), "pacing": "asap",
                             "zones": FULL, "rules": [{"id": "in", "type": "intrusion", "zone": "all"}]}]}
        status, _ = run_pipeline(raw, out)

        # P2R-03: only product media is swept; the foreign file stays and gets no record.
        self.assertTrue(foreign.exists(), "a file Q-SENTRY never wrote was deleted")
        self.assertFalse(planted.exists())
        records = [json.loads(x) for x in (share / "destruction_log.jsonl").read_text().splitlines()]
        self.assertEqual([r["path"] for r in records], [f"cam02/20261001/{EID}_clip.mp4"])
        retention = status["media"]["retention"]
        self.assertEqual((retention["deleted"], retention["held"]), (1, 0))
        self.assertGreaterEqual(retention["ignored"], 1)

        # P2R-18: nothing lands behind the link, the media lines say failed, the sweep reports it.
        self.assertEqual([p for p in disk2.rglob("*")], [], "media written outside the media root")
        media = [e for e in map(json.loads, (out / "events.jsonl").read_text().splitlines()) if e["kind"] == "media"]
        self.assertTrue(media)
        self.assertEqual({e["state"] for e in media}, {"failed"})
        self.assertGreaterEqual(retention["errors"], 1)

    def test_media_root_spelled_with_dot_dot_after_a_link(self):
        # Round-1 review R1-1: media.dir is kept as written when absolute. The first fix normalised
        # '<x>/lnk/../media' as text: every snapshot and clip FAILED and stray folders appeared at
        # <x>/media. The start tree wrote the media but gave the new media folders 0755 (P2R-40).
        (self.base / "real" / "sub").mkdir(parents=True)
        (self.base / "lnk").symlink_to(self.base / "real" / "sub")
        real_root = self.base / "real" / "media"
        out = self.base / "out"
        raw = {"pipeline": {"mode": "video"},
               "events": {"clip_pre_s": 2.0, "clip_post_s": 3.0},
               "media": {"dir": str(self.base / "lnk") + "/../media", "min_free_mb": 0},
               "channels": [{"id": "cam01", "url": str(CLIPS / "people_720p25_ippp.mp4"), "pacing": "asap",
                             "zones": FULL, "rules": [{"id": "in", "type": "intrusion", "zone": "all"}]}]}
        umask = os.umask(0o022)
        try:
            status, _ = run_pipeline(raw, out)
        finally:
            os.umask(umask)
        media = [e for e in map(json.loads, (out / "events.jsonl").read_text().splitlines()) if e["kind"] == "media"]
        final = [e["state"] for e in media if e["state"] != "generating"]
        self.assertTrue(final)
        self.assertLessEqual(set(final), {"complete", "truncated"}, media)  # truncated: pre-roll before PTS 0
        written = sorted(p.relative_to(real_root).as_posix() for pattern in ("*_snapshot.jpg", "*_clip.mp4")
                         for p in real_root.rglob(pattern) if p.is_file())
        self.assertEqual(len(written), len(final), written)
        self.assertFalse(os.path.lexists(self.base / "media"), "folders made at the text location")
        for d in [real_root, *(p for p in real_root.rglob("*") if p.is_dir())]:
            self.assertEqual(oct(d.stat().st_mode & 0o777), oct(0o750), d)
        self.assertEqual(status["media"]["retention"]["errors"], 0)


if __name__ == "__main__":
    unittest.main()
