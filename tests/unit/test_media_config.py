"""``media:`` configuration section and the service factory (MUST-06)."""

import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.config import ConfigError, parse_config
from qsentry.common.event_types import NullMediaService
from qsentry.media import MediaWorker, make_media_service, make_sweeper
from qsentry.media.config import MediaConfig, parse_media_config

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")
ZONES = [{"id": "z", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}]


class MediaConfigTests(unittest.TestCase):
    def test_defaults(self):
        cfg = parse_media_config(None)
        self.assertEqual(cfg, MediaConfig())
        self.assertEqual(cfg.retention_days, 30.0)
        # P2D-14: the clip window is events.clip_pre_s/clip_post_s only; media has no pre_s/post_s.
        self.assertFalse(hasattr(cfg, "pre_s") or hasattr(cfg, "post_s"))
        self.assertTrue(cfg.enabled and cfg.snapshot and cfg.clip)
        self.assertEqual(cfg.root("/srv/out"), Path("/srv/out/media"))
        self.assertEqual(cfg.legal_hold_path("/srv/m"), Path("/srv/m/legal_hold.json"))
        self.assertEqual(cfg.destruction_log_path("/srv/m"), Path("/srv/m/destruction_log.jsonl"))

    def test_full_section_and_paths(self):
        cfg = parse_media_config({
            "enabled": True, "dir": "media_out", "snapshot": False, "clip": True, "jpeg_quality": 90,
            "retention_days": 14, "legal_hold_file": "/etc/qsentry/hold.json",
            "destruction_log": "logs/destruction.jsonl", "min_free_mb": 512, "queue_size": 8,
            "max_active_clips_per_channel": 2, "snapshot_max_frames": 100, "clip_buffer_packets": 512, "fsync": False,
        }, base_dir="/srv/qs")
        self.assertEqual(cfg.dir, str(Path("/srv/qs/media_out").resolve()))
        self.assertIsInstance(cfg.retention_days, float)
        self.assertEqual(cfg.root("/ignored"), Path(cfg.dir))
        self.assertEqual(cfg.legal_hold_path(cfg.root("/x")), Path("/etc/qsentry/hold.json"))
        self.assertEqual(cfg.destruction_log_path("/m"), Path("/m/logs/destruction.jsonl"))
        self.assertEqual(cfg.retention_policy(), "retention 14d")

    def test_strict_types(self):
        bad = [
            {"enabled": "false"}, {"snapshot": 1}, {"retention_days": "10"}, {"min_free_mb": True},
            {"jpeg_quality": 85.0},
            {"queue_size": True}, {"dir": 5}, {"legal_hold_file": ""}, {"destruction_log": " "},
            {"retention_days": float("nan")}, {"min_free_mb": None},
        ]
        for section in bad:
            with self.subTest(section=section), self.assertRaises(ConfigError):
                parse_media_config(section)

    def test_ranges_and_unknown_keys(self):
        bad = [
            {"sweep_interval_s": -1}, {"sweep_interval_s": 86401}, {"jpeg_quality": 0}, {"jpeg_quality": 101},
            {"retention_days": 0}, {"retention_days": 4000}, {"min_free_mb": -1}, {"queue_size": 0},
            {"max_active_clips_per_channel": 0}, {"snapshot_max_frames": 0}, {"clip_buffer_packets": 8},
            {"retension_days": 30},
        ]
        for section in bad:
            with self.subTest(section=section), self.assertRaises(ConfigError):
                parse_media_config(section)
        with self.assertRaises(ConfigError):
            parse_media_config(["enabled"])

    def test_post_s_is_rejected_because_it_has_no_effect(self):
        # P2R-37 (review C057): media.post_s was accepted, but the clip window comes from
        # events.clip_pre_s/clip_post_s (an operator setting media.post_s: 60 got 20 s clips).
        # P2R-37 warned; P2D-14 removed the key, so the configuration is rejected with a message
        # naming the setting that does have the effect.
        for value in (60, 20.0, 0):
            with self.subTest(post_s=value), self.assertNoLogs("qsentry.media.config", "WARNING"), \
                    self.assertRaises(ConfigError) as cm:
                parse_media_config({"post_s": value})
            self.assertIn("media.post_s was removed", str(cm.exception))
            self.assertIn("events.clip_post_s", str(cm.exception))

    def test_no_warning_for_a_valid_section(self):
        with self.assertNoLogs("qsentry.media.config", "WARNING"):
            parse_media_config(None)
            parse_media_config({"jpeg_quality": 70})

    def test_parse_config_rejects_post_s(self):
        raw = {"pipeline": {"mode": "video"}, "media": {"post_s": 60},
               "channels": [{"id": "c0", "url": CLIP, "pacing": "asap", "zones": ZONES,
                             "rules": [{"id": "i", "type": "intrusion", "zone": "z"}]}]}
        with self.assertRaises(ConfigError) as cm:
            parse_config(raw, ROOT)
        self.assertIn("media.post_s was removed", str(cm.exception))
        self.assertIn("events.clip_post_s", str(cm.exception))

    def test_factory(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsInstance(make_media_service(MediaConfig(enabled=False), d, live=True), NullMediaService)
            w = make_media_service(MediaConfig(), d, live=False)
            self.assertIsInstance(w, MediaWorker)
            self.assertEqual(w.root, Path(d) / "media")
            self.assertFalse(w.live)
            w.close()
            sw = make_sweeper(MediaConfig(retention_days=7), d)
            self.assertEqual((sw.root, sw.policy), (Path(d) / "media", "retention 7d"))
            self.assertEqual(sw.legal_hold_file, Path(d) / "media/legal_hold.json")


if __name__ == "__main__":
    unittest.main()
