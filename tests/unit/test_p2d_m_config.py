"""Decision P2D-14 (a): ``media.pre_s`` and ``media.post_s`` are removed. They never
set the clip window (``events.clip_pre_s``/``clip_post_s`` and the rule overrides do); ``post_s`` had
no effect and ``pre_s`` only enlarged the packet ring. The strict parser now rejects them with a
message that names the setting to use, so ``qsentry run`` stops with exit code 2, and the ring
minimum is ``max(events.clip_pre_s + confirm_s, the same for every merged rule override)`` plus the
handling margin (5 s live, 30 s video-clock); the channel runner adds the GOP.
"""

import contextlib
import dataclasses
import io
import tempfile
import unittest
from pathlib import Path

import yaml

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.common.config import ConfigError, parse_config
from qsentry.media.config import MediaConfig, parse_media_config

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")
ZONES = [{"id": "z", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}]


def raw_config(live=False, events=None, media=None, rules=None):
    ch = {"id": "c0", "url": CLIP, "pacing": "realtime" if live else "asap", "zones": ZONES,
          "rules": rules or [{"id": "i", "type": "intrusion", "zone": "z"}]}
    if live:
        ch["loop"] = True
    raw = {"pipeline": {"mode": "live" if live else "video"}, "channels": [ch]}
    if events is not None:
        raw["events"] = events
    if media is not None:
        raw["media"] = media
    return raw


class RemovedKeysTests(unittest.TestCase):
    def test_the_fields_are_gone(self):
        names = {f.name for f in dataclasses.fields(MediaConfig)}
        self.assertNotIn("pre_s", names)  # before P2D-14: a ring term
        self.assertNotIn("post_s", names)  # before P2D-14: no effect, warned

    def test_pre_s_is_rejected_naming_the_events_window(self):
        for value in (10, 5.0, 0):
            with self.subTest(value=value), self.assertRaises(ConfigError) as ctx:
                parse_media_config({"pre_s": value})
            msg = str(ctx.exception)
            self.assertIn("media.pre_s was removed", msg)
            self.assertIn("events.clip_pre_s", msg)
            self.assertIn("channels[].ring_seconds", msg)

    def test_post_s_is_rejected_naming_the_events_window(self):
        with self.assertRaises(ConfigError) as ctx:
            parse_media_config({"post_s": 20})
        msg = str(ctx.exception)
        self.assertIn("media.post_s was removed", msg)
        self.assertIn("events.clip_post_s", msg)

    def test_both_and_other_unknown_keys(self):
        with self.assertRaises(ConfigError) as ctx:
            parse_media_config({"pre_s": 10, "post_s": 20})
        self.assertIn("media.pre_s was removed", str(ctx.exception))
        self.assertIn("media.post_s was removed", str(ctx.exception))
        with self.assertRaises(ConfigError) as ctx:
            parse_media_config({"pre": 10})
        self.assertIn("unknown key(s) in media", str(ctx.exception))  # the generic message stays
        with self.assertRaises(ConfigError) as ctx:
            parse_media_config({"pre_s": "ten"})  # rejected for the key, whatever the value
        self.assertIn("media.pre_s was removed", str(ctx.exception))

    def test_parse_config_rejects_them(self):
        for media, text in (({"pre_s": 10}, "media.pre_s was removed"), ({"post_s": 60}, "media.post_s was removed")):
            with self.subTest(media=media), self.assertRaises(ConfigError) as ctx:
                parse_config(raw_config(media=media), ROOT)
            self.assertIn(text, str(ctx.exception))

    def test_qsentry_run_exits_2(self):
        from qsentry.cli import main as cli_main

        with tempfile.TemporaryDirectory() as d:
            raw = raw_config(media={"pre_s": 10})
            raw["output"] = {"dir": str(Path(d) / "out")}
            raw["model"] = {"manifest": str(Path(d) / "no_model" / "manifest.json")}  # never loaded
            path = Path(d) / "c.yaml"
            path.write_text(yaml.safe_dump(raw))
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                code = cli_main(["run", "-c", str(path)])
            self.assertEqual(code, 2)
            self.assertIn("media.pre_s was removed", err.getvalue())
            self.assertFalse((Path(d) / "out").exists())


class RingMinimumTests(unittest.TestCase):
    def ring(self, live, events=None, rules=None):
        from qsentry.app import media_ring_min_s

        return media_ring_min_s(parse_config(raw_config(live=live, events=events, rules=rules), ROOT), live)

    def test_defaults_unchanged(self):  # pin: 10 + 5 live, 10 + 30 video-clock
        self.assertEqual((self.ring(True), self.ring(False)), (15.0, 40.0))

    def test_smaller_windows_give_smaller_rings(self):
        self.assertEqual((self.ring(True, {"clip_pre_s": 5}), self.ring(False, {"clip_pre_s": 5})), (10.0, 35.0))
        self.assertEqual((self.ring(True, {"clip_pre_s": 0}), self.ring(False, {"clip_pre_s": 0})), (5.0, 30.0))
        self.assertEqual(self.ring(False, {"clip_pre_s": 2}), 32.0)  # the integration tests' window

    def test_confirm_s_and_overrides_stay_terms(self):
        self.assertEqual(self.ring(True, {"clip_pre_s": 5, "confirm_s": 3}), 13.0)
        rules = [{"id": "i", "type": "intrusion", "zone": "z"}, {"id": "j", "type": "intrusion", "zone": "z"}]
        events = {"clip_pre_s": 2, "rule_overrides": {"j": {"clip_pre_s": 4, "confirm_s": 6}}}
        self.assertEqual(self.ring(True, events, rules), 15.0)  # 4 + 6 + 5


if __name__ == "__main__":
    unittest.main()
