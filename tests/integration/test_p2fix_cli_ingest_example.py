"""P2R-47 (C096, CX03; contract K03) in the product: video-clock capture times are origin + PTS.

configs/example_rules.yaml, as shipped (IPPP clip) and on the IBBP clip with a ``video_start`` just
before UTC midnight: every candidate and alarm has ``frame_capture_at`` == origin + ``t`` to the
millisecond (the clock the rule schedules use) with ``capture_clock`` ``"pts"``, and the media of an
alarm lands in the date folder of that instant. On the B-frame clip the receive clock follows the
DTS and was 40-160 ms early, which put the t=2.8 alarm (00:00:00.000Z) in the previous day's folder.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from tests import ROOT
from qsentry.app import Pipeline
from qsentry.common.config import parse_config
from qsentry.events.records import iso_ms, utc_day

CONFIG = ROOT / "configs/example_rules.yaml"
IBBP = ROOT / "tests/data/clips/people_720p25_ibbp.mp4"


def lines_of(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def run_example(out: Path, *, url: Path | None = None, video_start: str | None = None):
    raw = yaml.safe_load(CONFIG.read_text())
    raw["output"] = {"dir": str(out), "status_interval_s": 0}
    raw["media"]["min_free_mb"] = 0
    if url is not None:
        raw["channels"][0]["url"] = str(url)
    if video_start is not None:
        raw["channels"][0]["video_start"] = video_start
    cfg = parse_config(raw, base_dir=CONFIG.parent)
    p = Pipeline(cfg)
    p.start()
    try:
        p.wait()
    finally:
        p.stop()
    return cfg.video_origin_ns(cfg.channels[0]), lines_of(out / "candidates.jsonl"), lines_of(out / "events.jsonl")


class VideoClockCaptureTimeTests(unittest.TestCase):
    def check_capture_times(self, origin: int, records: list[dict]) -> None:
        self.assertTrue(records)
        wrong = [(r.get("kind", "cand"), r["rule"], r["t"], r["frame_capture_at"], r["capture_clock"],
                  iso_ms(origin + int(round(r["t"] * 1e9)))) for r in records
                 if (r["frame_capture_at"], r["capture_clock"]) != (iso_ms(origin + int(round(r["t"] * 1e9))), "pts")]
        self.assertEqual(wrong, [])

    def check_media_folders(self, origin: int, out: Path, alarms: list[dict], media: list[dict]) -> set[str]:
        first = {a["event_id"]: a for a in alarms if a["notify"] == "first"}
        self.assertTrue(media)
        days = set()
        for m in media:
            day = utc_day(origin + int(round(first[m["event_id"]]["t"] * 1e9)))
            self.assertEqual(m["path"].split("/")[:2], ["cam01", day], m)
            days.add(day)
            if m["state"] == "complete":
                self.assertTrue((out / "media" / m["path"]).is_file(), m)
        return days

    def test_example_config_full_timestamps(self):
        # ExampleConfigTests compared frame_capture_at[:16] only; this compares the full timestamp
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            origin, cands, events = run_example(out)
            self.assertEqual(origin, 1_799_067_597 * 10**9)  # 2027-01-04T21:59:57+09:00
            alarms = [e for e in events if e["kind"] == "alarm"]
            self.assertEqual({a["rule"] for a in alarms}, {"intr-entry", "intr-entry-night", "cross-door"})
            self.check_capture_times(origin, cands + alarms)
            night = [a for a in alarms if a["rule"] == "intr-entry-night"]
            self.assertTrue(all(a["frame_capture_at"] >= "2027-01-04T13:00:00.000Z" for a in night), night)
            days = self.check_media_folders(origin, out, alarms, [e for e in events if e["kind"] == "media"])
            self.assertEqual(days, {"20270104"})

    def test_b_frame_clip_across_utc_midnight(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            origin, cands, events = run_example(out, url=IBBP, video_start="2027-01-04T23:59:57.200+00:00")
            alarms = [e for e in events if e["kind"] == "alarm"]
            self.check_capture_times(origin, cands + alarms)
            entry = next(a for a in alarms if a["rule"] == "intr-entry")
            self.assertEqual((entry["t"], entry["frame_capture_at"]), (2.8, "2027-01-05T00:00:00.000Z"))
            days = self.check_media_folders(origin, out, alarms, [e for e in events if e["kind"] == "media"])
            self.assertEqual(days, {"20270105"})
            self.assertTrue(list((out / "media/cam01/20270105").glob(f"{entry['event_id']}_snapshot.jpg")))
            self.assertFalse((out / "media/cam01/20270104").exists())


if __name__ == "__main__":
    unittest.main()
