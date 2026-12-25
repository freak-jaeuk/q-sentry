"""P2R-20 end to end: a live pipeline on the simulated RTSP camera (127.0.0.1) with a zone that a
person occupies from the first frame, so the alarm falls in the first GOP of the session.

FFmpeg's RTSP client gives the session's first packet, the keyframe, no pts or dts. The clip of that
alarm used to be FAILED ("no keyframe with a timestamp in the packet ring"; its snapshot was
COMPLETE), or, handled later, to start one GOP late. Now it starts at the session's first keyframe
(MUST-06 AC2, AC3)."""

import json
import tempfile
import unittest
from pathlib import Path

from tests.integration.helpers import CLIPS, run_pipeline, wait_until
from tests.unit.test_media_helpers import read_clip
from rtsp_sim_camera import SimCamera

# Bottom right of the people clip: a person stands there from the first frame.
ZONES = [{"id": "front", "polygon": [[0.55, 0.8], [0.95, 0.8], [0.95, 1.0], [0.55, 1.0]]}]
RULES = [{"id": "intr-front", "type": "intrusion", "zone": "front"}]


def lines(out: Path, kind: str) -> list[dict]:
    rows = []
    for f in sorted(out.glob("events*.jsonl")):
        rows += [json.loads(x) for x in f.read_text().splitlines() if f'"kind":"{kind}"' in x]
    return rows


class RtspFirstGopClipTests(unittest.TestCase):
    def run_camera(self, clip: str):
        cam = SimCamera(str(CLIPS / clip)).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                out = Path(d)

                def until_clip_final(p):
                    def done():
                        p.event_log.flush()
                        return any(m["media"] == "clip" and m["state"] != "generating" for m in lines(out, "media"))
                    self.assertTrue(wait_until(done, 60), "no final clip result")

                raw = {"pipeline": {"mode": "live"},
                       "rtsp": {"timeout_s": 2, "backoff_initial_s": 0.5, "backoff_max_s": 2},
                       "events": {"clip_pre_s": 10.0, "clip_post_s": 4.0}, "media": {"min_free_mb": 0},
                       "channels": [{"id": "rtsp1", "url": cam.url("cam1", with_credentials=False), "zones": ZONES,
                                     "rules": RULES}]}
                status, _ = run_pipeline(raw, out, duration=0, during=until_clip_final)
                alarms = [a for a in lines(out, "alarm") if a["notify"] == "first"]
                media = lines(out, "media")
                clip = next(m for m in media if m["media"] == "clip" and m["state"] != "generating")
                path = out / "media" / clip["path"] if clip["path"] else None
                info = read_clip(path) if path is not None and path.is_file() else None
                return status, alarms, clip, info
        finally:
            cam.stop()

    def check(self, clip_name: str):
        status, alarms, clip, info = self.run_camera(clip_name)
        self.assertEqual(status["channels"][0]["reconnects"], 0)
        self.assertTrue(alarms, "no alarm")
        alarm = next(a for a in alarms if a["event_id"] == clip["event_id"])
        self.assertLess(alarm["t"], 10.0)  # the pre-roll (10 s) reaches back to the session's start
        self.assertIn(clip["state"], ("complete", "truncated"), clip)
        self.assertEqual(clip["start_t"], 0.0)  # the session's first keyframe, which had no timestamp
        self.assertIsNotNone(info)
        self.assertEqual(len(info["frames"]), len(info["packets"]))
        self.assertTrue(info["frames"][0][1], "the clip starts with a keyframe")
        self.assertEqual(info["corrupt_frames"], 0)
        print(f"\n[rtsp first GOP {clip_name}] alarm t={alarm['t']} clip {clip['state']} "
              f"[{clip['start_t']}, {clip['end_t']}] frames={len(info['frames'])}")

    def test_ippp_camera(self):
        self.check("people_720p25_ippp.mp4")

    def test_ibbp_camera(self):
        # B-frames: the first packets also lack dts.
        self.check("people_720p25_ibbp.mp4")


if __name__ == "__main__":
    unittest.main()
