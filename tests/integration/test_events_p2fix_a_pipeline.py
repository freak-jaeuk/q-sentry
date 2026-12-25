"""New people in the real pipeline (MUST-05 AC2), fix round P2 (P2R-05, P2R-06).

The real Pipeline (video-clock mode: ingest and decoding of the people test clip, the tracker, the
rule engine, the incident layer) with the detector replaced by a script keyed on the sample
number, so that where people stand is known exactly. Person A (100 x 300 px) stands in zone Z from
sample 2 on; person B joins from sample 15 and both stay until the end.

* ``idf``: ID-free intrusion (the default trigger), B 240 px from A. The trigger fires once per
  occupancy episode, so B brings no candidate; B must still be counted (P2R-05: an ``update`` line
  ``via: "state"`` with B's box, end count 2).
* ``trk``: track intrusion, B 160 px from A (boxes 60 px apart, both tracks observed): two people,
  not one (P2R-06: rule (b) merged them).
"""

from __future__ import annotations

import json
import queue
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.integration.helpers import CLIPS, channel, run_pipeline
from qsentry.common.types import Detections, InferResult, ResultStatus

ZONE = {"id": "Z", "polygon": [[0.3, 0.4], [0.8, 0.4], [0.8, 0.8], [0.3, 0.8]]}  # x 384-1024, y 288-576
A_X, B_DX = 560.0, {"idf": 240.0, "trk": 160.0}
FOOT_Y, W, H = 500.0, 100.0, 300.0


def box(cx: float) -> tuple[float, float, float, float]:
    return (cx - W / 2, FOOT_Y - H, cx + W / 2, FOOT_Y)


def script(channel_id: str, seq: int) -> list[tuple[float, float, float, float]]:
    boxes = [box(A_X)] if seq >= 2 else []
    if seq >= 15:
        boxes.append(box(A_X + B_DX[channel_id]))
    return boxes


class ScriptedDetector:
    """Stands in for OpenVINODetector: every submitted sample gets the scripted person boxes."""

    model_id, model_sha256, precision, config_sha256 = "scripted@0", "0" * 64, "f32", "1" * 64

    def __init__(self, manifest, adapter, clock_for, **_kw) -> None:
        self.clock_for = clock_for
        self.results: queue.SimpleQueue = queue.SimpleQueue()

    def describe(self) -> dict:
        return {"model_id": self.model_id, "precision_effective": self.precision}

    def wait_all(self) -> None:
        pass

    def submit(self, frame, meta, t_start_ns: int) -> None:
        rows = script(meta.channel_id, meta.seq)
        det = Detections(np.array(rows, np.float32).reshape(-1, 4), np.full(len(rows), 0.9, np.float32),
                         np.zeros(len(rows), np.int16))
        self.results.put(InferResult(meta=meta, status=ResultStatus.OK, detections=det, model_id=self.model_id,
                                     model_sha256=self.model_sha256, precision=self.precision,
                                     t_infer_start_ns=t_start_ns, t_infer_end_ns=self.clock_for(meta).now_ns(),
                                     config_sha256=self.config_sha256))


class NewPersonPipelineTests(unittest.TestCase):
    def test_newcomers_are_counted_in_the_real_pipeline(self):
        clip = str(CLIPS / "people_720p25_ippp.mp4")
        raw = {"pipeline": {"mode": "video"}, "media": {"enabled": False},
               "events": {"renotify_new_person": True},
               "channels": [{"id": cid, "url": clip, "pacing": "asap", "zones": [ZONE],
                             "rules": [{"id": f"{cid}-r", "type": "intrusion", "zone": "Z", "trigger": trig}]}
                            for cid, trig in (("idf", "id_free"), ("trk", "track"))]}
        with tempfile.TemporaryDirectory() as d, mock.patch("qsentry.app.OpenVINODetector", ScriptedDetector):
            out = Path(d)
            status, _ = run_pipeline(raw, out)
            events = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
            cands = [json.loads(x) for x in (out / "candidates.jsonl").read_text().splitlines()]
        for cid in ("idf", "trk"):
            ev = [e for e in events if e["ch"] == cid]
            with self.subTest(channel=cid):
                self.assertEqual(channel(status, cid)["samples"], 40)
                updates = [e for e in ev if e["kind"] == "update"]
                self.assertEqual([(u["cause"], u["count"]) for u in updates], [("new_person", 2)], ev)
                update = updates[0]
                self.assertEqual(update["via"], "state" if cid == "idf" else "candidate")
                self.assertTrue(3.0 <= update["t"] <= 3.8, update)  # B from sample 15 (3.0 s), once confirmed
                (x1, y1, x2, y2), = update["boxes"]
                self.assertAlmostEqual((x1 + x2) / 2, A_X + B_DX[cid], delta=8.0)
                self.assertAlmostEqual(y2, FOOT_Y, delta=8.0)
                alarms = [(e["notify"], e["cause"]) for e in ev if e["kind"] == "alarm"]
                self.assertEqual(alarms, [("first", "candidate"), ("renotify", "new_person")])
                self.assertEqual([e["count"] for e in ev if e["kind"] == "end"], [2])
        self.assertEqual(sum(c["ch"] == "idf" for c in cands), 1)  # ID-free: one firing per episode


if __name__ == "__main__":
    unittest.main()
