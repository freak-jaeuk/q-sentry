"""P2R-74 (C078): schedule arming on unobserved and paused samples, the size gate on track rules
and the count of a track intrusion.

* A schedule is applied on every sample, observed or not and paused or not (design 14장: "스케줄
  해제와 일시정지는 이런 샘플에서도 적용한다"; events/processor.py item 7: a schedule end during a
  camera outage still ends the incident when it happens). RuleState.armed is False from the first
  sample at or past the schedule end, also while the camera is out or the rules are paused.
* Track rules pass the zone's gates, size included (MUST-04 AC3: 게이트는 클래스, 박스 높이/프레임
  높이 범위, 점수).
* Candidate.count is the number of objects of the rule's classes in the zone at t_s, also for a track
  intrusion with several tracks inside.

5 fps, 1000 x 1000 frames; wall_s = t (UTC 1970-01-01 00:00:00 + t), so a UTC daily range
00:00:00-00:00:03 ends at t = 3.0.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.events import EventLog, EventProcessor, EventsConfig
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules, state

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
IN = foot_box(250, 700)
ENDS_AT_3 = {"s": {"tz": "UTC", "daily": ["00:00:00-00:00:03"]}}
CTX = {"model_id": "m", "model_sha256": "a" * 64, "precision": "fp32", "config_sha256": "b" * 64,
       "wall_of": lambda ns: ns, "track_boxes": None, "track_observed": None}


def scheduled_track_rule() -> dict:
    return {"zones": [GATE], "rules": [{"id": "t", "type": "intrusion", "zone": "gate", "trigger": "track",
                                        "schedule": "s"}]}


class ScheduleOnUnobservedSamplesTests(unittest.TestCase):
    def feed(self, sink=None) -> list:
        """A person in the zone; the camera is out (samples not observed) from 2.0 to 5.0 s."""
        d = Driver(make_rules(scheduled_track_rule(), ENDS_AT_3))
        st = ScriptedTracks()
        for _ in range(40):
            observed = not (2.0 - 1e-9 <= d.t < 5.0 - 1e-9)
            if observed:
                out = d.step(dets(IN), st.report(d.t, {1: IN}))
            else:
                out = d.step(observed=False)
            if sink is not None:
                sink(out)
        return d.outputs

    def test_schedule_end_during_an_outage_disarms_at_the_end(self):
        outs = self.feed()
        disarmed = [o.t_s for o in outs if not state(o, "t").armed]
        self.assertEqual(disarmed[0], 3.0)
        at3 = next(o for o in outs if o.t_s == 3.0)
        self.assertFalse(at3.observed)
        self.assertEqual((state(at3, "t").armed, state(at3, "t").active), (False, False))

    def test_the_incident_ends_at_the_schedule_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = EventLog(tmp, False)
            proc = EventProcessor(["cam01"], EventsConfig(snapshot=False, clip=False), log, None, live=False)
            self.feed(lambda out: proc.process(out, CTX))
            proc.stop()
            log.close()
            ev = [json.loads(x) for x in (Path(tmp) / "events.jsonl").read_text().splitlines()]
        got = [(e["kind"], e["t"], e.get("reason")) for e in ev if e["kind"] in ("alarm", "end")]
        self.assertEqual(got, [("alarm", 0.0, None), ("end", 3.0, "schedule")])


class ScheduleOnPausedSamplesTests(unittest.TestCase):
    def test_paused_samples_past_the_schedule_end_are_disarmed(self):
        rules = make_rules(scheduled_track_rule(), ENDS_AT_3)
        d = Driver(rules)
        st = ScriptedTracks()
        rows = []
        for _ in range(40):
            if abs(d.t - 2.0) < 1e-9:
                rules.pause("ptz_moving")
            if abs(d.t - 5.0) < 1e-9:
                rules.resume()
            out = d.step(dets(IN), st.report(d.t, {1: IN}))
            rows.append((out.t_s, out.paused, state(out, "t").armed))
        paused = [(t, armed) for t, p, armed in rows if p]
        self.assertEqual([t for t, _ in paused], [round(2.0 + 0.2 * j, 6) for j in range(15)])  # 2.0 .. 4.8
        for t, armed in paused:
            self.assertEqual(armed, t < 3.0 - 1e-9, t)  # armed before the end, disarmed from 3.0 on
        self.assertEqual(rules.stats()["disarms"], 1)
        self.assertEqual(d.candidates[0].t_s, 0.0)
        self.assertEqual(len(d.candidates), 1)  # never re-armed in this run


class TrackSizeGateTests(unittest.TestCase):
    def run_track(self, zone: dict, box: tuple) -> Driver:
        d = Driver(make_rules({"zones": [zone], "rules": [{"id": "t", "type": "intrusion", "zone": "gate",
                                                            "trigger": "track"}]}))
        st = ScriptedTracks()
        for _ in range(3):
            d.step(dets(), st.report(d.t, {1: box}))
        return d

    def test_track_outside_the_height_range_does_not_enter(self):
        tall = foot_box(250, 700, 60, 300)    # 0.3 of the frame height
        small = foot_box(250, 700, 40, 120)   # 0.12
        self.assertEqual(self.run_track(dict(GATE, max_height=0.2), tall).candidates, [])
        self.assertEqual(self.run_track(dict(GATE, min_height=0.2), small).candidates, [])
        # Controls: the same tracks inside the range do enter.
        self.assertEqual(len(self.run_track(dict(GATE, max_height=0.2), small).candidates), 1)
        self.assertEqual(len(self.run_track(dict(GATE, min_height=0.2), tall).candidates), 1)

    def test_loitering_track_outside_the_height_range_never_loiters(self):
        d = Driver(make_rules({"zones": [dict(GATE, max_height=0.2)], "rules": [
            {"id": "l", "type": "loitering", "zone": "gate", "dwell_s": 1.0}]}))
        st = ScriptedTracks()
        for _ in range(10):
            out = d.step(dets(), st.report(d.t, {1: foot_box(250, 700, 60, 300), 2: foot_box(300, 800)}))
        self.assertEqual([c.subject for c in d.candidates], ["track:2"])
        self.assertEqual((state(out, "l").count, state(out, "l").track_ids), (1, (2,)))


class TrackIntrusionCountTests(unittest.TestCase):
    def test_two_tracks_entering_together_count_two(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "t", "type": "intrusion", "zone": "gate",
                                                            "trigger": "track"}]}))
        st = ScriptedTracks()
        out = d.step(dets(), st.report(d.t, {1: foot_box(200, 700), 2: foot_box(330, 700)}))
        self.assertEqual([(c.subject, c.count, c.track_ids) for c in d.candidates],
                         [("track:1", 2, (1,)), ("track:2", 2, (2,))])
        self.assertEqual((state(out, "t").count, state(out, "t").track_ids), (2, (1, 2)))
        # A third person joining later: its candidate counts all three inside.
        out = d.step(dets(), st.report(d.t, {1: foot_box(200, 700), 2: foot_box(330, 700), 3: foot_box(260, 800)}))
        self.assertEqual([(c.subject, c.count) for c in out.candidates], [("track:3", 3)])


if __name__ == "__main__":
    unittest.main()
