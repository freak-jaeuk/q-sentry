"""P2R-27 (C040): with a direction condition (``heading``) the rule state (RuleState active, count,
track ids) holds only the subjects that met it, like the candidates do.

Before the fix the state took every track inside the zone (intrusion) or past T (loitering), so a
person standing still in a heading rule's zone kept an incident open until stop, confirmed a pending
alarm (``confirm_s``), raised periodic re-notifications (``renotify_s``) and merged a later
qualifying intruder into an old incident without an alarm. The incident layer reads the state for
release, confirmation and re-notification (events/processor.py ``_observe``).

Synthetic scene, 5 fps, 1000 x 1000 frames: track 1 walks east (+x, 100 px/s, 0.83 box heights per
second) into the zone and is gone after 3 s; track 2 stands still inside the zone from 1 s on.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.events import EventLog, EventProcessor, EventsConfig
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, foot_box, make_rules, state

ZONE = {"id": "z", "polygon": [[0.3, 0.3], [0.7, 0.3], [0.7, 0.9], [0.3, 0.9]]}  # x 300..700, y 300..900
EAST = {"deg": 0, "tol_deg": 45, "min_speed": 0.2}
INTRUSION = {"zones": [ZONE], "rules": [{"id": "east", "type": "intrusion", "zone": "z", "trigger": "track",
                                         "heading": EAST}]}


def scene(t: float, standing: bool = True, late_walker: bool = False) -> dict:
    spec = {}
    if t <= 3.0 + 1e-9:
        spec[1] = foot_box(200 + 100 * t, 600)  # walks east into the zone: qualifies
    if standing and t >= 1.0 - 1e-9:
        spec[2] = foot_box(450, 700)             # stands still in the zone: never qualifies
    if late_walker and 45.0 - 1e-9 <= t <= 48.0 + 1e-9:
        spec[3] = foot_box(200 + 100 * (t - 45.0), 500)  # a second east walker after the merge window
    return spec


def run_events(samples: int, events: EventsConfig, **scene_kw) -> tuple[list[dict], list[dict], Driver]:
    """Rules -> EventProcessor -> EventLog (video-clock mode); returns events.jsonl, candidates.jsonl."""
    d = Driver(make_rules(INTRUSION))
    st = ScriptedTracks()
    with tempfile.TemporaryDirectory() as tmp:
        log = EventLog(tmp, False)
        proc = EventProcessor(["cam01"], events, log, None, live=False)
        for _ in range(samples):
            rep = st.report(d.t, scene(d.t, **scene_kw))
            out = d.step(None, rep)
            ctx = {"model_id": "m", "model_sha256": "a" * 64, "precision": "fp32", "config_sha256": "b" * 64,
                   "wall_of": lambda ns: ns,
                   "track_boxes": (lambda rep=rep: {o.id: o.box for o in rep.tracks}),
                   "track_observed": (lambda rep=rep: frozenset(o.id for o in rep.tracks if o.state == "confirmed"))}
            proc.process(out, ctx)
        proc.stop()
        log.close()
        ev = [json.loads(x) for x in (Path(tmp) / "events.jsonl").read_text().splitlines()]
        ca = [json.loads(x) for x in (Path(tmp) / "candidates.jsonl").read_text().splitlines()]
    return ev, ca, d


class IntrusionHeadingStateTests(unittest.TestCase):
    def test_standing_person_who_never_meets_the_heading_is_not_in_the_state(self):
        d = Driver(make_rules(INTRUSION))
        st = ScriptedTracks()
        rows = []
        for _ in range(40):
            out = d.step(None, st.report(d.t, scene(d.t)))
            s = state(out, "east")
            rows.append((out.t_s, s.active, s.count, s.track_ids))
        self.assertEqual([c.subject for c in d.candidates], ["track:1"])
        fired_at = d.candidates[0].t_s
        for t, active, count, ids in rows:
            if t < fired_at - 1e-9:
                self.assertEqual((active, count, ids), (False, 0, ()), t)
            elif t <= 3.0 + 1e-9:
                self.assertEqual((active, count, ids), (True, 1, (1,)), t)  # track 2 is inside but does not count
            else:
                self.assertEqual((active, count, ids), (False, 0, ()), t)   # track 1 gone: the rule is clear
        # The candidate still counts every person of the rule's classes in the zone (Candidate.count).
        self.assertEqual(d.candidates[0].count, 2)

    def test_qualified_subject_stays_in_the_state_while_inside(self):
        # Once a subject met the heading (fired), it stays in the state while it is inside the zone,
        # also after it stopped moving: the condition began for it, the incident must not release.
        d = Driver(make_rules(INTRUSION))
        st = ScriptedTracks()
        for k in range(30):
            x = min(200 + 100 * d.t, 400.0)  # walks in, stops at x = 400 (t = 2.0) and stands there
            out = d.step(None, st.report(d.t, {1: foot_box(x, 600)}))
        self.assertEqual([c.subject for c in d.candidates], ["track:1"])
        self.assertEqual((state(out, "east").active, state(out, "east").track_ids), (True, (1,)))


class LoiteringHeadingStateTests(unittest.TestCase):
    def test_stationary_person_past_t_is_not_loitering_under_a_heading(self):
        d = Driver(make_rules({"zones": [ZONE], "rules": [{"id": "l", "type": "loitering", "zone": "z",
                                                          "dwell_s": 2.0, "heading": EAST}]}))
        st = ScriptedTracks()
        for _ in range(75):  # 15 s standing still inside: dwell far past T, heading never met
            out = d.step(None, st.report(d.t, {1: foot_box(450, 700)}))
            s = state(out, "l")
            self.assertEqual((s.active, s.count, s.track_ids), (False, 0, ()), out.t_s)
        self.assertEqual(d.candidates, [])

    def test_qualifier_counts_and_the_stationary_one_does_not(self):
        d = Driver(make_rules({"zones": [ZONE], "rules": [{"id": "l", "type": "loitering", "zone": "z",
                                                          "dwell_s": 2.0, "heading": EAST}]}))
        st = ScriptedTracks()
        for k in range(20):
            x = 320 + 20 * k  # drifts east through the zone (100 px/s)
            out = d.step(None, st.report(d.t, {1: foot_box(x, 600), 2: foot_box(450, 700)}))
        self.assertEqual([c.subject for c in d.candidates], ["track:1"])
        s = state(out, "l")
        self.assertEqual((s.active, s.count, s.track_ids), (True, 1, (1,)))


class IncidentLayerTests(unittest.TestCase):
    """The state reaches the incident layer: a non-qualifier must not keep, confirm or re-notify."""

    def test_incident_releases_although_a_non_qualifier_stands_in_the_zone(self):
        ev, _, _ = run_events(150, EventsConfig(snapshot=False, clip=False, renotify_s=5.0))
        alarms = [(e["notify"], e.get("cause")) for e in ev if e["kind"] == "alarm"]
        self.assertEqual(alarms, [("first", "candidate")])  # no periodic re-notification for track 2
        (end,) = [e for e in ev if e["kind"] == "end"]
        self.assertEqual(end["reason"], "released")
        self.assertLess(end["t"], 10.0, end)

    def test_non_qualifier_does_not_confirm_a_pending_alarm(self):
        # confirm_s 4: the walker is gone (t 3.0) before its incident is confirmed (t 5.0).
        ev, _, _ = run_events(150, EventsConfig(snapshot=False, clip=False, confirm_s=4.0))
        self.assertEqual([e for e in ev if e["kind"] == "alarm"], [])

    def test_later_qualifier_gets_its_own_alarm(self):
        ev, ca, _ = run_events(300, EventsConfig(snapshot=False, clip=False), late_walker=True)
        alarms = [(e["notify"], e["track_ids"]) for e in ev if e["kind"] == "alarm"]
        self.assertEqual(alarms, [("first", [1]), ("first", [3])])
        late = [c for c in ca if c["track_ids"] == [3]]
        self.assertEqual([(c["suppressed"], c["reason"]) for c in late], [(False, None)])


if __name__ == "__main__":
    unittest.main()
