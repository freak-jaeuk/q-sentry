"""P2R-45 (C042, contract K02): a candidate names the sample its boxes were seen in, and P2R-46 (C072,
contract K03): every RuleOutput carries the capture time of its sample.

K02: a track rule that fires while its track is lost carries the track's last observed box; the
candidate now also carries that observation's media time, PTS and sequence number
(``Candidate.evidence_t_s``/``evidence_pts``/``evidence_seq``; read through ``ev_t_s``/``ev_pts``/
``ev_seq``). Before the fix only the box was the old one: the alarm's evidence_t, the snapshot
request and the eval's box test used the firing sample. Firings whose subject is observed in the
firing sample (and ID-free firings, line crossings, occupancy firings, which happen at a hit sample)
leave the fields None: the evidence is the firing sample. Since decision P2D-01 a track loitering
rule fires only at a sample where its track is observed in the zone, so it never fires while lost;
the lost-track case is a track intrusion rule whose heading condition is met while the track is
lost (scripted tracks: the real tracker freezes a lost track's direction).

K03: ``ChannelRules`` fills ``RuleOutput.t_capture_ns``/``capture_source`` from the arguments of
``update()`` on every output, so the incident layer stamps alarms raised without a candidate
(confirmed, periodic) with their own sample's capture time.
"""

from __future__ import annotations

import math
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry.common.event_types import Trigger
from qsentry.track import ChannelTracker, TrackerConfig
from qsentry.track.channel import TrackReport
from tests.unit.test_rules_helpers import Driver, ScriptedTracks, dets, foot_box, make_rules

GATE = {"id": "gate", "polygon": [[0.1, 0.5], [0.4, 0.5], [0.4, 0.95], [0.1, 0.95]]}  # x 100..400, y 500..950
FENCE = {"id": "fence", "points": [[0.5, 0.1], [0.5, 0.9]]}
IN = foot_box(250, 700)
EMPTY = TrackReport((), (), ())


def pts_of(t: float) -> int:
    return int(round(t * 90000))  # Driver: 90 kHz PTS


class LostTrackEvidenceTests(unittest.TestCase):
    @staticmethod
    def lost_after_8_8(rule: dict) -> Driver:
        # Enters at 0.2 s, observed until 8.8 s (seq 44) moving up, lost afterwards; from 10.2 s on
        # (seq 51) the scripted direction is +x.
        d = Driver(make_rules({"zones": [GATE], "rules": [rule]}))
        st = ScriptedTracks()
        d.step(dets(), st.report(d.t, {}))
        for k in range(1, 56):
            spec = {1: foot_box(250 + k, 700)} if k <= 44 else {1: None}
            d.step(dets(), st.report(d.t, spec, direction={1: (60.0, 0.0) if k >= 51 else (0.0, -50.0)}))
        return d

    def test_lost_track_fires_with_its_last_observation(self):
        # The K02 reference case: fires at 10.2 s while lost, evidenced by the observation at 8.8 s.
        d = self.lost_after_8_8({"id": "h", "type": "intrusion", "zone": "gate", "trigger": "track",
                                 "heading": {"deg": 0, "tol_deg": 30, "min_speed": 0.0}})
        (c,) = d.candidates
        self.assertEqual((c.seq, c.t_s, c.onset_s), (51, 10.2, 0.2))
        self.assertEqual((c.evidence_t_s, c.evidence_pts, c.evidence_seq), (8.8, pts_of(8.8), 44))
        self.assertEqual((c.ev_t_s, c.ev_pts, c.ev_seq), (8.8, pts_of(8.8), 44))
        self.assertEqual(c.boxes, (foot_box(250 + 44, 700),))  # the box seen at the evidence sample

    def test_lost_loiterer_does_not_fire(self):
        # P2D-01: the same track under a loitering rule (T 10 s) reaches T while lost and never fires;
        # the rule state never lists it.
        d = self.lost_after_8_8({"id": "l", "type": "loitering", "zone": "gate"})
        self.assertEqual(d.candidates, [])
        self.assertFalse(any(o.states[0].active for o in d.outputs))

    def test_observed_loiterer_is_evidenced_by_the_firing_sample(self):
        d = Driver(make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate",
                                                           "dwell_s": 2.0}]}))
        st = ScriptedTracks()
        for _ in range(12):
            d.step(dets(), st.report(d.t, {1: IN}))
        (c,) = d.candidates
        self.assertEqual((c.evidence_t_s, c.evidence_pts, c.evidence_seq), (None, None, None))
        self.assertEqual((c.ev_t_s, c.ev_pts, c.ev_seq), (c.t_s, c.pts, c.seq))

    def test_heading_intrusion_fires_while_lost(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "h", "type": "intrusion", "zone": "gate",
                                                         "trigger": "track",
                                                         "heading": {"deg": 0, "tol_deg": 30, "min_speed": 0.0}}]})
        d = Driver(rules)
        st = ScriptedTracks(trajectory_s=0.1)
        d.step(dets(), st.report(d.t, {1: IN}, direction={1: (0.0, -50.0)}))  # t 0.0, moving up: no
        out = d.step(dets(), st.report(d.t, {1: None}, direction={1: (60.0, 0.0)}))  # lost, now heading +x
        (c,) = out.candidates
        self.assertEqual((c.t_s, c.seq), (0.2, 1))
        self.assertEqual((c.ev_t_s, c.ev_pts, c.ev_seq), (0.0, 0, 0))
        self.assertEqual(c.boxes, (IN,))

    def test_real_tracker_lost_loiterer(self):
        # Seen 0-1.4 s, then lost (T 2 s is reached at 2.0 s while the tracker holds the track): no
        # candidate while lost (P2D-01). Seen again from 2.4 s: fires there, evidenced by that sample.
        for back in (None, 12):
            with self.subTest(seen_again_from=back):
                rules = make_rules({"zones": [GATE], "rules": [{"id": "l", "type": "loitering", "zone": "gate",
                                                                 "dwell_s": 2.0}]})
                tracker = ChannelTracker(TrackerConfig(lost_buffer_s=2.0))
                d = Driver(rules)
                states = {}
                for k in range(20):
                    seen = k < 8 or (back is not None and k >= back)
                    det = dets(foot_box(250, 700, 60, 160)) if seen else dets()
                    rep = tracker.update(det, d.t, pts_of(d.t))
                    states[k] = {o.id: o.state.value for o in rep.tracks}
                    out = d.step(det, rep)
                    if out.candidates:
                        break
                self.assertEqual(states[10], {1: "lost"})  # held as lost at T
                if back is None:
                    self.assertEqual(d.candidates, [])
                    continue
                (c,) = d.candidates
                self.assertEqual((c.seq, c.t_s, states[c.seq]), (12, 2.4, {1: "confirmed"}))
                self.assertEqual((c.evidence_t_s, c.evidence_pts, c.evidence_seq), (None, None, None))
                self.assertEqual((c.ev_t_s, c.ev_pts, c.ev_seq), (2.4, pts_of(2.4), 12))
                self.assertEqual(c.boxes, (rep.tracks[0].box,))


class FiringSampleEvidenceTests(unittest.TestCase):
    def test_id_free_line_and_occupancy_have_no_evidence_fields(self):
        d = Driver(make_rules({"zones": [GATE], "lines": [FENCE], "rules": [
            {"id": "i", "type": "intrusion", "zone": "gate"},
            {"id": "o", "type": "loitering", "zone": "gate", "dwell_s": 1.0, "occupancy": True},
            {"id": "x", "type": "line_crossing", "line": "fence"}]}))
        st = ScriptedTracks()
        for k in range(8):
            d.step(dets(IN), st.report(d.t, {2: foot_box(300 + 60 * k, 500)}))
        self.assertEqual(sorted(c.rule_id for c in d.candidates), ["i", "o", "x"])
        for c in d.candidates:
            self.assertEqual((c.evidence_t_s, c.evidence_pts, c.evidence_seq), (None, None, None), c.rule_id)
        occ = next(c for c in d.candidates if c.trigger is Trigger.OCCUPANCY)
        self.assertEqual(occ.ev_t_s, occ.t_s)


class CaptureTimeTests(unittest.TestCase):
    """K03: t_capture_ns and capture_source as given to update(), on every output."""

    def update(self, rules, k: int, t: float, **kw):
        finite = math.isfinite(t)
        args = dict(seq=k, pts=pts_of(t) if finite else 0, t_s=t, wall_s=1000.0 + (t if finite else 0.0),
                    src_w=1000, src_h=1000, detections=dets(IN), tracks=EMPTY, observed=True,
                    t_capture_ns=5_000_000_000 + 1000 * k, capture_source="pts")
        args.update(kw)
        out = rules.update(**args)
        self.assertEqual((out.t_capture_ns, out.capture_source), (args["t_capture_ns"], args["capture_source"]),
                         (k, t, kw))
        return out

    def test_every_output_carries_the_capture_time(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate"}]})
        self.update(rules, 0, 0.0)
        out = self.update(rules, 1, 0.2)                      # observed, with a candidate
        self.assertEqual(len(out.candidates), 1)
        self.assertEqual(out.candidates[0].t_capture_ns, out.t_capture_ns)
        self.update(rules, 2, 0.4, observed=False, detections=None, tracks=None)   # not observed
        self.update(rules, 3, 0.4)                            # repeated instant
        self.update(rules, 4, math.nan)                       # non-finite time
        self.update(rules, 5, 0.6, src_w=0)                   # unusable frame size
        self.update(rules, 6, 0.8, capture_source="recv", t_capture_ns=123)
        rules.pause("ptz_moving")
        self.assertTrue(self.update(rules, 7, 1.0).paused)    # paused
        rules.resume()
        self.update(rules, 8, 1.2)

    def test_disarmed_and_ruleless_channels(self):
        rules = make_rules({"zones": [GATE], "rules": [{"id": "i", "type": "intrusion", "zone": "gate",
                                                         "schedule": "never"}]},
                           schedules={"never": {"tz": "UTC", "daily": ["00:00-00:01"]}})
        self.assertFalse(self.update(rules, 0, 3600.0).states[0].armed)
        self.update(make_rules({"zones": [GATE], "rules": []}), 0, 0.0)


if __name__ == "__main__":
    unittest.main()
