"""P2R-45 and P2R-07 (events side, contracts K01 and K02): the snapshot and the clip request name
the alarm's evidence sample (``Candidate.ev_t_s``/``ev_pts``/``ev_seq``) with its time, PTS and
sequence number, and the clip's extra post-roll (the alarm's lateness behind its evidence) is
measured on the incident clock, so a timeline reset between the evidence and the alarm does not
inflate or cut it."""

import tempfile
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_events_p2fix_b_support import Feed, Media
from qsentry.common.event_types import MediaKind


class EvidenceSampleTests(unittest.TestCase):
    def test_requests_name_the_evidence_sample_of_a_lost_subject(self):
        """A loiterer lost since 8.8 s fires at 10.2 s with its last observed box (C042)."""
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                media = Media()
                f = Feed(d, live=live, media=media)
                self.addCleanup(f.log.close)
                f.step(dict(tid=1, evidence=(8.8, 792000, 44)), t=10.2)
                snap, clip = media.requests
                self.assertEqual((snap.kind, clip.kind), (MediaKind.SNAPSHOT, MediaKind.CLIP))
                for r in (snap, clip):
                    self.assertEqual((r.t_s, r.pts, r.seq), (8.8, 792000, 44))
                self.assertEqual((clip.pre_s, clip.post_s), (10.0, 21.4))  # still 20 s after the alarm at 10.2

    def test_requests_name_the_firing_sample_without_evidence_fields(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media()
            f = Feed(d, live=True, media=media)
            self.addCleanup(f.log.close)
            f.step(active=False, t=6.8)
            f.step(active=False)
            f.step(dict(tid=1))  # seq 2 at t=7.2
            snap, clip = media.requests
        for r in (snap, clip):
            self.assertEqual((r.t_s, r.pts, r.seq), (7.2, 648000, 2))
        self.assertEqual(clip.post_s, 20.0)
        self.assertIn('"seq":2', snap.to_json().decode())

    def test_evidence_time_without_pts_or_seq_leaves_them_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media()
            f = Feed(d, live=False, media=media)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1, evidence=(2.4, None, None)), t=3.0)
            snap, clip = media.requests
        for r in (snap, clip):
            self.assertEqual((r.t_s, r.pts, r.seq), (2.4, None, None))
        self.assertEqual(clip.post_s, 20.6)


class ClipLatenessTests(unittest.TestCase):
    def _confirmed(self, jump_to):
        """confirm_s 2: the evidence candidate at t=100.0, then the PTS jumps to ``jump_to`` (a
        timeline reset: the incident clock advances by the wall-time step instead)."""
        with tempfile.TemporaryDirectory() as d:
            media = Media()
            f = Feed(d, live=False, media=media, confirm_s=2.0)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1), t=100.0, wall=1000.0)
            for k in range(1, 5):
                f.step(active=True, wall=1000.0 + 0.2 * k)
            f.step(active=True, t=jump_to, wall=1001.0)  # reset: +0.2 s on the incident clock
            for k in range(1, 6):
                f.step(active=True, wall=1001.0 + 0.2 * k)
            alarms = f.rows("alarm")
            return alarms, media.requests

    def test_lateness_of_a_confirmed_alarm_is_measured_on_the_incident_clock(self):
        for jump_to in (5000.0, 3.0):  # forward and backward PTS jumps
            with self.subTest(jump_to=jump_to):
                alarms, reqs = self._confirmed(jump_to)
                self.assertEqual([(a["cause"], a["t"]) for a in alarms], [("confirmed", round(jump_to + 1.0, 6))])
                snap, clip = reqs
                self.assertEqual((snap.t_s, clip.t_s, snap.seq), (100.0, 100.0, 0))
                self.assertEqual(clip.post_s, 22.0)  # 2 s of incident clock, not the PTS difference

    def test_lateness_without_a_reset_is_the_alarm_time_minus_the_evidence_time(self):
        with tempfile.TemporaryDirectory() as d:
            media = Media()
            f = Feed(d, live=True, media=media, confirm_s=1.0)
            self.addCleanup(f.log.close)
            f.step(dict(tid=1, evidence=(9.6, 864000, 3)), t=10.0)  # lost since 9.6
            for _ in range(5):
                f.step(active=True)  # confirmed at t=11.0
            snap, clip = media.requests
        self.assertEqual((snap.t_s, snap.pts, snap.seq), (9.6, 864000, 3))
        self.assertEqual(clip.post_s, 21.4)


if __name__ == "__main__":
    unittest.main()
