"""Evidence time and capture time of alarm and candidate lines, fix round P2.

P2R-45 (C042): a candidate fired while its subject is unobserved (a lost track, an occupancy timer
at a sample without a hit) carries the boxes of an older sample, the evidence sample
(``Candidate.evidence_t_s``/``evidence_pts``/``evidence_seq``). The alarm line wrote the firing
sample as ``evidence_t``/``evidence_seq``; now it writes the evidence sample, and such a candidate's
candidates.jsonl line carries ``evidence_t`` (absent when the boxes were seen at ``t``).

P2R-46 (C072): an alarm raised by a sample without a candidate (confirmed, periodic) extrapolated
``frame_capture_at`` from the incident's last candidate plus the PTS difference, so receive jitter
or the RTSP start-up burst of that candidate (and camera clock drift) moved it, live even after the
frame's own receive time. Now it is the sample's own capture time (``RuleOutput.t_capture_ns``) and
``capture_clock`` its source; a RuleOutput without them keeps the extrapolation."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import RuleOutput, RuleState, RuleType, Trigger
from qsentry.events import EventLog, EventProcessor, EventsConfig
from qsentry.events.records import iso_ms
from tests.unit.test_events import LEFT, ORIGIN_NS, FakeMedia, make_candidate

S = 1_000_000_000


class Feed:
    """Samples of channel cam1 at 5 fps (rule r1); ``capture`` gives the sample's own capture time in
    seconds (``RuleOutput.t_capture_ns``), None leaves it unset as an older producer would."""

    def __init__(self, tmp, *, live=False, media=None, **cfg):
        self.dir = Path(tmp)
        self.log = EventLog(self.dir, live, flush_interval_s=3600.0)
        self.media = media
        self.proc = EventProcessor(["cam1"], EventsConfig(**cfg), self.log, media, live=live,
                                   now_ns=lambda: 1_795_700_000_000_000_000)
        self.seq, self.t = 0, 0.0

    def step(self, *cands, active=None, ids=None, capture=None, source="pts"):
        if active is None:
            active = bool(cands)
        if ids is None:
            ids = tuple(i for c in cands for i in c.track_ids) if active else ()
        capture_ns = None if capture is None else int(round(capture * S))
        out = RuleOutput("cam1", 0, self.seq, self.t, self.t, True, False, tuple(cands),
                         (RuleState("r1", active, True, len(ids), tuple(ids)),), capture_ns,
                         None if capture is None else source)
        self.proc.process(out, {"wall_of": lambda ns: ns + ORIGIN_NS})
        self.seq += 1
        self.t = round(self.t + 0.2, 6)

    def cand(self, recv_late=0.0, **kw):
        """A candidate of the current sample; its capture time is the PTS time plus ``recv_late``."""
        c = make_candidate("cam1", 0, self.seq, self.t, **kw)
        return dataclasses.replace(c, t_capture_ns=int(round((self.t + recv_late) * S)))

    def events(self, kind=None):
        self.log.flush()
        rows = [json.loads(x) for x in (self.dir / "events.jsonl").read_text().splitlines()]
        return [r for r in rows if kind is None or r["kind"] == kind]

    def candidates(self):
        self.log.flush()
        return [json.loads(x) for x in (self.dir / "candidates.jsonl").read_text().splitlines()]


def at(seconds: float) -> str:
    return iso_ms(int(round(seconds * S)) + ORIGIN_NS)


class Case(unittest.TestCase):
    def feed(self, d, **kw) -> Feed:
        f = Feed(d, **kw)
        self.addCleanup(f.log.close)
        return f


class EvidenceSampleTests(Case):
    """P2R-45: a loiterer whose track is lost fires at 10.2 s with its box last observed at 8.8 s."""

    def lost_loiterer(self, f):
        while f.t < 10.2 - 1e-9:
            f.step()
        c = f.cand(tid=1, box=LEFT, rule_type=RuleType.LOITERING, dwell=10.0, onset=0.2)
        return dataclasses.replace(c, evidence_t_s=8.8, evidence_pts=792000, evidence_seq=44)

    def test_alarm_and_candidate_lines_carry_the_evidence_sample(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            c = self.lost_loiterer(f)
            f.step(c)
            alarm, = f.events("alarm")
            line, = f.candidates()
        self.assertEqual((alarm["t"], alarm["seq"]), (10.2, 51))
        self.assertEqual((alarm["evidence_t"], alarm["evidence_seq"], alarm["boxes"]), (8.8, 44, [list(LEFT)]))
        self.assertEqual((line["t"], line["seq"], line["evidence_t"]), (10.2, 51, 8.8))

    def test_a_candidate_seen_in_its_firing_sample_has_no_evidence_t_key(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            f.step(f.cand(tid=1, box=LEFT))
            alarm, = f.events("alarm")
            line, = f.candidates()
        self.assertNotIn("evidence_t", line)
        self.assertEqual((alarm["evidence_t"], alarm["evidence_seq"]), (0.0, 0))

    def test_confirmed_alarm_from_an_evidence_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d, confirm_s=1.0)
            c = self.lost_loiterer(f)
            f.step(c)  # 10.2: pending
            for _ in range(5):
                f.step(active=True, ids=(1,))  # 11.2: confirmed
            alarm, = f.events("alarm")
        self.assertEqual((alarm["cause"], alarm["t"], alarm["evidence_t"], alarm["evidence_seq"]),
                         ("confirmed", 11.2, 8.8, 44))

    def test_occupancy_candidate_with_the_last_hit_as_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            for _ in range(15):
                f.step()
            c = f.cand(tid=None, box=LEFT, trigger=Trigger.OCCUPANCY, subject="occupancy",
                       rule_type=RuleType.LOITERING)
            c = dataclasses.replace(c, evidence_t_s=2.4, evidence_pts=216000, evidence_seq=12)
            f.step(c)  # 3.0, a sample without a hit
            alarm, = f.events("alarm")
            line, = f.candidates()
        self.assertEqual((alarm["t"], alarm["evidence_t"], alarm["evidence_seq"], line["evidence_t"]),
                         (3.0, 2.4, 12, 2.4))


class CaptureTimeTests(Case):
    """P2R-46: frame_capture_at of alarms raised without a candidate is their own sample's."""

    def test_confirmed_alarm_takes_its_own_samples_capture_time(self):
        for live in (True, False):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                f = self.feed(d, live=live, confirm_s=1.0)
                f.step(f.cand(recv_late=0.9, tid=1, box=LEFT), capture=0.9, source="recv")  # start-up burst
                for _ in range(5):
                    f.step(active=True, ids=(1,), capture=f.t + 0.05)  # real time from here on
                alarm, = f.events("alarm")
                cand, = f.candidates()
                self.assertEqual((alarm["cause"], alarm["t"]), ("confirmed", 1.0))
                self.assertEqual((alarm["frame_capture_at"], alarm["capture_clock"]), (at(1.05), "pts"))
                self.assertEqual((cand["frame_capture_at"], cand["capture_clock"]), (at(0.9), "recv"))

    def test_periodic_alarms_take_their_own_samples_capture_time(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d, renotify_s=2.0, live=True)
            f.step(f.cand(recv_late=0.5, tid=1, box=LEFT), capture=0.5)
            for _ in range(20):
                f.step(active=True, ids=(1,), capture=f.t * 1.001)  # a camera clock 0.1 % fast
            alarms = f.events("alarm")
        self.assertEqual([(a["cause"], a["t"]) for a in alarms],
                         [("candidate", 0.0), ("periodic", 2.0), ("periodic", 4.0)])
        self.assertEqual([a["frame_capture_at"] for a in alarms], [at(0.5), at(2.002), at(4.004)])

    def test_without_the_samples_capture_time_it_is_extrapolated_from_the_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d, confirm_s=1.0)
            f.step(f.cand(recv_late=0.9, tid=1, box=LEFT))
            for _ in range(5):
                f.step(active=True, ids=(1,))  # RuleOutput.t_capture_ns None (an older producer)
            alarm, = f.events("alarm")
        self.assertEqual((alarm["frame_capture_at"], alarm["capture_clock"]), (at(1.9), "recv"))

    def test_an_alarm_raised_by_a_candidate_keeps_the_candidates_capture_time(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            f.step(f.cand(recv_late=0.3, tid=1, box=LEFT), capture=7.0)
            alarm, = f.events("alarm")
        self.assertEqual((alarm["frame_capture_at"], alarm["capture_clock"]), (at(0.3), "recv"))

    def test_media_folder_of_a_confirmed_alarm_follows_its_capture_time(self):
        # the date folder comes from frame_capture_at: a confirmation just after midnight UTC
        with tempfile.TemporaryDirectory() as d:
            media = FakeMedia()
            f = self.feed(d, media=media, confirm_s=1.0)
            f.step(f.cand(recv_late=-2.0, tid=1, box=LEFT), capture=-2.0)  # 2026-11-25T23:59:58Z
            for _ in range(5):
                f.step(active=True, ids=(1,), capture=f.t)
            alarm, = f.events("alarm")
        self.assertEqual(alarm["frame_capture_at"], "2026-11-26T00:00:01.000Z")
        self.assertEqual(media.requests[0].rel_path.split("/")[1], "20261126")


if __name__ == "__main__":
    unittest.main()
