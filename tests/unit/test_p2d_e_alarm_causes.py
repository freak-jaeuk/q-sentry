"""Decision P2D-02 (A2 + join rule): KPI-04 restated and checkable.

Alarms raised by a sample (confirmed, periodic, the re-notification for people of the rule state)
keep ``candidate_id`` null. Confirmed and periodic alarm lines name their evidence candidate in
``evidence_candidate_id`` (the incident's last candidate), placed right after ``candidate_id``; no
other alarm line has that key. status.json counts every emitted alarm by its cause
(``alarms_by_cause``, the keys of ``ALARM_CAUSES`` in that order) and ``alarms_from_candidates``, so
that ``candidates == alarms_from_candidates + sum(suppressed)`` holds in every configuration, and on
the files: candidate lines == alarm lines with a non-null ``candidate_id`` + suppressed candidate
lines."""

import json
import random
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import ALARM_CAUSES
from qsentry.events import EventLog, EventProcessor, EventsConfig
from tests.unit.test_events import FAR_RIGHT, LEFT, ORIGIN_NS, Harness, shifted
from tests.unit.test_events_adversarial import _Flaky, _random_stream
from tests.unit.test_events_p2fix_a_newcomers import IDFREE, Feeder

ZERO = {k: 0 for k in ALARM_CAUSES}


def causes(**counts):
    out = dict(ZERO)
    out.update(counts)
    return out


class IdentityMixin:
    def assert_identity(self, stats_all, ev, ca):
        """The KPI-04 identity on status.json (per channel) and on the files."""
        for ch, s in stats_all["channels"].items():
            self.assertEqual(list(s["alarms_by_cause"]), list(ALARM_CAUSES), ch)
            self.assertEqual(sum(s["alarms_by_cause"].values()), s["alarms"], ch)
            by = s["alarms_by_cause"]
            self.assertEqual(s["alarms_from_candidates"], by["candidate"] + by["new_person_candidate"], ch)
            self.assertEqual(s["candidates"], s["alarms_from_candidates"] + sum(s["suppressed"].values()), ch)
        alarms = [e for e in ev if e["kind"] == "alarm"]
        with_cid = [a for a in alarms if a["candidate_id"] is not None]
        self.assertEqual(len(ca), len(with_cid) + sum(1 for c in ca if c["suppressed"]))
        # every non-null candidate_id names an unsuppressed candidate line, one alarm each
        unsuppressed = {c["candidate_id"] for c in ca if not c["suppressed"]}
        self.assertEqual(sorted(a["candidate_id"] for a in with_cid), sorted(unsuppressed))
        totals = stats_all["totals"]
        self.assertEqual(totals["alarms_from_candidates"],
                         sum(s["alarms_from_candidates"] for s in stats_all["channels"].values()))
        self.assertNotIn("alarms_by_cause", totals)  # the totals block sums ints only


class Case(IdentityMixin, unittest.TestCase):
    def harness(self, d, **kw) -> Harness:
        h = Harness(d, **kw)
        self.addCleanup(h.log.close)
        return h

    def feeder(self, d, **kw) -> Feeder:
        f = Feeder(d, **kw)
        self.addCleanup(f.log.close)
        return f


class ConfirmedAlarmTests(Case):
    def test_confirmed_alarm_names_its_evidence_candidate_and_the_identity_holds(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, confirm_s=1.0)
            h.step(dict(tid=1))  # pending
            h.run(3, active=True, ids=(1,))
            h.step(dict(tid=1, box=shifted(LEFT, 4.0)))  # t=0.8: merged while pending
            h.step(active=True, ids=(1,))  # t=1.0: confirmed
            ev, ca = h.events(), h.candidates()
            s = h.proc.stats(0)
            stats_all = h.proc.stats_all()
        alarm = ev[0]
        self.assertEqual((alarm["cause"], alarm["notify"]), ("confirmed", "first"))
        self.assertIsNone(alarm["candidate_id"])  # raised by the sample
        self.assertEqual(alarm["evidence_candidate_id"], ca[1]["candidate_id"])  # the last candidate (0.8 s)
        keys = list(alarm)
        self.assertEqual(keys.index("evidence_candidate_id"), keys.index("candidate_id") + 1)
        # join rule: the 'pending' candidates of the event were handed over to its confirmed alarm
        self.assertEqual([(c["reason"], c["event_id"]) for c in ca], [("pending", alarm["event_id"])] * 2)
        self.assertEqual(s["alarms_by_cause"], causes(confirmed=1))
        self.assertEqual(list(s["alarms_by_cause"]), list(ALARM_CAUSES))
        self.assertEqual((s["alarms_from_candidates"], s["candidates"], s["suppressed"]), (0, 2, {"pending": 2}))
        self.assert_identity(stats_all, ev, ca)


class PeriodicAlarmTests(Case):
    def test_periodic_alarms_name_the_last_candidate_and_the_identity_holds(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, renotify_s=10.0, release_s=30.0)
            h.step(dict(tid=1))  # t=0: first alarm
            h.run(19, active=True, ids=(1,))
            h.step(dict(tid=1, box=shifted(LEFT, 10.0)))  # t=4.0: merged
            h.run(80, active=True, ids=(1,))  # periodic at 10.0 and 20.0
            ev, ca = h.events(), h.candidates()
            s = h.proc.stats(0)
            stats_all = h.proc.stats_all()
        alarms = [e for e in ev if e["kind"] == "alarm"]
        self.assertEqual([(a["cause"], a["t"]) for a in alarms], [("candidate", 0.0), ("periodic", 10.0),
                                                                  ("periodic", 20.0)])
        self.assertNotIn("evidence_candidate_id", alarms[0])  # a candidate-raised alarm names its candidate only
        self.assertEqual(alarms[0]["candidate_id"], ca[0]["candidate_id"])
        for a in alarms[1:]:
            self.assertIsNone(a["candidate_id"])
            self.assertEqual(a["evidence_candidate_id"], ca[1]["candidate_id"])
            self.assertEqual(a["evidence_t"], 4.0)
            keys = list(a)
            self.assertEqual(keys.index("evidence_candidate_id"), keys.index("candidate_id") + 1)
        self.assertEqual(s["alarms_by_cause"], causes(candidate=1, periodic=2))
        self.assertEqual((s["alarms_from_candidates"], s["candidates"], s["suppressed"]), (1, 2, {"merged": 1}))
        self.assert_identity(stats_all, ev, ca)


class NewPersonAlarmTests(Case):
    def test_rule_state_renotify_counts_as_new_person_state_without_an_evidence_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feeder(d, renotify_new_person=True)
            f.step(dict(IDFREE, tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
            f.run(4, active=True, ids=(1,), boxes={1: LEFT}, seen={1})
            f.step(active=True, ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})  # B via the rule state
            ev, ca = f.events(), f.candidates()
            s = f.proc.stats(0)
            stats_all = f.proc.stats_all()
        re = [e for e in ev if e["kind"] == "alarm"][1]
        self.assertEqual((re["notify"], re["cause"], re["candidate_id"]), ("renotify", "new_person", None))
        self.assertNotIn("evidence_candidate_id", re)
        self.assertEqual(s["alarms_by_cause"], causes(candidate=1, new_person_state=1))
        self.assertEqual((s["alarms_from_candidates"], s["candidates"], s["alarms"]), (1, 1, 2))
        self.assert_identity(stats_all, ev, ca)

    def test_candidate_raised_alarms_carry_no_evidence_candidate_id(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, renotify_new_person=True)
            h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})
            h.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True, track_boxes={1: LEFT, 2: FAR_RIGHT})
            ev, ca = h.events(), h.candidates()
            s = h.proc.stats(0)
            stats_all = h.proc.stats_all()
        alarms = [e for e in ev if e["kind"] == "alarm"]
        self.assertEqual([(a["notify"], a["cause"]) for a in alarms], [("first", "candidate"),
                                                                       ("renotify", "new_person")])
        for a, c in zip(alarms, ca):
            self.assertEqual(a["candidate_id"], c["candidate_id"])
            self.assertNotIn("evidence_candidate_id", a)
        self.assertEqual(s["alarms_by_cause"], causes(candidate=1, new_person_candidate=1))
        self.assertEqual(s["alarms_from_candidates"], 2)
        self.assert_identity(stats_all, ev, ca)

    def test_capped_alarms_count_no_cause_and_the_identity_holds(self):
        with tempfile.TemporaryDirectory() as d:
            h = self.harness(d, renotify_new_person=True, max_alarms_per_hour=1)
            h.step(dict(tid=1, box=LEFT), track_boxes={1: LEFT})
            h.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), active=True, track_boxes={1: LEFT, 2: FAR_RIGHT})
            ev, ca = h.events(), h.candidates()
            s = h.proc.stats(0)
            stats_all = h.proc.stats_all()
        self.assertEqual(s["alarms_by_cause"], causes(candidate=1))
        self.assertEqual((s["rate_capped"], s["suppressed"]), (1, {"rate_cap": 1}))
        self.assert_identity(stats_all, ev, ca)


class RandomIdentityTests(IdentityMixin, unittest.TestCase):
    """Random streams of two channels (fixed seeds) with the tracker's view in the context, so
    that rule-state newcomers happen too: the KPI-04 identity holds in every configuration."""

    CONFIGS = (dict(), dict(confirm_s=1.0), dict(renotify_s=2.0), dict(renotify_new_person=True),
               dict(confirm_s=1.0, renotify_s=2.0, renotify_new_person=True, max_alarms_per_hour=3),
               dict(renotify_s=1.0, renotify_new_person=True, max_alarms_per_hour=5, release_s=1.0,
                    merge_window_s=5.0))

    @staticmethod
    def _contexts(outs, seed):
        rng = random.Random(1000 + seed)
        ctxs = []
        for o in outs:
            ids = sorted({i for s in o.states for i in s.track_ids} | {i for c in o.candidates for i in c.track_ids})
            boxes = {}
            for i in ids:
                x, y = rng.uniform(0, 1200), rng.uniform(0, 600)
                boxes[i] = (x, y, x + 60.0, y + 150.0)
            seen = frozenset(i for i in ids if rng.random() < 0.8)
            ctxs.append({"wall_of": lambda ns: ns + ORIGIN_NS, "model_id": "m@1", "model_sha256": "a" * 64,
                         "precision": "f32", "config_sha256": "b" * 64, "track_boxes": boxes,
                         "track_observed": seen})
        return ctxs

    def test_identity_on_random_streams(self):
        for seed in range(3):
            outs = _random_stream(seed)
            ctxs = self._contexts(outs, seed)
            for cfg in self.CONFIGS:
                with self.subTest(seed=seed, cfg=cfg), tempfile.TemporaryDirectory() as d:
                    log = EventLog(d, False, flush_interval_s=3600.0)
                    proc = EventProcessor(["c0", "c1"], EventsConfig(**cfg), log, _Flaky(2), live=False)
                    for o, ctx in zip(outs, ctxs):
                        proc.process(o, ctx)
                    proc.stop(media_timeout_s=5.0)
                    log.close()
                    ev = [json.loads(x) for x in (Path(d) / "events.jsonl").read_text().splitlines()]
                    ca = [json.loads(x) for x in (Path(d) / "candidates.jsonl").read_text().splitlines()]
                    stats_all = proc.stats_all()
                    self.assertEqual((proc.errors, proc.media_errors), (0, 0))
                    self.assert_identity(stats_all, ev, ca)
                    for a in (e for e in ev if e["kind"] == "alarm"):
                        if a["cause"] in ("confirmed", "periodic"):
                            self.assertIsInstance(a["evidence_candidate_id"], str)
                            self.assertIsNone(a["candidate_id"])
                        else:
                            self.assertNotIn("evidence_candidate_id", a)
                    by = {}
                    for s in stats_all["channels"].values():
                        for k, v in s["alarms_by_cause"].items():
                            by[k] = by.get(k, 0) + v
                    lines = {k: 0 for k in ALARM_CAUSES}
                    for a in (e for e in ev if e["kind"] == "alarm"):
                        key = a["cause"] if a["cause"] != "new_person" else (
                            "new_person_candidate" if a["candidate_id"] is not None else "new_person_state")
                        lines[key] += 1
                    self.assertEqual(by, lines)


if __name__ == "__main__":
    unittest.main()
