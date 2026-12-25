"""Adversarial tests of the incident and event layer (qsentry.events).

Each class reproduces a defect found in the adversarial review of the branch (the docstring says
which) and pins the corrected behaviour; ``InvariantTests`` runs random RuleOutput streams (fixed
seeds) through the processor and checks what must hold for any input. Unlike the builder's
harness, ``Feed`` passes rule states in unobserved samples too, as ``qsentry.rules`` does."""

import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.config import ConfigError
from qsentry.common.event_types import Candidate, RuleOutput, RuleState, RuleType, Trigger
from qsentry.events import EventLog, EventProcessor, EventsConfig, make_context, parse_events_config
from tests.unit.test_events import FAR_RIGHT, LEFT, ORIGIN_NS, FakeMedia, make_candidate, shifted

OUTSIDE = (100.0, 600.0, 160.0, 750.0)  # below LEFT: outside the zone, far from FAR_RIGHT


def kinds(rows):
    return [(r["kind"], r.get("notify") or r.get("cause") or r.get("reason") or r.get("state")) for r in rows]


class Feed:
    """Samples of one or more channels at 5 fps. ``boxes``/``seen`` are the tracker's view in the
    context (``track_boxes``, ``track_observed``); states are sent with every sample."""

    def __init__(self, tmp, *, live=False, media=None, channels=("cam1",), **cfg):
        self.dir = Path(tmp)
        self.log = EventLog(self.dir, live, flush_interval_s=3600.0)
        self.proc = EventProcessor(list(channels), EventsConfig(**cfg), self.log, media, live=live,
                                   now_ns=lambda: 1_795_700_000_000_000_000)
        self.channels = list(channels)
        self.seq = [0] * len(channels)
        self.t = [0.0] * len(channels)

    def step(self, *cands, active=None, ids=None, armed=True, observed=True, paused=False, idx=0, rule="r1",
             boxes=None, seen=None):
        seq, now = self.seq[idx], self.t[idx]
        cs = tuple(make_candidate(self.channels[idx], idx, seq, now, **c) for c in cands)
        if active is None:
            active = bool(cs)
        if ids is None:
            ids = tuple(i for c in cs for i in c.track_ids) if active else ()
        states = (RuleState(rule, active, armed, len(ids), tuple(ids)),)
        out = RuleOutput(self.channels[idx], idx, seq, now, now, observed, paused, cs, states)
        ctx = {"model_id": "m@1", "model_sha256": "a" * 64, "precision": "f32", "config_sha256": "b" * 64,
               "wall_of": lambda ns: ns + ORIGIN_NS, "track_boxes": boxes, "track_observed": seen}
        self.proc.process(out, ctx)
        self.seq[idx] += 1
        self.t[idx] = round(now + 0.2, 6)

    def run(self, n, **kw):
        for _ in range(n):
            self.step(**kw)

    def events(self, kind=None):
        self.log.flush()
        rows = [json.loads(x) for x in (self.dir / "events.jsonl").read_text().splitlines()]
        return [r for r in rows if kind is None or r["kind"] == kind]

    def candidates(self):
        self.log.flush()
        return [json.loads(x) for x in (self.dir / "candidates.jsonl").read_text().splitlines()]


class AdversarialCase(unittest.TestCase):
    def feed(self, d, **kw) -> Feed:
        f = Feed(d, **kw)
        self.addCleanup(f.log.close)
        return f


class NewPersonTests(AdversarialCase):
    """Defect: rule (c) ('the tracker replaced the subject's id') took a subject whose track the
    tracker still observed elsewhere. Person A walks out of the zone (still tracked), person B
    walks in somewhere else within switch_window_s: B was merged as A's ID switch, so the person
    count was not updated and renotify_new_person never fired (MUST-05 AC2 '트랙·위치가 겹치지 않음')."""

    def _a_leaves_b_enters(self, f, *, a_observed, b_box=FAR_RIGHT):
        f.step(dict(tid=1, box=LEFT), boxes={1: LEFT}, seen={1})  # t=0: A enters -> alarm
        f.run(5, active=True, ids=(1,), boxes={1: LEFT}, seen={1})  # A in the zone until 1.0
        seen_a = {1} if a_observed else set()
        f.run(4, active=False, boxes={1: OUTSIDE}, seen=seen_a)  # 1.2 .. 1.8: A outside the zone
        f.step(dict(tid=2, box=b_box), ids=(2,), boxes={1: OUTSIDE, 2: b_box}, seen=seen_a | {2})  # 2.0: B

    def test_newcomer_is_a_new_person_while_the_old_track_is_observed_elsewhere(self):
        for renotify in (False, True):
            with self.subTest(renotify_new_person=renotify), tempfile.TemporaryDirectory() as d:
                f = self.feed(d, renotify_new_person=renotify)
                self._a_leaves_b_enters(f, a_observed=True)
                ev, ca = f.events(), f.candidates()
                want = [("alarm", "first"), ("update", "new_person")] + ([("alarm", "renotify")] if renotify else [])
                self.assertEqual(kinds(ev), want)
                update = ev[1]
                self.assertEqual((update["count"], update["new_persons"], update["track_ids"], update["t"]),
                                 (2, 1, [1, 2], 2.0))
                self.assertEqual([c["reason"] for c in ca], [None, None if renotify else "merged"])

    def test_id_switch_of_a_track_that_is_no_longer_observed_merges_only_within_reach(self):
        # the same geometry, but the tracker lost id 1 (not observed): B may be A with a new id, but
        # only within walking reach of where A was last OBSERVED (P2D-04 2o: LEFT at 1.0 s, 1 s ago,
        # 225 px for 150 px boxes; never A's predicted box OUTSIDE). FAR_RIGHT is 900 px away: a new
        # person (before P2D-04 the unbounded rule (c) merged it); next to LEFT: an ID switch.
        for b_box, merged in ((FAR_RIGHT, False), (shifted(LEFT, 30.0), True)):
            with self.subTest(merged=merged), tempfile.TemporaryDirectory() as d:
                f = self.feed(d, renotify_new_person=True)
                self._a_leaves_b_enters(f, a_observed=False, b_box=b_box)
                if merged:
                    self.assertEqual(kinds(f.events()), [("alarm", "first")])
                    self.assertEqual([c["reason"] for c in f.candidates()], [None, "merged"])
                else:
                    ev = f.events()
                    self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])
                    self.assertEqual((ev[1]["count"], ev[1]["track_ids"]), (2, [1, 2]))
                    self.assertEqual([c["reason"] for c in f.candidates()], [None, None])

    def test_without_the_tracker_view_rule_c_is_bounded_by_the_candidate_box(self):
        # contexts without track_boxes/track_observed (older integrations, unit harnesses): the
        # subject's last observed box is its candidate's (P2D-04 2o); before, (c) had no range
        for b_box, merged in ((FAR_RIGHT, False), (shifted(LEFT, 100.0), True)):
            with self.subTest(merged=merged), tempfile.TemporaryDirectory() as d:
                f = self.feed(d, renotify_new_person=True)
                f.step(dict(tid=1, box=LEFT))
                f.run(5, active=True, ids=(1,))
                f.run(4, active=False)
                f.step(dict(tid=2, box=b_box), ids=(2,))  # t=2.0: reach 150 x (0.5 + 2.0) = 375 px
                want = [("alarm", "first")] if merged else [("alarm", "first"), ("update", "new_person"),
                                                             ("alarm", "renotify")]
                self.assertEqual(kinds(f.events()), want)

    def test_make_context_lists_the_observed_tracks(self):
        import numpy as np

        from qsentry.common.types import Detections
        from qsentry.track import TrackerConfig
        from qsentry.track.channel import ChannelTracker

        def dets(*boxes):
            return Detections(np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), 0.9, np.float32),
                              np.zeros(len(boxes), np.int16))

        tracker = ChannelTracker(TrackerConfig())
        for k in range(3):  # two people, confirmed
            report = tracker.update(dets(shifted(LEFT, 4.0 * k), shifted(FAR_RIGHT, -4.0 * k)), 0.2 * k, None)
        report = tracker.update(dets(shifted(LEFT, 12.0)), 0.6, None)  # the right one is missed: lost

        class Result:
            model_id, model_sha256, precision, config_sha256 = "m@1", "c" * 64, "f32", "d" * 64
            track = report

        class Clock:
            def wall_ns(self, ns):
                return ns

        states = {o.id: str(getattr(o.state, "value", o.state)) for o in report.tracks}
        self.assertEqual(sorted(states.values()), ["confirmed", "lost"])
        ctx = make_context(Result(), Clock())
        self.assertEqual(ctx["track_observed"](), frozenset(i for i, s in states.items() if s == "confirmed"))
        self.assertEqual(set(ctx["track_boxes"]()), set(states))
        Result.track = None
        ctx = make_context(Result(), Clock())
        self.assertIsNone(ctx["track_observed"])
        self.assertIsNone(ctx["track_boxes"])


class IdBoxPairingTests(AdversarialCase):
    """Defect: track ids and boxes of a candidate were paired by position whenever their numbers
    matched. qsentry.rules lists an ID-free candidate's ids sorted while its boxes follow the
    detection (score) order, so a returning person and a newcomer in one candidate were cross-paired:
    the returning person took the newcomer's id as an alias, the newcomer was not counted and
    later candidates of its track merged into the returning person (MUST-05 AC2)."""

    P, Q = LEFT, FAR_RIGHT  # A (track 5) at P, Q (track 3) a newcomer far away
    IDFREE = dict(tid=None, trigger=Trigger.ID_FREE, subject="zone")

    def _a_returns_with_q(self, f, view):
        p_out = shifted(self.P, 0.0, 60.0)
        f.step(dict(ids=(5,), boxes=(self.P,), **self.IDFREE), ids=(5,), **view({5: self.P}))  # t=0: A alone
        f.run(5, active=True, ids=(5,), **view({5: self.P}))
        f.run(3, active=False, **view({5: p_out}))  # 1.2 .. 1.6: A just outside, the zone is empty
        # 1.8: A comes back together with Q; boxes in detection order, ids sorted (as qsentry.rules emits)
        f.step(dict(ids=(3, 5), boxes=(self.P, self.Q), **self.IDFREE), ids=(3, 5), **view({5: self.P, 3: self.Q}))

    def test_returning_person_and_newcomer_in_one_id_free_candidate(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d, renotify_new_person=True)
            self._a_returns_with_q(f, lambda boxes: {"boxes": boxes, "seen": set(boxes)})
            ev = f.events()
            self.assertEqual(kinds(ev), [("alarm", "first"), ("update", "new_person"), ("alarm", "renotify")])
            self.assertEqual((ev[1]["count"], ev[1]["track_ids"]), (2, [3, 5]))
            f.step(dict(tid=3, box=self.Q), ids=(3, 5), boxes={5: self.P, 3: self.Q}, seen={3, 5})  # Q's track fires
            self.assertEqual(len(f.events("update")), 1)  # Q is known by its id now: no second new person

    def test_without_the_tracker_view_unpaired_ids_are_not_given_to_one_person(self):
        # no way to pair the ids: the newcomer is not counted from this candidate, but its id must not
        # become an alias of A, so the newcomer's own track candidate counts it
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            self._a_returns_with_q(f, lambda boxes: {})
            self.assertEqual(f.events("update"), [])
            f.step(dict(tid=3, box=self.Q), ids=(3, 5))  # 2.0: Q's track enters
            update = f.events("update")
            self.assertEqual([(u["cause"], u["count"], u["track_ids"]) for u in update], [("new_person", 2, [3, 5])])


class ScheduleTests(AdversarialCase):
    """Defect: ``RuleState.armed`` was read only from observed samples. The rule engine reports it
    in every sample; a schedule that ended during a camera outage did not end the incident, and a
    person seen after the schedule re-armed was merged into the old incident without an alarm."""

    def test_schedule_end_during_an_outage_ends_the_incident(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            f.step(dict(tid=1))  # t=0 alarm
            f.run(9, observed=False, active=True, ids=(1,))  # 0.2 .. 1.8: no picture, armed
            f.run(290, observed=False, armed=False)  # 2.0 .. 59.8: no picture, schedule off from 2.0
            f.run(100, observed=False)  # 60.0 .. 79.8: armed again, still no picture
            f.step(dict(tid=1))  # 80.0: a person in the zone
            ev, ca = f.events(), f.candidates()
        self.assertEqual([(e["kind"], e.get("notify") or e.get("reason"), e["t"]) for e in ev],
                         [("alarm", "first", 0.0), ("end", "schedule", 2.0), ("alarm", "first", 80.0)])
        self.assertNotEqual(ev[0]["event_id"], ev[2]["event_id"])
        self.assertEqual([c["reason"] for c in ca], [None, None])

    def test_unobserved_samples_never_release_even_when_their_states_say_inactive(self):
        # reading states of unobserved samples (for armed) must not read their 'active'
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            f.step(dict(tid=1))
            f.run(200, observed=False, active=False)  # 40 s without observation, states inactive
            self.assertEqual(f.events("end"), [])
            f.run(25, active=False)  # observed inactive 40.2 .. 45.0: span 4.8 s
            self.assertEqual(f.events("end"), [])
            f.step(active=False)  # 45.2: span 5.0 s
            self.assertEqual([(e["reason"], e["t"]) for e in f.events("end")], [("released", 45.2)])

    def test_pause_in_an_unobserved_sample_ends_the_incident(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            f.step(dict(tid=1))
            f.step(observed=False, paused=True)
            self.assertEqual(kinds(f.events()), [("alarm", "first"), ("end", "paused")])


class UpdateRecordTests(AdversarialCase):
    """Defect: an update line was written before the candidate that caused it was counted, so its
    ``dup_count`` lagged one behind (a consumer applying updates to the event row was off by one
    until the end line)."""

    def test_update_lines_count_the_candidate_they_report(self):
        with tempfile.TemporaryDirectory() as d:
            f = self.feed(d)
            f.step(dict(tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
            f.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})  # merged
            f.run(30, active=False)  # released at 5.4
            f.run(20, active=False)
            f.step(dict(tid=1, box=LEFT))  # 10.4: reopens in the cooldown (merged as 'cooldown')
            f.run(30, active=False)
            ev = f.events()
        self.assertEqual([(e["kind"], e.get("notify") or e.get("cause") or e.get("reason"), e["dup_count"])
                          for e in ev],
                         [("alarm", "first", 0), ("update", "new_person", 1), ("end", "released", 1),
                          ("update", "reopened", 2), ("end", "released", 2)])

    def test_renotified_candidate_is_not_a_duplicate_but_a_capped_one_is(self):
        for cap, want_dup, want_reason in ((0, 0, None), (1, 1, "rate_cap")):
            with self.subTest(max_alarms_per_hour=cap), tempfile.TemporaryDirectory() as d:
                f = self.feed(d, renotify_new_person=True, max_alarms_per_hour=cap)
                f.step(dict(tid=1, box=LEFT), boxes={1: LEFT}, seen={1})
                f.step(dict(tid=2, box=FAR_RIGHT), ids=(1, 2), boxes={1: LEFT, 2: FAR_RIGHT}, seen={1, 2})
                update = f.events("update")[0]
                self.assertEqual(update["dup_count"], want_dup)
                self.assertEqual(f.candidates()[1]["reason"], want_reason)
                f.run(30, active=False)
                self.assertEqual(f.events("end")[0]["dup_count"], want_dup)


class MediaDeterminismTests(AdversarialCase):
    """Defect: in video-clock mode the processor forgot the oldest outstanding media requests
    beyond 4096. Which ones it forgot depended on when results arrived, and a forgotten request
    sorted at the end of its channel's media lines (and stop() no longer waited for it), so
    events.jsonl differed between two runs over the same input (MUST-13 AC2)."""

    def _run(self, d, delay):
        media = FakeMedia(delay=delay)
        f = Feed(d, media=media, merge_window_s=0.0, release_s=0.0, max_alarms_per_hour=0)
        for _ in range(4):  # four incidents: 8 requests, 12 media lines
            f.step(dict(tid=1))
            f.step(active=False)
        f.proc.stop(media_timeout_s=5.0)
        f.log.close()
        return (Path(d) / "events.jsonl").read_bytes(), f.proc.stats_all()

    def test_media_lines_do_not_depend_on_when_results_arrive(self):
        with mock.patch("qsentry.events.processor._MAX_OUTSTANDING", 3), \
                tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            ev_a, stats_a = self._run(a, 0)
            ev_b, stats_b = self._run(b, 30)  # results arrive 30 polls late: 8 requests outstanding
        self.assertEqual(ev_a, ev_b)
        rows = [json.loads(x) for x in ev_a.splitlines()]
        media = [(r["event_id"], r["media"], r["state"]) for r in rows if r["kind"] == "media"]
        self.assertEqual(len(media), 12)
        alarms = [r["event_id"] for r in rows if r["kind"] == "alarm"]
        self.assertEqual([m[0] for m in media[::3]], alarms)  # in incident order: snapshot, clip, clip
        for s in (stats_a, stats_b):
            self.assertEqual((s["media_forgotten"], s["media_outstanding"], s["media_unresolved"]), (0, 0, 0))


class EventLogTests(unittest.TestCase):
    """Defect: the guard against a line cut off mid-write lived only in memory. In live mode the
    files are appended to across restarts; when the previous process stopped inside a line (disk
    full, kill), the first line of the new run was glued to the broken one and lost to readers."""

    def test_append_after_a_line_cut_off_by_an_earlier_run(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "events.jsonl").write_bytes(b'{"kind":"alarm","n":1}\n{"kind":"upd')
            (Path(d) / "candidates.jsonl").write_bytes(b'{"ch":"c","seq":1}')
            log = EventLog(d, live=True)
            log.event({"kind": "alarm", "n": 2})
            log.candidate({"ch": "c", "seq": 2})
            log.close()
            events = (Path(d) / "events.jsonl").read_text().split("\n")
            cands = (Path(d) / "candidates.jsonl").read_text().split("\n")
        self.assertEqual(events, ['{"kind":"alarm","n":1}', '{"kind":"upd', '{"kind":"alarm","n":2}', ""])
        self.assertEqual([json.loads(x)["seq"] for x in cands if x], [1, 2])
        self.assertEqual((log.events.lines, log.candidates.lines, log.lines_lost), (1, 1, 0))

    def test_append_to_intact_files_adds_no_blank_line(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "events.jsonl").write_bytes(b'{"kind":"end"}\n')
            log = EventLog(d, live=True)
            log.event({"kind": "alarm"})
            log.close()
            text = (Path(d) / "events.jsonl").read_text()
            log = EventLog(d, live=False)  # video-clock mode starts a fresh file
            log.event({"kind": "alarm"})
            log.close()
            fresh = (Path(d) / "events.jsonl").read_text()
        self.assertEqual(text, '{"kind":"end"}\n{"kind":"alarm"}\n')
        self.assertEqual(fresh, '{"kind":"alarm"}\n')


class ConfigTests(unittest.TestCase):
    """Defect: a huge integer in a float key (YAML has arbitrary-size integers) raised
    OverflowError from the strict parser instead of ConfigError."""

    def test_huge_integers_are_config_errors(self):
        for raw in ({"release_s": 10**400}, {"clip_post_s": -10**400}, {"merge_window_s": 10**5000},
                    {"max_alarms_per_hour": 10**400}):
            with self.subTest(key=next(iter(raw))), self.assertRaises(ConfigError):
                parse_events_config(raw)
        with self.assertRaises(ConfigError):
            EventsConfig().override({"release_s": 10**400})


class _Flaky:
    """A media service that refuses every third request and answers the others after a delay."""

    def __init__(self, delay):
        self.inner = FakeMedia(delay=delay)
        self.n = 0

    def request(self, req):
        self.n += 1
        if self.n % 3 == 0:
            return False
        return self.inner.request(req)

    def poll_results(self):
        return self.inner.poll_results()

    def close(self):
        pass


def _random_stream(seed, n=700, channels=("c0", "c1")):
    """Random samples of two channels: PTS steps, jumps and steps back; unobserved, paused and
    disarmed samples; candidates with random ids, boxes and triggers for two rules."""
    rng = random.Random(seed)
    t = [0.0] * len(channels)
    seq = [0] * len(channels)
    outs = []
    for _ in range(n):
        idx = rng.randrange(len(channels))
        r = rng.random()
        t[idx] = round(max(0.0, t[idx] - rng.uniform(0, 30)) if r < 0.02 else
                       t[idx] + rng.uniform(5, 100) if r < 0.04 else t[idx] + 0.2, 6)
        observed = rng.random() > 0.15
        paused = rng.random() < 0.01
        states, cands = [], []
        for rule, zone in (("ra", "za"), ("rb", "zb")):
            ids = tuple(sorted(rng.sample(range(1, 12), rng.randrange(0, 4))))
            states.append(RuleState(rule, rng.random() < 0.5, rng.random() > 0.03, len(ids), ids))
            if observed and rng.random() < 0.15:
                boxes = []
                for _ in range(rng.randrange(0, 4)):
                    x, y = rng.uniform(0, 1200), rng.uniform(0, 600)
                    boxes.append((x, y, x + rng.uniform(1, 120), y + rng.uniform(1, 200)))
                tids = tuple(rng.sample(range(1, 15), rng.randrange(0, 3)))
                cands.append(Candidate(channels[idx], idx, seq[idx], int(t[idx] * 90000), t[idx], rule,
                                       RuleType.INTRUSION, zone, rng.choice(list(Trigger)), f"s{rng.randrange(5)}",
                                       t[idx] - rng.uniform(0, 3), 3, "0" * 16, tids, tuple(boxes),
                                       tuple(0 for _ in boxes), len(boxes), None, None, int(t[idx] * 1e9), "recv"))
        outs.append(RuleOutput(channels[idx], idx, seq[idx], t[idx], t[idx] + 1000.0, observed, paused,
                               tuple(cands), tuple(states)))
        seq[idx] += 1
    return outs


class InvariantTests(unittest.TestCase):
    """Random streams (fixed seeds): no internal error, one candidate line per candidate, a
    coherent life cycle per event_id, unique ids, and byte-identical files in video-clock mode
    whatever the timing of media results."""

    # confirm_s with renotify (P2R-64): 'nothing before the first alarm' also for pending incidents
    # that meet new people and periodic timers (the hour-long silent case is in test_events_p2pin_renotify)
    CONFIGS = (dict(), dict(confirm_s=1.0), dict(renotify_s=2.0, renotify_new_person=True, max_alarms_per_hour=5),
               dict(merge_window_s=0.0, release_s=0.0), dict(release_s=1.0, merge_window_s=5.0, max_alarms_per_hour=2),
               dict(confirm_s=1.0, renotify_s=2.0, renotify_new_person=True, max_alarms_per_hour=3))

    def _run(self, outs, d, delay, cfg):
        log = EventLog(d, False, flush_interval_s=3600.0)
        proc = EventProcessor(["c0", "c1"], EventsConfig(**cfg), log, _Flaky(delay), live=False)
        ctx = {"wall_of": lambda ns: ns + ORIGIN_NS, "model_id": "m@1", "model_sha256": "a" * 64,
               "precision": "f32", "config_sha256": "b" * 64}
        for o in outs:
            proc.process(o, ctx)
        proc.stop(media_timeout_s=5.0)
        log.close()
        return proc, (Path(d) / "events.jsonl").read_bytes(), (Path(d) / "candidates.jsonl").read_bytes()

    def _check(self, proc, ev_bytes, ca_bytes, outs):
        self.assertEqual((proc.errors, proc.media_errors, proc.media_unresolved), (0, 0, 0))
        ev = [json.loads(x) for x in ev_bytes.splitlines()]
        ca = [json.loads(x) for x in ca_bytes.splitlines()]
        self.assertEqual(len(ca), sum(len(o.candidates) for o in outs))
        self.assertEqual(len({c["candidate_id"] for c in ca}), len(ca))
        for c in ca:
            self.assertEqual(c["suppressed"], c["reason"] is not None)
            self.assertEqual(c["event_id"] is None, c["reason"] in ("schedule", "paused"), c)
        first, last_dup, ended = {}, {}, set()
        for e in ev:
            eid = e.get("event_id")
            if e["kind"] == "alarm" and e["notify"] == "first":
                self.assertNotIn(eid, first)
                first[eid] = e
            elif e["kind"] in ("alarm", "update", "end"):
                self.assertIn(eid, first, e)  # nothing before the first alarm, nothing for silent incidents
            if e["kind"] in ("alarm", "update", "end"):
                self.assertGreaterEqual(e["dup_count"], last_dup.get(eid, 0), e)
                last_dup[eid] = e["dup_count"]
            if e["kind"] == "end":
                ended.add(eid)
            elif e["kind"] == "update" and e["cause"] == "reopened":
                self.assertIn(eid, ended, e)  # only an ended incident reopens
                ended.discard(eid)
        stats = proc.stats_all()
        self.assertEqual(stats["totals"]["candidates"], len(ca))
        self.assertEqual(stats["totals"]["alarms"], sum(e["kind"] == "alarm" for e in ev))
        self.assertEqual(sum(sum(s["suppressed"].values()) for s in stats["channels"].values()),
                         sum(c["suppressed"] for c in ca))

    def test_random_streams(self):
        for seed in range(6):
            outs = _random_stream(seed)
            for cfg in self.CONFIGS:
                with self.subTest(seed=seed, cfg=cfg), tempfile.TemporaryDirectory() as a, \
                        tempfile.TemporaryDirectory() as b:
                    pa, ev_a, ca_a = self._run(outs, a, 0, cfg)
                    pb, ev_b, ca_b = self._run(outs, b, 4, cfg)
                    self._check(pa, ev_a, ca_a, outs)
                    self.assertEqual(ev_a, ev_b)
                    self.assertEqual(ca_a, ca_b)


if __name__ == "__main__":
    unittest.main()
