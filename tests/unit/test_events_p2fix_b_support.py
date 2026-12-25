"""Shared helpers of the P2 fix-round tests of the incident layer's media path (lane E1b): a
scriptable media service, an event log that records how it is called, and a feeder of synthetic
samples. This module has no tests."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.common.event_types import (Candidate, MediaKind, MediaResult, MediaState, RuleOutput, RuleState,
                                        RuleType, Trigger)
from qsentry.events import EventLog, EventProcessor, EventsConfig

ORIGIN_NS = 1_795_651_200_000_000_000  # 2026-11-26T00:00:00Z: wall time of PTS 0 here
LIVE_NOW_NS = 1_795_700_000_123_456_789
LEFT = (100.0, 300.0, 160.0, 450.0)
FINAL = ("complete", "truncated", "failed", "skipped")
STOP_ERROR = "no final result from the media service at stop"


def cand(ch, idx, seq, t, *, tid=1, box=LEFT, rule="r1", zone="z1", evidence=None):
    """A track candidate; ``evidence`` = (t_s, pts, seq) of an older evidence sample, or None."""
    ev_t, ev_pts, ev_seq = evidence if evidence is not None else (None, None, None)
    return Candidate(channel_id=ch, channel_idx=idx, seq=seq, pts=int(round(t * 90000)), t_s=t, rule_id=rule,
                     rule_type=RuleType.INTRUSION, zone_id=zone, trigger=Trigger.TRACK, subject=f"track:{tid}",
                     onset_s=t, severity=3, ruleset_id="0123456789abcdef", track_ids=(tid,), boxes=(box,),
                     classes=(0,), count=1, t_capture_ns=int(round(t * 1e9)), capture_source="recv",
                     evidence_t_s=ev_t, evidence_pts=ev_pts, evidence_seq=ev_seq)


class Media:
    """A media service whose answers the test scripts.

    ``outcomes``: a list of return values of ``request()`` used in call order (then ``default``);
    ``auto``: answer accepted requests itself on the next poll (snapshot COMPLETE; clip GENERATING
    then COMPLETE) unless the test pushes results itself with ``push``."""

    def __init__(self, outcomes=(), default=True, auto=False):
        self.outcomes = list(outcomes)
        self.default = default
        self.auto = auto
        self.requests = []
        self._results = []
        self._lock = threading.Lock()

    def request(self, req):
        self.requests.append(req)
        outcome = self.outcomes.pop(0) if self.outcomes else self.default
        if outcome and self.auto:
            self.answer(req)
        return outcome

    def answer(self, req, state=None, **kw):
        if req.kind is MediaKind.SNAPSHOT or state is not None:
            self.push(self.result(req, state or MediaState.COMPLETE, **kw))
        else:
            self.push(self.result(req, MediaState.GENERATING, start_t=req.t_s - req.pre_s))
            self.push(self.result(req, MediaState.COMPLETE, start_t=req.t_s - req.pre_s, end_t=req.t_s + req.post_s))

    @staticmethod
    def result(req, state, **kw):
        size = kw.pop("size_bytes", 1234 if state in (MediaState.COMPLETE, MediaState.TRUNCATED) else 0)
        sha = kw.pop("sha256", "ab" * 32 if state in (MediaState.COMPLETE, MediaState.TRUNCATED) else "")
        kw.setdefault("start_t", req.t_s)
        kw.setdefault("end_t", req.t_s)
        return MediaResult(kw.pop("request_id", req.request_id), kw.pop("kind", req.kind),
                           kw.pop("channel_idx", req.channel_idx), kw.pop("event_id", req.event_id), state,
                           kw.pop("rel_path", req.rel_path), size, sha, **kw)

    def push(self, *results):
        with self._lock:
            self._results.extend(results)

    def poll_results(self):
        with self._lock:
            out, self._results = self._results, []
        return out

    def close(self):
        pass


class RecordingLog(EventLog):
    """An EventLog that notes, per call, the thread and whether the processor lock was held, and
    whether a line came after ``flush()`` was called by the processor's ``stop()``."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.proc = None
        self.calls = []  # (method, kind or None, lock held)
        self.flushed = False
        self.after_flush = []

    def _note(self, method, rec):
        held = self.proc is not None and self.proc._lock.locked()
        self.calls.append((method, rec.get("kind") if rec is not None else None, held))
        if self.flushed and rec is not None:
            self.after_flush.append(rec)

    def event(self, rec):
        self._note("event", rec)
        super().event(rec)

    def candidate(self, rec):
        self._note("candidate", rec)
        super().candidate(rec)

    def tick(self):
        self._note("tick", None)
        super().tick()

    def flush(self):
        self._note("flush", None)
        super().flush()
        if self.proc is not None and self.proc._stopped:  # the processor's own flush in stop()
            self.flushed = True


class Feed:
    """One RuleOutput per ``step`` at 5 fps per channel; reads the files back."""

    def __init__(self, tmp, *, live=False, media=None, channels=("cam1",), log=None, **cfg):
        self.dir = Path(tmp)
        self.log = log if log is not None else EventLog(self.dir, live, flush_interval_s=3600.0)
        self.media = media
        cfg.setdefault("max_alarms_per_hour", 0)
        self.proc = EventProcessor(list(channels), EventsConfig(**cfg), self.log, media, live=live,
                                   now_ns=lambda: LIVE_NOW_NS)
        if isinstance(self.log, RecordingLog):
            self.log.proc = self.proc
        self.channels = list(channels)
        self.seq = [0] * len(channels)
        self.t = [0.0] * len(channels)

    def out(self, *cands, idx=0, active=None, t=None, dt=0.2, wall=None, observed=True, rule="r1"):
        if t is not None:
            self.t[idx] = t
        seq, now = self.seq[idx], self.t[idx]
        cs = tuple(cand(self.channels[idx], idx, seq, now, **c) for c in cands)
        if active is None:
            active = bool(cs)
        ids = tuple(i for c in cs for i in c.track_ids) if cs else ((1,) if active else ())
        states = (RuleState(rule, active, True, len(ids), ids),) if observed else ()
        o = RuleOutput(self.channels[idx], idx, seq, now, now if wall is None else wall, observed, False, cs, states)
        self.seq[idx] += 1
        self.t[idx] = round(now + dt, 6)
        return o

    def ctx(self):
        return {"model_id": "m@1", "model_sha256": "a" * 64, "precision": "f32", "config_sha256": "b" * 64,
                "wall_of": lambda ns: ns + ORIGIN_NS}

    def step(self, *cands, **kw):
        o = self.out(*cands, **kw)
        self.proc.process(o, self.ctx())
        return o

    def rows(self, kind=None):
        self.log.flush()
        names = sorted(p.name for p in self.dir.glob("events*.jsonl"))
        rows = [json.loads(x) for n in names for x in (self.dir / n).read_text().splitlines()]
        return [r for r in rows if kind is None or r["kind"] == kind]

    def media_rows(self):
        return self.rows("media")


def finals(rows, request_id):
    return [r for r in rows if r["kind"] == "media" and r["request_id"] == request_id and r["state"] in FINAL]
