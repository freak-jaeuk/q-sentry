"""Builders shared by the evaluation tests (no test cases here)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.eval import EvalConfig, evaluate, match_clip, parse_gt
from qsentry.eval.inputs import AlarmRecord, RunData, SuppressedRecord

P1 = [100.0, 100.0, 200.0, 300.0]  # a standing person
P2 = [400.0, 100.0, 500.0, 300.0]  # another one, far from P1
P3 = [700.0, 100.0, 800.0, 300.0]
FAR = [1000.0, 500.0, 1100.0, 700.0]  # overlaps none of them

_line = [0]


def person(box: list[float], t0: float = 0.0, t1: float = 300.0, name: str | None = None) -> list[dict]:
    """A person standing still from t0 to t1 (two samples)."""
    out = [{"t": t0, "box": list(box)}, {"t": t1, "box": list(box)}]
    if name is not None:
        for s in out:
            s["person"] = name
    return out


def ev(id: str, t_on: float, t_off: float | None = None, *, type: str = "intrusion", zone: str = "z1",
       boxes: list[dict] | None = None, onset_t: float | None = None) -> dict:
    d: dict[str, Any] = {"id": id, "type": type, "zone": zone, "t_on": t_on, "t_off": t_on if t_off is None else t_off}
    if onset_t is not None:
        d["onset_t"] = onset_t
    d["boxes"] = person(P1) if boxes is None else boxes
    return d


def clip(channel: str = "c1", events: Iterable[dict] = (), *, normal: bool | None = None, duration_s: float = 60.0,
         **extra: Any) -> dict:
    events = list(events)
    d: dict[str, Any] = {"channel": channel, "duration_s": duration_s,
                         "normal": (not events) if normal is None else normal}
    if events:
        d["events"] = events
    d.update(extra)
    return d


def gt(*clips: dict):
    return parse_gt({"version": 1, "clips": list(clips)})


def alarm(t: float, *, ch: str = "c1", type: str = "intrusion", zone: str = "z1", boxes=(P1,),
          box_t: float | None = None, run: int = 1, line: int | None = None, onset_t: float | None = None,
          notify: str = "first") -> AlarmRecord:
    if line is None:
        _line[0] += 1
        line = _line[0]
    return AlarmRecord(run=run, line=line, channel=ch, type=type, zone=zone, t=t, box_t=t if box_t is None else box_t,
                       boxes=tuple(tuple(b) for b in boxes), event_id=f"inc-{line}", notify=notify, onset_t=onset_t)


def cand(t: float, *, ch: str = "c1", type: str = "intrusion", zone: str = "z1", boxes=(P1,),
         reason: str | None = "merged", run: int = 1, line: int | None = None) -> SuppressedRecord:
    if line is None:
        _line[0] += 1
        line = _line[0]
    return SuppressedRecord(run=run, line=line, channel=ch, type=type, zone=zone, t=t,
                            boxes=tuple(tuple(b) for b in boxes), reason=reason)


def match_one(clip_dict: dict, alarms=(), suppressed=(), config: EvalConfig | None = None):
    """Match one clip directly (no mapping)."""
    g = gt(clip_dict)
    return match_clip(g.clips[0], list(alarms), list(suppressed), config or EvalConfig())


def run_of(alarms=(), suppressed=(), run: int = 1) -> RunData:
    return RunData(run=run, events_path=f"run{run}/events.jsonl", candidates_path=f"run{run}/candidates.jsonl",
                   alarms=list(alarms), suppressed=list(suppressed))


def evaluate_one(clips: list[dict], alarms=(), suppressed=(), config: EvalConfig | None = None):
    return evaluate(gt(*clips), [run_of(alarms, suppressed)], config or EvalConfig())


def alarm_line(t: float, *, ch: str = "c1", type: str = "intrusion", zone: str = "z1", boxes=(P1,),
               **extra: Any) -> dict:
    d = {"kind": "alarm", "event_id": f"inc-{t}", "notify": "first", "type": type, "ch": ch, "zone": zone,
         "rule": "r1", "ruleset": "0123456789abcdef", "severity": 2, "t": t, "onset_t": t, "seq": int(t * 5),
         "track_ids": [1], "boxes": [list(b) for b in boxes], "count": 1, "dwell_s": None, "direction": None,
         "trigger": "track", "dup_count": 0, "frame_capture_at": None, "capture_clock": "recv"}
    d.update(extra)
    return d


def cand_line(t: float, *, ch: str = "c1", type: str = "intrusion", zone: str = "z1", boxes=(P1,),
              suppressed: bool = True, reason: str | None = "merged") -> dict:
    return {"ch": ch, "seq": int(t * 5), "t": t, "rule": "r1", "type": type, "zone": zone, "trigger": "track",
            "onset_t": t, "track_ids": [2], "boxes": [list(b) for b in boxes], "count": 1, "dwell_s": None,
            "direction": None, "severity": 2, "ruleset": "0123456789abcdef", "suppressed": suppressed,
            "reason": reason if suppressed else None, "event_id": "inc"}


def write_jsonl(path: Path, records: Iterable[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def write_json(path: Path, obj: Any) -> Path:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path
