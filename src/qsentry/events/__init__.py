"""Incident and event layer (analysis MUST-05 AC2, R-E5, SHOULD-08, 7.3, 7.5 (3)).

Per process::

    log = EventLog(out_dir, live)                       # events.jsonl, candidates.jsonl
    events = EventProcessor(channel_ids, parse_events_config(raw.get("events")), log, media, live=live)
    # emit thread, every sample of every channel, in per-channel order (after the rule engine):
    events.process(rule_output, make_context(infer_result, clock))
    # status thread: log.tick(); status["events"] = events.stats_all()
    # shutdown, after the channels and the engine stopped: the media service first (it finishes or
    # truncates its requests and keeps their results for poll_results), then the events:
    media.close(); events.stop(); log.close()

Semantics of incidents, records and ids: ``processor.py``, ``ids.py``, ``log.py``.
"""

from .config import RULE_KEYS, EventsConfig, parse_events_config
from .ids import EventIdFactory, uuid8_from
from .log import EventLog
from .processor import EventProcessor, IncidentState, make_context

__all__ = [
    "RULE_KEYS", "EventIdFactory", "EventLog", "EventProcessor", "EventsConfig", "IncidentState", "make_context",
    "parse_events_config", "uuid8_from",
]
