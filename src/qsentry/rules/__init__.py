"""Rule engine: intrusion, loitering and line crossing on zones and lines, with
weekly schedules and a pause hook (analysis MUST-04 AC1-AC4, AC7; MUST-03 AC4, AC6).

Per channel, on the inference engine's emit thread, after the tracker and in sample order::

    rules = ChannelRules(channel_id, channel_idx, cfg)      # cfg: parse_channel_rules(...)
    out = rules.update(seq=..., pts=..., t_s=..., wall_s=..., src_w=..., src_h=...,
                       detections=result.detections, tracks=result.track, observed=status is OK)
    out.candidates  # rising edges of this sample -> incident layer (qsentry.events)
    out.states      # per rule: active / armed / count / track ids

Modules: ``config`` (YAML schema, validation, ``ruleset_id``), ``geometry`` (shape validation and
vectorized point-in-polygon, overlap area, segment crossing, distance), ``schedule`` (weekly ranges,
midnight crossing, holidays, time zone), ``engine`` (:class:`ChannelRules`). Written from scratch
from the analysis and the design document (D1); dependencies: numpy and the standard library.
"""

from .config import (
    ENGINE_VERSION,
    ChannelRulesConfig,
    HeadingConfig,
    LineConfig,
    RuleConfig,
    ScheduleConfig,
    ZoneConfig,
    parse_channel_rules,
    parse_schedules,
    ruleset_id,
)
from .engine import ChannelRules
from .schedule import Schedule

__all__ = [
    "ENGINE_VERSION", "ChannelRules", "ChannelRulesConfig", "HeadingConfig", "LineConfig", "RuleConfig",
    "Schedule", "ScheduleConfig", "ZoneConfig", "parse_channel_rules", "parse_schedules", "ruleset_id",
]
