"""Snapshots and clips from the compressed-packet ring, retention and destruction records (MUST-06).

Per process that owns packet rings::

    cfg = parse_media_config(raw.get("media"), base_dir)
    media = make_media_service(cfg, output_dir, live=live)      # MediaWorker, or NullMediaService
    # per channel (ChannelRunner): registry = StreamParamsRegistry()
    media.register_channel(idx, channel_id, runner.ring, registry.get)
    media.start()
    # channel thread: per segment  version = registry.publish(StreamParams.from_stream(stream))
    #                 per packet   ring.push(rp := RingPacket(..., params_version=version)); media.tap(idx, rp, version)
    #                 timeline end media.end_stream(idx)   (camera segment end, end of a non-looping file)
    # emit thread (events layer): media.request(req); media.poll_results()
    # shutdown: media.close() after the channels and the engine stopped, before events.stop()
    # housekeeper: RetentionSweeper(cfg.root(output_dir), ...).sweep()  (scheduled by the integrator)

Modules: ``params`` (StreamParams, versions), ``snapshot`` (decode, boxes, JPEG), ``clip`` (fMP4
remux), ``worker`` (MediaWorker), ``storage`` (paths, watermark, index), ``retention``
(RetentionSweeper, legal hold, destruction log), ``config`` (``media:`` section).
"""

from __future__ import annotations

from pathlib import Path

from ..common.event_types import MediaService, NullMediaService
from .config import MediaConfig, parse_media_config
from .params import StreamParams, StreamParamsRegistry
from .retention import LegalHold, RetentionSweeper, SweepReport
from .worker import MediaWorker


def make_media_service(cfg: MediaConfig, output_dir: Path | str, *, live: bool) -> MediaService:
    """The process's media service: a (not yet started) MediaWorker, or NullMediaService when off."""
    if not cfg.enabled:
        return NullMediaService()
    return MediaWorker(cfg, cfg.root(output_dir), live=live)


def make_sweeper(cfg: MediaConfig, output_dir: Path | str) -> RetentionSweeper:
    root = cfg.root(output_dir)
    return RetentionSweeper(root, retention_days=cfg.retention_days, legal_hold_file=cfg.legal_hold_path(root),
                            destruction_log=cfg.destruction_log_path(root), policy=cfg.retention_policy())


__all__ = [
    "LegalHold", "MediaConfig", "MediaWorker", "RetentionSweeper", "StreamParams", "StreamParamsRegistry",
    "SweepReport", "make_media_service", "make_sweeper", "parse_media_config",
]
