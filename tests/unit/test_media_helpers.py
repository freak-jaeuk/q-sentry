"""Shared helpers for the media tests (this module has no tests).

Rings are built by demuxing the test clips here and computing ``pts_s`` like ``ChannelRunner``:
``pts * tb + offset`` with the file-loop offset ``(last pts - first pts) * tb + one frame``.

The synthetic clips (``SYNTH``: ``H265``, ``H264_2M``, ``H264_BF``) come from the throughput study,
not from tests/data. A test that needs a missing one is skipped with the clip's name
(``require_clip``; ``demux``, and so ``ring_packets`` and ``FakeChannel.segment``, calls it, as do
``decode_rgb_at`` and ``read_clip``); a missing clip of tests/data is an error.
"""

from __future__ import annotations

import dataclasses
import functools
import struct
import time
import unittest
from pathlib import Path

import av
import numpy as np

from tests import ROOT
from qsentry.ingest.packet_ring import PacketRing, RingPacket
from qsentry.media.params import StreamParams, StreamParamsRegistry

CLIPS = ROOT / "tests/data/clips"
SYNTH = ROOT / "analysis/scratch_throughput/clips"  # synthetic clips: not in tests/data (require_clip)
IPPP = CLIPS / "people_720p25_ippp.mp4"
IBBP = CLIPS / "people_720p25_ibbp.mp4"
P30 = CLIPS / "people_720p30_ippp.mp4"
H265 = SYNTH / "h265_720p25_night_1M.mp4"  # 60 s, 2 s GOP, no people
H264_2M = SYNTH / "h264_720p25_night_cbr2M.mp4"  # 60 s, 2 Mbps CBR, IPPP
H264_BF = SYNTH / "h264_720p25_night_cbr2M_bf2.mp4"  # 60 s, 2 Mbps CBR, B-frames


def require_clip(path: Path) -> Path:
    """``path``; when it is a synthetic clip (under ``SYNTH``, read at the call) that is missing,
    ``unittest.SkipTest`` naming the clip instead, so the calling test (or subTest) is reported as
    skipped and not passed or failed. A missing clip anywhere else is left to fail where it is opened."""
    path = Path(path)
    if not path.exists() and path.is_relative_to(SYNTH):
        raise unittest.SkipTest(f"synthetic clip {path.name} is missing from {SYNTH}")
    return path


@functools.lru_cache(maxsize=None)
def demux(path: Path) -> tuple[StreamParams, tuple]:
    """(params, packets) with packets as (pts, dts, keyframe, data, duration), decode order."""
    with av.open(str(require_clip(path))) as c:
        s = c.streams.video[0]
        params = StreamParams.from_stream(s)
        pkts = tuple((p.pts, p.dts, bool(p.is_keyframe), bytes(p), int(p.duration or 0))
                     for p in c.demux(s) if p.size)
    return params, pkts


def ring_packets(path: Path, *, loops: int = 1, version: int = 0, offset_s: float = 0.0) -> list[RingPacket]:
    params, pkts = demux(path)
    tb = float(params.time_base)
    ts = [p[0] for p in pkts if p[0] is not None]
    step = next((p[4] for p in pkts if p[4]), 0) * tb
    out = []
    offset = offset_s
    for _ in range(loops):
        for pts, dts, key, data, _dur in pkts:
            pts_s = (pts * tb + offset) if pts is not None else None
            out.append(RingPacket(pts, dts, pts_s, key, data, 0, version))
        offset += (max(ts) - min(ts)) * tb + step
    return out


def with_version(packets, version: int) -> list[RingPacket]:
    return [dataclasses.replace(p, params_version=version) for p in packets]


class FakeChannel:
    """Stands in for a ChannelRunner wired to the media worker: ring push, then tap."""

    def __init__(self, worker=None, idx: int = 0, channel_id: str = "cam0", keep_s: float = 10.0, ring=None) -> None:
        self.ring = ring if ring is not None else PacketRing(keep_s=keep_s)
        self.registry = StreamParamsRegistry()
        self.worker = worker
        self.idx = idx
        self.channel_id = channel_id
        if worker is not None:
            worker.register_channel(idx, channel_id, self.ring, self.registry.get)

    def segment(self, path: Path) -> int:
        return self.registry.publish(demux(path)[0])

    def feed(self, packets, pace_s: float = 0.0) -> None:
        for p in packets:
            self.ring.push(p)
            if self.worker is not None:
                self.worker.tap(self.idx, p, p.params_version)
            if pace_s:
                time.sleep(pace_s)

    def end(self) -> None:
        self.worker.end_stream(self.idx)


def decode_rgb_at(path: Path, pts: int) -> np.ndarray:
    """Independent decode of one frame (default decoder settings), converted like the snapshot."""
    with av.open(str(require_clip(path))) as c:
        for f in c.decode(video=0):
            if f.pts == pts:
                return f.reformat(format="rgb24", threads=1).to_ndarray()
    raise AssertionError(f"no frame with pts {pts}")


def read_clip(path: Path) -> dict:
    """Demux and decode a clip completely."""
    path = require_clip(path)
    with av.open(str(path)) as c:
        info = {"video_streams": len(c.streams.video), "audio_streams": len(c.streams.audio),
                "streams": len(c.streams)}
        st = c.streams.video[0]
        info["codec"] = st.codec_context.name
        info["size"] = (st.codec_context.width, st.codec_context.height)
        info["time_base"] = st.time_base
        info["packets"] = [(p.pts, p.dts, bool(p.is_keyframe)) for p in c.demux(st) if p.size]
    with av.open(str(path)) as c:
        frames = []
        errors = 0
        for f in c.decode(video=0):
            frames.append((f.pts, bool(f.key_frame)))
            errors += int(bool(f.is_corrupt))
        info["frames"] = frames
        info["corrupt_frames"] = errors
    return info


def top_boxes(data: bytes) -> list[tuple[str, int]]:
    """Top-level ISO BMFF boxes (type, size)."""
    out = []
    i = 0
    while i + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[i:i + 8])
        if size == 1:
            size = struct.unpack(">Q", data[i + 8:i + 16])[0]
        if size < 8:
            break
        out.append((kind.decode("latin-1"), size))
        i += size
    return out


def child_boxes(data: bytes, start: int, end: int) -> list[tuple[bytes, int, int]]:
    """(type, payload start, box end) of the boxes in data[start:end]."""
    out = []
    i = start
    while i + 8 <= end:
        size, kind = struct.unpack(">I4s", data[i:i + 8])
        if size < 8 or i + size > end:
            break
        out.append((kind, i + 8, i + size))
        i += size
    return out


def track_handlers(data: bytes) -> list[bytes]:
    """Handler type of every track (moov/trak/mdia/hdlr): b"vide", b"soun", ..."""
    out = []
    for kind, s, e in child_boxes(data, 0, len(data)):
        if kind != b"moov":
            continue
        for tk, ts, te in child_boxes(data, s, e):
            if tk != b"trak":
                continue
            for mk, ms, me in child_boxes(data, ts, te):
                if mk != b"mdia":
                    continue
                for hk, hs, _ in child_boxes(data, ms, me):
                    if hk == b"hdlr":
                        out.append(data[hs + 8:hs + 12])  # version/flags, pre_defined, handler_type
    return out


def wait_results(worker, n_final: int, timeout_s: float = 30.0, results: list | None = None) -> list:
    """Poll until ``n_final`` final (non-GENERATING) results arrived, counting those already in
    ``results``; returns all results."""
    from qsentry.common.event_types import MediaState

    results = list(results or [])
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        results += worker.poll_results()
        if sum(r.state is not MediaState.GENERATING for r in results) >= n_final:
            return results
        time.sleep(0.01)
    return results
