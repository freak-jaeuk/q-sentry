"""Software video decoding with low-latency settings (MUST-01 AC3, analysis R-P4).

* One decoder thread per stream and no frame threading. FFmpeg's automatic frame threading
  delays output by up to ``thread_count`` frames (about 600 ms at 25 fps, 3 s at 5 fps).
* No hardware acceleration: PyAV only uses hwaccel when asked to, and the process also runs
  with ``CUDA_VISIBLE_DEVICES=""``.
* Optional ``skip_frame=NONREF`` drops non-reference frames on B-frame streams (about -37 %
  decode cost, analysis 6.2). Off by default because it lowers the effective frame rate.
* ``DecoderDelayMonitor`` implements the self-test "packets sent - frames received": 0 for
  IPPP streams, at most ``has_b_frames`` (reorder depth) for B-frame streams. Only packets the
  decoder accepted count; the channel runner starts feeding the decoder at the first keyframe of
  a segment, so packets before it never count as delay either.
* Every FFmpeg error from one packet (``av.error.FFmpegError``: InvalidDataError, ArgumentError,
  EOFError, ...) is counted in ``errors`` and the packet is skipped; it never ends the channel.
  Damage that FFmpeg conceals raises nothing; such frames carry ``is_corrupt`` and are counted
  in ``corrupt_frames`` (MUST-08 AC2 손상 패킷, AC5 디코딩 오류).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import av

from ..common.masking import safe_exc

log = logging.getLogger(__name__)


@dataclass(slots=True)
class DecoderDelayMonitor:
    """Tracks packets in minus frames out during the first ``window`` packets.

    ``reorder_depth`` is measured from the packet PTS in decode order: for each packet, the
    number of earlier packets (within the last 16) with a larger PTS. That is the number of
    frames a decoder must hold back to output in presentation order (1 for IBBP, 2 for a
    B-pyramid). PyAV only exposes ``has_b_frames`` as a boolean, which cannot tell these apart.
    """

    window: int = 100
    packets_in: int = 0
    frames_out: int = 0
    max_delay: int = 0
    reorder_depth: int = 0
    _recent_pts: list[int] = field(default_factory=list)

    def on_packet(self, pts: int | None = None) -> None:
        self.packets_in += 1
        if pts is None or self.packets_in > self.window:
            return
        depth = sum(1 for p in self._recent_pts if p > pts)
        if depth > self.reorder_depth:
            self.reorder_depth = depth
        self._recent_pts.append(pts)
        if len(self._recent_pts) > 16:
            del self._recent_pts[0]

    def on_frames(self, n: int) -> None:
        self.frames_out += n
        if self.packets_in <= self.window:
            self.max_delay = max(self.max_delay, self.packets_in - self.frames_out)

    @property
    def done(self) -> bool:
        return self.packets_in >= self.window

    @property
    def passed(self) -> bool:
        return self.max_delay <= max(0, self.reorder_depth)

    def as_dict(self) -> dict:
        return {
            "window": self.window,
            "max_delay_frames": self.max_delay,
            "reorder_depth": self.reorder_depth,
            "passed": self.passed if self.done else None,
        }

    def note_decoder_depth(self, depth: int) -> None:
        """Take the decoder's own reorder depth (SPS num_reorder_frames) into account.

        x264 with b-pyramid declares 2 although the PTS order only needs 1; the decoder then
        holds 2 frames, which is correct and must not fail the self-test.
        """
        if depth > self.reorder_depth:
            self.reorder_depth = int(depth)


class SoftwareDecoder:
    """Wraps the stream's codec context with single-threaded, CPU-only settings."""

    def __init__(self, stream: av.video.stream.VideoStream, skip_nonref: bool = False, monitor_window: int = 100) -> None:
        cc = stream.codec_context
        # Must be set before the first decode call, which opens the codec.
        cc.thread_count = 1
        cc.thread_type = "NONE"
        if skip_nonref:
            cc.skip_frame = "NONREF"
        self._cc = cc
        self.monitor = DecoderDelayMonitor(window=monitor_window)
        self.errors = 0
        self.corrupt_frames = 0
        self.last_error: str | None = None

    @property
    def codec_name(self) -> str:
        return self._cc.name

    def decode(self, packet: av.Packet | None) -> list[av.VideoFrame]:
        """Decode one packet (None flushes). FFmpeg errors are counted, not raised."""
        try:
            frames = self._cc.decode(packet)
        except av.error.FFmpegError as exc:
            self.errors += 1
            self.last_error = safe_exc(exc)
            if self.errors <= 5 or self.errors % 100 == 0:
                log.warning("decode error #%d: %s", self.errors, self.last_error)
            return []
        if packet is not None:
            # Counted only once the decoder accepted the packet: a rejected packet is no delay.
            self.monitor.on_packet(packet.pts)
            if self.monitor.packets_in <= self.monitor.window:
                self.monitor.note_decoder_depth(self._cc.reorder_depth)
            self.monitor.on_frames(len(frames))
        for frame in frames:
            if frame.is_corrupt:
                self.corrupt_frames += 1
        return frames

    def describe(self) -> dict:
        cc = self._cc
        return {"codec": cc.name, "thread_count": cc.thread_count, "active_thread_type": str(cc.active_thread_type),
                "is_hwaccel": bool(cc.is_hwaccel), "skip_frame": str(cc.skip_frame), **self.monitor.as_dict()}
