"""Stream sources: RTSP over TCP and files (live pacing or video-clock mode).

Each (re)connection or file pass is a *segment*: a freshly opened container whose packets are
read in decode order. The channel runner creates a new decoder per segment, flushes it at the
end of the segment, and resets or offsets timestamps between segments.
"""

from __future__ import annotations

import logging
import random
import threading
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterator

import av

from ..common.clock import Clock, VideoClock
from ..common.masking import mask_url
from ..common.types import ProbeInfo

log = logging.getLogger(__name__)


class SourceError(RuntimeError):
    """Opening or reading a source failed. The message never contains credentials."""


class Backoff:
    """Exponential reconnect backoff with jitter (MUST-01 AC2).

    Delays are initial * 2**n, multiplied by a random factor in [1 - jitter, 1 + jitter] and then
    clamped to [initial, maximum], so every delay stays within the configured 1-30 s. The channel
    runner measures each delay from the start of the failed attempt (start-to-start), so a connect
    timeout does not add to it: with 1 s / 30 s the worst case after a long outage is 30 s plus
    the RTSP set-up and the wait for the first IDR (about 32.5 s at a 2 s GOP).
    """

    def __init__(self, initial_s: float = 1.0, maximum_s: float = 30.0, jitter: float = 0.2, rng: random.Random | None = None) -> None:
        self.initial = float(initial_s)
        self.maximum = float(maximum_s)
        self.jitter = float(jitter)
        self._rng = rng or random.Random()
        self._n = 0

    def reset(self) -> None:
        self._n = 0

    def next_delay(self) -> float:
        base = min(self.maximum, self.initial * (2 ** self._n))
        self._n = min(self._n + 1, 32)
        if self.jitter:
            base *= 1.0 + self._rng.uniform(-self.jitter, self.jitter)
        return max(min(self.initial, self.maximum), min(self.maximum, base))


def retry_wait(delay_s: float, attempt_s: float) -> float:
    """Wait after an attempt that took ``attempt_s`` so that attempts start ``delay_s`` apart."""
    return max(0.0, delay_s - attempt_s)


def is_rtsp(url: str) -> bool:
    return url.lower().startswith(("rtsp://", "rtsps://"))


def _file_target(url: str) -> str:
    return url[7:] if url.lower().startswith("file://") else url


def probe_stream(container: av.container.InputContainer, stream: av.video.stream.VideoStream) -> ProbeInfo:
    cc = stream.codec_context
    rate = stream.average_rate or stream.guessed_rate or getattr(stream, "base_rate", None)
    fps = float(rate) if rate else None
    bit_rate = stream.bit_rate or container.bit_rate or None
    return ProbeInfo(
        codec=cc.name,
        width=int(cc.width),
        height=int(cc.height),
        fps=fps,
        time_base=Fraction(stream.time_base.numerator, stream.time_base.denominator),
        has_b_frames=bool(cc.has_b_frames),
        has_audio=len(container.streams.audio) > 0,
        profile=cc.profile,
        bit_rate=int(bit_rate) if bit_rate else None,
        pix_fmt=cc.pix_fmt,
    )


@dataclass(slots=True)
class PacketItem:
    packet: av.Packet
    t_recv_ns: int  # receive time used for frame age and deadline (see iter_packets)
    lag_ns: int = 0  # how late ingest read the packet compared with its schedule (0 if unknown)


class LagEstimator:
    """Ingest lag of a live stream from its media timestamps (MUST-08 AC3, KPI-01 P_c).

    ``d = read time - media time`` is constant while ingest keeps up (network delay plus the camera
    clock offset). When the ingest thread falls behind, packets wait in the socket buffer and ``d``
    grows. The lag of a packet is ``d`` minus the minimum of ``d`` over the last ``window_s``. A
    backlog that stays constant longer than the window becomes invisible; one that keeps growing
    stays visible. A media-time jump (backwards more than 1 s, forwards more than 5 s) restarts it.
    """

    def __init__(self, window_s: float = 30.0) -> None:
        self._window_ns = int(window_s * 1e9)
        self._mins: deque[tuple[int, int]] = deque()  # (read time, d), d increasing
        self._last_media_ns: int | None = None

    def reset(self) -> None:
        self._mins.clear()
        self._last_media_ns = None

    def update(self, t_read_ns: int, media_ns: int) -> int:
        last = self._last_media_ns
        if last is not None and (media_ns < last - 1_000_000_000 or media_ns > last + 5_000_000_000):
            self._mins.clear()
        self._last_media_ns = media_ns
        d = t_read_ns - media_ns
        mins = self._mins
        while mins and mins[-1][1] >= d:
            mins.pop()
        mins.append((t_read_ns, d))
        horizon = t_read_ns - self._window_ns
        while mins[0][0] < horizon:
            mins.popleft()
        return d - mins[0][1]


class GopMeter:
    """Measures the keyframe interval of a stream (MUST-01 AC5 probe: GOP).

    ``gop_frames`` is the longest run of packets from one keyframe to the next, ``gop_s`` the
    longest time between two timestamped keyframes. Both are None until a second keyframe arrives.

    Only keyframe intervals within one timeline count. A packet more than ``back_jump_s`` before,
    or more than ``forward_jump_s`` after, the newest timestamp of the timeline (an encoder
    restart, an RTP timestamp discontinuity, a gap in a recorder export) starts a new one, exactly
    as in the packet ring (``PacketRing``, same thresholds): the interval across the jump is no
    GOP, so neither the probe GOP nor the media ring length (``ChannelRunner``) grows with it.
    """

    def __init__(self, back_jump_s: float = 1.0, forward_jump_s: float = 5.0) -> None:
        self.back_jump_s = float(back_jump_s)
        self.forward_jump_s = float(forward_jump_s)
        self.keyframes = 0
        self.gop_frames: int | None = None
        self.gop_s: float | None = None
        self._since_key: int | None = None
        self._last_key_s: float | None = None
        self._newest_s: float | None = None  # newest timestamp of the current timeline

    def new_segment(self) -> None:
        """A new connection, file pass or timeline: keep the maxima, forget the position in the GOP."""
        self._since_key = None
        self._last_key_s = None
        self._newest_s = None

    def on_packet(self, keyframe: bool, t_s: float | None) -> bool:
        """Account one packet; returns True when a GOP value changed."""
        if t_s is not None:
            newest = self._newest_s
            if newest is not None and (t_s < newest - self.back_jump_s or t_s > newest + self.forward_jump_s):
                self.new_segment()  # a timeline jump, not a keyframe interval
                newest = None
            self._newest_s = t_s if newest is None or t_s > newest else newest
        changed = False
        if keyframe:
            self.keyframes += 1
            if self._since_key is not None and (self.gop_frames is None or self._since_key > self.gop_frames):
                self.gop_frames = self._since_key
                changed = True
            if t_s is not None and self._last_key_s is not None and t_s > self._last_key_s:
                gop_s = round(t_s - self._last_key_s, 3)
                if self.gop_s is None or gop_s > self.gop_s:
                    self.gop_s = gop_s
                    changed = True
            self._since_key = 1
            self._last_key_s = t_s
        elif self._since_key is not None:
            self._since_key += 1
        return changed

    def as_dict(self) -> dict:
        return {"gop_frames": self.gop_frames, "gop_s": self.gop_s}


class Segment:
    """One opened container. Iterate ``packets()`` to read video packets in decode order."""

    def __init__(self, container, stream, probe: ProbeInfo, url: str, index: int) -> None:
        self.container = container
        self.stream = stream
        self.probe = probe
        self.rtsp = is_rtsp(url)  # not to be read from safe_url: a registered password may mask its scheme
        self.safe_url = mask_url(url)
        self.index = index

    def close(self) -> None:
        try:
            self.container.close()
        except Exception:  # pragma: no cover - closing a broken container
            pass


def open_segment(url: str, index: int, rtsp_timeout_s: float = 5.0) -> Segment:
    """Open ``url`` and select its first video stream. Raises SourceError with a masked message."""
    try:
        if is_rtsp(url):
            timeout_us = str(int(rtsp_timeout_s * 1_000_000))
            container = av.open(
                url,
                options={"rtsp_transport": "tcp", "timeout": timeout_us},
                timeout=(rtsp_timeout_s, rtsp_timeout_s),
            )
        else:
            container = av.open(_file_target(url))
    except Exception as exc:  # av.error.* or OSError; the text may contain the URL with password
        raise SourceError(f"open failed for {mask_url(url)}: {type(exc).__name__}") from None
    if not container.streams.video:
        container.close()
        raise SourceError(f"no video stream in {mask_url(url)}")
    stream = container.streams.video[0]
    return Segment(container, stream, probe_stream(container, stream), url, index)


class PacketPacer:
    """Releases file packets at their media time, imitating a live camera.

    The first packet of a segment is released immediately; later packets wait until
    ``t_start + (dts - dts_first)``.
    """

    def __init__(self, clock: Clock, stop: threading.Event) -> None:
        self._clock = clock
        self._stop = stop
        self._t0: int | None = None
        self._dts0: float | None = None

    def reset(self) -> None:
        self._t0 = None
        self._dts0 = None

    def wait(self, media_s: float) -> int | None:
        """Block until the packet at ``media_s`` is due. Returns its due time, or None if stopped."""
        if self._t0 is None:
            self._t0 = self._clock.now_ns()
            self._dts0 = media_s
            return None if self._stop.is_set() else self._t0
        due = self._t0 + int((media_s - self._dts0) * 1e9)
        delay = (due - self._clock.now_ns()) / 1e9
        if delay > 0 and self._stop.wait(delay):
            return None
        return None if self._stop.is_set() else due


def iter_packets(segment: Segment, clock: Clock, stop: threading.Event, pacing: str, pts_offset_s: float = 0.0,
                 lag_window_s: float = 30.0) -> Iterator[PacketItem]:
    """Yield the segment's video packets in decode order with their receive time.

    * RTSP: ``t_recv`` = read time minus the ingest lag (``LagEstimator`` on the DTS, or on the
      PTS for streams without B-frames), so a backlog in the socket buffer ages the frames
      instead of hiding behind a late read.
    * File, ``realtime``: packets are paced to media time; ``t_recv`` = min(read time, due time),
      so a packet released late because ingest fell behind keeps the time the camera would have
      delivered it.
    * File, ``asap`` (video-clock mode): no waiting; ``t_recv`` = media time on the channel's
      VideoClock (PTS-derived, reproducible).
    """
    stream = segment.stream
    tb = float(stream.time_base)
    pacer = PacketPacer(clock, stop) if pacing == "realtime" and not segment.rtsp else None
    lag = LagEstimator(lag_window_s) if segment.rtsp and clock.live else None
    pts_ok_for_lag = not segment.probe.has_b_frames
    for packet in segment.container.demux(stream):
        if stop.is_set():
            return
        if packet.size == 0:
            continue
        ts = packet.dts if packet.dts is not None else packet.pts
        media_s = (ts * tb + pts_offset_s) if ts is not None else None
        due = None
        if pacer is not None and media_s is not None:
            due = pacer.wait(media_s)
            if due is None:
                return
        if isinstance(clock, VideoClock):
            if media_s is not None:
                clock.advance_to(int(media_s * 1e9))
        now = clock.now_ns()
        if due is not None:
            yield PacketItem(packet=packet, t_recv_ns=min(now, due), lag_ns=max(0, now - due))
            continue
        if lag is not None:
            lag_ts = packet.dts if packet.dts is not None else (packet.pts if pts_ok_for_lag else None)
            if lag_ts is not None:
                lag_ns = lag.update(now, int(lag_ts * tb * 1e9))
                yield PacketItem(packet=packet, t_recv_ns=now - lag_ns, lag_ns=lag_ns)
                continue
        yield PacketItem(packet=packet, t_recv_ns=now)
