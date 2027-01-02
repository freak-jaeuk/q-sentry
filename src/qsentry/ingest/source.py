"""Stream sources: cameras (RTSP over TCP, HTTP) and files (live pacing or video-clock mode).

Each (re)connection or file pass is a *segment*: a freshly opened container whose packets are
read in decode order. The channel runner creates a new decoder per segment, flushes it at the
end of the segment, and resets or offsets timestamps between segments.

The caller says whether an address is a camera (``ChannelConfig.is_camera``): opening and reading
a camera have time limits, so a camera that is off or silent ends the segment and is connected
again; a file has none.
"""

from __future__ import annotations

import logging
import math
import queue
import random
import re
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Callable, Iterator
from urllib.parse import urljoin

import av
import av.container.core

from ..common.clock import Clock, VideoClock
from ..common.masking import mask_url
from ..common.types import ProbeInfo

log = logging.getLogger(__name__)

ARRIVAL_TIME_BASE = Fraction(1, 90_000)  # of the arrival times that packets without a timestamp get
_NOTIMESTAMPS = 0x0080  # FFmpeg's AVFMT_NOTIMESTAMPS: the format carries no timestamps
_ANALYSIS_S = 3.0  # FFmpeg may read so much of a camera's stream before it opens
_GLANCE = {"analyzeduration": "1", "fpsprobesize": "2"}  # a few pictures, for a camera that is too slow for that
_CATCH_UP = 1.25  # packets of a camera that wait together are handed on at this multiple of media time. The
_RATE_NS = 10_000_000_000  # timestamps of some cameras run faster than the time does: how fast is measured over so
_LONG_NS = 150_000_000_000  # long or more, as soon as nothing waits any more. After so long with something waiting,
_HURRY = (_LONG_NS, 1.6), (240_000_000_000, 2), (300_000_000_000, 4)  # the rest is handed on at the first multiple,
# after the longer times at the next ones, and nothing ever at a larger one. (Not sooner, and not as fast at once: a
# relay may begin with two minutes of older video and then send 10 s at a time. At 4 times nothing would be left of
# these after 2.5 s, and the silence until the next ones come would pass for a lost connection, after which all of this
# would begin anew)
_FAST = 1.2  # so many times too fast at most, and _CATCH_UP will do: pieces of uneven length look like that, too
_OLDER = 1.5  # a server that began with 150 s of older video seems to be up to so many times too fast until that is
_AGAIN_NS = 20_000_000_000  # caught up with. So this is measured once more before it counts, and soon: what waits for so
# long after that is handed on as if it was true, and after twice as long at twice media time
_AHEAD = 250  # packets of an HLS camera that are read ahead at most
_CLOSE_S = 2.0  # to wait so long for the thread that reads them when the connection is closed
_WAITED_NS = 2_000_000  # a packet that took this long to come: ingest had read all that the camera sent,
_STARVED = 3  # unless its thread got no CPU or interpreter lock: it must also be so many times as long as the
_READS = 50  # longest delay by ingest itself in so many reads
_PIECE_NS = 15_000_000  # a packet that was waited for so long begins a piece
_EMPTY_NS = 250_000_000  # and when one took longer than this, most likely nothing had waited. Surely not when what
_SPAN_NS = 5_000_000_000  # came in the last 5 to 10 s took
_SLOWER = 1.1  # so many times as long as it takes to hand it on
_BACKLOG_NS = 15_000_000  # a shorter lag is no backlog: some reads take longer than others
_CLOCK_STEP_NS = 5_000_000_000  # a longer step between two packets, or one back by more than
_CLOCK_BACK_NS = 100_000_000  # this: the camera's clock was set
_MINUTE_NS = 60_000_000_000
_LATER_NS = 15_000_000_000  # a warning when the pictures of a whole minute come so much later than those of an
_EARLIER_NS = 75_000_000_000  # earlier one, or so much earlier (a server may begin with a minute of older video);
_DRIFT_SHARE = 0.001  # this share of the time since then does not count: clocks may differ by that much
_WRAP = 1 << 33  # the timestamps of MPEG-TS begin again at 0 there, every 26.5 h
_SKIP_NS = 30_000_000_000  # a new connection to an HLS camera skips what earlier ones read for at most this long
_PLAYLIST_BYTES = 16_000_000  # an HLS playlist is shorter: this is a list of 2 s segments for a week


class SourceError(RuntimeError):
    """Opening or reading a source failed. The message never contains credentials."""


class _ReadLimit(threading.local):
    """The clock that PyAV reads for its time limits, with an end for a read of this thread, and a memory.

    PyAV starts its limit anew for every packet, also for one that it then drops without a word: a packet of
    the sound, which nobody asked for, or of a stream that began after the open, as when another encoder goes on
    behind the same address. The pictures may have stopped long ago, and the thread would never come back. So
    once ``end`` is over, this clock runs ahead at each look, and PyAV's own limit ends the read.

    PyAV looks at it when a read begins, and FFmpeg every time before it waits for data. So until the second look
    nothing but this process took time.

    In a thread with a ``stop`` this clock stands still, and a read may last for ever, until that is set.
    """

    stop: threading.Event | None = None
    end = math.inf  # time.monotonic() at which the running read ends
    over = False  # that time has come
    looks = 0  # in the running read
    second = 0.0  # when the second one was
    _ahead = 0.0

    def monotonic(self) -> float:
        if self.stop is not None:
            self._ahead += 1e9 * self.stop.is_set()
            return self._ahead
        now = time.monotonic()
        self.looks += 1
        if self.looks == 2:
            self.second = now
        if now > self.end:
            self.over = True
            self._ahead += 1e9  # s; more than any limit since the last look
            now += self._ahead
        return now


_read_limit = av.container.core.time = _ReadLimit()  # PyAV (its version is pinned) calls time.monotonic() there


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
    fps = float(rate) if rate and rate < 1000 else None  # opened without a picture: FFmpeg gives the unit of the times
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
    early_ns: int = 0  # ingest could not read it before t_recv_ns + early_ns (B-frames, see BFrameLag)
    hurried: bool = False  # handed on faster than usual (see PieceTiming)


class LagEstimator:
    """Ingest lag of a live stream from its media timestamps (MUST-08 AC3, KPI-01 P_c).

    ``d = read time - media time`` is constant while ingest keeps up (network delay plus the camera
    clock offset). When the ingest thread falls behind, packets wait in the socket buffer and ``d``
    grows. The lag of a packet is ``d`` minus the minimum of ``d`` over the last ``window_s``. A
    backlog that stays constant longer than the window becomes invisible; of one that keeps growing
    it shows what the last window added (below 1 % of overload never the 300 ms of the age limit). A
    media-time jump (backwards more than 1 s, forwards more than 5 s) restarts it.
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


class BFrameLag:
    """By how much ingest itself is behind with an RTSP stream that has B-frames.

    A picture is sent before the B-pictures that are shown before it, and it cannot be sent before it was taken.
    Cameras then send all of them at once, or one by one until the next such picture is there. By the DTS
    (``LagEstimator``), which are evenly spaced, all of the former but the last seem to be late; by the newest
    PTS so far, all of the latter but the first. What both say counts, less the time for which ingest waited for
    the packet: FFmpeg gives a picture out only when the next one begins to come, and so the last one of
    those that were sent at once with the next ones.
    """

    def __init__(self, window_s: float = 30.0) -> None:
        self._by_pts = LagEstimator(window_s)
        self._dts: int | None = None
        self._newest = 0

    def update(self, t_read_ns: int, dts_ns: int, pts_ns: int, by_dts_ns: int, waited_ns: int) -> int:
        last, self._dts = self._dts, dts_ns
        if last is None or dts_ns < last - 1_000_000_000 or dts_ns > last + 5_000_000_000:  # as in LagEstimator
            self._by_pts.reset()
            self._newest = pts_ns
        self._newest = max(self._newest, pts_ns)
        return max(0, min(by_dts_ns, self._by_pts.update(t_read_ns, self._newest)) - waited_ns)


class PieceTiming:
    """Lag and hand-over time of the packets of a camera that is not RTSP.

    Unlike RTP packets, the pictures may come in pieces: a server that starts with the pictures since
    the last keyframe, a relay that sends a full buffer at a time, an MP4 fragment or an HLS segment
    every few seconds. The first picture of a piece is as old as the piece is long. A pause of the
    network looks the same. Neither is a backlog of ingest: it had to wait for this packet, so it had
    read all that had come before. (In a process whose threads fight for the interpreter lock a read may take
    just as long although the packet is there; see ``_STARVED``.)

    Lag: what ingest itself is behind. It comes from ``LagEstimator`` on a clock that stands still
    while ingest waits for the camera, or holds a packet back. How old a picture was when it came is not
    part of it.

    Hand-over: what came together is handed on at ``_CATCH_UP`` times media time from the beginning of the
    piece on, and at once when ingest is behind. The multiple is larger when the camera's timestamps run too
    fast (the pictures would come later and later), and when something has waited for a long time (``_HURRY``).
    A gap of up to 5 s (pictures that the camera left out, an HLS segment that was lost) counts like the
    pictures that are missing. If it did not, the piece would be over sooner, and the time to the next one might
    pass for a lost connection. ``hurried`` is True while the multiple is larger than ``_CATCH_UP``: not every
    sample is analysed then (``AnalysisRateController``).

    ``drift_ns`` is set once the pictures come much later (or, negative, earlier) than they once did, of
    which the lag shows nothing: the network is too slow for them, or it is a recording, or their timestamps
    are wrong. The least delay of each minute counts: that of the last picture of a piece.
    """

    def __init__(self, window_s: float = 30.0, end_ns: float = -math.inf) -> None:
        self._behind = LagEstimator(window_s)
        self._end = end_ns  # media time at which a recording ends: all of it waits, and how fast it came says nothing
        self._last: int | None = None  # media time of the last packet
        self._run = 0  # the same without the jumps of the camera's clock, from 0 on
        self._idle = 0  # how long ingest has waited for this camera or held its packets back
        self._own: deque[int] = deque(maxlen=_READS)  # its own delays in the last reads
        self._rates = 1.0, 1.0, 1.0, 1.0  # how fast the camera's timestamps ran the last four times
        self._speed = _CATCH_UP
        self._hurry = _HURRY
        self._free = 0  # so many packets in a row were waited for and handed on at once
        self.hurried = False

    def on_packet(self, t_ask: int, t_wait: int, now: int, media: int) -> tuple[int, int]:
        """(lag, time to hand it on) of a packet that ingest asked for at ``t_ask`` and got ``now``; only from
        ``t_wait`` on it may have waited for the camera (all ns)."""
        self._own.append(t_wait - t_ask)
        wait = now - t_wait
        if wait < max(_WAITED_NS, _STARVED * max(self._own)):
            wait = 0
        step = 0 if self._last is None else media - self._last
        new = self._last is None or not -_CLOCK_BACK_NS <= step <= _CLOCK_STEP_NS  # the first packet, or another clock
        if self._last is None:
            self._piece = self._mark = now, 0  # the packet that began the piece, and that since which the speed is measured
            self._empty = now  # when surely nothing waited any more
            self._then = self._soon = now, 0  # a packet of at least _SPAN_NS ago, and the one that will be that next
            self._takes = 0.0  # how long it takes to hand on all that came after the first packet
        if new:
            step = 0
            self._behind.reset()
            self._out = now  # when the last packet was handed on
            self._minute = now
            self._low, self._high = math.inf, -math.inf  # least and largest of the least delays of the minutes so far
            self._least = self._surely = math.inf  # that of the running one, and what it was at least
            self.drift_ns = 0
        self._last = media
        self._run += step
        if new or wait:
            self._came = now  # what is read from here on came no earlier
        self._takes += step / self._speed
        if now - self._soon[0] > _SPAN_NS:
            self._then, self._soon = self._soon, (now, self._takes)
        # Sure: the last packets came one by one, or took longer to come than it takes to hand them on
        sure = wait and (self._free > 3 or now - self._then[0] > _SLOWER * (self._takes - self._then[1]))
        if sure or wait > _EMPTY_NS:
            self._empty = now
        took = now - self._mark[0]
        if self._empty == now and media >= self._end and took >= (_RATE_NS if sure else self._hurry[0][0]):
            # What was so twice in a row among the last four times. A packet that came late makes one rate too low and
            # the next one too high. That is little in a long time: what was measured over so long counts twice, and it
            # need not be sure that nothing waits. (On a busy host a read may also take long while much still waits. That
            # would measure the speed of this hand-over. Hence the bound, too.) While it is not known yet, 20 s will do,
            # and that counts once
            rate = round((self._run - self._mark[1]) / took, 2)
            older = took > _LONG_NS and _FAST < rate <= _OLDER  # or so it seems: older video at the start may be why
            twice = took > _LONG_NS and not older
            rates = self._rates = (*self._rates, rate, rate)[-4:] if twice else (*self._rates[1:], rate)
            fast = max(map(min, rates, rates[1:]))
            self._speed = min(_HURRY[-1][1], _CATCH_UP * fast) if fast > _FAST else _CATCH_UP
            again = (older or self._hurry is not _HURRY) and fast <= _FAST < max(rates[2:])  # not known yet
            seems = min(2, _CATCH_UP * max(rates[2:]))
            self._hurry = ((_AGAIN_NS, seems), (2 * _AGAIN_NS, 2), _HURRY[-1]) if again else _HURRY
            self._mark = now, self._run
        if wait >= _PIECE_NS or self._mark[0] == now:  # (when the speed is measured nothing waits, either)
            self._piece = now, self._run
        self._idle += wait
        lag = self._behind.update(now - self._idle, media)
        due = now
        if lag < _BACKLOG_NS:
            t, m = self._piece
            due, multiple = t + int((self._run - m) / self._speed), self._speed
            for after, faster in self._hurry:
                long = max(t, self._empty + after)
                if due >= long and multiple < faster and media >= self._end:  # (=: what begins a piece is hurried, too)
                    due, multiple = long + int((due - long) * multiple / faster), faster
            self.hurried = multiple > _CATCH_UP
            due = max(now, min(due, self._out + int(step / self._speed)))
        self._free = self._free + 1 if wait and due == now else 0
        self._idle += due - now
        self._out = due
        self._look_for_drift(now, media, lag)
        return lag, due

    def _look_for_drift(self, now: int, media: int, lag: int) -> None:
        if now - self._minute >= _MINUTE_NS:
            if self._low + _LATER_NS < self._surely < math.inf:
                self.drift_ns = int(self._surely - self._low)
            elif self._least < self._high - _EARLIER_NS:
                self.drift_ns = int(self._least - self._high)
            leeway = _DRIFT_SHARE * (now - self._minute)
            self._low, self._high = min(self._low, self._least) + leeway, max(self._high, self._least) - leeway
            self._minute, self._least, self._surely = now, math.inf, math.inf
        self._least = min(self._least, now - media)
        if lag < _BACKLOG_NS:  # (or else ingest itself may be why it is late)
            self._surely = min(self._surely, self._came - media)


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
    """One opened container. Iterate ``packets()`` to read video packets in decode order.

    ``untimed``: a camera format without timestamps (MJPEG over HTTP, a bare H.264 stream). FFmpeg
    numbers such pictures as if they came at 25 fps, whatever the camera sends, or not at all;
    ``packets()`` gives them their arrival time instead. ``time_base`` is the unit of the packets'
    timestamps, the stream's own or ``ARRIVAL_TIME_BASE``.

    ``limit_s``: the longest time without a picture, whatever else comes (``_ReadLimit``). ``t_wait``: since when
    (``time.monotonic_ns``) the last packet may have been waited for; None if it was there already.

    An HLS camera (``playlist``) is read ahead by a thread of its own, as players do. FFmpeg asks the server for a
    segment when it has given the last one away, or at best when it begins to. The answer takes time; and a reader
    that takes the pictures one by one, hardly faster than they were made (``PieceTiming``), would fall behind by
    it with every segment, until some have left the playlist unread.
    """

    def __init__(self, container, stream, probe: ProbeInfo, url: str, index: int, camera: bool = False,
                 limit_s: float = math.inf) -> None:
        self.container = container
        self.stream = stream
        self.rtsp = is_rtsp(url)  # not to be read from safe_url: a registered password may mask its scheme
        self.camera = camera or self.rtsp
        network = self.camera and not self.rtsp
        self.playlist = network and container.format.name.startswith("hls")
        self.untimed = network and bool(int(container.format.flags) & _NOTIMESTAMPS)
        self._set_probe(probe)
        self.time_base = ARRIVAL_TIME_BASE if self.untimed else stream.time_base
        self.safe_url = mask_url(url)
        self.index = index
        self._limit_s = limit_s
        self.t_wait: int | None = None
        self._stop = threading.Event()
        self._reader: threading.Thread | None = None

    def _set_probe(self, probe: ProbeInfo) -> None:
        self.probe = replace(probe, fps=None, time_base=ARRIVAL_TIME_BASE) if self.untimed else probe

    def update_probe(self) -> None:
        """Read the stream information again. A stream joined long before its next keyframe opens without
        a picture size; the size is known once that keyframe has been decoded."""
        self._set_probe(probe_stream(self.container, self.stream))

    def _read(self) -> Iterator[av.Packet]:
        packets, limit = (p for p in self.container.demux(self.stream) if p.size), _read_limit  # (PyAV's last is empty)
        limit.over = False
        while True:
            limit.looks, limit.end = 0, 0.0 if limit.over else time.monotonic() + self._limit_s
            try:
                packet = next(packets, None)
            except av.error.FFmpegError:  # (RTSP: 'Input/output error')
                if not limit.over:
                    raise
                packet = None
            finally:
                limit.end = math.inf
            if packet is None:
                if limit.over:  # (FFmpeg may first hand out what it still held, and then wait again, fail or end the stream)
                    raise TimeoutError(f"no picture for {self._limit_s:g} s")
                return
            self.t_wait = int(limit.second * 1e9) if limit.looks > 1 else None
            yield packet

    def _read_ahead(self) -> Iterator[av.Packet]:
        packets: queue.Queue = queue.Queue(_AHEAD)
        reader = threading.Thread(target=self._fill, args=(packets,), daemon=True,
                                  name=f"{threading.current_thread().name}-ahead")
        reader.start()  # (this may fail)
        self._reader = reader
        while True:
            try:
                item, self.t_wait = packets.get_nowait(), None
            except queue.Empty:
                self.t_wait = time.monotonic_ns()
                try:
                    item = packets.get(timeout=self._limit_s)
                except queue.Empty:
                    raise TimeoutError(f"no picture for {self._limit_s:g} s") from None
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def _fill(self, packets: queue.Queue) -> None:
        """Run in the thread that reads ahead: the packets, and then None or what ended them."""
        def put(item) -> None:
            while not self._stop.is_set():
                try:
                    return packets.put(item, timeout=0.1)
                except queue.Full:
                    pass

        _read_limit.stop, end = self._stop, None
        try:
            for packet in self.container.demux(self.stream):
                if packet.size:
                    put(packet)
        except Exception as exc:
            end = exc
        put(end)
        if self._stop.is_set():
            self._close()

    def packets(self, now_ns: Callable[[], int] = time.monotonic_ns) -> Iterator[av.Packet]:
        """The video packets; an untimed camera's with their arrival time as pts and dts."""
        if not self.untimed:
            yield from self._read_ahead() if self.playlist else self._read()
            return
        first_ns, ticks = None, -1
        for packet in self._read():
            now = now_ns()
            first_ns = now if first_ns is None else first_ns
            ticks = max(ticks + 1, int((now - first_ns) * ARRIVAL_TIME_BASE.denominator // 1_000_000_000))
            packet.time_base = ARRIVAL_TIME_BASE
            packet.pts = packet.dts = ticks
            packet.duration = 0
            yield packet

    def close(self) -> None:
        self._stop.set()
        if self._reader is not None:
            self._reader.join(_CLOSE_S)
            if self._reader.is_alive():  # nothing ends FFmpeg's wait for a name server; the thread closes it then
                return
        self._close()

    def _close(self) -> None:
        try:
            self.container.close()
        except Exception:  # pragma: no cover - closing a broken container
            pass


def _playlist_ended(address: str, limits: dict) -> bool:
    """True when the HLS playlist at ``address`` is closed: a recording, or a camera that has stopped."""
    text, deadline = "", time.monotonic() + limits["timeout"][0]
    try:
        for _ in range(2):  # a master playlist names the one to look at
            if not address.startswith(("http://", "https://")):
                return False  # a server must not choose a file of this computer
            data = bytearray()
            with av.open(address, format="data", **limits) as container:
                for packet in container.demux():
                    data += bytes(packet) if packet.size else b""
                    if len(data) > _PLAYLIST_BYTES or time.monotonic() > deadline:
                        return False  # it never ends
            text = data.decode("utf-8", "replace")
            variant = re.search(r"#EXT-X-STREAM-INF[^\n]*\n(?:#[^\n]*\n|\s)*([^#\s]\S*)", text)
            if variant is None:
                break
            address = urljoin(address, variant[1])
    except Exception:  # unknown: read it; an error of the camera shows there too
        return False
    return "#EXT-X-ENDLIST" in text


def open_segment(url: str, index: int, timeout_s: float = 5.0, camera: bool = False, ended_ok: bool = False,
                 quiet: threading.Event | None = None) -> Segment:
    """Open ``url`` and select its first video stream. Raises SourceError with a masked message.

    ``camera`` (always so for RTSP): the source is live, and ``timeout_s`` limits every wait for it. An
    HLS playlist that has ended is no live source: FFmpeg would start at its beginning, and pictures
    of long ago would pass for those of now. ``ended_ok`` opens it all the same.

    ``quiet``: set here once the camera has sent too few pictures for a look at its stream. With the same event
    its next connections begin without one.
    """
    quiet = threading.Event() if quiet is None else quiet
    segment, address, limits = _open(url, index, timeout_s, camera, quiet)
    # A playlist of the last few segments has no length; one of all segments has, also when it still grows: its text
    # says whether it has ended. A camera may come back after FFmpeg has read its old list and before we read the new
    # one. So a list that has not ended is opened again: this time between two such looks.
    looked = False
    while segment.playlist and not ended_ok and segment.container.duration is not None:
        if _playlist_ended(address, limits):
            segment.close()
            raise SourceError(f"open failed for {mask_url(url)}: the HLS playlist has ended (a recording, or a camera "
                              f"that has stopped)")
        if looked:
            break
        segment.close()
        segment, looked = _open(url, index, timeout_s, camera, quiet)[0], True
    return segment


def _is_mjpeg(container: av.container.InputContainer) -> bool:
    """MJPEG is not opened a second time. A multipart one opens with its first picture, and would wait for more of
    them with hardly any look; in its other forms the connection goes on after a look that was cut off. Nor is a
    codec that has no decoder here (PyAV gives it no codec context): a second look finds none either."""
    return any(s.codec_context is None or s.codec_context.name == "mjpeg" for s in container.streams.video[:1])


def _open(url: str, index: int, timeout_s: float, camera: bool, quiet: threading.Event) -> tuple[Segment, str, dict]:
    """``open_segment`` without the look at an HLS playlist; also the address and the limits given to FFmpeg."""
    timeout_us = str(int(timeout_s * 1_000_000))
    scheme, sep, rest = url.partition("://")
    address = scheme.lower() + sep + rest  # FFmpeg knows no 'RTSP://' or 'HTTP://'
    # FFmpeg's rw_timeout ends one wait for data. PyAV's limits end each of the two steps of an open and each
    # read, also one that gets a few bytes now and then or polls an HLS playlist that no longer grows: twice as
    # long, because that playlist may rightly stay as it is for some seconds. FFmpeg's look at the stream should
    # end before that limit: cut off by it, the connection counts as open but breaks soon after. But the look wants
    # 20 pictures to see how many come in a second, and counts analyzeduration at the rate that the camera states.
    # Many cameras send fewer pictures while nothing moves. Such a camera is opened again, with hardly any look. It
    # may refuse that for a while, until it has noticed that the first connection is gone.
    # max_ts_probe: raw H.264 has no timestamps, and FFmpeg would wait for the first one for 50 pictures.
    # merge_pmt_versions: an MPEG-TS whose encoder starts again may go on with other stream numbers. HLS hands
    # the options of seg_format_options on to its segments.
    analysis_us = str(int(min(_ANALYSIS_S, timeout_s) * 1_000_000))
    limits = {"options": {"rw_timeout": timeout_us, "analyzeduration": analysis_us, "max_ts_probe": "3",
                          "merge_pmt_versions": "1", "seg_format_options": "merge_pmt_versions=1"},
              "timeout": (2 * timeout_s, 2 * timeout_s)}
    try:
        if is_rtsp(url):
            container = av.open(
                address,
                options={"rtsp_transport": "tcp", "timeout": timeout_us},
                timeout=(timeout_s, timeout_s),
            )
        elif camera:
            if not quiet.is_set():
                began = time.monotonic()
                container = av.open(address, **limits)
                if time.monotonic() - began > 2 * timeout_s and not _is_mjpeg(container):
                    quiet.set()
                    container.close()
            if quiet.is_set():
                limits["options"].update(_GLANCE)
                container = av.open(address, **limits)
                if _is_mjpeg(container):  # the camera was set to MJPEG since
                    quiet.clear()
        else:
            container = av.open(_file_target(address if sep else url))
    except Exception as exc:  # av.error.* or OSError; the text may contain the URL with password
        raise SourceError(f"open failed for {mask_url(url)}: {type(exc).__name__}") from None
    if not container.streams.video:
        container.close()
        quiet.clear()
        raise SourceError(f"no video stream in {mask_url(url)}")
    stream = container.streams.video[0]
    if stream.codec_context is None:
        container.close()
        raise SourceError(f"no decoder for the video codec of {mask_url(url)}: set the camera to H.264, H.265 or MJPEG")
    segment = Segment(container, stream, probe_stream(container, stream), url, index, camera,
                      2 * timeout_s if camera or is_rtsp(url) else math.inf)
    return segment, address, limits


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


def _iter_camera(segment: Segment, clock: Clock, stop: threading.Event, lag_window_s: float,
                 seen: deque) -> Iterator[PacketItem]:
    """``iter_packets`` for a camera that is not RTSP (``PieceTiming``)."""
    tb = float(segment.time_base)
    # In us. An MP4 camera has a length too: of what FFmpeg had read when it opened. (Or rather the time at which that
    # ends: some go on counting from when they were switched on.) HLS has none, but begins with some segments, and
    # rightly so: they are treated like a recording. So is all that has a size: no camera knows its own
    length = math.inf if segment.playlist or segment.container.size else segment.container.duration
    start = segment.container.start_time or 0
    end_ns = 1000 * (length if length > start else start + length) if length else -math.inf
    timing = None if segment.untimed else PieceTiming(lag_window_s, end_ns)
    pts_ok = not segment.probe.has_b_frames
    # A new connection to an HLS camera starts a few segments back: what earlier ones have read is skipped, up
    # to the last keyframe that they read. A server that plays a recording again and again sends all of them
    # again after it, and one that was started again sends all of them now: it is not waited for.
    before, last = frozenset(seen), seen[-1] if seen else None
    old, passed = segment.playlist and bool(before), False
    told, t_ask = False, clock.now_ns()
    t_skip = t_ask + _SKIP_NS
    for packet in segment.packets(clock.now_ns):
        now = clock.now_ns()
        if stop.is_set():
            return
        old = old and now < t_skip  # also when no keyframe comes that would end it
        if segment.playlist and packet.is_keyframe:
            # The longer a connection lasts, the more often its MPEG-TS clock began again: FFmpeg counts on
            key = (None if packet.dts is None else packet.dts % _WRAP, zlib.crc32(packet))
            old = old and key in before and not passed
            passed = key == last
            if not old:
                seen.append(key)
        if old:
            t_ask = clock.now_ns()
            continue
        ts = packet.dts if packet.dts is not None else (packet.pts if pts_ok else None)
        lag_ns = 0
        if timing is not None and ts is not None:
            t_wait = now if segment.t_wait is None else segment.t_wait
            lag_ns, due = timing.on_packet(t_ask, t_wait, now, int(ts * tb * 1e9))
            if timing.drift_ns and not told:
                told = True
                late = timing.drift_ns > 0
                log.warning("%s: by now its pictures come %d s %s than their timestamps say: %s, or the timestamps are "
                            "wrong", segment.safe_url, abs(timing.drift_ns) // 1_000_000_000,
                            "later" if late else "earlier",
                            "the network is too slow for them" if late else "it is a recording")
            if due > now:
                if stop.wait((due - now) / 1e9):
                    return
                now = clock.now_ns()
        yield PacketItem(packet=packet, t_recv_ns=now - lag_ns, lag_ns=lag_ns, hurried=bool(timing and timing.hurried))
        t_ask = clock.now_ns()


def iter_packets(segment: Segment, clock: Clock, stop: threading.Event, pacing: str, pts_offset_s: float = 0.0,
                 lag_window_s: float = 30.0, seen: deque | None = None) -> Iterator[PacketItem]:
    """Yield the segment's video packets in decode order with their receive time.

    * RTSP: ``t_recv`` = read time minus the ingest lag (``LagEstimator`` on the DTS, or on the
      PTS for streams without B-frames), so a backlog in the socket buffer ages the frames
      instead of hiding behind a late read. With B-frames some of that lag is none of ingest
      (``BFrameLag``): ``lag_ns`` leaves it out, and ``early_ns`` has it.
    * Any other camera: the time it is handed on minus the time by which ingest itself is behind
      (``PieceTiming``), and just the former for pictures without timestamps (``Segment.untimed``). How
      old a picture was when it came is unknown. ``seen`` holds the keyframes that earlier connections
      to an HLS camera read, so that a new one does not repeat them.
    * File, ``realtime``: packets are paced to media time; ``t_recv`` = min(read time, due time),
      so a packet released late because ingest fell behind keeps the time the camera would have
      delivered it.
    * File, ``asap`` (video-clock mode): no waiting; ``t_recv`` = media time on the channel's
      VideoClock (PTS-derived, reproducible).
    """
    if segment.camera and not segment.rtsp:
        yield from _iter_camera(segment, clock, stop, lag_window_s, deque() if seen is None else seen)
        return
    tb = float(segment.stream.time_base)
    pacer = PacketPacer(clock, stop) if pacing == "realtime" and not segment.rtsp else None
    lag = LagEstimator(lag_window_s) if segment.rtsp and clock.live else None
    pts_ok_for_lag = not segment.probe.has_b_frames
    behind = None if lag is None or pts_ok_for_lag else BFrameLag(lag_window_s)
    last_pts = None
    for packet in segment.packets():
        if stop.is_set():
            return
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
                if behind is None and packet.pts is not None:
                    if last_pts is not None and packet.pts < last_pts:
                        # The camera was set to B-frames since the open: the DTS lie further before the PTS from here on
                        # (or its clock was set back, and the estimate starts anew just as well)
                        behind = BFrameLag(lag_window_s)
                        lag.reset()
                    last_pts = packet.pts
                by_dts = lag_ns = lag.update(now, int(lag_ts * tb * 1e9))
                if behind is not None and packet.pts is not None:
                    waited = 0 if segment.t_wait is None else now - segment.t_wait
                    lag_ns = behind.update(now, int(lag_ts * tb * 1e9), int(packet.pts * tb * 1e9), by_dts, waited)
                yield PacketItem(packet=packet, t_recv_ns=now - by_dts, lag_ns=lag_ns, early_ns=by_dts - lag_ns)
                continue
        yield PacketItem(packet=packet, t_recv_ns=now)
