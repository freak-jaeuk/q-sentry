"""Compressed-packet ring buffer (analysis 6.1, MUST-06 AC1 groundwork).

Keeps the last ``keep_s`` seconds of video packets plus the packets back to the keyframe that
starts that window, so that a clip can later be cut without re-encoding (``qsentry.media``).
Packets are stored as bytes; at 2-4 Mbps that is 2.5-5 MB per channel for 10 s.

Eviction rules:

* Time: drop everything before the newest keyframe at or before ``newest - keep_s``. Keyframe
  positions are kept in a side index, so a push costs amortised O(1).
* No keyframe at or before the horizon (a stream whose packets never carry the keyframe flag, or
  a GOP longer than the window): packets older than ``newest - (keep_s + max(min_force_gop_s,
  longest measured GOP))`` are dropped anyway and counted in ``forced_evictions``. Such a window
  cannot be cut into a clip without re-encoding; ``keyframe_in_window`` reports it.
* Timeline jump: a packet more than ``back_jump_s`` before, or more than ``forward_jump_s`` after,
  the newest retained timestamp (camera clock restart, timestamp wrap) clears the ring first
  and counts ``timeline_resets``, so one window never mixes two timelines.
* Bytes: ``max_bytes`` is a safety net (``overflow_evictions``).

A packet without a timestamp takes the newest timestamp seen before it. Packets at the start of a
timeline that arrive before any timestamp (the first RTSP packet carries none) take the first
timestamp that follows.

Threads: the channel thread pushes; another thread (the media worker, MUST-06) may read with
``copy_from`` or ``copy_timeline``. ``push``, ``clear``, ``snapshot`` and the copies hold one lock; a
copy holds it for one pass over the keyframe index plus a reference copy of the packets (a few
microseconds for 10 s). ``generation`` counts the times the ring was emptied (``clear`` on a
reconnect, or a timeline jump): a reader that noted it earlier can tell that the ring now holds
another timeline.

Closed timelines (MUST-13 AC2): emptying the ring closes its timeline (when it holds packets)
instead of dropping it. Up to
``MAX_CLOSED_TIMELINES`` closed generations stay readable with ``copy_timeline(generation, from_s)``,
so a request that refers to the old timeline gets the same packets whether it is handled before or
after the reset. A closed generation is dropped once the ring has advanced ``keep_s`` of media time
since it closed (summed over the timelines after it: the lead a request may have, as within one
timeline), when a fifth one closes, or first when the byte cap is reached (``max_bytes`` counts the
closed timelines too). Nothing else of a closed timeline changes.

Sample generations (contract K01): the channel runner calls ``mark_sample(seq, generation)`` once per
numbered sample, in increasing ``seq`` order, with the generation of the ring when the sample's
packet was pushed; the media worker asks ``generation_of(seq)`` which timeline a request
(``MediaRequest.seq``) refers to. The ring keeps one boundary entry per change of generation (at most
``_MAX_MARKS``, binary search); entries go with their dropped closed generation. ``generation_of``
is None when it does not know the sample (``seq`` None, nothing marked, ``seq`` above the last mark)
and -1 for a ``seq`` older than every entry kept (dropped with its timeline, or from before an
ingest-worker restart): -1 never equals a generation. Both methods take a small lock of their own,
never the ring lock, so neither waits for a copy.

Timeline first keyframe and GOP history (decision P2D-12): per generation the ring keeps
the time of the first keyframe entered into its keyframe index (``first_key_time``; a timed
keyframe's time, or the time an untimed keyframe is dated with; not the first pushed timestamp,
since packets before the first keyframe cannot start a clip) and a history of the longest interval
between consecutive timed keyframes, one entry (time of the keyframe that ended the interval, longest
interval so far) each time that maximum grows, at most ``_MAX_GOP_HISTORY`` entries (``gop_until``).
Both are reset when a generation starts, kept by its closed timeline and never evicted with the
packets, so a clip's GOP and the evicted part of its pre-roll depend on PTS only (MUST-13 AC2), unlike
``max_gop_s`` (the longest interval over all timelines so far, the forced-eviction bound). The media
worker reads both together with its copy (``copy_timeline_with_marks``, one hold of the ring lock).
"""

from __future__ import annotations

import bisect
import itertools
import threading
from collections import deque
from dataclasses import dataclass, field

MAX_CLOSED_TIMELINES = 4  # closed generations kept readable (contract K01; a proposal value)
_MAX_MARKS = 64  # boundary entries of mark_sample (older samples then read -1)
_MAX_GOP_HISTORY = 64  # GOP history entries per generation (growth beyond is not recorded)


@dataclass(frozen=True, slots=True)
class RingPacket:
    pts: int | None
    dts: int | None
    pts_s: float | None
    keyframe: bool
    data: bytes
    t_recv_ns: int
    # Version of the stream parameters (codec, extradata, size, time base) the packet belongs to;
    # the channel runner takes it from qsentry.media.StreamParamsRegistry. 0 when unused.
    params_version: int = 0


class PacketRing:
    def __init__(self, keep_s: float, max_bytes: int = 64 * 1024 * 1024, *, min_force_gop_s: float = 10.0,
                 back_jump_s: float = 1.0, forward_jump_s: float = 5.0) -> None:
        self.keep_s = float(keep_s)
        self.max_bytes = int(max_bytes)
        self.min_force_gop_s = float(min_force_gop_s)
        self.back_jump_s = float(back_jump_s)
        self.forward_jump_s = float(forward_jump_s)
        self._packets: deque[RingPacket] = deque()
        self._times: deque[float | None] = deque()  # effective time of each packet (see module doc)
        self._first_index = 0  # running index of self._packets[0]
        self._next_index = 0
        self._keyframes: deque[tuple[int, float]] = deque()  # (running index, time) of keyframes in the ring
        self._untimed_head = 0  # leading packets that arrived before the first timestamp
        self._untimed_keys: list[int] = []
        self._bytes = 0
        self._newest_s: float | None = None
        self._last_key_s: float | None = None
        self.max_gop_s = 0.0  # longest keyframe interval seen within one timeline
        self.evicted_packets = 0
        self.overflow_evictions = 0
        self.forced_evictions = 0
        self.timeline_resets = 0
        self.generation = 0  # times the ring was emptied (clear or timeline reset)
        self.closed_dropped = 0  # closed timelines dropped (lead, count or byte cap)
        self._closed: deque[_Closed] = deque()  # oldest first
        self._closed_bytes = 0
        self._first_s: float | None = None  # first timestamp of the current timeline
        self._first_key_s: float | None = None  # first keyframe time of the current timeline (P2D-12)
        self._gop_history: list[tuple[float, float]] = []  # (keyframe time, longest interval so far)
        self._advanced_s = 0.0  # media time covered by the timelines closed so far
        self._lock = threading.Lock()
        self._marks_lock = threading.Lock()
        self._mark_seqs: list[int] = []  # first seq of each run of one generation
        self._mark_gens: list[int] = []
        self._last_mark: int | None = None

    def __len__(self) -> int:
        return len(self._packets)

    @property
    def nbytes(self) -> int:
        return self._bytes

    @property
    def span_s(self) -> float:
        with self._lock:
            times = [p.pts_s for p in self._packets if p.pts_s is not None]
        return (max(times) - min(times)) if len(times) >= 2 else 0.0

    @property
    def keyframe_in_window(self) -> bool:
        """True if the ring holds a keyframe, i.e. its content can be cut into a clip."""
        return bool(self._keyframes) or bool(self._untimed_keys)

    def clear(self) -> None:
        with self._lock:
            self._clear("clear")

    def _clear(self, ended_by: str) -> None:
        """Empty the ring: its timeline becomes a closed one (``ended_by``: 'clear' or 'jump')."""
        if self._packets:
            self._advanced_s += self._span()
            self._closed.append(_Closed(self.generation, self._packets, self._first_index, self._keyframes,
                                        list(self._untimed_keys), self._bytes, ended_by, self._advanced_s,
                                        self._first_key_s, self._gop_history))
            self._closed_bytes += self._bytes
            self._packets = deque()
            self._keyframes = deque()
            while len(self._closed) > MAX_CLOSED_TIMELINES:
                self._drop_closed()
        self.generation += 1
        self._times.clear()
        self._keyframes.clear()
        self._untimed_keys.clear()
        self._untimed_head = 0
        self._first_index = self._next_index
        self._bytes = 0
        self._newest_s = None
        self._last_key_s = None
        self._first_s = None
        self._first_key_s = None
        self._gop_history = []

    def _span(self) -> float:
        """Media time the current timeline has advanced since its first timestamp."""
        if self._newest_s is None or self._first_s is None:
            return 0.0
        return max(0.0, self._newest_s - self._first_s)

    def _drop_closed(self) -> None:
        old = self._closed.popleft()
        self._closed_bytes -= old.nbytes
        self.closed_dropped += 1
        with self._marks_lock:  # boundary entries go with their timeline (seqs before read -1)
            while len(self._mark_gens) > 1 and self._mark_gens[0] <= old.generation:
                del self._mark_seqs[0]
                del self._mark_gens[0]

    def push(self, packet: RingPacket) -> None:
        if self.keep_s <= 0:
            return
        with self._lock:
            self._push(packet)

    def _push(self, packet: RingPacket) -> None:
        t = packet.pts_s
        if t is not None and self._newest_s is not None and (
                t < self._newest_s - self.back_jump_s or t > self._newest_s + self.forward_jump_s):
            self._clear("jump")
            self.timeline_resets += 1
        index = self._next_index
        self._next_index += 1
        self._packets.append(packet)
        self._times.append(t if t is not None else self._newest_s)
        self._bytes += len(packet.data)
        if t is None:
            if self._newest_s is None:
                self._untimed_head += 1
                if packet.keyframe:
                    self._untimed_keys.append(index)
            elif packet.keyframe:
                self._keyframes.append((index, self._newest_s))
                if self._first_key_s is None:
                    self._first_key_s = self._newest_s
        else:
            if self._untimed_head:  # the first timestamp of this timeline: date the packets before it
                for i in range(self._untimed_head):
                    self._times[i] = t
                self._keyframes.extend((k, t) for k in self._untimed_keys)
                if self._untimed_keys and self._first_key_s is None:
                    self._first_key_s = t
                self._untimed_head = 0
                self._untimed_keys.clear()
            if self._first_s is None:
                self._first_s = t
            if self._newest_s is None or t > self._newest_s:
                self._newest_s = t
            if packet.keyframe:
                if self._last_key_s is not None and t > self._last_key_s:
                    gop = t - self._last_key_s
                    self.max_gop_s = max(self.max_gop_s, gop)
                    hist = self._gop_history
                    if (not hist or gop > hist[-1][1]) and len(hist) < _MAX_GOP_HISTORY:
                        hist.append((t, gop))
                self._last_key_s = t
                self._keyframes.append((index, t))
                if self._first_key_s is None:
                    self._first_key_s = t
        self._evict()

    def _pop_left(self) -> None:
        old = self._packets.popleft()
        self._times.popleft()
        self._first_index += 1
        self._bytes -= len(old.data)
        self.evicted_packets += 1
        if self._untimed_head:
            self._untimed_head -= 1
            if self._untimed_keys and self._untimed_keys[0] < self._first_index:
                self._untimed_keys.pop(0)
        while self._keyframes and self._keyframes[0][0] < self._first_index:
            self._keyframes.popleft()

    def _evict(self) -> None:
        if self._newest_s is not None:
            horizon = self._newest_s - self.keep_s
            kf = self._keyframes
            # Keep only the newest keyframe at or before the horizon at the front of the index.
            while len(kf) >= 2 and kf[1][1] <= horizon:
                kf.popleft()
            if kf and kf[0][1] <= horizon:
                cut = kf[0][0]
                while self._first_index < cut:
                    self._pop_left()
            else:
                bound = self._newest_s - (self.keep_s + max(self.min_force_gop_s, self.max_gop_s))
                while len(self._packets) > 1 and self._times[0] is not None and self._times[0] < bound:
                    self._pop_left()
                    self.forced_evictions += 1
        if self._closed:  # closed timelines: dropped once the ring advanced keep_s since they closed
            advanced = self._advanced_s + self._span()
            while self._closed and advanced - self._closed[0].advanced_s >= self.keep_s:
                self._drop_closed()
        # Byte cap: a safety net for streams with very long GOPs or bad timestamps. Closed
        # timelines count and go first.
        while self._closed and self._bytes + self._closed_bytes > self.max_bytes:
            self._drop_closed()
        while self._bytes > self.max_bytes and len(self._packets) > 1:
            self._pop_left()
            self.overflow_evictions += 1

    def mark_sample(self, seq: int, generation: int | None = None) -> None:
        """Channel thread: sample ``seq`` belongs to ring generation ``generation`` (None: the current
        one). Called once per numbered sample, in increasing ``seq`` order (a ``seq`` at or below the
        last mark is ignored). O(1); takes only the small marks lock."""
        gen = self.generation if generation is None else int(generation)
        seq = int(seq)
        with self._marks_lock:
            if self._last_mark is not None and seq <= self._last_mark:
                return
            if not self._mark_gens or self._mark_gens[-1] != gen:
                self._mark_seqs.append(seq)
                self._mark_gens.append(gen)
                if len(self._mark_seqs) > _MAX_MARKS:
                    del self._mark_seqs[0]
                    del self._mark_gens[0]
            self._last_mark = seq

    def generation_of(self, seq: int | None) -> int | None:
        """Any thread: the ring generation recorded for sample ``seq`` (by ``mark_sample``). None when
        unknown (``seq`` None, nothing marked yet, or ``seq`` above the last mark): the caller keeps
        its old check. -1 for a ``seq`` older than every entry still kept (a timeline this ring no
        longer holds, or never held, e.g. from before an ingest-worker restart): it never equals a
        generation. Never waits for the ring lock."""
        if seq is None:
            return None
        seq = int(seq)
        with self._marks_lock:
            if self._last_mark is None or seq > self._last_mark:
                return None
            i = bisect.bisect_right(self._mark_seqs, seq)
            return self._mark_gens[i - 1] if i else -1

    def first_key_time(self, generation: int | None = None) -> float | None:
        """The time of the first keyframe of the timeline ``generation`` (None: the current one), also
        after it was evicted or the timeline closed (P2D-12); None when the ring does not hold
        that generation or it has no keyframe yet."""
        with self._lock:
            tl = self._timeline_marks(generation)
        return None if tl is None else tl[0]

    def gop_until(self, generation: int | None, t_s: float) -> float | None:
        """The longest interval between consecutive timed keyframes of the timeline ``generation``
        (None: the current one) among its keyframes at or before ``t_s`` (1e-6 s tolerance), as the
        ring measured them when they arrived, evicted ones included (P2D-12). None before the
        timeline's second timed keyframe, or when the ring does not hold that generation."""
        with self._lock:
            tl = self._timeline_marks(generation)
            history = () if tl is None else tuple(tl[1])
        return _gop_until(history, t_s)

    def _timeline_marks(self, generation: int | None) -> tuple[float | None, list] | None:
        """(first keyframe time, GOP history) of a generation the ring holds (caller holds the lock)."""
        if generation is None or generation == self.generation:
            return self._first_key_s, self._gop_history
        for old in self._closed:
            if old.generation == generation:
                return old.first_key_s, old.gop_history
        return None

    def copy_from(self, from_s: float | None = None) -> list[RingPacket]:
        """Copy for a reader on another thread (the media worker): the packets from the newest
        keyframe at or before ``from_s`` to the newest packet, in arrival (decode) order.

        Without a keyframe at or before ``from_s`` the copy starts at the oldest keyframe (the
        caller sees the shortfall from the first packet's time); ``from_s=None`` also starts there.
        ``[]`` when the ring holds no keyframe. While no packet of the timeline carried a timestamp
        yet, the copy starts at the oldest keyframe of that untimed head."""
        with self._lock:
            return _copy(self._packets, self._first_index, self._keyframes, self._untimed_keys, from_s)

    def copy_timeline(self, generation: int | None, from_s: float | None = None
                      ) -> tuple[list[RingPacket], str | None] | None:
        """``copy_from`` on the timeline of ``generation`` (None: the current one), atomically with
        the check which timeline that is: ``(packets, None)`` for the current timeline, ``(packets,
        ended_by)`` for a closed one ('clear': the ring was cleared, a reconnect; 'jump': a timeline
        jump in ``push``), whose packets end there. None when the ring no longer holds it."""
        with self._lock:
            return self._copy_timeline(generation, from_s)

    def copy_timeline_with_marks(self, generation: int | None, from_s: float | None, t_s: float
                                 ) -> tuple[list[RingPacket], str | None, float | None, float | None] | None:
        """``copy_timeline`` together with that timeline's ``first_key_time`` and ``gop_until(t_s)``,
        all read under one hold of the ring lock: ``(packets, ended_by, first_key_s, gop_s)``, or None
        when the ring no longer holds the timeline. A clip's values then never depend on a closed
        timeline dropped between separate calls (the byte cap, more closings, keep_s), so a
        video-clock clip line depends on PTS only."""
        with self._lock:
            got = self._copy_timeline(generation, from_s)
            if got is None:
                return None
            first_key, history = self._timeline_marks(generation)  # held: the copy just found it
            history = tuple(history)
        return got[0], got[1], first_key, _gop_until(history, t_s)

    def _copy_timeline(self, generation: int | None, from_s: float | None
                       ) -> tuple[list[RingPacket], str | None] | None:
        """``copy_timeline`` with the ring lock held by the caller."""
        if generation is None or generation == self.generation:
            return _copy(self._packets, self._first_index, self._keyframes, self._untimed_keys, from_s), None
        for old in self._closed:
            if old.generation == generation:
                return _copy(old.packets, old.first_index, old.keyframes, old.untimed_keys, from_s), old.ended_by
        return None

    def snapshot(self, from_s: float | None = None) -> list[RingPacket]:
        """Packets from the last keyframe at or before ``from_s`` (all packets if None)."""
        with self._lock:
            packets = list(self._packets)
        if from_s is None:
            return packets
        start = 0
        for i, p in enumerate(packets):
            if p.pts_s is not None and p.pts_s > from_s:
                break
            if p.keyframe:
                start = i
        return packets[start:]


@dataclass(slots=True)
class _Closed:
    """A timeline the ring was emptied of, kept read-only for requests that refer to it."""

    generation: int
    packets: deque
    first_index: int  # running index of packets[0]
    keyframes: deque  # (running index, time)
    untimed_keys: list
    nbytes: int
    ended_by: str  # 'clear' or 'jump'
    advanced_s: float  # the ring's media-time total when it closed (``PacketRing._advanced_s``)
    first_key_s: float | None = None  # time of the timeline's first keyframe (P2D-12)
    gop_history: list = field(default_factory=list)  # (keyframe time, longest interval so far) (P2D-12)


def _gop_until(history, t_s: float) -> float | None:
    """The longest GOP of a timeline's history among the entries at or before ``t_s`` (1e-6 s)."""
    best = None
    for t, gop in history:  # at most _MAX_GOP_HISTORY entries; the maxima grow with them
        if t <= t_s + 1e-6 and (best is None or gop > best):
            best = gop
    return best


def _copy(packets: deque, first_index: int, keyframes: deque, untimed_keys: list,
          from_s: float | None) -> list[RingPacket]:
    """The copy rule of ``PacketRing.copy_from`` on one timeline (caller holds the ring lock)."""
    if untimed_keys:  # nothing in the timeline is timed yet
        start = untimed_keys[0]
    elif keyframes:
        start = keyframes[0][0]
        if from_s is not None:
            for index, t in keyframes:
                if t is not None and t > from_s:
                    break
                start = index
    else:
        return []
    return list(itertools.islice(packets, start - first_index, None))
