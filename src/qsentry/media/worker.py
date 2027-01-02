"""Media worker: snapshots and clips from the packet rings of one process (MUST-06 AC1-AC3, AC5;
analysis 6.1 qs-ingest; design 10장 7 option B). Implements ``MediaService``
(``common/event_types.py``).

One worker per process that owns packet rings: the single-process pipeline, or each ingest worker
process in the multi-process layout (the inference process then forwards requests to the worker
that owns the channel).

Threads
-------
* ``request``, ``poll_results``, ``stats``: any thread. ``request`` returns True when it accepted the
  request (exactly one final result follows) and otherwise a falsy ``MediaRefusal`` (never raises):
  ``CLOSED`` (closing), ``INVALID`` (not a ``MediaKind``), ``OFF`` (the kind is switched off),
  ``UNKNOWN_CHANNEL``, ``FULL``. In live mode it never blocks: ``FULL`` when the queue
  (``queue_size``) is full or the channel already has its share of it queued,
  ``max(2, queue_size // registered channels)``, so one channel's burst cannot take the slots of
  another channel's first alarm. FULL is the one retryable refusal (``RETRYABLE_REFUSALS``). In
  video-clock mode it waits for room instead (below).
* ``tap(channel_idx, packet, params_version)``: the channel thread, right after every ring push,
  with the same packet object, after ``push`` returned (never under the ring lock: in video-clock
  mode ``tap`` may wait for the media thread, which needs that lock for its copies).
  With no clip recording on the channel it returns after one dict lookup and two attribute reads.
  Otherwise it appends the packet to the bounded buffer of each clip of the channel; in live mode
  a full buffer ends that clip (TRUNCATED, ``buffer_overflows``) instead of blocking.
* ``end_stream(channel_idx)``: the channel thread, when its timeline ends (a camera segment ends
  before a reconnect, a file that does not loop ends). Clips of the channel end TRUNCATED.
* the media thread: decoding, muxing and all disk I/O, and in live mode the ring copies. Nothing
  here blocks a channel thread or the emit thread on the disk (MUST-06 AC5).

Handling order: video-clock mode handles requests in arrival order (FIFO), so no outcome depends on
the order. Live mode keeps one queue per channel and kind and serves them round-robin over the
channels, snapshots before clips (a snapshot is the quick evidence; a clip start is cheap and its
pre-roll has the ring margin). ``stats()`` reports ``queued_by_channel`` and ``refused_by_channel``
(FULL refusals; both sparse ``{channel_id: int}``) and, in live mode, ``request_wait_ms`` (``n``,
``p95`` of the last 1024, ``max`` since start): from ``request`` to the request's first result (a
snapshot's final result, a clip's GENERATING or its final result when it ends before).

Timelines: a request refers to one timeline of its channel's ring, the ring ``generation`` (how
often the ring was emptied: a camera's reconnect, a timeline jump). ``request`` resolves it on the
caller's thread: ``ring.generation_of(req.seq)`` (``MediaRequest.seq`` names the alarm's evidence
sample, which the channel runner marked with the generation of its packet), or the generation the
ring has at that moment when that is unknown (no ``seq``, or not marked). The request is then cut
from that timeline: from the ring when it is still the current one, else from the closed timeline
the ring keeps for that generation (``PacketRing.copy_timeline``), whose clip ends TRUNCATED where
the timeline ended ("timeline discontinuity" after a jump, "stream ended" after a reconnect), as it
would have if handled before. A request whose timeline the ring no longer holds is FAILED ("stream
restarted since the request (packet ring cleared)", ``stale_requests``): evidence is never cut from
another timeline, even where its media times overlap the request's. Live mode uses the same rule.

Snapshot: copy the ring from the keyframe at or before ``t_s`` (``PacketRing.copy_timeline``), decode
to the target frame with the parameters of that segment (``snapshot.py``), draw the boxes, encode
the JPEG and write it atomically. A target older than the ring's oldest keyframe is FAILED
("target no longer in the packet ring"). When no frame decodes from that keyframe (a damaged packet
that the demuxer flagged as a keyframe), the decode is retried once from the keyframe before it in
the same segment: the copy, taken at the same moment, also holds that GOP.

Clip: register the clip's buffer on the channel first, then copy the ring from the keyframe at or
before ``t_s - pre_s``; packets that reach the buffer and are also in the copy are recognised by
identity and skipped, so the pre-roll and the live post-roll join without a gap or a duplicate.
The pre-roll starts at the newest keyframe with a timestamp at or before ``t_s - pre_s`` within the
segment (parameter version) of ``t_s``; when the ring does not reach that far it starts at the
oldest such keyframe and ``detail.shortfall_s`` says by how much. A shortfall never changes the
clip's state (decision P2D-12): ``detail.gop_s`` (the timeline's longest keyframe interval among its
keyframes at or before ``t_s``, from the ring's GOP history, ``PacketRing.gop_until``; None in the
timeline's first GOP or for a ring without the history) and ``detail.preroll_within_gop`` say whether
the pre-roll met MUST-06 AC2 (±1 GOP). Only the evicted part counts: ``max(0, first keyframe of the
clip - max(t_s - pre_s, the timeline's first keyframe))`` (``PacketRing.first_key_time``; media before
the timeline's first keyframe never existed or cannot be decoded); ``preroll_within_gop`` is True when
nothing was evicted, else None without a GOP, else ``evicted <= gop_s``. Both are read on the
request's timeline together with its ring copy, under one hold of the ring lock
(``PacketRing.copy_timeline_with_marks``; in video-clock mode on the requesting thread), and are in
the GENERATING and the final line alike. Counters: ``preroll_shortfalls`` counts clips with an
evicted part, ``preroll_shortfalls_stream_start`` clips with a shortfall whose requested start lies
before the timeline's first keyframe, i.e. before both that keyframe and the clip's own (a clip may
count in both). A ring without ``first_key_time`` counts the whole shortfall as evicted and no
stream start. The first packet of an RTSP
session, a keyframe, carries no timestamp: when such a keyframe leads the segment, the clip starts
with a copy of it dated one frame before the first picture shown after it (``_dated_keyframe``),
so an alarm in the first GOP of a session gets its clip. A clip whose first keyframe is
after ``t_s`` would miss the alarm moment: it is FAILED ("alarm time no longer in the packet ring"),
like the snapshot. GENERATING is reported once the packets before ``t_s`` are written. The clip is
COMPLETE at the first packet whose decode time (DTS, else PTS) reaches ``t_s + post_s`` (that packet
is not written; with B-frames every frame shown before the end is kept). It ends TRUNCATED, keeping
what was written, when the stream parameters change (another version with other bitstream
parameters), the timeline jumps (back more than 1 s or forward more than 5 s, like the ring), the
stream ends, its buffer overflows (live) or the worker closes. Errors (ENOSPC, EIO, muxer) end it
FAILED and remove the file. A malformed mp4 packet (a NAL length past its end: a damaged packet, or
the partial last packet of a cut file) is skipped and counted in ``detail.malformed_packets``; only
a malformed first keyframe fails the clip.

Video-clock mode (``live=False``, MUST-13 AC2): results depend on PTS only. ``request`` takes the
ring copy on the caller's thread, before it waits for queue room, and registers the clip's buffer
there, so what a request is cut from does not depend on how long it waited in the queue or how far
ingest got meanwhile. ``request`` waits for queue space and ``tap`` waits for buffer space instead of
refusing or truncating (bounded by ``video_wait_s``; a waiting ``request`` returns CLOSED promptly
once ``close`` was called), results carry no wall time or timings, no media index is written
(retention then uses the files' mtime), and ``close`` processes every queued request. A clip and a
snapshot are reproducible as long as the ring still holds their packets when ``request`` is called:
size the ring for the lead of ingest over the emit thread (design note).

Overlapping clips: a clip request is SKIPPED when ``max_active_clips_per_channel`` clips of the
channel accepted earlier on the same timeline (generation) still record at its ``t_s``, by media
time, so the decision is the same in every run. A clip that ended FAILED no longer counts; one that
ended TRUNCATED counts only up to the media time it covers.
"""

from __future__ import annotations

import bisect
import hashlib
import itertools
import logging
import math
import re
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import av

from ..common.event_types import MediaKind, MediaRefusal, MediaRequest, MediaResult, MediaState
from ..common.masking import mask_text, masked_userinfo_spans, safe_exc, userinfo_spans
from . import bitstream
from .clip import ClipError, ClipWriter
from .config import MediaConfig
from .params import StreamParams
from .snapshot import NoDecodableFrame, SnapshotError, make_snapshot
from .storage import MediaIndex, MediaStore
from .timeline import TimelineTicks

log = logging.getLogger(__name__)

BACK_JUMP_S = 1.0  # timeline discontinuity limits, as in PacketRing
FORWARD_JUMP_S = 5.0
_WARN_INTERVAL_NS = 60_000_000_000
_SNAPSHOT_EXT = (".jpg", ".jpeg")
_CLIP_EXT = (".mp4",)
_STALE = "stream restarted since the request (packet ring cleared)"
_TIMELINE_END = {"jump": "timeline discontinuity", "clear": "stream ended"}  # clip end of a closed timeline
_MAX_WINDOWS = 256  # clip windows remembered per channel
_MAX_REORDER = 16  # pictures a decoder may hold back for reordering (H.264's largest picture buffer)
_WAIT_SAMPLES = 1024  # live request waits kept for the p95


class _End:
    __slots__ = ("reason",)

    def __init__(self, reason: str) -> None:
        self.reason = reason


class _ClipBuffer:
    """Packets handed from a channel thread to one clip job (bounded)."""

    __slots__ = ("_cond", "_items", "_cap", "_wait_s", "overflowed", "closed")

    def __init__(self, capacity: int, wait_s: float | None) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._items: deque = deque()
        self._cap = int(capacity)
        self._wait_s = wait_s  # None: never wait (live mode)
        self.overflowed = False
        self.closed = False

    def put(self, packet, version: int) -> None:
        with self._cond:
            if self.closed or self.overflowed:
                return
            if len(self._items) >= self._cap and self._wait_s:
                deadline = time.monotonic() + self._wait_s
                while len(self._items) >= self._cap and not self.closed:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    self._cond.wait(min(left, 0.5))
                if self.closed:
                    return
            if len(self._items) >= self._cap:
                self.overflowed = True
                return
            self._items.append((packet, version))

    def end(self, reason: str) -> None:
        with self._cond:
            # After an overflow the clip ends for that reason: an end marker queued behind it would
            # be taken first and hide the overflow (reason and buffer_overflows).
            if not self.closed and not self.overflowed:
                self._items.append(_End(reason))

    def drain(self) -> list:
        with self._cond:
            items = list(self._items)
            self._items.clear()
            self._cond.notify_all()
        return items

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._items.clear()
            self._cond.notify_all()


@dataclass(slots=True, eq=False)
class _Window:
    """Media-time window of an accepted clip, on the timeline (generation) it was checked against."""

    start: float  # t_s
    end: float  # t_s + post_s; the covered end once the clip ended TRUNCATED
    generation: int | None


@dataclass(slots=True)
class _Channel:
    idx: int
    channel_id: str
    ring: Any  # PacketRing (copy_timeline or copy_from, keep_s, generation, generation_of)
    params_of: Callable[[int], StreamParams | None]
    lock: threading.Lock = field(default_factory=threading.Lock)
    writers: tuple = ()  # _ClipBuffer of recording clips; replaced, never mutated (tap reads it unlocked)
    ended: bool = False  # end_stream() seen and no packet since
    windows: deque = field(default_factory=deque)  # _Window of accepted clips, oldest first (media thread)


@dataclass(slots=True)
class _Item:
    """One accepted request with the timeline it was checked against and, once taken, its ring copy."""

    req: MediaRequest
    kind: MediaKind
    ch: _Channel
    generation: int | None  # resolved by request() (None: a ring without generations)
    t_req: float  # monotonic time of the request() call (live request_wait_ms)
    copied: bool = False  # the copy was taken (video-clock mode: by request())
    packets: list | None = None  # the copy; None once copied: the ring no longer holds the timeline
    ended_by: str | None = None  # the copy is of a closed timeline: how it ended ('jump', 'clear')
    snap_start: int = 0  # snapshot: index of the keyframe at or before t_s (the GOP before it comes first)
    buf: _ClipBuffer | None = None  # clip: registered before the copy (current timeline only)
    ended: bool = False  # clip: end_stream() seen, and no packet since, when buf was registered
    first_key_s: float | None = None  # clip: first keyframe time of the request's timeline (P2D-12)
    gop_s: float | None = None  # clip: the timeline's longest keyframe interval up to t_s (P2D-12)


class _RequestQueue:
    """Accepted requests not yet handled. Video-clock mode: one FIFO. Live mode: one FIFO per channel
    and kind, served round-robin over the channels, snapshots before clips."""

    def __init__(self, fair: bool) -> None:
        self.fair = fair
        self._fifo: deque[_Item] = deque()
        self._lanes = {MediaKind.SNAPSHOT: OrderedDict(), MediaKind.CLIP: OrderedDict()}  # idx -> deque
        self._n = 0
        self.per_channel: dict[int, int] = {}  # queued requests per channel index

    def __len__(self) -> int:
        return self._n

    def queued(self, idx: int) -> int:
        return self.per_channel.get(idx, 0)

    def append(self, item: _Item) -> None:
        idx = item.ch.idx
        if self.fair:
            lanes = self._lanes[item.kind]
            lane = lanes.get(idx)
            if lane is None:
                lane = lanes[idx] = deque()  # a channel new to the rotation goes last
            lane.append(item)
        else:
            self._fifo.append(item)
        self._n += 1
        self.per_channel[idx] = self.per_channel.get(idx, 0) + 1

    def popleft(self) -> _Item | None:
        if not self._n:
            return None
        if self.fair:
            lanes = self._lanes[MediaKind.SNAPSHOT] or self._lanes[MediaKind.CLIP]
            idx, lane = next(iter(lanes.items()))
            item = lane.popleft()
            if lane:
                lanes.move_to_end(idx)  # the other channels come first next time
            else:
                del lanes[idx]
        else:
            item = self._fifo.popleft()
        self._n -= 1
        idx = item.ch.idx
        left = self.per_channel[idx] - 1
        if left:
            self.per_channel[idx] = left
        else:
            del self.per_channel[idx]
        return item

    def drain(self) -> list[_Item]:
        out = []
        while self._n:
            out.append(self.popleft())
        return out


@dataclass(slots=True)
class _ClipJob:
    req: MediaRequest
    ch: _Channel
    buf: _ClipBuffer | None  # None for a closed timeline (no packet of it will come)
    writer: ClipWriter | None
    params: StreamParams
    version: int
    ticks: TimelineTicks
    start_t: float
    end_s: float
    base: dict  # detail values known at start (requested window, shortfall)
    window: _Window | None = None
    dedupe: set | None = None  # ids of the ring copy, until the first buffered packet not in it
    copy: list | None = None  # keeps the copied packets (and so their ids) alive while dedupe runs
    max_pts_s: float | None = None
    generating: bool = False
    cpu_s: float = 0.0


@dataclass(slots=True)
class MediaStats:
    requests: int = 0
    refused_full: int = 0
    refused_unknown_channel: int = 0
    refused_disabled: int = 0
    refused_closed: int = 0
    refused_invalid: int = 0
    stale_requests: int = 0
    snapshots_complete: int = 0
    snapshots_failed: int = 0
    clips_generating: int = 0
    clips_complete: int = 0
    clips_truncated: int = 0
    clips_failed: int = 0
    skipped_watermark: int = 0
    skipped_overlap: int = 0
    skipped_ring_disabled: int = 0
    skipped_shutdown: int = 0
    buffer_overflows: int = 0
    preroll_shortfalls: int = 0  # clips with an evicted part of the pre-roll (P2D-12: evictions only)
    preroll_shortfalls_stream_start: int = 0  # clips with a shortfall whose requested start lies before
    # the timeline's first keyframe and the clip's own (P2D-12; a clip may also count in the line above)
    partial_files_left: int = 0
    bytes_written: int = 0
    snapshot_wall_ms_sum: float = 0.0
    snapshot_wall_ms_max: float = 0.0
    snapshot_cpu_ms_sum: float = 0.0
    snapshot_cpu_ms_max: float = 0.0
    clip_cpu_ms_sum: float = 0.0
    ring_copy_ms_max: float = 0.0
    last_error: str | None = None


class MediaWorker:
    def __init__(self, cfg: MediaConfig, root: Path | str, *, live: bool,
                 wall_ns: Callable[[], int] | None = time.time_ns, video_wait_s: float = 120.0) -> None:
        self.cfg = cfg
        self.live = bool(live)
        self.root = Path(root)
        self._root_built = _absolute(self.root)  # a spelling of the root in error texts (``_err``)
        self.store = MediaStore(self.root, min_free_mb=cfg.min_free_mb, fsync=cfg.fsync)
        self.index = MediaIndex(self.root, fsync=cfg.fsync)
        self._wall_ns = wall_ns if self.live else None  # video-clock mode records no wall time
        self._video_wait_s = None if self.live else float(video_wait_s)
        self._channels: dict[int, _Channel] = {}
        self._cond = threading.Condition()
        self._queue = _RequestQueue(fair=self.live)  # under _cond
        self._refused_by_channel: dict[str, int] = {}  # FULL refusals per channel id (under _cond)
        self._results: list[MediaResult] = []
        self._results_lock = threading.Lock()
        self._waits: deque[float] = deque(maxlen=_WAIT_SAMPLES)  # live: request to first result, ms
        self._waits_n = 0
        self._waits_max: float | None = None
        self._waits_lock = threading.Lock()
        self._jobs: list[_ClipJob] = []  # media thread only
        self._busy_paths: set[str] = set()  # media thread only
        self._closing = False
        self._closed = False
        self._close_deadline: float | None = None
        self._thread = threading.Thread(target=self._run, name="media", daemon=True)
        self._started = False
        self._idle = threading.Event()
        self._idle.set()
        self._warned: dict[str, int] = {}
        self._free_mb: float | None = None  # last free-space reading of the media thread
        self._free_checked = 0.0
        self.counters = MediaStats()

    # ------------------------------------------------------------------ setup
    def register_channel(self, channel_idx: int, channel_id: str, ring: Any,
                         params_of: Callable[[int], StreamParams | None]) -> None:
        """``ring``: the channel's PacketRing (``copy_timeline``, ``generation_of``, ``keep_s``);
        ``params_of(version)``: the stream parameters of a version (``StreamParamsRegistry.get``)."""
        self._channels[int(channel_idx)] = _Channel(int(channel_idx), str(channel_id), ring, params_of)

    def start(self) -> None:
        if not self._started:
            self._thread.start()  # (this may fail)
            self._started = True

    # ------------------------------------------------------------------ MediaService
    def request(self, req: MediaRequest) -> bool | MediaRefusal:
        c = self.counters
        c.requests += 1
        if self._closing:
            c.refused_closed += 1
            return MediaRefusal.CLOSED
        try:
            kind = MediaKind(req.kind)
            ch = self._channels.get(req.channel_idx)
        except (AttributeError, TypeError, ValueError):  # not a MediaRequest: refuse, never raise
            c.refused_invalid += 1
            return MediaRefusal.INVALID
        if (kind is MediaKind.SNAPSHOT and not self.cfg.snapshot) or (kind is MediaKind.CLIP and not self.cfg.clip):
            c.refused_disabled += 1
            return MediaRefusal.OFF
        if ch is None or ch.channel_id != req.channel_id:
            c.refused_unknown_channel += 1
            return MediaRefusal.UNKNOWN_CHANNEL
        item = _Item(req, kind, ch, self._generation_of(ch, req), time.monotonic())
        if not self.live:
            self._take_copy(item)  # before waiting for room: the copy must not depend on the wait
        with self._cond:
            queue, size = self._queue, self.cfg.queue_size
            if self.live:
                share = max(2, size // max(1, len(self._channels)))
                full = len(queue) >= size or queue.queued(ch.idx) >= share
            else:
                if len(queue) >= size and self._video_wait_s:
                    deadline = time.monotonic() + self._video_wait_s
                    while len(queue) >= size and not self._closing:
                        left = deadline - time.monotonic()
                        if left <= 0:
                            break
                        self._cond.wait(min(left, 0.5))
                full = len(queue) >= size
            if self._closing:
                c.refused_closed += 1
                refusal = MediaRefusal.CLOSED
            elif full:
                c.refused_full += 1
                self._refused_by_channel[ch.channel_id] = self._refused_by_channel.get(ch.channel_id, 0) + 1
                refusal = MediaRefusal.FULL
            else:
                queue.append(item)
                self._idle.clear()
                self._cond.notify_all()
                return True
        self._release(item)
        return refusal

    def poll_results(self) -> list[MediaResult]:
        with self._results_lock:
            out, self._results = self._results, []
        return out

    def close(self, timeout_s: float | None = None) -> None:
        """Stop: handle the queued requests (all of them in video-clock mode; in live mode until
        ``timeout_s``, default 5 s, then SKIPPED), end recording clips TRUNCATED, join the thread.
        Results stay available to ``poll_results``. A ``request`` waiting for queue room returns
        CLOSED. Only the media thread produces results: if it is stuck (a write that never returns)
        past the join timeout (``timeout_s`` + 30 s), close logs an error and returns, and the requests
        it had not finished get no final result here; the incident layer then writes a FAILED media
        line for each of them when it stops ('no final result from the media service at stop')."""
        if self._closed:
            return
        wait = timeout_s if timeout_s is not None else (5.0 if self.live else 600.0)
        with self._cond:
            self._closing = True
            self._close_deadline = time.monotonic() + wait
            self._cond.notify_all()
        for ch in list(self._channels.values()):
            for buf in ch.writers:  # release channel threads waiting for buffer space
                with buf._cond:
                    buf._cond.notify_all()
        if self._started:
            self._thread.join(wait + 30.0)
            if self._thread.is_alive():
                log.error("media worker did not stop within %.0f s", wait + 30.0)
        else:
            self._shutdown_jobs_and_queue()
        self._closed = True

    # ------------------------------------------------------------------ channel threads
    def tap(self, channel_idx: int, packet, params_version: int) -> None:
        ch = self._channels.get(channel_idx)
        if ch is None:
            return
        writers = ch.writers
        if ch.ended:
            ch.ended = False
        if not writers:
            return
        for buf in writers:
            buf.put(packet, params_version)

    def end_stream(self, channel_idx: int, reason: str = "stream ended") -> None:
        ch = self._channels.get(channel_idx)
        if ch is None:
            return
        with ch.lock:
            ch.ended = True
            for buf in ch.writers:
                buf.end(reason)

    # ------------------------------------------------------------------ status
    def wait_idle(self, timeout_s: float) -> bool:
        """True once no request is queued and no clip is recording (tests, video-clock shutdown)."""
        return self._idle.wait(timeout_s)

    def stats(self) -> dict:
        c = self.counters
        d = {k: getattr(c, k) for k in c.__dataclass_fields__}
        done = c.snapshots_complete + c.snapshots_failed
        d["snapshot_wall_ms_mean"] = round(c.snapshot_wall_ms_sum / done, 2) if done else None
        d["snapshot_cpu_ms_mean"] = round(c.snapshot_cpu_ms_sum / done, 2) if done else None
        with self._cond:  # sparse, ints only: the dict rides in every ingest worker report
            d["queue_depth"] = len(self._queue)
            d["queued_by_channel"] = {self._channels[i].channel_id: n
                                      for i, n in sorted(self._queue.per_channel.items()) if n}
            d["refused_by_channel"] = {k: v for k, v in sorted(self._refused_by_channel.items()) if v}
        d["request_wait_ms"] = self._wait_stats()
        d["active_clips"] = len(self._jobs)
        d["free_mb"] = None if self._free_mb is None else round(self._free_mb, 1)  # never statvfs here
        d["min_free_mb"] = self.cfg.min_free_mb
        return d

    def _wait_stats(self) -> dict:
        """Live mode: request-to-first-result wait in ms (p95 of the last 1024, max since start)."""
        with self._waits_lock:
            values = sorted(self._waits)
            n, mx = self._waits_n, self._waits_max
        p95 = round(values[max(0, math.ceil(0.95 * len(values)) - 1)], 1) if values else None
        return {"n": n, "p95": p95, "max": None if mx is None else round(mx, 1)}

    def _note_wait(self, item: _Item) -> None:
        ms = (time.monotonic() - item.t_req) * 1000
        with self._waits_lock:
            self._waits.append(ms)
            self._waits_n += 1
            if self._waits_max is None or ms > self._waits_max:
                self._waits_max = ms

    # ------------------------------------------------------------------ media thread
    def _run(self) -> None:
        while True:
            with self._cond:
                if not self._queue and not self._closing:
                    self._cond.wait(0.02 if self._jobs else 0.5)
                item = self._queue.popleft()
                if item is not None:
                    self._cond.notify_all()  # room for a request() waiting in video-clock mode
                closing = self._closing
                deadline = self._close_deadline
            try:
                self._service_jobs()
                if time.monotonic() - self._free_checked >= 10.0:
                    self._free_checked = time.monotonic()
                    self._free_mb = self.store.free_mb()
                if item is not None:
                    if closing and self.live and deadline is not None and time.monotonic() > deadline:
                        self._release(item)
                        self._skip(item.req, "shutdown")
                        self.counters.skipped_shutdown += 1
                    else:
                        self._handle(item)
                        if self.live:
                            self._note_wait(item)
                elif closing:
                    break
            except Exception as exc:  # pragma: no cover - a bug must not end the media thread
                self.counters.last_error = mask_text(safe_exc(exc))
                log.exception("media worker error")
            with self._cond:  # request() clears it under the same lock
                if not self._queue and not self._jobs:
                    self._idle.set()
        self._shutdown_jobs_and_queue()

    def _shutdown_jobs_and_queue(self) -> None:
        try:
            self._service_jobs()
        except Exception:  # pragma: no cover
            log.exception("media worker error at shutdown")
        for job in list(self._jobs):
            self._finish(job, MediaState.TRUNCATED, "shutdown")
        with self._cond:
            pending = self._queue.drain()
        for item in pending:
            self._release(item)
            self._skip(item.req, "shutdown")
            self.counters.skipped_shutdown += 1
        self._idle.set()

    def _handle(self, item: _Item) -> None:
        req, ch, kind = item.req, item.ch, item.kind
        if not _times_ok(req):
            self._release(item)
            self._fail(req, "invalid request times")
            return
        if getattr(ch.ring, "keep_s", 1.0) <= 0:
            self._release(item)
            self.counters.skipped_ring_disabled += 1
            self._skip(req, "packet ring disabled (ring_seconds 0)")
            return
        try:
            path = self.store.resolve(req.rel_path, _SNAPSHOT_EXT if kind is MediaKind.SNAPSHOT else _CLIP_EXT)
        except ValueError as exc:
            self._release(item)
            self._fail(req, str(exc))
            return
        if not item.copied:  # live mode: the copy is taken when the request is handled
            self._take_copy(item)
        if item.packets is None:
            # The ring no longer holds the request's timeline (emptied by a reconnect or a timeline
            # jump, and that closed timeline dropped since): what it holds is another timeline,
            # even where its media times overlap the request's.
            self._release(item)
            self.counters.stale_requests += 1
            if kind is MediaKind.SNAPSHOT:
                self.counters.snapshots_failed += 1
            else:
                self.counters.clips_failed += 1
            self._fail(req, _STALE)
            return
        ok, free = self.store.check_space()
        self._free_mb, self._free_checked = free, time.monotonic()
        if not ok:
            self._release(item)
            self.counters.skipped_watermark += 1
            self._skip(req, "disk below watermark", free_mb=None if free is None else round(free, 1),
                       min_free_mb=self.cfg.min_free_mb)
            self._warn("watermark", "media skipped: free disk %.0f MB below min_free_mb %.0f MB", free or 0.0,
                       self.cfg.min_free_mb)
            return
        if kind is MediaKind.SNAPSHOT:
            self._snapshot(item, path)
        else:
            self._start_clip(item, path)

    # ------------------------------------------------------------------ timelines and copies
    @staticmethod
    def _generation_of(ch: _Channel, req: MediaRequest) -> int | None:
        """The timeline generation a request refers to: that of its evidence sample (``req.seq``) when
        the ring knows it, else the ring's current one (a requester without ``seq``)."""
        ring = ch.ring
        seq = getattr(req, "seq", None)
        lookup = getattr(ring, "generation_of", None)
        gen = None
        if seq is not None and lookup is not None:
            try:
                gen = lookup(seq)
            except (TypeError, ValueError):
                gen = None
        return getattr(ring, "generation", None) if gen is None else gen

    def _take_copy(self, item: _Item) -> None:
        """The ring copy the request is cut from, on its timeline: a snapshot from the keyframe at or
        before ``t_s`` and the GOP before it (for the retry of ``_snapshot``), a clip from the keyframe
        at or before ``t_s - pre_s`` with its buffer registered on the channel before the copy (no
        packet falls between the copy and the buffer; packets in both are skipped by identity). A
        closed timeline gets no buffer."""
        req, ch = item.req, item.ch
        if not _times_ok(req) or getattr(ch.ring, "keep_s", 1.0) <= 0:
            return  # _handle fails or skips it
        item.copied = True
        t_s = float(req.t_s)
        from_s = t_s if item.kind is MediaKind.SNAPSHOT else t_s - max(0.0, float(req.pre_s))
        if item.kind is MediaKind.CLIP:
            buf = _ClipBuffer(self.cfg.clip_buffer_packets, self._video_wait_s)
            with ch.lock:  # register before copying
                item.ended = ch.ended
                ch.writers = ch.writers + (buf,)
            item.buf = buf
        if item.kind is MediaKind.CLIP:
            got = self._copy_with_marks(item, from_s, t_s)
        else:
            got = self._copy(ch, from_s, item.generation)
        if got is not None:
            item.packets, item.ended_by = got
            if item.kind is MediaKind.SNAPSHOT:
                self._add_previous_gop(item)
        if item.buf is not None and (got is None or item.ended_by is not None):
            self._release(item)  # nothing more of that timeline will reach the buffer

    def _copy_with_marks(self, item: _Item, from_s: float, t_s: float) -> tuple[list, str | None] | None:
        """Clip: the copy, and the first keyframe time and the GOP up to ``t_s`` of the request's
        timeline (P2D-12), taken together under one hold of the ring lock
        (``PacketRing.copy_timeline_with_marks``), so a closed timeline dropped right after the copy
        cannot change them. A ring without that call (a stand-in) gets the copy and then the separate
        accessors (``_timeline_marks``)."""
        both = getattr(item.ch.ring, "copy_timeline_with_marks", None)
        if not callable(both):
            got = self._copy(item.ch, from_s, item.generation)
            if got is not None:
                self._timeline_marks(item, t_s)
            return got
        t0 = time.perf_counter()
        got = both(item.generation, from_s, t_s)
        self._note_copy_ms(t0)
        if got is None:
            return None
        packets, ended_by, first_key, gop = got
        item.first_key_s, item.gop_s = _finite_or_none(first_key), _finite_or_none(gop)
        return packets, ended_by

    @staticmethod
    def _timeline_marks(item: _Item, t_s: float) -> None:
        """Clip on a ring without ``copy_timeline_with_marks``: the first keyframe time and the GOP up
        to ``t_s`` of the request's timeline (``first_key_time``/``gop_until``, P2D-12), read
        right after the copy. Both depend on PTS only: the history keeps evicted keyframes and closed
        timelines, and nothing after ``t_s`` counts. A ring without them (a stand-in) leaves both
        None."""
        ring = item.ch.ring
        first_key = getattr(ring, "first_key_time", None)
        gop_until = getattr(ring, "gop_until", None)
        try:
            item.first_key_s = _finite_or_none(first_key(item.generation)) if callable(first_key) else None
            item.gop_s = _finite_or_none(gop_until(item.generation, t_s)) if callable(gop_until) else None
        except (TypeError, ValueError):
            item.first_key_s = item.gop_s = None

    def _add_previous_gop(self, item: _Item) -> None:
        """Snapshot: extend the copy back to the keyframe before the one at or before ``t_s``, taken
        right after the first copy (so in video-clock mode also on the requesting thread), and note
        where the first copy starts in it. Without an earlier keyframe the copy stays as it is."""
        packets = item.packets
        first = packets[0] if packets else None
        if first is None or first.pts_s is None:
            return  # nothing in the ring, or the untimed first keyframe of a session: nothing before it
        got = self._copy(item.ch, first.pts_s - 1e-6, item.generation)
        if got is None or not got[0] or got[0][0] is first:
            return
        start = next((i for i, p in enumerate(got[0]) if p is first), None)
        if start is not None:
            item.packets, item.snap_start = got[0], start

    def _copy(self, ch: _Channel, from_s: float, generation: int | None) -> tuple[list, str | None] | None:
        t0 = time.perf_counter()
        ring = ch.ring
        copy_timeline = getattr(ring, "copy_timeline", None)
        if copy_timeline is not None:
            got = copy_timeline(generation, from_s)
        else:  # a ring without closed timelines: only the current one
            current = getattr(ring, "generation", None)
            got = None if generation is not None and current is not None and current != generation \
                else (ring.copy_from(from_s), None)
        self._note_copy_ms(t0)
        return got

    def _note_copy_ms(self, t0: float) -> None:
        ms = (time.perf_counter() - t0) * 1000
        if ms > self.counters.ring_copy_ms_max:
            self.counters.ring_copy_ms_max = ms

    def _release(self, item: _Item) -> None:
        """Unregister the clip buffer of a request that will not record (refused, skipped, failed)."""
        if item.buf is not None:
            self._unregister(item.ch, item.buf)
            item.buf = None

    # ------------------------------------------------------------------ snapshots
    def _snapshot(self, item: _Item, path: Path) -> None:
        req, ch = item.req, item.ch
        c = self.counters
        t0, c0 = time.perf_counter(), time.thread_time()
        try:
            packets = item.packets[item.snap_start:]  # from the keyframe at or before t_s
            first_t = next((p.pts_s for p in packets if p.pts_s is not None), None)
            newest_t = max((p.pts_s for p in packets if p.pts_s is not None), default=None)
            if not packets or first_t is None or first_t > req.t_s + 1e-6:
                raise SnapshotError("target no longer in the packet ring")
            if newest_t is None or newest_t < req.t_s - 1e-6:
                raise SnapshotError("target not in the packet ring")
            params = ch.params_of(packets[0].params_version)
            if params is None:
                raise SnapshotError("stream parameters of the target segment unknown")
            options = dict(target_pts=req.pts, target_s=req.t_s, boxes=req.boxes, labels=req.labels,
                           quality=self.cfg.jpeg_quality, max_frames=self.cfg.snapshot_max_frames)
            try:
                jpeg, frame, drawn = make_snapshot(packets, params, **options)
            except NoDecodableFrame:
                # The packet the decode started from may be a damaged one the demuxer flagged as a
                # keyframe: retry once from the keyframe before it, when that is of the same segment.
                earlier = item.packets
                if not item.snap_start or earlier[0].params_version != packets[0].params_version:
                    raise
                jpeg, frame, drawn = make_snapshot(earlier, params, **options)
            self.store.write_atomic(path, jpeg)
        except (SnapshotError, ValueError) as exc:
            self._snapshot_failed(req, str(exc), t0, c0)
            return
        except (OSError, av.error.FFmpegError) as exc:
            self._snapshot_failed(req, self._err(exc), t0, c0)
            return
        except Exception as exc:  # a bug in one request must not stop the others
            log.exception("snapshot failed")
            self._snapshot_failed(req, self._err(exc), t0, c0)
            return
        sha = hashlib.sha256(jpeg).hexdigest()
        h, w = frame.rgb.shape[:2]
        detail = {"frame_t": round(frame.t_s, 6), "target_t": round(req.t_s, 6), "exact": frame.exact,
                  "frames_decoded": frame.frames_decoded, "boxes_drawn": drawn, "width": w, "height": h,
                  "keyframe_t": None if frame.keyframe_t is None else round(frame.keyframe_t, 6)}
        if frame.corrupt:
            detail["corrupt"] = True
        if frame.decode_errors:
            detail["decode_errors"] = frame.decode_errors
        self._index(req, MediaState.COMPLETE, len(jpeg), sha)
        c.snapshots_complete += 1
        c.bytes_written += len(jpeg)
        self._time_snapshot(t0, c0)
        self._emit(MediaResult(req.request_id, MediaKind.SNAPSHOT, req.channel_idx, req.event_id,
                               MediaState.COMPLETE, req.rel_path, size_bytes=len(jpeg), sha256=sha,
                               start_t=round(frame.t_s, 6), end_t=round(frame.t_s, 6), detail=detail))

    def _snapshot_failed(self, req: MediaRequest, reason: str, t0: float, c0: float) -> None:
        self.counters.snapshots_failed += 1
        self._time_snapshot(t0, c0)
        self._fail(req, reason)

    def _time_snapshot(self, t0: float, c0: float) -> None:
        c = self.counters
        wall = (time.perf_counter() - t0) * 1000
        cpu = (time.thread_time() - c0) * 1000
        c.snapshot_wall_ms_sum += wall
        c.snapshot_wall_ms_max = max(c.snapshot_wall_ms_max, wall)
        c.snapshot_cpu_ms_sum += cpu
        c.snapshot_cpu_ms_max = max(c.snapshot_cpu_ms_max, cpu)

    # ------------------------------------------------------------------ clips
    def _start_clip(self, item: _Item, path: Path) -> None:
        req, ch = item.req, item.ch
        t_s = float(req.t_s)
        start_s = t_s - max(0.0, float(req.pre_s))
        end_s = t_s + max(0.0, float(req.post_s))
        windows = ch.windows
        while len(windows) > _MAX_WINDOWS:
            windows.popleft()
        # Only clips of the same timeline count: after a reconnect or a jump media time restarts.
        recording = sum(1 for w in windows
                        if w.generation == item.generation and w.start <= t_s + 1e-9 and w.end > t_s)
        if recording >= self.cfg.max_active_clips_per_channel:
            self._release(item)
            self.counters.skipped_overlap += 1
            self._skip(req, "too many overlapping clips on the channel",
                       limit=self.cfg.max_active_clips_per_channel)
            return
        if req.rel_path in self._busy_paths:
            self._release(item)
            self._fail(req, "another clip is being written to this path")
            return
        packets = item.packets
        job: _ClipJob | None = None
        c0 = time.thread_time()
        try:
            start = _preroll_start(packets, t_s)
            if start is None:
                raise ClipError("no keyframe with a timestamp in the packet ring")
            key = packets[start]
            if key.pts is None or key.pts_s is None:  # the untimed first keyframe of an RTSP session
                key = self._dated_key(ch, packets, start, t_s)
            newest_t = max((p.pts_s for p in packets if p.pts_s is not None), default=key.pts_s)
            if newest_t < t_s - BACK_JUMP_S:  # the ring restarted on another timeline (reconnect)
                raise ClipError("request time not in the packet ring (stream restarted)")
            if key.pts_s >= end_s:
                raise ClipError("clip window no longer in the packet ring")
            if key.pts_s > t_s + 1e-6:  # the clip would start after the alarm moment, like the snapshot
                raise ClipError("alarm time no longer in the packet ring")
            params = ch.params_of(key.params_version)
            if params is None:
                raise ClipError("stream parameters of the clip segment unknown")
            if not (params.width > 0 and params.height > 0):
                params = _with_frame_size(params, key)
            shortfall = max(0.0, key.pts_s - start_s)
            first_key = item.first_key_s
            # Decision P2D-12: only the part of the shortfall that the ring evicted counts against
            # the pre-roll; media before the timeline's first keyframe cannot be in any clip.
            evicted = shortfall if first_key is None else max(0.0, key.pts_s - max(start_s, first_key))
            gop = item.gop_s
            within = True if evicted <= 1e-6 else (None if gop is None else evicted <= gop + 1e-6)
            # A stream start needs a real shortfall too: requested start < min(first keyframe of the
            # timeline, the clip's own keyframe). An untimed head keyframe is dated later in the ring
            # (the next timestamp) than in the clip (one frame before the first picture shown).
            stream_start = first_key is not None and start_s < first_key - 1e-6 and shortfall > 1e-6
            base = {"requested_start_t": round(start_s, 6), "requested_end_t": round(end_s, 6),
                    "shortfall_s": round(shortfall, 6), "gop_s": None if gop is None else round(gop, 6),
                    "preroll_within_gop": within}
            self.store.make_parent(path)
            writer = ClipWriter(path, params, step_ticks=_frame_step(packets[start:], params, t_s),
                                fsync=self.cfg.fsync)
            window = _Window(t_s, end_s, item.generation)
            job = _ClipJob(req=req, ch=ch, buf=item.buf, writer=writer, params=params, version=key.params_version,
                           ticks=TimelineTicks(params.time_base), start_t=key.pts_s, end_s=end_s, base=base,
                           window=window, dedupe={id(p) for p in packets}, copy=packets)
            item.buf = None  # the job owns it now
            self._busy_paths.add(req.rel_path)
            windows.append(window)
            if evicted > 1e-6:
                self.counters.preroll_shortfalls += 1
            if stream_start:
                self.counters.preroll_shortfalls_stream_start += 1
            self._index(req, MediaState.GENERATING, 0, "")
            for p in [key, *packets[start + 1:]]:  # key: the ring's packet, or its dated copy
                outcome = self._feed(job, p, p.params_version)
                if outcome is not None:
                    job.cpu_s += time.thread_time() - c0
                    self._finish(job, *outcome)
                    return
            if not job.generating:
                self._generating(job)
            job.cpu_s += time.thread_time() - c0
            if item.ended_by is not None:  # a closed timeline: it ended after these packets
                self._finish(job, MediaState.TRUNCATED, _TIMELINE_END.get(item.ended_by, "timeline discontinuity"))
                return
            if item.ended:
                self._finish(job, MediaState.TRUNCATED, "stream ended")
                return
            self._jobs.append(job)
            self._idle.clear()
        except Exception as exc:
            if job is not None:
                job.cpu_s += time.thread_time() - c0
                self._finish(job, MediaState.FAILED, self._reason(exc))
                return
            self._release(item)
            self.counters.clips_failed += 1
            self._fail(req, self._reason(exc))

    @staticmethod
    def _dated_key(ch: _Channel, packets: list, start: int, t_s: float):
        """The dated copy of the untimed keyframe ``packets[start]`` that the clip starts with."""
        params = ch.params_of(packets[start].params_version)
        if params is None:
            raise ClipError("stream parameters of the clip segment unknown")
        key = _dated_keyframe(packets, start, params, _frame_step(packets[start:], params, t_s), t_s)
        if key is None:
            raise ClipError("no keyframe with a timestamp in the packet ring")
        return key

    def _feed(self, job: _ClipJob, packet, version: int) -> tuple[MediaState, str | None] | None:
        """Write one packet of the clip; returns the final state when the clip ends here."""
        if version != job.version:
            other = job.ch.params_of(version)
            if not job.params.same_bitstream(other):
                return MediaState.TRUNCATED, "stream parameters changed"
            job.version = version
        t = packet.pts_s
        if t is not None and job.max_pts_s is not None and (
                t < job.max_pts_s - BACK_JUMP_S or t > job.max_pts_s + FORWARD_JUMP_S):
            return MediaState.TRUNCATED, "timeline discontinuity"
        pts, dts = job.ticks(packet)
        ts = dts if dts is not None else pts
        t_dec = None if ts is None else job.ticks.to_seconds(ts)
        if not job.generating and t_dec is not None and t_dec >= job.req.t_s:
            self._generating(job)
        if t_dec is not None and t_dec >= job.end_s:
            return MediaState.COMPLETE, None
        job.writer.write(packet)  # type: ignore[union-attr]
        if t is not None and (job.max_pts_s is None or t > job.max_pts_s):
            job.max_pts_s = t
        return None

    def _generating(self, job: _ClipJob) -> None:
        job.generating = True
        self.counters.clips_generating += 1
        req = job.req
        self._emit(MediaResult(req.request_id, MediaKind.CLIP, req.channel_idx, req.event_id,
                               MediaState.GENERATING, req.rel_path, start_t=round(job.start_t, 6),
                               detail=dict(job.base)))

    def _service_jobs(self) -> None:
        for job in list(self._jobs):
            items = job.buf.drain()
            c0 = time.thread_time()
            outcome = None
            try:
                for item in items:
                    if isinstance(item, _End):
                        outcome = (MediaState.TRUNCATED, item.reason)
                        break
                    packet, version = item
                    if job.dedupe is not None:
                        if id(packet) in job.dedupe:
                            continue  # already written from the ring copy
                        job.dedupe = job.copy = None
                    outcome = self._feed(job, packet, version)
                    if outcome is not None:
                        break
                if outcome is None and job.buf.overflowed:
                    self.counters.buffer_overflows += 1
                    outcome = (MediaState.TRUNCATED, "clip buffer overflow")
            except Exception as exc:
                outcome = (MediaState.FAILED, self._reason(exc))
            job.cpu_s += time.thread_time() - c0
            if outcome is not None:
                self._finish(job, *outcome)

    def _finish(self, job: _ClipJob, state: MediaState, reason: str | None) -> None:
        req = job.req
        if job.buf is not None:
            self._unregister(job.ch, job.buf)
        if job in self._jobs:
            self._jobs.remove(job)
        self._busy_paths.discard(req.rel_path)
        c = self.counters
        c.clip_cpu_ms_sum += job.cpu_s * 1000
        writer = job.writer
        detail = dict(job.base)
        if writer is not None:
            detail.update(packets=writer.packets, keyframes=writer.keyframes)
            if writer.dropped_leading:
                detail["dropped_leading"] = writer.dropped_leading
            if writer.malformed:  # skipped packets (damaged or cut mp4 input); the clip went on
                detail["malformed_packets"] = writer.malformed
                self._warn("malformed", "clip %s: %d malformed packet(s) skipped", req.request_id,
                           writer.malformed)
        if state is not MediaState.FAILED and writer is not None and writer.packets == 0:
            state, reason = MediaState.FAILED, "no packet in the clip window"
        if state is not MediaState.FAILED and writer is not None:
            end_t = round(job.start_t + writer.covered_s(), 6)
            try:
                size, sha = writer.finish()
            except Exception as exc:
                state, reason = MediaState.FAILED, self._reason(exc)
            else:
                if state is MediaState.TRUNCATED:
                    detail["reason"] = reason
                    c.clips_truncated += 1
                    if job.window is not None:  # it no longer records past what it covers
                        job.window.end = min(job.window.end, end_t)
                else:
                    c.clips_complete += 1
                c.bytes_written += size
                self._index(req, state, size, sha)
                self._emit(MediaResult(req.request_id, MediaKind.CLIP, req.channel_idx, req.event_id, state,
                                       req.rel_path, size_bytes=size, sha256=sha, start_t=round(job.start_t, 6),
                                       end_t=end_t, detail=detail))
                return
        c.clips_failed += 1
        if job.window is not None:  # a failed clip records nothing: it never counts as overlapping
            try:
                job.ch.windows.remove(job.window)
            except ValueError:
                pass
        removed = writer.abort() if writer is not None else True
        if not removed:
            c.partial_files_left += 1
            detail["partial_file_left"] = True
        self._fail(req, reason or "clip failed", detail=detail)

    def _unregister(self, ch: _Channel, buf: _ClipBuffer) -> None:
        with ch.lock:
            ch.writers = tuple(b for b in ch.writers if b is not buf)
        buf.close()

    # ------------------------------------------------------------------ helpers
    def _index(self, req: MediaRequest, state: MediaState, size: int, sha: str) -> None:
        if self._wall_ns is None:  # video-clock mode: no wall time to record, and line order would vary
            return
        entry = {"path": req.rel_path, "kind": MediaKind(req.kind).value, "state": state.value,
                 "event_id": req.event_id, "request_id": req.request_id, "channel": req.channel_id,
                 "size_bytes": size, "sha256": sha or None, "created_ns": self._wall_ns()}
        try:
            self.index.append(entry)
        except OSError as exc:  # the file itself is written; retention falls back to its mtime
            self._warn("index", "media index append failed: %s", mask_text(self._err(exc)))

    def _emit(self, result: MediaResult) -> None:
        with self._results_lock:
            self._results.append(result)

    def _skip(self, req: MediaRequest, reason: str, **extra) -> None:
        kind = MediaKind(req.kind)
        self._emit(MediaResult(req.request_id, kind, req.channel_idx, req.event_id, MediaState.SKIPPED,
                               req.rel_path, detail={"reason": reason, **extra}))

    def _fail(self, req: MediaRequest, reason: str, detail: dict | None = None) -> None:
        kind = MediaKind(req.kind)
        reason = mask_text(reason)
        self.counters.last_error = reason
        self._warn(f"fail-{kind.value}", "%s %s failed: %s", kind.value, req.request_id, reason)
        self._emit(MediaResult(req.request_id, kind, req.channel_idx, req.event_id, MediaState.FAILED,
                               req.rel_path, error=reason, detail={**(detail or {}), "reason": reason}))

    def _reason(self, exc: BaseException) -> str:
        if isinstance(exc, (ClipError, SnapshotError)):
            return str(exc)
        return self._err(exc)

    def _err(self, exc: BaseException) -> str:
        """Masked exception text without the media root (no absolute paths in results): the type's
        name, ': ', then the plain exception text cut at each occurrence of the root
        (``_root_pattern``: its spellings, built at each call, where they stand as a whole path),
        each piece masked on its own (``mask_text``) and the pieces joined with '<media>'. Masking
        first could change a part of the root's path (a registered RTSP password equal to a folder
        name above the root, a folder named like ``token=...``), and the replacement would then miss
        the root; an occurrence taken inside other text could break what masking recognises (the
        root ``/admin`` in ``rtsp://admin:pw@...``). A text without the root is one piece:
        ``safe_exc(exc)``.

        An occurrence that starts inside a URL's user information is not cut (seventh and eighth
        rounds): it is left to the URL masking, and the search goes on at the next character
        (``pattern.search(text, i)``: the lookbehinds still see the text before ``i``). The user
        information is taken in two views, each a list of spans looked up by bisection (from the
        first character after '://' to the '@' that masking keeps, that '@' included): as masking
        finds it in the plain text (``userinfo_spans``), and as ``mask_text`` finds it after it has
        replaced the registered secrets, mapped back to the plain text (``masked_userinfo_spans``,
        eighth round). An occurrence inside a span of either view is left, so that URL's user
        information comes out as ``safe_exc(exc)`` shows it (a root in a parameter's value in its
        query can still let a part of that value show, below). Cut there, the piece after the root
        lost the user information's '@' (the relative root 'media' in
        'rtsp://admin:pw,media?token=x@cam/s': the piece masked alone took 'x@cam/s' as token's
        value, and the records kept 'rtsp://admin:pw,<media>?token=***'), or the root held that '@'
        (the root 'p@ss' in 'rtsp://u:pw,p@ss,h/s': 'rtsp://u:pw,<media>,h/s'), or, in the second
        view, the root started at that '@' (the root '@cam' and the secret 'z/q' in
        'rtsp://admin:hunter2z/q,@cam/s': 'rtsp://admin:hunter2***,<media>/s'). The second view is
        needed because a registered secret can change what masking sees: one that holds '/', white
        space or a quote can make a user information longer than the plain text shows (one that
        holds '@' shorter, one that holds ':' or a scheme's characters can take a URL away). With
        the plain text's view alone (seventh round), the relative root 'media' and the registered
        secret 'z/q' in 'rtsp://admin:hunter2z/q,media?token=x@cam/s' gave the records
        'rtsp://admin:hunter2***,<media>?token=***', where ``safe_exc`` shows 'rtsp://***@cam/s'.
        A spelling that starts with '/' cannot start inside the plain text's user information (it
        runs up to the first '/'), and inside the second view's only where a registered secret
        covers that '/'; so an absolute root is cut wherever the pattern finds it, as before, except
        there. What a record can still show that ``safe_exc`` hides (design 16장 저장; the residual
        cases of ``_root_pattern``): the part outside the root of a registered secret that holds or
        overlaps a spelling of the root (it is cut with the text), and what its replacement hid; the
        part after the root of a parameter's value that holds the root before a credential, where
        the records no longer see the value's key (a user information before it runs on across
        '<media>' to a later '@'; a secret of the kind below; or a registered secret that starts
        in the 'Type: ' prefix of this text and runs on through the key's '=', below), also past that
        value's end where a registered secret removed what ends it (white space, a quote, ';' or
        '&') or the URL masking did (the value ran into a URL's user information that holds its
        ending ';' or '&': masking reads the values after it has masked the user information), so
        that the value as masking reads it runs on to a credential after it; what a secret of the
        kind below or a spelling that holds a parameter's name and '=' lets show. A root that holds
        the user information's last '@' shows its part after that '@', as ``safe_exc`` does.

        This text leaves '<media>' and the type's name unmasked, but every record masks it again as
        a whole: ``_fail`` (``mask_text``: the result's error, ``detail.reason``,
        ``counters.last_error``), the media line of the event processor (``mask_capped``) and the
        index warning of ``_index`` (``mask_text``; seventh round, second pass: before, only the
        product's logging filter masked that line again, and a library without ``setup_logging``
        logged 'token=<media>/abc'). So a registered secret that is a part of '<media>' or of the
        type's name is masked there too ('<m***a>' for the secret 'edi', 'OS***' for 'Error':
        over-masking, no leak), and a parameter value that starts with '<media>' is masked whole
        ('token=<media>/x' becomes 'token=***'), unless a registered secret hides the key from that
        second pass: one that runs across the key and '<media>' (only one holding '<', '>' or '*'
        can match around '<media>' or a mask, e.g. '=<m'), or one that starts in the 'Type: '
        prefix (anywhere in the type's name, at ': ' or at its space alone) and holds all of this
        text from there through a key's '=' (a key cut before its '=' still counts as one: the
        secret 'r: tok' gives the records 'RuntimeErro***en=***'). The text before the key can be
        anything (none, an errno text, 'cannot open ', ...), but where it holds '<media>' or a
        mask only a secret holding '<', '>' or '*' can match it. The secret 'r: token=' and
        ``RuntimeError('token=/srv/media/x')``: this text is 'RuntimeError: token=<media>/x', the
        records 'RuntimeErro***<media>/x', ``safe_exc`` 'RuntimeError: token=***' (it masks the
        exception text without the 'Type: ' prefix); the secret ' token=' gives the records
        'RuntimeError:***<media>/x', and the secret 'r: cannot open token=' gives the records
        'RuntimeErro***<media>/x' for ``RuntimeError('cannot open token=/srv/media/x')``. Then
        the value's part after the root shows (design 16장 저장; contrived: the registered secret
        must start in 'Type: ' and hold all of the text through the key)."""
        text = str(exc)
        pattern = _root_pattern(self.root, self._root_built)
        views = [(spans, [start for start, _ in spans])
                 for spans in (userinfo_spans(text), masked_userinfo_spans(text))]

        def inside(s: int) -> bool:  # in a URL's user information of either view: left to the URL masking
            for spans, starts in views:
                j = bisect.bisect_right(starts, s) - 1
                if j >= 0 and s <= spans[j][1]:
                    return True
            return False

        pieces, pos, i = [], 0, 0
        while (m := pattern.search(text, i)) is not None:
            s = m.start()
            if inside(s):
                i = s + 1
                continue
            pieces.append(text[pos:s])
            pos = i = m.end()
        pieces.append(text[pos:])
        return f"{type(exc).__name__}: " + "<media>".join(mask_text(piece) for piece in pieces)

    def _warn(self, key: str, msg: str, *args) -> None:
        now = time.monotonic_ns()
        if now - self._warned.get(key, -_WARN_INTERVAL_NS) >= _WARN_INTERVAL_NS:
            self._warned[key] = now
            log.warning(msg, *args)


def _absolute(root: Path) -> str | None:
    """The root as an absolute path from the current folder; None when there is none."""
    try:
        return str(root.absolute())
    except OSError:  # a relative root, and the current folder is gone
        return None


def _root_pattern(root: Path, built: str | None) -> re.Pattern:
    """The spellings of the media root in an exception text, as one pattern, longest first: the
    root as given, its absolute path when the worker was built (``built``) and at this call (a
    relative root of library use appears absolute in an error of ``make_parent``, from the current
    folder of that moment; skipped when there is none), each plain and as ``repr`` escapes it (the
    inside of the quotes: Python renders an OSError's file name with ``repr``, which escapes a
    backslash or a control character, and a quote only when the name holds both kinds: design
    16장). A spelling counts only as a whole path (rules v2):

    - on its left the start of the text or a character that is not a letter or digit of any script,
      '_', '.', '-' or '~'; besides, a spelling that starts with '//' is not taken right after ':',
      one that starts with a single '/' not right after ':/', and a relative one not right after
      '://' (a URL's authority is never the root: ``rtsp://admin,x:pw@...`` for the roots
      ``/admin``, ``//admin`` and ``admin``); a root right after ``file://`` is taken
      (``file:///srv/media/x.jpg`` gives ``file://<media>/x.jpg``);
    - on its right the end of the text, or '/', a quote, white space, ')', ',', ';', ']', '>', '&',
      '?' or '#', or one of ':', '.', '!' followed by white space or the end of the text; '=' never
      ends a path; a spelling that ends with ':' is not taken when '//' follows (the relative root
      ``rtsp:`` in ``rtsp://admin:pw@...``).

    So the sibling ``/srv/media-old``, ``/srv/media.old/x``, ``/srv/media:x`` and the quoted name
    ``'/srv/media.'`` of the root ``/srv/media`` are left alone, and ``/srv/media: Permission
    denied``, ``on /srv/media.``, ``?dir=/srv/media&mode=read`` are taken; a relative root
    (``media``) is also taken where it stands as a whole path in another path
    (``/srv/x/media/a.jpg``); the root '/' is a configuration error. The pattern also finds a
    relative spelling inside a URL's user information other than at its start (the root ``admin``
    in ``rtsp://u,admin,x:pw@h/s``); ``MediaWorker._err`` does not cut there but leaves it to the
    URL masking, so the record shows that URL's user information as ``safe_exc`` shows it
    (``rtsp://***@h/s``; with the root ``p@ss`` holding the user information's last '@',
    ``rtsp://u:pw,p@ss,h/s`` gives ``rtsp://***@ss,h/s``: the root's part after that '@' shows; a
    root in a parameter's value in that URL's query can still let a part of that value show, see
    below). It takes the user information in two views: as masking finds it in the text as given
    (seventh round) and as ``mask_text`` finds it after replacing the registered secrets, mapped
    back to the text (eighth round), because a registered secret can change what masking sees: one
    that holds '/', white space or a quote can make a user information longer (the secret 'z/q' and
    the root ``media`` in ``rtsp://admin:hunter2z/q,media?token=x@cam/s``: with the first view
    alone the records showed ``rtsp://admin:hunter2***,<media>?token=***``, ``safe_exc`` shows
    ``rtsp://***@cam/s``), one that holds '@' shorter, one that holds ':' or a scheme's characters
    can take a URL away; where masking sees a shorter user information or none, that URL's password
    and a relative root's name there can show, in ``safe_exc`` as in the record. A spelling that
    starts with '/' cannot start inside the first view's user information, and inside the second's
    only where a registered secret covers that '/': only there is an absolute root left now where
    the seventh round cut it. Residual cases (design 16장 저장, with what the final record shows): a
    root right after a URL's host is not taken (``file://localhost/srv/media/x``: the record shows
    the root's path); a registered secret that holds a spelling of the root, or overlaps one, is cut
    with the text and can show in part; a root inside a parameter's value before a credential can
    let the value's part after the root show (``MediaWorker._err``); a registered secret holding
    '<', '>' or '*' that matches text around '<media>' or a mask, or one that starts in the
    'Type: ' prefix of ``_err``'s text and holds all of that text through a key's '=', can hide a
    parameter's key from the records' second pass (``_err``); a spelling
    that holds a parameter's name and '=' (``/srv/token=x/media``) is replaced before masking, so
    the text after it is masked by its own rules only (``/srv/token=x/media/s#f`` gives
    ``<media>/s#f``, where masking the plain text would hide it as that parameter's value)."""
    spellings = {str(root), built, _absolute(root)} - {None}
    spellings |= {repr(s)[1:-1] for s in spellings}
    alternatives = "|".join(_spelling_branch(s) for s in sorted(spellings, key=lambda s: (-len(s), s)))
    return re.compile(rf"(?<![\w.~-])(?:{alternatives})(?=[/'\"\s),;\]>&?#]|[:.!](?:\s|\Z)|\Z)")


def _spelling_branch(spelling: str) -> str:
    """One spelling of the root with the left and right rules of its kind (``_root_pattern``). At
    one place of a text only spellings of one kind can match ('//', a single '/', relative), so the
    order of the branches matters only within a kind: longest first."""
    if spelling.startswith("//"):
        left = "(?<!:)"
    elif spelling.startswith("/"):
        left = "(?<!:/)"
    else:
        left = "(?<!://)"
    right = "(?!//)" if spelling.endswith(":") else ""
    return f"{left}{re.escape(spelling)}{right}"


def _times_ok(req: MediaRequest) -> bool:
    try:
        return all(math.isfinite(float(v)) for v in (req.t_s, req.pre_s, req.post_s))
    except (TypeError, ValueError):
        return False


def _finite_or_none(value) -> float | None:
    """A finite float, or None (a ring stand-in may answer anything)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _timed(p) -> bool:
    return p.pts is not None and p.pts_s is not None


def _preroll_start(packets: list, t_s: float) -> int | None:
    """Index of the clip's first packet: the first keyframe with a timestamp in the parameter
    version (segment) that contains ``t_s``, or an untimed keyframe that leads that segment (no
    timed packet of the segment before it, a timed packet after it in its GOP: the first packet of
    an RTSP session carries no timestamp), which the clip then starts with as a copy dated by
    ``_dated_keyframe``. ``copy_from`` already starts the list at the newest keyframe at or before
    the requested start, so within that segment this is the newest keyframe at or before it, or the
    oldest one when the ring does not reach that far."""
    if not packets:
        return None
    seg = 0
    for i in range(1, len(packets)):
        if packets[i].pts_s is not None and packets[i].pts_s > t_s:
            break
        if packets[i].params_version != packets[i - 1].params_version:
            seg = i
    version = packets[seg].params_version
    timed_before = False
    for i in range(seg, len(packets)):
        p = packets[i]
        if p.params_version != version:
            break
        if p.keyframe and (_timed(p) or (not timed_before and _gop_pts(packets, i))):
            return i
        timed_before = timed_before or p.pts_s is not None
    return None


def _gop_pts(packets: list, i: int) -> list[tuple[int, float, int]]:
    """(decode position after the keyframe, pts_s, pts) of the timed packets after the keyframe
    ``packets[i]`` up to the next keyframe or segment."""
    out = []
    for n, p in enumerate(itertools.islice(packets, i + 1, None), 1):
        if p.keyframe or p.params_version != packets[i].params_version:
            break
        if _timed(p):
            out.append((n, p.pts_s, p.pts))
    return out


def _dated_keyframe(packets: list, i: int, params: StreamParams, step: int, t_s: float):
    """A copy of the untimed keyframe ``packets[i]`` with the timestamps of its frame slot, for the
    clip writer (the ring keeps the original, which the clip's dedupe knows by identity), or None
    when no timed packet follows it in its GOP. The slot is one frame step (``step`` ticks) before
    the first picture shown after the keyframe: in a closed GOP the smallest pts of the GOP. (Not
    the next packet's time: with B-frames that is a later picture.) An open GOP can begin with
    leading pictures, decoded after the keyframe but shown before it; that needs B-frames and a
    keyframe that is not an IDR picture. Then the slot is the free one between those leading
    pictures and the rest of the GOP, and the clip writer drops them like any leading picture.
    Without a dts of its own the copy gets the largest dts that, one frame apart in decode order,
    keeps the pictures of the reorder window shown at or after their decode time (the pts without
    B-frames): with dts = pts the clip writer's fill would push the first B-frames' pts later. Only
    the packets shown at or before ``t_s`` count when there are any: they are in the ring copy
    whenever the request is handled (MUST-13 AC2; see ``_frame_step``)."""
    ticks = TimelineTicks(params.time_base)
    gop = [(n, ticks.to_ticks(t), pts) for n, t, pts in _gop_pts(packets, i)]
    gop = [g for g in gop if g[1] <= ticks.to_ticks(t_s)] or gop
    if not gop:
        return None
    shown = [g[1] for g in gop]  # timeline ticks, decode order
    lead = 0
    if params.has_b_frames and not _is_idr(params, packets[i].data):
        lead = next((m for m in range(1, min(len(shown), _MAX_REORDER + 1))
                     if min(shown[m:]) - max(shown[:m]) >= 1.5 * step), 0)
    slot = min(shown[lead:]) - step
    offset = gop[0][1] - gop[0][2]  # timeline offset of the GOP (a looping file's pass)
    key = packets[i]
    dts = key.dts
    if dts is None:
        dts = min([slot, *(tl - n * step for n, tl, _ in gop if n <= _MAX_REORDER)]) - offset
    return replace(key, pts=slot - offset, dts=dts, pts_s=ticks.to_seconds(slot))


def _is_idr(params: StreamParams, data: bytes) -> bool:
    """True when the packet holds an IDR picture that no picture can precede in presentation order
    (H.264 IDR, H.265 IDR_N_LP); False for other keyframes, other codecs and unreadable packets."""
    try:
        size = bitstream.nal_length_size(params.codec, params.extradata)
        nals = bitstream.split_annexb(data if size is None else bitstream.length_prefixed_to_annexb(data, size))
    except ValueError:
        return False
    if params.codec == "h264":
        return any(n[0] & 0x1F == 5 for n in nals)
    if params.codec == "hevc":
        return any((n[0] >> 1) & 0x3F == 20 for n in nals)
    return False


def _with_frame_size(params: StreamParams, key) -> StreamParams:
    """``params`` with the frame size of the clip's first keyframe, for a stream whose probe left
    the size unset (an RTSP session without parameter sets in the SDP and a GOP longer than the
    probe): the mp4 muxer refuses a video track without dimensions."""
    cc = av.CodecContext.create(params.codec, "r")
    if params.extradata:
        cc.extradata = params.extradata
    cc.thread_count = 1
    cc.thread_type = "NONE"
    pkt = av.Packet(key.data)
    pkt.is_keyframe = True
    try:
        frames = [*cc.decode(pkt), *cc.decode(None)]
    except av.error.FFmpegError:
        frames = []
    if not frames or frames[0].width <= 0 or frames[0].height <= 0:
        raise ClipError("frame size unknown (stream probe without dimensions, keyframe not decodable)")
    return replace(params, width=int(frames[0].width), height=int(frames[0].height))


def _frame_step(packets: list, params: StreamParams, before_s: float) -> int:
    """Frame duration in ticks for the clip writer (filled timestamps, the duration of each
    fragment's last sample, ``end_t``): the median positive pts step of the clip's packets shown
    before ``before_s`` (the request time), else the stream rate, else 1/25 s.

    Only those packets count because they are in the ring copy whenever the request is handled:
    every frame shown before ``t_s`` was decoded, so its packet pushed, before the sample at ``t_s``
    was emitted. Packets after ``t_s`` depend on how far ingest had got by then, and with a variable
    frame rate their steps would change the clip bytes from run to run (MUST-13 AC2)."""
    ticks = TimelineTicks(params.time_base)
    pts: set[int] = set()
    for p in packets:
        t, _ = ticks(p)
        if t is not None and p.pts_s is not None and p.pts_s < before_s:
            pts.add(t)
            if len(pts) >= 256:
                break
    ordered = sorted(pts)
    steps = sorted(b - a for a, b in zip(ordered, ordered[1:]) if b > a)
    if steps:
        return steps[len(steps) // 2]
    step = params.frame_step_ticks()
    if step is not None and ticks.to_ticks(1 / 240) <= step <= ticks.to_ticks(5.0):  # a plausible rate
        return step
    return max(1, ticks.to_ticks(0.04))
