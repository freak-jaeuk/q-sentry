"""Per-channel ingest thread: source -> packet ring -> decoder -> sampler -> resize -> transport.

One thread per channel, and one more that reads ahead for an HLS camera (``source.Segment``). PyAV
releases the GIL while demuxing, decoding and scaling, so a worker process can run 8-16 channels as
threads (analysis 6.2 언어, 프로세스 구조).

Failure handling:

* A camera channel (RTSP, and in live mode any other network address without ``loop``:
  ``ChannelConfig.is_camera``) never ends by itself. An open failure, a read error, silence for
  longer than ``rtsp.timeout_s``, no picture for twice as long whatever else comes, pictures that can no longer
  be decoded for 30 s (or never could for 5 min), the end of the stream and also an unexpected exception
  (counted in ``crashes``) lead to a reconnect with backoff. Waits are
  measured start-to-start: an attempt starts at least the backoff delay and at most
  ``backoff_max_s`` after the previous one started (MUST-01 AC2).
* A file channel ends ``finished`` at the end of the file, or ``failed`` with a message when it
  cannot be opened, carries no timestamps, or (with ``loop``) yields no video packets.

Sequence numbers: every grid sample that is analysed takes the next sequence number at sampling
time. A sample dropped for lack of a slot (live mode) keeps its number and is sent on as a drop
record (``transport.publish_drop``), so the result stream has one record per number. In
video-clock mode the runner waits for a slot instead of dropping (MUST-13 AC2). Numbers start at
``seq_start``: a restarted ingest worker continues after the last number the inference process
received, so the per-channel order there is never broken. A transport that reports a lost
sample (``publish`` returns False, shared memory only) counts it in ``dropped_transport``.

Timeline of a sample (contract K01): right after a sample takes its number, and so before it is
published or sent on as a drop record, the runner records it in the packet ring with
``ring.mark_sample(seq, generation)``, where ``generation`` is the ring generation (times the ring
was emptied: a reconnect or a timeline jump) in force when the packet that produced the frame was
pushed. A decoder that holds frames for reordering hands out the last frames before a jump after
the first packets behind it were pushed; they still belong to the old timeline. The media worker
asks ``ring.generation_of(seq)`` which timeline a request's sample belongs to.

Capture time (contract K03): in live mode ``t_capture_ns`` is the receive time (``capture_source``
``"recv"``) until RTCP sender reports are mapped (SHOULD-10). In video-clock mode it is the frame's
PTS, ``round(pts_s * 1e9)`` with ``capture_source`` ``"pts"``, the clock the rule schedules use
(channel origin + PTS), so ``frame_capture_at`` and the media date folder are origin + PTS also on
B-frame streams, where the receive clock follows the DTS. ``t_recv_ns`` is only used for ages and
latency.

Media (MUST-06, ``qsentry.media``): with a media service, the runner publishes the stream parameters
of every segment (``StreamParamsRegistry``; packets carry the version), hands every packet it pushes
into the ring to ``media.tap`` (the same object, after the push, outside the ring lock) and calls
``media.end_stream`` when its timeline ends (a camera segment ends, a file that does not loop ends;
never between the passes of a looping file). The ring then keeps at least ``media_ring_min_s`` (the
clip pre-roll plus the request handling margin) plus the longest GOP measured so far (2 s until
measured), so a clip can start at the keyframe at or before ``t - pre_s``; a smaller
``ring_seconds`` is raised. A media failure never ends a segment.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque
from dataclasses import replace
from typing import Callable

import av

from ..common.clock import Clock, VideoClock
from ..common.config import ChannelConfig, RtspConfig
from ..common.masking import mask_text, safe_exc
from ..common.types import ProbeInfo, SampleMeta
from ..metrics.counters import ChannelCounters
from ..transport.base import FrameTransport
from ..media.params import StreamParams, StreamParamsRegistry
from .decoder import SoftwareDecoder
from .packet_ring import PacketRing, RingPacket
from .resize import Resizer
from .sampler import AnalysisRateController, PtsGridSampler
from .source import Backoff, GopMeter, SourceError, iter_packets, open_segment, retry_wait

log = logging.getLogger(__name__)

_RECV_MAP_LIMIT = 512
_BACKOFF_RESET_AFTER_S = 10.0  # a connection that streamed this long counts as healthy
_SYNC_INTERVAL_NS = 1_000_000_000  # live counters and the rate controller are updated once per second
_NO_TIMESTAMP_PACKETS = 25  # a file whose first 25 video packets carry no pts/dts cannot be sampled
_KEYFRAME_WAIT_PACKETS = 250  # feed the decoder anyway if no keyframe-flagged packet arrives in time
_KEYFRAME_WAIT_NS = 10_000_000_000
_ACQUIRE_WAIT_S = 0.1  # video-clock mode: wait for a slot in steps of this, checking for stop
_UNDECODED_NS = 30_000_000_000  # a camera whose packets give no more pictures for so long, and
_UNDECODED_PACKETS = 100  # so many of them, is connected again: its codec may have changed
_NO_PICTURE_NS = 300_000_000_000  # the same for a connection that has given none yet: it may have to wait for a
# keyframe, or for all of some 250 strips when the camera sends only a strip of one with every picture
_GOP_GUESS_S = 2.0  # ring sizing for media until the GOP is measured (typical CCTV sub-stream GOP)
_SEEN_KEYFRAMES = 4096  # of an HLS camera, remembered over connections: three segments of 20 s with 60 of them a second


class ChannelRunner(threading.Thread):
    def __init__(
        self,
        cfg: ChannelConfig,
        channel_idx: int,
        *,
        transport: FrameTransport,
        resizer: Resizer,
        clock: Clock,
        counters: ChannelCounters,
        rtsp: RtspConfig,
        sample_period_s: float = 0.2,
        stop_event: threading.Event | None = None,
        on_probe: Callable[[str, ProbeInfo], None] | None = None,
        frame_age_limit_ms: float = 300.0,
        overload_step_down: bool = True,
        seq_start: int = 0,
        media=None,
        media_ring_min_s: float = 0.0,
    ) -> None:
        super().__init__(name=f"ingest-{cfg.id}", daemon=True)
        self.cfg = cfg
        self.idx = channel_idx
        self.transport = transport
        self.resizer = resizer
        self.clock = clock
        self.counters = counters
        self.rtsp_cfg = rtsp
        self.stop_event = stop_event or threading.Event()
        self.on_probe = on_probe
        self.sampler = PtsGridSampler(period_s=sample_period_s)
        self.media = media  # MediaWorker (MediaService with tap/end_stream) or None
        self._media_min_s = float(media_ring_min_s) if media is not None else 0.0
        self.gop = GopMeter()
        self.ring = PacketRing(keep_s=self._ring_keep_s())
        # one notion of a timeline jump: no GOP is measured across a jump that resets the ring
        self.gop.back_jump_s, self.gop.forward_jump_s = self.ring.back_jump_s, self.ring.forward_jump_s
        self.stream_params = StreamParamsRegistry()  # media: parameters of every segment, by version
        self._params_version = 0
        self._media_warned = False
        base_fps = 1.0 / sample_period_s
        # Overload step-down only in live mode: video-clock mode never drops for load (MUST-13 AC2).
        self.rate = AnalysisRateController(base_fps) if (clock.live and overload_step_down) else None
        self.finished = threading.Event()
        self._seq = int(seq_start)
        self._live = cfg.is_camera(clock.live)
        self._seen: deque = deque(maxlen=_SEEN_KEYFRAMES)
        self._quiet = threading.Event()  # the camera sends few pictures (``open_segment``)
        self._age_limit_ns = int(frame_age_limit_ms * 1e6)
        self._decode_errors_prev = 0
        self._corrupt_frames_prev = 0
        self._selftest_published = False
        self._segment_timed = False
        self._last_sync_ns = 0
        self._came_ns = 0  # when the last packet came: read time less the time by which ingest is behind
        self._hurried = False  # the last packet was handed on faster than usual
        counters.base_fps = base_fps
        counters.analysis_fps = base_fps
        counters.skip_nonref = bool(cfg.skip_nonref)
        counters.ring_seconds = self.ring.keep_s

    def _ring_keep_s(self) -> float:
        """Ring length: ``ring_seconds``, raised for media to the pre-roll margin plus the longest GOP."""
        if self._media_min_s <= 0:
            return float(self.cfg.ring_seconds)
        return max(float(self.cfg.ring_seconds), self._media_min_s + (self.gop.gop_s or _GOP_GUESS_S))

    def _media_failed(self, what: str, exc: BaseException) -> None:
        if not self._media_warned:
            self._media_warned = True
            log.warning("channel %s: media %s failed (detection goes on): %s", self.cfg.id, what, safe_exc(exc))
    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        try:
            if self._live:
                self._run_live()
            else:
                self._run_file()
        except Exception as exc:  # file channels (and bugs outside a live connection): keep it masked
            self.counters.status = "failed"
            self.counters.last_error = safe_exc(exc)
            log.error("channel %s crashed: %s", self.cfg.id, safe_exc(exc))
        finally:
            if self.counters.status not in ("failed", "finished"):
                self.counters.status = "stopped"
            self.finished.set()

    def _wait_backoff(self, backoff: Backoff, t_attempt: float, reason: str) -> None:
        """Wait so that the next attempt starts ``backoff.next_delay()`` after the last one started."""
        wait = retry_wait(backoff.next_delay(), time.monotonic() - t_attempt)
        log.warning("channel %s: %s; reconnect in %.1fs", self.cfg.id, reason, wait)
        self.stop_event.wait(wait)

    def _run_live(self) -> None:
        backoff = Backoff(self.rtsp_cfg.backoff_initial_s, self.rtsp_cfg.backoff_max_s, self.rtsp_cfg.backoff_jitter)
        segment_index = 0
        while not self.stop_event.is_set():
            t_attempt = time.monotonic()
            segment = None
            try:
                try:
                    segment = open_segment(self.cfg.url, segment_index, self.rtsp_cfg.timeout_s, camera=True,
                                           quiet=self._quiet)
                except SourceError as exc:
                    self.counters.connect_failures += 1
                    self.counters.last_error = str(exc)
                    self.counters.status = "reconnecting"
                    self._wait_backoff(backoff, t_attempt, str(exc))
                    continue
                self._on_connected(segment, segment_index)
                self.sampler.reset()  # a new connection starts a new timeline
                self.ring.clear()
                if segment_index > 0:
                    self.counters.reconnects += 1
                segment_index += 1
                self._run_segment(segment, 0.0, backoff)
                reason = "stream ended"
            except Exception as exc:  # defense in depth: a bug must not end a live channel (MUST-01 AC2)
                self.counters.crashes += 1
                self.counters.last_error = safe_exc(exc)
                reason = f"unexpected error {safe_exc(exc)}"
                log.error("channel %s: unexpected error: %s", self.cfg.id, safe_exc(exc))
                if segment is not None:
                    segment.close()
            if self.stop_event.is_set():
                break
            self.counters.status = "reconnecting"
            self._wait_backoff(backoff, t_attempt, reason)

    def _run_file(self) -> None:
        backoff = Backoff(self.rtsp_cfg.backoff_initial_s, self.rtsp_cfg.backoff_max_s, self.rtsp_cfg.backoff_jitter)
        segment_index = 0
        pts_offset_s = 0.0
        while not self.stop_event.is_set():
            try:
                segment = open_segment(self.cfg.url, segment_index, self.rtsp_cfg.timeout_s)
            except SourceError as exc:
                self.counters.connect_failures += 1
                self.counters.last_error = str(exc)
                log.error("channel %s: %s", self.cfg.id, exc)
                self.counters.status = "failed"
                return
            self._on_connected(segment, segment_index)
            segment_index += 1
            duration_s, fatal = self._run_segment(segment, pts_offset_s, backoff)
            if self.stop_event.is_set():
                return
            if fatal is None and self.cfg.loop and duration_s <= 0:
                fatal = "file yielded no video packets"
            if fatal is not None:
                self.counters.status = "failed"
                self.counters.last_error = fatal
                log.error("channel %s: %s", self.cfg.id, fatal)
                return
            if self.cfg.loop:
                pts_offset_s += duration_s
                continue
            self.counters.status = "finished"
            return

    def _on_connected(self, segment, segment_index: int) -> None:
        c = self.counters
        c.connects += 1
        c.probe = {**segment.probe.as_dict(), **self.gop.as_dict()}
        if self.on_probe:
            self.on_probe(self.cfg.id, segment.probe)

    def _on_streaming(self) -> None:
        self.counters.status = "streaming"
        self.counters.last_sample_ns = time.monotonic_ns()  # grace period for the first sample of a connection

    # ------------------------------------------------------------------ one segment
    def _run_segment(self, segment, pts_offset_s: float, backoff: Backoff) -> tuple[float, str | None]:
        """Read one segment to its end. Returns (media duration in seconds, fatal error or None)."""
        c = self.counters
        stream = segment.stream
        tb = float(segment.time_base)
        offset_ticks = int(round(pts_offset_s / tb)) if tb > 0 else 0
        try:
            decoder = SoftwareDecoder(stream, skip_nonref=self.cfg.skip_nonref)
        except BaseException:
            segment.close()
            raise
        if self.media is not None:
            try:  # the packets of this segment decode and remux with these parameters
                params = StreamParams.from_stream(stream)
                if segment.untimed:  # packets with arrival times: neither the stream's unit nor its rate holds
                    params = replace(params, time_base=segment.time_base, frame_rate=None)
                self._params_version = self.stream_params.publish(params)
            except Exception as exc:
                self._media_failed("stream parameters", exc)
        self._selftest_published = False
        self._segment_timed = False
        self.sampler.arrival_times = segment.untimed
        self.gop.new_segment()
        # (receive time, ring generation) of each packet by its pts, for the frame decoded from it
        recv_by_pts: OrderedDict[int, tuple[int, int]] = OrderedDict()
        first_ts: float | None = None
        last_ts: float | None = None
        frame_step: float | None = None
        fatal: str | None = None
        t_stream_start = self.clock.now_ns()
        t_wall_start = time.monotonic_ns()
        last_recv = t_stream_start
        n_packets = 0
        timestamps_seen = False
        feeding = False  # the decoder is fed from the first keyframe of the segment on
        pre_key = 0
        newest_pts: int | None = None  # of the decoded pictures of an untimed camera
        undecoded = t_decoded = 0  # packets since the last picture, and when that was
        decoded = False  # there was one
        try:
            for item in iter_packets(segment, self.clock, self.stop_event, self.cfg.pacing, pts_offset_s,
                                     seen=self._seen):
                pkt = item.packet
                last_recv = item.t_recv_ns
                self._came_ns = last_recv + item.early_ns
                self._hurried = item.hurried
                n_packets += 1
                c.packets += 1
                if pkt.is_corrupt:
                    c.corrupt_packets += 1
                if pkt.pts is not None or pkt.dts is not None:
                    timestamps_seen = True
                elif not self._live and not timestamps_seen and n_packets >= _NO_TIMESTAMP_PACKETS:
                    fatal = "stream has no timestamps (raw elementary stream?)"
                    break
                if pkt.pts is not None:
                    p = pkt.pts * tb
                    first_ts = p if first_ts is None else min(first_ts, p)
                    last_ts = p if last_ts is None else max(last_ts, p)
                if pkt.duration and frame_step is None:
                    frame_step = pkt.duration * tb
                ts = pkt.pts if pkt.pts is not None else pkt.dts
                t_s = (ts * tb + pts_offset_s) if ts is not None else None
                if self.ring.keep_s > 0:
                    rp = RingPacket(
                        pts=pkt.pts, dts=pkt.dts,
                        pts_s=(pkt.pts * tb + pts_offset_s) if pkt.pts is not None else None,
                        keyframe=bool(pkt.is_keyframe), data=bytes(pkt), t_recv_ns=item.t_recv_ns,
                        params_version=self._params_version,
                    )
                    self.ring.push(rp)
                    if self.media is not None:
                        try:  # after the push and outside the ring lock (video-clock mode may wait here)
                            self.media.tap(self.idx, rp, self._params_version)
                        except Exception as exc:
                            self._media_failed("tap", exc)
                if pkt.pts is not None:  # after the push: a timeline jump in it starts a new generation
                    recv_by_pts[pkt.pts] = (item.t_recv_ns, self.ring.generation)
                    if len(recv_by_pts) > _RECV_MAP_LIMIT:
                        recv_by_pts.popitem(last=False)
                if self.gop.on_packet(bool(pkt.is_keyframe), t_s):
                    if c.probe is not None:
                        c.probe = {**c.probe, **self.gop.as_dict()}
                    if self._media_min_s > 0:
                        self.ring.keep_s = c.ring_seconds = self._ring_keep_s()
                if self.clock.live:
                    c.record_ingest_lag(item.lag_ns / 1e6)
                    if item.lag_ns > self._age_limit_ns:
                        c.last_degrade_ns = time.monotonic_ns()
                if not feeding:
                    if pkt.is_keyframe:
                        feeding = True
                    elif pre_key < _KEYFRAME_WAIT_PACKETS and time.monotonic_ns() - t_wall_start < _KEYFRAME_WAIT_NS:
                        # FFmpeg discards everything before the first keyframe silently; counting
                        # those packets as decoder delay or frame loss would be wrong (MUST-01 AC3).
                        pre_key += 1
                        c.pre_keyframe_packets += 1
                        continue
                    else:
                        feeding = True
                        log.warning("channel %s: no keyframe-flagged packet in the first %d packets; "
                                    "decoding anyway", self.cfg.id, pre_key)
                frames = decoder.decode(pkt)
                decoded, undecoded = decoded or bool(frames), 0 if frames else undecoded + 1
                if undecoded < 2:
                    t_decoded = time.monotonic_ns()
                elif self._live and undecoded > _UNDECODED_PACKETS and \
                        time.monotonic_ns() - t_decoded > (_UNDECODED_NS if decoded else _NO_PICTURE_NS):
                    raise SourceError(f"no picture in the last {undecoded} packets: the camera may have changed its codec")
                for frame in frames:
                    if segment.untimed and frame.pts is not None:
                        if newest_pts is not None and frame.pts < newest_pts:
                            raise SourceError("the pictures have no timestamps and are not sent in the order in which "
                                              "they are shown (B-frames). Switch B-frames off or let the camera send "
                                              "MPEG-TS")
                        newest_pts = frame.pts
                    if c.probe is not None and not segment.probe.width:  # joined long before this keyframe
                        segment.update_probe()
                        c.probe = {**segment.probe.as_dict(), **self.gop.as_dict()}
                    self._on_frame(frame, tb, pts_offset_s, offset_ticks, recv_by_pts, last_recv)
                if self._live and (item.t_recv_ns - t_stream_start) > _BACKOFF_RESET_AFTER_S * 1e9:
                    backoff.reset()
                now_ns = time.monotonic_ns()
                if now_ns - self._last_sync_ns >= _SYNC_INTERVAL_NS:
                    self._last_sync_ns = now_ns
                    self._sync_counters(decoder)
                    self._update_rate(now_ns)
            else:
                if not self.stop_event.is_set() and feeding:
                    self._flush(decoder, tb, pts_offset_s, offset_ticks, recv_by_pts, last_recv)
            if fatal is None and not self._live and n_packets > 0 and not timestamps_seen:
                fatal = "stream has no timestamps (raw elementary stream?)"
        except (av.error.FFmpegError, OSError, SourceError) as exc:
            c.read_errors += 1
            c.last_error = mask_text(safe_exc(exc))
            log.warning("channel %s: read error: %s", self.cfg.id, c.last_error)
            if not self.stop_event.is_set() and feeding and not isinstance(exc, SourceError):
                # Frames the decoder holds for reordering belong to packets already counted in E.
                self._flush(decoder, tb, pts_offset_s, offset_ticks, recv_by_pts, last_recv)
        finally:
            self._sync_counters(decoder, final=True)
            self._decode_errors_prev += decoder.errors
            self._corrupt_frames_prev += decoder.corrupt_frames
            segment.close()
            if self.media is not None and (self._live or not self.cfg.loop):
                try:  # the timeline ends here (a looping file continues it in the next pass)
                    self.media.end_stream(self.idx)
                except Exception as exc:
                    self._media_failed("end of stream", exc)
        if first_ts is None or last_ts is None:
            return 0.0, fatal
        return (last_ts - first_ts) + (frame_step or 0.0), fatal

    def _flush(self, decoder: SoftwareDecoder, tb: float, pts_offset_s: float, offset_ticks: int,
               recv_by_pts: OrderedDict, last_recv: int) -> None:
        for frame in decoder.decode(None):
            self._on_frame(frame, tb, pts_offset_s, offset_ticks, recv_by_pts, last_recv)

    def _sync_counters(self, decoder: SoftwareDecoder, final: bool = False) -> None:
        """Publish the decoder, sampler and ring statistics of the running segment (MUST-08 AC2/AC5)."""
        c = self.counters
        decode_errors = self._decode_errors_prev + decoder.errors
        corrupt_frames = self._corrupt_frames_prev + decoder.corrupt_frames
        if decode_errors > c.decode_errors or corrupt_frames > c.corrupt_frames:
            c.last_degrade_ns = time.monotonic_ns()
        c.decode_errors = decode_errors
        c.corrupt_frames = corrupt_frames
        c.ring_overflow_evictions = self.ring.overflow_evictions
        c.ring_forced_evictions = self.ring.forced_evictions
        c.ring_timeline_resets = self.ring.timeline_resets
        c.ring_keyframe_in_window = self.ring.keyframe_in_window if self.ring.keep_s > 0 else None
        c.discontinuities = self.sampler.stats.discontinuities
        c.skipped_grid_points = self.sampler.stats.skipped_grid_points
        if decoder.monitor.done:
            if not self._selftest_published:
                self._selftest_published = True
                result = decoder.describe()
                c.decoder_selftest = result
                if not result.get("passed"):
                    c.last_degrade_ns = time.monotonic_ns()
                    log.warning("channel %s: decoder self-test failed: %s", self.cfg.id, result)
        elif final:
            # A segment that ended before its self-test window completed never replaces a
            # completed result of an earlier segment.
            published = c.decoder_selftest
            if published is None or published.get("passed") is None:
                c.decoder_selftest = decoder.describe()

    def _update_rate(self, now_ns: int) -> None:
        if self.rate is None:
            return
        c = self.counters
        outcomes = c.in_deadline + c.late + c.dropped_age + c.dropped_no_slot + c.infer_errors
        missed = c.late - c.late_b_frames + c.dropped_age + c.dropped_no_slot  # (a lower rate does not help those)
        change = self.rate.update(now_ns / 1e9, outcomes, missed)
        if change:
            c.analysis_fps = self.rate.fps
            if change > 0:
                log.warning("channel %s: sustained overload, analysis rate lowered to %.1f fps",
                            self.cfg.id, self.rate.fps)
            else:
                log.info("channel %s: load normal again, analysis rate raised to %.1f fps", self.cfg.id,
                         self.rate.fps)

    # ------------------------------------------------------------------ one frame
    def _on_frame(self, frame, tb: float, pts_offset_s: float, offset_ticks: int,
                  recv_by_pts: OrderedDict, fallback_recv_ns: int) -> None:
        c = self.counters
        c.frames_decoded += 1
        if c.status != "streaming":  # only now: a camera may connect, and even send, and show nothing
            self._on_streaming()
        if frame.pts is None:
            # The first frame of an RTSP session has no timestamp (FFmpeg gives the first packet
            # none); before the grid is anchored that loses no sample.
            if self._segment_timed:
                c.no_pts += 1
            else:
                c.no_pts_leading += 1
            return
        self._segment_timed = True
        pts_s = frame.pts * tb + pts_offset_s
        if isinstance(self.clock, VideoClock):
            self.clock.advance_to(int(pts_s * 1e9))
        if not self.sampler.offer(pts_s):
            return
        c.samples += 1
        now_mono = time.monotonic_ns()
        c.last_sample_ns = now_mono
        t_recv, generation = recv_by_pts.pop(frame.pts, None) or (fallback_recv_ns, self.ring.generation)
        reorder_ns = max(0, self._came_ns - t_recv) if self.clock.live else 0  # (it came out with the last packet)
        if self.rate is not None and not self.rate.keep(now_mono / 1e9 if self._hurried else None):
            c.dropped_rate += 1  # not analysed at the reduced rate (MUST-08 AC3), or in a hurry; no sequence number
            return
        seq = self._seq
        self._seq += 1
        try:  # before the sample is published or dropped (K01): a request for it finds its timeline
            self.ring.mark_sample(seq, generation)
        except Exception as exc:
            self._media_failed("sample mark", exc)

        if self.clock.live:
            lease = self.transport.acquire()
        else:
            lease = None
            while lease is None:  # video-clock mode: wait for a slot, never drop (MUST-13 AC2)
                if self.stop_event.is_set() or getattr(self.transport, "closed", False):
                    # Stopped while waiting: the sample never entered the run. It is not counted and
                    # its number stays unused (next_seq), so S equals the sum of the outcome buckets.
                    c.samples -= 1
                    self._seq = seq
                    return
                lease = self.transport.acquire(timeout_s=_ACQUIRE_WAIT_S)
        if lease is None:
            c.dropped_no_slot += 1
            c.last_degrade_ns = now_mono
            info = self.resizer.geometry(frame.width, frame.height)
            self.transport.publish_drop(self._meta(seq, frame, pts_s, offset_ticks, t_recv, reorder_ns, info))
            return
        try:
            info = self.resizer.resize_into(frame, lease.array)
        except Exception as exc:
            # The sample keeps its number: the consumer sees a gap and marks it as skipped.
            self.transport.abandon(lease)
            c.resize_errors += 1
            c.last_error = safe_exc(exc)
            return
        if self.transport.publish(lease, self._meta(seq, frame, pts_s, offset_ticks, t_recv, reorder_ns, info)) is False:
            c.dropped_transport += 1  # lost between processes; the consumer sees a sequence gap
            c.last_degrade_ns = now_mono

    @property
    def next_seq(self) -> int:
        """The sequence number the next analysed sample takes."""
        return self._seq

    def _meta(self, seq: int, frame, pts_s: float, offset_ticks: int, t_recv: int, reorder_ns: int, info) -> SampleMeta:
        if self.clock.live:  # receive time until RTCP sender reports are mapped (SHOULD-10)
            t_capture, capture_source = t_recv, "recv"
        else:  # video-clock mode: the PTS, like the schedules (K03); t_recv follows the DTS
            t_capture, capture_source = int(round(pts_s * 1e9)), "pts"
        return SampleMeta(
            channel_id=self.cfg.id,
            channel_idx=self.idx,
            seq=seq,
            pts=frame.pts + offset_ticks,
            pts_s=pts_s,
            t_recv_ns=t_recv,
            t_capture_ns=t_capture,
            capture_source=capture_source,
            t_sampled_ns=self.clock.now_ns(),
            resize=info,
            keyframe=bool(frame.key_frame),
            reorder_ns=reorder_ns,
        )
