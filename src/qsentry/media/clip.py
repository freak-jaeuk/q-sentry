"""Video-only fragmented MP4 clips remuxed from ring packets without re-encoding (MUST-06 AC1, AC2).

``ClipWriter`` takes ring packets in decode order, starting at a timed keyframe, and muxes them
with FFmpeg's mp4 muxer (``movflags=frag_keyframe+empty_moov+default_base_moof``: an init segment,
then one fragment per GOP, so a clip being written is already playable up to its last complete
GOP). Only one video stream is ever added: no audio (개인정보 보호법 25조⑤).

Timestamps: packets are converted to timeline ticks (``timeline.py``) and rebased so that the
first keyframe has pts 0. With B-frames the first dts is then negative; the muxer shifts the
whole track so that decoding starts at 0 (no edit list in fragmented output), so the container's
first presentation time is the stream's reorder delay (e.g. 2 frames). Missing timestamps are
filled: dts from pts (no B-frames) or the previous dts plus one frame, pts from dts; dts is kept
strictly increasing and pts >= dts. Leading pictures of an open GOP (pts before the first
keyframe) cannot be decoded without the previous GOP and are dropped.

Bitstream: H.264/H.265 packets are handed to the muxer in Annex B form with the parameter sets
of the extradata in front of the first keyframe; PyAV extracts the extradata from that packet
(``extract_extradata`` bitstream filter) and the muxer writes avcC/hvcC and length-prefixed
samples. Other codecs pass through unchanged. A length-prefixed (mp4) packet whose NAL length runs
past its end (a damaged packet, or the partial last packet of a cut file) is skipped and counted in
``malformed``, as the ingest decoder skips a packet it cannot decode; the clip goes on (the frames
that refer to it decode with concealment). Only a malformed first keyframe fails the clip.

Output: written through a non-seekable file object, so the muxer writes strictly sequentially;
the object counts and hashes the bytes as they are written (sha256 without reading the file back).
``fflags=+bitexact`` and no metadata: the same packets give the same bytes. The clip path opens by
the rule of ``common.safe_files`` (P2D-10): never through a link, never waiting on a FIFO, only a
regular file of this user with one name, truncated only after these checks, new files 0640.
Anything else planted there (a FIFO, a hard link, another user's file) raises ``RefusedFileError``
(an OSError, or ENXIO for a FIFO without a reader) before anything is written, and the entry is left
as it was: the worker ends the clip FAILED.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import av

from ..common import safe_files
from . import bitstream
from .params import StreamParams
from .storage import fsync_dir
from .timeline import TimelineTicks

MOVFLAGS = "frag_keyframe+empty_moov+default_base_moof"
FILE_MODE = safe_files.FILE_MODE  # 0640


class ClipError(RuntimeError):
    """The clip cannot be written; the message is the reason (no paths, no URLs)."""


class _HashingFile:
    """Write-only, non-seekable file for the muxer: counts and hashes the bytes it writes."""

    def __init__(self, fd: int) -> None:
        self._fd: int | None = fd
        self.size = 0
        self.sha = hashlib.sha256()

    def write(self, data) -> int:
        view = memoryview(data)
        done = 0
        while done < len(view):
            done += os.write(self._fd, view[done:])  # type: ignore[arg-type]
        self.sha.update(view)
        self.size += done
        return done

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False

    def sync(self) -> None:
        if self._fd is not None:
            os.fsync(self._fd)

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)


def _has_parameter_sets(codec: str, annexb_data: bytes) -> bool:
    for nal in bitstream.split_annexb(annexb_data):
        if codec == "h264" and (nal[0] & 0x1F) == 7:
            return True
        if codec == "hevc" and ((nal[0] >> 1) & 0x3F) == 33:
            return True
    return False


class ClipWriter:
    def __init__(self, path: Path, params: StreamParams, *, step_ticks: int, fsync: bool = True) -> None:
        self.path = Path(path)
        self.params = params
        self.step = max(1, int(step_ticks))
        self._fsync = fsync
        self._ticks = TimelineTicks(params.time_base)
        self._h2645 = params.codec in ("h264", "hevc")
        self._length_size = bitstream.nal_length_size(params.codec, params.extradata)
        try:
            self._prefix = bitstream.annexb(bitstream.parameter_sets(params.codec, params.extradata))
        except ValueError as exc:
            raise ClipError(f"malformed extradata: {exc}") from None
        self._base: int | None = None
        self._key_pts = 0
        self._first_gop = True
        self._last_dts: int | None = None
        self.max_pts: int | None = None  # rebased ticks
        self.packets = 0
        self.keyframes = 0
        self.dropped_leading = 0
        self.malformed = 0  # packets skipped: NAL length past the end of the packet
        self._closed = False
        fd = safe_files.open_output(self.path, append=False)  # a refused entry raises, untouched
        self._file = _HashingFile(fd)
        try:
            self._out = av.open(self._file, mode="w", format="mp4",
                                options={"movflags": MOVFLAGS, "fflags": "+bitexact"})
            self._stream = self._out.add_mux_stream(params.codec, width=params.width, height=params.height)
            self._stream.time_base = params.time_base
        except BaseException:
            self._file.close()
            _unlink(self.path)
            raise

    @property
    def bytes_written(self) -> int:
        return self._file.size

    def covered_s(self) -> float:
        """Seconds from the first keyframe to the end of the last frame written."""
        if self.max_pts is None:
            return 0.0
        return self._ticks.to_seconds(self.max_pts + self.step)

    def write(self, packet) -> bool:
        """Mux one ring packet. Returns False for a packet not written: a dropped leading picture,
        or a malformed packet after the first (``malformed``). Raises ClipError for a bad first
        packet, OSError/av.error.FFmpegError for I/O and muxer errors."""
        pts, dts = self._ticks(packet)
        if self._base is None:
            if not packet.keyframe or pts is None:
                raise ClipError("a clip must start at a keyframe with a timestamp")
        elif self._first_gop and not packet.keyframe and pts is not None and pts < self._key_pts:
            self.dropped_leading += 1
            return False
        data = packet.data
        if self._h2645 and self._length_size is not None:
            try:
                data = bitstream.length_prefixed_to_annexb(data, self._length_size)
            except ValueError as exc:
                if self._base is None:
                    raise ClipError(f"malformed packet: {exc}") from None
                self.malformed += 1  # skipped before it changes any state of the clip
                return False
        if self._base is None:
            self._base = self._key_pts = pts
        elif packet.keyframe:
            self._first_gop = False
        base = self._base
        pts = None if pts is None else pts - base
        dts = None if dts is None else dts - base
        last = self._last_dts
        if dts is None:
            if pts is not None and (not self.params.has_b_frames or last is None):
                dts = pts
            elif pts is not None:
                dts = min(pts, last + self.step)
            else:
                dts = 0 if last is None else last + self.step
        if last is not None and dts <= last:
            dts = last + 1
        if pts is None or pts < dts:
            pts = dts
        if self._h2645 and self.packets == 0:
            data = self._prefix + data
            if not _has_parameter_sets(self.params.codec, data):
                raise ClipError("no parameter sets (SPS) for the first keyframe")
        pkt = av.Packet(data)
        pkt.stream = self._stream
        pkt.time_base = self.params.time_base
        pkt.pts = pts
        pkt.dts = dts
        pkt.duration = self.step
        pkt.is_keyframe = bool(packet.keyframe)
        self._out.mux_one(pkt)
        self._last_dts = dts
        self.max_pts = pts if self.max_pts is None else max(self.max_pts, pts)
        self.packets += 1
        if packet.keyframe:
            self.keyframes += 1
        return True

    def finish(self) -> tuple[int, str]:
        """Write the trailer and close: (size in bytes, sha256 hex). With ``fsync`` the file and
        its folder entry are durable before this returns."""
        if self._closed:
            raise ClipError("clip already closed")
        self._closed = True
        try:
            self._out.close()
            if self._fsync:
                self._file.sync()
        finally:
            self._file.close()
        if self._fsync:
            fsync_dir(self.path.parent)
        return self._file.size, self._file.sha.hexdigest()

    def abort(self) -> bool:
        """Close without keeping anything and remove the file. False if the file could not be
        removed (a failing disk may refuse that too)."""
        if not self._closed:
            self._closed = True
            try:
                self._out.close()
            except Exception:  # the trailer of a failed write fails too
                pass
            try:
                self._file.close()
            except OSError:
                pass
        return _unlink(self.path)


def _unlink(path: Path) -> bool:
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    return True
