"""Alarm snapshots re-decoded from the packet ring at source resolution (MUST-06 AC3, MUST-05 AC5;
design 10장 7 option B).

``decode_frame`` decodes the ring packets from the keyframe at or before the target with a fresh
decoder configured like ``ingest/decoder.py`` (one thread, no frame threading) and picks the frame
whose pts equals the target pts; when no frame has exactly that pts (target given by media time
only, or the frame was lost), it picks the last frame with pts <= target and reports
``exact=False``. The work is bounded by ``max_frames`` decoded frames. When no frame at or before
the target decodes it raises ``NoDecodableFrame``: the packet it started from may be a damaged one
that the demuxer flagged as a keyframe, and the caller retries once from the keyframe before
(``MediaWorker``). ``draw_boxes`` draws box outlines and labels into an RGB array with numpy;
``encode_jpeg`` encodes it with FFmpeg's mjpeg encoder (one thread, bit-exact: no encoder version
string in the file).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Sequence

import av
import numpy as np
from av.video.reformatter import ColorRange

from . import font
from .params import StreamParams
from .timeline import TimelineTicks

BOX_COLOR = (255, 255, 0)  # yellow: stands out on day scenes and on grey IR night scenes
LABEL_BG = (0, 0, 0)
DEFAULT_MAX_FRAMES = 300


class SnapshotError(RuntimeError):
    """The snapshot cannot be made; the message is the reason (no paths, no URLs)."""


class NoDecodableFrame(SnapshotError):
    """No frame at or before the target decoded from the first packet's keyframe."""


@dataclass(slots=True)
class SnapshotFrame:
    rgb: np.ndarray  # H x W x 3 uint8 at source resolution
    pts: int  # timeline ticks
    t_s: float  # media time
    exact: bool  # pts equals the target pts
    frames_decoded: int
    keyframe_t: float | None
    corrupt: bool = False
    decode_errors: int = 0


def decode_frame(packets: Sequence, params: StreamParams, *, target_pts: int | None, target_s: float,
                 max_frames: int = DEFAULT_MAX_FRAMES) -> SnapshotFrame:
    """Decode ``packets`` (ring packets in decode order, starting at a keyframe) up to the target."""
    if not packets or not packets[0].keyframe:
        raise SnapshotError("no keyframe at or before the target in the packet ring")
    ticks = TimelineTicks(params.time_base)
    target = int(target_pts) if target_pts is not None else ticks.to_ticks(target_s)
    cc = av.CodecContext.create(params.codec, "r")
    if params.extradata:
        cc.extradata = params.extradata
    cc.thread_count = 1  # before the first decode call, which opens the codec
    cc.thread_type = "NONE"
    version = packets[0].params_version
    keyframe_t = packets[0].pts_s
    best = None
    best_pts = 0
    decoded = 0
    errors = 0
    done = False

    def take(frames) -> bool:
        nonlocal best, best_pts, decoded
        for f in frames:
            decoded += 1
            if f.pts is not None and f.pts <= target:
                best, best_pts = f, f.pts
            if f.pts is not None and f.pts >= target:
                return True
            if decoded >= max_frames:
                raise SnapshotError(f"target not reached within {max_frames} decoded frames")
        return False

    for p in packets:
        if p.params_version != version:
            break  # another segment: its frames cannot belong to this decode
        pts, dts = ticks(p)
        pkt = av.Packet(p.data)
        pkt.time_base = params.time_base
        pkt.pts = pts
        pkt.dts = dts
        if p.keyframe:
            pkt.is_keyframe = True
        try:
            frames = cc.decode(pkt)
        except av.error.FFmpegError:
            errors += 1  # like the ingest decoder: skip the packet
            continue
        if take(frames):
            done = True
            break
    if not done:
        try:
            take(cc.decode(None))
        except av.error.FFmpegError:
            errors += 1
    if best is None:
        raise NoDecodableFrame("no decodable frame at or before the target"
                               + (f" ({errors} decode errors)" if errors else ""))
    rgb = best.reformat(format="rgb24", threads=1).to_ndarray()
    return SnapshotFrame(rgb=rgb, pts=best_pts, t_s=ticks.to_seconds(best_pts), exact=best_pts == target,
                         frames_decoded=decoded, keyframe_t=keyframe_t, corrupt=bool(best.is_corrupt),
                         decode_errors=errors)


def box_thickness(height: int) -> int:
    """2 px up to 720p-class frames, 3 px above."""
    return 2 if height < 1000 else 3


def draw_boxes(img: np.ndarray, boxes: Sequence, labels: Sequence[str] = (), *, color=BOX_COLOR,
               thickness: int | None = None, mask: np.ndarray | None = None) -> int:
    """Draw box outlines (``thickness`` px inside each box edge that lies in the image) and labels
    into ``img`` (H x W x 3, modified in place). Boxes are (x1, y1, x2, y2) source pixels; boxes
    that are not finite or lie outside the image are skipped. ``mask`` (H x W bool), when given,
    marks every pixel drawn. Returns the number of boxes drawn."""
    h, w = img.shape[:2]
    t = int(thickness) if thickness else box_thickness(h)
    col = np.asarray(color, dtype=img.dtype)
    drawn = 0
    for i, b in enumerate(boxes):
        try:
            x1, y1, x2, y2 = (float(v) for v in b)
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        left, right = math.floor(x1), math.ceil(x2) - 1  # inclusive pixel bounds of the box
        top, bottom = math.floor(y1), math.ceil(y2) - 1
        if right < 0 or bottom < 0 or left >= w or top >= h or right < left or bottom < top:
            continue
        l, r = max(left, 0), min(right, w - 1)
        tp, bt = max(top, 0), min(bottom, h - 1)
        if top >= 0:
            _fill(img, mask, col, tp, min(tp + t, bt + 1), l, r + 1)
        if bottom <= h - 1:
            _fill(img, mask, col, max(bt - t + 1, tp), bt + 1, l, r + 1)
        if left >= 0:
            _fill(img, mask, col, tp, bt + 1, l, min(l + t, r + 1))
        if right <= w - 1:
            _fill(img, mask, col, tp, bt + 1, max(r - t + 1, l), r + 1)
        drawn += 1
        label = str(labels[i]) if i < len(labels) and labels[i] else ""
        if label:
            _draw_label(img, mask, col, label, l, tp, t)
    return drawn


def _fill(img, mask, col, y0: int, y1: int, x0: int, x1: int) -> None:
    if y1 > y0 and x1 > x0:
        img[y0:y1, x0:x1] = col
        if mask is not None:
            mask[y0:y1, x0:x1] = True


def _draw_label(img, mask, col, text: str, x: int, top: int, t: int) -> None:
    h, w = img.shape[:2]
    bits = font.render(text, scale=t)
    if bits.size == 0:
        return
    pad = t
    bh, bw = bits.shape[0] + 2 * pad, bits.shape[1] + 2 * pad
    if bh > h or bw > w:
        return
    y = top - bh if top - bh >= 0 else min(top + t, h - bh)  # above the box, else inside it
    x = min(max(x, 0), w - bw)
    _fill(img, mask, np.asarray(LABEL_BG, dtype=img.dtype), y, y + bh, x, x + bw)
    region = img[y + pad:y + pad + bits.shape[0], x + pad:x + pad + bits.shape[1]]
    region[bits] = col


def qscale_for_quality(quality: int) -> int:
    """Map a 1..100 quality (higher is better, like libjpeg) to the mjpeg quantiser 31..2."""
    q = max(1, min(100, int(quality)))
    return max(2, min(31, round(2 + (100 - q) * 29 / 99)))


def encode_jpeg(rgb: np.ndarray, quality: int) -> bytes:
    """JPEG (full-range 4:2:0) of an RGB array with FFmpeg's mjpeg encoder."""
    h, w = rgb.shape[:2]
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
    yuv = frame.reformat(format="yuv420p", dst_color_range=ColorRange.JPEG, threads=1)
    enc = av.CodecContext.create("mjpeg", "w")
    enc.width = w
    enc.height = h
    enc.pix_fmt = "yuv420p"
    enc.color_range = ColorRange.JPEG
    enc.time_base = Fraction(1, 25)
    enc.thread_count = 1
    q = qscale_for_quality(quality)
    enc.qmin = q
    enc.qmax = q
    enc.options = {"flags": "+bitexact"}
    return b"".join(bytes(p) for p in (*enc.encode(yuv), *enc.encode(None)))


def make_snapshot(packets: Sequence, params: StreamParams, *, target_pts: int | None, target_s: float,
                  boxes: Sequence = (), labels: Sequence[str] = (), quality: int = 85,
                  max_frames: int = DEFAULT_MAX_FRAMES) -> tuple[bytes, SnapshotFrame, int]:
    """Decode the target frame, draw the boxes, encode the JPEG: (jpeg, frame, boxes drawn)."""
    frame = decode_frame(packets, params, target_pts=target_pts, target_s=target_s, max_frames=max_frames)
    drawn = draw_boxes(frame.rgb, boxes, labels)
    return encode_jpeg(frame.rgb, quality), frame, drawn
