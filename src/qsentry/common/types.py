"""Data types shared by ingest, transport, inference, metrics and sinks."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # the tracker package imports this module
    from ..track.channel import TrackReport
    from .event_types import RuleOutput


class ProductClass(enum.IntEnum):
    """Fixed product class ids. Adapters map model labels onto these."""

    PERSON = 0
    BICYCLE = 1
    CAR = 2
    MOTORCYCLE = 3
    BUS = 4
    TRUCK = 5

    @classmethod
    def from_name(cls, name: str) -> "ProductClass":
        return cls[name.strip().upper()]

    @property
    def label(self) -> str:
        return self.name.lower()


NUM_PRODUCT_CLASSES = len(ProductClass)


class ResizeMode(str, enum.Enum):
    STRETCH = "stretch"
    LETTERBOX = "letterbox"


@dataclass(frozen=True, slots=True)
class ProbeInfo:
    """What we learned about a stream when it was opened (MUST-01 AC5)."""

    codec: str
    width: int
    height: int
    fps: float | None
    time_base: Fraction
    has_b_frames: bool
    has_audio: bool
    profile: str | None = None
    bit_rate: int | None = None
    pix_fmt: str | None = None

    def as_dict(self) -> dict:
        return {
            "codec": self.codec,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "time_base": f"{self.time_base.numerator}/{self.time_base.denominator}",
            "has_b_frames": self.has_b_frames,
            "has_audio": self.has_audio,
            "profile": self.profile,
            "bit_rate": self.bit_rate,
            "pix_fmt": self.pix_fmt,
        }


@dataclass(frozen=True, slots=True)
class ResizeInfo:
    """Geometry of the resize from the source frame into the model input buffer.

    A point (x_dst, y_dst) in the model input maps back to the source frame as
    x_src = (x_dst - pad_x) / scale_x and y_src = (y_dst - pad_y) / scale_y.
    """

    mode: ResizeMode
    src_w: int
    src_h: int
    dst_w: int
    dst_h: int
    scale_x: float
    scale_y: float
    pad_x: int = 0
    pad_y: int = 0

    def boxes_to_source(self, boxes: np.ndarray) -> np.ndarray:
        """Map xyxy boxes from model-input pixels to source pixels (returns a new array)."""
        out = np.asarray(boxes, dtype=np.float32).copy()
        out[:, [0, 2]] = (out[:, [0, 2]] - self.pad_x) / self.scale_x
        out[:, [1, 3]] = (out[:, [1, 3]] - self.pad_y) / self.scale_y
        return out


@dataclass(slots=True)
class SampleMeta:
    """Metadata of one sampled frame travelling from ingest to inference.

    Times ending in ``_ns`` come from the pipeline clock (monotonic in live mode, PTS-derived
    in video-clock mode). ``t_capture_ns`` is an estimate: until RTCP sender-report mapping
    exists (SHOULD-10) it equals ``t_recv_ns`` in live mode and ``capture_source`` says so
    (``"recv"``). In video-clock mode (P2R-47, contract K03) it is ``round(pts_s * 1e9)`` with
    ``capture_source`` ``"pts"`` (design 3장: everything written there derives from PTS;
    ``t_recv_ns`` stays the DTS-driven receive clock and is used for latency only).

    ``reorder_ns`` (live mode): the part of the time since ``t_recv_ns`` that the B-frames cost. Some pictures come out
    of the decoder only with a later packet, so they waited for the camera and not for this program; and where a
    camera sends several at once, by the DTS, which ``t_recv_ns`` follows, all but the last look late. Latency and
    frame age are recorded with that time; whether a sample is too old or the host too slow is judged without it.

    The fields travel between processes in the shared-memory PUBLISH record
    (``transport.shm.CODEC_FIELDS``, pinned by a unit test): a new field needs the codec to carry it.
    The packet ring's timeline generation of a sample is therefore not a field here; the channel
    runner records it in the ring by sequence number (``PacketRing.mark_sample``).
    """

    channel_id: str
    channel_idx: int
    seq: int
    pts: int
    pts_s: float
    t_recv_ns: int
    t_capture_ns: int
    capture_source: str
    t_sampled_ns: int
    resize: ResizeInfo
    keyframe: bool = False
    reorder_ns: int = 0


@dataclass(slots=True)
class Detections:
    """Struct-of-arrays detections in source-frame pixel coordinates."""

    boxes: np.ndarray  # (N, 4) float32 x1, y1, x2, y2
    scores: np.ndarray  # (N,) float32 in [0, 1]
    classes: np.ndarray  # (N,) int16 ProductClass values

    @staticmethod
    def empty() -> "Detections":
        return Detections(
            boxes=np.zeros((0, 4), np.float32),
            scores=np.zeros((0,), np.float32),
            classes=np.zeros((0,), np.int16),
        )

    def __len__(self) -> int:
        return int(self.scores.shape[0])

    def count(self, cls: ProductClass) -> int:
        return int(np.count_nonzero(self.classes == int(cls)))


class ResultStatus(str, enum.Enum):
    """Outcome of one sample. Every sample with a sequence number gets exactly one result.

    Downstream (tracker, rules) must treat every status other than ``OK`` as "no observation"
    for that sample, never as "observed, nothing detected".
    """

    OK = "ok"
    DROPPED_AGE = "dropped_age"  # not inferred: frame older than the age limit (MUST-08 AC3)
    DROPPED_NO_SLOT = "dropped_no_slot"  # not inferred: no free transport slot at ingest (live mode)
    ERROR = "error"  # inference failed for this sample


@dataclass(slots=True)
class InferResult:
    meta: SampleMeta
    status: ResultStatus
    detections: Detections
    model_id: str
    model_sha256: str
    precision: str
    t_infer_start_ns: int = 0
    t_infer_end_ns: int = 0
    t_emit_ns: int = 0
    error: str | None = None
    extra: dict = field(default_factory=dict)
    # sha256 over the manifest file and the effective class thresholds (detector configuration
    # lineage, MUST-02 AC4); empty when the producer of the result does not know it.
    config_sha256: str = ""
    # Tracker output for this sample (``ok`` results with tracking on): confirmed and lost tracks
    # with their ids and states, and the confirmed track id of every detection (MUST-03).
    track: TrackReport | None = None
    # Rule engine output for this sample (channels with rules, every status; MUST-04) and the
    # thread CPU time the rule engine spent on it (performance only).
    rules: RuleOutput | None = None
    rules_ms: float | None = None
