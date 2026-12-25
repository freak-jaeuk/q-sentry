"""Stream parameters needed to decode or remux ring packets later (MUST-06 AC1, AC3).

A ring holds compressed packets only. To decode a snapshot or to write a clip the media worker also
needs the codec, its extradata (avcC/hvcC, or Annex B parameter sets from an RTSP SDP), the frame
size and the time base of the segment the packets came from. Parameters can change between
segments (a camera that rebooted with another resolution), so the channel runner keeps one
:class:`StreamParamsRegistry` per channel: each segment publishes its parameters, and the registry
hands out a new *version* only when they differ from the previous segment's. Ring packets carry
that version (``RingPacket.params_version``).
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True, slots=True)
class StreamParams:
    codec: str  # FFmpeg decoder name: "h264", "hevc", ...
    extradata: bytes  # avcC/hvcC or Annex B parameter sets; empty when they come in-band only
    width: int
    height: int
    time_base: Fraction
    pix_fmt: str | None = None
    has_b_frames: bool = False
    frame_rate: Fraction | None = None  # average rate when known (last-frame duration in clips)

    @staticmethod
    def from_stream(stream) -> "StreamParams":
        """Parameters of a demuxed PyAV video stream (call on the thread that owns the container)."""
        cc = stream.codec_context
        tb = stream.time_base
        rate = stream.average_rate or stream.guessed_rate
        return StreamParams(
            codec=str(cc.name),
            extradata=bytes(cc.extradata or b""),
            width=int(cc.width or 0),
            height=int(cc.height or 0),
            time_base=Fraction(tb.numerator, tb.denominator),
            pix_fmt=cc.pix_fmt,
            has_b_frames=bool(cc.has_b_frames),
            frame_rate=Fraction(rate.numerator, rate.denominator) if rate else None,
        )

    def same_bitstream(self, other: "StreamParams | None") -> bool:
        """True when packets of ``other`` can follow packets of ``self`` in one decoder and one clip.
        Only what the bitstream and the container need counts; probe details (pix_fmt before the
        first decode, B-frame flag, rate) may differ between two opens of the same stream."""
        return other is not None and (
            self.codec == other.codec and self.extradata == other.extradata and self.width == other.width
            and self.height == other.height and self.time_base == other.time_base)

    def frame_step_ticks(self) -> int | None:
        """Nominal frame duration in time-base ticks, from the average rate."""
        if not self.frame_rate or self.frame_rate <= 0:
            return None
        step = round(1 / (self.frame_rate * self.time_base))
        return step if step > 0 else None

    def describe(self) -> dict:
        return {
            "codec": self.codec, "width": self.width, "height": self.height,
            "time_base": f"{self.time_base.numerator}/{self.time_base.denominator}",
            "extradata_bytes": len(self.extradata),
            "extradata_sha256": hashlib.sha256(self.extradata).hexdigest()[:16] if self.extradata else None,
            "has_b_frames": self.has_b_frames,
        }


class StreamParamsRegistry:
    """Versions of one channel's stream parameters. Written by the channel thread once per segment,
    read by the media worker; thread-safe. Keeps the ``keep`` most recent versions."""

    def __init__(self, keep: int = 8) -> None:
        self._keep = max(1, int(keep))
        self._lock = threading.Lock()
        self._versions: OrderedDict[int, StreamParams] = OrderedDict()
        self._current = -1

    def publish(self, params: StreamParams) -> int:
        """Register the parameters of a new segment; returns its version (unchanged when the
        bitstream parameters equal the current version's)."""
        with self._lock:
            cur = self._versions.get(self._current)
            if cur is not None and cur.same_bitstream(params):
                return self._current
            self._current += 1
            self._versions[self._current] = params
            while len(self._versions) > self._keep:
                self._versions.popitem(last=False)
            return self._current

    def get(self, version: int) -> StreamParams | None:
        with self._lock:
            return self._versions.get(version)

    @property
    def version(self) -> int:
        """Current version (-1 before the first segment)."""
        return self._current
