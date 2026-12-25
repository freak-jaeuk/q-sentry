"""Ring packet timestamps on the channel timeline.

``RingPacket.pts``/``dts`` are the stream's own ticks; ``pts_s`` is the channel media time, which
for a looping file includes the loop offset (``ChannelRunner``: ``pts * tb + offset``). The
snapshot decoder and the clip writer work in *timeline ticks* (stream time base, offset included):
the offset of a packet is ``round(pts_s / tb) - pts``; packets without a pts take the offset of the
last packet that had one. That is the same value as ``SampleMeta.pts`` (and ``MediaRequest.pts``).
"""

from __future__ import annotations

from fractions import Fraction


class TimelineTicks:
    __slots__ = ("_num", "_den", "offset")

    def __init__(self, time_base: Fraction) -> None:
        self._num = time_base.numerator
        self._den = time_base.denominator
        self.offset: int | None = None

    def to_ticks(self, seconds: float) -> int:
        return round(seconds * self._den / self._num)

    def to_seconds(self, ticks: int) -> float:
        return ticks * self._num / self._den

    def __call__(self, packet) -> tuple[int | None, int | None]:
        """(pts, dts) of a ring packet in timeline ticks (None stays None)."""
        if packet.pts is not None and packet.pts_s is not None:
            self.offset = self.to_ticks(packet.pts_s) - packet.pts
        off = self.offset or 0
        return (None if packet.pts is None else packet.pts + off,
                None if packet.dts is None else packet.dts + off)
