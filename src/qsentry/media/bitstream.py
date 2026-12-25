"""H.264 / H.265 bitstream helpers for remuxing ring packets without re-encoding (MUST-06 AC1).

Packets from MP4 files are length-prefixed (AVCC/HVCC, the length size is in the avcC/hvcC
extradata); packets from RTSP are Annex B (start codes). The clip writer hands the MP4 muxer
Annex B packets with the parameter sets in front of the first keyframe; PyAV then takes the
extradata from that packet (``extract_extradata`` bitstream filter) and the muxer writes avcC/hvcC
and length-prefixed samples again. Written from ISO/IEC 14496-15 (avcC, hvcC layouts) and
ITU-T H.264/H.265 Annex B (start codes).
"""

from __future__ import annotations

START_CODE = b"\x00\x00\x00\x01"
_H2645 = ("h264", "hevc")


def is_length_prefixed(codec: str, extradata: bytes) -> bool:
    return nal_length_size(codec, extradata) is not None


def nal_length_size(codec: str, extradata: bytes) -> int | None:
    """NAL length-field size of AVCC/HVCC packets, or None for Annex B (or unknown codecs)."""
    if codec not in _H2645 or not extradata or extradata[0] != 1:
        return None
    if codec == "h264" and len(extradata) >= 7:
        return (extradata[4] & 0x03) + 1
    if codec == "hevc" and len(extradata) >= 23:
        return (extradata[21] & 0x03) + 1
    return None


def parameter_sets(codec: str, extradata: bytes) -> list[bytes]:
    """NAL units of the extradata (SPS/PPS, VPS/SPS/PPS and SEI arrays of hvcC), without start
    codes. Raises ValueError for truncated avcC/hvcC."""
    if not extradata or codec not in _H2645:
        return []
    if extradata[0] != 1:
        return split_annexb(extradata)
    nals: list[bytes] = []
    if codec == "h264":
        if len(extradata) < 7:
            raise ValueError("truncated avcC")
        pos = 5
        for count_mask in (0x1F, 0xFF):  # SPS count (5 bits), then PPS count (8 bits)
            if pos >= len(extradata):
                raise ValueError("truncated avcC")
            count = extradata[pos] & count_mask
            pos += 1
            for _ in range(count):
                pos = _read_nal(extradata, pos, nals)
        return nals
    if len(extradata) < 23:
        raise ValueError("truncated hvcC")
    arrays = extradata[22]
    pos = 23
    for _ in range(arrays):
        if pos + 3 > len(extradata):
            raise ValueError("truncated hvcC")
        count = int.from_bytes(extradata[pos + 1:pos + 3], "big")
        pos += 3
        for _ in range(count):
            pos = _read_nal(extradata, pos, nals)
    return nals


def _read_nal(buf: bytes, pos: int, out: list[bytes]) -> int:
    if pos + 2 > len(buf):
        raise ValueError("truncated parameter set")
    size = int.from_bytes(buf[pos:pos + 2], "big")
    pos += 2
    if pos + size > len(buf):
        raise ValueError("truncated parameter set")
    out.append(bytes(buf[pos:pos + size]))
    return pos + size


def split_annexb(data: bytes) -> list[bytes]:
    """NAL units of an Annex B byte stream (3- or 4-byte start codes)."""
    nals: list[bytes] = []
    i = data.find(b"\x00\x00\x01")
    while i >= 0:
        start = i + 3
        j = data.find(b"\x00\x00\x01", start)
        # A NAL never ends in a zero byte (rbsp stop bit): zeros before the next start code are
        # the leading byte of a 4-byte start code or trailing_zero_8bits.
        nal = data[start:] if j < 0 else data[start:j].rstrip(b"\x00")
        if nal:
            nals.append(bytes(nal))
        i = j
    return nals


def annexb(nals: list[bytes]) -> bytes:
    return b"".join(START_CODE + nal for nal in nals)


def length_prefixed_to_annexb(data: bytes, length_size: int) -> bytes:
    """Replace the NAL length fields of an AVCC/HVCC packet with 4-byte start codes. Raises
    ValueError for a length field that runs past the packet."""
    out = bytearray()
    pos = 0
    n = len(data)
    while pos + length_size <= n:
        size = int.from_bytes(data[pos:pos + length_size], "big")
        pos += length_size
        if size == 0:
            continue
        if pos + size > n:
            raise ValueError("NAL length past the end of the packet")
        out += START_CODE
        out += data[pos:pos + size]
        pos += size
    return bytes(out)
