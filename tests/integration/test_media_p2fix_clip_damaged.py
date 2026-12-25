"""P2R-38 through the real file demux: a ChannelRunner (video-clock mode) reads damaged copies of the
people clip and the media worker cuts clips and snapshots from its packet ring.

* one P-frame whose second NAL length runs past the packet: the clip was FAILED and deleted; now
  COMPLETE without that packet (``detail.malformed_packets``);
* a damaged region whose first packet looks like an IDR slice, so the mp4 demuxer flags it as a
  keyframe: the snapshot after it was FAILED ("no decodable frame"); now it is decoded from the
  keyframe before;
* a faststart copy cut at 55 % (its last packet is partial): the clip was FAILED; now TRUNCATED
  "stream ended", as 16장 says for a stream end.
The damaged files are made in a temporary folder from the test clip."""

import hashlib
import tempfile
import threading
import unittest
from pathlib import Path

import av

from tests.integration.helpers import CLIPS
from tests.unit.test_media_helpers import read_clip
from qsentry.common.clock import VideoClock
from qsentry.common.config import ChannelConfig, RtspConfig
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.ingest.channel import ChannelRunner
from qsentry.ingest.resize import Resizer
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport

PEOPLE = CLIPS / "people_720p25_ippp.mp4"


def packet_layout(path: Path) -> list[tuple[int, int, bool]]:
    """(file position, size, keyframe flag) of every video packet, in decode order."""
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        return [(p.pos, p.size, bool(p.is_keyframe)) for p in c.demux(s) if p.size]


def garbage(n: int, seed: int) -> bytes:
    out = b""
    i = 0
    while len(out) < n:
        out += hashlib.sha256(f"{seed}:{i}".encode()).digest()
        i += 1
    return out[:n]


def broken_nal_length(dst: Path, index: int = 120) -> Path:
    """Packet ``index`` (a P-frame, 4.8 s) with its second NAL length field set past the packet."""
    data = bytearray(PEOPLE.read_bytes())
    pos, size, _ = packet_layout(PEOPLE)[index]
    first = int.from_bytes(data[pos:pos + 4], "big")
    assert 4 + first + 4 <= size, "the packet has a second NAL unit"
    data[pos + 4 + first:pos + 8 + first] = b"\xff\xff\xff\xff"
    dst.write_bytes(bytes(data))
    return dst


def fake_keyframe(dst: Path, first: int = 70, n: int = 3) -> Path:
    """Packets 70-72 (2.8 s, inside the GOP of the keyframe at 2.0 s) overwritten behind their first
    NAL length, the first starting like an IDR slice: the demuxer flags it as a keyframe."""
    data = bytearray(PEOPLE.read_bytes())
    layout = packet_layout(PEOPLE)
    for k in range(first, first + n):
        pos, size, _ = layout[k]
        body = bytearray(garbage(size - 4, k))
        if k == first:
            body[0] = 0x65
        data[pos + 4:pos + size] = body
    dst.write_bytes(bytes(data))
    flags = [k for k, (_, _, key) in enumerate(packet_layout(dst)) if key]
    assert first in flags, flags
    return dst


def cut_file(dst: Path, fraction: float = 0.55) -> Path:
    """A faststart copy (index first, so a cut copy still opens) cut at ``fraction`` of its size."""
    full = dst.with_name("faststart.mp4")
    with av.open(str(PEOPLE)) as i, av.open(str(full), "w", format="mp4", options={"movflags": "faststart"}) as o:
        s = i.streams.video[0]
        out = o.add_stream_from_template(s)
        for p in i.demux(s):
            if p.dts is None:
                continue
            p.stream = out
            o.mux(p)
    data = full.read_bytes()
    dst.write_bytes(data[:int(len(data) * fraction)])
    return dst


def run_file(path: Path, out: Path, clip_at: float, snap_at: float | None = None) -> dict:
    """Video-clock run of one file channel through a real ChannelRunner; at the samples of
    ``clip_at``/``snap_at`` a consumer (in place of the emit thread) asks for a clip (pre 2 s, post
    3 s) and a snapshot. Returns the final results by kind."""
    media = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), out, live=False)
    transport = InProcTransport((64, 64, 3), 16)
    runner = ChannelRunner(ChannelConfig(id="cam0", url=str(path), pacing="asap", ring_seconds=20.0), 0,
                           transport=transport, resizer=Resizer(64, 64), clock=VideoClock(),
                           counters=ChannelCounters("cam0"), rtsp=RtspConfig(), media=media)
    media.register_channel(0, "cam0", runner.ring, runner.stream_params.get)
    media.start()
    stop = threading.Event()
    pending = {MediaKind.CLIP: clip_at, MediaKind.SNAPSHOT: snap_at}

    def consume():
        while not stop.is_set():
            item = transport.receive(0.05)
            if item is None:
                continue
            m = item.meta
            for kind, at in list(pending.items()):
                if at is not None and m.pts_s >= at - 1e-9:
                    del pending[kind]
                    rel = f"cam0/ev_{kind.value}." + ("mp4" if kind is MediaKind.CLIP else "jpg")
                    assert media.request(MediaRequest(f"ev:{kind.value}", kind, "cam0", 0, "ev", m.pts_s, m.pts, rel,
                                                      boxes=((420.0, 150.0, 800.0, 700.0),), labels=("person",),
                                                      pre_s=2.0, post_s=3.0))
            if item.slot is not None:
                transport.release(item.slot)

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    runner.start()
    runner.join(120)  # it calls media.end_stream when the file ends
    stop.set()
    consumer.join(5)
    media.close()
    return {r.kind: r for r in media.poll_results() if r.state is not MediaState.GENERATING}


class DamagedFileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_damaged_p_frame_keeps_the_clip(self):
        src = broken_nal_length(self.dir / "p_frame.mp4")
        clip = run_file(src, self.dir / "media", 3.0)[MediaKind.CLIP]
        self.assertEqual(clip.state, MediaState.COMPLETE, clip)
        self.assertEqual((clip.start_t, clip.end_t), (0.0, 6.0))
        self.assertEqual((clip.detail["malformed_packets"], clip.detail["packets"]), (1, 149))
        info = read_clip(self.dir / "media/cam0/ev_clip.mp4")
        self.assertEqual(len(info["frames"]), 149)

    def test_fake_keyframe_before_the_snapshot_target(self):
        src = fake_keyframe(self.dir / "fake_key.mp4")
        results = run_file(src, self.dir / "media", 3.0, snap_at=3.2)
        snap = results[MediaKind.SNAPSHOT]
        self.assertEqual(snap.state, MediaState.COMPLETE, snap)
        self.assertEqual(snap.start_t, 3.2)
        self.assertTrue(snap.detail["exact"])
        self.assertEqual(snap.detail["keyframe_t"], 2.0)
        self.assertTrue((self.dir / "media/cam0/ev_snapshot.jpg").is_file())
        clip = results[MediaKind.CLIP]
        self.assertEqual(clip.state, MediaState.COMPLETE, clip)
        self.assertEqual(clip.detail["malformed_packets"], 3)  # the three overwritten packets

    def test_cut_file_ends_the_clip_truncated(self):
        src = cut_file(self.dir / "cut.mp4")
        clip = run_file(src, self.dir / "media", 3.0)[MediaKind.CLIP]
        self.assertEqual((clip.state, clip.detail["reason"]), (MediaState.TRUNCATED, "stream ended"), clip)
        self.assertEqual((clip.start_t, clip.end_t), (0.0, 4.0))
        self.assertEqual(clip.detail["malformed_packets"], 1)  # the partial last packet
        info = read_clip(self.dir / "media/cam0/ev_clip.mp4")
        self.assertEqual(len(info["frames"]), clip.detail["packets"])


if __name__ == "__main__":
    unittest.main()
