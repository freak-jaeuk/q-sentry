"""P2R-39 (C026): a keyframe interval across a timestamp jump is not a GOP.

A packet step forward by more than 5 s or back by more than 1 s (the packet ring's timeline-jump
thresholds) starts a new timeline: the GOP meter forgets its position there, so the probe GOP
(MUST-01 AC5) stays the stream's own and the media ring (``media_ring_min_s`` + longest GOP) is
not inflated for the rest of the channel's life.
"""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

import av

from tests import ROOT
from qsentry.common.clock import VideoClock
from qsentry.common.config import ChannelConfig, RtspConfig
from qsentry.ingest.channel import ChannelRunner
from qsentry.ingest.resize import Resizer
from qsentry.ingest.source import GopMeter
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport

CLIPS = ROOT / "tests/data/clips"
IPPP = CLIPS / "people_720p25_ippp.mp4"  # 8 s, 25 fps, a keyframe every 2 s
IBBP = CLIPS / "people_720p25_ibbp.mp4"


def make_jump_clip(dst: Path, src: Path, jump_s: float, copies: int = 2) -> Path:
    """``copies`` back-to-back copies of ``src`` without re-encoding, each after the first shifted by
    the clip length plus ``jump_s`` (an encoder restart or a recorder gap inside one file)."""
    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        s = inp.streams.video[0]
        o = out.add_stream_from_template(s)
        packets = [p for p in inp.demux(s) if p.size]
        tb = s.time_base
        length = max(p.pts for p in packets) + packets[-1].duration - min(p.pts for p in packets)
        shift = int(round(jump_s / tb))
        for k in range(copies):
            for p in packets:
                q = av.Packet(bytes(p))
                q.pts = p.pts + k * (length + shift)
                q.dts = p.dts + k * (length + shift)
                q.duration, q.time_base, q.is_keyframe = p.duration, tb, p.is_keyframe
                q.stream = o
                out.mux(q)
    return dst


class MediaStub:
    """Just enough of a MediaWorker for the runner to size its ring for media."""

    def tap(self, channel_idx, packet, params_version) -> None:
        pass

    def end_stream(self, channel_idx) -> None:
        pass


def drain(transport, stop: threading.Event) -> None:
    while not stop.is_set():
        item = transport.receive(0.05)
        if item is not None and item.slot is not None:
            transport.release(item.slot)


def run_channel(url: Path, *, media_ring_min_s: float = 0.0, transport=None, before_start=None,
                **runner_kw) -> ChannelRunner:
    """Run a file channel to its end (video-clock mode unless ``clock`` is given) with a consumer
    that releases the slots."""
    transport = transport or InProcTransport((64, 64, 3), 16)
    counters = ChannelCounters("cam0")
    runner = ChannelRunner(ChannelConfig(id="cam0", url=str(url), pacing="asap", ring_seconds=10), 0,
                           transport=transport, resizer=runner_kw.pop("resizer", None) or Resizer(64, 64),
                           clock=runner_kw.pop("clock", VideoClock()),
                           counters=counters, rtsp=RtspConfig(),
                           media=MediaStub() if media_ring_min_s > 0 else None, media_ring_min_s=media_ring_min_s,
                           **runner_kw)
    if before_start is not None:
        before_start(runner)
    stop = threading.Event()
    consumer = threading.Thread(target=drain, args=(transport, stop), daemon=True)
    consumer.start()
    runner.start()
    runner.join(120)
    stop.set()
    consumer.join(5)
    return runner


def feed(g: GopMeter, t0: float, n: int, fps: float = 25.0, gop: int = 50) -> float:
    """``n`` packets from ``t0`` on, a keyframe every ``gop`` packets starting with the first."""
    for i in range(n):
        g.on_packet(i % gop == 0, t0 + i / fps)
    return t0 + n / fps


class GopMeterJumpTests(unittest.TestCase):
    def test_forward_jump_at_a_keyframe_is_not_a_gop(self):
        g = GopMeter()
        end = feed(g, 0.0, 150)  # keyframes at 0, 2, 4 s; the next one would be at 6 s
        self.assertEqual(g.as_dict(), {"gop_frames": 50, "gop_s": 2.0})
        feed(g, end + 600.0, 150)  # the stream goes on 600 s later, starting with a keyframe
        self.assertEqual(g.as_dict(), {"gop_frames": 50, "gop_s": 2.0})

    def test_forward_jump_inside_a_gop_is_not_a_gop(self):
        g = GopMeter()
        end = feed(g, 0.0, 125)  # keyframes at 0, 2, 4 s, then 25 more packets
        for i in range(30):  # 120 s later, 30 packets without a keyframe, then keyframes every 2 s
            g.on_packet(False, end + 120.0 + i / 25)
        feed(g, end + 120.0 + 30 / 25, 150)
        self.assertEqual(g.as_dict(), {"gop_frames": 50, "gop_s": 2.0})

    def test_backward_jump_is_not_counted_into_a_gop(self):
        g = GopMeter()
        feed(g, 0.0, 125)  # keyframes at 0, 2, 4 s and 25 more packets up to 4.96 s
        for i in range(40):  # timestamps restart at 0: 40 packets without a keyframe
            g.on_packet(False, i / 25)
        feed(g, 1.6, 150)
        self.assertEqual(g.as_dict(), {"gop_frames": 50, "gop_s": 2.0})

    def test_jump_thresholds_are_the_packet_rings(self):
        # forward more than 5 s or back more than 1 s from the newest timestamp is a jump (PacketRing's
        # forward_jump_s / back_jump_s); +4.9 s and -0.9 s are not
        g = GopMeter()
        g.on_packet(True, 0.0)
        g.on_packet(False, 0.04)
        g.on_packet(True, 4.94)  # +4.9 s: one timeline, a 4.94 s GOP
        self.assertEqual(g.gop_s, 4.94)
        g.on_packet(False, 4.04)  # back 0.9 s from the newest (B-frame reorder range): no jump
        g.on_packet(True, 6.94)
        self.assertEqual((g.gop_s, g.gop_frames), (4.94, 2))
        g.on_packet(False, 12.14)  # +5.2 s: a jump, so 6.94 -> 14.14 is no GOP
        g.on_packet(True, 14.14)
        self.assertEqual(g.gop_s, 4.94)
        g.on_packet(False, 12.94)  # back 1.2 s: a jump again
        g.on_packet(True, 13.0)
        g.on_packet(True, 15.0)
        self.assertEqual((g.gop_s, g.gop_frames), (4.94, 2))

    def test_b_frame_reordering_and_untimed_packets_keep_the_measurement(self):
        # decode-order PTS of an IBBP stream step back by a few frames: no reset
        g = GopMeter()
        with av.open(str(IBBP)) as c:
            s = c.streams.video[0]
            tb = float(s.time_base)
            for k, p in enumerate(x for x in c.demux(s) if x.size):
                ts = p.pts if p.pts is not None else p.dts
                g.on_packet(bool(p.is_keyframe), ts * tb)
                if k == 60:
                    g.on_packet(False, None)  # one more packet in that GOP, no timeline change
        self.assertEqual((g.keyframes, g.gop_frames, g.gop_s), (4, 51, 2.0))


class RunnerRingTests(unittest.TestCase):
    def test_ring_length_ignores_a_120_s_jump(self):
        # media_ring_min_s 15 + the clip's 2 s GOP = 17 s, also after a 120 s jump in the file
        with tempfile.TemporaryDirectory() as d:
            clip = make_jump_clip(Path(d) / "jump120.mp4", IPPP, 120.0)
            runner = run_channel(clip, media_ring_min_s=15.0)
        c = runner.counters
        self.assertEqual(c.status, "finished", c.last_error)
        self.assertEqual(runner.ring.timeline_resets, 1)  # the jump is in the file
        self.assertEqual((c.probe["gop_s"], c.probe["gop_frames"]), (2.0, 50))
        self.assertEqual(runner.ring.keep_s, 17.0)
        self.assertEqual(c.ring_seconds, 17.0)

    def test_ring_length_without_a_jump(self):
        with tempfile.TemporaryDirectory() as d:
            clip = make_jump_clip(Path(d) / "twice.mp4", IPPP, 0.0)
            runner = run_channel(clip, media_ring_min_s=15.0)
        self.assertEqual(runner.ring.timeline_resets, 0)
        self.assertEqual((runner.counters.probe["gop_s"], runner.ring.keep_s), (2.0, 17.0))


if __name__ == "__main__":
    unittest.main()
