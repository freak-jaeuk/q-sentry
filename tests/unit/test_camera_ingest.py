"""Cameras that are not RTSP: which address is one, how it is opened, and the timing of its pictures.

The timing tests run on a virtual clock: a packet can be read once the simulated camera has delivered
it, and only waiting, reading and the reader's own work take time.
"""

from __future__ import annotations

import bisect
import itertools
import math
import random
import threading
import time
import unittest
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import av

from tests import ROOT
from qsentry.app import Pipeline
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.config import ChannelConfig, ConfigError, RtspConfig, check_url, parse_config
from qsentry.common.types import ProbeInfo
from qsentry.ingest import channel, source
from qsentry.ingest.sampler import PtsGridSampler
from qsentry.ingest.source import ARRIVAL_TIME_BASE, PacketItem, Segment, SourceError, iter_packets, open_segment
from qsentry.metrics.counters import ChannelCounters
from qsentry.supervisor import IngestWorkers

CLIP = ROOT / "tests/data/clips/people_720p25_ippp.mp4"
MS = 1_000_000  # ns
START_NS = 5_000_000_000_000
ROUNDING_S = 1e-6


def probe_info(b_frames: bool = False) -> ProbeInfo:
    return ProbeInfo(codec="h264", width=64, height=64, fps=25.0, time_base=Fraction(1, 1000), has_b_frames=b_frames,
                     has_audio=False, profile=None, bit_rate=None, pix_fmt="yuv420p")


class Virtual:
    """The clock and the stop event of the reader; time passes only when someone waits, reads or works."""

    live = True

    def __init__(self) -> None:
        self.t = START_NS
        self.stopped = False

    def now_ns(self) -> int:
        return self.t

    def is_set(self) -> bool:
        return self.stopped

    def wait(self, seconds: float) -> bool:
        self.t += int(seconds * 1e9)
        return self.stopped


class FakeCamera:
    """A ``Segment`` whose packets (arrival s, media s or None, keyframe) are read when they have arrived."""

    camera = True

    def __init__(self, clock: Virtual, packets, *, untimed: bool = False, playlist: bool = False,
                 b_frames: bool = False, data=lambda media_s: b"picture", slow_reads=lambda: 0.0,
                 rtsp: bool = False, buffered: bool = False, duration: int | None = None, size: int | None = None,
                 start: int = 0) -> None:
        self.clock, self.list, self.data, self.slow_reads, self.buffered = clock, packets, data, slow_reads, buffered
        self.container = SimpleNamespace(duration=duration, size=size, start_time=None if duration is None else start)
        self.untimed, self.playlist, self.rtsp, self.stream = untimed, playlist, rtsp, self
        self.time_base = Fraction(1, 1000)
        self.probe, self.safe_url = probe_info(b_frames), "http://***@192.0.2.10/live"

    def packets(self, now_ns=None):
        for arrival_s, media_s, key in self.list:
            self.clock.t += int(self.slow_reads() * 1e9)
            self.t_wait = None if self.buffered else self.clock.t  # (None: FFmpeg had the packet already)
            self.clock.t = max(self.clock.t + 50_000, START_NS + int(arrival_s * 1e9))  # 50 us to read a waiting one
            self.clock.t += int(self.slow_reads() * 1e9)
            p = av.Packet(self.data(media_s))
            p.is_keyframe = key
            if media_s is not None:
                p.pts = p.dts = round(media_s * 1000)
            yield p


def read(camera: FakeCamera, work_s=0.0, seen=None) -> list[SimpleNamespace]:
    """Every packet with the time it was handed on (s), its media time (s) and its lag (s).

    ``work_s``: how long the reader works on each, in s or as a function of the time (s).
    """
    clock, out = camera.clock, []
    for item in iter_packets(camera, clock, clock, "realtime", seen=seen):
        dts = item.packet.dts
        out.append(SimpleNamespace(t=(clock.t - START_NS) / 1e9, media=None if dts is None else dts / 1000,
                                   lag=item.lag_ns / 1e9, recv=(item.t_recv_ns - START_NS) / 1e9, hurried=item.hurried))
        clock.t += int((work_s(out[-1].t) if callable(work_s) else work_s) * 1e9)
    return out


def largest_gap(items) -> float:
    return max(b.t - a.t for a, b in zip(items, items[1:]))


def pictures(seconds: float, arrival, fps: float = 25.0, gop: int = 50):
    """(arrival time, media time, keyframe) of a camera; ``arrival`` maps a media time to it."""
    return [(arrival(i / fps), i / fps, i % gop == 0) for i in range(int(seconds * fps))]


def in_pieces(length_s: float):
    """Delivery in pieces of ``length_s``: all pictures of a piece come at its end."""
    return lambda t: (int(t / length_s + 1e-9) + 1) * length_s


def in_pieces_that_end(ends):
    """Delivery in pieces that end at these times."""
    ends = list(ends)
    return lambda t: ends[bisect.bisect_right(ends, t + 1e-9)]


def cut_by_size(seconds: float, kbps, size: int, rng: random.Random):
    """A relay that sends whenever its buffer of ``size`` bytes is full; keyframes are ten times as large.

    ``kbps``: the bit rate, a number or a function of the time (s): much higher while something moves."""
    out, waiting, held = [], [], 0.0
    for i in range(int(seconds * 25)):
        waiting.append((i / 25, i % 50 == 0))
        share = (kbps(i / 25) if callable(kbps) else kbps) * 1000 / 8 / 25 * 50 / 59
        held += share * rng.uniform(0.6, 1.4) * (10 if i % 50 == 0 else 1)
        if held >= size:  # the last picture is cut: the rest of it comes next time
            out += [(i / 25, media_s, key) for media_s, key in waiting[:-1]]
            waiting, held = waiting[-1:], held % size
    return out


def paused(arrival, pauses):
    """Delivery ``arrival`` over a network that stops during these (from, to) and then sends all at once."""
    return lambda t: next((b for a, b in pauses if a <= arrival(t) < b), arrival(t))


class TimingTests(unittest.TestCase):
    def test_a_steady_camera_is_not_held_back(self):
        rng = random.Random(1)
        for fps in (1, 2, 5, 12.5, 25, 60):
            with self.subTest(fps=fps):
                packets, last = [], 0.0
                for _, media_s, key in pictures(60, lambda t: t, fps=fps):
                    last = max(last, media_s + 0.05 + rng.uniform(0, 0.02))  # network delay, jitter 20 ms
                    packets.append((last, media_s, key))
                items = read(FakeCamera(Virtual(), packets))
                self.assertEqual(len(items), 60 * fps)
                self.assertLess(max(i.lag for i in items), 0.021)
                self.assertLess(max(i.t - a for i, (a, _, _) in zip(items, packets)), 0.02)  # at most the jitter

    def test_pieces_are_no_backlog_and_are_spread_out(self):
        for length_s, gop_s in ((0.5, 2), (1, 2), (2, 2), (4, 2),  # pieces that begin with a keyframe, or every second one
                                (1.2, 2), (1.5, 2), (3, 2), (2, 2.4), (2, 9.6), (4, 20)):  # hardly any one does
            with self.subTest(length_s=length_s, gop_s=gop_s):
                items = read(FakeCamera(Virtual(), pictures(90, in_pieces(length_s), gop=round(gop_s * 25))))
                self.assertLess(max(i.lag for i in items), 0.021)  # some pieces are half a picture longer than others
                self.assertTrue(all(abs(i.recv + i.lag - i.t) < ROUNDING_S for i in items))
                self.assertLess(largest_gap(items), 0.2 * length_s + 0.05)  # handed on at 1.25 x media time
                # and yet no piece waits for the one before it
                for i in items:
                    self.assertLess(i.t, in_pieces(length_s)(i.media) + length_s)

    def test_a_piece_over_a_slow_link(self):
        # The link is only 4 to 13 times as fast as the video, so each picture of a piece is waited for for some ms. They
        # are one piece all the same, and are spread out like one, not handed on at the speed of the link
        for length_s, each_s in itertools.product((1.0, 2.0, 4.0), (0.003, 0.005, 0.01)):
            with self.subTest(length_s=length_s, each_s=each_s):
                size = round(length_s * 25)
                packets = [(a + each_s * (i % size), m, k) for i, (a, m, k) in enumerate(pictures(80, in_pieces(length_s)))]
                items = read(FakeCamera(Virtual(), packets))
                self.assertEqual(max(i.lag for i in items), 0.0)
                self.assertTrue(all(b.t - a.t > 0.0319 for a, b in zip(items, items[1:])))  # 0.8 x 40 ms
                self.assertLess(largest_gap(items), 0.2 * length_s + 0.05)

    def test_every_way_to_deliver_is_no_backlog(self):
        # However the pictures come, a reader that keeps up is never behind, with much time to spare or with hardly any
        rng = random.Random(3)
        ways = {f"pieces of {a} to {b} s": pictures(300, in_pieces_that_end(itertools.accumulate(rng.uniform(a, b) for _ in range(2000))))
                for a, b in ((0.2, 1.0), (1.0, 4.0), (0.3, 14.0))}
        for kbps, kib in ((300, 32), (1000, 64), (4000, 256)):
            ways[f"relay, {kib} KiB, {kbps} kbit/s"] = cut_by_size(300, kbps, kib * 1024, rng)
        ways["relay, a scene that moves now and then"] = cut_by_size(300, lambda t: 2000 if t % 70 > 40 else 200, 65536, rng)
        pieces = pictures(300, in_pieces(4.0), fps=5, gop=10)  # over a link on which each picture takes 0.12 s
        ways["a slow link"] = [(a + 0.12 * (i % 20), m, k) for i, (a, m, k) in enumerate(pieces)]
        for (name, packets), load in itertools.product(ways.items(), (0.05, 0.75, 0.95)):
            with self.subTest(way=name, load=load):
                items = read(FakeCamera(Virtual(), packets), work_s=load * (packets[1][1] - packets[0][1]))
                self.assertEqual(len(items), len(packets))
                self.assertLess(max(i.lag for i in items), 0.015)

    def test_the_first_seconds(self):
        # A server that starts every connection with the last 3 s at once
        items = read(FakeCamera(Virtual(), pictures(40, lambda t: max(0.0, t - 3.0))))
        self.assertLess(max(i.lag for i in items), ROUNDING_S)
        self.assertLess(largest_gap(items), 0.05)
        self.assertLess(items[-1].t - (40 - 3.0), 0.05)  # caught up
        # Connected in the middle of a piece: the first one is short
        for first_s in (0.1, 0.5, 1.2):
            with self.subTest(first_s=first_s):
                ends = [first_s + 2.0 * n for n in range(40)]
                items = read(FakeCamera(Virtual(), pictures(60, in_pieces_that_end(ends))))
                self.assertLess(max(i.lag for i in items), 0.041)

    def test_a_pause_of_the_network(self):
        # Nobody can tell it from a longer piece. The pictures that come after it have just been received, so they are
        # analysed too, spread out, until the reader has caught up. (How late they are by then the lag does not show.)
        rng, often, t = random.Random(6), [], 5.0
        while t < 80:
            often.append((t, t + rng.uniform(0.6, 3.0)))
            t = often[-1][1] + rng.uniform(3, 9)
        # (After one that begins just when the speed of the camera is measured, this seems to be 0.8, and then 1.25)
        regular = [(t, t + 3.0) for t in (10, 35, 60, 85)]
        for way, pauses in itertools.product((lambda t: t, in_pieces(0.5), in_pieces(1.6)), ([(20.0, 23.0)], often, regular)):
            with self.subTest(pauses=len(pauses), first=way(0.0)):
                items = read(FakeCamera(Virtual(), pictures(120, paused(way, pauses))))
                self.assertEqual((len(items), max(i.lag for i in items)), (3000, 0.0))
                self.assertTrue(all(b.t - a.t > 0.0319 or b.t - way(b.media) < 0.001 for a, b in zip(items, items[1:])
                                    if a.t > 5))  # none before its time, 0.8 x 40 ms after the last one
                self.assertLess(max(i.t - way(i.media) for i in items if i.t > pauses[-1][1] + 5 * 3), 1.3)  # caught up
        # With RTSP they are late, and handed on at once
        items = read(FakeCamera(Virtual(), pictures(60, paused(lambda t: t, [(20.0, 23.0)])), rtsp=True))
        self.assertAlmostEqual(max(i.lag for i in items), 3.0, delta=0.01)
        self.assertLess(max(i.t for i in items if i.media < 23), 23.01)

    def test_a_reader_that_is_too_slow_sees_it(self):
        # 60 ms of work for pictures that come every 40 ms: it falls behind by 0.5 s in every second of video
        items = read(FakeCamera(Virtual(), pictures(60, lambda t: t)), work_s=0.06)
        at = {round(i.media, 2): i.lag for i in items}
        self.assertAlmostEqual(at[1.0], 0.5, delta=0.1)
        self.assertAlmostEqual(at[10.0], 5.0, delta=0.1)
        self.assertGreater(min(i.lag for i in items if i.media > 20), 6.0)  # what it lost in the last 20 to 30 s
        self.assertLess(max(abs(i.recv + i.lag - i.t) for i in items), ROUNDING_S)  # so that their age shows it

    def test_what_ingest_itself_is_behind(self):
        # From 40 to 60 s the reader needs 60 ms for pictures that come every 40 ms: it loses a third of a second in each.
        # Neither a pause of the network just before nor a backlog from the start on may hide that
        for length_s, start_s, pauses in itertools.product((0.0, 0.5, 2.0), (0.0, 3.0), ((), ((36.0, 39.0),))):
            with self.subTest(length_s=length_s, start_s=start_s, pauses=pauses):
                way = in_pieces(length_s) if length_s else lambda t: t
                packets = pictures(120, paused(lambda t: max(0.0, way(t) - start_s), pauses))
                items = read(FakeCamera(Virtual(), packets), work_s=lambda t: 0.06 if 40 < t < 60 else 0.02)
                for i, best in zip(items, read(FakeCamera(Virtual(), packets))):  # by a reader that needs no time
                    if 40 < i.t < 60:
                        self.assertAlmostEqual(i.lag, (i.t - 40) / 3, delta=0.1 + 0.2 * length_s)
                        self.assertLess(i.lag, i.t - best.t + 0.1 + 0.2 * length_s)
                self.assertLess(max(i.lag for i in items if not 40 < i.t < 70), 0.015)  # caught up: fresh again

    def test_a_backlog_is_handed_on_at_once(self):
        # Even if one of its reads took so long that it passes for a wait for the camera, and so for the beginning of a piece
        packets = pictures(120, lambda t: t)
        for hiccup_s in (0.0, 0.2):
            with self.subTest(hiccup_s=hiccup_s):
                slow = itertools.chain([0.0] * (2 * 1340 + 1), [hiccup_s], itertools.repeat(0.0))  # at 60.1 s
                items = read(FakeCamera(Virtual(), packets, slow_reads=lambda: next(slow)),
                             work_s=lambda t: 0.06 if 40 < t < 60 else 0.008)
                self.assertGreater(next(i.lag for i in items if i.t > 60.5), 4.0)
                self.assertLess(max(i.t - i.media for i in items if i.t > 63.5), 0.02)
                self.assertLess(largest_gap(items), 0.21)

    def test_small_steps_back_of_the_timestamps_hide_no_backlog(self):
        for step_s in (0.001, 0.05):
            with self.subTest(step_s=step_s):
                packets = [(a, m - step_s * int(m), k) for a, m, k in pictures(60, lambda t: t)]
                items = read(FakeCamera(Virtual(), packets), work_s=lambda t: 0.06 if t > 20 else 0.01)
                self.assertLess(max(i.lag for i in items if i.t < 20), 0.055)
                self.assertGreater(next(i.lag for i in items if i.t > 30), 3.2)

    def test_an_overload_is_seen_no_later_than_with_rtsp(self):
        for overload_s, length_s in itertools.product((30, 45, 60), (0.0, 2.0)):
            with self.subTest(overload_s=overload_s, length_s=length_s):
                passed, packets = [], pictures(200, in_pieces(length_s) if length_s else lambda t: t)
                for rtsp in (True, False):
                    items = read(FakeCamera(Virtual(), packets, rtsp=rtsp),
                                 work_s=lambda t: 0.06 if 70 <= t < 70 + overload_s else 0.008)
                    old = [i for i in items if i.t - i.media > length_s + 0.5]  # half a second later than usual
                    self.assertGreater(len(old), 700)
                    passed.append(sum(i.lag <= 0.3 for i in old))  # for fresh ones
                self.assertLessEqual(passed[1], passed[0])
                self.assertLess(max(i.t for i in items if i.lag > 0.3), old[-1].t + 0.5)  # caught up: fresh again at once

    def test_timestamps_that_run_too_fast(self):
        # 30 pictures a second that are numbered as 20, or 60 as 25: handed on at 1.25 times media time they would come
        # later and later, by 10 s and more in every minute, as soon as two of them have come together once. That lasts
        # 150 s. What still waits then is handed on at 1.6 times media time, after 240 s at twice and after 300 s at 4 times.
        # From then on it is known how fast they run, and what a pause of the network holds up is on time again at once. (Up
        # to 1.5 times this could be older video as well: it is measured once more, and some pictures come a few s late
        # meanwhile)
        cameras = ((1.25, 2.1, 180, 210), (1.3, 8, 185, 215), (1.4, 19, 250, 285), (1.5, 28, 325, 340), (2.0, 78, 380, 380),
                   (2.4, 115, 475, 475))
        pauses = [(t, t + 0.5) for t in range(490, 640, 50)]
        # so fast, at most so late, caught up with after, on time from
        for (rate, late_s, caught_up_s, on_time_s), start_s, fps in itertools.product(cameras, (0.0, 2.0), (25, 60)):
            with self.subTest(rate=rate, start_s=start_s, fps=fps):
                arrival = paused(lambda t: max(0.0, t / rate - start_s), pauses)
                items = read(FakeCamera(Virtual(), pictures(640 * rate, arrival, fps=fps)), work_s=0.002)
                late = [(i.t, i.t - arrival(i.media)) for i in items]
                self.assertLess(max(by for _, by in late), late_s)
                self.assertLess(max(by for t, by in late if t > caught_up_s), 2.2)
                self.assertLess(max(by for t, by in late if t > on_time_s), 0.6)
                self.assertLess(max(by for t, by in late if t > on_time_s and not any(a <= t < a + 5 for a, _ in pauses)), 0.1)
                self.assertEqual({i.hurried for i in items if i.t < 20} | {not i.hurried for i in items if i.t > on_time_s}, {False})
        # The same when the network stops for 3 s about once a minute. (The speed is often measured from the first picture
        # after such a pause, or up to it: that is too fast, or too slow)
        rng = random.Random(1)
        pauses = [(t, t + 3.0) for t in (a + rng.uniform(0, 20) for a in range(37, 900, 60))]
        for rate, _, _, on_time_s in cameras:
            with self.subTest(rate=rate, pauses="3 s a minute"):
                arrival = paused(lambda t: max(0.0, t / rate - 2.0), pauses)
                items = read(FakeCamera(Virtual(), pictures(900 * rate, arrival)), work_s=0.002)
                late = [(i.t, i.t - arrival(i.media)) for i in items if not any(b <= i.t < b + 13 for _, b in pauses)]
                self.assertLess(max(by for t, by in late if t > on_time_s), 0.1)
        # Here the second time was too low for such a pause, and a third one is needed: that comes as soon as the second one
        rng = random.Random(3)
        pauses = [(t, t + 3.0) for t in (a + rng.uniform(0, 20) for a in range(37, 500, 60))]
        arrival = paused(lambda t: max(0.0, t / 1.35 - 2.0), pauses)
        items = read(FakeCamera(Virtual(), pictures(500 * 1.35, arrival)), work_s=0.002)
        late = [(i.t, i.t - arrival(i.media)) for i in items if not any(b <= i.t < b + 13 for _, b in pauses)]
        self.assertLess(max(by for t, by in late if t > 235), 5.0)
        self.assertLess(max(by for t, by in late if t > 285), 0.1)
        # Pieces of some seconds are spread over four fifths of the time to the next one, as with other cameras
        for rate, length_s, on_time_s in ((1.2, 4, 0), (1.2, 10, 0), (1.3, 4, 215), (1.3, 10, 240), (1.5, 4, 345), (1.5, 8, 350),
                                          (2.0, 4, 390), (2.0, 10, 390)):
            with self.subTest(rate=rate, length_s=length_s):
                arrival = lambda t: max(0.0, in_pieces(length_s)(t / rate) - 2.0)  # noqa: E731
                items = read(FakeCamera(Virtual(), pictures(500 * rate, arrival)), work_s=0.002)
                self.assertLess(largest_gap(items), 5.0)  # also after what was caught up at 4 times media time
                items = [i for i in items if i.t > on_time_s]
                self.assertLess(largest_gap(items), 0.2 * length_s + 0.1 if rate > 1.2 else 1.5)
                self.assertLess(max(i.t - arrival(i.media) for i in items), 0.8 * length_s + (0.1 if rate > 1.2 else 2.5))
        # Of a relay that begins with its last piece some seconds more wait after 150 s. At 4 times media time at once, the next
        # piece would be over so soon that the time to the one after it passed for a lost connection: 7 to 9 s for these
        for rate, length_s, begin in ((1.25, 10, 0.0), (1.25, 12, 0.5), (1.3, 10, 0.7), (1.3, 12, 0.3)):
            with self.subTest(rate=rate, length_s=length_s, begin=begin):
                arrival = lambda t: 0.0 if t < length_s * rate else (  # noqa: E731
                    in_pieces(length_s)(t / rate - (1 - begin) * length_s) - begin * length_s)
                items = read(FakeCamera(Virtual(), pictures(300 * rate, arrival)), work_s=0.003)
                self.assertLess(largest_gap(items), 3.8)
        # Without older video the speed is known after 20 s, and a pause is caught up before 150 s are over
        arrival = paused(lambda t: t / 1.5, [(30.0, 32.0)])
        items = read(FakeCamera(Virtual(), pictures(150, arrival)), work_s=0.002)
        self.assertLess(max(i.t - arrival(i.media) for i in items if i.t > 45), 0.1)
        # What waits is never handed on at more than 4 times media time: 50 ms between two of 5 pictures a second
        arrival = paused(lambda t: t / 3.5, [(30.0, 32.0)])
        items = read(FakeCamera(Virtual(), pictures(200, arrival, fps=5)), work_s=0.002)
        self.assertGreater(min(b.t - a.t for a, b in zip(items, items[1:]) if 32.1 < a.t < 40), 0.0499)
        self.assertLess(max(i.t - arrival(i.media) for i in items if i.t > 50), 0.1)
        # A camera that is set to timestamps that run too fast after ten minutes
        arrival = paused(lambda t: t if t < 600 else 600 + (t - 600) / 2, [(t, t + 0.5) for t in range(650, 900, 50)])
        items = read(FakeCamera(Virtual(), pictures(1200, arrival)), work_s=0.002)
        self.assertLess(max(i.t - arrival(i.media) for i in items), 0.6)
        # One whose timestamps run even faster from 300 s on: what is known of it is more than the first step already
        arrival = paused(lambda t: t / 1.5 if t < 450 else 300 + (t - 450) / 3, [(20.0, 21.0), (310.0, 311.0)])
        items = read(FakeCamera(Virtual(), pictures(1800, arrival)), work_s=0.002)
        self.assertLess(max(i.t - arrival(i.media) for i in items), 112.0)
        # The same while it is not known yet whether older video made it look too fast
        arrival = paused(lambda t: 0.0 if t < 60 else t - 60 if t < 255 else 195 + (t - 255) / 3, [(196.0, 196.5)])
        items = read(FakeCamera(Virtual(), pictures(1500, arrival, fps=10)), work_s=0.002)
        self.assertLess(max(i.t - arrival(i.media) for i in items if i.media > 255), 108.0)
        # And one whose timestamps are put right after 500 s: soon like any other again
        arrival = lambda t: in_pieces(8)(t / 2 if t < 1000 else t - 500)  # noqa: E731
        items = [i for i in read(FakeCamera(Virtual(), pictures(1100, arrival)), work_s=0.002) if i.t > 568]
        self.assertLess(largest_gap(items), 1.7)
        self.assertEqual({i.hurried for i in items}, {False})
        # HLS rightly begins with three segments, however long they are: 1.25 times media time all the while
        items = read(FakeCamera(Virtual(), pictures(600, lambda t: max(0.0, in_pieces(30.0)(t) - 90.0)), playlist=True))
        self.assertGreater(min(b.t - a.t for a, b in zip(items, items[1:])), 0.0319)  # 0.8 x 40 ms
        # And when it stops as soon as the speed is known: what was measured over more than 150 s is not forgotten for that
        for rate, stops_s in (1.5, 303.0), (1.6, 315.0):
            with self.subTest(rate=rate, stops_s=stops_s):
                arrival = paused(lambda t: max(0.0, t / rate - 2.0), [(stops_s, stops_s + 5)])
                items = read(FakeCamera(Virtual(), pictures(400 * rate, arrival)), work_s=0.002)
                self.assertLess(max(i.t - arrival(i.media) for i in items if i.t > stops_s + 30), 0.1)
        # And when the clock is put right again and again, from where it goes on just as fast, or when it jumps ahead. (What
        # a pause of the network holds up after that is on time again soon: the speed is not forgotten at each step)
        for (rate, on_time_s), clock in itertools.product(((1.3, 185), (2.4, 475)), (
                lambda t, r: t + t % 1 * (r - 1), lambda t, r: t + t % 20 * (r - 1), lambda t, r: t * r + t // 20 * 60)):
            with self.subTest(rate=rate, after_30_s=clock(30, rate)):
                arrival = paused(lambda t: max(0.0, t - 2.0), [(on_time_s + 20, on_time_s + 23)])
                packets = [(arrival(t), clock(t, rate), k) for _, t, k in pictures(on_time_s + 60, lambda t: t)]
                late = [(i.t - on_time_s, i.t - a) for i, (a, _, _) in
                        zip(read(FakeCamera(Virtual(), packets), work_s=0.002), packets)]
                self.assertLess(max(by for t, by in late if 0 < t < 20 or t > 38), 0.1)
        # Of pictures that come two, three or five at a time it is never known how fast they run. They are on time from 150 s on,
        # and that is at more than 1.25 times media time for all of them, also for the one that begins each piece
        for rate, size in itertools.product((1.6, 2.0), (2, 3, 5)):
            with self.subTest(rate=rate, size=size):
                arrival = lambda t: max(0.0, in_pieces(size / 25)(t / rate) - 2.0)  # noqa: E731
                items = read(FakeCamera(Virtual(), pictures(400 * rate, arrival, fps=25 / rate)), work_s=0.002)
                self.assertEqual({i.hurried for i in items if i.t > 155}, {True})

    def test_older_video_at_the_start(self):
        # Half a minute and more is spread out like a piece, until nothing waits any more. In particular, no
        # silence is longer than after any other piece: after 5 s it passes for a lost connection, and a new one would
        # begin with the older video again
        for start_s, length_s in ((20, 14), (30, 10), (30, 12), (35, 9), (37, 5)):
            with self.subTest(start_s=start_s, length_s=length_s):
                arrival = lambda t: 0.0 if t < start_s else in_pieces(length_s)(t - start_s)  # noqa: E731
                items = read(FakeCamera(Virtual(), pictures(400, arrival)), work_s=0.003)
                self.assertLess(largest_gap(items), 0.2 * length_s + 0.05)
                self.assertGreater(min(b.t - a.t for a, b in zip(items, items[1:])), 0.0319)  # 0.8 x 40 ms
        # What still waits after 150 s is handed on a little faster, after 240 s at twice and after 300 s at 4 times media time.
        # If the last began sooner, these relays would be silent for more than 5 s as soon as they have been caught up with
        for start_s, length_s, begin in ((50, 12, 0.5), (60, 11, 0.0), (70, 10, 0.25), (75, 8, 0.0), (85, 12, 0.5),
                                         (100, 8, 0.0), (120, 10, 0.5), (130, 10, 0.25), (150, 9, 0.5)):
            with self.subTest(start_s=start_s, length_s=length_s, begin=begin):
                arrival = lambda t: 0.0 if t < start_s else (  # noqa: E731
                    in_pieces(length_s)(t - start_s + begin * length_s) - begin * length_s)
                items = read(FakeCamera(Virtual(), pictures(start_s + 330, arrival)), work_s=0.003)
                self.assertLess(largest_gap(items), 4.96)
        # Nor are they taken for cameras whose timestamps run too fast once they have been caught up with. Of pieces that are
        # not equally long a short one would be over so soon then that the time to the next one passed for a lost connection.
        # (The last ones do run too fast, but so little that they would be on time anyway)
        for least_s, most_s, start_s, seed, rate in (
                (9, 11, 75, 8, 1), (9, 11, 90, 3, 1), (7, 10, 60, 3, 1), (7, 10, 75, 5, 1), (11.5, 12.5, 90, 5, 1),
                (7, 10, 120, 8, 1), (9, 11, 150, 4, 1), (10, 12, 45, 5, 1.2), (10, 12, 30, 23, 1.2), (10, 12, 30, 25, 1.25)):
            with self.subTest(least_s=least_s, most_s=most_s, start_s=start_s, seed=seed, rate=rate):
                rng = random.Random(seed)
                ends = itertools.accumulate([rng.uniform(0, most_s)] + [rng.uniform(least_s, most_s) for _ in range(60)])
                later = in_pieces_that_end(ends)
                arrival = lambda t: 0.0 if t < start_s * rate else later(t / rate - start_s)  # noqa: E731
                items = read(FakeCamera(Virtual(), pictures((start_s + 330) * rate, arrival, fps=12.5)), work_s=0.003)
                self.assertLess(largest_gap(items), 4.5)
        items = read(FakeCamera(Virtual(), pictures(500, lambda t: max(0.0, t - 160.0))))
        steps = [(a.t, b.t - a.t) for a, b in zip(items, items[1:])]
        for until_s, least_s in ((149, 0.0319), (239, 0.0249), (299, 0.0199), (302, 0.0099)):
            self.assertGreater(min(step for t, step in steps if t < until_s), least_s)
        self.assertLess(max(i.t - (i.media - 160) for i in items if i.t > 304), 0.05)
        # Not so the pictures of a recording, which has a length or a size. (FFmpeg gives a length of an MP4 camera too: of
        # what it had read when it opened, or the time at which that ends, on a clock that began when the camera was
        # switched on)
        for known, seconds in (({}, (180, 190)), ({"duration": 840_000}, (180, 190)),
                               ({"duration": 3600_840_000, "start": 3600_000_000}, (180, 190)),
                               ({"duration": 400_000_000}, (235, 245)), ({"size": 90_000_000}, (235, 245)),
                               ({"duration": 400_000_000, "start": 3600_000_000}, (235, 245))):
            with self.subTest(known=known):
                first = known.get("start", 0) / 1e6
                packets = [(at, first + t, key) for at, t, key in pictures(400, lambda t: max(0.0, t - 60.0))]
                items = read(FakeCamera(Virtual(), packets, **known))
                caught_up = next(i.t for i in items if i.media - first > 60 and i.t - (i.media - first - 60) < 0.05)
                self.assertTrue(seconds[0] < caught_up < seconds[1], caught_up)
                self.assertEqual({i.hurried for i in items if 151 < i.t < 155}, {caught_up < 200})
                self.assertFalse(any(i.hurried for i in items if i.t < 149 or i.t > caught_up + 1))
                self.assertGreater(min(b.t - a.t for a, b in zip(items, items[1:]) if a.t < caught_up - 1),
                                   0.0249 if caught_up < 200 else 0.0319)

    def test_pieces_of_uneven_length(self):
        # A long piece after a short one looks like timestamps that run a little too fast, sometimes twice in a row. If the
        # pieces were over sooner for that, the time to the next one might pass for a lost connection (5 s)
        for least_s, most_s, seed in ((6, 9.7, 0), (6, 9.7, 2), (10, 12.9, 2), (10, 12.9, 3), (10, 14, 2)):
            with self.subTest(least_s=least_s, most_s=most_s, seed=seed):
                rng = random.Random(seed)
                arrival = in_pieces_that_end(itertools.accumulate(rng.uniform(least_s, most_s) for _ in range(800)))
                items = read(FakeCamera(Virtual(), pictures(3600, arrival, fps=5, gop=10)), work_s=0.003)
                self.assertLess(largest_gap(items), most_s - 0.8 * least_s + 0.15)

    def test_older_video_on_a_busy_host(self):
        # Some reads take long although the packet is there. While pictures wait, that says nothing about the camera: the
        # speed of this hand-over would pass for that of its timestamps and go up. Then a piece is over sooner, and the
        # silence after it is longer: more than 5 s is a lost connection. And what was measured so soon is wrong for long
        for seed, (share, least_s, most_s) in itertools.product(
                range(4), ((0.05, 0.005, 0.05), (0.005, 0.02, 0.06), (0.001, 0.02, 0.06), (0.2, 0.01, 0.04), (0.02, 0.02, 0.2))):
            rng = random.Random(seed)
            slow = lambda: rng.uniform(least_s, most_s) if rng.random() < share else 0.0  # noqa: E731
            with self.subTest(seed=seed, share=share, older_s=30):
                arrival = lambda t: 0.0 if t < 30 else in_pieces(14)(t - 30)  # noqa: E731
                items = read(FakeCamera(Virtual(), pictures(200, arrival), slow_reads=slow), work_s=0.003)
                self.assertLess(largest_gap(items), 5.0 if most_s > 0.1 else 3.0)
            with self.subTest(seed=seed, share=share, rate=2.0):
                rng.seed(seed)
                fps = 12 if most_s > 0.1 else 25  # (or too much of the time is lost)
                arrival = lambda t: max(0.0, t / 2 - 2.0)  # noqa: E731
                items = read(FakeCamera(Virtual(), pictures(900, arrival, fps=fps), slow_reads=slow), work_s=0.002)
                self.assertLess(max(i.t - arrival(i.media) for i in items), 80.0)
                self.assertLess(max(i.t - arrival(i.media) for i in items if i.t > 425), 1.0)
        # Where some reads take up to 0.4 s, such a read does not tell either that nothing waits any more
        for seed, (share, least_s, most_s), older_s in itertools.product(
                range(2), ((0.01, 0.05, 0.3), (0.003, 0.1, 0.4)), (30, 36)):
            with self.subTest(seed=seed, share=share, older_s=older_s):
                rng = random.Random(seed)
                slow = lambda: rng.uniform(least_s, most_s) if rng.random() < share else 0.0  # noqa: E731
                arrival = lambda t: 0.0 if t < older_s else in_pieces(15)(t - older_s)  # noqa: E731
                items = read(FakeCamera(Virtual(), pictures(200, arrival), slow_reads=slow), work_s=0.003)
                self.assertLess(largest_gap(items), 4.0)

    def test_a_busy_host_makes_no_recording_faster(self):
        # A recording is there at once, all of it, and is handed on at 1.25 times media time. Some reads take long all the
        # same. They look like waits, and the speed "of the camera" between two of them is that of the hand-over itself
        for share, most_s in ((0.001, 0.02), (0.01, 0.02), (0.05, 0.05), (0.02, 0.2), (0.001, 0.6)):
            for known, fastest in (({"duration": 900_000_000}, 1.25), ({"size": 200_000_000}, 1.25), ({}, 4)):
                with self.subTest(share=share, most_s=most_s, known=known):  # (a server may tell neither)
                    rng = random.Random(3)
                    slow = lambda: rng.uniform(0.003, most_s) if rng.random() < share else 0.0  # noqa: E731
                    items = read(FakeCamera(Virtual(), pictures(900, lambda t: 0.0), slow_reads=slow, **known), work_s=0.003)
                    for a, b in zip(items, items[500:]):  # 20 s of video
                        self.assertGreater(b.t - a.t, 0.8 * 20 / fastest)

    def test_a_busy_host(self):
        # Reads take longer now and then, because the thread gets no CPU or interpreter lock. Inside a piece that must
        # not pass for the beginning of a piece: the pictures of the next ones looked up to 1.5 s old.
        for (length_s, gop), (share, least, most) in itertools.product(
                ((0.0, 50), (0.5, 50), (1.0, 50), (1.0, 25), (1.5, 50), (2.0, 50), (2.0, 1), (4.0, 100)),
                ((0.05, 0.005, 0.05), (0.4, 0.001, 0.012))):
            with self.subTest(length_s=length_s, gop=gop, share=share):
                rng = random.Random(5)
                packets = pictures(300, in_pieces(length_s) if length_s else lambda t: t, gop=gop)
                camera = FakeCamera(Virtual(), packets,
                                    slow_reads=lambda: rng.uniform(least, most) if rng.random() < share else 0.0)
                items = read(camera, work_s=0.008)
                self.assertLess(max(i.lag for i in items), 3 * most)  # a shorter wait may be such a read
                self.assertLess(largest_gap(items), 0.2 * max(1, length_s) + 0.15)

    def test_a_stall_is_forgotten(self):
        # The computer stood still for a second, once. If no wait counted from then on that is not three times as long,
        # every picture of a piece would look as late as the piece is long
        for length_s in (0.5, 1.0, 2.0):
            with self.subTest(length_s=length_s):
                calls = itertools.count()
                items = read(FakeCamera(Virtual(), pictures(60, in_pieces(length_s)),
                                        slow_reads=lambda: 1.0 if next(calls) == 500 else 0.0), work_s=0.002)
                self.assertLess(max(i.lag for i in items[600:]), 0.02)

    def test_a_process_without_time_to_spare(self):
        # Its threads fight for the interpreter lock: many a read takes as long as a wait for the camera although the
        # packet is there. That hid nearly all of what the reader fell behind
        for share, work_s in ((0.05, 0.036), (0.2, 0.016), (0.4, 0.001)):
            with self.subTest(share=share):
                lags = []
                for rtsp in (False, True):
                    rng = random.Random(9)
                    camera = FakeCamera(Virtual(), pictures(150, lambda t: t), rtsp=rtsp,
                                        slow_reads=lambda: rng.uniform(0.02, 0.12) if rng.random() < share else 0.0)
                    lags.append([i.lag for i in read(camera, work_s=work_s)])
                behind = [(own, all_) for own, all_ in zip(*lags) if all_ > 0.5]
                self.assertGreater(len(behind), 2000)
                self.assertLess(sum(own <= 0.3 for own, _ in behind), 0.02 * len(behind))
                self.assertGreater(sum(own for own, _ in behind), 0.8 * sum(all_ for _, all_ in behind))

    def test_the_own_part_of_a_read_is_no_wait(self):
        # Each read takes 16 ms: 5 until FFmpeg looks for data, and 11 until it has the picture, which is there already.
        # Or FFmpeg had it and did not look. With 30 ms of work that is too slow for 25 pictures a second
        for buffered in (False, True):
            with self.subTest(buffered=buffered):
                slow = itertools.cycle((0.005, 0.011))
                items = read(FakeCamera(Virtual(), pictures(60, lambda t: t), slow_reads=lambda: next(slow),
                                        buffered=buffered), work_s=0.03)
                self.assertGreater(items[-1].lag, 3.0)

    def test_a_camera_clock_that_runs_at_another_speed(self):
        for rate, load in itertools.product((0.9, 0.98, 0.9998, 1.0002, 1.02, 1.2), (0.05, 0.75)):
            told = self.assertLogs if rate in (0.9, 1.2) else self.assertNoLogs  # by more than 15 s later, 75 s earlier
            with self.subTest(rate=rate, load=load), told(source.log, "WARNING"):
                items = read(FakeCamera(Virtual(), pictures(600, lambda t: t / rate, fps=5)), work_s=load / 5)
                self.assertLess(max(i.lag for i in items), 0.008)
                self.assertLess(largest_gap(items), 0.23)

    def test_many_pictures_a_second(self):
        # With 8 ms of work for each of 60 a second ingest waits only 8 ms for the next one. That is a wait all the same:
        # what a slow clock or a network in trouble adds is not its own delay
        for name, arrival in (("a clock 2 % slow", lambda t: 1.02 * t), ("a clock 0.2 % slow", lambda t: 1.002 * t),
                              ("5 s later within 50 s", lambda t: t + min(5.0, max(0.0, t - 20) / 10))):
            for fps, work_s in ((60, 0.008), (50, 0.01), (60, 0.012)):
                with self.subTest(name=name, fps=fps):
                    packets = pictures(200, arrival, fps=fps)
                    items = read(FakeCamera(Virtual(), packets), work_s=work_s)
                    self.assertLess(max(i.lag for i in items), 0.015)
                    self.assertLess(max(i.t - a for i, (a, _, _) in zip(items, packets)), 0.015)
        # A reader that is too slow for them sees it
        items = read(FakeCamera(Virtual(), pictures(60, lambda t: t, fps=60)), work_s=0.02)
        self.assertGreater(items[-1].lag, 5.0)

    def test_what_is_held_back_is_not_its_own_delay(self):
        # A camera that sends no pictures while nothing moves: 1 to 4 s are missing inside a piece. The pictures after
        # them wait for their time, and what comes meanwhile has not been read late. (They passed for 1 s old, just when
        # something moved again.)
        for length_s, gap_s, load in itertools.product((1.0, 2.0, 4.0, 6.0), (0.7, 1.5, 3.0, 4.0), (0.05, 0.75)):
            with self.subTest(length_s=length_s, gap_s=gap_s, load=load):
                still = [(7.0 * n + 0.4 * n % 3, gap_s) for n in range(1, 20)]
                packets = [p for p in pictures(140, in_pieces(length_s)) if not any(a <= p[1] < a + g for a, g in still)]
                items = read(FakeCamera(Virtual(), packets), work_s=load / 25)
                self.assertEqual(len(items), len(packets))
                self.assertLess(max(i.lag for i in items), 0.015)
                for i in items:  # and none is held back for longer than its piece was
                    self.assertLess(i.t, in_pieces(length_s)(i.media) + length_s)

    def test_a_gap_in_a_piece(self):
        # Pictures that the camera left out, or a lost HLS segment (the last pictures before it come with the next one).
        # What follows has come already, and waits as if there were pictures in the gap
        for gap_s in (0.7, 1.5, 2.5, 4.9):
            with self.subTest(gap_s=gap_s):
                packets = [p for p in pictures(90, in_pieces(6.0)) if not 0.08 <= p[1] % 18 < 0.08 + gap_s]
                items = read(FakeCamera(Virtual(), packets))
                self.assertEqual((len(items), max(i.lag for i in items)), (len(packets), 0.0))
                held = [(b.media - a.media, b.t - a.t) for a, b in zip(items, items[1:])
                        if a.t > in_pieces(6.0)(b.media)]  # b had come when a was handed on
                self.assertEqual(sum(step > 0.5 for step, _ in held), 5)
                for step, after in held:
                    self.assertAlmostEqual(after, 0.8 * step, delta=0.001)

    def test_few_pictures_in_a_long_piece(self):
        # They are spread out over it like many, or else the time to the next piece would pass for a lost connection
        def largest(packets) -> float:
            items = read(FakeCamera(Virtual(), packets))
            self.assertEqual(max(i.lag for i in items), 0.0)
            return largest_gap(items)

        for every_s in (1.0, 2.0, 4.0):
            with self.subTest(every_s=every_s):
                self.assertLess(largest(pictures(320, in_pieces(20.0), fps=1 / every_s, gop=1)), 0.2 * 20 + 0.8 * every_s + 0.01)
        for sent_s in (1, 3, 8):  # and then none for 4 s
            with self.subTest(sent_s=sent_s):
                self.assertLess(largest([p for p in pictures(320, in_pieces(20.0)) if p[1] % (sent_s + 4) < sent_s]), 8.0)

    def test_a_jump_of_the_camera_clock(self):
        for jump_s in (-15.0, -0.7, 0.5, 3.0, 100.0):
            with self.subTest(jump_s=jump_s):
                before = pictures(20, lambda t: t)
                after = [(a + 20, m + 20 + jump_s, k) for a, m, k in pictures(20, lambda t: t)]
                items = read(FakeCamera(Virtual(), before + after))
                self.assertLess(max(i.lag for i in items), ROUNDING_S)
                self.assertLess(largest_gap(items), 0.05)

    def test_pictures_without_timestamps_are_handed_on_at_once(self):
        packets = pictures(10, in_pieces(1.0))  # (FFmpeg's numbers, which say nothing)
        items = read(FakeCamera(Virtual(), packets, untimed=True))
        self.assertEqual({i.lag for i in items}, {0})
        self.assertLess(max(i.t - a for i, (a, _, _) in zip(items, packets)), 0.002)

    def test_b_frames_without_a_decode_time(self):
        clock, delivered = Virtual(), pictures(20, in_pieces(1.0))
        camera = FakeCamera(clock, delivered, b_frames=True)
        inner = camera.packets

        def packets(now_ns):
            for p in inner(now_ns):
                p.dts, p.pts = None, p.pts + (0, 80, -40, -40)[p.pts // 40 % 4]
                yield p  # the pts of a stream with B-frames is not in reading order: no time is taken from it

        camera.packets = packets
        items = read(camera)
        self.assertEqual({(i.lag, i.media) for i in items}, {(0, None)})
        without = FakeCamera(Virtual(), delivered)  # there the pts will do
        without.packets = lambda now_ns, inner=without.packets: (setattr(p, "dts", None) or p for p in inner(now_ns))
        self.assertLess(largest_gap(read(without)), 0.25)  # spread out
        self.assertLess(max(i.t - a for i, (a, _, _) in zip(items, delivered)), 0.002)  # handed on at once
        self.assertEqual(len(items), 500)

    def test_a_jump_of_the_camera_clock_inside_a_piece(self):
        # The pictures after it are not held back until their time has come
        packets = [(a, m + (100.0 if m >= 21.2 else 0.0), k) for a, m, k in pictures(40, in_pieces(2.0))]
        items = read(FakeCamera(Virtual(), packets))
        self.assertLess(largest_gap(items), 0.5)
        self.assertLess(max(i.lag for i in items), ROUNDING_S)

    def test_a_delay_that_changes_is_told(self):
        # The lag shows nothing of it, so the log does, once
        say = "http://***@192.0.2.10/live: by now its pictures come "
        slow, old = "later than their timestamps say: the network is too slow", "earlier than their timestamps say: it is a recording"
        for text, arrival, fps in ((slow, lambda t: 1.05 * t, 25), (slow, lambda t: in_pieces(4.0)(1.05 * t), 25),
                                   (slow, lambda t: 1.05 * t, 60),  # whose pictures are waited for for some ms only
                                   (old, lambda t: 0.0, 25), (old, lambda t: in_pieces(0.5)(t / 2), 25)):
            with self.subTest(text=text, fps=fps), self.assertLogs(source.log, "WARNING") as logs:
                items = read(FakeCamera(Virtual(), pictures(1000, arrival, fps=fps), duration=1_000_000_000), work_s=0.005)
                self.assertEqual(max(i.lag for i in items), 0.0)
            self.assertEqual(len(logs.output), 1)
            by_s, what = logs.output[0].split(say)[1].split(" s ", 1)
            self.assertTrue(what.startswith(text), what)
            self.assertAlmostEqual(int(by_s), 16.5 if text == slow else 82, delta=8 if text == old else 1.6)

    def test_a_delay_is_told_after_days_too(self):
        # What clocks may differ by adds up to minutes in a few days, but the network does not get slower by that much at once
        day = 86_400
        for days, rate, grows_s in ((3, 1.0, 20), (3, 1.0009, 20), (3, 0.9991, 20), (2, 1.0, -80)):
            with self.subTest(days=days, rate=rate, grows_s=grows_s):
                def arrival(t, by_s=0.0):
                    return t * rate + by_s * min(1.0, max(0.0, (t - days * day) / 600))

                quiet = pictures(days * day, arrival, fps=0.25, gop=1)
                with self.assertNoLogs(source.log, "WARNING"):
                    read(FakeCamera(Virtual(), quiet), work_s=0.005)
                later = [(arrival(t, grows_s), t, True) for t in range(days * day, days * day + 1500, 4)]
                with self.assertLogs(source.log, "WARNING") as logs:
                    read(FakeCamera(Virtual(), quiet + later), work_s=0.005)
                self.assertEqual(len(logs.output), 1)
                self.assertIn("later than" if grows_s > 0 else "earlier than", logs.output[0])

    def test_no_word_about_other_delays(self):
        rng, steady = random.Random(8), pictures(400, lambda t: t)
        long = in_pieces_that_end(itertools.accumulate(rng.uniform(1, 40) for _ in range(100)))
        for name, packets, work_s, slow_reads in (
                ("a minute of older video at the start", pictures(500, lambda t: max(0.0, t - 60)), 0.005, None),
                ("long pieces", pictures(900, long), 0.005, None),
                ("pauses", pictures(900, paused(lambda t: t, [(a, a + 4.5) for a in range(50, 900, 60)])), 0.005, None),
                ("clocks that differ", pictures(20_000, lambda t: 1.0009 * t, fps=1, gop=1), 0.005, None),
                ("a clock that is set", [(a, m + (a > 150) * 100 - (a > 290) * 200, k) for a, m, k in steady], 0.005, None),
                # Pictures that are late because of the reader itself
                ("a slow reader", steady, 0.045, None),
                ("a slow reader and slow reads", steady, 0.045, lambda: 0.02 if rng.random() < 0.01 else 0.0),
                ("a reader that stays behind", steady, lambda t: 0.06 if t < 60 else 0.03995, None)):
            with self.subTest(name=name), self.assertNoLogs(source.log, "WARNING"):
                read(FakeCamera(Virtual(), packets, slow_reads=slow_reads or (lambda: 0.0)), work_s=work_s)

    def test_a_picture_every_few_seconds(self):
        # The time from one picture to the next is no jump of the clock, after which nothing would be known
        packets = pictures(120, lambda t: t, fps=0.5, gop=1)
        items = read(FakeCamera(Virtual(), packets), work_s=lambda t: 3.0 if 59 < t < 61 else 0.1)
        self.assertEqual({i.media: round(i.lag, 2) for i in items if i.lag > 0.001}, {62.0: 1.0})

    def test_stop_ends_a_wait(self):
        for way in (in_pieces(5.0), lambda t: t):
            clock, n = Virtual(), 0
            for _ in iter_packets(FakeCamera(clock, pictures(10, way)), clock, clock, "realtime"):
                n += 1
                clock.stopped = n == 3
            self.assertEqual(n, 3)
        # The same while it waits: what it held back is not handed on any more
        clock = Virtual()
        camera, n = FakeCamera(clock, pictures(10, in_pieces(5.0))), 0
        with mock.patch.object(clock, "wait", side_effect=lambda seconds: n == 3):
            for _ in iter_packets(camera, clock, clock, "realtime"):
                n += 1
        self.assertEqual(n, 3)


class PlaylistTests(unittest.TestCase):
    """HLS: a new connection starts with segments that the last one has already read."""

    @staticmethod
    def segments(first: int, last: int, open_s: float = 0.0):
        """Segments of 2 s, two keyframes each, that all are in the playlist when it is opened."""
        return [(open_s, first * 2 + i / 25, i % 25 == 0) for i in range((last - first) * 50)]

    def read(self, packets, seen, **kw):
        return read(FakeCamera(Virtual(), packets, playlist=True, **kw), seen=seen)

    def test_what_was_read_before_is_not_repeated(self):
        seen = deque(maxlen=100)
        first = self.read(self.segments(5, 8), seen)
        self.assertEqual((len(first), first[0].media, len(seen)), (150, 10.0, 6))
        read_before = list(seen)
        for link_s in (0.2, 0.0):  # segments 6 and 7 again, then 8 and 9; also over a link that needs 20 s for them
            seen = deque(read_before, maxlen=100)
            self.assertEqual(self.read(self.segments(6, 7), seen), [])  # one that is cut while it skips
            again = self.read([(link_s * i, m, k) for i, (_, m, k) in enumerate(self.segments(6, 10))], seen)
            self.assertEqual((len(again), again[0].media, again[-1].media), (100, 16.0, 19.96))
            self.assertEqual({i.lag for i in first + again}, {0})
        self.assertEqual(self.read(self.segments(8, 10), seen), [])  # nothing new

    def test_segments_that_do_not_begin_with_a_keyframe(self):
        def segments(first: int, last: int):  # keyframes 0.4 s and 1.4 s after the start of each
            return [(0.0, media_s, round(media_s * 25) % 25 == 10) for _, media_s, _ in self.segments(first, last)]

        seen = deque(maxlen=100)
        first = self.read(segments(5, 8), seen)
        self.assertEqual((len(first), first[-1].media), (150, 15.96))
        again = self.read(segments(6, 10), seen)  # the last known keyframe was at 15.4 s: go on with the next one
        self.assertEqual((again[0].media, again[-1].media, len(again)), (16.4, 19.96, 90))

    def test_a_server_that_plays_a_recording_again_and_again(self):
        # Its pictures come back with the same bytes and times; that is no repetition of what the last connection read
        recording = self.segments(0, 4)
        seen = deque(maxlen=100)
        self.assertEqual(len(self.read(recording + recording[:100], seen)), 300)  # cut after its second segment
        again = self.read(recording + recording, seen)
        self.assertEqual((len(again), again[0].media), (300, 4.0))
        again = self.read(recording[100:] + recording, seen)  # its last two segments are known, then it starts over
        self.assertEqual((len(again), again[0].media), (200, 0.0))

    def test_a_server_that_starts_the_same_recording_again(self):
        # All of it comes again, second by second. 30 s are skipped, not the minutes that the last connection lasted
        recording, seen = pictures(100, lambda t: t), deque(maxlen=100)
        self.assertEqual(len(self.read(recording, seen)), 2500)
        again = self.read(recording, seen)
        self.assertEqual((again[0].media, again[-1].media, len(again)), (30.0, 99.96, 1750))

    def test_a_keyframe_that_does_not_come(self):
        # For FFmpeg an I-picture of H.264 without IDR and recovery point is no keyframe. Of an encoder that sends an IDR only
        # when it starts nothing was analysed any more once it had been read and the connection was made again
        for known in (True, False):  # does the new connection begin with that keyframe, or behind it?
            with self.subTest(known=known):
                seen = deque(maxlen=100)
                self.assertEqual(len(self.read(self.segments(0, 3), seen)), 150)
                later = [(max(0.0, i / 25 - 2), 4 + i / 25, known and i == 0) for i in range(2500)]
                again = self.read(later, seen)
                self.assertEqual((len(again), again[:1] and round(again[0].t, 2)), (2500 - 32 * 25, 30.0))

    def test_a_camera_that_sends_only_keyframes(self):
        # Its last three segments hold many of them. When the first were forgotten all came again with every connection, and a
        # camera that had stopped looked alive
        for fps, segment_s in ((25, 20), (30, 12), (60, 6), (60, 20)):
            with self.subTest(fps=fps, segment_s=segment_s):
                runner = channel.ChannelRunner(ChannelConfig("c", "http://192.0.2.10/s"), 0, transport=None, clock=LiveClock(),
                                               resizer=None, counters=ChannelCounters("c"), rtsp=RtspConfig())
                seen, packets = runner._seen, pictures(3 * segment_s, lambda t: 0.0, fps=fps, gop=1)
                self.assertEqual([len(self.read(packets, seen)) for _ in range(3)], [len(packets), 0, 0])

    def test_a_playlist_that_is_read_late_is_no_backlog(self):
        # FFmpeg looks at the list every few seconds, so a segment of 2 s waits there for up to 2 s, for a different time each
        rng = random.Random(2)
        found = [2.0 * n + rng.uniform(2, 4) for n in range(30)]
        packets = [(max(found[: i // 50 + 1]), i / 25, i % 50 == 0) for i in range(1500)]
        items = self.read(packets, deque(maxlen=100))
        self.assertEqual((len(items), {i.lag for i in items}), (1500, {0}))
        self.assertLess(largest_gap(items), 2.5)
        # A reader that is too slow sees it all the same
        items = read(FakeCamera(Virtual(), packets, playlist=True), work_s=0.06)
        self.assertGreater(next(i.lag for i in items if i.media > 20), 5.0)

    def test_long_segments(self):
        # A server with segments of half a minute rightly begins with more than a minute of video. What waits is handed on
        # at 1.25 times media time all the same, all of it: any faster, and nothing would come for the longer afterwards
        items = self.read(pictures(600, lambda t: max(0.0, in_pieces(30.0)(t) - 90.0)), deque(maxlen=100))
        self.assertEqual(min(round(b.t - a.t, 4) for a, b in zip(items, items[1:])), 0.032)
        self.assertLess(largest_gap(items), 6.1)

    def test_the_time_of_the_camera_began_again(self):
        # MPEG-TS counts to 2^33 (26.5 h). FFmpeg counts on as long as a connection lasts; a new one has small numbers again
        seen, wrap_s = deque(maxlen=100), 2**33 / 1000  # (this camera counts in ms)
        self.read([(a, media_s + wrap_s, key) for a, media_s, key in self.segments(5, 8)], seen)
        again = self.read(self.segments(6, 10), seen)
        self.assertEqual((len(again), again[0].media), (100, 16.0))

    def test_same_time_but_another_picture(self):
        # The encoder started again and counts from the same time
        seen = deque(maxlen=100)
        self.read(self.segments(0, 2), seen)
        items = self.read(self.segments(0, 2), seen, data=lambda media_s: b"another picture")
        self.assertEqual(len(items), 100)

    def test_without_a_memory_and_for_other_cameras_everything_is_read(self):
        packets = self.segments(0, 2)
        self.assertEqual(len(self.read(packets, None)), 100)
        seen = deque(maxlen=100)
        for _ in range(2):
            self.assertEqual(len(read(FakeCamera(Virtual(), packets), seen=seen)), 100)
        self.assertEqual(len(seen), 0)


class SegmentTests(unittest.TestCase):
    def setUp(self) -> None:
        self.waits: list[float | None] = []  # of each picture: Segment.t_wait

    def segment(self, url: str, name: str, flags: int, packets=(), camera: bool = True) -> Segment:
        container = SimpleNamespace(format=SimpleNamespace(name=name, flags=flags), demux=lambda stream: iter(packets))
        stream = SimpleNamespace(time_base=Fraction(1, 25))
        return Segment(container, stream, probe_info(), url, 0, camera)

    def test_which_streams_carry_no_times(self):
        no_times, http = 0x0080 | 0x0100, "http://192.0.2.10/s"
        for url, name, flags, camera, untimed, playlist in (
                (http, "mpjpeg", no_times, True, True, False), (http, "h264", no_times, True, True, False),
                (http, "mpegts", 0x0100, True, False, False), (http, "hls", 0, True, False, True),
                (http, "mpjpeg", no_times, False, False, False),  # read as a file: 'loop' or video-clock mode
                ("clip.mjpeg", "mjpeg", no_times, False, False, False), (http, "hls", 0, False, False, False),
                ("rtsp://192.0.2.10/s", "rtsp", no_times, True, False, False)):
            with self.subTest(url=url, name=name, camera=camera):
                s = self.segment(url, name, flags, camera=camera)
                self.assertEqual((s.untimed, s.playlist), (untimed, playlist))
                self.assertEqual(s.time_base, ARRIVAL_TIME_BASE if untimed else Fraction(1, 25))
                self.assertEqual(s.probe.fps, None if untimed else 25.0)  # FFmpeg's 25 is a guess there

    def test_the_real_formats(self):
        # The flag's value is FFmpeg's: a new version that numbers its flags anew must not pass unnoticed
        def flagged(name):
            return bool(int(av.format.ContainerFormat(name, "r").flags) & source._NOTIMESTAMPS)

        self.assertEqual([n for n in ("mpjpeg", "mjpeg", "h264", "hevc", "mpegts", "flv", "mp4", "hls", "rtsp")
                          if flagged(n)], ["mpjpeg", "mjpeg", "h264", "hevc"])

    def test_arrival_times(self):
        times = iter([START_NS + t for t in (0, 100 * MS, 100 * MS, 100 * MS + 5, 200 * MS, 100_000 * MS)])
        packets = [av.Packet(b"jpeg") for _ in range(6)] + [av.Packet()]
        packets[1].pts, packets[1].dts, packets[1].duration = 77, 77, 1  # as FFmpeg numbers them
        s = self.segment("http://192.0.2.10/s", "mpjpeg", 0x0080, packets)
        got = list(s.packets(lambda: next(times)))
        self.assertEqual([(p.pts, p.dts) for p in got], [(t, t) for t in (0, 9000, 9001, 9002, 18000, 9_000_000)])
        self.assertEqual({(p.time_base, p.duration) for p in got}, {(Fraction(1, 90_000), 0)})

    def reading(self, clock: Virtual, packets, limit_s: float = 8.0, read_limit_s: float = 4.0, held=None, goes_on=False):
        """Read a camera whose container works as PyAV does: its own time limit starts anew with every packet, and
        packets that nobody asked for are dropped. ``packets``: (arrival s, stream); the pictures are stream 1.
        ``held``: the pictures that FFmpeg still hands out after a limit. Then the stream ends without an error (HLS), or it
        ``goes_on`` (RTSP) and fails at the next limit, as MPEG-TS over HTTP does at the next read."""
        def demux(stream):
            now, left = av.container.core.time.monotonic, held
            for arrival_s, index in packets:
                start = now()
                while clock.t < START_NS + int(arrival_s * 1e9):  # FFmpeg looks at the clock before it waits
                    if now() > start + read_limit_s:
                        if left is None:
                            raise av.error.FFmpegError(5, "Input/output error") if goes_on else av.error.ExitError(1, "Exit")
                        yield from [SimpleNamespace(size=10, t=t) for t in left]
                        if not goes_on:
                            yield SimpleNamespace(size=0, t=None)
                            return
                        start, left = now(), None
                    clock.t += 10 * MS
                if index == stream.index:
                    yield SimpleNamespace(size=10, t=arrival_s)
            yield SimpleNamespace(size=0, t=None)  # PyAV's last one

        container = SimpleNamespace(format=SimpleNamespace(name="mpegts", flags=0), demux=demux)
        stream = SimpleNamespace(index=1, time_base=Fraction(1, 90_000))
        segment = Segment(container, stream, probe_info(), "http://192.0.2.10/s", 0, True, limit_s)
        with mock.patch.object(source, "time", SimpleNamespace(monotonic=lambda: clock.t / 1e9)):
            for packet in segment.packets():
                self.assertEqual(source._read_limit.end, math.inf)  # nothing else that this thread does is cut off
                self.waits.append(None if segment.t_wait is None else round((segment.t_wait - START_NS) / 1e9, 2))
                yield packet.t

    def test_no_picture_while_something_else_comes(self):
        # Its sound goes on, or another encoder behind the same address whose streams PyAV does not know. The channel
        # waited for ever, and its state stayed 'streaming'
        for other, n, held, goes_on in itertools.product((0, 7), (0, 100), (None, [], ["last"], ["last but one", "last"]), (False, True)):
            with self.subTest(other=other, n=n, held=held, goes_on=goes_on):
                clock, got = Virtual(), []
                packets = sorted([(i / 50, other) for i in range(1500)] + [(i / 25, 1) for i in range(n)])
                with self.assertRaisesRegex(TimeoutError, "^no picture for 8 s$"):
                    for t in self.reading(clock, packets, held=held, goes_on=goes_on):
                        got.append(t)
                self.assertEqual(got, [i / 25 for i in range(n)] + (held or []))
                self.assertAlmostEqual((clock.t - START_NS) / 1e9, max(0, n - 1) / 25 + 8.0, delta=0.05)
                self.assertEqual(source._read_limit.end, math.inf)
        # The next connection starts anew: its end is an ordinary one
        self.assertEqual(list(self.reading(Virtual(), [(0.0, 1), (0.5, 1)])), [0.0, 0.5])

    def test_since_when_a_read_waited(self):
        clock = Virtual()
        for t in self.reading(clock, [(0.0, 1), (0.5, 1), (1.0, 1), (1.1, 1), (1.2, 0), (1.3, 1), (1.5, 0), (2.5, 1)]):
            clock.t += 0.2e9 if t == 1.0 else 30 * MS  # so the one of 1.1 s is there already when it is asked for
        self.assertEqual(self.waits, [None, 0.03, 0.53, None, 1.23, 1.33])

    def test_nothing_at_all_comes(self):  # PyAV's own limit
        clock = Virtual()
        with self.assertRaises(av.error.ExitError):
            list(self.reading(clock, [(0.0, 1), (0.5, 1), (60.0, 1)]))
        self.assertAlmostEqual((clock.t - START_NS) / 1e9, 0.5 + 4.0, delta=0.05)

    def test_a_picture_now_and_then_is_enough(self):
        packets = sorted([(i / 50, 0) for i in range(3000)] + [(7.5 * i, 1) for i in range(8)])
        self.assertEqual(list(self.reading(Virtual(), packets)), [7.5 * i for i in range(8)])

    def test_what_the_reader_does_meanwhile_is_no_silence_of_the_camera(self):
        clock, n = Virtual(), 0
        for _ in self.reading(clock, [(i / 50, i % 2) for i in range(500)]):
            n += 1
            clock.t += 10_000_000_000 if n % 50 == 0 else 0  # a reader that is held up for longer than the limit
        self.assertEqual(n, 250)

    def test_a_file_may_take_its_time(self):
        self.assertEqual(list(self.reading(Virtual(), [(0.0, 1), (500.0, 0), (1000.0, 1)], math.inf, math.inf)), [0.0, 1000.0])

    def test_the_limit_is_that_of_one_thread(self):
        self.assertIs(av.container.core.time, source._read_limit)
        source._read_limit.end = 0.0
        self.addCleanup(setattr, source._read_limit, "end", math.inf)
        first, second = (av.container.core.time.monotonic() for _ in range(2))
        self.assertGreater(first, source.time.monotonic() + 1e8)
        self.assertGreater(second, first + 1e8)  # also when the read that is to be ended begins only now
        with ThreadPoolExecutor(1) as other:
            self.assertAlmostEqual(other.submit(av.container.core.time.monotonic).result(), source.time.monotonic(), delta=5)

    def test_the_size_may_be_known_later(self):
        for untimed, fps in ((False, 25.0), (True, None)):
            s = self.segment("http://192.0.2.10/s", "h264", 0x0080 if untimed else 0)
            with mock.patch.object(source, "probe_stream", return_value=replace(probe_info(), width=1280)) as again:
                s.update_probe()
            again.assert_called_once_with(s.container, s.stream)
            self.assertEqual((s.probe.width, s.probe.fps), (1280, fps))

    def test_other_cameras_keep_their_times(self):
        packet = av.Packet(b"nal")
        packet.pts, packet.dts, packet.duration = 7, 6, 1
        s = self.segment("http://192.0.2.10/s", "mpegts", 0, [packet, av.Packet()])
        self.assertEqual([(p.pts, p.dts, p.duration) for p in s.packets(mock.Mock(side_effect=AssertionError))], [(7, 6, 1)])


class ReadAheadTests(unittest.TestCase):
    """An HLS camera is read by a thread of its own. (Real threads and real time.)"""

    def segment(self, demux, limit_s: float = 10.0) -> Segment:
        self.closed: list[bool] = []  # by the thread that reads ahead?
        container = SimpleNamespace(format=SimpleNamespace(name="hls", flags=0), demux=demux,
                                    close=lambda: self.closed.append(threading.current_thread() is not threading.main_thread()))
        stream = SimpleNamespace(time_base=Fraction(1, 25))
        segment = Segment(container, stream, probe_info(), "http://192.0.2.10/live.m3u8", 0, True, limit_s)
        self.addCleanup(segment.close)
        return segment

    @staticmethod
    def packets(n: int):
        for i in range(n):
            p = av.Packet(b"picture")
            p.pts = p.dts = i
            yield p

    @staticmethod
    def silence(limit_s: float = 0.02):
        """What a read does while nothing comes: FFmpeg looks at the clock again and again, until PyAV's limit is over."""
        now = av.container.core.time.monotonic
        start = now()
        while now() <= start + limit_s:
            time.sleep(0.005)
        raise av.error.ExitError(1, "Immediate exit requested")

    def wait_until(self, pred) -> None:
        end = time.monotonic() + 10
        while not pred() and time.monotonic() < end:
            time.sleep(0.005)
        self.assertTrue(pred())

    def test_it_reads_ahead_but_not_without_end(self):
        # The next segment must be asked for long before the last picture of this one is handed on
        read, ahead = [], source._AHEAD
        segment = self.segment(lambda stream: (read.append(p.dts) or p for p in itertools.chain(self.packets(1000), [av.Packet()])))
        self.assertEqual((read, segment._reader), ([], None))  # not before it is asked for
        packets = segment.packets()
        got = [next(packets).dts]
        self.wait_until(lambda: len(read) == ahead + 2)  # the first one, those that wait, and one for which there is no room
        time.sleep(0.3)
        self.assertEqual(len(read), ahead + 2)
        self.assertGreaterEqual(ahead, 60 * 3)  # 3 s of 60 pictures each: so late a server may answer
        for p in packets:
            got.append(p.dts)
        self.assertEqual(got, list(range(1000)))
        self.assertFalse(segment._reader.is_alive())
        self.assertEqual(self.closed, [])  # that is up to the channel

    def test_since_when_a_picture_was_waited_for(self):
        come = threading.Event()

        def demux(stream):
            yield from itertools.islice(self.packets(3), 2)
            read.set()
            come.wait(10)
            yield from self.packets(1)

        segment, read = self.segment(demux), threading.Event()
        packets = segment.packets()
        next(packets)
        self.assertTrue(read.wait(10))
        segment.t_wait = 1  # that of an earlier one
        next(packets)
        self.assertIsNone(segment.t_wait)  # it was there
        asked = time.monotonic_ns()
        threading.Timer(0.3, come.set).start()
        next(packets)
        self.assertTrue(asked <= segment.t_wait < asked + 100 * MS < time.monotonic_ns() - 100 * MS)

    def test_no_thread_to_be_had(self):  # there are too many on the computer: the channel tries again later
        segment = self.segment(lambda stream: self.packets(1))
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("can't start new thread")):
            self.assertRaisesRegex(RuntimeError, "^can't start", next, segment.packets())
        segment.close()
        self.assertEqual(self.closed, [False])

    def test_the_end_and_an_error_come_after_the_pictures(self):
        def failing(exc):
            def demux(stream):
                yield from self.packets(5)
                raise exc
            return demux

        for demux, error in ((lambda stream: self.packets(5), None), (failing(ValueError("a bug")), ValueError),
                             (failing(av.error.HTTPNotFoundError(1, "Not Found")), av.error.HTTPNotFoundError)):
            with self.subTest(error=error):
                segment, got, seen = self.segment(demux), [], None
                packets = segment.packets()
                got.append(next(packets).dts)
                segment._reader.join(10)  # it has read all, and what ended it, while the first picture is worked on
                try:
                    for p in packets:
                        got.append(p.dts)
                except Exception as exc:
                    seen = type(exc)
                self.assertEqual((got, seen), ([0, 1, 2, 3, 4], error))

    def test_no_picture_for_too_long(self):
        # PyAV's limit is not for this thread: it may wait for a segment of 30 s while the pictures of the last one are handed on
        def demux(stream):
            yield from self.packets(2)
            self.silence()

        segment, got = self.segment(demux, limit_s=0.5), []
        with self.assertRaisesRegex(TimeoutError, "^no picture for 0.5 s$"):
            for p in segment.packets():
                got.append(p.dts)
                time.sleep(0.6 if len(got) == 1 else 0)  # the time of the reader itself does not count
                last = time.monotonic()
        self.assertEqual(got, [0, 1])
        self.assertAlmostEqual(time.monotonic() - last, 0.5, delta=0.2)
        self.assertTrue(segment._reader.is_alive())
        segment.close()
        self.assertFalse(segment._reader.is_alive())
        self.assertEqual(source._read_limit.stop, None)  # of this thread

    def test_close_ends_what_the_thread_does(self):
        def silent(stream):
            yield from self.packets(1)
            self.silence()

        for name, demux in (("waits for the camera", silent), ("has no room", lambda stream: self.packets(1000))):
            with self.subTest(name):
                segment = self.segment(demux)
                next(segment.packets())
                time.sleep(0.2)
                self.assertTrue(segment._reader.is_alive())
                t = time.monotonic()
                segment.close()
                self.assertLess(time.monotonic() - t, 0.5)
                self.assertFalse(segment._reader.is_alive())
                self.assertIn(False, self.closed)
        segment = self.segment(lambda stream: self.packets(1))  # never read
        segment.close()
        self.assertEqual((segment._reader, self.closed), (None, [False]))

    def test_a_wait_that_nothing_ends(self):
        # FFmpeg looks up the name of a server without a look at the clock. The channel goes on; the thread closes the
        # connection when it comes back, and not before: FFmpeg still works with it
        found = threading.Event()

        def demux(stream):
            yield from self.packets(1)
            found.wait(10)
            self.silence()

        segment = self.segment(demux)
        next(segment.packets())
        with mock.patch.object(source, "_CLOSE_S", 0.2):
            segment.close()
        self.assertTrue(segment._reader.is_alive() and segment._reader.daemon)  # (it does not keep the program from ending)
        self.assertEqual(self.closed, [])
        found.set()
        segment._reader.join(10)
        self.assertEqual(self.closed, [True])


class OpenTests(unittest.TestCase):
    OPTIONS = {"max_ts_probe": "3", "merge_pmt_versions": "1", "seg_format_options": "merge_pmt_versions=1"}

    def opened(self, url: str, timeout_s: float = 4.0, **kw):
        """The arguments with which ``url`` was opened."""
        with mock.patch.object(source.av, "open", side_effect=OSError("no")) as opened:
            with self.assertRaises(SourceError):
                open_segment(url, 0, timeout_s, **kw)
        return opened.call_args

    def test_a_camera_has_time_limits_and_a_file_has_none(self):
        # FFmpeg's look at the stream should be over before a limit is: cut off, the connection breaks after its first pictures
        for timeout_s, wait, look in ((4.0, "4000000", "3000000"), (1.5, "1500000", "1500000")):
            self.assertEqual(self.opened("http://192.0.2.10/s", timeout_s, camera=True), mock.call(
                "http://192.0.2.10/s", timeout=(2 * timeout_s, 2 * timeout_s),
                options={"rw_timeout": wait, "analyzeduration": look, **self.OPTIONS}))
        rtsp = mock.call("rtsp://192.0.2.10/s", options={"rtsp_transport": "tcp", "timeout": "4000000"}, timeout=(4.0, 4.0))
        self.assertEqual(self.opened("rtsp://192.0.2.10/s", camera=True), rtsp)
        self.assertEqual(self.opened("rtsp://192.0.2.10/s"), rtsp)
        for url, target in (("http://192.0.2.10/clip.mp4", "http://192.0.2.10/clip.mp4"), ("/data/a.mp4", "/data/a.mp4"),
                            ("file:///data/a.mp4", "/data/a.mp4"), ("HTTP://Cam1/Clip.mp4", "http://Cam1/Clip.mp4"),
                            ("FILE:///Data/A.mp4", "/Data/A.mp4"), ("Data/A.MP4", "Data/A.MP4")):
            self.assertEqual(self.opened(url), mock.call(target))

    def container(self, codec: str = "h264") -> SimpleNamespace:
        streams = [SimpleNamespace(time_base=Fraction(1, 90_000), codec_context=SimpleNamespace(name=name)) for name in codec.split("+")]
        return SimpleNamespace(format=SimpleNamespace(name="mpegts", flags=0), duration=None, close=mock.Mock(),
                               streams=SimpleNamespace(video=streams))

    def test_a_look_at_the_stream_that_was_cut_off(self):
        # FFmpeg measures its look by the rate that the camera states. While nothing moves many cameras send far fewer
        # pictures, and the limit came first. The camera was connected again and again
        web, rtsp = "http://192.0.2.10/s", "rtsp://192.0.2.10/s"
        for url, camera, took_s, fails, looks in ((web, True, 7.9, None, ["look"]), (web, True, 8.1, None, ["look", "glance"]),
                                                  (web, True, 8.1, 1, ["look", "glance"]), (web, True, 8.1, 0, ["look"]),
                                                  (rtsp, True, 8.1, None, ["rtsp"]), (web, False, 8.1, None, ["none"])):
            with self.subTest(url=url, camera=camera, took_s=took_s, fails=fails):
                opens = [(took_s, i != fails) for i in range(2)]
                asked, containers, segment = self.opens(url, opens, camera=camera)
                self.assertEqual(asked, looks)
                self.assertEqual(segment and segment.container, None if fails is not None else containers[-1])
                self.assertEqual([c.close.call_count for c in containers], [1, 0][-len(containers):] if fails is None else [1] * fails)

    def opens(self, url: str, opens, camera: bool = True, pictures: bool = True, codec: str = "h264", **kw):
        """What ``open_segment`` asks for with 4 s, given (how long each open takes, whether the camera accepts it): the kinds of
        look, the containers that it got, and the segment or None."""
        asked, containers, now, left = [], [], [100.0], iter(opens)
        limits = {"rw_timeout": "4000000", "analyzeduration": "3000000", **self.OPTIONS}
        known = {"look": ((8.0, 8.0), limits), "none": (None, None), "rtsp": ((4.0, 4.0), {"rtsp_transport": "tcp", "timeout": "4000000"}),
                 "glance": ((8.0, 8.0), {**limits, "analyzeduration": "1", "fpsprobesize": "2"})}

        def opening(address, options=None, timeout=None):
            asked.append(next((name for name, limits in known.items() if limits == (timeout, options)), (timeout, options)))
            took_s, accepted = next(left)
            now[0] += took_s
            if not accepted:
                raise av.error.HTTPServerError(1, "Service Unavailable")
            containers.append(self.container(codec))
            if not pictures:
                containers[-1].streams.video.clear()
            return containers[-1]

        with mock.patch.object(source.av, "open", side_effect=opening), \
                mock.patch.object(source, "probe_stream", return_value=probe_info()), \
                mock.patch.object(source, "time", SimpleNamespace(monotonic=lambda: now[0])):
            try:
                return asked, containers, open_segment(url, 0, 4.0, camera=camera, **kw)
            except SourceError:
                return asked, containers, None

    def test_a_slow_camera_is_remembered(self):
        # One that serves only one client refuses the second connection until it has noticed that the first is gone. When the next
        # attempt began with a full look again, the same happened again, for ever
        quiet, web = threading.Event(), "http://192.0.2.10/s"
        for opens, looks, opened in (([(0.1, False)], ["look"], False), ([(9.0, False)], ["look"], False), ([(1.0, True)], ["look"], True),
                                     ([(9.0, True), (0.1, False)], ["look", "glance"], False),
                                     ([(0.1, False)], ["glance"], False), ([(0.1, True)], ["glance"], True),
                                     ([(9.0, True)], ["glance"], True)):
            with self.subTest(opens=opens, looks=looks):
                asked, _, segment = self.opens(web, opens, quiet=quiet)
                self.assertEqual((asked, segment is not None), (looks, opened))
        self.assertEqual(self.opens(web, [(1.0, True)])[0], ["look"])  # another camera
        # So short a look may miss the video. The next one is a full one again
        asked, containers, segment = self.opens(web, [(1.0, True)], pictures=False, quiet=quiet)
        self.assertEqual((asked, segment, containers[0].close.call_count), (["glance"], None, 1))
        self.assertEqual(self.opens(web, [(1.0, True)], quiet=quiet)[0], ["look"])

    def test_mjpeg_opens_with_its_first_picture(self):
        # (multipart) So nothing cuts its look off, however long it took to come. With hardly any look FFmpeg waits for three more:
        # a camera that was slow once, and sends one every 4 s, was cut each time from then on
        quiet = threading.Event()
        asked, containers, segment = self.opens("http://192.0.2.10/s", [(9.0, True)], codec="mjpeg", quiet=quiet)
        self.assertEqual((asked, quiet.is_set(), containers[0].close.call_count), (["look"], False, 0))
        self.assertIs(segment.container, containers[0])
        self.assertEqual(self.opens("http://192.0.2.10/s", [(9.0, True)] * 2, codec="h264+mjpeg", quiet=quiet)[0], ["look", "glance"])
        self.assertTrue(quiet.is_set())
        # and one that sent few pictures, and was set to MJPEG since: the next look is a full one again
        for looks in (["glance"], ["look"]):
            asked, containers, segment = self.opens("http://192.0.2.10/s", [(9.0, True)], codec="mjpeg", quiet=quiet)
            self.assertEqual((asked, quiet.is_set(), containers[0].close.call_count), (looks, False, 0))
            self.assertIs(segment.container, containers[0])

    def test_a_codec_without_a_decoder(self):
        # AVS3, or a name in the SDP that FFmpeg does not know. PyAV gives such a stream no codec context: the channel counted a
        # crash, its status said 'AttributeError', and the connection stayed open until Python's garbage collector found it
        web = "http://192.0.2.10/s"
        for url, camera, took_s in ((web, True, 1.0), (web, True, 9.0), ("rtsp://user:s3cret@192.0.2.10/s", True, 9.0),
                                    (web, False, 1.0), ("/data/a.mp4", False, 1.0)):
            with self.subTest(url=url, camera=camera, took_s=took_s):
                container, quiet, now = self.container(), threading.Event(), [100.0]
                container.streams.video[0].codec_context = None
                with mock.patch.object(source.av, "open", side_effect=lambda *a, **k: now.append(now[-1] + took_s) or container) as opened, \
                        mock.patch.object(source, "time", SimpleNamespace(monotonic=lambda: now[-1])), \
                        self.assertRaisesRegex(SourceError, "^no decoder for the video codec of ") as error:
                    open_segment(url, 0, 4.0, camera=camera, quiet=quiet)
                self.assertNotIn("s3cret", str(error.exception))
                self.assertEqual((opened.call_count, container.close.call_count, quiet.is_set()), (1, 1, False))

    def test_the_limit_without_a_picture(self):
        with mock.patch.object(source.av, "open", return_value=self.container()), \
                mock.patch.object(source, "probe_stream", return_value=probe_info()):
            for url, camera, limit_s in (("http://192.0.2.10/s", True, 8.0), ("rtsp://192.0.2.10/s", True, 8.0),
                                         ("rtsp://192.0.2.10/s", False, 8.0), ("http://192.0.2.10/s", False, math.inf),
                                         ("/data/a.mp4", False, math.inf)):
                with self.subTest(url=url, camera=camera), mock.patch.object(source, "Segment") as segment:
                    open_segment(url, 3, 4.0, camera=camera)
                    self.assertEqual(segment.call_args.args[3:], (url, 3, camera, limit_s))

    def test_a_scheme_in_capitals(self):  # FFmpeg: 'Protocol not found'
        for url, address in (("RTSP://Cam1/Live", "rtsp://Cam1/Live"), ("HTTP://Cam1/Live", "http://Cam1/Live")):
            self.assertEqual(self.opened(url, camera=True).args, (address,))


class EndedPlaylistTests(unittest.TestCase):
    LIVE = "#EXTM3U\n#EXTINF:2.0,\nsegment1.ts\n"
    MASTER = "#EXTM3U\r\n#EXT-X-STREAM-INF:BANDWIDTH=1\r\n#a comment\r\n\r\nlow/live.m3u8?x=1\r\n#EXT-X-STREAM-INF:B=2\r\nhigh.m3u8\r\n"

    def open(self, playlists: dict, url: str = "http://u:pw@192.0.2.10/s/live.m3u8", duration=60_000_000, name="hls", **kw):
        """Open a camera whose addresses give these playlist texts; returns the addresses whose text was read.
        ``self.opened``: the container of each open; ``self.looks``: how long FFmpeg may look at the stream, in µs.
        ``duration``: that of all, or one for each."""
        read, self.opened, self.looks = [], [], []
        durations = itertools.repeat(duration) if duration is None or isinstance(duration, int) else iter(duration)

        def fake(address, format=None, **kw):
            if format is None:
                stream = SimpleNamespace(time_base=Fraction(1, 90_000), codec_context=SimpleNamespace(name="h264"))
                self.opened.append(mock.MagicMock(streams=SimpleNamespace(video=[stream]), duration=next(durations),
                                                  format=SimpleNamespace(name=name, flags=0)))
                self.looks.append(kw["options"]["analyzeduration"])
                return self.opened[-1]
            self.assertEqual((format, kw), ("data", {"timeout": (6.0, 6.0), "options": {
                "rw_timeout": "3000000", "analyzeduration": "3000000", **OpenTests.OPTIONS}}))
            read.append(address)
            if address not in playlists:
                raise av.error.HTTPNotFoundError(1, "not found")
            container = mock.MagicMock()
            text = playlists[address]
            text = next(text) if isinstance(text, itertools.chain) else text  # (another one each time)
            parts = [text[:9].encode(), text[9:].encode(), b""] if isinstance(text, str) else text
            container.__enter__.return_value.demux.return_value = (av.Packet(p) if p else av.Packet() for p in parts)
            return container

        with mock.patch.object(source.av, "open", side_effect=fake), \
                mock.patch.object(source, "probe_stream", return_value=probe_info()):
            segment = open_segment(url, 0, 3.0, camera=True, **kw)
        self.assertIs(segment.container, self.opened[-1])
        self.assertEqual([c.close.call_count for c in self.opened], [1] * (len(self.opened) - 1) + [0])
        return read

    def test_a_playlist_that_has_ended_is_refused(self):
        end = self.LIVE + "#EXT-X-ENDLIST\n"
        for scheme, master in itertools.product(("http", "https"), (False, True)):
            at = f"{scheme}://u:pw@192.0.2.10/s/"
            url = at + "live.m3u8"
            playlists = {url: self.MASTER, at + "low/live.m3u8?x=1": end} if master else {url: end}
            with self.subTest(url=url, master=master), self.assertRaisesRegex(SourceError, "the HLS playlist has ended") as ctx:
                self.open(playlists, url)
            self.assertIn(f"open failed for {scheme}://***@192.0.2.10/s/live.m3u8: ", str(ctx.exception))
            self.assertEqual([c.close.call_count for c in self.opened], [1])
            self.assertEqual(self.open(playlists, url, ended_ok=True), [])  # not even looked at

    def test_every_other_playlist_is_read(self):
        # A list with a length is read twice, and opened anew between the two
        at = "http://u:pw@192.0.2.10/s/"
        self.assertEqual(self.open({at + "live.m3u8": self.LIVE}), 2 * [at + "live.m3u8"])
        self.assertEqual(self.open({at + "live.m3u8": self.MASTER, at + "low/live.m3u8?x=1": self.LIVE}),
                         2 * [at + "live.m3u8", at + "low/live.m3u8?x=1"])
        self.assertEqual(self.open({at + "live.m3u8": self.MASTER}), 2 * [at + "live.m3u8", at + "low/live.m3u8?x=1"])
        self.assertEqual(self.open({}), 2 * [at + "live.m3u8"])  # not known: read it
        self.assertEqual(self.looks, 2 * ["3000000"])
        quiet = threading.Event()
        quiet.set()
        self.open({}, quiet=quiet)
        self.assertEqual(self.looks, 2 * ["1"])  # a camera that sends few pictures
        # The usual camera: no length, and so opened once and no other request; a recording of another format has a length
        for kw in ({"duration": None}, {"name": "mov,mp4"}):
            self.assertEqual((self.open({}, **kw), len(self.opened)), ([], 1))

    def test_a_camera_that_comes_back_while_it_is_opened(self):
        # FFmpeg reads the ended list, the camera comes back, and we read its new list: FFmpeg would play the old one from
        # its start
        url, end = "http://u:pw@192.0.2.10/s/live.m3u8", self.LIVE + "#EXT-X-ENDLIST\n"
        self.assertEqual(self.open({url: self.LIVE}, duration=(60_000_000, None)), [url])  # the usual list: no length
        self.assertEqual(self.open({url: self.LIVE}, duration=(60_000_000, 4_000_000)), [url, url])
        # and stops again
        with self.assertRaisesRegex(SourceError, "the HLS playlist has ended"):
            self.open({url: itertools.chain([self.LIVE, end])})
        self.assertEqual([c.close.call_count for c in self.opened], [1, 1])

    def test_a_server_that_misbehaves_does_not_hold_the_channel(self):
        at = "http://u:pw@192.0.2.10/s/"
        for variant in ("file:///dev/zero", "pipe:0", "tcp://192.0.2.10:1"):  # not opened
            self.assertEqual(self.open({at + "live.m3u8": self.MASTER.replace("low/live.m3u8?x=1", variant)}), 2 * [at + "live.m3u8"])
        for piece, clock in ((b"#" * 100_000, itertools.repeat(0)), (b"#", itertools.count())):  # no end; a byte a second
            with self.subTest(size=len(piece)), mock.patch.object(source.time, "monotonic", side_effect=clock):
                pieces = itertools.repeat(piece, 1000)
                self.assertEqual(self.open({at + "live.m3u8": pieces}), 2 * [at + "live.m3u8"])
                self.assertGreater(len(list(pieces)), 0)  # it did not go on to the last one


class AddressTests(unittest.TestCase):
    def test_which_channel_is_a_camera(self):
        for url, loop, in_live_mode, in_video_mode in (
                ("rtsp://cam1/s", False, True, True), ("RTSPS://cam1/s", False, True, True),
                ("http://cam1/s", False, True, False), ("HTTPS://cam1/s", False, True, False),
                ("http://cam1/s", True, False, False), ("rtmp://cam1/s", False, True, False),
                ("udp://239.0.0.1:1234", False, True, False),
                ("/data/a.mp4", False, False, False), ("file:///data/a.mp4", False, False, False),
                ("FILE:///data/a.mp4", False, False, False), ("/data/a.mp4", True, False, False)):
            with self.subTest(url=url, loop=loop):
                ch = ChannelConfig(id="c", url=url, loop=loop)
                self.assertEqual((ch.is_camera(True), ch.is_camera(False)), (in_live_mode, in_video_mode))
                # A worker process with a camera or a loop, whatever else it reads, is started again when it ends
                for mode, camera in (("live", in_live_mode), ("video", in_video_mode)):
                    cfg = SimpleNamespace(pipeline=SimpleNamespace(mode=mode, ingest_workers=1, transport_slots=0))
                    workers = IngestWorkers(cfg, [ch, ChannelConfig(id="f", url="/data/b.mp4")], [], mock.Mock(), socket_path="s",
                                            run_dir="r", instance_id="i", frame_hw=(64, 64), resize="", interpolation="").workers
                    self.assertEqual([w.never_ending for w in workers], [camera or loop])

    def test_waiting_for_the_end(self):
        # 'run' without --duration ends when every file has ended, even if a channel's thread is gone; a camera has no end
        for url, loop, mode, ends in (("rtsp://cam1/s", False, "live", False), ("http://cam1/s", False, "live", False),
                                      ("http://cam1/s", False, "video", True), (str(CLIP), False, "live", True),
                                      (str(CLIP), True, "live", False)):
            with self.subTest(url=url, loop=loop, mode=mode), mock.patch("qsentry.app.time") as clock:
                clock.monotonic.side_effect = itertools.count()
                p = Pipeline.__new__(Pipeline)
                p.cfg = SimpleNamespace(pipeline=SimpleNamespace(mode=mode))
                p.channels, p.workers, p.stop_event = [ChannelConfig("c", url, loop)], None, threading.Event()
                p.runners = [SimpleNamespace(finished=threading.Event())]
                p.runners[0].finished.set()
                p.wait(5)
                self.assertEqual(clock.sleep.call_count == 0, ends)

    def test_an_address_of_an_unknown_kind_is_refused(self):  # it would be tried for ever
        for url in ("htp://cam1/s", "rstp://cam1/s", "srt://cam1:9000", "a+b://x", "htt p://cam1/s", "http_://cam1/s",
                    "1http://cam1/s", "://cam1/s", "\"http://cam1/s\"", "<http://cam1/s>", "url=http://cam1/s", "\ufeffhttp://cam1/s",
                    "h\u200bttp://cam1/s", "ㅗㅅㅅㅔ://cam1/s", " rtmp://cam1/s"):
            with self.subTest(url=url), self.assertRaisesRegex(ConfigError, r"url: unknown kind of address") as ctx:
                check_url(url, "url", ".")
            self.assertNotIn("cam1", str(ctx.exception))
        for url in ("HTTP://cam1/s", "Rtsp://cam1/s", "udp://239.0.0.1:1234", "unix:///run/camera.sock", str(CLIP), f"file://{CLIP}",
                    *(f"{x}://cam1/s" for x in ("rtsp rtsps http https rtmp rtmps rtmpt rtmpts udp udplite rtp tcp tls unix "
                                                "mmsh mmst ftp").split())):
            check_url(url, "url", ".")

    def test_the_kinds_that_ffmpeg_opens(self):
        # Without a listener every one of them fails for another reason than an unknown protocol
        from qsentry.common.config import _SCHEMES

        for scheme in sorted(_SCHEMES - {"file", "udp", "udplite", "rtp"}):  # these open without a partner and then wait
            with self.subTest(scheme=scheme):
                with self.assertRaises(SourceError) as ctx:
                    open_segment(f"{scheme}://127.0.0.1:9/s", 0, 0.5, camera=True)
                self.assertNotIn("ProtocolNotFound", str(ctx.exception))

    def config(self, mode: str = "live", rtsp: dict | None = None, **channel):
        return parse_config({"pipeline": {"mode": mode}, "rtsp": rtsp or {}, "channels": [{"id": "c1", **channel}]})

    def test_warnings(self):
        loop, bound = "this address is played like a file: without time limits, from its start again", "above the 35 s of MUST-01"
        slow = {"backoff_max_s": 60}
        for text, channel, rtsp in ((loop, {"url": "http://cam1/s", "loop": True}, None),
                                    (bound, {"url": "http://cam1/s"}, slow), (bound, {"url": "rtsp://cam1/s"}, slow)):
            with self.subTest(channel=channel), self.assertLogs("qsentry.common.config", "WARNING") as logs:
                self.config(rtsp=rtsp, **channel)
            self.assertEqual([text in line for line in logs.output], [True])
        for channel, rtsp in (({"url": "http://cam1/s"}, None), ({"url": str(CLIP), "loop": True}, None),
                              ({"url": str(CLIP)}, slow)):
            with self.subTest(channel=channel), self.assertNoLogs("qsentry.common.config", "WARNING"):
                self.config(rtsp=rtsp, **channel)

    def test_an_rtsp_camera_cannot_loop(self):
        with self.assertRaisesRegex(ConfigError, "channel c1: loop does not apply to an rtsp:// address"):
            self.config(url="rtsp://cam1/s", loop=True)

    def test_a_time_limit_that_ffmpeg_does_not_take(self):  # 2,148 s overflow its 32-bit microseconds
        self.assertEqual(self.config(url="rtsp://cam1/s", rtsp={"timeout_s": 2000}).rtsp.timeout_s, 2000)
        for value in (2000.1, 1e9):
            with self.subTest(value=value), self.assertRaisesRegex(ConfigError, "rtsp.timeout_s must be at most 2000"):
                self.config(url="rtsp://cam1/s", rtsp={"timeout_s": value})

    def test_a_recording_on_a_web_server_stays_a_file_in_video_mode(self):
        ch = self.config(mode="video", url="http://192.0.2.10/clip.mp4", pacing="asap").channels[0]
        self.assertFalse(ch.is_camera(False))


PICTURE = SimpleNamespace(pts=None)  # one that the decoder gives; without a time it is no sample


class StatusTests(unittest.TestCase):
    def run_channel(self, url: str, connection, decode=lambda packet: [], loop: bool = False, clock=LiveClock, fails=(),
                    step_down: bool = True, **stream) -> ChannelCounters:
        """A channel until its stop event is set; ``connection(runner)`` gives the packets of each connection.
        ``fails``: which attempts to connect fail (0, 1, ...). ``self.seen``: what the channel remembers of an HLS camera."""
        counters, calls, self.quiet = ChannelCounters("c"), itertools.count(1), []
        runner = channel.ChannelRunner(ChannelConfig("c", url, loop), 0, transport=None, resizer=None, clock=clock(),
                                       counters=counters, rtsp=RtspConfig(backoff_initial_s=0.001, backoff_max_s=0.001),
                                       overload_step_down=step_down)
        segment = SimpleNamespace(**{"stream": None, "time_base": Fraction(1, 25), "untimed": False, "probe": probe_info(),
                                     "close": lambda: None, **stream})
        decoder = SimpleNamespace(decode=decode, errors=0, corrupt_frames=0, monitor=SimpleNamespace(done=False), describe=dict)

        def connect(*args, camera=False, quiet=None, **kw):
            if next(calls) == 20:  # something is wrong: end all the same
                runner.stop_event.set()
            self.as_camera = camera
            if camera:
                self.quiet.append((quiet, quiet.is_set()))
                quiet.set()
            if counters.connects + counters.connect_failures in fails:
                raise SourceError("open failed")
            return segment

        def packets(*args, seen):
            self.seen = seen
            return connection(runner)

        with mock.patch.object(channel, "open_segment", side_effect=connect), \
                mock.patch.object(channel, "SoftwareDecoder", return_value=decoder), \
                mock.patch.object(channel, "iter_packets", side_effect=packets):
            runner.run()
        return counters

    def test_only_pictures_make_a_camera_stream(self):
        # A server may accept every connection and describe a video of which nothing comes, or nothing that can be decoded:
        # with each new connection the channel looked normal again, for most of the time
        for url in ("rtsp://192.0.2.10/s", "http://192.0.2.10/s"):
            seen = []

            def connection(runner):
                seen.append(runner.counters.status)
                if len(seen) in (2, 4):
                    for data in (b"no picture", b"no picture", *([b"picture"] if len(seen) == 4 else [])):
                        packet = av.Packet(data)
                        packet.is_keyframe = True
                        yield PacketItem(packet=packet, t_recv_ns=0)
                    seen.append((runner.counters.status, runner.counters.analysis_state()))
                if len(seen) == 7:
                    runner.stop_event.set()
                raise TimeoutError("no picture for 10 s")

            with self.subTest(url=url), self.assertLogs(channel.log, "WARNING"):
                c = self.run_channel(url, connection, lambda packet: [PICTURE] if packet and bytes(packet) == b"picture" else [])
                self.assertEqual(seen, ["starting", "reconnecting", ("reconnecting", "stopped"), "reconnecting",
                                        ("streaming", "normal"),  # it has 10 s for its first sample
                                        "reconnecting", "reconnecting"])
                self.assertEqual((c.connects, c.read_errors, c.crashes), (5, 5, 0))

    def test_pictures_without_samples_are_no_analysis(self):
        states = []

        def connection(runner):
            for _ in range(3):
                packet = av.Packet(b"picture")
                packet.is_keyframe = True
                yield PacketItem(packet=packet, t_recv_ns=0)
                states.append(runner.counters.analysis_state())
                runner.counters.last_sample_ns -= 11_000 * MS
            runner.stop_event.set()

        self.run_channel("http://192.0.2.10/s", connection, lambda packet: [PICTURE])
        self.assertEqual(states, ["normal", "stopped", "stopped"])

    def test_how_a_channel_opens_its_address(self):
        web, rtsp = "http://192.0.2.10/s", "rtsp://192.0.2.10/s"
        for url, loop, clock, camera in ((web, False, LiveClock, True), (web, True, LiveClock, False), (web, False, VideoClock, False),
                                         (rtsp, False, LiveClock, True), ("clip.mp4", True, LiveClock, False)):
            with self.subTest(url=url, loop=loop, clock=clock):
                self.run_channel(url, lambda runner: iter(runner.stop_event.set() or ()), loop=loop, clock=clock)
                self.assertEqual(self.as_camera, camera)

    def test_what_was_read_is_remembered_over_connections(self):
        known = []

        def connection(runner):
            known.append(list(self.seen))
            self.seen.append(len(known))
            if len(known) == 3:
                runner.stop_event.set()
            raise TimeoutError("no picture for 10 s")
            yield

        with mock.patch.object(channel, "log"):
            c = self.run_channel("http://192.0.2.10/live.m3u8", connection, fails=(1, 2))
        self.assertEqual((known, c.connects, c.connect_failures), ([[], [1], [1, 2]], 3, 2))
        self.assertGreater(self.seen.maxlen, 100)  # three segments of 30 s with a keyframe a second
        quiet = self.quiet[0][0]  # whether it sends few pictures, too
        self.assertEqual(self.quiet, [(quiet, False), *4 * [(quiet, True)]])
        self.run_channel("http://192.0.2.11/live.m3u8", lambda runner: iter(runner.stop_event.set() or ()))
        self.assertEqual([was_set for _, was_set in self.quiet], [False])  # another camera

    def test_a_file_whose_pictures_come_at_its_end(self):
        # One of a few pictures, which the decoder holds until it is emptied: samples came, and the channel looked stopped
        seen = []

        def connection(runner):
            seen.append((runner.counters.status, runner.counters.analysis_state()))
            yield from self.packets(2)
            if len(seen) == 3:
                runner.stop_event.set()

        c = self.run_channel("clip.mp4", connection, lambda packet: [PICTURE] if packet is None else [], loop=True)
        self.assertEqual((seen, c.frames_decoded), ([("starting", "stopped")] + 2 * [("streaming", "normal")], 2))

    def test_pictures_that_cannot_be_decoded(self):
        # The camera changed its codec, and the connection goes on: a new one starts with the right decoder. That takes 30 s,
        # but 5 minutes for a connection that has not shown a picture yet. A camera may send a keyframe a minute, or only a
        # strip of one with every picture: 160 of them at 5 a second, before the first picture was whole, passed for a failure
        web, rtsp = "http://192.0.2.10/s", "rtsp://192.0.2.10/s"
        never, first_500, one_in_100 = (lambda n: False), (lambda n: n <= 500), (lambda n: n % 100 == 0)
        for url, decodes, s_each, wanted in (
                (web, never, 0.29, 1036), (rtsp, never, 0.29, 1036), (web, never, 0.04, 1200), (web, never, 5.0, 101),
                (web, lambda n: n > 1000, 0.29, 1200), (web, first_500, 0.29, 605), (rtsp, first_500, 0.29, 605),
                (web, first_500, 0.04, 1200), (web, first_500, 1.0, 601), (web, one_in_100, 0.29, 1200), (web, first_500, 0.0, 1200),
                ("clip.mp4", never, 0.29, 1200), ("clip.mp4", first_500, 0.29, 1200)):
            passes, now = [], [0.0]  # packets of each connection; the first shows a picture, or not, and the second never does

            def connection(runner):
                passes.append(0)
                for i in range(1200 if len(passes) < 3 else 0):
                    now[0] += s_each
                    passes[-1] += 1
                    p = av.Packet(b"picture")
                    p.pts, p.is_keyframe = i, i % 50 == 0
                    yield PacketItem(packet=p, t_recv_ns=0)
                if len(passes) == 3 or passes[-1] == 1200:
                    runner.stop_event.set()

            clock = SimpleNamespace(monotonic_ns=lambda: int(now[0] * 1e9), monotonic=lambda: now[0])
            with self.subTest(url=url, s_each=s_each, wanted=wanted), mock.patch.object(channel, "log"), \
                    mock.patch.object(channel, "time", clock):
                c = self.run_channel(url, connection,
                                     lambda packet: [PICTURE] if len(passes) == 1 and packet and decodes(passes[0]) else [])
                self.assertEqual(passes, [1200] if wanted == 1200 else [wanted, 101 if s_each > 3 else 302 if s_each == 1.0 else 1036, 0])
                self.assertEqual((c.read_errors, c.crashes), (len(passes) - 1, 0))
                self.assertEqual("no picture in the last" in str(c.last_error), wanted < 1200)

    @staticmethod
    def packets(n: int, t_recv_ns=lambda i: 0):
        """``n`` pictures, 25 a second with a keyframe every 2 s."""
        for i in range(n):
            packet = av.Packet(b"picture")
            packet.pts, packet.is_keyframe = i, i % 50 == 0
            yield PacketItem(packet=packet, t_recv_ns=t_recv_ns(i))

    def test_a_camera_in_a_hurry(self):
        # At 4 times media time 20 samples a second come, and the other cameras would pay for them: 1.5 times as many as
        # usual are analysed, after a second's worth at once. Not so with pipeline.overload_step_down: false
        for hurried, step_down, left_out in ((False, True, 0), (True, True, 58), (True, False, 0)):
            now = [1.0]

            def connection(runner):
                runner.transport, runner.resizer = mock.Mock(**{"acquire.return_value": None}), mock.Mock()  # (no slot: counted)
                for item in self.packets(500):
                    item.hurried = hurried
                    now[0] += 0.01
                    yield item
                runner.stop_event.set()

            clock = SimpleNamespace(monotonic_ns=lambda: int(now[0] * 1e9), monotonic=lambda: now[0])
            with self.subTest(hurried=hurried, step_down=step_down), mock.patch.object(channel, "time", clock):
                c = self.run_channel("http://192.0.2.10/s", connection,
                                     lambda p: [SimpleNamespace(pts=p.pts, width=64, height=64, key_frame=False)] if p else [],
                                     step_down=step_down)
                self.assertEqual((c.samples, c.dropped_rate, c.dropped_no_slot), (100, left_out, 100 - left_out))

    def test_what_is_behind_and_what_only_seems_so(self):
        # early_ns: the picture only seems late, by its timestamps (B-frames); lag_ns: ingest is behind. Each picture comes
        # out of the decoder with the next packet, 40 ms later
        for early_ms, lag_ms in ((400, 0), (0, 400)):
            sent, held = [], []

            def connection(runner):
                runner.resizer, runner.transport = mock.Mock(), SimpleNamespace(
                    acquire=lambda **kw: SimpleNamespace(array=None), publish=lambda lease, m: sent.append(m))
                start = time.monotonic_ns()
                for item in self.packets(50, lambda i: start + i * 40 * MS):
                    item.early_ns, item.lag_ns = early_ms * MS, lag_ms * MS
                    yield item
                runner.stop_event.set()

            def decode(packet):
                held.append(SimpleNamespace(pts=packet.pts, width=64, height=64, key_frame=False) if packet else None)
                return [f for f in held[-2:-1] if f]

            with self.subTest(early_ms=early_ms, lag_ms=lag_ms):
                c = self.run_channel("rtsp://192.0.2.10/s", connection, decode)
                self.assertEqual({m.reorder_ns for m in sent}, {(40 + early_ms) * MS})
                self.assertEqual((c.ingest_lag_ms, c.last_degrade_ns > 0), (lag_ms, lag_ms > 0))

    def test_every_connection_starts_anew(self):
        # RTSP or not: the grid of the samples and the packet ring begin again, what the decoder holds is handed on, the
        # media part is told, and after 10 s of pictures the next attempt comes soon again
        for url, seconds in itertools.product(("rtsp://192.0.2.10/s", "http://192.0.2.10/s"), (9, 11)):
            decoded, media = [], mock.Mock()

            def connection(runner):
                runner.media = media
                start = time.monotonic_ns()
                yield from self.packets(51, lambda i: start + i * seconds * 1_000_000_000 // 50)
                if runner.counters.connects == 3:
                    runner.stop_event.set()
                raise TimeoutError("no picture for 10 s")

            with self.subTest(url=url, seconds=seconds), mock.patch.object(channel, "log"), \
                    mock.patch.object(channel.PtsGridSampler, "reset") as grid, \
                    mock.patch.object(channel.PacketRing, "clear") as ring, mock.patch.object(channel.Backoff, "reset") as backoff, \
                    mock.patch.object(channel.StreamParams, "from_stream", return_value=None):
                c = self.run_channel(url, connection, lambda packet: decoded.append(packet) or [PICTURE])
                self.assertEqual((c.connects, c.reconnects, c.read_errors, c.crashes), (3, 2, 3, 0))
                self.assertEqual((grid.call_count, ring.call_count, media.end_stream.call_count), (3, 3, 3))
                self.assertEqual(decoded.count(None), 2)  # not when the program is to end
                self.assertEqual(backoff.call_count > 0, seconds > 10)

    def test_the_picture_size_comes_with_a_picture(self):
        # Joined between two keyframes: the size is 0 x 0 until one is decoded. A GOP that is known by then stays known
        probe, count = SimpleNamespace(width=0, as_dict=lambda: {"width": probe.width}), itertools.count(1)

        def connection(runner):
            yield from self.packets(80)
            runner.stop_event.set()

        c = self.run_channel("http://192.0.2.10/s", connection, lambda packet: [PICTURE] if next(count) > 60 else [],
                             probe=probe, update_probe=lambda: setattr(probe, "width", 640))
        self.assertEqual(c.probe, {"width": 640, "gop_frames": 50, "gop_s": 2.0})

    def test_a_rate_that_nobody_measured(self):
        # FFmpeg's guess for a stream that was opened without a picture is the unit of its times: 90,000 pictures a second
        codec = SimpleNamespace(name="h264", width=0, height=0, has_b_frames=0, profile=None, pix_fmt=None)
        container = SimpleNamespace(bit_rate=0, streams=SimpleNamespace(audio=[]))
        for rate, fps in ((Fraction(90_000), None), (Fraction(1000), None), (Fraction(25), 25.0), (Fraction(240), 240.0),
                          (None, None)):
            stream = SimpleNamespace(codec_context=codec, average_rate=None, guessed_rate=rate, bit_rate=0, time_base=Fraction(1, 90_000))
            self.assertEqual(source.probe_stream(container, stream).fps, fps)


class SamplerTests(unittest.TestCase):
    """The 5 samples a second of a camera whose pictures have no times but those of their arrival."""

    def samples(self, fps: float, offset_s: float, arrival_times: bool = True, seconds: int = 60) -> tuple[int, PtsGridSampler]:
        rng, sampler = random.Random(7), PtsGridSampler()
        sampler.arrival_times = arrival_times
        sampler.offer(0.0)  # the first picture sets the grid; the others come this much off it
        return sum(sampler.offer(offset_s + i / fps + rng.uniform(0, 0.03)) for i in range(int(seconds * fps))), sampler

    def test_five_pictures_a_second_all_count(self):
        lost = 0
        for offset_ms in range(200, 400, 10):
            n, sampler = self.samples(5, offset_ms / 1000)
            self.assertEqual(n, 300, offset_ms)
            self.assertLessEqual(sampler.stats.skipped_grid_points, 1, offset_ms)  # the longer first interval
            lost = max(lost, 300 - self.samples(5, offset_ms / 1000, arrival_times=False)[0])
        self.assertGreater(lost, 40)  # what the fixed grid makes of the worst of them

    def test_other_rates(self):
        for fps, wanted in ((1, 60), (2, 120), (3, 180), (4, 240), (4.5, 270), (5.4, 324)):  # up to 5.5 a second: every one
            n, sampler = self.samples(fps, 0.3)
            self.assertEqual(n, wanted, fps)
            self.assertAlmostEqual(sampler.stats.skipped_grid_points, max(0, 300 - wanted), delta=4, msg=fps)
        for fps in (6, 8, 10, 15, 25, 30):  # more: 5 a second, as with a file
            for offset_s in (0.2, 0.27, 0.3, 0.35):
                self.assertAlmostEqual(self.samples(fps, offset_s)[0], 300, delta=5, msg=(fps, offset_s))
        # A little more than 5 a second for ten minutes is no stock for a time in which half of them are missing
        sampler = PtsGridSampler()
        sampler.arrival_times = True
        for i in range(3240 + 150):
            sampler.offer(i / 5.4 if i < 3240 else 600 + (i - 3240) / 2.5)
        self.assertAlmostEqual(sampler.stats.skipped_grid_points, 150, delta=4)


class FilePathTests(unittest.TestCase):
    """A file is read as before: no arrival times, no holding back, no memory of keyframes."""

    def test_a_file_is_not_read_like_a_camera(self):
        stop = threading.Event()
        segment = open_segment(str(CLIP), 0)
        self.addCleanup(segment.close)
        self.assertEqual((segment.camera, segment.untimed, segment.playlist), (False, False, False))
        with mock.patch.object(source, "_iter_camera", side_effect=AssertionError("read like a camera")):
            items = []
            for item in iter_packets(segment, Virtual(), stop, "asap"):
                items.append(item.packet.dts)
                if len(items) == 60:
                    stop.set()
        self.assertEqual(items, sorted(items))
        self.assertEqual(len(items), 60)


if __name__ == "__main__":
    unittest.main()
