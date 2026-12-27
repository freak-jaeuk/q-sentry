"""HTTP cameras (tools/http_sim_camera.py): whatever ends the stream, the camera is connected again.

The first five classes run channel runners alone, several cameras side by side.

* ``ReconnectTests``: a camera that is switched off, closes the connection, falls silent, or goes on
  with its sound alone.
* ``StreamTests``: few pictures a second, a start between two keyframes, other stream numbers, B-frames
  without timestamps.
* ``AgeTests``: how old the pictures count.
* ``PlaylistTests``: an HLS camera whose server goes on answering when the camera has stopped, and one
  whose server takes long to answer.
* ``FileTests``: with ``loop`` or in video-clock mode an address is read like a file, to its end.
* ``PipelineTests`` run the whole product: detection, alarm media, an outage, the password.
* ``WorkerTests``: the same cameras in an ingest worker that is killed.

An HTTP camera used to be read like a file: its channel ended with the first interruption.
"""

from __future__ import annotations

import http.server
import io
import itertools
import json
import logging
import os
import signal
import statistics
import tempfile
import threading
import time
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from tests.integration.helpers import CLIPS, channel, results_text, run_pipeline, wait_until
from tests.integration.test_multiprocess import MultiProcessCase
from tests.unit.test_media_helpers import read_clip
from http_sim_camera import HttpCamera
from qsentry.app import Pipeline
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.config import ChannelConfig, RtspConfig, parse_config
from qsentry.common.masking import MaskingFilter
from qsentry.ingest.channel import ChannelRunner
from qsentry.ingest.resize import Resizer
from qsentry.ingest.source import ARRIVAL_TIME_BASE, open_segment
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport

CLIP = CLIPS / "people_720p25_ippp.mp4"  # 8 s, 25 fps, a keyframe every 2 s
FORMS = ("mjpeg", "ts", "flv", "mp4", "h264", "hls")
PASSWORD = "Cam-Pa55-4d1b"


class Watched:
    """A channel runner and what its consumer sees: (time, status, age in ms, media time) of every sample."""

    def __init__(self, url: str, *, timeout_s: float = 2.0, clock=None, **channel) -> None:
        self.clock = clock or LiveClock()
        self.counters = ChannelCounters("cam")
        self.transport = InProcTransport((64, 64, 3), 64)
        self.runner = ChannelRunner(
            ChannelConfig(id="cam", url=url, **channel), 0, transport=self.transport, resizer=Resizer(64, 64),
            clock=self.clock, counters=self.counters, overload_step_down=False,
            rtsp=RtspConfig(timeout_s=timeout_s, backoff_initial_s=0.3, backoff_max_s=1.0))
        self.samples: list[tuple[float, str, float, float]] = []
        self._stop = threading.Event()
        self._consumer = threading.Thread(target=self._consume, daemon=True)

    def start(self) -> "Watched":
        self._consumer.start()
        self.runner.start()
        return self

    def _consume(self) -> None:
        while not self._stop.is_set():
            item = self.transport.receive(0.05)
            if item is None:
                continue
            m = item.meta
            self.samples.append((time.monotonic(), self.counters.status, (m.t_sampled_ns - m.t_recv_ns) / 1e6, m.pts_s))
            if item.slot is not None:
                self.transport.release(item.slot)

    def since(self, t: float) -> list[tuple[float, str, float, float]]:
        return [s for s in self.samples if s[0] >= t]

    def close(self) -> None:
        self.runner.stop_event.set()
        self.runner.join(15)
        self._stop.set()
        self._consumer.join(5)
        if self.runner.is_alive():
            raise AssertionError(f"the channel of {self.runner.cfg.safe_url} did not stop")


class CameraCase(unittest.TestCase):
    def camera(self, form: str, **kw) -> HttpCamera:
        cam = HttpCamera(str(CLIP), form, **kw).start()
        self.addCleanup(cam.stop)
        self.addCleanup(cam.release)
        return cam

    def watch(self, url: str, **kw) -> Watched:
        w = Watched(url, **kw).start()
        self.addCleanup(w.close)
        return w

    def every(self, watched: dict, pred, timeout: float, what: str) -> None:
        """Wait until ``pred`` holds for every channel; name the ones for which it does not."""
        wait_until(lambda: all(pred(w) for w in watched.values()), timeout)
        left = {name: (w.counters.status, w.counters.samples, w.counters.last_error)
                for name, w in watched.items() if not pred(w)}
        self.assertEqual(left, {}, what)


class ReconnectTests(CameraCase):
    def test_a_camera_that_was_off(self):
        cams = {form: self.camera(form) for form in FORMS}
        seen = {form: self.watch(cam.url()) for form, cam in cams.items()}
        self.every(seen, lambda w: w.counters.samples >= 5, 30, "no pictures")
        for cam in cams.values():
            cam.stop()
        self.every(seen, lambda w: w.counters.status == "reconnecting" and w.counters.connect_failures >= 1, 20,
                   "the outage was not noticed")
        for cam in cams.values():
            cam.start()
        t_on = time.monotonic()
        self.every(seen, lambda w: w.counters.status == "streaming" and len(w.since(t_on)) >= 10, 30, "not connected again")
        for form, w in seen.items():
            c = w.counters
            self.assertTrue(w.runner.is_alive() and not w.runner.finished.is_set(), form)
            self.assertGreaterEqual(c.reconnects, 1, form)
            self.assertEqual((c.crashes, c.decode_errors), (0, 0), form)
        times = [s[3] for s in seen["hls"].samples]  # its playlist began with segments that had been read before
        self.assertEqual(times, sorted(set(times)))

    def test_a_connection_that_is_closed(self):
        # Two servers that end every connection after 2.5 s, and one whose connections are cut twice
        cams = {form: self.camera(form, **kw) for form, kw in (
            ("ts", {"end_after_s": 2.5}), ("mp4", {"end_after_s": 2.5, "chunked": True}), ("mjpeg", {}))}
        seen = {form: self.watch(cam.url()) for form, cam in cams.items()}
        self.every(seen, lambda w: w.counters.samples >= 5, 20, "no pictures")
        cams["mjpeg"].drop_clients()
        self.every(seen, lambda w: w.counters.connects >= 2, 20, "not connected again")
        cams["mjpeg"].drop_clients()
        t = time.monotonic()
        self.every(seen, lambda w: w.counters.connects >= 3 and len(w.since(t)) >= 5, 20, "not connected again")
        self.assertEqual({form: w.counters.crashes for form, w in seen.items()}, dict.fromkeys(cams, 0))

    def test_a_camera_that_falls_silent(self):
        # The connection stays open and nothing comes: before, the channel waited for ever
        cams = {form: self.camera(form) for form in ("mjpeg", "ts", "mp4", "flv", "hls")}
        seen = {form: self.watch(cam.url(), timeout_s=1.0) for form, cam in cams.items()}
        self.every(seen, lambda w: w.counters.samples >= 5, 20, "no pictures")
        for cam in cams.values():
            cam.hold()
        self.every(seen, lambda w: w.counters.status == "reconnecting", 15, "the silence was not noticed")
        for cam in cams.values():
            cam.release()
        t = time.monotonic()
        self.every(seen, lambda w: w.counters.status == "streaming" and len(w.since(t)) >= 5, 20, "not connected again")

    def test_sound_without_pictures(self):
        # The limit of a read starts anew with every packet of sound: the channel waited for ever for a picture
        cams = {form: self.camera(form, sound=True) for form in ("ts", "flv", "mp4", "hls")}
        seen = {form: self.watch(cam.url(), timeout_s=1.0) for form, cam in cams.items()}
        self.every(seen, lambda w: w.counters.samples >= 5, 20, "no pictures")
        self.assertEqual({form: w.counters.probe["has_audio"] for form, w in seen.items()}, dict.fromkeys(cams, True))
        for cam in cams.values():
            cam.pictures_stop()
        self.every(seen, lambda w: w.counters.read_errors >= 1, 15, "it was not noticed")
        t = time.monotonic()  # the encoder of a new connection sends pictures again; HLS has one encoder for all
        self.every({form: w for form, w in seen.items() if form != "hls"},
                   lambda w: w.counters.status == "streaming" and len(w.since(t)) >= 5, 20, "not connected again")
        self.assertEqual({form: w.counters.crashes for form, w in seen.items()}, dict.fromkeys(cams, 0))
        for form in ("flv", "hls"):
            self.assertIn("no picture for 2 s", seen[form].counters.last_error)
        self.assertEqual(seen["hls"].counters.status, "reconnecting")
        # New connections without a picture, too, are no stream: the state would look normal for most of the time
        for cam in cams.values():
            cam.pictures_stop(for_good=True)
        self.every(seen, lambda w: w.counters.status == "reconnecting", 15, "it was not noticed")
        tries = {form: w.counters.connects + w.counters.connect_failures for form, w in seen.items()}
        states, t = set(), time.monotonic()
        while time.monotonic() < t + 7:
            states.update((form, w.counters.status) for form, w in seen.items())
            time.sleep(0.01)
        self.assertEqual(states, {(form, "reconnecting") for form in cams})
        for form, w in seen.items():
            self.assertGreaterEqual(w.counters.connects + w.counters.connect_failures, tries[form] + 2, form)

    def test_a_stop_does_not_wait_for_a_silent_camera(self):
        for form in ("ts", "hls"):
            with self.subTest(form=form):
                cam = self.camera(form)
                w = self.watch(cam.url(), timeout_s=3.0)
                self.assertTrue(wait_until(lambda: w.counters.samples >= 3, 20))
                cam.hold()
                packets = -1
                while packets != w.counters.packets:  # until what was under way has been read, and the channel waits
                    packets = w.counters.packets
                    time.sleep(0.5)
                t = time.monotonic()
                w.close()
                self.assertFalse(w.runner.is_alive())
                self.assertLess(time.monotonic() - t, 8.0)  # the read limit is the longest wait
                self.assertEqual(w.counters.status, "stopped")
                self.assertEqual([x.name for x in threading.enumerate() if x.name.startswith("ingest-")], [])

    def test_a_refused_login_is_tried_again(self):
        cam = self.camera("mjpeg", user="operator", password=PASSWORD)
        wrong = self.watch(cam.url().replace(PASSWORD, "Wrong-Pa55-31"))
        right = self.watch(cam.url())
        self.assertTrue(wait_until(lambda: wrong.counters.connect_failures >= 3 and right.counters.samples >= 5, 20))
        self.assertEqual((wrong.counters.status, wrong.counters.samples), ("reconnecting", 0))
        self.assertIn("open failed for http://***@127.0.0.1", wrong.counters.last_error)
        self.assertNotIn("Pa55", wrong.counters.last_error)
        cam.status = 503  # a camera that starts up
        cam.drop_clients()
        self.assertTrue(wait_until(lambda: right.counters.connect_failures >= 2, 15))
        cam.status = 200
        t = time.monotonic()
        self.assertTrue(wait_until(lambda: len(right.since(t)) >= 5, 15))


def slow_clip(path: Path, fps: int, states: int | None = None) -> str:
    """8 s of H.264 without B-frames, ``fps`` pictures a second, a keyframe every 2 s (test data only).

    ``states``: the rate that the stream itself names. Many cameras send fewer pictures while nothing moves."""
    slower = (states or fps) // fps
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps * slower)
        stream.width, stream.height, stream.pix_fmt = 320, 240, "yuv420p"
        stream.options = {"g": str(2 * fps), "bf": "0", "preset": "ultrafast"}
        for i in range(8 * fps):
            picture = np.full((240, 320, 3), 30, np.uint8)
            picture[80:160, i * 11 % 260:][:, :60] = 220
            packets = stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24"))
            for p in packets + (stream.encode(None) if i == 8 * fps - 1 else []):
                p.pts, p.dts, p.duration = p.pts * slower, p.dts * slower, p.duration * slower
                out.mux(p)
    return str(path)


class StreamTests(CameraCase):
    """Streams that a camera may send and that need care when they are opened."""

    def test_few_pictures_a_second(self):
        # FFmpeg looks at a stream for some seconds before it opens. Cut off in this by a limit, the connection counted
        # as open and broke after its first pictures, every time. The seconds are those of the stated rate, and it waited
        # for 20 pictures to see whether that is right.
        with tempfile.TemporaryDirectory() as d:
            clips = {fps: slow_clip(Path(d) / f"{fps}.mp4", fps) for fps in (1, 2, 4)}
            quiet = slow_clip(Path(d) / "quiet.mp4", 2, 24)
            seen = {}
            for form, fps, timeout_s in (("flv", 4, 2.0), ("flv", 2, 5.0), ("flv", 1, 5.0), ("ts", 4, 2.0), ("ts", 1, 5.0),
                                         ("mp4", 2, 2.0), ("mp4", 1, 5.0)):
                cam = HttpCamera(clips[fps], form).start()
                self.addCleanup(cam.stop)
                seen[f"{form}, {fps} fps"] = self.watch(cam.url(), timeout_s=timeout_s)
            for form in ("ts", "flv", "h264", "hls"):
                cam = HttpCamera(quiet, form).start()
                self.addCleanup(cam.stop)
                seen[f"{form}, 2 fps instead of 24"] = self.watch(cam.url(), timeout_s=1.8)  # (a limit between two pictures)
            for fps in (1, 4):
                seen[f"mjpeg, {fps} fps"] = self.watch(self.camera("mjpeg", fps=fps).url(), timeout_s=5.0)
            self.every(seen, lambda w: w.samples and time.monotonic() - w.samples[0][0] > 12, 40, "no pictures")
        for name, w in seen.items():
            with self.subTest(camera=name):
                c, fps = w.counters, int(name.split()[1])
                self.assertEqual((c.connects, c.read_errors, c.connect_failures, c.status), (1, 0, 0, "streaming"))
                self.assertGreaterEqual(c.samples, 12 * fps - 2)  # every picture is a sample
                self.assertEqual(c.probe["width"], 640 if name.startswith("mjpeg") else 320)

    def test_mjpeg_opens_with_its_first_picture(self):
        # Told to see how many pictures come in a second, FFmpeg waits for five of them, and they are handed on at once
        segment = open_segment(self.camera("mjpeg", fps=2).url(), 0, 5.0, camera=True)
        self.addCleanup(segment.close)
        came = [time.monotonic() for _ in itertools.islice(segment.packets(), 4)]
        self.assertGreater(max(b - a for a, b in itertools.pairwise(came)), 0.2)

    def test_a_start_between_two_keyframes(self):
        # The next keyframe comes after FFmpeg has stopped looking: it opens the stream with the size 0 x 0
        w = self.watch(self.camera("ts", join_s=0.3).url(), timeout_s=1.0)
        self.assertTrue(wait_until(lambda: w.counters.samples >= 5, 20))
        c = w.counters
        self.assertGreater(c.pre_keyframe_packets, 25)
        self.assertEqual((c.connects, c.crashes, c.decode_errors), (1, 0, 0))
        self.assertEqual((c.probe["width"], c.probe["height"]), (1280, 720))

    def test_since_when_a_read_waited(self):
        # The lag rests on it: a wait for the camera is no backlog. PyAV and FFmpeg must look at the clock as they do now
        for form in ("ts", "flv"):
            with self.subTest(form=form):
                segment = open_segment(self.camera(form, piece_s=1.0).url(), 0, 5.0, camera=True)
                self.addCleanup(segment.close)
                reads, asked = [], time.monotonic_ns()
                for _ in segment.packets():
                    now = time.monotonic_ns()
                    since = segment.t_wait
                    if since is not None:
                        self.assertTrue(asked - 1000 <= since <= now, (asked, since, now))
                    reads.append((0.0 if since is None else (now - since) / 1e9, (now - asked) / 1e9))
                    waits = [w for w, _ in reads if w > 0.5]
                    if len(waits) == 3 or len(reads) == 250:
                        break
                    asked = time.monotonic_ns()
                self.assertAlmostEqual(statistics.median(waits), 1.0, delta=0.2)  # one before each piece
                self.assertEqual(len(waits), 3)
                self.assertGreater(sum(w < 0.015 for w, _ in reads), 50)  # most pictures were there already
                self.assertIn(0.0, [w for w, _ in reads])  # some even in the buffer of FFmpeg
                self.assertLess(max(took - w for w, took in reads), 0.3)

    def test_another_encoder_behind_the_same_address(self):
        # Its pictures come under other stream numbers, and the channel goes on with them. FFmpeg does not find those of
        # another program: PyAV dropped them without a word, and the channel waited for ever
        numbers = {"mpegts_start_pid": "512", "tables_version": "1"}
        program = {**numbers, "mpegts_service_id": "2", "mpegts_pmt_start_pid": "4200"}
        cams = {f"{form}, other {what}": self.camera(form) for form in ("ts", "hls") for what in ("numbers", "program")}
        seen = {name: self.watch(cam.url(), timeout_s=1.5) for name, cam in cams.items()}
        self.every(seen, lambda w: w.counters.samples >= 10, 20, "no pictures")
        for name, cam in cams.items():
            cam.restart_encoder(**(program if name.endswith("program") else numbers))
        t = time.monotonic() + 8  # by then all come from the new encoder
        self.every(seen, lambda w: len(w.since(t)) >= 10, 40, "it did not go on")
        for name, w in seen.items():
            with self.subTest(camera=name):
                c, other = w.counters, int(name.endswith("program"))
                self.assertEqual((c.connects, c.read_errors, c.crashes, c.decode_errors), (1 + other, other, 0, 0))
                self.assertIn("no picture for 3 s" if other else "None", str(c.last_error))
                times = [s[0] for s in w.samples]
                self.assertLess(max(b - a for a, b in zip(times, times[1:])), 9.0 if other else 1.5)

    def test_b_frames_without_timestamps_are_refused(self):
        # Only the arrival times are known, and those of B-frames are not in the order in which they are shown
        clip = str(CLIPS / "people_720p25_ibbp.mp4")
        cams = {form: HttpCamera(clip, form).start() for form in ("h264", "ts")}
        for cam in cams.values():
            self.addCleanup(cam.stop)
        seen = {form: self.watch(cam.url()) for form, cam in cams.items()}
        self.every({"h264": seen["h264"]}, lambda w: w.counters.read_errors >= 2, 20, "not refused")
        c = seen["h264"].counters
        self.assertIn("B-frames", c.last_error)
        self.assertIn("MPEG-TS", c.last_error)
        self.assertEqual((c.crashes, c.decode_errors), (0, 0))
        self.assertLessEqual(c.samples, c.connects)  # the first picture of each connection
        self.every({"ts": seen["ts"]}, lambda w: w.counters.samples >= 20, 20, "no pictures")
        self.assertEqual((seen["ts"].counters.connects, seen["ts"].counters.read_errors), (1, 0))


class AgeTests(CameraCase):
    """The ages decide whether a sample is still analysed (frame_age_limit_ms, 300 ms)."""

    def test_the_pictures_of_a_running_camera_are_fresh(self):
        # MJPEG has no timestamps, and FFmpeg numbers its pictures for 25 per second whatever the camera sends:
        # paced like a file, those of a 5 fps camera were ever later. Pieces and older pictures at the start
        # are how a camera delivers, no backlog.
        cams = {"mjpeg 5 fps": self.camera("mjpeg", fps=5), "mjpeg 25 fps": self.camera("mjpeg", fps=25),
                "ts": self.camera("ts"), "ts, starts 3 s back": self.camera("ts", lead_s=3.0),
                "mp4 in pieces of 2 s": self.camera("mp4", piece_s=2.0), "hls": self.camera("hls")}
        seen = {name: self.watch(cam.url(), timeout_s=5.0) for name, cam in cams.items()}
        self.every(seen, lambda w: len(w.samples) >= 45, 40, "no pictures")
        for name, w in seen.items():
            with self.subTest(camera=name):
                old = [round(s[2]) for s in w.samples if s[2] > 300]
                self.assertLess(len(old), 0.1 * len(w.samples), old)  # a loaded host may delay a few
                times, media = [s[0] for s in w.samples], [s[3] for s in w.samples]
                self.assertLess(sorted(b - a for a, b in zip(times, times[1:]))[-3], 1.2)  # no pause as long as a piece
                self.assertAlmostEqual(statistics.median(b - a for a, b in zip(media, media[1:])), 0.2, delta=0.03)  # 5 a second
                self.assertEqual(w.counters.reconnects, 0)
                self.assertEqual(w.runner.sampler.arrival_times, name.startswith("mjpeg"))
                # Without timestamps, a picture that a loaded host sends late leaves a grid point without one
                self.assertLessEqual(w.counters.skipped_grid_points, 2 if name.startswith("mjpeg") else 0)

    def test_a_pause_of_the_network(self):
        # Two cameras: one sends all that it made meanwhile at once, the other one throws it away. In both cases what
        # comes has just been received. The first one's pictures are all analysed, spread out until it has caught up
        cams = {"sends": self.camera("ts"), "throws away": self.camera("ts")}
        seen = {name: self.watch(cam.url(), timeout_s=6.0) for name, cam in cams.items()}
        self.every(seen, lambda w: len(w.samples) >= 10, 30, "no pictures")
        for cam in cams.values():
            cam.hold()
        time.sleep(3.0)
        t = time.monotonic()
        for name, cam in cams.items():
            cam.release(lost=name == "throws away")
        self.every(seen, lambda w: len(w.since(t + 6)) >= 5, 30, "no pictures")
        for name, w in seen.items():
            with self.subTest(camera=name):
                late = [round(s[2]) for s in w.since(t) if s[2] > 300]
                self.assertLess(len(late), 0.1 * len(w.since(t)), late)  # a loaded host may delay a few
                media = [s[3] for s in w.samples]
                self.assertAlmostEqual(max(b - a for a, b in zip(media, media[1:])), 0.2 if name == "sends" else 3.2, delta=0.3)
                a, *_, b = [s for s in w.since(t + 0.5) if s[0] < t + 6]
                self.assertAlmostEqual((b[3] - a[3]) / (b[0] - a[0]), 1.25 if name == "sends" else 1.0, delta=0.12)
                self.assertEqual(w.counters.reconnects, 0)


class PlaylistTests(CameraCase):
    def test_a_server_that_answers_slowly(self):
        # A segment of 2 s is handed on within 1.6 s. If the next one were asked for only then, each would come 0.8 s
        # later than the one before, and the list names three
        w = self.watch(self.camera("hls", answer_s=1.2, listed=3).url(), timeout_s=5.0)
        self.assertTrue(wait_until(lambda: len(w.samples) >= 100, 60), len(w.samples))
        c, samples = w.counters, list(w.samples)
        self.assertEqual((c.connects, c.read_errors, c.decode_errors, c.crashes), (1, 0, 0, 0))
        self.assertLess(max(b[3] - a[3] for a, b in zip(samples, samples[1:])), 0.25)  # none is missing
        late = [t - pts_s for t, _, _, pts_s in samples]
        self.assertLess(max(late[-30:]), late[0] - 1.0)  # it has caught up with the server
        self.assertLess(statistics.median(age_ms for _, _, age_ms, _ in samples), 50)

    def test_a_camera_that_stops_behind_its_server(self):
        # The server goes on answering, with the last pictures: they are not taken for new ones
        cams = {"no longer grows": self.camera("hls"), "cut between keyframes": self.camera("hls", cut_s=0.5),
                "ends": self.camera("hls"),
                "of everything ends": self.camera("hls", event=True, history_s=60.0)}
        seen = {name: self.watch(cam.url(), timeout_s=1.5) for name, cam in cams.items()}
        self.every(seen, lambda w: w.counters.samples >= 10, 20, "no pictures")
        self.assertGreater(min(s[3] for s in seen["of everything ends"].samples), 50)  # started near its end
        for name, cam in cams.items():
            (cam.end if name.endswith("ends") else cam.freeze)()
        t_shown = time.monotonic() + 8  # by then, all that was made has been read
        seen["started afterwards"] = self.watch(cams["of everything ends"].url(), timeout_s=1.5)
        self.every(seen, lambda w: w.counters.connects + w.counters.connect_failures >= 3
                   and time.monotonic() > t_shown + 2, 40, "not connected again")
        self.assertEqual({name: len(w.since(t_shown)) for name, w in seen.items()}, dict.fromkeys(seen, 0))
        self.assertEqual({name: w.counters.status for name, w in seen.items()}, dict.fromkeys(seen, "reconnecting"))
        self.assertEqual(seen["started afterwards"].counters.samples, 0)
        for name in ("ends", "started afterwards"):
            self.assertIn("the HLS playlist has ended", seen[name].counters.last_error)
        # The ones whose list has ended come back at the worst moment: FFmpeg has just read the old list, which it would
        # play from its start, and the look at its text finds the new one
        last = {name: max(s[3] for s in w.samples or seen["of everything ends"].samples) for name, w in seen.items()}
        for name, cam in cams.items():
            cam.resume(after_next_answer=name.endswith("ends"))
        t = time.monotonic()
        self.every(seen, lambda w: w.counters.status == "streaming" and len(w.since(t)) >= 10, 30, "no recovery")
        for name, w in seen.items():
            self.assertGreater(min(s[3] for s in w.since(t)), last[name], f"{name}: pictures of before")
            shown = [round(s[3], 2) for s in w.samples]
            self.assertEqual(len(shown), len(set(shown)), f"{name}: pictures repeated")


class FileTests(CameraCase):
    def setUp(self) -> None:
        data = CLIP.read_bytes()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                first = int((self.headers.get("Range") or "bytes=0-")[6:].split("-")[0])
                self.send_response(206 if "Range" in self.headers else 200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {first}-{len(data) - 1}/{len(data)}")
                self.send_header("Content-Length", str(len(data) - first))
                self.end_headers()
                try:
                    self.wfile.write(data[first:])
                except OSError:
                    pass  # FFmpeg asks for another part

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.shut)
        self.url = f"http://127.0.0.1:{self.server.server_port}/clip.mp4"

    def shut(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_a_recording_on_a_web_server(self):
        video = self.watch(self.url, clock=VideoClock(), pacing="asap")
        loop = self.watch(self.url, loop=True)
        camera = self.watch(self.url)
        self.assertTrue(wait_until(video.runner.finished.is_set, 20))
        self.assertEqual((video.counters.status, video.counters.samples, video.counters.connects), ("finished", 40, 1))
        # Live, without 'loop', it counts as a camera: after its end it is connected, and so read, again
        self.assertTrue(wait_until(lambda: camera.counters.connects >= 2 and camera.counters.samples > 45, 30))
        self.assertFalse(camera.runner.finished.is_set())
        # 'loop' goes on without a new timeline, and a server that is gone ends it
        self.assertTrue(wait_until(lambda: loop.counters.samples > 45, 30))
        self.assertGreater(loop.samples[-1][3], 8.0)
        self.shut()
        self.assertTrue(wait_until(loop.runner.finished.is_set, 20))
        self.assertEqual(loop.counters.status, "failed")
        self.assertFalse(camera.runner.finished.is_set())

    def test_a_file_whose_times_go_back(self):  # that refuses only a camera without timestamps
        with tempfile.TemporaryDirectory() as d:
            twice = Path(d) / "twice.ts"
            with av.open(str(CLIP)) as src, av.open(str(twice), "w", format="mpegts") as out:
                stream = out.add_stream_from_template(src.streams.video[0])
                for packet in src.demux(video=0):
                    if packet.size:
                        packet.stream = stream
                        out.mux(packet)
            twice.write_bytes(twice.read_bytes() * 2)
            w = self.watch(str(twice), clock=VideoClock(), pacing="asap")
            self.assertTrue(wait_until(w.runner.finished.is_set, 20))
        c = w.counters
        self.assertEqual((c.status, c.samples, c.read_errors, c.discontinuities), ("finished", 80, 0, 1))


# Bottom right of the people clip: a person stands there from the first frame.
ZONES = [{"id": "front", "polygon": [[0.55, 0.8], [0.95, 0.8], [0.95, 1.0], [0.55, 1.0]]}]
RULES = [{"id": "intr-front", "type": "intrusion", "zone": "front"}]
TIMES = {"timeout_s": 2, "backoff_initial_s": 0.3, "backoff_max_s": 1}


def records(out: Path, kind: str) -> list[dict]:
    rows = []
    for f in sorted(out.glob("events*.jsonl")):
        rows += [json.loads(x) for x in f.read_text().splitlines() if f'"kind":"{kind}"' in x]
    return rows


class PipelineTests(CameraCase):
    def setUp(self) -> None:
        self.log = io.StringIO()
        handler = logging.StreamHandler(self.log)
        handler.addFilter(MaskingFilter())
        root = logging.getLogger()
        level = root.level
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        self.addCleanup(lambda: (root.removeHandler(handler), root.setLevel(level)))

    def test_alarms_with_media_and_an_outage(self):
        forms = ("mjpeg", "ts")
        cams = {form: self.camera(form, user="operator", password=PASSWORD) for form in forms}

        def scenario(p: Pipeline) -> None:
            def clips() -> set[str]:
                p.event_log.flush()
                return {m["ch"] for m in records(out, "media") if m["media"] == "clip" and m["state"] != "generating"}

            self.assertTrue(wait_until(lambda: clips() == set(forms), 60), "no final clip")
            params = [r.stream_params.get(r.stream_params.version) for r in p.runners]
            self.assertEqual((params[0].time_base, params[0].frame_rate), (ARRIVAL_TIME_BASE, None))  # MJPEG
            self.assertEqual((params[1].time_base, params[1].frame_rate), (Fraction(1, 90_000), 25))  # its own
            for cam in cams.values():
                cam.stop()
            self.assertTrue(wait_until(lambda: all(c.status == "reconnecting" for c in p.counters), 15))
            t = time.monotonic()
            p.wait(1.5)  # before the change both channels had ended by now, and this came back at once
            self.assertGreaterEqual(time.monotonic() - t, 1.4)

            def results() -> list[int]:
                return [c.in_deadline + c.late for c in p.counters]  # a loaded host may need longer than the deadline

            before = results()
            for cam in cams.values():
                cam.start()
            self.assertTrue(wait_until(lambda: all(n >= b + 5 for n, b in zip(results(), before)), 30), "no recovery")

        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            raw = {"pipeline": {"mode": "live"}, "rtsp": TIMES, "media": {"min_free_mb": 0},
                   "events": {"clip_pre_s": 3.0, "clip_post_s": 2.0},
                   "channels": [{"id": form, "url": cam.url(), "zones": ZONES, "rules": RULES} for form, cam in cams.items()]}
            status, rows = run_pipeline(raw, out, duration=0, during=scenario)
            texts = [results_text(out), self.log.getvalue(), json.dumps(status)] + [
                f.read_text() for f in out.iterdir() if f.suffix in (".json", ".jsonl", ".prom")]
            for form, size, codec in (("mjpeg", (640, 360), "mjpeg"), ("ts", (1280, 720), "h264")):
                with self.subTest(form=form):
                    c = channel(status, form)
                    self.assertGreaterEqual(c["reconnects"], 1)
                    self.assertEqual((c["status"], c["crashes"]), ("stopped", 0))
                    self.assertGreater(sum(any(x[0] == "person" for x in r["dets"]) for r in rows if r["ch"] == form), 10)
                    media = {m["media"]: m for m in records(out, "media") if m["ch"] == form and m["path"]
                             and m["state"] in ("complete", "truncated")}
                    self.assertEqual(sorted(media), ["clip", "snapshot"])
                    with av.open(str(out / "media" / media["snapshot"]["path"])) as picture:
                        frame = next(picture.decode(video=0))
                        self.assertEqual((frame.width, frame.height), size)
                    info = read_clip(out / "media" / media["clip"]["path"])
                    self.assertEqual((info["codec"], info["size"], info["corrupt_frames"]), (codec, size, 0))
                    shown = [float(pts * info["time_base"]) for pts, _ in info["frames"]]
                    # The arrival times give a clip its real speed: 10 pictures a second for MJPEG, not FFmpeg's 25
                    self.assertAlmostEqual((shown[-1] - shown[0]) / (len(shown) - 1), 0.1 if form == "mjpeg" else 0.04, delta=0.015)
        self.assertEqual([PASSWORD in t for t in texts], [False] * len(texts))


class WorkerTests(MultiProcessCase, CameraCase):
    def test_a_killed_worker_is_started_again(self):
        cams = [self.camera("ts"), self.camera("mjpeg")]
        raw = {"pipeline": {"mode": "live", "ingest_workers": 1}, "rtsp": TIMES,
               "output": {"dir": str(self.out), "status_interval_s": 0.5},
               "channels": [{"id": f"cam{i}", "url": cam.url()} for i, cam in enumerate(cams)]}
        p = Pipeline(parse_config(raw))
        p.start()
        try:
            self.register(p)

            def samples() -> list[int]:
                return [c["samples"] for c in p.status()["channels"]]

            self.assertTrue(wait_until(lambda: min(samples()) >= 5, 30))
            cams[0].stop()  # in the worker process, too, the camera is connected again
            self.assertTrue(wait_until(lambda: channel(p.status(), "cam0")["status"] == "reconnecting", 15))
            cams[0].start()
            self.assertTrue(wait_until(lambda: channel(p.status(), "cam0")["status"] == "streaming", 15))
            self.pids = p.workers.alive_pids()
            os.kill(self.pids[0], signal.SIGKILL)
            self.assertTrue(wait_until(lambda: p.workers.workers[0].restarts == 1 and p.workers.alive_pids(), 20))
            before = samples()
            self.assertTrue(wait_until(lambda: all(b > a + 5 for a, b in zip(before, samples())), 30), "no recovery")
            self.pids += p.workers.alive_pids()
        finally:
            p.stop()
        self.assertEqual({c["status"] for c in p.status()["channels"]}, {"stopped"})
        self.assert_clean()


if __name__ == "__main__":
    unittest.main()
