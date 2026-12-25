"""Media worker with a real ChannelRunner, a real file-size limit and a failing disk (MUST-06 AC1-AC3,
AC5; MUST-13 AC2).

``ChannelRunnerMediaTests`` wire the media worker to the runner through a ring subclass (ring push,
then ``tap``) and call ``end_stream`` themselves. ``RunnerMediaHookTests`` (P2R-68) pass the media
worker to ``ChannelRunner(media=...)`` and test the runner's own hooks (design 16장 채널 러너 연결): a
file that ends and an RTSP session that drops end the clip 'stream ended' through ``end_stream``,
without a packet of the next session, and every segment publishes its ``StreamParams`` (a camera
that comes back with other parameters gets version 1 and its packets carry it).
"""

import errno
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import av

from tests import ROOT
from tests.integration.helpers import CLIPS, SYNTH
from tests.unit.test_media_helpers import H264_2M, FakeChannel, read_clip, require_clip, ring_packets, wait_results
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.config import ChannelConfig, RtspConfig
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.ingest.channel import ChannelRunner
from qsentry.ingest.packet_ring import PacketRing
from qsentry.ingest.resize import Resizer
from qsentry.media import clip as clip_mod
from qsentry.media.config import MediaConfig
from qsentry.media.params import StreamParams, StreamParamsRegistry
from qsentry.media.worker import MediaWorker
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport
from rtsp_sim_camera import SimCamera, _Media

NIGHT = SYNTH / "h264_720p25_night_cbr2M.mp4"
PEOPLE = CLIPS / "people_720p25_ibbp.mp4"
PEOPLE_IPPP = CLIPS / "people_720p25_ippp.mp4"
PEOPLE_30 = CLIPS / "people_720p30_ippp.mp4"  # same size, another SPS: other stream parameters
BOX = (420.0, 150.0, 800.0, 700.0)


class TappingRing(PacketRing):
    """PacketRing that hands every pushed packet to the media worker (the integrator's wiring)."""

    def __init__(self, keep_s, media, idx):
        super().__init__(keep_s=keep_s)
        self.media = media
        self.idx = idx

    def push(self, packet):
        super().push(packet)
        self.media.tap(self.idx, packet, packet.params_version)


def run_channel(path: Path, out: Path, request_at_s: float, ring_seconds: float = 40.0) -> tuple[list, dict]:
    """Video-clock run of one file channel; at the sample of ``request_at_s`` a consumer thread (in
    place of the emit thread) asks for a snapshot and a clip. Returns (results, files)."""
    path = require_clip(path)  # a missing synthetic clip skips the test
    media = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False), out, live=False)
    registry = StreamParamsRegistry()
    with av.open(str(path)) as c:
        registry.publish(StreamParams.from_stream(c.streams.video[0]))
    transport = InProcTransport((64, 64, 3), 16)
    counters = ChannelCounters("cam0")
    runner = ChannelRunner(ChannelConfig(id="cam0", url=str(path), pacing="asap", ring_seconds=ring_seconds), 0,
                           transport=transport, resizer=Resizer(64, 64), clock=VideoClock(), counters=counters,
                           rtsp=RtspConfig())
    runner.ring = TappingRing(ring_seconds, media, 0)
    media.register_channel(0, "cam0", runner.ring, registry.get)
    media.start()
    stop = threading.Event()
    asked = []

    def consume():
        while not stop.is_set():
            item = transport.receive(0.05)
            if item is None:
                continue
            m = item.meta
            if not asked and m.pts_s >= request_at_s - 1e-9:
                asked.append(m.pts_s)
                for kind, rel in ((MediaKind.SNAPSHOT, "cam0/ev_snapshot.jpg"), (MediaKind.CLIP, "cam0/ev_clip.mp4")):
                    assert media.request(MediaRequest(f"ev:{kind.value}", kind, "cam0", 0, "ev", m.pts_s, m.pts, rel,
                                                      boxes=(BOX,), labels=("person",)))
            if item.slot is not None:
                transport.release(item.slot)

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    runner.start()
    runner.join(120)
    media.end_stream(0)  # the channel runner calls this when its file ends
    time.sleep(0.2)
    stop.set()
    consumer.join(5)
    media.close()
    results = media.poll_results()
    files = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob("*")
             if p.is_file() and not p.name.startswith(".")}
    return sorted(results, key=lambda r: (r.request_id, r.state.value)), files


class ChannelRunnerMediaTests(unittest.TestCase):
    def test_video_clock_run_is_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            a, files_a = run_channel(NIGHT, Path(d) / "a", 20.0)
            b, files_b = run_channel(NIGHT, Path(d) / "b", 20.0)
            self.assertEqual(a, b)
            self.assertEqual(files_a, files_b)
            by = {(r.request_id, r.state) for r in a}
            self.assertEqual(by, {("ev:snapshot", MediaState.COMPLETE), ("ev:clip", MediaState.GENERATING),
                                  ("ev:clip", MediaState.COMPLETE)})
            snap = next(r for r in a if r.request_id == "ev:snapshot")
            self.assertTrue(snap.detail["exact"])
            self.assertEqual(snap.start_t, 20.0)
            clip = next(r for r in a if r.request_id == "ev:clip" and r.state is MediaState.COMPLETE)
            self.assertEqual((clip.start_t, clip.end_t), (10.0, 40.0))
            # P2D-12: the 2 s GOP known at the clip start, nothing evicted
            self.assertEqual((clip.detail["shortfall_s"], clip.detail["gop_s"], clip.detail["preroll_within_gop"]),
                             (0.0, 2.0, True))
            info = read_clip(Path(d) / "a/cam0/ev_clip.mp4")
            self.assertEqual((len(info["frames"]), info["audio_streams"]), (750, 0))
            with av.open(io.BytesIO(files_a["cam0/ev_snapshot.jpg"])) as c:
                f = next(c.decode(video=0))
                self.assertEqual((f.width, f.height), (1280, 720))

    def test_people_clip_shorter_than_the_window_is_truncated(self):
        with tempfile.TemporaryDirectory() as d:
            results, files = run_channel(PEOPLE, Path(d), 4.0)
            clip = next(r for r in results if r.request_id == "ev:clip" and r.state is not MediaState.GENERATING)
            self.assertEqual(clip.state, MediaState.TRUNCATED)
            self.assertEqual(clip.detail["reason"], "stream ended")
            self.assertEqual(clip.start_t, 0.0)
            self.assertEqual(clip.detail["requested_start_t"], -6.0)
            self.assertEqual(clip.detail["shortfall_s"], 6.0)  # the stream starts at 0: 6 s of pre-roll never existed
            # P2D-12: nothing was evicted, so the shortfall is within the GOP (2 s, measured by the alarm at 4 s)
            self.assertEqual((clip.detail["gop_s"], clip.detail["preroll_within_gop"]), (2.0, True))
            self.assertAlmostEqual(clip.end_t, 8.0)
            self.assertEqual(len(read_clip(Path(d) / "cam0/ev_clip.mp4")["frames"]), 200)
            snap = next(r for r in results if r.request_id == "ev:snapshot")
            self.assertEqual((snap.state, snap.detail["exact"]), (MediaState.COMPLETE, True))


class TapLog(MediaWorker):
    """MediaWorker that records every packet the channel runner taps: (ring generation at the tap,
    i.e. the RTSP session, keyframe, pts_s, params version)."""

    ring = None

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.taps: list[tuple[int, bool, float | None, int]] = []

    def tap(self, channel_idx, packet, params_version):
        self.taps.append((self.ring.generation, packet.keyframe, packet.pts_s, params_version))
        super().tap(channel_idx, packet, params_version)


class WiredChannel:
    """A ChannelRunner that owns the media wiring (``media=``): the integrator's setup in app.py."""

    def __init__(self, url: str, out: Path, live: bool, media_ring_min_s: float = 12.0) -> None:
        self.media = TapLog(MediaConfig(min_free_mb=0.0, fsync=False), out, live=live)
        self.transport = InProcTransport((64, 64, 3), 16)
        cfg = ChannelConfig(id="cam0", url=url, pacing="asap", ring_seconds=4.0)
        self.runner = ChannelRunner(cfg, 0, transport=self.transport, resizer=Resizer(64, 64),
                                    clock=LiveClock() if live else VideoClock(), counters=ChannelCounters("cam0"),
                                    rtsp=RtspConfig(timeout_s=2, backoff_initial_s=0.5, backoff_max_s=1),
                                    media=self.media, media_ring_min_s=media_ring_min_s)
        self.media.ring = self.runner.ring
        self.media.register_channel(0, "cam0", self.runner.ring, self.runner.stream_params.get)
        self.results: list = []
        self.samples: list = []  # (ring generation, SampleMeta) of every sample received
        self._ask: list = []  # (predicate(meta), MediaRequest factory(meta))
        self._stop = threading.Event()
        self._consumer = threading.Thread(target=self._consume, daemon=True)

    def ask_when(self, predicate, make) -> None:
        self._ask.append((predicate, make))

    def _consume(self) -> None:  # the emit thread's part: take samples, ask for media
        while not self._stop.is_set():
            item = self.transport.receive(0.05)
            if item is None:
                continue
            m = item.meta
            self.samples.append((self.runner.ring.generation, m))
            for entry in list(self._ask):
                if entry[0](m):
                    self._ask.remove(entry)
                    assert self.media.request(entry[1](m))
            if item.slot is not None:
                self.transport.release(item.slot)

    def start(self) -> None:
        self.media.start()
        self._consumer.start()
        self.runner.start()

    def poll(self) -> list:
        self.results += self.media.poll_results()
        return self.results

    def wait(self, cond, timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            self.poll()
            if cond():
                return True
            time.sleep(0.02)
        return False

    def final(self, request_id: str):
        return next((r for r in self.poll() if r.request_id == request_id and r.state is not MediaState.GENERATING),
                    None)

    def stop(self) -> None:
        self.runner.stop_event.set()
        self.runner.join(15)
        self._stop.set()
        self._consumer.join(5)
        self.media.close()
        self.poll()


def clip_request(m, rid: str = "ev:clip", pre_s: float = 0.1, post_s: float = 20.0) -> MediaRequest:
    return MediaRequest(rid, MediaKind.CLIP, "cam0", 0, rid.split(":")[0], m.pts_s, m.pts, f"cam0/{rid.split(':')[0]}_clip.mp4",
                        pre_s=pre_s, post_s=post_s)


class RunnerMediaHookTests(unittest.TestCase):
    def test_file_end_ends_the_clip_through_the_runner(self):
        # Without the runner's end_stream call (mutant H1) the clip records on until the worker
        # closes and ends 'shutdown'.
        with tempfile.TemporaryDirectory() as d:
            ch = WiredChannel(str(PEOPLE), Path(d), live=False)
            ch.ask_when(lambda m: m.pts_s >= 4.0 - 1e-9, lambda m: clip_request(m, pre_s=10.0, post_s=20.0))
            ch.start()
            ch.runner.join(120)
            self.assertTrue(ch.wait(lambda: ch.final("ev:clip") is not None, 10.0), "no final clip result")
            ch.stop()
            clip = ch.final("ev:clip")
            self.assertEqual((clip.state, clip.detail.get("reason")), (MediaState.TRUNCATED, "stream ended"))
            self.assertEqual((clip.start_t, clip.detail["shortfall_s"]), (0.0, 6.0))
            # P2D-12: the 6 s were before the first keyframe of the stream, not evicted
            self.assertIs(clip.detail["preroll_within_gop"], True)
            self.assertEqual((ch.media.counters.preroll_shortfalls, ch.media.counters.preroll_shortfalls_stream_start),
                             (0, 1))
            self.assertAlmostEqual(clip.end_t, 8.0)
            self.assertEqual(len(read_clip(Path(d) / "cam0/ev_clip.mp4")["frames"]), 200)
            self.assertEqual(ch.runner.stream_params.version, 0)  # one file segment: one version
            self.assertTrue(ch.media.taps and all(v == 0 for _, _, _, v in ch.media.taps))

    def test_rtsp_drop_ends_the_clip_without_the_next_session(self):
        # mutant H1: the new session's first keyframe is appended to the old clip ('timeline discontinuity').
        cam = SimCamera(str(PEOPLE_IPPP)).start()
        self.addCleanup(cam.stop)
        with tempfile.TemporaryDirectory() as d:
            ch = WiredChannel(cam.url("cam1", with_credentials=False), Path(d), live=True, media_ring_min_s=5.0)
            ch.ask_when(lambda m: m.pts_s >= 2.2, clip_request)
            ch.start()
            try:
                self.assertTrue(ch.wait(lambda: any(r.state is MediaState.GENERATING for r in ch.results), 30),
                                "the clip did not start")
                time.sleep(1.0)
                cam.drop_clients()
                self.assertTrue(ch.wait(lambda: ch.final("ev:clip") is not None, 15), "no final clip result")
                self.assertTrue(ch.wait(lambda: ch.runner.counters.reconnects >= 1 and any(
                    g > ch.media.taps[0][0] for g, *_ in list(ch.media.taps)), 15), "no second session")
            finally:
                ch.stop()
            clip = ch.final("ev:clip")
            self.assertEqual((clip.state, clip.detail.get("reason")), (MediaState.TRUNCATED, "stream ended"),
                             clip.detail)
            first = ch.media.taps[0][0]
            keys = [t for g, key, t, _ in ch.media.taps if g == first and key and t is not None and t >= clip.start_t - 1e-6]
            self.assertEqual(clip.detail["keyframes"], len(keys), (clip.detail, keys))
            last_t = max(t for g, _, t, _ in ch.media.taps if g == first and t is not None)
            self.assertLessEqual(clip.end_t, last_t + 0.2)
            info = read_clip(Path(d) / "cam0/ev_clip.mp4")
            self.assertEqual(len(info["frames"]), clip.detail["packets"])

    def test_rtsp_camera_with_other_parameters_gets_a_new_version(self):
        # mutant H2 (only the first segment publishes): the second session's packets keep version 0.
        cam = SimCamera(str(PEOPLE_IPPP)).start()
        self.addCleanup(cam.stop)
        with tempfile.TemporaryDirectory() as d:
            ch = WiredChannel(cam.url("cam1", with_credentials=False), Path(d), live=True, media_ring_min_s=5.0)
            ch.start()
            try:
                self.assertTrue(ch.wait(lambda: len(ch.samples) >= 5, 30), "no samples")
                cam.media = _Media(str(PEOPLE_30))  # the camera comes back with another SPS
                cam.drop_clients()
                first = ch.media.taps[0][0]
                self.assertTrue(ch.wait(lambda: sum(1 for g, *_ in list(ch.media.taps) if g > first) >= 30, 20),
                                "no second session")
            finally:
                ch.stop()
            self.assertEqual(ch.runner.stream_params.version, 1)
            versions = {}
            for g, _, _, v in ch.media.taps:
                versions.setdefault(g, set()).add(v)
            self.assertEqual(versions[first], {0})
            self.assertEqual(versions[max(versions)], {1})
            a, b = ch.runner.stream_params.get(0), ch.runner.stream_params.get(1)
            self.assertFalse(a.same_bitstream(b))
            self.assertEqual((b.width, b.height), (1280, 720))


_CHILD = r"""
import json, resource, signal, sys, time
sys.path.insert(0, sys.argv[1])
import tests  # puts src first and imports qsentry before anything else
from pathlib import Path
from tests.unit.test_media_helpers import FakeChannel, ring_packets, wait_results, H264_2M, IPPP
from qsentry.common.event_types import MediaKind, MediaRequest
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
limit = int(sys.argv[3])
resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
root = Path(sys.argv[2])
w = MediaWorker(MediaConfig(min_free_mb=0.0), root, live=True)
ch = FakeChannel(w, keep_s=10)
ch.segment(H264_2M)
w.start()
pk = ring_packets(H264_2M)
cut = next(i for i, p in enumerate(pk) if p.pts_s > 20.2)
ch.feed(pk[:cut])
w.request(MediaRequest("snap", MediaKind.SNAPSHOT, "cam0", 0, "ev", 20.0, 256000, "cam0/ev_snapshot.jpg",
                       boxes=((10.0, 10.0, 200.0, 200.0),)))
w.request(MediaRequest("clip", MediaKind.CLIP, "cam0", 0, "ev", 20.0, 256000, "cam0/ev_clip.mp4"))
time.sleep(0.1)
ch.feed(pk[cut:])
res = wait_results(w, 2)
w.close()
print(json.dumps([json.loads(r.to_json()) for r in res]))
"""


class DiskFailureTests(unittest.TestCase):
    def test_file_size_limit_fails_the_clip_and_leaves_no_partial_file(self):
        # A real kernel write error (EFBIG under RLIMIT_FSIZE) in a child process.
        require_clip(H264_2M)  # the child's clip: a missing one skips here, not as a child failure
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "NUMPY_MADVISE_HUGEPAGE": "0"}
            proc = subprocess.run([sys.executable, "-c", _CHILD, str(ROOT), d, str(1_000_000)], capture_output=True,
                                  text=True, timeout=120, env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            results = json.loads(proc.stdout.strip().splitlines()[-1])
            by = {(r["request_id"], r["state"]): r for r in results}
            self.assertIn(("snap", "complete"), by)
            failed = by[("clip", "failed")]
            self.assertIn("File too large", failed["error"])
            self.assertNotIn(d, failed["error"])
            left = sorted(p.relative_to(d).as_posix() for p in Path(d).rglob("*") if p.is_file())
            self.assertIn("cam0/ev_snapshot.jpg", left)
            self.assertNotIn("cam0/ev_clip.mp4", left)
            self.assertFalse([x for x in left if x.endswith(".tmp")])

    def test_slow_failing_disk_never_blocks_the_channel_thread(self):
        # Every clip write stalls 0.3 s and then fails (EIO). The channel thread keeps its 25 fps pace,
        # tap() and request() stay O(1), and the clips end FAILED without files (MUST-06 AC5).
        require_clip(NIGHT)
        original = clip_mod._HashingFile.write

        def stalling_write(self_, data):
            time.sleep(0.3)
            raise OSError(errno.EIO, "Input/output error")

        clip_mod._HashingFile.write = stalling_write
        try:
            with tempfile.TemporaryDirectory() as d:
                w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=False, queue_size=4), Path(d), live=True)
                ch = FakeChannel(w, keep_s=10)
                ch.segment(NIGHT)
                w.start()
                pk = ring_packets(NIGHT)
                ch.feed(pk[:300])  # 12 s, fast
                tap_max = req_max = 0.0
                refused = 0
                t_start = time.perf_counter()
                for i, p in enumerate(pk[300:400]):  # 4 s at real time
                    t0 = time.perf_counter()
                    ch.ring.push(p)
                    w.tap(0, p, 0)
                    tap_max = max(tap_max, time.perf_counter() - t0)
                    if i % 10 == 0:
                        t0 = time.perf_counter()
                        ok = w.request(MediaRequest(f"c{i}", MediaKind.CLIP, "cam0", 0, f"e{i}", p.pts_s, p.pts,
                                                    f"cam0/e{i}_clip.mp4", pre_s=2.0, post_s=2.0))
                        req_max = max(req_max, time.perf_counter() - t0)
                        refused += not ok
                    time.sleep(max(0.0, t_start + (i + 1) * 0.04 - time.perf_counter()))
                elapsed = time.perf_counter() - t_start
                results = wait_results(w, 10 - refused, timeout_s=30)
                w.close()
                left = [p for p in Path(d).rglob("*.mp4")]
            print(f"\nslow failing disk: max tap {tap_max * 1e3:.2f} ms, max request {req_max * 1e3:.2f} ms, "
                  f"100 packets in {elapsed:.2f} s, refused {refused}")
            self.assertLess(tap_max, 0.005)
            self.assertLess(req_max, 0.005)
            self.assertLess(elapsed, 4.5)
            self.assertTrue(all(r.state in (MediaState.FAILED, MediaState.GENERATING, MediaState.SKIPPED)
                                for r in results), [(r.request_id, r.state) for r in results])
            self.assertTrue(any(r.state is MediaState.FAILED for r in results))
            self.assertEqual(left, [])
        finally:
            clip_mod._HashingFile.write = original


if __name__ == "__main__":
    unittest.main()
