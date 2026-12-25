"""ChannelRunner fault handling on files and on the simulated RTSP camera (no model needed).

Damaged and unusual inputs (MUST-01 AC2/AC3/AC5, MUST-08 AC2/AC3/AC5, MUST-13 AC1), live counter
publication, sequence numbers and drop records, ingest lag and the analysis-rate step-down.
"""

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import av

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.integration.helpers import CLIPS, hang_camera, wait_until
from tests.unit.test_engine import _StandIn
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.common.config import ChannelConfig, RtspConfig, parse_config
from qsentry.infer.engine import InferEngine
from qsentry.ingest import decoder as decoder_mod
from qsentry.ingest.channel import ChannelRunner
from qsentry.ingest.decoder import SoftwareDecoder
from qsentry.ingest.resize import Resizer
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport
from rtsp_sim_camera import SimCamera, _Media

IPPP = CLIPS / "people_720p25_ippp.mp4"
IBBP = CLIPS / "people_720p25_ibbp.mp4"
RTSP = RtspConfig(timeout_s=2, backoff_initial_s=0.3, backoff_max_s=1)


def remux(dst: Path, src: Path = IPPP, *, start_packet: int = 0, truncate=frozenset(), xor=frozenset(),
          fmt: str | None = "mp4", options: dict | None = None) -> Path:
    """Copy ``src`` without re-encoding: start later, truncate packets to a third (a lost RTP
    fragment) or XOR their middle bytes (bit errors that FFmpeg conceals)."""
    with av.open(str(src)) as inp, av.open(str(dst), "w", format=fmt, options=options or {}) as out:
        s = inp.streams.video[0]
        o = out.add_stream_from_template(s)
        for i, p in enumerate(inp.demux(s)):
            if p.size == 0 or i < start_packet:
                continue
            data = bytes(p)
            if i in truncate:
                data = data[: len(data) // 3]
            if i in xor:
                b = bytearray(data)
                for j in range(40, min(len(b), 400)):
                    b[j] ^= 0xFF
                data = bytes(b)
            q = av.Packet(data)
            q.pts, q.dts, q.duration, q.time_base = p.pts, p.dts, p.duration, p.time_base
            q.is_keyframe = p.is_keyframe
            q.stream = o
            out.mux(q)
    return dst


class Consumer(threading.Thread):
    """Stands in for the inference engine: records what arrives and releases the slots."""

    def __init__(self, transport, on_item=None) -> None:
        super().__init__(daemon=True)
        self.transport = transport
        self.on_item = on_item
        self.items: list[tuple[int, bool]] = []  # (seq, has a frame)
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.is_set():
            item = self.transport.receive(0.05)
            if item is None:
                continue
            self.items.append((item.meta.seq, item.slot is not None))
            if self.on_item is not None:
                self.on_item(item)
            if item.slot is not None:
                self.transport.release(item.slot)


def make_runner(url: str, clock, *, transport=None, counters=None, rtsp=RTSP, **cfg) -> ChannelRunner:
    counters = counters or ChannelCounters("ch")
    return ChannelRunner(ChannelConfig(id=counters.channel_id, url=url, **cfg), 0,
                         transport=transport or InProcTransport((64, 64, 3), 64), resizer=Resizer(64, 64),
                         clock=clock, counters=counters, rtsp=rtsp)


def run_file(url: str, clock=None, **cfg) -> tuple[ChannelRunner, Consumer]:
    runner = make_runner(url, clock or VideoClock(), pacing=cfg.pop("pacing", "asap"), **cfg)
    consumer = Consumer(runner.transport)
    consumer.start()
    runner.start()
    runner.join(60)
    time.sleep(0.1)
    consumer.stop.set()
    consumer.join(5)
    return runner, consumer


class FileFaultTests(unittest.TestCase):
    def test_truncated_packet_is_counted_not_fatal(self):
        # C-01 / R-01: av.error.ValueError does not exist in PyAV 19; any FFmpeg error is one decode error
        with tempfile.TemporaryDirectory() as d:
            runner, consumer = run_file(str(remux(Path(d) / "trunc.mp4", truncate={20})))
        c = runner.counters
        self.assertEqual(c.status, "finished", c.last_error)
        self.assertEqual((c.packets, c.crashes), (200, 0))
        self.assertGreaterEqual(c.decode_errors, 1)
        self.assertEqual(len(consumer.items), c.samples)

    def test_concealed_corruption_is_counted(self):
        # R-09: FFmpeg conceals most bit errors; the frames carry is_corrupt
        with tempfile.TemporaryDirectory() as d:
            clip = remux(Path(d) / "xor.mp4", xor={20, 21, 22})
            corrupt = 0
            with av.open(str(clip)) as cont:
                s = cont.streams.video[0]
                dec = SoftwareDecoder(s)
                for p in cont.demux(s):
                    if p.size:
                        corrupt += sum(1 for f in dec.decode(p) if f.is_corrupt)
            runner, _ = run_file(str(clip))
        self.assertGreater(corrupt, 0, "precondition: FFmpeg flagged the concealed frames")
        self.assertEqual(runner.counters.corrupt_frames, corrupt)
        self.assertEqual(runner.counters.status, "finished")

    def test_raw_elementary_stream_fails_with_a_message(self):
        # C-06 / R-14: no pts/dts at all -> explicit failure instead of 'finished' with 0 samples
        with tempfile.TemporaryDirectory() as d:
            runner, _ = run_file(str(remux(Path(d) / "export.h264", fmt="h264")))
        c = runner.counters
        self.assertEqual(c.status, "failed")
        self.assertIn("no timestamps", c.last_error)
        self.assertEqual(c.samples, 0)
        self.assertLessEqual(c.packets, 25)

    def test_looped_file_without_packets_fails_instead_of_spinning(self):
        # C-07: a moov-first MP4 cut short opens fine but yields no packet
        with tempfile.TemporaryDirectory() as d:
            faststart = remux(Path(d) / "faststart.mp4", options={"movflags": "faststart"})
            data = faststart.read_bytes()
            pos = 0
            while data[pos + 4:pos + 8] != b"mdat":
                pos += int.from_bytes(data[pos:pos + 4], "big")
            cut = Path(d) / "cut_short.mp4"
            cut.write_bytes(data[:pos + 8])
            runner = make_runner(str(cut), LiveClock(), loop=True)
            runner.start()
            runner.join(5)
        c = runner.counters
        self.assertFalse(runner.is_alive())
        self.assertEqual((c.status, c.connects), ("failed", 1))
        self.assertIn("no video packets", c.last_error)

    def test_file_starting_between_keyframes(self):
        # R-04: packets before the first keyframe are never decoded; no false decoder delay, D = E - pre
        with tempfile.TemporaryDirectory() as d:
            runner, _ = run_file(str(remux(Path(d) / "midgop.mp4", start_packet=10)))
        c = runner.counters
        st = c.decoder_selftest
        self.assertEqual(c.pre_keyframe_packets, 40)
        self.assertEqual((st["reorder_depth"], st["max_delay_frames"], st["passed"]), (0, 0, True))
        self.assertTrue(c.snapshot()["kpi01"]["decode_complete"])

    def test_gop_is_measured(self):
        # R-18: MUST-01 AC5 probe includes the GOP
        runner, _ = run_file(str(IPPP))
        self.assertEqual((runner.counters.probe["gop_frames"], runner.counters.probe["gop_s"]), (50, 2.0))

    def test_counters_are_published_while_the_segment_runs(self):
        # C-05 / R-03: decode errors and the self-test reach status.json during a long segment
        with tempfile.TemporaryDirectory() as d:
            clip = remux(Path(d) / "trunc.mp4", truncate={20})
            runner = make_runner(str(clip), LiveClock(), loop=True)
            consumer = Consumer(runner.transport)
            consumer.start()
            runner.start()
            c = runner.counters
            try:
                self.assertTrue(wait_until(lambda: c.packets >= 130, 15))
                time.sleep(1.1)  # one sync interval
                snap = c.snapshot()
            finally:
                runner.stop_event.set()
                runner.join(10)
                consumer.stop.set()
        self.assertEqual(snap["status"], "streaming")
        self.assertGreaterEqual(snap["decode_errors"], 1)
        self.assertIsNotNone(snap["decoder_selftest"])
        self.assertTrue(snap["decoder_selftest"]["passed"])


class SequenceTests(unittest.TestCase):
    def test_dropped_sample_keeps_its_number_and_gets_a_record(self):
        # C-09 / R-07 (live semantics, unpaced for speed): the 3rd sample finds no slot
        class RefuseThird(InProcTransport):
            calls = 0

            def acquire(self, timeout_s=0.0):
                self.calls += 1
                if self.calls == 3:
                    self.stats.dropped_no_slot += 1
                    return None
                return super().acquire(timeout_s)

        tr = RefuseThird((64, 64, 3), 64)
        runner = make_runner(str(IPPP), LiveClock(), transport=tr, pacing="asap")
        consumer = Consumer(tr)
        consumer.start()
        runner.start()
        runner.join(30)
        time.sleep(0.1)
        consumer.stop.set()
        c = runner.counters
        self.assertEqual((c.samples, c.dropped_no_slot), (40, 1))
        self.assertEqual([s for s, _ in consumer.items], list(range(40)))
        self.assertEqual([s for s, has_frame in consumer.items if not has_frame], [2])

    def test_video_clock_mode_waits_for_a_slot(self):
        # C-02: one slot and a slow consumer: nothing is dropped, every sample arrives in order
        tr = InProcTransport((64, 64, 3), 1)
        runner = make_runner(str(IPPP), VideoClock(), transport=tr, pacing="asap")
        consumer = Consumer(tr, on_item=lambda item: time.sleep(0.01))
        consumer.start()
        runner.start()
        runner.join(30)
        time.sleep(0.1)
        consumer.stop.set()
        self.assertEqual((runner.counters.samples, runner.counters.dropped_no_slot, tr.stats.dropped_no_slot), (40, 0, 0))
        self.assertEqual([s for s, _ in consumer.items], list(range(40)))


class LoadTests(unittest.TestCase):
    def test_ingest_backlog_ages_the_samples(self):
        # R-06 (a): a paced file whose decoder is slower than real time: t_recv keeps the due time,
        # so the backlog shows as frame age (dropped_age / late) and as ingest lag
        orig = decoder_mod.SoftwareDecoder.decode

        def slow_decode(self, packet):
            if packet is not None:
                time.sleep(0.060)  # 16.7 fps capacity for a 25 fps source
            return orig(self, packet)

        decoder_mod.SoftwareDecoder.decode = slow_decode
        try:
            clock = LiveClock()
            c = ChannelCounters("a")
            tr = InProcTransport((64, 64, 3), 16)
            engine = InferEngine(tr, _StandIn(clock), [clock], [c], live=True)
            runner = make_runner(str(IPPP), clock, transport=tr, counters=c, pacing="realtime")
            engine.start()
            runner.start()
            self.assertTrue(wait_until(lambda: c.packets >= 120, 20))
            snap = c.snapshot()
            runner.stop_event.set()
            runner.join(15)
            engine.stop()
        finally:
            decoder_mod.SoftwareDecoder.decode = orig
        self.assertGreater(snap["ingest_lag_ms"]["current"], 1000)
        self.assertEqual(snap["analysis_state"], "degraded")
        self.assertGreaterEqual(c.dropped_age + c.late, c.samples // 2, c.snapshot())

    def test_every_sample_gets_one_record_under_overload(self):
        # R-07 end to end: an overloaded detector (one request of 0.5 s) and two slots produce both
        # drop kinds; still one record per sample, in sequence order (MUST-04 AC1 needs the gaps)
        clock = LiveClock()
        c = ChannelCounters("a")
        tr = InProcTransport((64, 64, 3), 2)
        records = []
        engine = InferEngine(tr, _StandIn(clock, infer_s=0.5, requests=1), [clock], [c], live=True,
                             sinks=[records.append])
        runner = ChannelRunner(ChannelConfig(id="a", url=str(IPPP)), 0, transport=tr, resizer=Resizer(64, 64),
                               clock=clock, counters=c, rtsp=RTSP, overload_step_down=False)
        engine.start()
        runner.start()
        runner.join(30)
        engine.stop()
        self.assertEqual(c.samples, 40)
        self.assertGreater(c.dropped_no_slot, 0, "precondition: some samples found no slot")
        self.assertEqual([r.meta.seq for r in records], list(range(40)))
        kinds = {s.value: sum(r.status is s for r in records) for s in {r.status for r in records}}
        self.assertEqual(kinds.get("dropped_no_slot"), c.dropped_no_slot)
        self.assertEqual(c.samples, c.in_deadline + c.late + c.dropped_age + c.dropped_no_slot, kinds)

    def test_sustained_overload_lowers_the_analysis_rate(self):
        # P-01 / MUST-08 AC3: every result late -> 5 -> 3 -> 2 fps; skipped grid samples take no number
        tr = InProcTransport((64, 64, 3), 16)
        c = ChannelCounters("a")
        runner = make_runner(str(IPPP), LiveClock(), transport=tr, counters=c, loop=True)
        runner.rate.window_s = 1.0
        runner.rate.min_samples = 3

        def all_late(item):
            c.late += 1

        consumer = Consumer(tr, on_item=all_late)
        consumer.start()
        runner.start()
        try:
            reached = wait_until(lambda: c.analysis_fps == 2.0 and c.dropped_rate >= 3, 10)
            snap = c.snapshot()
        finally:
            runner.stop_event.set()
            runner.join(10)
            consumer.stop.set()
        self.assertTrue(reached, snap)
        self.assertEqual(snap["analysis_state"], "degraded")
        self.assertEqual(runner.rate.steps_down, 2)
        seqs = [s for s, _ in consumer.items]
        self.assertEqual(seqs, list(range(len(seqs))))
        self.assertEqual(c.samples, len(seqs) + c.dropped_rate)


class _MidGopMedia(_Media):
    """Simulated camera media that starts every client 10 access units into the file."""

    def access_units(self):
        it = super().access_units()
        for _ in range(10):
            next(it)
        yield from it


class RtspFaultTests(unittest.TestCase):
    def run_camera(self, cam: SimCamera, scenario, **cfg) -> ChannelRunner:
        runner = make_runner(cam.url("cam1"), LiveClock(), **cfg)
        consumer = Consumer(runner.transport)
        consumer.start()
        runner.start()
        try:
            scenario(runner, runner.counters)
        finally:
            runner.stop_event.set()
            runner.join(10)
            consumer.stop.set()
            cam.stop()
        return runner

    def test_corrupt_payloads_do_not_kill_the_channel(self):
        # C-01: SimCamera.corrupt_next damages SPS/PPS/slices; decoding errors are counted
        cam = SimCamera(str(IPPP), user="op", password="pw-123456").start()

        def scenario(runner, c):
            self.assertTrue(wait_until(lambda: c.samples >= 10, 20), "no samples from the simulated camera")
            cam.corrupt_next(200)
            time.sleep(5)
            before = c.samples
            self.assertTrue(wait_until(lambda: c.samples > before + 5, 10), "no samples after the damage")
            self.assertTrue(runner.is_alive())

        runner = self.run_camera(cam, scenario)
        c = runner.counters
        self.assertNotEqual(c.status, "failed", c.last_error)
        self.assertEqual(c.crashes, 0)
        self.assertGreater(c.decode_errors + c.corrupt_frames, 0)

    def test_unexpected_error_reconnects_instead_of_ending_the_channel(self):
        # C-01 defense in depth: an exception that is not a source error ends only the connection
        class FailOnce(InProcTransport):
            failed = False

            def publish(self, lease, meta):
                if not self.failed and meta.seq == 3:
                    self.failed = True
                    self.abandon(lease)
                    raise RuntimeError("bug in a later stage")
                super().publish(lease, meta)

        cam = SimCamera(str(IPPP)).start()

        def scenario(runner, c):
            self.assertTrue(wait_until(lambda: c.crashes == 1 and c.reconnects >= 1 and c.samples >= 15, 20),
                            f"crashes={c.crashes} reconnects={c.reconnects} samples={c.samples} status={c.status}")

        runner = self.run_camera(cam, scenario, transport=FailOnce((64, 64, 3), 64))
        self.assertIn("bug in a later stage", runner.counters.last_error or "")

    def test_join_between_keyframes(self):
        # R-04: a camera that starts sending mid-GOP must pass the decoder self-test on an IPPP stream
        cam = SimCamera(str(IPPP), user="op", password="pw-123456")
        cam.media = _MidGopMedia(cam.media.path)
        cam.start()

        def scenario(runner, c):
            ok = wait_until(lambda: (c.decoder_selftest or {}).get("passed") is not None, 20)
            self.assertTrue(ok, f"self-test not published: packets={c.packets}")

        runner = self.run_camera(cam, scenario)
        c = runner.counters
        self.assertEqual(c.pre_keyframe_packets, 40)
        self.assertTrue(c.decoder_selftest["passed"], c.decoder_selftest)
        self.assertEqual(c.decoder_selftest["max_delay_frames"], 0)

    def test_read_timeout_flushes_frames_held_for_reordering(self):
        # R-15: a B-frame stream keeps E - D bounded across a read-timeout reconnect
        cam = SimCamera(str(IBBP), user="op", password="pw-123456").start()

        def gap(c):  # E - D
            return c.packets - c.pre_keyframe_packets - c.frames_decoded

        def scenario(runner, c):
            self.assertTrue(wait_until(lambda: c.samples >= 10, 20))
            # After the read error no packet arrives until the camera resumes: with the held frames flushed, E - D is 0
            flushed = hang_camera(cam, lambda: c.read_errors >= 1 and gap(c) == 0, 30)
            self.assertTrue(flushed, f"no read timeout or no flush: read_errors={c.read_errors} E-D={gap(c)}")
            before = c.samples
            self.assertTrue(wait_until(lambda: c.reconnects >= 1 and c.samples >= before + 10, 25), "no recovery")
            self.assertLessEqual(gap(c), 3)  # still running: 2 frames held for reordering + the packet in the decoder

        runner = self.run_camera(cam, scenario)
        self.assertFalse(runner.is_alive())
        self.assertIn(gap(runner.counters), range(3))  # only what the last decoder may still hold

    def test_password_with_at_sign_never_reaches_status(self):
        # C-03 end to end: FFmpeg accepts '@' in the password; the read-error text must be masked
        password = "Adm1n@2024!"
        cam = SimCamera(str(IPPP), user="operator", password=password).start()
        parse_config({"channels": [{"id": "cam", "url": cam.url("cam1")}]})  # registers the password

        def scenario(runner, c):
            self.assertTrue(wait_until(lambda: c.packets >= 10, 15), f"not streaming: {c.last_error}")
            self.assertTrue(hang_camera(cam, lambda: c.read_errors >= 1, 30), "read timeout did not fire")

        runner = self.run_camera(cam, scenario, rtsp=RtspConfig(timeout_s=1, backoff_initial_s=0.3, backoff_max_s=1))
        last_error = runner.counters.last_error or ""
        self.assertIn("***@127.0.0.1", last_error)  # precondition: the text did carry the URL
        self.assertNotIn("2024!", last_error)
        self.assertNotIn("Adm1n", last_error)

    def test_password_in_the_path_never_reaches_status(self):
        # Some cameras take the login in the path (analysis R-S3); the read-error text holds the whole URL
        cam = SimCamera(str(IPPP)).start()
        url = cam.url("user=admin_password=Kv77zQ_channel=1_stream=0.sdp?real_stream", with_credentials=False)
        parse_config({"channels": [{"id": "cam", "url": url}]})

        def scenario(runner, c):
            self.assertTrue(wait_until(lambda: c.packets >= 10, 15), f"not streaming: {c.last_error}")
            self.assertTrue(hang_camera(cam, lambda: c.read_errors >= 1, 30), "read timeout did not fire")

        with mock.patch.object(cam, "url", lambda path: url):
            runner = self.run_camera(cam, scenario,
                                     rtsp=RtspConfig(timeout_s=1, backoff_initial_s=0.3, backoff_max_s=1))
        last_error = runner.counters.last_error or ""
        self.assertIn("/user=admin_password=***", last_error)  # precondition: the text did carry the URL
        self.assertNotIn("Kv77zQ", last_error)


if __name__ == "__main__":
    unittest.main()
