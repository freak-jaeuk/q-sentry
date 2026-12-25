import json
import logging
import os
import random
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

from tests import ROOT
from qsentry.common.config import DEFAULT_MANIFEST, DEFAULT_OUTPUT_DIR, ConfigError, parse_config
from qsentry.common.masking import MaskingFilter, mask_text, mask_url, register_secret, safe_exc
from qsentry.common.types import Detections, ResizeMode, SampleMeta
from qsentry.infer.manifest import ManifestError, load_manifest
from qsentry.infer.nms import box_iou, nms
from qsentry.infer.precision import choose_precision
from qsentry.infer.reorder import ReorderBuffer
from qsentry.ingest.packet_ring import PacketRing, RingPacket
from qsentry.ingest.resize import Resizer
from qsentry.ingest.source import Backoff, retry_wait
from qsentry.transport.inproc import InProcTransport

MANIFEST = ROOT / "models/dfine-n-coco/manifest.json"


class MaskingTests(unittest.TestCase):
    def test_url_userinfo_is_masked(self):
        text = "Invalid data found when processing input: 'rtsp://admin:Pa55w0rd!@10.1.2.3:554/ch1'"
        out = mask_text(text)
        self.assertNotIn("Pa55w0rd", out)
        self.assertNotIn("admin", out)
        self.assertIn("rtsp://***@10.1.2.3:554/ch1", out)

    def test_mask_url(self):
        self.assertEqual(mask_url("rtsp://u:p@host:8554/a?x=1"), "rtsp://***@host:8554/a?x=1")
        self.assertEqual(mask_url("rtsp://host/a"), "rtsp://host/a")

    def test_query_password_and_registered_secret(self):
        register_secret("TopSecret42")
        out = mask_text("http://h/x?user=a&password=abc123 and later TopSecret42 again")
        self.assertNotIn("abc123", out)
        self.assertNotIn("TopSecret42", out)

    def test_logging_filter_masks_message_and_traceback(self):
        records = []

        class Capture(logging.Handler):
            def emit(self, record):
                records.append(self.format(record))

        handler = Capture()
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler.addFilter(MaskingFilter())
        logger = logging.getLogger("qsentry.test.masking")
        logger.addHandler(handler)
        logger.propagate = False
        try:
            raise OSError("cannot open rtsp://op:hunter2@cam/1")
        except OSError:
            logger.exception("failed %s", "rtsp://op:hunter2@cam/1")
        logger.removeHandler(handler)
        self.assertTrue(records)
        self.assertNotIn("hunter2", "\n".join(records))

    def test_safe_exc(self):
        self.assertNotIn("pw", safe_exc(ValueError("rtsp://u:pw@h/x")))

    def test_password_containing_at_sign(self):
        # C-03: FFmpeg splits the user information at the last '@'; a password may contain '@'.
        url = "rtsp://admin:Adm1n@2024!@10.0.0.5:554/Streaming/Channels/102"
        out = mask_text(f"[Errno 1414092869] Immediate exit requested: '{url}'")  # not registered
        self.assertNotIn("2024!", out)
        self.assertNotIn("Adm1n", out)
        self.assertIn("rtsp://***@10.0.0.5:554/Streaming/Channels/102", out)
        parse_config({"channels": [{"id": "c", "url": "rtsp://op:Xy@Z-91!q@cam.local/s"}]})  # registers it
        out = mask_text("open rtsp://op:Xy@Z-91!q@cam.local/s failed; password Xy@Z-91!q rejected")
        self.assertNotIn("Z-91", out)
        self.assertIn("rtsp://***@cam.local/s", out)
        # an e-mail address after a URL is left alone
        self.assertIn("ops@example.com", mask_text("rtsp://10.0.0.5:554/a contact ops@example.com"))

    def test_mask_url_with_malformed_port(self):
        # C-10: a bad port must not raise from mask_url (it runs inside open_segment's except block)
        for url in ("rtsp://u:secretpw@127.0.0.1:99999/x", "rtsp://u:secretpw@cam:abc/x"):
            out = mask_url(url)
            self.assertNotIn("secretpw", out)
            self.assertTrue(out.startswith("rtsp://***@"), out)

    def test_open_failure_with_bad_port_is_a_source_error(self):
        from qsentry.ingest.source import SourceError, open_segment

        with self.assertRaises(SourceError) as ctx:
            open_segment("rtsp://u:secretpw@127.0.0.1:99999/x", 0, 1.0)
        self.assertNotIn("secretpw", str(ctx.exception))


class ConfigTests(unittest.TestCase):
    def base(self, **kw):
        raw = {"channels": [{"id": "c1", "url": "a.mp4"}]}
        raw.update(kw)
        return raw

    def test_defaults(self):
        cfg = parse_config(self.base())
        self.assertEqual(cfg.pipeline.mode, "live")
        self.assertEqual(cfg.rtsp.timeout_s, 5.0)

    def test_rejects_unknown_keys_and_bad_values(self):
        with self.assertRaises(ConfigError):
            parse_config(self.base(extra=1))
        with self.assertRaises(ConfigError):
            parse_config({"channels": [{"id": "c1", "url": "a.mp4", "colour": "x"}]})
        with self.assertRaises(ConfigError):
            parse_config({"channels": [{"id": "c1", "url": "a"}, {"id": "c1", "url": "b"}]})
        with self.assertRaises(ConfigError):
            parse_config({"pipeline": {"mode": "video"}, "channels": [{"id": "c", "url": "rtsp://h/x"}]})
        with self.assertRaises(ConfigError):
            parse_config({"channels": [{"id": "c", "url": "a.mp4", "pacing": "asap"}]})
        with self.assertRaises(ConfigError):
            parse_config(self.base(model={"precision": "int8"}))

    def test_rtsp_password_is_registered_for_masking(self):
        cfg = parse_config({"channels": [{"id": "c", "url": "rtsp://u:VeryS3cret@h/x"}]})
        self.assertNotIn("VeryS3cret", cfg.channels[0].safe_url)
        self.assertNotIn("VeryS3cret", mask_text("log line with VeryS3cret"))

    def test_rtsp_url_with_invalid_port(self):
        # C-10: rejected at load time, without echoing the URL (it holds the password)
        with self.assertRaises(ConfigError) as ctx:
            parse_config({"channels": [{"id": "c", "url": "rtsp://u:Pw-Port-77@h:99999/x"}]})
        self.assertNotIn("Pw-Port-77", str(ctx.exception))

    def test_default_paths_do_not_follow_the_config_directory(self):
        # C-14: defaults are packaged absolute paths; only user-given paths resolve against base_dir
        cfg = parse_config(self.base(), base_dir=ROOT / "configs")
        self.assertEqual(cfg.resolve(cfg.model.manifest), DEFAULT_MANIFEST)
        self.assertTrue(DEFAULT_MANIFEST.is_file())
        self.assertEqual(cfg.resolve(cfg.output.dir), DEFAULT_OUTPUT_DIR)
        cfg = parse_config(self.base(output={"dir": "out/x"}), base_dir=ROOT / "configs")
        self.assertEqual(cfg.resolve(cfg.output.dir), ROOT / "configs/out/x")
        from qsentry import cli

        self.assertEqual(Path(cli.DEFAULT_MANIFEST), DEFAULT_MANIFEST)

    def test_strict_types_and_contract_values(self):
        # R-13: quoted booleans, wrong types and contract-breaking values are ConfigErrors
        cases = {
            'skip_nonref "false"': {"channels": [{"id": "c1", "url": "a.mp4", "skip_nonref": "false"}]},
            "age limit below deadline": self.base(pipeline={"frame_age_drop_ms": 100, "result_deadline_ms": 200}),
            "threshold 1.7": self.base(model={"thresholds": {"person": 1.7}}),
            "unknown threshold class": self.base(model={"thresholds": {"pedestrian": 0.3}}),
            "transport_slots -1": self.base(pipeline={"transport_slots": -1}),
            "ring_seconds as string": {"channels": [{"id": "c1", "url": "a.mp4", "ring_seconds": "10"}]},
            'loop "no"': {"channels": [{"id": "c1", "url": "a.mp4", "loop": "no"}]},
            "bool for a number": self.base(pipeline={"sample_fps": True}),
            "no enabled channel": {"channels": [{"id": "c1", "url": "a.mp4", "enabled": False}]},
        }
        for name, raw in cases.items():
            with self.subTest(name):
                with self.assertRaises(ConfigError):
                    parse_config(raw)
        cfg = parse_config(self.base(pipeline={"sample_fps": 5, "transport_slots": 0},
                                     model={"thresholds": {"Person": 0.5}}, output={"status_interval_s": 0}))
        self.assertIsInstance(cfg.pipeline.sample_fps, float)

    def test_warnings_for_bounds_that_are_not_errors(self):
        # R-05 / R-11 / R-13: logged at load, not rejected
        raw = {"rtsp": {"backoff_max_s": 600}, "output": {"status_interval_s": 60},
               "channels": [{"id": "c1", "url": "rtsp://h/x"}, {"id": "c2", "url": "a.mp4", "skip_nonref": True}]}
        with self.assertLogs("qsentry.common.config", level="WARNING") as logs:
            parse_config(raw)
        text = "\n".join(logs.output)
        self.assertIn("MUST-01 AC2", text)
        self.assertIn("status_interval_s", text)
        self.assertIn("skip_nonref", text)


class BackoffTests(unittest.TestCase):
    def test_doubles_and_caps_with_jitter(self):
        b = Backoff(1, 30, 0.2, rng=random.Random(1))
        delays = [b.next_delay() for _ in range(10)]
        for d, base in zip(delays, [1, 2, 4, 8, 16, 30, 30, 30, 30, 30]):
            self.assertTrue(base * 0.8 - 1e-9 <= d <= base * 1.2 + 1e-9, (d, base))
        b.reset()
        self.assertLessEqual(b.next_delay(), 1.2)

    def test_delays_stay_within_configured_range(self):
        # R-05: the cap applies after the jitter; MUST-01 AC2 names 1 s to 30 s
        b = Backoff(1, 30, 0.2, rng=random.Random(3))
        delays = [b.next_delay() for _ in range(2000)]
        self.assertLessEqual(max(delays), 30.0)
        self.assertGreaterEqual(min(delays), 1.0)

    def test_recovery_within_35s_after_5min_outage(self):
        # R-05: timeline simulation with the runner's start-to-start waits (retry_wait). An attempt
        # against an unreachable host fails after the 5 s timeout; the camera comes back at an
        # arbitrary moment; recovery = RTSP set-up (0.5 s) + first IDR (GOP 2 s) after the first
        # attempt that starts while the camera is up. Worst case: 30 + 0.5 + 2 = 32.5 s.
        timeout_s, setup_s, first_idr_s = 5.0, 0.5, 2.0
        rng = random.Random(1)
        worst = 0.0
        for _ in range(400):
            b = Backoff(1.0, 30.0, 0.2, rng=random.Random(rng.random()))
            outage_end = 300.0 + rng.uniform(0, 40)
            t = 0.0
            while t < outage_end:
                t += timeout_s + retry_wait(b.next_delay(), timeout_s)  # failed attempt, then the wait
            worst = max(worst, t + setup_s + first_idr_s - outage_end)
        self.assertLessEqual(worst, 35.0)
        self.assertEqual(retry_wait(4.0, 5.0), 0.0)
        self.assertAlmostEqual(retry_wait(30.0, 5.0), 25.0)


class PacketRingTests(unittest.TestCase):
    def push_stream(self, ring, seconds=30, fps=25, gop=50):
        for i in range(int(seconds * fps)):
            ring.push(RingPacket(i, i, i / fps, i % gop == 0, b"x" * 100, i))

    def test_keeps_window_from_a_keyframe(self):
        ring = PacketRing(keep_s=10)
        self.push_stream(ring)
        pkts = ring.snapshot()
        self.assertTrue(pkts[0].keyframe)
        span = pkts[-1].pts_s - pkts[0].pts_s
        self.assertGreaterEqual(span, 10 - 1e-9)
        self.assertLessEqual(span, 10 + 2 + 1e-9)  # at most one GOP (2 s) more than the window

    def test_snapshot_from_time(self):
        ring = PacketRing(keep_s=10)
        self.push_stream(ring)
        pkts = ring.snapshot(from_s=25.0)
        self.assertTrue(pkts[0].keyframe)
        self.assertLessEqual(pkts[0].pts_s, 25.0)

    def test_byte_cap(self):
        ring = PacketRing(keep_s=1000, max_bytes=10_000)
        self.push_stream(ring, seconds=10)
        self.assertLessEqual(ring.nbytes, 10_000)
        self.assertGreater(ring.overflow_evictions, 0)

    def test_backward_pts_jump_starts_a_new_window(self):
        # C-11: a camera that restarts its timestamps must not keep the old timeline
        ring = PacketRing(keep_s=10)
        for i in range(30 * 25):
            ring.push(RingPacket(i, i, 1000 + i / 25, i % 50 == 0, b"x" * 10_000, i))
        for i in range(60 * 25):
            ring.push(RingPacket(i, i, i / 25, i % 50 == 0, b"x" * 10_000, i))
        self.assertLessEqual(len(ring), 12 * 25)
        self.assertEqual(ring.timeline_resets, 1)
        self.assertTrue(all(p.pts_s < 100 for p in ring.snapshot()))
        ring.push(RingPacket(0, 0, 70.0, True, b"x", 0))  # forward jump > 5 s
        self.assertEqual((ring.timeline_resets, len(ring)), (2, 1))

    def test_stream_without_keyframe_flags_stays_bounded_and_cheap(self):
        # P-06: no keyframe at or before the horizon -> forced time bound, O(1) per push
        ring = PacketRing(keep_s=10.0)
        t0 = time.perf_counter()
        for i in range(25 * 300):
            ring.push(RingPacket(i, i, i / 25, False, b"x" * 10_000, i))
        per_push_us = (time.perf_counter() - t0) / (25 * 300) * 1e6
        self.assertLessEqual(ring.span_s, ring.keep_s + ring.min_force_gop_s + 0.1)
        self.assertGreater(ring.forced_evictions, 0)
        self.assertFalse(ring.keyframe_in_window)
        self.assertLess(per_push_us, 50.0)

    def test_first_packet_without_timestamp_is_kept(self):
        # The first RTSP packet (the keyframe) carries no timestamp; it must start the window.
        ring = PacketRing(keep_s=10)
        ring.push(RingPacket(None, None, None, True, b"k" * 100, 0))
        for i in range(1, 6 * 25):
            ring.push(RingPacket(i, i, i / 25, i % 50 == 0, b"x" * 100, i))
        pkts = ring.snapshot()
        self.assertIsNone(pkts[0].pts_s)
        self.assertEqual(ring.forced_evictions, 0)
        self.assertTrue(ring.keyframe_in_window)
        self.assertAlmostEqual(ring.max_gop_s, 2.0)


class ResizeTests(unittest.TestCase):
    def frame(self, w, h):
        import av

        arr = np.zeros((h, w, 3), np.uint8)
        arr[:, : w // 2] = (255, 0, 0)
        return av.VideoFrame.from_ndarray(arr, format="rgb24")

    def test_stretch_geometry_and_content(self):
        r = Resizer(640, 640, ResizeMode.STRETCH)
        out = np.empty((640, 640, 3), np.uint8)
        info = r.resize_into(self.frame(1280, 720), out)
        self.assertAlmostEqual(info.scale_x, 0.5)
        self.assertAlmostEqual(info.scale_y, 640 / 720)
        self.assertGreater(out[320, 100, 2], 200)  # left half red (BGR channel 2)
        self.assertLess(out[320, 540, 2], 50)

    def test_resize_starts_no_swscale_workers(self):
        # P-02: threads=1; PyAV's default starts one slice worker per CPU for every resizing thread
        frames = [self.frame(1280, 720) for _ in range(2)]
        r = Resizer(640, 640, ResizeMode.STRETCH)
        n_threads = 4
        base = len(os.listdir("/proc/self/task"))
        ready = threading.Barrier(n_threads + 1)
        release = threading.Event()

        def channel():
            out = np.empty((640, 640, 3), np.uint8)
            for f in frames:
                r.resize_into(f, out)
            ready.wait()
            release.wait()

        threads = [threading.Thread(target=channel) for _ in range(n_threads)]
        for t in threads:
            t.start()
        ready.wait()
        during = len(os.listdir("/proc/self/task"))
        release.set()
        for t in threads:
            t.join()
        self.assertLessEqual(during - base - n_threads, 0)

    def test_letterbox_geometry_and_inverse(self):
        r = Resizer(640, 640, ResizeMode.LETTERBOX)
        out = np.empty((640, 640, 3), np.uint8)
        info = r.resize_into(self.frame(1280, 720), out)
        self.assertEqual((info.pad_x, info.pad_y), (0, 140))
        self.assertTrue((out[:140] == 114).all())
        back = info.boxes_to_source(np.array([[0, 140, 640, 500]], np.float32))
        np.testing.assert_allclose(back, [[0, 0, 1280, 720]], atol=1e-3)


class TransportTests(unittest.TestCase):
    def meta(self, seq):
        from qsentry.common.types import ResizeInfo

        info = ResizeInfo(ResizeMode.STRETCH, 4, 4, 4, 4, 1, 1)
        return SampleMeta("c", 0, seq, seq, float(seq), 0, 0, "recv", 0, info)

    def test_slots_and_drop_when_full(self):
        t = InProcTransport((4, 4, 3), 2)
        a, b = t.acquire(), t.acquire()
        self.assertIsNone(t.acquire())
        self.assertEqual(t.stats.dropped_no_slot, 1)
        a.array[:] = 7
        t.publish(a, self.meta(0))
        got = t.receive(0.1)
        self.assertEqual(got.meta.seq, 0)
        self.assertTrue((got.array == 7).all())
        self.assertFalse(got.array.flags.writeable)
        t.release(got.slot)
        self.assertIsNotNone(t.acquire())
        t.abandon(b)

    def test_blocking_acquire_waits_and_is_not_a_drop(self):
        # C-02: video-clock mode waits for a slot; only a failed non-blocking acquire is a drop
        t = InProcTransport((4, 4, 3), 1)
        lease = t.acquire()
        t0 = time.monotonic()
        self.assertIsNone(t.acquire(timeout_s=0.05))
        self.assertGreaterEqual(time.monotonic() - t0, 0.04)
        self.assertEqual(t.stats.dropped_no_slot, 0)
        threading.Timer(0.05, t.release, args=(lease.slot,)).start()
        got = t.acquire(timeout_s=2.0)
        self.assertIsNotNone(got)
        self.assertEqual(t.stats.dropped_no_slot, 0)
        self.assertIsNone(t.acquire())
        self.assertEqual(t.stats.dropped_no_slot, 1)

    def test_close_wakes_a_waiting_acquire(self):
        t = InProcTransport((4, 4, 3), 1)
        t.acquire()
        threading.Timer(0.05, t.close).start()
        t0 = time.monotonic()
        self.assertIsNone(t.acquire(timeout_s=5.0))
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertTrue(t.closed)

    def test_slots_are_reused_last_in_first_out(self):
        # P-05: a lightly loaded pipeline keeps touching the same slot
        t = InProcTransport((4, 4, 3), 64)
        used = set()
        for seq in range(200):
            lease = t.acquire()
            used.add(lease.slot)
            t.publish(lease, self.meta(seq))
            t.release(t.receive(1.0).slot)
        self.assertEqual(len(used), 1)

    def test_drop_record_has_no_slot(self):
        # R-07: a sample dropped for lack of a slot still reaches the consumer, without a frame
        t = InProcTransport((4, 4, 3), 1)
        t.publish_drop(self.meta(5))
        got = t.receive(0.1)
        self.assertEqual(got.meta.seq, 5)
        self.assertIsNone(got.array)
        self.assertIsNone(got.slot)
        self.assertEqual(t.free_slots(), 1)

    def test_threaded_fifo(self):
        t = InProcTransport((2, 2, 3), 8)
        seen = []

        def consumer():
            while len(seen) < 200:
                item = t.receive(1.0)
                if item:
                    seen.append(item.meta.seq)
                    t.release(item.slot)

        th = threading.Thread(target=consumer)
        th.start()
        sent = 0
        while sent < 200:
            lease = t.acquire()
            if lease is None:
                continue
            t.publish(lease, self.meta(sent))
            sent += 1
        th.join(5)
        self.assertEqual(seen, list(range(200)))


class ReorderTests(unittest.TestCase):
    def test_out_of_order_with_skips(self):
        r: ReorderBuffer[int] = ReorderBuffer()
        out = []
        out += r.push(0, 1, 1)
        out += r.push(0, 3, 3)
        self.assertEqual(out, [])
        out += r.push(0, 0, 0)
        self.assertEqual(out, [0, 1])
        out += r.skip_range(0, 2, 3)
        self.assertEqual(out, [0, 1, 3])
        out += r.push(1, 0, 10)  # channels are independent
        self.assertEqual(out[-1], 10)
        self.assertEqual(r.waiting(0), 0)

    def test_drain_releases_everything_behind_a_hole(self):
        # C-04 (d): at shutdown, results behind a result that never came are emitted in order
        r: ReorderBuffer[int] = ReorderBuffer()
        self.assertEqual(r.push(0, 0, 0), [0])
        self.assertEqual(r.push(0, 3, 3) + r.push(0, 2, 2), [])
        r.skip(0, 4)
        self.assertEqual(r.push(0, 5, 5), [])
        self.assertEqual(r.drain(0), [2, 3, 5])
        self.assertEqual(r.waiting(0), 0)
        self.assertEqual(r.push(0, 6, 6), [6])


class NmsTests(unittest.TestCase):
    def test_iou_and_classwise_nms(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30], [0, 0, 10, 10]], np.float32)
        scores = np.array([0.9, 0.8, 0.7, 0.6], np.float32)
        self.assertAlmostEqual(float(box_iou(boxes[:1], boxes[1:2])[0, 0]), 81 / 100, places=5)
        keep = nms(boxes, scores, 0.5)
        self.assertEqual(keep.tolist(), [0, 2])
        keep_cls = nms(boxes, scores, 0.5, classes=np.array([0, 0, 0, 1]))
        self.assertEqual(sorted(keep_cls.tolist()), [0, 2, 3])


class ManifestTests(unittest.TestCase):
    def test_loads_and_verifies(self):
        m = load_manifest(MANIFEST)
        self.assertEqual(m.decoder, "dfine")
        self.assertEqual(m.preprocess.size_hw, (640, 640))
        self.assertEqual(len(m.sha256), 64)

    def test_detects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            data = json.loads(MANIFEST.read_text())
            data["files"]["model.xml"] = "0" * 64
            (Path(d) / "manifest.json").write_text(json.dumps(data))
            (Path(d) / "model.xml").write_text("x")
            (Path(d) / "model.bin").write_text("y")
            with self.assertRaises(ManifestError):
                load_manifest(Path(d) / "manifest.json")


class PrecisionTests(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(choose_precision("auto", {"amx_bf16", "amx_tile", "avx512f"}), "bf16")
        self.assertEqual(choose_precision("auto", {"avx512_vnni", "avx512f"}), "f32")
        self.assertEqual(choose_precision("f32", {"amx_bf16", "amx_tile"}), "f32")
        with self.assertRaises(ValueError):
            choose_precision("int8")


class DetectionsTests(unittest.TestCase):
    def test_empty(self):
        d = Detections.empty()
        self.assertEqual(len(d), 0)


if __name__ == "__main__":
    unittest.main()


class TelemetryGuardTests(unittest.TestCase):
    def test_importing_openvino_through_qsentry_sends_no_telemetry(self):
        import subprocess
        import sys

        code = ("import sys; sys.path.insert(0, 'src'); import qsentry, openvino; "
                "print('openvino_telemetry' in sys.modules, sys.modules.get('openvino.tools.ovc'))")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(out.stdout.strip(), "False None", out.stderr[-500:])
