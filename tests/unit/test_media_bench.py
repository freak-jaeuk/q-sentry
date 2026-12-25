"""Media costs (MUST-06): snapshot decode/draw/encode/write, 30 s clip remux at 2 Mbps, ring copy
(lock hold) and the tap fast path. The values are printed; the assertions are loose budgets.

CPU is the calling thread's CPU time (``time.thread_time``); everything measured here runs on one
thread. Run pinned, e.g. ``QSENTRY_TEST_CPUS=11 tools/run_tests.sh tests.unit.test_media_bench -v``.
"""

from __future__ import annotations

import statistics
import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import H264_2M, H264_BF, IBBP, IPPP, FakeChannel, demux, ring_packets
from qsentry.ingest.packet_ring import PacketRing
from qsentry.media.clip import ClipWriter
from qsentry.media.config import MediaConfig
from qsentry.media.snapshot import decode_frame, draw_boxes, encode_jpeg
from qsentry.media.storage import MediaStore
from qsentry.media.worker import MediaWorker

REPEAT = 9
BOXES = [(100.0, 80.0, 400.0, 600.0), (700.0, 200.0, 1100.0, 650.0), (500.0, 300.0, 560.0, 420.0)]
LABELS = ["person", "car", "person"]


def timed(fn, *a, **kw):
    w0, c0 = time.perf_counter(), time.thread_time()
    out = fn(*a, **kw)
    return out, (time.perf_counter() - w0) * 1000, (time.thread_time() - c0) * 1000


def summary(values):
    return f"median {statistics.median(values):6.1f} max {max(values):6.1f}"


class MediaBench(unittest.TestCase):
    def test_snapshot_cost_at_gop_end(self):
        with tempfile.TemporaryDirectory() as d:
            store = MediaStore(Path(d), fsync=True)
            for path in (IPPP, IBBP, H264_2M, H264_BF):
                params, pkts = demux(path)
                tb = params.time_base
                target = max(p[0] for p in pkts if 2 <= p[0] * tb < 4)  # last frame of the 2 s GOP at 2 s
                ring = PacketRing(keep_s=100)
                for p in ring_packets(path):
                    ring.push(p)
                stages = {k: ([], []) for k in ("copy", "decode", "draw", "jpeg", "write", "total")}
                for i in range(REPEAT):
                    w0, c0 = time.perf_counter(), time.thread_time()
                    packets, w, c = timed(ring.copy_from, float(target * tb))
                    stages["copy"][0].append(w), stages["copy"][1].append(c)
                    frame, w, c = timed(decode_frame, packets, params, target_pts=target, target_s=float(target * tb))
                    stages["decode"][0].append(w), stages["decode"][1].append(c)
                    _, w, c = timed(draw_boxes, frame.rgb, BOXES, LABELS)
                    stages["draw"][0].append(w), stages["draw"][1].append(c)
                    jpeg, w, c = timed(encode_jpeg, frame.rgb, 85)
                    stages["jpeg"][0].append(w), stages["jpeg"][1].append(c)
                    _, w, c = timed(store.write_atomic, Path(d) / f"s{i}.jpg", jpeg)
                    stages["write"][0].append(w), stages["write"][1].append(c)
                    stages["total"][0].append((time.perf_counter() - w0) * 1000)
                    stages["total"][1].append((time.thread_time() - c0) * 1000)
                print(f"\nsnapshot {path.name}: {frame.frames_decoded} frames decoded, jpeg {len(jpeg) / 1024:.0f} KiB")
                for k, (wall, cpu) in stages.items():
                    print(f"  {k:6s} wall {summary(wall)} ms | cpu {summary(cpu)} ms")
                self.assertTrue(frame.exact)
                self.assertLess(statistics.median(stages["total"][1]), 400.0)

    def test_clip_remux_30s_2mbps(self):
        params, _ = demux(H264_2M)
        pkts = ring_packets(H264_2M)
        start = next(i for i, p in enumerate(pkts) if p.keyframe and p.pts_s >= 10.0)
        sel = pkts[start:start + 750]
        mbit = sum(len(p.data) for p in sel) * 8 / 30 / 1e6
        with tempfile.TemporaryDirectory() as d:
            for fsync in (False, True):
                walls, cpus = [], []
                for i in range(5):
                    w0, c0 = time.perf_counter(), time.thread_time()
                    writer = ClipWriter(Path(d) / f"c{i}.mp4", params, step_ticks=512, fsync=fsync)
                    for p in sel:
                        writer.write(p)
                    size, _ = writer.finish()
                    walls.append((time.perf_counter() - w0) * 1000)
                    cpus.append((time.thread_time() - c0) * 1000)
                print(f"\nclip remux 30 s ({mbit:.2f} Mbit/s, {size / 1e6:.1f} MB, fsync={fsync}): "
                      f"wall {summary(walls)} ms | cpu {summary(cpus)} ms | "
                      f"{statistics.median(cpus) / 750 * 1000:.1f} us cpu per packet")
                self.assertLess(statistics.median(cpus), 500.0)

    def test_worker_clip_cpu_end_to_end(self):
        # Pre-roll from the ring copy (10 s) and 20 s of live post-roll through tap, on the media thread.
        with tempfile.TemporaryDirectory() as d:
            w = MediaWorker(MediaConfig(min_free_mb=0.0, fsync=True), Path(d), live=True)
            ch = FakeChannel(w, keep_s=10)
            ch.segment(H264_2M)
            w.start()
            pkts = ring_packets(H264_2M)
            cut = next(i for i, p in enumerate(pkts) if p.pts_s > 20.2)
            ch.feed(pkts[:cut])
            from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
            w.request(MediaRequest("c", MediaKind.CLIP, "cam0", 0, "e", 20.0, 256000, "cam0/c.mp4"))
            t0 = time.monotonic()
            while not w.poll_results() and time.monotonic() - t0 < 10:
                time.sleep(0.002)
            ch.feed(pkts[cut:], pace_s=0.0)
            res = []
            while not any(r.state is MediaState.COMPLETE for r in res) and time.monotonic() - t0 < 30:
                res += w.poll_results()
                time.sleep(0.005)
            w.close()
            print(f"\nworker clip 30 s at 2 Mbit/s: media-thread cpu {w.counters.clip_cpu_ms_sum:.1f} ms, "
                  f"ring copy {w.counters.ring_copy_ms_max * 1000:.1f} us")
            self.assertTrue(any(r.state is MediaState.COMPLETE for r in res))

    def test_ring_copy_and_tap_costs(self):
        for keep_s in (10, 40, 60):
            ring = PacketRing(keep_s=keep_s)
            for p in ring_packets(H264_2M):
                ring.push(p)
            n = 300
            t0 = time.perf_counter()
            for _ in range(n):
                ring.copy_from(None)
            per_us = (time.perf_counter() - t0) / n * 1e6
            print(f"\nring copy_from, {keep_s} s ring ({len(ring)} packets): {per_us:.1f} us per call (lock held)")
            self.assertLess(per_us, 1000.0)
        # Push latency while another thread copies a 60 s ring every 2 ms (far more often than
        # requests come). On one core the worst case is dominated by the GIL switch interval.
        ring = PacketRing(keep_s=60)
        pk = ring_packets(H264_2M)
        for p in pk:
            ring.push(p)
        stop = threading.Event()

        def copier():
            while not stop.wait(0.002):
                ring.copy_from(None)

        t = threading.Thread(target=copier)
        t.start()
        worst = []
        offset = 60.0
        try:
            for p in pk[:500]:
                q = type(p)(p.pts, p.dts, p.pts_s + offset, p.keyframe, p.data, 0)
                t0 = time.perf_counter()
                ring.push(q)
                worst.append((time.perf_counter() - t0) * 1e6)
                time.sleep(0.0005)
        finally:
            stop.set()
            t.join()
        worst.sort()
        print(f"push latency, 60 s ring copied every 2 ms by another thread: p50 {worst[len(worst) // 2]:.1f} us, "
              f"p99 {worst[int(len(worst) * 0.99)]:.1f} us, max {worst[-1]:.1f} us")
        # tap: no clip recording (the fast path), and with one clip recording (buffer append).
        w = MediaWorker(MediaConfig(min_free_mb=0.0, clip_buffer_packets=1_000_000), "/nonexistent", live=True)
        ch = FakeChannel(w)
        p = pk[0]
        n = 200_000
        t0 = time.perf_counter()
        for _ in range(n):
            w.tap(0, p, 0)
        fast_ns = (time.perf_counter() - t0) / n * 1e9
        from qsentry.media.worker import _ClipBuffer
        ch_state = w._channels[0]
        ch_state.writers = (_ClipBuffer(1_000_000, None),)
        n2 = 100_000
        t0 = time.perf_counter()
        for _ in range(n2):
            w.tap(0, p, 0)
        active_ns = (time.perf_counter() - t0) / n2 * 1e9
        print(f"tap: {fast_ns:.0f} ns without a recording clip, {active_ns:.0f} ns with one clip recording")
        self.assertLess(fast_ns, 2000)
        self.assertLess(active_ns, 20000)


if __name__ == "__main__":
    unittest.main()
