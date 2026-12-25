"""MediaWorker: requests, ring copies joined to live post-roll, end states, storage failures and the
threading rules (MUST-06 AC1-AC3, AC5; MUST-13 AC2)."""

import dataclasses
import errno
import hashlib
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path

import av

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import (H264_2M, H265, IBBP, IPPP, P30, FakeChannel, demux, read_clip,
                                           ring_packets, wait_results, with_version)
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.ingest.packet_ring import PacketRing
from qsentry.media import clip as clip_mod
from qsentry.media import storage as storage_mod
from qsentry.media.config import MediaConfig
from qsentry.media.storage import INDEX_NAME, MediaIndex
from qsentry.media.worker import MediaWorker


def cfg(**kw) -> MediaConfig:
    base = dict(min_free_mb=0.0, fsync=False)
    base.update(kw)
    return MediaConfig(**base)


def clip_req(t_s, rel="cam0/ev1_clip.mp4", pre=10.0, post=20.0, ch=0, cid="cam0", rid=None, pts=None):
    return MediaRequest(request_id=rid or f"{rel}:clip", kind=MediaKind.CLIP, channel_id=cid, channel_idx=ch,
                        event_id="ev1", t_s=t_s, pts=pts, rel_path=rel, pre_s=pre, post_s=post)


def snap_req(t_s, pts, rel="cam0/ev1_snapshot.jpg", boxes=((100.0, 80.0, 400.0, 600.0),), labels=("person",)):
    return MediaRequest(request_id=f"{rel}:snap", kind=MediaKind.SNAPSHOT, channel_id="cam0", channel_idx=0,
                        event_id="ev1", t_s=t_s, pts=pts, rel_path=rel, boxes=boxes, labels=labels)


def until(worker, results, pred, timeout_s=10.0):
    """Poll results into ``results`` until ``pred(results)``; the request was then handled."""
    end = time.monotonic() + timeout_s
    while not pred(results) and time.monotonic() < end:
        results += worker.poll_results()
        time.sleep(0.002)
    assert pred(results), results
    return results


def generating(results):
    return any(r.state is MediaState.GENERATING for r in results)


def split_at(packets, t_s):
    """Index of the first packet whose decode time is after t_s (the ingest position at request time)."""
    return next(i for i, p in enumerate(packets) if p.pts_s is not None and p.pts_s > t_s)


class BlockingRing(PacketRing):
    """A ring whose copies for the media worker (copy_timeline) can be held, to keep the media thread
    busy in live mode (video-clock mode copies on the requesting thread)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.hold = threading.Event()
        self.hold.set()
        self.entered = threading.Event()

    def copy_timeline(self, generation, from_s=None):
        self.entered.set()
        self.hold.wait(30)
        return super().copy_timeline(generation, from_s)


class WorkerTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "media"
        self.workers = []

    def tearDown(self):
        for w in self.workers:
            w.close(timeout_s=5)
        self._tmp.cleanup()

    def worker(self, live=True, root=None, **kw) -> MediaWorker:
        w = MediaWorker(cfg(**kw), root or self.root, live=live)
        self.workers.append(w)
        return w

    def final(self, results):
        finals = [r for r in results if r.state is not MediaState.GENERATING]
        self.assertEqual(len(finals), 1, results)
        return finals[0]


class ClipTests(WorkerTestBase):
    def run_clip(self, path, t_s, pre=10.0, post=20.0, keep_s=10.0, live=True, lead_s=0.2, **kw):
        w = self.worker(live=live, **kw)
        ch = FakeChannel(w, keep_s=keep_s)
        ch.segment(path)
        w.start()
        packets = ring_packets(path)
        cut = split_at(packets, t_s + lead_s)
        ch.feed(packets[:cut])
        self.assertTrue(w.request(clip_req(t_s, pre=pre, post=post)))
        results = until(w, [], generating)
        ch.feed(packets[cut:])
        return w, wait_results(w, 1, results=results)

    def check_clip_file(self, path, rel, result):
        f = self.root / rel
        data = f.read_bytes()
        self.assertEqual(result.size_bytes, len(data))
        self.assertEqual(result.sha256, hashlib.sha256(data).hexdigest())
        info = read_clip(f)
        self.assertEqual(info["audio_streams"], 0)
        self.assertEqual(len(info["frames"]), len(info["packets"]))
        self.assertTrue(info["frames"][0][1])
        dts = [d for _, d, _ in info["packets"]]
        self.assertEqual(dts, sorted(set(dts)))
        return info

    def test_complete_clip_covers_the_window(self):
        w, results = self.run_clip(H264_2M, 20.0)
        self.assertEqual([r.state for r in results], [MediaState.GENERATING, MediaState.COMPLETE])
        gen, done = results
        self.assertEqual(gen.start_t, 10.0)
        self.assertIsNone(gen.end_t)
        # P2D-12: the GOP known at the clip start and whether the shortfall stays within it
        self.assertEqual(gen.detail, {"requested_start_t": 10.0, "requested_end_t": 40.0, "shortfall_s": 0.0,
                                      "gop_s": 2.0, "preroll_within_gop": True})
        self.assertEqual((done.start_t, done.end_t), (10.0, 40.0))  # within +-1 GOP (here exact: 2 s GOP)
        self.assertEqual(done.detail["packets"], 750)
        self.assertEqual(done.detail["keyframes"], 15)
        info = self.check_clip_file(H264_2M, "cam0/ev1_clip.mp4", done)
        self.assertEqual(len(info["frames"]), 750)
        self.assertEqual(w.counters.clips_complete, 1)
        self.assertGreater(w.counters.clip_cpu_ms_sum, 0.0)

    def test_ibbp_looped_and_h265(self):
        for src, loops in ((IBBP, 4), (H265, 1)):
            with self.subTest(src=src.name):
                w = self.worker()
                ch = FakeChannel(w, keep_s=10)
                ch.segment(src)
                w.start()
                packets = ring_packets(src, loops=loops)
                t_s = 12.0
                cut = split_at(packets, t_s + 0.2)
                ch.feed(packets[:cut])
                rel = f"cam0/{src.stem}.mp4"
                w.request(clip_req(t_s, rel=rel, pre=6.0, post=10.0))
                results = until(w, [], generating)
                ch.feed(packets[cut:])
                results = wait_results(w, 1, results=results)
                done = self.final(results)
                self.assertEqual(done.state, MediaState.COMPLETE, done)
                self.assertLessEqual(abs(done.start_t - 6.0), 2.0)
                self.assertLessEqual(abs(done.end_t - 22.0), 2.0)
                info = self.check_clip_file(src, rel, done)
                self.assertEqual(len(info["frames"]), done.detail["packets"])

    def test_preroll_and_postroll_join_without_gap_or_duplicate(self):
        # Requests at several ingest positions; the copy/buffer hand-over must never lose or repeat a packet.
        for lead in (0.0, 0.2, 1.0, 5.0):
            with self.subTest(lead=lead):
                w, results = self.run_clip(H264_2M, 20.0, pre=4.0, post=4.0, keep_s=20.0, lead_s=lead)
                done = self.final(results)
                self.assertEqual(done.state, MediaState.COMPLETE)
                info = read_clip(self.root / "cam0/ev1_clip.mp4")
                pts = [p for p, _ in info["frames"]]
                self.assertEqual(len(pts), 200)  # 16.0 .. 23.96 s
                self.assertEqual(pts, list(range(pts[0], pts[0] + 200 * 512, 512)))

    def test_concurrent_feed_while_requesting(self):
        # A real channel thread keeps pushing while the media thread copies the ring.
        w = self.worker()
        ch = FakeChannel(w, keep_s=20)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        cut = split_at(packets, 15.0)
        ch.feed(packets[:cut])
        feeder = threading.Thread(target=ch.feed, args=(packets[cut:], 0.0005))
        feeder.start()
        time.sleep(0.05)
        self.assertTrue(w.request(clip_req(14.0, pre=6.0, post=12.0)))
        feeder.join(60)
        done = self.final(wait_results(w, 1))
        self.assertEqual(done.state, MediaState.COMPLETE, done)
        pts = [p for p, _ in read_clip(self.root / "cam0/ev1_clip.mp4")["frames"]]
        self.assertEqual(pts, list(range(pts[0], pts[0] + len(pts) * 512, 512)))
        self.assertEqual(len(pts), 450)  # 8.0 .. 25.96 s

    def test_truncated_when_the_stream_ends(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=10)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        ch.feed(packets[:split_at(packets, 20.2)])
        w.request(clip_req(20.0))
        results = until(w, [], generating)
        ch.feed(packets[split_at(packets, 20.2):split_at(packets, 30.0)])
        ch.end()
        results = wait_results(w, 1, results=results)
        self.assertEqual([r.state for r in results], [MediaState.GENERATING, MediaState.TRUNCATED])
        done = results[-1]
        self.assertEqual(done.detail["reason"], "stream ended")
        self.assertEqual((done.start_t, done.end_t), (10.0, 30.04))
        self.assertEqual(len(self.check_clip_file(H264_2M, "cam0/ev1_clip.mp4", done)["frames"]), 501)

    def test_request_after_the_stream_ended(self):
        w = self.worker(live=False)
        ch = FakeChannel(w, keep_s=60)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)[:split_at(ring_packets(H264_2M), 30.0)]
        ch.feed(packets)
        ch.end()
        w.request(clip_req(20.0))
        results = wait_results(w, 1)
        self.assertEqual([r.state for r in results], [MediaState.GENERATING, MediaState.TRUNCATED])
        self.assertEqual(results[-1].end_t, 30.04)

    def test_truncated_at_a_parameter_change(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=10)
        v0 = ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        cut = split_at(packets, 20.2)
        ch.feed(packets[:cut])
        w.request(clip_req(20.0))
        results = until(w, [], generating)
        ch.feed(packets[cut:split_at(packets, 25.0)])
        v1 = ch.segment(P30)  # camera came back at another rate / extradata
        self.assertEqual((v0, v1), (0, 1))
        ch.feed(with_version(ring_packets(P30, offset_s=25.0), v1)[:60])
        done = self.final(wait_results(w, 1, results=results))
        self.assertEqual(done.state, MediaState.TRUNCATED)
        self.assertEqual(done.detail["reason"], "stream parameters changed")
        self.assertEqual(done.end_t, 25.04)  # the last frame fed before the change is at 25.0 s
        info = self.check_clip_file(H264_2M, "cam0/ev1_clip.mp4", done)
        self.assertEqual(len(info["frames"]), 376)
        # The same parameters published again keep the version: a looped file continues.
        self.assertEqual(ch.registry.publish(demux(P30)[0]), 1)

    def test_truncated_at_a_timeline_jump(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=10)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        cut = split_at(packets, 20.2)
        ch.feed(packets[:cut])
        w.request(clip_req(20.0))
        results = until(w, [], generating)
        ch.feed(packets[cut:split_at(packets, 24.0)])
        ch.feed(ring_packets(H264_2M)[:50])  # timestamps restart at 0 (camera restart, same parameters)
        done = self.final(wait_results(w, 1, results=results))
        self.assertEqual((done.state, done.detail["reason"]), (MediaState.TRUNCATED, "timeline discontinuity"))

    def test_shortfall_when_the_ring_is_short(self):
        w, results = self.run_clip(H264_2M, 20.0, keep_s=4.0)
        gen, done = results
        self.assertEqual(done.state, MediaState.COMPLETE)
        self.assertEqual(gen.start_t, 16.0)  # oldest keyframe in a 4 s ring
        self.assertEqual(done.detail["shortfall_s"], 6.0)
        # P2D-12: 6 s were evicted from the ring, more than one 2 s GOP: a ring too short
        self.assertEqual((done.detail["gop_s"], done.detail["preroll_within_gop"]), (2.0, False))
        self.assertEqual(w.counters.preroll_shortfalls, 1)
        self.assertEqual(w.counters.preroll_shortfalls_stream_start, 0)

    def test_no_keyframe_in_ring_fails(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=10)
        ch.segment(H264_2M)
        w.start()
        w.request(clip_req(20.0))
        done = self.final(wait_results(w, 1))
        self.assertEqual(done.state, MediaState.FAILED)
        self.assertIn("no keyframe", done.error)
        self.assertFalse((self.root / "cam0/ev1_clip.mp4").exists())

    def test_stale_requests_after_a_restart_or_eviction_fail(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=10)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        ch.feed(packets)  # ring holds [48, 60)
        w.request(clip_req(5.0, rel="cam0/old.mp4", pre=2.0, post=2.0))  # window [3, 7] evicted long ago
        results = wait_results(w, 1)
        ch.ring.clear()  # an RTSP reconnect: the new session starts near 0 again
        ch.feed(packets[:150])
        w.request(clip_req(40.0, rel="cam0/stale.mp4"))  # alarm of the old session, handled after the reconnect
        results = wait_results(w, 2, results=results)
        by = {r.rel_path: r for r in results}
        self.assertEqual(by["cam0/old.mp4"].error, "clip window no longer in the packet ring")
        self.assertEqual(by["cam0/stale.mp4"].error, "request time not in the packet ring (stream restarted)")
        self.assertEqual({r.state for r in results}, {MediaState.FAILED})
        self.assertFalse(list(self.root.rglob("*.mp4")))

    def test_overlapping_clips_limit(self):
        w = self.worker(max_active_clips_per_channel=1)
        ch = FakeChannel(w, keep_s=10)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        ch.feed(packets[:split_at(packets, 25.2)])
        w.request(clip_req(20.0, rel="cam0/a.mp4", pre=4.0))
        w.request(clip_req(25.0, rel="cam0/b.mp4", pre=4.0))
        results = until(w, [], lambda rs: generating(rs) and any(r.state is MediaState.SKIPPED for r in rs))
        ch.feed(packets[split_at(packets, 25.2):split_at(packets, 41.2)])
        w.request(clip_req(41.0, rel="cam0/c.mp4", pre=2.0, post=2.0))
        results = until(w, results, lambda rs: sum(r.state is MediaState.GENERATING for r in rs) == 2)
        ch.feed(packets[split_at(packets, 41.2):])
        results = wait_results(w, 3, results=results)
        by = {r.rel_path: r for r in results if r.state is not MediaState.GENERATING}
        self.assertEqual(by["cam0/b.mp4"].state, MediaState.SKIPPED)
        self.assertEqual(by["cam0/b.mp4"].detail["reason"], "too many overlapping clips on the channel")
        self.assertEqual((by["cam0/a.mp4"].state, by["cam0/c.mp4"].state), (MediaState.COMPLETE,) * 2)
        self.assertEqual(w.counters.skipped_overlap, 1)


class DeterminismTests(WorkerTestBase):
    def scenario(self, root, early: bool, src=H264_2M, loops=1):
        w = self.worker(live=False, root=root)
        ch = FakeChannel(w, keep_s=60)
        ch.segment(src)
        w.start()
        packets = ring_packets(src, loops=loops)
        if early:  # requests handled while ingest is at t_s: the post-roll comes live through tap
            cut = split_at(packets, 20.0)
            ch.feed(packets[:cut])
            w.request(snap_req(20.0, round(20.0 * 12800)))
            w.request(clip_req(20.0))
            time.sleep(0.05)
            ch.feed(packets[cut:])
            ch.end()
        else:  # requests handled after the whole stream was read
            ch.feed(packets)
            ch.end()
            w.request(snap_req(20.0, round(20.0 * 12800)))
            w.request(clip_req(20.0))
        results = wait_results(w, 2)
        w.close()
        out = sorted((r.request_id, r.state.value, r.size_bytes, r.sha256, r.start_t, r.end_t, sorted(r.detail.items()),
                      r.error) for r in results)
        files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()
                 and not p.name.startswith(".")}
        return out, files

    def test_same_results_and_bytes_whatever_the_timing(self):
        # 60 s IPPP: the clip completes; looped IBBP (32 s): the clip is truncated at the end of the input.
        for src, loops, clip_state in ((H264_2M, 1, "complete"), (IBBP, 4, "truncated")):
            with self.subTest(src=src.name):
                a = self.scenario(Path(self._tmp.name) / f"a_{src.stem}", early=True, src=src, loops=loops)
                b = self.scenario(Path(self._tmp.name) / f"b_{src.stem}", early=False, src=src, loops=loops)
                self.assertEqual(a[0], b[0])
                self.assertEqual(a[1], b[1])
                # the worker made the media root, so it holds the empty legal hold file too (P2D-11)
                self.assertEqual(sorted(a[1]), ["cam0/ev1_clip.mp4", "cam0/ev1_snapshot.jpg", "legal_hold.json"])
                states = {s[0].rsplit(":", 1)[-1] + "/" + s[1] for s in a[0]}
                self.assertEqual(states, {"clip/generating", f"clip/{clip_state}", "snap/complete"})
                self.assertEqual(MediaIndex(Path(self._tmp.name) / f"a_{src.stem}").load(), {})  # no index in video mode


class SnapshotWorkerTests(WorkerTestBase):
    def test_snapshot_complete_and_indexed(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=10)
        ch.segment(IPPP)
        w.start()
        ch.feed(ring_packets(IPPP))
        t = 3.96
        self.assertTrue(w.request(snap_req(t, round(t * 12800))))
        done = self.final(wait_results(w, 1))
        self.assertEqual(done.state, MediaState.COMPLETE, done)
        self.assertEqual((done.start_t, done.end_t), (t, t))
        self.assertTrue(done.detail["exact"])
        self.assertEqual(done.detail["frames_decoded"], 50)
        self.assertEqual((done.detail["width"], done.detail["height"]), (1280, 720))
        data = (self.root / "cam0/ev1_snapshot.jpg").read_bytes()
        self.assertEqual(done.sha256, hashlib.sha256(data).hexdigest())
        with av.open(io.BytesIO(data)) as c:
            f = next(c.decode(video=0))
            self.assertEqual((f.width, f.height), (1280, 720))
        entry = MediaIndex(self.root).load()["cam0/ev1_snapshot.jpg"]
        self.assertEqual((entry["kind"], entry["state"], entry["sha256"]), ("snapshot", "complete", done.sha256))
        self.assertIsInstance(entry["created_ns"], int)
        self.assertEqual(w.counters.snapshots_complete, 1)
        self.assertGreater(w.counters.snapshot_cpu_ms_max, 0.0)
        self.assertEqual([p.name for p in (self.root / "cam0").iterdir()], ["ev1_snapshot.jpg"])  # no temp file

    def test_target_gone_from_the_ring(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=10)
        ch.segment(H264_2M)
        w.start()
        ch.feed(ring_packets(H264_2M))  # ring holds [48, 60)
        w.request(snap_req(5.0, 64000))
        done = self.final(wait_results(w, 1))
        self.assertEqual(done.state, MediaState.FAILED)
        self.assertEqual(done.error, "target no longer in the packet ring")
        self.assertFalse((self.root / "cam0/ev1_snapshot.jpg").exists())

    def test_snapshot_uses_the_parameters_of_its_segment(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=30)
        ch.segment(IPPP)
        v1 = ch.segment(P30)
        w.start()
        ch.feed(with_version(ring_packets(P30, offset_s=0.0), v1))
        t = 61440 / 15360  # a frame of the 30 fps clip
        w.request(snap_req(t, 61440 + 1))  # pts not present: last frame at or before
        done = self.final(wait_results(w, 1))
        self.assertEqual(done.state, MediaState.COMPLETE, done)
        self.assertFalse(done.detail["exact"])
        self.assertAlmostEqual(done.detail["frame_t"], t)


class RefusalAndStorageTests(WorkerTestBase):
    def test_queue_full_unknown_channel_disabled_kind(self):
        w = self.worker(queue_size=2)  # not started: nothing drains the queue
        FakeChannel(w)
        self.assertTrue(w.request(clip_req(1.0, rel="cam0/a.mp4")))
        self.assertTrue(w.request(clip_req(2.0, rel="cam0/b.mp4")))
        self.assertFalse(w.request(clip_req(3.0, rel="cam0/c.mp4")))
        self.assertFalse(w.request(clip_req(3.0, ch=5)))
        self.assertFalse(w.request(clip_req(3.0, cid="other")))
        self.assertEqual((w.counters.refused_full, w.counters.refused_unknown_channel), (1, 2))
        off = self.worker(snapshot=False)
        FakeChannel(off)
        self.assertFalse(off.request(snap_req(1.0, 1)))
        self.assertEqual(off.counters.refused_disabled, 1)
        w.close()
        self.assertEqual([r.state for r in w.poll_results()], [MediaState.SKIPPED] * 2)
        self.assertFalse(w.request(clip_req(1.0)))  # closed

    def test_watermark_skips(self):
        w = self.worker(min_free_mb=1e9)
        ch = FakeChannel(w)
        ch.segment(IPPP)
        w.start()
        ch.feed(ring_packets(IPPP))
        w.request(snap_req(3.0, 38400))
        done = self.final(wait_results(w, 1))
        self.assertEqual(done.state, MediaState.SKIPPED)
        self.assertEqual(done.detail["reason"], "disk below watermark")
        self.assertEqual(w.counters.skipped_watermark, 1)
        self.assertFalse((self.root / "cam0").exists())

    def test_invalid_paths_fail(self):
        w = self.worker()
        ch = FakeChannel(w)
        ch.segment(IPPP)
        w.start()
        ch.feed(ring_packets(IPPP))
        bad = ["../escape.mp4", "/abs/x.mp4", "cam0/.hidden.mp4", "cam0/x.txt", "cam0\\x.mp4", ""]
        for i, rel in enumerate(bad):
            w.request(clip_req(4.0, rel=rel, rid=f"r{i}", pre=1, post=1))
        w.request(clip_req(float("nan"), rel="cam0/nan.mp4", rid="nan"))
        w.request(clip_req(4.0, rel="cam0/inf.mp4", rid="inf", post=float("inf")))
        results = wait_results(w, len(bad) + 2)
        self.assertEqual({r.error for r in results if r.request_id in ("nan", "inf")}, {"invalid request times"})
        self.assertTrue(all(r.state is MediaState.FAILED for r in results), results)
        self.assertFalse((Path(self._tmp.name) / "escape.mp4").exists())

    def test_enospc_while_writing_a_clip_leaves_no_file(self):
        # 1.5 MB: the disk fills during the pre-roll (FAILED only); 4 MB: during the live post-roll
        # (GENERATING, then FAILED). Either way the file is removed.
        original = clip_mod._HashingFile.write
        for limit, states in ((1_500_000, [MediaState.FAILED]), (4_000_000, [MediaState.GENERATING, MediaState.FAILED])):
            with self.subTest(limit=limit):
                written = {"n": 0}

                def failing_write(self_, data, limit=limit, written=written):
                    written["n"] += len(data)
                    if written["n"] > limit:
                        raise OSError(errno.ENOSPC, "No space left on device")
                    return original(self_, data)

                clip_mod._HashingFile.write = failing_write
                try:
                    w = self.worker(root=self.root / str(limit))
                    ch = FakeChannel(w, keep_s=10)
                    ch.segment(H264_2M)
                    w.start()
                    packets = ring_packets(H264_2M)
                    ch.feed(packets[:split_at(packets, 20.2)])
                    w.request(clip_req(20.0))
                    results = until(w, [], bool)
                    ch.feed(packets[split_at(packets, 20.2):])
                    results = wait_results(w, 1, results=results)
                finally:
                    clip_mod._HashingFile.write = original
                self.assertEqual([r.state for r in results], states)
                done = results[-1]
                self.assertIn("No space left on device", done.error)
                self.assertNotIn(str(self.root), done.error)
                self.assertFalse((self.root / str(limit) / "cam0/ev1_clip.mp4").exists())
                self.assertEqual(w.counters.partial_files_left, 0)
                self.assertEqual(w.counters.clips_failed, 1)

    def test_enospc_while_writing_a_snapshot_leaves_no_file(self):
        original = storage_mod._write_all

        def failing(fd, data):
            raise OSError(errno.ENOSPC, "No space left on device")

        storage_mod._write_all = failing
        try:
            w = self.worker()
            ch = FakeChannel(w)
            ch.segment(IPPP)
            w.start()
            ch.feed(ring_packets(IPPP))
            w.request(snap_req(3.0, 38400))
            results = wait_results(w, 1)
        finally:
            storage_mod._write_all = original
        done = self.final(results)
        self.assertEqual(done.state, MediaState.FAILED)
        self.assertIn("No space left on device", done.error)
        self.assertEqual(list((self.root / "cam0").iterdir()), [])  # neither the file nor its temp file

    def test_index_survives_append_failure(self):
        w = self.worker()
        ch = FakeChannel(w)
        ch.segment(IPPP)
        w.start()
        ch.feed(ring_packets(IPPP))
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / INDEX_NAME).mkdir()  # appends fail: the media still counts as written
        w.request(snap_req(3.0, 38400))
        done = self.final(wait_results(w, 1))
        self.assertEqual(done.state, MediaState.COMPLETE)


class ThreadingTests(WorkerTestBase):
    def test_tap_fast_path_cost(self):
        w = self.worker()
        ch = FakeChannel(w)
        p = ring_packets(IPPP)[0]
        n = 200_000
        t0 = time.perf_counter()
        for _ in range(n):
            w.tap(0, p, 0)
        per_ns = (time.perf_counter() - t0) / n * 1e9
        t0 = time.perf_counter()
        for _ in range(n):
            w.tap(7, p, 0)  # unknown channel
        unknown_ns = (time.perf_counter() - t0) / n * 1e9
        print(f"\ntap without an active clip: {per_ns:.0f} ns per call (unknown channel {unknown_ns:.0f} ns)")
        self.assertLess(per_ns, 2000)
        self.assertIsNotNone(ch)

    def test_live_overflow_truncates_and_never_blocks_the_channel(self):
        w = self.worker(clip_buffer_packets=16)
        ring = BlockingRing(keep_s=10)
        ch = FakeChannel(w, ring=ring)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        cut = split_at(packets, 20.2)
        ch.feed(packets[:cut])
        w.request(clip_req(20.0))
        gen = []
        while not gen:
            gen = w.poll_results()
            time.sleep(0.005)
        ring.hold.clear()  # the next copy (a snapshot) holds the media thread
        ring.entered.clear()
        w.request(snap_req(20.0, 256000))
        self.assertTrue(ring.entered.wait(5))
        t0 = time.perf_counter()
        ch.feed(packets[cut:cut + 200])
        feed_ms = (time.perf_counter() - t0) * 1000
        ring.hold.set()
        results = gen + wait_results(w, 2)
        clip = next(r for r in results if r.kind is MediaKind.CLIP and r.state is not MediaState.GENERATING)
        self.assertEqual((clip.state, clip.detail["reason"]), (MediaState.TRUNCATED, "clip buffer overflow"))
        self.assertEqual(w.counters.buffer_overflows, 1)
        self.assertLess(feed_ms, 200.0)  # 200 taps with a full buffer: no waiting
        self.assertEqual(len(read_clip(self.root / "cam0/ev1_clip.mp4")["frames"]), clip.detail["packets"])

    def test_video_mode_backpressure_instead_of_loss(self):
        # In video-clock mode request() copies the ring on the caller's thread, so the media thread is
        # held in the first snapshot's disk write instead of in a ring copy.
        w = self.worker(live=False, clip_buffer_packets=16, queue_size=1)
        ch = FakeChannel(w, keep_s=60)
        ch.segment(H264_2M)
        gate, inside = threading.Event(), threading.Event()
        write_atomic = w.store.write_atomic

        def held_write(path, data):
            inside.set()
            gate.wait(30)
            return write_atomic(path, data)

        w.store.write_atomic = held_write
        w.start()
        packets = ring_packets(H264_2M)
        cut = split_at(packets, 20.0)
        ch.feed(packets[:cut])
        w.request(clip_req(20.0))
        gen = []
        while not gen:
            gen = w.poll_results()
            time.sleep(0.005)
        w.request(snap_req(20.0, 256000, rel="cam0/s1.jpg"))
        self.assertTrue(inside.wait(5))
        self.assertTrue(w.request(snap_req(20.0, 256000, rel="cam0/s2.jpg")))  # fills the queue (size 1)
        blocked = threading.Thread(target=lambda: w.request(snap_req(20.0, 256000, rel="cam0/s3.jpg")))
        feeder = threading.Thread(target=ch.feed, args=(packets[cut:],))
        blocked.start()
        feeder.start()
        time.sleep(0.3)
        self.assertTrue(blocked.is_alive(), "request() waits for queue space in video-clock mode")
        self.assertTrue(feeder.is_alive(), "tap() waits for buffer space in video-clock mode")
        gate.set()
        blocked.join(10)
        feeder.join(30)
        results = gen + wait_results(w, 4)
        clip = next(r for r in results if r.kind is MediaKind.CLIP and r.state is not MediaState.GENERATING)
        self.assertEqual(clip.state, MediaState.COMPLETE)
        self.assertEqual(w.counters.buffer_overflows + w.counters.refused_full, 0)
        self.assertEqual(sum(r.state is MediaState.COMPLETE for r in results), 4)

    def test_close_truncates_recording_clips(self):
        w = self.worker()
        ch = FakeChannel(w, keep_s=10)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        ch.feed(packets[:split_at(packets, 20.2)])
        w.request(clip_req(20.0))
        time.sleep(0.1)
        w.close()
        results = w.poll_results()
        self.assertEqual([r.state for r in results], [MediaState.GENERATING, MediaState.TRUNCATED])
        self.assertEqual(results[-1].detail["reason"], "shutdown")
        self.assertTrue((self.root / "cam0/ev1_clip.mp4").exists())
        ch.feed(packets[split_at(packets, 20.2):split_at(packets, 21.0)])  # taps after close are harmless

    def test_results_dataclasses_round_trip(self):
        w = self.worker()
        ch = FakeChannel(w)
        ch.segment(IPPP)
        w.start()
        ch.feed(ring_packets(IPPP))
        w.request(snap_req(3.0, 38400))
        done = self.final(wait_results(w, 1))
        from qsentry.common.event_types import MediaResult
        self.assertEqual(MediaResult.from_json(done.to_json()), done)
        self.assertEqual(dataclasses.asdict(done)["state"], MediaState.COMPLETE)


class ClipWindowBoundsTests(WorkerTestBase):
    """P2R-84: the end rule for B-frames and the segment bounds of the pre-roll search, with ingest
    ahead of the request (video-clock mode)."""

    def run_video(self, segments, t_s, pre, post):
        """``segments``: (clip, packets) fed in order, each as its own parameter version."""
        w = self.worker(live=False)
        ch = FakeChannel(w, keep_s=30.0)
        packets = []
        for src, pk in segments:
            packets += with_version(pk, ch.segment(src))
        w.start()
        ch.feed(packets)
        self.assertTrue(w.request(clip_req(t_s, pre=pre, post=post)))
        ch.end()
        return self.final(wait_results(w, 1, timeout_s=60))

    def test_b_frame_clip_keeps_every_frame_shown_before_the_end(self):
        # The end is the first packet whose decode time reaches t + post: with B-frames a packet
        # decoded before the end can be shown after a later one, and every frame shown before the
        # end is kept (here the B-frame at 5.08 s, decoded after the P-frame at 5.16 s).
        done = self.run_video([(IBBP, ring_packets(IBBP))], 4.0, 2.0, 1.1)
        self.assertEqual(done.state, MediaState.COMPLETE, done)
        self.assertEqual(done.start_t, 2.0)
        params, _ = demux(IBBP)
        tb = float(params.time_base)
        info = read_clip(self.root / "cam0/ev1_clip.mp4")
        pts = sorted(p for p, _ in info["frames"])
        shown = {round(done.start_t + (p - pts[0]) * float(info["time_base"]), 4) for p in pts}
        want = {round(p.pts * tb, 4) for p in ring_packets(IBBP) if 2.0 - 1e-9 <= p.pts * tb < 5.1 - 1e-9}
        self.assertEqual(len(want), 78)
        self.assertEqual(sorted(want - shown), [])  # 5.08 is missing when the end goes by pts

    def test_preroll_search_stays_in_the_segment_of_t(self):
        # A later parameter version (8 s on) is in the ring already: the pre-roll of t = 5 is
        # searched in the version that holds t, not in the newest one.
        done = self.run_video([(IPPP, ring_packets(IPPP)), (P30, ring_packets(P30, offset_s=8.0))], 5.0, 2.0, 2.0)
        self.assertEqual(done.state, MediaState.COMPLETE, done)
        self.assertEqual((done.start_t, done.end_t), (2.0, 7.0))
        self.assertEqual(done.detail["packets"], 125)

    def test_keyframeless_segment_of_t_fails(self):
        # The version that holds t = 12 has no keyframe: the clip is FAILED, never cut from the
        # next version (which starts at 16 s, after the alarm).
        middle = [dataclasses.replace(p, keyframe=False) for p in ring_packets(P30, offset_s=8.0)]
        done = self.run_video([(IPPP, ring_packets(IPPP)), (P30, middle), (IPPP, ring_packets(IPPP, offset_s=16.0))],
                              12.0, 2.0, 8.0)
        self.assertEqual(done.state, MediaState.FAILED, done)
        self.assertEqual(done.error, "no keyframe with a timestamp in the packet ring")
        self.assertFalse((self.root / "cam0/ev1_clip.mp4").exists())


if __name__ == "__main__":
    unittest.main()
