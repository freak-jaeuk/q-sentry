"""P2R-38: damaged mp4 (AVCC) input.

* One packet whose NAL length runs past its end (a damaged P-frame, or the partial last packet of a
  cut file) made ClipWriter raise, so the whole clip ended FAILED and its file was deleted. Such a
  packet is now skipped and counted (``detail.malformed_packets``, K05); a stream that ends after it
  gives TRUNCATED "stream ended" (16장).
* A damaged packet that the demuxer flags as a keyframe became the snapshot's decode start and the
  snapshot FAILED ("no decodable frame"), although the keyframe before it decodes the target. The
  snapshot is now retried once from the keyframe before.
"""

import dataclasses
import hashlib
import tempfile
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import IPPP, P30, FakeChannel, demux, read_clip, ring_packets, wait_results, \
    with_version
from tests.unit.test_media_worker import WorkerTestBase, clip_req, snap_req, split_at, until
from qsentry.common.event_types import MEDIA_LINE_DETAIL_KEYS, MediaState
from qsentry.media.clip import ClipError, ClipWriter
from qsentry.media.snapshot import NoDecodableFrame, SnapshotError, decode_frame


def cut(p):
    """The packet's first half: its last NAL length runs past the end."""
    return dataclasses.replace(p, data=p.data[:len(p.data) // 2])


def garbage(n: int, seed: int) -> bytes:
    out = b""
    i = 0
    while len(out) < n:
        out += hashlib.sha256(f"{seed}:{i}".encode()).digest()
        i += 1
    return out[:n]


def fake_keyframe(p, seed=0):
    """Garbage behind the first NAL length, starting like an IDR slice (the demuxer then flags it as
    a keyframe): a well-formed but undecodable packet."""
    body = bytearray(garbage(len(p.data) - 4, seed))
    body[0] = 0x65
    return dataclasses.replace(p, data=p.data[:4] + bytes(body), keyframe=True)


def damaged_gop(packets, first=70, n=3):
    """Packets ``first``..``first + n - 1`` damaged as in a corrupted file region, the first flagged
    as a keyframe (people clip: 2.8 s, inside the GOP of the real keyframe at 2.0 s)."""
    out = list(packets)
    for k in range(first, first + n):
        if k == first:
            out[k] = fake_keyframe(out[k], k)
        else:
            out[k] = dataclasses.replace(out[k], data=out[k].data[:4] + garbage(len(out[k].data) - 4, k))
    return out


class ClipWriterTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_malformed_packet_is_skipped(self):
        params, _ = demux(IPPP)
        packets = ring_packets(IPPP)[50:150]  # 2.0 .. 5.96 s
        packets[20] = cut(packets[20])
        path = self.dir / "c.mp4"
        w = ClipWriter(path, params, step_ticks=512, fsync=False)
        written = [w.write(p) for p in packets]
        w.finish()
        self.assertEqual(written.count(False), 1)
        self.assertFalse(written[20])
        self.assertEqual((w.malformed, w.packets, w.keyframes), (1, 99, 2))
        info = read_clip(path)
        self.assertEqual(len(info["packets"]), 99)
        self.assertEqual(len(info["frames"]), 99)
        dts = [d for _, d, _ in info["packets"]]
        self.assertEqual(dts, sorted(set(dts)))

    def test_skipped_keyframe_changes_no_state(self):
        # A malformed keyframe after the first is skipped like any packet: it does not count, and
        # the next packets are written as before.
        params, _ = demux(IPPP)
        packets = ring_packets(IPPP)[50:150]
        packets[50] = cut(packets[50])  # the keyframe at 4.0 s
        w = ClipWriter(self.dir / "k.mp4", params, step_ticks=512, fsync=False)
        written = [w.write(p) for p in packets]
        w.finish()
        self.assertEqual((written.count(False), w.malformed, w.keyframes, w.packets), (1, 1, 1, 99))

    def test_malformed_first_keyframe_fails_the_clip(self):
        params, _ = demux(IPPP)
        packets = ring_packets(IPPP)[50:60]
        path = self.dir / "bad.mp4"
        w = ClipWriter(path, params, step_ticks=512, fsync=False)
        with self.assertRaisesRegex(ClipError, "malformed packet: NAL length past the end"):
            w.write(cut(packets[0]))
        self.assertEqual(w.malformed, 0)
        self.assertTrue(w.abort())
        self.assertFalse(path.exists())


class ClipWorkerTests(WorkerTestBase):
    def run_clip(self, packets, t_s, pre, post, live=True):
        w = self.worker(live=live)
        ch = FakeChannel(w, keep_s=20.0)
        ch.segment(IPPP)
        w.start()
        at = split_at(packets, t_s + 0.2) if any(p.pts_s > t_s + 0.2 for p in packets) else len(packets)
        ch.feed(packets[:at])
        self.assertTrue(w.request(clip_req(t_s, pre=pre, post=post)))
        results = until(w, [], bool)
        ch.feed(packets[at:])
        ch.end()
        return w, wait_results(w, 1, results=results)

    def test_damaged_p_frame_keeps_the_clip(self):
        for live in (True, False):
            with self.subTest(live=live):
                packets = ring_packets(IPPP)
                packets[120] = cut(packets[120])  # the P-frame at 4.8 s, inside [1, 6)
                w, results = self.run_clip(packets, 3.0, 2.0, 3.0, live=live)
                done = self.final(results)
                self.assertEqual(done.state, MediaState.COMPLETE, done)
                self.assertEqual((done.start_t, done.end_t), (0.0, 6.0))
                self.assertEqual(done.detail["malformed_packets"], 1)
                self.assertIn("malformed_packets", MEDIA_LINE_DETAIL_KEYS)  # copied into the media line
                self.assertEqual(done.detail["packets"], 149)
                f = self.root / "cam0/ev1_clip.mp4"
                info = read_clip(f)
                self.assertEqual(len(info["frames"]), 149)
                self.assertEqual(done.size_bytes, f.stat().st_size)
                self.assertEqual(w.counters.clips_failed, 0)
                w.close()
                f.unlink()

    def test_partial_last_packet_then_stream_end_is_truncated(self):
        # A file cut inside the keyframe at 4.0 s: its last packet is partial, then the stream ends.
        packets = ring_packets(IPPP)[:101]
        packets[100] = cut(packets[100])
        w, results = self.run_clip(packets, 3.0, 2.0, 3.0)
        done = self.final(results)
        self.assertEqual((done.state, done.detail["reason"]), (MediaState.TRUNCATED, "stream ended"))
        self.assertEqual((done.start_t, done.end_t), (0.0, 4.0))
        self.assertEqual((done.detail["malformed_packets"], done.detail["packets"]), (1, 100))
        self.assertEqual(len(read_clip(self.root / "cam0/ev1_clip.mp4")["frames"]), 100)

    def test_clean_clip_has_no_malformed_key(self):
        w, results = self.run_clip(ring_packets(IPPP), 3.0, 2.0, 3.0)
        done = self.final(results)
        self.assertEqual(done.state, MediaState.COMPLETE)
        self.assertNotIn("malformed_packets", done.detail)


class SnapshotRetryTests(WorkerTestBase):
    TARGET = 3.2  # 0.4 s after the fake keyframe at 2.8 s

    def snapshot(self, packets, live=True, versions=None):
        w = self.worker(live=live)
        ch = FakeChannel(w, keep_s=20.0)
        ch.segment(IPPP)
        if versions:
            ch.segment(versions)
        w.start()
        ch.feed(packets)
        target = next(p for p in packets if p.pts_s is not None and abs(p.pts_s - self.TARGET) < 1e-6)
        self.assertTrue(w.request(snap_req(self.TARGET, target.pts)))
        return w, self.final(wait_results(w, 1))

    def test_decode_from_the_fake_keyframe_fails(self):
        # The defect the retry works around: the copy starts at the fake keyframe.
        params, _ = demux(IPPP)
        packets = damaged_gop(ring_packets(IPPP))
        with self.assertRaises(NoDecodableFrame):
            decode_frame(packets[70:], params, target_pts=packets[80].pts, target_s=self.TARGET)
        self.assertTrue(issubclass(NoDecodableFrame, SnapshotError))
        frame = decode_frame(packets[50:], params, target_pts=packets[80].pts, target_s=self.TARGET)
        self.assertTrue(frame.exact)

    def test_fake_keyframe_before_the_target_still_gives_the_snapshot(self):
        for live in (True, False):
            with self.subTest(live=live):
                w, done = self.snapshot(damaged_gop(ring_packets(IPPP)), live=live)
                self.assertEqual(done.state, MediaState.COMPLETE, done)
                self.assertEqual((done.start_t, done.detail["frame_t"]), (self.TARGET, self.TARGET))
                self.assertTrue(done.detail["exact"])
                self.assertEqual(done.detail["keyframe_t"], 2.0)  # decoded from the keyframe before
                self.assertGreaterEqual(done.detail["decode_errors"], 1)
                self.assertEqual(w.counters.snapshots_complete, 1)
                w.close()
                (self.root / "cam0/ev1_snapshot.jpg").unlink()

    def test_retry_needs_a_keyframe_before_in_the_ring(self):
        w, done = self.snapshot(damaged_gop(ring_packets(IPPP))[70:])  # the fake keyframe is the oldest
        self.assertEqual(done.state, MediaState.FAILED)
        self.assertTrue(done.error.startswith("no decodable frame at or before the target"), done.error)

    def test_retry_stays_in_the_segment(self):
        # The keyframe before belongs to other stream parameters: decoding across that boundary
        # would give no frame of this segment, so the snapshot stays FAILED.
        damaged = damaged_gop(ring_packets(IPPP))
        packets = damaged[:70] + with_version(damaged[70:], 1)
        w, done = self.snapshot(packets, versions=P30)
        self.assertEqual(done.state, MediaState.FAILED)
        self.assertTrue(done.error.startswith("no decodable frame at or before the target"), done.error)

    def test_undamaged_snapshot_unchanged(self):
        w, done = self.snapshot(ring_packets(IPPP))
        self.assertEqual(done.state, MediaState.COMPLETE)
        self.assertEqual((done.detail["keyframe_t"], done.detail["frames_decoded"]), (2.0, 31))
        self.assertNotIn("decode_errors", done.detail)


if __name__ == "__main__":
    unittest.main()
