"""P2 fix round, media worker: clip start and clip end.

* P2R-08: a clip whose first keyframe is after the alarm time (pre-roll and alarm moment evicted, or
  a ring that holds a later timeline) was accepted and reported COMPLETE or TRUNCATED with error
  null, while the snapshot of the same alarm FAILED. It is FAILED now, like the snapshot. A partial
  pre-roll shortfall that still contains the alarm time stays COMPLETE with ``shortfall_s``
  (decision P2D-12).
* P2R-83: a live clip whose buffer overflowed and whose stream then ended before the media thread
  drained it was reported 'stream ended' with buffer_overflows 0.
"""

import tempfile
import threading
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import H264_2M, IPPP, FakeChannel, ring_packets, wait_results
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker

TB = 12800


def clip_req(t_s, pre=10.0, post=20.0, rid="ev:clip", rel="cam0/ev_clip.mp4"):
    return MediaRequest(rid, MediaKind.CLIP, "cam0", 0, "ev", t_s, round(t_s * TB), rel, pre_s=pre, post_s=post)


def snap_req(t_s):
    return MediaRequest("ev:snapshot", MediaKind.SNAPSHOT, "cam0", 0, "ev", t_s, round(t_s * TB),
                        "cam0/ev_snapshot.jpg", boxes=((10.0, 10.0, 200.0, 200.0),), labels=("person",))


def index_after(packets, t_s):
    return next(i for i, p in enumerate(packets) if p.pts_s is not None and p.pts_s > t_s)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "media"
        self.workers = []

    def tearDown(self):
        for w in self.workers:
            w.close(timeout_s=5)
        self._tmp.cleanup()

    def worker(self, **kw) -> MediaWorker:
        base = dict(min_free_mb=0.0, fsync=False)
        base.update(kw)
        w = MediaWorker(MediaConfig(**base), self.root, live=True)
        self.workers.append(w)
        return w

    def final(self, results, rid="ev:clip"):
        finals = [r for r in results if r.request_id == rid and r.state is not MediaState.GENERATING]
        self.assertEqual(len(finals), 1, results)
        return finals[0]


class ClipStartTests(Base):
    def late_clip(self, handled_at):
        """Live, ring 17 s as the pipeline sizes it (pre 10 + margin 5 + GOP 2): the alarm at 20 s
        requests a clip at ingest 20.2 s, and the media thread reaches it at ingest ``handled_at``."""
        w = self.worker()
        ch = FakeChannel(w, keep_s=17.0)
        ch.segment(H264_2M)
        packets = ring_packets(H264_2M)
        ch.feed(packets[:index_after(packets, 20.2)])
        self.assertTrue(w.request(clip_req(20.0)))
        ch.feed(packets[index_after(packets, 20.2):index_after(packets, handled_at)])
        w.start()
        results = wait_results(w, 1, timeout_s=20)
        if not any(r.state is not MediaState.GENERATING for r in results):
            ch.feed(packets[index_after(packets, handled_at):])
            results = wait_results(w, 1, results=results, timeout_s=20)
        return w, self.final(results)

    def test_c038_clip_without_the_alarm_moment_fails(self):
        w, done = self.late_clip(41.0)  # the ring starts at the 24 s keyframe: t_s 20 is gone
        self.assertEqual((done.state, done.error), (MediaState.FAILED, "alarm time no longer in the packet ring"))
        self.assertFalse((self.root / "cam0/ev_clip.mp4").exists())
        self.assertEqual(w.counters.clips_failed, 1)

    def test_partial_preroll_shortfall_still_contains_the_alarm(self):
        w, done = self.late_clip(33.0)  # oldest keyframe 16 s: 6 s short of t - pre, t_s still inside
        self.assertEqual((done.state, done.start_t, done.detail["shortfall_s"]), (MediaState.COMPLETE, 16.0, 6.0))
        # P2D-12: the 6 s were evicted (the stream began at 0 s), more than one 2 s GOP
        self.assertEqual((done.detail["gop_s"], done.detail["preroll_within_gop"]), (2.0, False))
        self.assertEqual((w.counters.preroll_shortfalls, w.counters.preroll_shortfalls_stream_start), (1, 0))

    def test_c038_clip_from_a_later_timeline_fails(self):
        # The people clip, then a 10 s gap (a forward jump: the ring resets) and the clip again from
        # 18 s; an alarm at 6.0 of the first pass requested without seq once ingest is past the jump.
        w = self.worker()
        ch = FakeChannel(w, keep_s=42.0)
        ch.segment(IPPP)
        w.start()
        ch.feed(ring_packets(IPPP) + ring_packets(IPPP, offset_s=18.0))
        self.assertEqual(ch.ring.timeline_resets, 1)
        self.assertTrue(w.request(clip_req(6.0, pre=10.0, post=20.0)))
        ch.end()
        done = self.final(wait_results(w, 1, timeout_s=10))
        self.assertEqual((done.state, done.error), (MediaState.FAILED, "alarm time no longer in the packet ring"))
        self.assertFalse((self.root / "cam0/ev_clip.mp4").exists())


class ClipEndTests(Base):
    def test_c039_overflow_then_stream_end_reports_the_overflow(self):
        w = self.worker(clip_buffer_packets=16)
        ch = FakeChannel(w, keep_s=17.0)
        ch.segment(H264_2M)
        gate, inside = threading.Event(), threading.Event()
        write_atomic = w.store.write_atomic

        def hung_write(path, data):  # the disk stalls on the snapshot write
            inside.set()
            gate.wait(30)
            return write_atomic(path, data)

        w.store.write_atomic = hung_write
        w.start()
        packets = ring_packets(H264_2M)
        cut = index_after(packets, 20.2)
        ch.feed(packets[:cut])
        self.assertTrue(w.request(clip_req(20.0, pre=2.0, post=20.0)))
        results, deadline = [], time.monotonic() + 10
        while not any(r.state is MediaState.GENERATING for r in results) and time.monotonic() < deadline:
            results += w.poll_results()
            time.sleep(0.005)
        self.assertTrue(w.request(snap_req(20.0)))
        self.assertTrue(inside.wait(10))  # the media thread is stuck in the snapshot write
        ch.feed(packets[cut:cut + 40])  # more than the clip buffer holds
        ch.end()  # the RTSP segment ends before the media thread drains the buffer
        gate.set()
        results = wait_results(w, 2, results=results, timeout_s=20)
        done = self.final(results)
        self.assertEqual((done.state, done.detail["reason"]), (MediaState.TRUNCATED, "clip buffer overflow"))
        self.assertEqual(w.counters.buffer_overflows, 1)


if __name__ == "__main__":
    unittest.main()
