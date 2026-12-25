"""P2 fix round, media worker and packet ring: timelines (generations).

* P2R-07 (contract K01): a request names its evidence sample (``MediaRequest.seq``); the ring knows
  the timeline generation of each marked sample and keeps closed timelines, so a request is cut
  from its own timeline whether ingest crossed a timestamp jump before or after the request was
  made or handled. Before the fix the timeline was read from the ring at request() and at handling,
  so the answer depended on the ingest lead (even a COMPLETE snapshot of another picture).
* P2R-23: in video-clock mode the ring copy is taken by request(), not when the media thread reaches
  the request, so a request that waits in the queue while ingest goes on gets the same media.
* P2R-19: clip windows carry their timeline; after a reconnect the old session's windows, and the
  windows of clips that ended FAILED, no longer make new clips SKIPPED.
"""

import dataclasses
import errno
import tempfile
import time
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.unit.test_media_helpers import H264_2M, IPPP, P30, FakeChannel, ring_packets, wait_results, with_version
from qsentry.common.event_types import MediaKind, MediaRequest, MediaState
from qsentry.ingest.packet_ring import PacketRing, RingPacket
from qsentry.media import clip as clip_mod
from qsentry.media.config import MediaConfig
from qsentry.media.worker import MediaWorker

TB = 12800  # time base of the people clips and of the synthetic 2 Mbps clip


def cfg(**kw) -> MediaConfig:
    base = dict(min_free_mb=0.0, fsync=False)
    base.update(kw)
    return MediaConfig(**base)


def snap_req(t_s, seq=None, rid="ev:snapshot", rel="cam0/ev_snapshot.jpg"):
    return MediaRequest(rid, MediaKind.SNAPSHOT, "cam0", 0, "ev", t_s, round(t_s * TB), rel,
                        boxes=((100.0, 100.0, 300.0, 500.0),), labels=("person",), seq=seq)


def clip_req(t_s, seq=None, rid="ev:clip", rel="cam0/ev_clip.mp4", pre=4.0, post=4.0):
    return MediaRequest(rid, MediaKind.CLIP, "cam0", 0, "ev", t_s, None, rel, pre_s=pre, post_s=post, seq=seq)


def index_after(packets, t_s):
    return next(i for i, p in enumerate(packets) if p.pts_s is not None and p.pts_s > t_s)


def reversed_gops(packets):
    """The clip's GOPs in reverse order, re-timed to start at 0: other pictures at the same times."""
    gops = []
    for p in packets:
        if p.keyframe or not gops:
            gops.append([])
        gops[-1].append(p)
    out, t = [], 0.0
    for gop in reversed(gops):
        shift_s = t - gop[0].pts_s
        shift = round(shift_s * TB)
        out += [dataclasses.replace(p, pts=p.pts + shift, dts=None if p.dts is None else p.dts + shift,
                                    pts_s=p.pts_s + shift_s) for p in gop]
        t += gop[-1].pts_s - gop[0].pts_s + 0.04
    return out


class MarkingChannel(FakeChannel):
    """A FakeChannel that also numbers every pushed packet as a sample and marks it in the ring with
    the generation the ring had right after the push (the channel runner's stamping, K01)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.next_seq = 0
        self.samples = []  # (seq, generation, pts_s)

    def feed(self, packets, pace_s=0.0):
        for p in packets:
            self.ring.push(p)
            gen = self.ring.generation
            self.ring.mark_sample(self.next_seq, gen)
            self.samples.append((self.next_seq, gen, p.pts_s))
            self.next_seq += 1
            if self.worker is not None:
                self.worker.tap(self.idx, p, p.params_version)

    def seq_at(self, t_s, generation):
        return next(s for s, g, t in self.samples if g == generation and t is not None and abs(t - t_s) < 1e-6)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.workers = []

    def tearDown(self):
        for w in self.workers:
            w.close(timeout_s=5)
        self._tmp.cleanup()

    def worker(self, root, live, **kw) -> MediaWorker:
        w = MediaWorker(cfg(**kw), root, live=live)
        self.workers.append(w)
        return w

    def answered(self, w, rids, results=(), timeout_s=20.0):
        """Poll until every request in ``rids`` has a result (a clip's GENERATING counts)."""
        results = list(results)
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            results += w.poll_results()
            if all(any(r.request_id == rid for r in results) for rid in rids):
                return results
            time.sleep(0.005)
        self.fail(f"no answer for {rids}: {results}")

    @staticmethod
    def summary(results, root):
        """Final results (and the clip's GENERATING) as comparable tuples, plus the media files."""
        rows = sorted((r.request_id, r.state.value, r.size_bytes, r.sha256, r.start_t, r.end_t,
                       sorted((r.detail or {}).items()), r.error) for r in results)
        files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
                 if p.is_file() and p.suffix in (".jpg", ".mp4")}
        return rows, files


class SampleGenerationRingTests(unittest.TestCase):
    @staticmethod
    def push(ring, t0, seconds, fps=25, gop=50, size=100):
        for i in range(int(seconds * fps)):
            ring.push(RingPacket(i, i, t0 + i / fps, i % gop == 0, b"x" * size, 0))

    def test_generation_of_over_two_resets(self):
        ring = PacketRing(keep_s=10)
        self.assertIsNone(ring.generation_of(0))  # nothing marked yet
        self.push(ring, 0.0, 4)
        for seq in range(100):
            ring.mark_sample(seq, ring.generation)
        ring.clear()  # a reconnect
        self.push(ring, 0.0, 4)
        for seq in range(100, 200):
            ring.mark_sample(seq, ring.generation)
        ring.push(RingPacket(0, 0, 50.0, True, b"k", 0))  # a forward jump: the ring resets itself
        ring.mark_sample(200)  # None: the current generation
        self.assertEqual(ring.generation, 2)
        self.assertEqual([ring.generation_of(s) for s in (0, 99, 100, 199, 200)], [0, 0, 1, 1, 2])
        self.assertIsNone(ring.generation_of(None))
        self.assertIsNone(ring.generation_of(201))  # above the last mark: unknown
        # Both closed timelines are still served, each ending where it ended.
        packets, ended_by = ring.copy_timeline(0, 2.0)
        self.assertEqual((packets[0].pts_s, packets[-1].pts_s, ended_by), (2.0, 3.96, "clear"))
        packets, ended_by = ring.copy_timeline(1, 2.0)
        self.assertEqual((packets[0].pts_s, packets[-1].pts_s, ended_by), (2.0, 3.96, "jump"))
        packets, ended_by = ring.copy_timeline(2, None)
        self.assertEqual(([p.pts_s for p in packets], ended_by), ([50.0], None))
        self.assertEqual(ring.copy_from(None), packets)  # copy_from: the current timeline, as before
        # The new timeline advances keep_s: the closed ones are dropped, and their samples with them.
        self.push(ring, 50.04, 10.1)
        self.assertIsNone(ring.copy_timeline(0, 2.0))
        self.assertIsNone(ring.copy_timeline(1, 2.0))
        self.assertEqual([ring.generation_of(s) for s in (0, 150, 200)], [-1, -1, 2])
        self.assertEqual(ring.closed_dropped, 2)

    def test_seq_older_than_every_mark_reads_minus_one(self):
        ring = PacketRing(keep_s=10)
        ring.mark_sample(500)  # a restarted ingest worker continues at seq_start 500
        self.assertEqual((ring.generation_of(499), ring.generation_of(500)), (-1, 0))

    def test_closed_timelines_are_bounded_by_count_and_bytes(self):
        ring = PacketRing(keep_s=60)
        for _ in range(6):
            self.push(ring, 0.0, 2)
            ring.clear()
        self.assertEqual(ring.generation, 6)
        self.assertEqual([ring.copy_timeline(g, None) is not None for g in range(7)],
                         [False, False, True, True, True, True, True])  # the newest 4 closed + current
        capped = PacketRing(keep_s=60, max_bytes=30_000)  # 10 kB per timeline below
        for _ in range(3):
            self.push(capped, 0.0, 4)
            capped.clear()
        self.push(capped, 0.0, 0.2)
        self.assertEqual([capped.copy_timeline(g, None) is not None for g in range(4)],
                         [False, True, True, True])  # the byte cap counts closed timelines, oldest first


class JumpTimelineTests(Base):
    """C014: the people clip, then a PTS reset at 8 s to its GOPs in reverse order (other pictures
    at the same media times), then (two resets) the clip again from 0."""

    def scenario(self, root, live, position):
        part1 = ring_packets(IPPP)
        part2 = reversed_gops(part1)
        part3 = ring_packets(IPPP)
        w = self.worker(root, live, max_active_clips_per_channel=4)
        ch = MarkingChannel(w, keep_s=42.0)
        ch.segment(IPPP)
        w.start()
        if position == "before":  # requested while ingest is at 6.2 s of the alarm's timeline
            fed = part1[:index_after(part1, 6.2)]
        elif position == "after one reset":  # ingest already at 7.0 s of the next timeline
            fed = part1 + part2[:index_after(part2, 7.0)]
        else:  # after two resets
            fed = part1 + part2 + part3[:index_after(part3, 3.0)]
        rest = (part1 + part2 + part3)[len(fed):]
        ch.feed(fed)
        seq = ch.seq_at(6.0, 0)  # the alarm's evidence sample, in the first timeline
        self.assertTrue(w.request(snap_req(6.0, seq)))
        self.assertTrue(w.request(clip_req(6.0, seq)))
        results = self.answered(w, ("ev:snapshot", "ev:clip"))
        ch.feed(rest)
        ch.end()
        w.close()
        results += w.poll_results()
        self.assertEqual(w.counters.stale_requests, 0)
        return self.summary(results, root)

    def test_c014_request_after_a_jump_is_cut_from_its_own_timeline(self):
        for live in (False, True):
            with self.subTest(live=live):
                before = self.scenario(self.tmp / f"b{live}", live, "before")
                states = {(row[0], row[1]) for row in before[0]}
                self.assertEqual(states, {("ev:snapshot", "complete"), ("ev:clip", "generating"),
                                          ("ev:clip", "truncated")})
                clip = next(row for row in before[0] if row[0] == "ev:clip" and row[1] == "truncated")
                self.assertEqual((clip[4], clip[5]), (2.0, 8.0))  # [t - pre, the jump)
                self.assertIn(("reason", "timeline discontinuity"), clip[6])
                for position in ("after one reset", "after two resets"):
                    late = self.scenario(self.tmp / f"{position}{live}", live, position)
                    self.assertEqual(late[0], before[0], position)
                    self.assertEqual(late[1], before[1], position)

    def test_request_of_a_dropped_timeline_fails(self):
        # Once the later timelines advanced keep_s the old one is gone: FAILED, never another picture.
        part1 = ring_packets(IPPP)
        w = self.worker(self.tmp / "m", False)
        ch = MarkingChannel(w, keep_s=10.0)
        ch.segment(IPPP)
        w.start()
        ch.feed(part1 + reversed_gops(part1) + ring_packets(IPPP)[:index_after(part1, 3.0)])  # 11 s since
        seq = ch.seq_at(6.0, 0)
        self.assertTrue(w.request(snap_req(6.0, seq)))
        self.assertTrue(w.request(clip_req(6.0, seq)))
        results = wait_results(w, 2, timeout_s=20)
        self.assertEqual([(r.state, r.error) for r in results],
                         [(MediaState.FAILED, "stream restarted since the request (packet ring cleared)")] * 2)
        self.assertEqual((w.counters.stale_requests, w.counters.snapshots_failed, w.counters.clips_failed),
                         (2, 1, 1))
        self.assertFalse(list((self.tmp / "m").rglob("*.mp4")) + list((self.tmp / "m").rglob("*.jpg")))

    def test_old_session_served_after_a_reconnect(self):
        # Live: requests of the old session (no seq: the generation noted at request()) handled after
        # the reconnect, while the ring still keeps the old session: its own pictures, not the new ones.
        def run(root, reconnect):
            w = self.worker(root, True)
            cam = FakeChannel(w, keep_s=30.0)
            cam.segment(IPPP)
            old = ring_packets(IPPP)
            cam.feed(old[:index_after(old, 4.0)])
            self.assertTrue(w.request(snap_req(3.0)))
            self.assertTrue(w.request(clip_req(3.0, pre=2.0, post=2.0)))  # past the end of the session
            cam.end()
            if reconnect:
                cam.ring.clear()
                v1 = cam.segment(H264_2M)
                new = with_version(ring_packets(H264_2M), v1)
                cam.feed(new[:index_after(new, 6.0)])
            w.start()
            results = wait_results(w, 2, timeout_s=20)
            w.close()
            self.assertEqual(w.counters.stale_requests, 0)
            return self.summary(results + w.poll_results(), root)

        served = run(self.tmp / "r", True)
        self.assertEqual(served, run(self.tmp / "n", False))
        self.assertIn(("reason", "stream ended"), next(r for r in served[0] if r[1] == "truncated")[6])


class VideoClockCopyTests(Base):
    """C015: one continuous timeline; the request is made at the same ingest position, and only when
    the media thread handles it changes (before ingest goes on, or after it passed keep_s)."""

    def scenario(self, root, handle_late):
        timeline = ring_packets(IPPP, loops=4)  # 32 s, 2 s GOPs
        w = self.worker(root, False)
        ch = FakeChannel(w, keep_s=12.0)
        ch.segment(IPPP)
        cut = index_after(timeline, 3.2)
        if not handle_late:
            w.start()
        ch.feed(timeline[:cut])
        self.assertTrue(w.request(snap_req(3.0)))
        self.assertTrue(w.request(clip_req(3.0, pre=2.0, post=2.0)))
        if handle_late:
            ch.feed(timeline[cut:])  # the media thread is busy elsewhere until ingest passed keep_s
            w.start()
            results = wait_results(w, 2, timeout_s=20)
        else:
            results = self.answered(w, ("ev:snapshot", "ev:clip"))
            ch.feed(timeline[cut:])
        ch.end()
        w.close()
        return self.summary(results + w.poll_results(), root)

    def test_c015_media_do_not_depend_on_handling_time(self):
        early = self.scenario(self.tmp / "early", False)
        late = self.scenario(self.tmp / "late", True)
        self.assertEqual({(r[0], r[1]) for r in early[0]},
                         {("ev:snapshot", "complete"), ("ev:clip", "generating"), ("ev:clip", "complete")})
        self.assertEqual(late[0], early[0])
        self.assertEqual(late[1], early[1])


class ClipWindowTests(Base):
    def first_answer(self, w, rid, results):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            results += w.poll_results()
            mine = [r for r in results if r.request_id == rid]
            if mine:
                return mine[0]
            time.sleep(0.005)
        self.fail(f"no answer for {rid}")

    def session(self, w, ch, packets, tag, times, results):
        fed, answers = 0, []
        for i, t in enumerate(times):
            upto = index_after(packets, t + 0.05)
            ch.feed(packets[fed:upto])
            fed = upto
            rid = f"{tag}{i}"
            self.assertTrue(w.request(clip_req(t, rid=rid, rel=f"cam0/{rid}_clip.mp4", pre=10.0, post=20.0)))
            answers.append(self.first_answer(w, rid, results).state)
        return fed, answers

    def test_c037_old_session_windows_do_not_count_after_a_reconnect(self):
        w = self.worker(self.tmp / "m", True)
        ch = FakeChannel(w, keep_s=17.0)
        ch.segment(IPPP)
        w.start()
        session = [p for p in ring_packets(IPPP) if p.pts_s is not None and p.pts_s < 8.04]
        times, results = (2.24, 2.84, 2.84, 5.84), []
        fed, first = self.session(w, ch, session, "s1_", times, results)
        self.assertEqual(first, [MediaState.GENERATING] * 4)
        ch.feed(session[fed:])
        ch.end()  # the camera drops: the four clips end TRUNCATED
        results = wait_results(w, 4, results=results, timeout_s=20)
        ch.ring.clear()  # the reconnect: media time restarts at 0
        _, second = self.session(w, ch, session, "s2_", times, results)
        self.assertEqual(second, [MediaState.GENERATING] * 4)
        self.assertEqual(w.counters.skipped_overlap, 0)

    def test_c037_failed_clips_do_not_count(self):
        w = self.worker(self.tmp / "m", True)
        ch = FakeChannel(w, keep_s=17.0)
        ch.segment(IPPP)
        w.start()
        packets = ring_packets(IPPP)
        write = clip_mod.ClipWriter.write

        def enospc(self_, packet):
            if Path(self_.path).name.startswith("f"):
                raise OSError(errno.ENOSPC, "No space left on device")
            return write(self_, packet)

        results = []
        clip_mod.ClipWriter.write = enospc
        try:
            fed, first = self.session(w, ch, packets, "f", (2.24, 2.84, 3.0, 3.2), results)
        finally:
            clip_mod.ClipWriter.write = write
        self.assertEqual(first, [MediaState.FAILED] * 4)
        ch.feed(packets[fed:index_after(packets, 4.05)])
        self.assertTrue(w.request(clip_req(4.0, rid="ok", rel="cam0/ok_clip.mp4", pre=10.0, post=20.0)))
        self.assertEqual(self.first_answer(w, "ok", results).state, MediaState.GENERATING)
        self.assertEqual(w.counters.skipped_overlap, 0)

    def test_truncated_clip_counts_only_up_to_what_it_covers(self):
        # One clip at a time: a clip truncated at a parameter change (25 s) no longer records at 30 s.
        w = self.worker(self.tmp / "m", True, max_active_clips_per_channel=1)
        ch = FakeChannel(w, keep_s=20.0)
        ch.segment(H264_2M)
        w.start()
        packets = ring_packets(H264_2M)
        ch.feed(packets[:index_after(packets, 20.2)])
        results = []
        self.assertTrue(w.request(clip_req(20.0, rid="a", rel="cam0/a_clip.mp4", pre=2.0, post=20.0)))
        self.assertEqual(self.first_answer(w, "a", results).state, MediaState.GENERATING)
        ch.feed(packets[index_after(packets, 20.2):index_after(packets, 25.0)])
        v1 = ch.segment(P30)  # the camera came back with other parameters
        later = with_version(ring_packets(P30, offset_s=25.04), v1)
        ch.feed(later[:index_after(later, 30.2)])
        results = wait_results(w, 1, results=results, timeout_s=10)
        a = next(r for r in results if r.request_id == "a" and r.state is not MediaState.GENERATING)
        self.assertEqual((a.state, a.detail["reason"]), (MediaState.TRUNCATED, "stream parameters changed"))
        self.assertTrue(w.request(clip_req(30.0, rid="b", rel="cam0/b_clip.mp4", pre=2.0, post=2.0)))
        self.assertNotEqual(self.first_answer(w, "b", results).state, MediaState.SKIPPED)
        self.assertEqual(w.counters.skipped_overlap, 0)


if __name__ == "__main__":
    unittest.main()
