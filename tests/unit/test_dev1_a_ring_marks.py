"""The packet ring's copy and its timeline marks come from one moment (decision P2D-12).

``PacketRing.copy_timeline_with_marks`` returns a timeline's packets together with that timeline's
first keyframe time (``first_key_time``) and longest GOP up to ``t_s`` (``gop_until``), all read under
one hold of the ring lock, so that a push on the channel thread cannot give marks of another moment
than the packets. That was checked by reading the code only. These tests catch a split lock (the copy
under one hold, the marks under another): a push between the two holds then gives a GOP that the
copied packets do not contain, the first keyframe of the next timeline, or no marks at all for a
closed timeline that was dropped in between.

The streams: timeline k starts at k x 10000 s with a keyframe (each start is a timeline jump for the
ring); the intervals between keyframes grow, so every keyframe after the second extends the GOP
history; a timeline has fewer keyframes than the history keeps (64) and the ring evicts nothing
(``keep_s`` far above the stream). A copy from the oldest keyframe then holds every keyframe of its
timeline, and with ``t_s`` far ahead the marks must be exactly:

* ``first_key_s``: the time of the copy's first packet, a keyframe (None for an empty copy);
* ``gop_s``: the longest interval between consecutive keyframes of the copy (None with fewer than two).

* A deterministic case: a stand-in for the ring lock lets a pusher thread push one packet at every
  release of the lock by the reading thread, as if the channel thread took the lock right then.
* A closed timeline dropped (a fifth closing) right at that release: the reader still gets that
  timeline with its marks, never None or marks of another timeline.
* A stress case under real scheduling: a pusher thread runs the stream while the test thread copies
  (the GIL switch interval lowered so that the threads interleave finely).
"""

from __future__ import annotations

import itertools
import sys
import threading
import time
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from qsentry.ingest.packet_ring import MAX_CLOSED_TIMELINES, PacketRing, RingPacket

FAR = 1e18  # t_s beyond every keyframe: gop_until covers the whole history
TIMELINE_S = 10000.0  # timeline k starts at k * TIMELINE_S (a forward jump for the ring)


def growing_gops(first_timeline: int = 0, frames: int = 80):
    """Endless stream: per timeline ``frames`` packets 40 ms apart, keyframes 2, 3, 4 ... frames apart."""
    for k in itertools.count(first_timeline):
        base = k * TIMELINE_S
        next_key, gap = 0, 2
        for i in range(frames):
            key = i == next_key
            if key:
                next_key, gap = next_key + gap, gap + 1
            yield RingPacket(i, i, base + i * 0.04, key, b"p", 0)


def all_keyframes(first_timeline: int = 0, per_timeline: int = 40):
    """Endless stream of keyframes only, each interval 40 ms longer than the one before, so that every
    push changes the marks of the current timeline (a longer GOP, or a new timeline)."""
    for k in itertools.count(first_timeline):
        t, gap = k * TIMELINE_S, 0.04
        for i in range(per_timeline):
            yield RingPacket(i, i, t, True, b"k", 0)
            t, gap = t + gap, gap + 0.04


def mismatch(got, ended_by_expected=None) -> str | None:
    """Why the marks do not belong to the copied packets (module docstring), or None."""
    packets, ended_by, first_key, gop = got
    if ended_by != ended_by_expected:
        return f"ended_by {ended_by!r}, expected {ended_by_expected!r}"
    if not packets:
        return None if (first_key, gop) == (None, None) else f"empty copy with marks {(first_key, gop)}"
    keys = [p.pts_s for p in packets if p.keyframe]
    if not packets[0].keyframe:
        return "the copy does not start at a keyframe"
    if first_key != packets[0].pts_s:
        return f"first_key_s {first_key!r} but the copy starts at {packets[0].pts_s!r}"
    expected = max((b - a for a, b in zip(keys, keys[1:])), default=None)
    if gop != expected:
        return f"gop_s {gop!r} but the copy's longest GOP is {expected!r} ({len(keys)} keyframes)"
    return None


class PushAtRelease:
    """Stands in for the ring lock. After the reading thread releases it, a pusher thread pushes one
    packet and the reader waits for that push: the channel thread got the lock right at that moment."""

    def __init__(self, inner, ring: PacketRing, packets) -> None:
        self.inner = inner
        self.ring = ring
        self.packets = packets
        self.reader = threading.get_ident()
        self.armed = False
        self.pushed = 0
        self._go = threading.Event()
        self._done = threading.Event()
        self._quit = False
        self._thread = threading.Thread(target=self._run, name="pusher", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while self._go.wait(30):
            self._go.clear()
            if self._quit:
                return
            self.ring.push(next(self.packets))
            self.pushed += 1
            self._done.set()

    def close(self) -> None:
        self._quit = True
        self._go.set()
        self._thread.join(10)

    def acquire(self, *args, **kwargs):
        return self.inner.acquire(*args, **kwargs)

    def release(self) -> None:
        self.inner.release()
        if self.armed and threading.get_ident() == self.reader:
            self._done.clear()
            self._go.set()
            if not self._done.wait(30):
                raise AssertionError("the pusher thread did not push")

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class OneHoldTests(unittest.TestCase):
    def hooked_ring(self, packets) -> tuple[PacketRing, PushAtRelease]:
        ring = PacketRing(keep_s=1e9)
        hook = PushAtRelease(ring._lock, ring, packets)
        self.addCleanup(hook.close)
        ring._lock = hook
        return ring, hook

    def test_a_push_at_the_release_of_the_lock_cannot_split_the_copy_from_its_marks(self):
        stream = all_keyframes()
        ring, hook = self.hooked_ring(stream)
        for p in itertools.islice(stream, 3):  # two intervals already: gop_s is known
            ring.push(p)
        hook.armed = True
        problems, gens = [], set()
        for i in range(200):  # 200 reads, 200 pushes in between: five timeline jumps
            got = ring.copy_timeline_with_marks(None, None, FAR)
            why = mismatch(got)
            if why:
                problems.append(f"read {i}: {why}")
            gens.add(ring.generation)
        hook.armed = False
        self.assertEqual(problems, [])
        self.assertEqual(hook.pushed, 200)  # one push per read: one release of the lock per read
        self.assertGreaterEqual(len(gens), 5)

    def test_a_closed_timeline_dropped_at_the_release_still_comes_with_its_marks(self):
        stream = all_keyframes(per_timeline=6)
        ring, hook = self.hooked_ring(stream)
        for p in itertools.islice(stream, 6 * (MAX_CLOSED_TIMELINES + 1)):  # four closed timelines, one open
            ring.push(p)
        self.assertEqual(ring.generation, MAX_CLOSED_TIMELINES)
        expected = ring.copy_timeline_with_marks(0, None, FAR)
        self.assertIsNone(mismatch(expected, "jump"))
        self.assertEqual(len(expected[0]), 6)
        hook.armed = True  # the next push opens timeline 5: a fifth closing drops generation 0
        got = ring.copy_timeline_with_marks(0, None, FAR)
        hook.armed = False
        self.assertIsNotNone(got, "the timeline was there when the read began")
        self.assertIsNone(mismatch(got, "jump"))
        self.assertEqual(got, expected)
        self.assertEqual(hook.pushed, 1)  # one release of the lock by the read
        self.assertIsNone(ring.copy_timeline_with_marks(0, None, FAR))  # dropped right at that release


class ConcurrentPushTests(unittest.TestCase):
    READS = 40000  # a split lock shows within a few thousand reads; about 0.5 s on two loaded cores

    def test_marks_match_the_copied_packets_under_concurrent_pushes(self):
        ring = PacketRing(keep_s=1e9)
        stop = threading.Event()
        pushed = [0]

        def push() -> None:
            for p in growing_gops():
                if stop.is_set():
                    return
                ring.push(p)
                pushed[0] += 1

        pusher = threading.Thread(target=push, name="pusher", daemon=True)
        problems: list[str] = []
        reads = closed_reads = 0
        old = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)  # interleave the two threads finely
        try:
            pusher.start()
            t_end = time.monotonic() + 30.0  # a bound, not a wait: the reads end long before
            while len(problems) < 5 and time.monotonic() < t_end:
                if reads >= self.READS and ring.generation > 20 and closed_reads > 100:
                    break  # enough reads, timelines and closed-timeline reads
                closed = reads % 4 == 3
                gen = ring.generation - 1 - (reads // 4) % MAX_CLOSED_TIMELINES if closed else None
                try:
                    got = ring.copy_timeline_with_marks(gen, None, FAR)
                except Exception as exc:  # a split implementation may find no marks for the copy
                    problems.append(f"read {reads} (generation {gen}): raised {exc!r}")
                    reads += 1
                    continue
                if got is not None:
                    why = mismatch(got, "jump" if closed else None)
                    if why:
                        problems.append(f"read {reads} (generation {gen}): {why}")
                    closed_reads += closed
                reads += 1
        finally:
            stop.set()
            pusher.join(10)
            sys.setswitchinterval(old)
        self.assertFalse(pusher.is_alive())
        self.assertEqual(problems, [])
        self.assertGreaterEqual(reads, self.READS)
        self.assertGreater(ring.generation, 20, "too few timelines went by during the reads")
        self.assertGreater(closed_reads, 100)
        self.assertGreater(pushed[0], 1000)


if __name__ == "__main__":
    unittest.main()
