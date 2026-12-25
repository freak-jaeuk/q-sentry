"""P2R-07 integ side (contract K01): the channel runner marks every numbered sample in the packet ring.

``ChannelRunner`` calls ``ring.mark_sample(seq, generation)`` once per numbered sample, in
increasing ``seq`` order and before the sample is published (also for a sample sent on as a drop
record), with the ring generation of the packet that produced the frame. The media worker then
asks ``generation_of(seq)`` which timeline a request refers to (MB1a's side).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.unit.test_p2fix_cli_ingest_gop import IBBP, IPPP, make_jump_clip, run_channel
from qsentry.common.clock import LiveClock
from qsentry.common.config import ChannelConfig, RtspConfig
from qsentry.ingest.channel import ChannelRunner
from qsentry.ingest.packet_ring import PacketRing
from qsentry.ingest.resize import Resizer
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport

CLIP_S = 8.0  # length of the people clips; the second copy of a jump clip starts at CLIP_S + jump


class RecordingRing(PacketRing):
    """A real packet ring that also records the marks it is given."""

    def __init__(self, *args, **kw) -> None:
        super().__init__(*args, **kw)
        self.marks: list[tuple[int, int | None]] = []
        self.marked: set[int] = set()

    def mark_sample(self, seq: int, generation: int | None = None) -> None:
        self.marks.append((seq, generation))
        self.marked.add(seq)
        super().mark_sample(seq, generation)


class CheckingTransport(InProcTransport):
    """Records for every published sample whether its seq was marked in the ring at that moment."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.ring: RecordingRing | None = None
        self.published: list[tuple[int, float, bool]] = []  # (seq, pts_s, marked before publish)

    def publish(self, lease, meta):
        self.published.append((meta.seq, meta.pts_s, meta.seq in self.ring.marked))
        return super().publish(lease, meta)

    def publish_drop(self, meta):
        self.published.append((meta.seq, meta.pts_s, meta.seq in self.ring.marked))
        return super().publish_drop(meta)


class NoSlotTransport:
    """Live mode without a free slot: every sample is sent on as a drop record."""

    closed = False

    def __init__(self) -> None:
        self.ring: RecordingRing | None = None
        self.dropped: list[tuple[int, bool]] = []

    def acquire(self, timeout_s: float = 0.0):
        return None

    def publish_drop(self, meta) -> None:
        self.dropped.append((meta.seq, meta.seq in self.ring.marked))


def attach_recording_ring(runner: ChannelRunner, transport) -> RecordingRing:
    ring = RecordingRing(keep_s=runner.ring.keep_s)
    runner.ring = ring
    transport.ring = ring
    return ring


class SampleMarkTests(unittest.TestCase):
    def run_marked(self, clip: Path, **runner_kw) -> tuple[ChannelRunner, RecordingRing, CheckingTransport]:
        transport = CheckingTransport((64, 64, 3), 16)
        holder = {}
        runner = run_channel(clip, transport=transport,
                             before_start=lambda r: holder.setdefault("ring", attach_recording_ring(r, transport)),
                             **runner_kw)
        return runner, holder["ring"], transport

    def test_every_sample_marked_once_in_order_before_publish(self):
        with tempfile.TemporaryDirectory() as d:
            clip = make_jump_clip(Path(d) / "twice.mp4", IPPP, 0.0)
            runner, ring, transport = self.run_marked(clip, seq_start=1000)
        self.assertEqual(runner.counters.status, "finished", runner.counters.last_error)
        seqs = [s for s, _ in ring.marks]
        self.assertEqual(seqs, list(range(1000, 1000 + len(seqs))))  # once each, increasing, from seq_start
        self.assertEqual(len(seqs), runner.counters.samples)
        self.assertEqual([s for s, _, _ in transport.published], seqs)
        self.assertTrue(all(marked for _, _, marked in transport.published))
        self.assertEqual({g for _, g in ring.marks}, {0})  # one timeline, never reset

    def test_generation_is_that_of_the_frames_packet_across_a_jump(self):
        # IBBP: the decoder hands out the last frames before the jump only after the first packets
        # after it were pushed (and the ring reset). Sampling every frame (25 fps) makes those frames
        # samples: they still belong to the old timeline.
        with tempfile.TemporaryDirectory() as d:
            clip = make_jump_clip(Path(d) / "jump120.mp4", IBBP, 120.0)
            runner, ring, transport = self.run_marked(clip, sample_period_s=0.04)
        self.assertEqual(runner.counters.status, "finished", runner.counters.last_error)
        self.assertEqual(ring.timeline_resets, 1)
        self.assertEqual(ring.generation, 1)
        gen = dict(ring.marks)
        pts_of = {s: t for s, t, _ in transport.published}
        self.assertEqual(sorted(gen), sorted(pts_of))
        expected = {s: (0 if t < CLIP_S else 1) for s, t in pts_of.items()}
        wrong = {s: (pts_of[s], gen[s]) for s in gen if gen[s] != expected[s]}
        self.assertEqual(wrong, {})
        self.assertEqual(set(gen.values()), {0, 1})
        self.assertTrue(all(marked for _, _, marked in transport.published))

    def test_a_sample_that_fails_to_resize_is_marked_too(self):
        class FlakyResizer(Resizer):
            calls = 0

            def resize_into(self, frame, out):
                FlakyResizer.calls += 1
                if FlakyResizer.calls % 3 == 0:
                    raise RuntimeError("resize failed")
                return super().resize_into(frame, out)

        runner, ring, transport = self.run_marked(IPPP, resizer=FlakyResizer(64, 64))
        self.assertEqual(runner.counters.resize_errors, 13)
        seqs = [s for s, _ in ring.marks]
        self.assertEqual(seqs, list(range(40)))
        self.assertEqual([s for s, _, _ in transport.published], [s for s in seqs if (s + 1) % 3])
        self.assertTrue(all(marked for _, _, marked in transport.published))

    def test_drop_records_are_marked_too(self):
        # live mode, no free slot: each sample keeps its number and is sent on as a drop record
        transport = NoSlotTransport()
        counters = ChannelCounters("cam0")
        runner = ChannelRunner(ChannelConfig(id="cam0", url=str(IPPP), pacing="asap"), 0, transport=transport,
                               resizer=Resizer(64, 64), clock=LiveClock(), counters=counters, rtsp=RtspConfig(),
                               overload_step_down=False)
        ring = attach_recording_ring(runner, transport)
        runner.start()
        runner.join(60)
        self.assertEqual(counters.status, "finished", counters.last_error)
        self.assertEqual(counters.dropped_no_slot, len(transport.dropped))
        self.assertGreater(len(transport.dropped), 30)
        self.assertEqual([s for s, _ in ring.marks], [s for s, _ in transport.dropped])
        self.assertTrue(all(marked for _, marked in transport.dropped))


if __name__ == "__main__":
    unittest.main()
