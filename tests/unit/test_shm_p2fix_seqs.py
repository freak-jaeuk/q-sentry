"""The consumer's per-channel sequence notes when they overflow (P2R-49; review round 1, R1-3).

``ProducerInfo.seqs`` (``ChannelSeqs``) keeps only the newest ``_SEQ_LOG_MAX`` (512) drop records
and gaps of a channel per connection. When older ones go, ``complete_from`` moves past them, so
``unreported(start)`` answers None (the supervisor then falls back to its estimate from the
engine's last received number) instead of a split that misses the forgotten ones. A real
``ShmConsumer`` and ``ShmProducer`` in this process; the producer closes (BYE) and the consumer
fixes its notes.
"""

import time
import unittest

import tests  # noqa: F401  (sys.path, environment)
from qsentry.transport import shm as shm_mod
from tests.unit.test_shm import ShmCase, fill, make_meta


class SeqNotesTests(ShmCase):
    def notes_after_close(self, c, p):
        p.close()  # BYE
        end = time.monotonic() + 5.0
        while c.producers()[0].state == "active" and time.monotonic() < end:
            c.receive(0.01)
        (info,) = c.producers()
        self.assertEqual(info.state, "closed")
        return info.seqs[0]

    def test_more_drop_records_than_the_notes_hold(self):
        self.assertEqual(shm_mod._SEQ_LOG_MAX, 512)
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        got = 0
        end = time.monotonic() + 10.0
        for seq in range(600):  # drop records 0..599 (no slot), read as they come
            self.assertTrue(p.publish_drop(make_meta(0, seq)))
            while got <= seq - 50 and time.monotonic() < end:  # keep the socket from filling up
                got += c.receive(0.01) is not None
        while got < 600 and time.monotonic() < end:
            got += c.receive(0.01) is not None
        self.assertEqual(got, 600)
        notes = self.notes_after_close(c, p)
        self.assertEqual((notes.first, notes.last, len(notes.drops), notes.drops[0]), (0, 599, 512, 88))
        self.assertEqual(notes.complete_from, 88)  # drop records 0..87 are forgotten
        self.assertIsNone(notes.unreported(87))
        self.assertIsNone(notes.unreported(0))
        self.assertEqual(notes.unreported(88), (512, 0))
        self.assertEqual(notes.unreported(590), (10, 0))

    def test_more_gaps_than_the_notes_hold(self):
        c = self.consumer()
        p = self.producer()
        self.connect(c, p)
        end = time.monotonic() + 20.0
        for k in range(601):  # frames 0, 2, 4 ... 1200: every odd number is a gap (never read)
            lease = None
            while lease is None and time.monotonic() < end:
                lease = p.acquire()
                if lease is None:
                    item = c.receive(0.01)
                    if item is not None:
                        c.release(item.slot)
            fill(lease.array, 0, 2 * k)
            self.assertTrue(p.publish(lease, make_meta(0, 2 * k)))
        while p.in_flight() and time.monotonic() < end:
            item = c.receive(0.01)
            if item is not None:
                c.release(item.slot)
        self.assertEqual(p.in_flight(), 0)
        notes = self.notes_after_close(c, p)
        self.assertEqual((notes.first, notes.last, len(notes.gaps), notes.gaps[0]), (0, 1200, 512, (177, 178)))
        self.assertEqual(notes.complete_from, 176)  # gaps (1, 2) .. (175, 176) are forgotten
        self.assertIsNone(notes.unreported(175))
        self.assertEqual(notes.unreported(176), (0, 512))
        self.assertEqual(notes.unreported(1190), (0, 5))  # 1191, 1193, 1195, 1197, 1199


if __name__ == "__main__":
    unittest.main()
