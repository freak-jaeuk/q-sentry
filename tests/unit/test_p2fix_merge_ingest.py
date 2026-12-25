"""Integration-step fix in ingest/channel.py (S1 handoff R1-2 for P2R-10/P2R-49; pre-existing).

In video-clock mode the channel thread counts a sample (``samples``) and gives it its sequence
number before it waits for a transport slot. A stop (or a closed transport) during that wait ended
the sample without any outcome: it was in S but in no bucket (S - outcomes = 1 per waiting channel,
in both layouts), and ``next_seq`` reported its number as used. Now the wait gives the sample back:
it never entered the run (not counted, number unused), so the KPI-01 sums close.
"""

import threading
import time
import unittest

from tests import ROOT  # noqa: F401  (sets sys.path)
from tests.integration.helpers import CLIPS
from qsentry.common.clock import VideoClock
from qsentry.common.config import ChannelConfig, RtspConfig
from qsentry.ingest.channel import ChannelRunner
from qsentry.ingest.resize import Resizer
from qsentry.metrics.counters import ChannelCounters
from qsentry.transport.inproc import InProcTransport


def ingest_outcomes(c: ChannelCounters, published: int) -> int:
    """The buckets a sample can end in on the ingest side (no engine runs here: a published sample
    is one outcome)."""
    return published + c.dropped_no_slot + c.dropped_rate + c.resize_errors + c.dropped_transport


class StopWhileWaitingForASlotTests(unittest.TestCase):
    def test_a_sample_waiting_for_a_slot_at_stop_never_entered_the_run(self):
        transport = InProcTransport((64, 64, 3), 1)  # one slot, never released: the second sample waits
        counters = ChannelCounters("cam0")
        stop = threading.Event()
        runner = ChannelRunner(ChannelConfig(id="cam0", url=str(CLIPS / "people_720p25_ippp.mp4"), pacing="asap",
                                             ring_seconds=10), 0, transport=transport, resizer=Resizer(64, 64),
                               clock=VideoClock(), counters=counters, rtsp=RtspConfig(), stop_event=stop,
                               seq_start=100)
        runner.start()
        end = time.monotonic() + 30.0
        while counters.samples < 2 and time.monotonic() < end:
            time.sleep(0.01)
        time.sleep(0.3)  # the second sample is waiting for the slot
        self.assertEqual(transport.stats.published, 1)
        stop.set()
        runner.join(10.0)
        self.assertFalse(runner.is_alive())
        self.assertEqual(counters.samples, ingest_outcomes(counters, transport.stats.published))  # was 2 vs 1
        self.assertEqual(runner.next_seq, 101)  # the waiting sample's number 101 stays unused


if __name__ == "__main__":
    unittest.main()
