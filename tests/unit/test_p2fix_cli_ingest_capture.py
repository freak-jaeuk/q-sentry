"""P2R-47 (C096, CX03; contract K03): the capture time of a sample in video-clock mode is its PTS.

In video-clock mode ``SampleMeta.t_capture_ns`` is ``round(pts_s * 1e9)`` with ``capture_source``
``"pts"``, like the rule schedules (origin + PTS), so ``frame_capture_at`` and the media date folder
of a B-frame stream are origin + PTS and not the DTS-driven receive clock. ``t_recv_ns`` stays the
receive clock (latency only). Live mode is unchanged: capture = receive time, ``"recv"``.
"""

from __future__ import annotations

import unittest

from tests.unit.test_p2fix_cli_ingest_gop import IBBP, IPPP, run_channel
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.transport.inproc import InProcTransport


class RecordingTransport(InProcTransport):
    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.metas = []

    def publish(self, lease, meta):
        self.metas.append(meta)
        return super().publish(lease, meta)


def published(clip, clock) -> list:
    transport = RecordingTransport((64, 64, 3), 16)
    runner = run_channel(clip, transport=transport, clock=clock, overload_step_down=False)
    assert runner.counters.status == "finished", runner.counters.last_error
    return transport.metas


class VideoClockCaptureTests(unittest.TestCase):
    def test_b_frame_stream_capture_time_is_the_pts(self):
        origin = 1_799_067_597 * 10**9  # video_start of configs/example_rules.yaml
        metas = published(IBBP, VideoClock(origin_wall_ns=origin))
        self.assertEqual(len(metas), 40)
        wrong = [(m.seq, m.pts_s, m.t_capture_ns, m.capture_source) for m in metas
                 if (m.t_capture_ns, m.capture_source) != (int(round(m.pts_s * 1e9)), "pts")]
        self.assertEqual(wrong, [])
        # the receive clock stays what it was (DTS-driven): earlier than the PTS for reordered frames
        self.assertTrue(any(m.t_recv_ns < m.t_capture_ns for m in metas))
        self.assertTrue(all(m.t_recv_ns <= m.t_capture_ns for m in metas))

    def test_ippp_stream_unchanged(self):
        metas = published(IPPP, VideoClock())
        self.assertEqual(len(metas), 40)
        self.assertTrue(all(m.t_capture_ns == int(round(m.pts_s * 1e9)) == m.t_recv_ns for m in metas))
        self.assertEqual({m.capture_source for m in metas}, {"pts"})


class LiveClockCaptureTests(unittest.TestCase):
    def test_live_capture_time_is_the_receive_time(self):
        metas = published(IBBP, LiveClock())
        self.assertGreater(len(metas), 30)
        self.assertTrue(all(m.t_capture_ns == m.t_recv_ns for m in metas))
        self.assertEqual({m.capture_source for m in metas}, {"recv"})


if __name__ == "__main__":
    unittest.main()
