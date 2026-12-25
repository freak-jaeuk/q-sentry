"""The ingest worker's shutdown drain (``qsentry.ingest.worker._drain``, P2R-10), step by step.

A stand-in producer replaces ``ShmProducer``: ``drain(t)`` waits ``t`` and reports whether
nothing is in flight any more; a thread plays the consumer's releases. ``_DRAIN_S`` is scaled
down to 0.2 s. The drain:

* waits as long as frames keep coming back, however long that takes in all;
* gives up after ``_DRAIN_S`` without a release, and sends a report every interval meanwhile;
* never gives up while ``wait_all()`` holds (a video-clock worker whose files ended); once it
  stops holding (SIGTERM), the ``_DRAIN_S`` limit counts from then, not from the last release;
* ends at ``deadline()`` (after a SIGTERM: ``stop_drain_s`` after the signal) even while frames
  keep coming back, so the worker exits before the supervisor's SIGKILL (review R1-1 of round 1:
  without it a stop with a long backlog ran into the SIGKILL).

The worker-level behaviour (a real worker process against a real consumer) is in
tests/integration/test_shm_p2fix_worker.py (DrainTests).
"""

from __future__ import annotations

import threading
import time
import types
import unittest
from unittest import mock

import tests  # noqa: F401  (sys.path, environment)
from qsentry.ingest import worker

DRAIN_S = 0.2
INTERVAL_S = 0.02


class StandInProducer:
    def __init__(self, in_flight: int) -> None:
        self.stats = types.SimpleNamespace(released=0)
        self._in_flight = in_flight
        self._lock = threading.Lock()

    def release(self, n: int = 1) -> None:
        with self._lock:
            self._in_flight -= n
            self.stats.released += n

    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    def drain(self, timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if self.in_flight() == 0:
                return True
            time.sleep(0.002)
        return self.in_flight() == 0


class DrainTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(worker, "_DRAIN_S", DRAIN_S)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.reports = 0

    def report(self) -> None:
        self.reports += 1

    def drain_in_thread(self, *args, limit_s: float = 5.0, **kwargs) -> tuple[bool, float]:
        """``worker._drain(*args, **kwargs)`` in a thread: (its result, how long it took). A drain
        that does not end within ``limit_s`` fails the test instead of hanging it."""
        out: list[bool] = []
        t0 = time.monotonic()
        t = threading.Thread(target=lambda: out.append(worker._drain(*args, **kwargs)), daemon=True)
        t.start()
        t.join(limit_s)
        self.assertFalse(t.is_alive(), f"the drain did not end within {limit_s} s")
        return out[0], time.monotonic() - t0

    def releasing(self, producer: StandInProducer, every_s: float, start_s: float = 0.0) -> threading.Thread:
        def run() -> None:
            time.sleep(start_s)
            while producer.in_flight() > 0:
                producer.release()
                time.sleep(every_s)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        self.addCleanup(t.join, 5.0)
        return t

    def test_nothing_in_flight_ends_at_once(self):
        self.assertTrue(worker._drain(StandInProducer(0), self.report, INTERVAL_S))
        self.assertEqual(self.reports, 0)

    def test_a_drain_that_makes_progress_is_never_cut_short(self):
        p = StandInProducer(20)
        self.releasing(p, every_s=0.05)  # 1 s in all, five times _DRAIN_S
        t0 = time.monotonic()
        self.assertTrue(worker._drain(p, self.report, INTERVAL_S))
        self.assertGreater(time.monotonic() - t0, 3 * DRAIN_S)
        self.assertEqual(p.in_flight(), 0)
        self.assertGreater(self.reports, 10)  # one per interval: the supervisor never sees it stale

    def test_no_release_gives_up_after_the_limit(self):
        p = StandInProducer(4)
        t0 = time.monotonic()
        self.assertFalse(worker._drain(p, self.report, INTERVAL_S))
        waited = time.monotonic() - t0
        self.assertGreaterEqual(waited, DRAIN_S)
        self.assertLess(waited, DRAIN_S + 0.5)
        self.assertEqual(p.in_flight(), 4)

    def test_while_every_frame_must_reach_the_engine_it_does_not_give_up(self):
        p = StandInProducer(3)
        self.releasing(p, every_s=0.01, start_s=6 * DRAIN_S)  # nothing for 1.2 s, then all of them
        with self.assertLogs(worker.log, "INFO") as logs:
            self.assertTrue(worker._drain(p, self.report, INTERVAL_S, wait_all=lambda: True))
        self.assertEqual(p.in_flight(), 0)
        self.assertEqual(sum("still waiting for the engine" in line for line in logs.output), 1)

    def test_a_stop_while_it_waits_starts_the_limit_from_then(self):
        p = StandInProducer(3)
        stop_at = time.monotonic() + 4 * DRAIN_S  # e.g. SIGTERM: from then on the limit applies
        t0 = time.monotonic()
        with self.assertLogs(worker.log, "INFO"):
            self.assertFalse(worker._drain(p, self.report, INTERVAL_S, wait_all=lambda: time.monotonic() < stop_at))
        waited = time.monotonic() - t0
        # 0.8 s waiting, then 0.2 s more (counted from the last look before the stop), not at once
        self.assertGreaterEqual(waited, 5 * DRAIN_S - 2 * INTERVAL_S)
        self.assertLess(waited, 5 * DRAIN_S + 0.5)

    def test_after_a_sigterm_steady_releases_end_at_the_stop_bound(self):
        p = StandInProducer(150)
        self.releasing(p, every_s=0.01)  # 1.5 s or more in all, a release every 10 ms: never 0.2 s without one
        end = time.monotonic() + 4 * DRAIN_S
        drained, waited = self.drain_in_thread(p, self.report, INTERVAL_S, deadline=lambda: end)
        self.assertFalse(drained)
        self.assertGreaterEqual(waited, 4 * DRAIN_S - 0.01)
        self.assertLess(waited, 4 * DRAIN_S + 0.3)
        self.assertGreater(p.in_flight(), 0)
        self.assertGreater(self.reports, 10)  # it reported until the bound

    def test_the_bound_also_ends_a_drain_that_waits_for_every_frame(self):
        p = StandInProducer(3)  # nothing is ever released
        end = time.monotonic() + 2 * DRAIN_S
        with self.assertLogs(worker.log, "INFO"):  # "still waiting for the engine"
            drained, waited = self.drain_in_thread(p, self.report, INTERVAL_S, wait_all=lambda: True,
                                                   deadline=lambda: end)
        self.assertFalse(drained)
        self.assertLess(waited, 2 * DRAIN_S + 0.3)

    def test_the_last_wait_before_the_bound_is_cut_short(self):
        p = StandInProducer(3)
        end = time.monotonic() + 0.1
        drained, waited = self.drain_in_thread(p, self.report, 2.0, deadline=lambda: end)  # interval 2 s
        self.assertFalse(drained)
        self.assertLess(waited, 0.5)
        self.assertEqual(self.reports, 0)


if __name__ == "__main__":
    unittest.main()
