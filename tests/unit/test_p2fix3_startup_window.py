"""Start-up regression of the fix round (24-channel first samples, design doc 10장): the distribution
windows of ChannelCounters (P2R-58) must have their storage when the counters are made, so that no
channel thread allocates it while its stream starts.

Allocated lazily at the first value, ingest_lags_ms took its 2 x 16 KiB from each ingest thread's
malloc arena at the stream's first packet, right after the open; with 24 channels starting together
the threads then spent about twice as long in uninterruptible sleep on the memory-map lock, the
first samples aged 10-30 ms more and two to three times as many missed the deadline. These tests
pin the mechanism (no allocation by append, on any thread), not a timing.
"""

from __future__ import annotations

import threading
import tracemalloc
import unittest

from qsentry.metrics import counters
from qsentry.metrics.counters import ChannelCounters, CounterRegistry, Window

_WINDOWS = ("latencies_ms", "ages_ms", "ingest_lags_ms", "track_ms", "rules_ms", "events_ms")
_RECORD = {"latencies_ms": "record_latency", "ages_ms": "record_age", "ingest_lags_ms": "record_ingest_lag",
           "track_ms": "record_track", "rules_ms": "record_rules", "events_ms": "record_events"}


def _on_thread(fn) -> None:
    """Run ``fn`` on a new thread (as a channel or emit thread would) and re-raise its error."""
    err: list[BaseException] = []

    def run() -> None:
        try:
            fn()
        except BaseException as exc:  # pragma: no cover - reported below
            err.append(exc)

    t = threading.Thread(target=run, name="ingest-test")
    t.start()
    t.join(10)
    if err:
        raise err[0]


class WindowStorageAtConstructionTests(unittest.TestCase):
    def test_every_window_has_its_storage_before_the_first_value(self):
        c = CounterRegistry().channel("cam0")  # how Pipeline and the ingest worker make them
        for name in _WINDOWS:
            w = getattr(c, name)
            self.assertIsInstance(w, Window)
            self.assertEqual(len(w), 0, name)
            for buf, code in ((w._t, "q"), (w._v, "d")):
                self.assertIsNotNone(buf, f"{name}: storage still lazy")
                self.assertEqual((buf.typecode, len(buf)), (code, counters.WINDOW_VALUES), name)

    def test_the_first_value_on_a_channel_thread_allocates_nothing(self):
        c = ChannelCounters("cam0")
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]

            def first_values() -> None:
                for name in _WINDOWS:
                    getattr(c, _RECORD[name])(1.5)

            _on_thread(first_values)
            grown = tracemalloc.get_traced_memory()[0] - before
        finally:
            tracemalloc.stop()
        # The lazy version allocated 6 x 32 KiB here (plus a 16 KiB temporary each).
        self.assertLess(grown, 4096, f"first appends allocated {grown} bytes")
        self.assertEqual([len(getattr(c, n)) for n in _WINDOWS], [1] * len(_WINDOWS))

    def test_values_land_in_the_storage_made_at_construction(self):
        c = ChannelCounters("cam0")
        made = {n: (getattr(c, n)._t.buffer_info()[0], getattr(c, n)._v.buffer_info()[0]) for n in _WINDOWS}

        def fill() -> None:
            for k in range(counters.WINDOW_VALUES + 10):  # past one wrap of the ring
                for n in _WINDOWS:
                    getattr(c, _RECORD[n])(float(k))

        _on_thread(fill)
        for n in _WINDOWS:
            w = getattr(c, n)
            self.assertEqual((w._t.buffer_info()[0], w._v.buffer_info()[0]), made[n], n)
            self.assertEqual(len(w), counters.WINDOW_VALUES)
        snap = c.snapshot()
        self.assertEqual(snap["latency_ms"]["max"], float(counters.WINDOW_VALUES + 9))
        self.assertEqual(snap["latency_ms"]["n"], counters.WINDOW_VALUES)

    def test_an_empty_window_still_reads_empty(self):
        c = ChannelCounters("cam0")
        snap = c.snapshot()
        self.assertEqual(snap["latency_ms"], {"n": 0})
        self.assertEqual(snap["track_ms"], {"n": 0})
        self.assertNotIn("rules_ms", snap)  # a channel without rules: its windows stay empty and falsy
        self.assertFalse(c.rules_ms or c.events_ms)


if __name__ == "__main__":
    unittest.main()
