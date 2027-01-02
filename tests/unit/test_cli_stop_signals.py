"""``run`` and ``bench``: a second stop signal at any moment must not hang the process."""
import signal
import threading
import unittest
from pathlib import Path
from unittest import mock

from qsentry import app as app_module
from qsentry import cli


class StopEvent(threading.Event):
    """Gets one more SIGTERM while it is being set, and counts a ``set()`` inside a ``set()``: the real event holds a
    lock there that its thread cannot take twice, and hangs."""

    inside, nested = False, 0

    def set(self):
        if self.inside:
            self.nested += 1
            return
        self.inside = True
        signal.raise_signal(signal.SIGTERM)
        super().set()
        self.inside = False


class SecondStopSignalTests(unittest.TestCase):
    def run_pipeline(self, first_signal: bool) -> StopEvent:
        event = StopEvent()

        class FakePipeline:
            out_dir = status_path = Path("unused")
            stop_event = event

            def __init__(self, cfg):
                pass

            def start(self):
                pass

            def wait(self, duration_s):
                if first_signal:
                    signal.raise_signal(signal.SIGTERM)

            def stop(self):
                self.stop_event.set()

            def status(self):
                return {}

        before = signal.getsignal(signal.SIGTERM)
        with mock.patch.object(app_module, "Pipeline", FakePipeline):
            cli._run_pipeline(None, None)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)
        return event

    def test_second_signal_while_the_first_one_is_handled(self):
        event = self.run_pipeline(first_signal=True)
        self.assertTrue(event.is_set())
        self.assertEqual(event.nested, 0)

    def test_first_signal_while_stop_sets_the_event(self):  # the duration or the files ended just then
        event = self.run_pipeline(first_signal=False)
        self.assertTrue(event.is_set())
        self.assertEqual(event.nested, 0)


if __name__ == "__main__":
    unittest.main()
