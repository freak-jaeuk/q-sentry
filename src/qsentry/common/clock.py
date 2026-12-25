"""Clock providers.

Live operation and file input in video-clock mode differ only in the clock (MUST-13 AC2).

* ``LiveClock``: monotonic nanoseconds for ages and latencies, wall time for reporting. The
  monotonic-to-wall offset is re-read at most once per ``recheck_s``; a change of more than
  ``step_threshold_s`` (an NTP step, an operator ``date`` change) is counted as a clock step and
  logged, and later reports use the new offset (MUST-08 AC2 '시계 점프').
* ``VideoClock``: virtual time driven by the stream PTS. One instance per channel. Frame ages
  and latencies measured with it are in video time, so results do not depend on machine load.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Protocol

log = logging.getLogger(__name__)


class Clock(Protocol):
    live: bool

    def now_ns(self) -> int:
        """Current time in nanoseconds on this clock's timeline."""

    def wall_ns(self, t_ns: int) -> int:
        """Convert a time on this clock's timeline to Unix epoch nanoseconds (UTC)."""


class LiveClock:
    """Monotonic clock with a wall-time mapping that follows wall-clock steps."""

    live = True

    def __init__(self, recheck_s: float = 1.0, step_threshold_s: float = 1.0) -> None:
        self._recheck_ns = int(recheck_s * 1e9)
        self._threshold_ns = int(step_threshold_s * 1e9)
        self._lock = threading.Lock()
        self._offset = time.time_ns() - time.monotonic_ns()
        self._checked_ns = time.monotonic_ns()
        self.steps = 0
        self.last_step_s: float | None = None

    def now_ns(self) -> int:
        return time.monotonic_ns()

    def check(self) -> None:
        """Re-read the wall-clock offset now and count a step if it moved by more than the threshold."""
        mono = time.monotonic_ns()
        offset = time.time_ns() - mono
        with self._lock:
            self._checked_ns = mono
            delta = offset - self._offset
            if abs(delta) > self._threshold_ns:
                self.steps += 1
                self.last_step_s = round(delta / 1e9, 3)
                log.warning("wall clock stepped by %+.3f s (step #%d); reported times follow the new clock",
                            delta / 1e9, self.steps)
            self._offset = offset

    def wall_ns(self, t_ns: int) -> int:
        if time.monotonic_ns() - self._checked_ns >= self._recheck_ns:
            self.check()
        return t_ns + self._offset


class VideoClock:
    """Virtual clock advanced by the ingest thread from frame PTS.

    ``origin_wall_ns`` anchors PTS 0 of the channel to a wall time for reporting. The default
    of 0 keeps reported times equal to video time, which makes runs reproducible.
    """

    live = False

    def __init__(self, origin_wall_ns: int = 0) -> None:
        self._t = 0
        self._origin_wall_ns = origin_wall_ns
        self._lock = threading.Lock()

    def advance_to(self, t_ns: int) -> None:
        with self._lock:
            if t_ns > self._t:
                self._t = t_ns

    def now_ns(self) -> int:
        with self._lock:
            return self._t

    def wall_ns(self, t_ns: int) -> int:
        return self._origin_wall_ns + t_ns
