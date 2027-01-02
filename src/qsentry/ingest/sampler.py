"""PTS-grid sampler (MUST-01 AC4).

Every decoded frame is offered in presentation order. The sampler keeps a grid
``g_k = origin + k * period`` in PTS time and selects, for each grid point, the first frame whose
PTS reaches ``g_k - d/2``, where ``d`` is the current frame-interval estimate. Because frames
are ``d`` apart, exactly one frame falls in ``[g_k - d/2, g_k + d/2)``, so the selected frame is
the one nearest to the grid point. The interval between selected frames is therefore
``period ± d``; for sources of 12.5 fps or more (d <= 80 ms) and period 200 ms this keeps every
interval within 200 ± 40 ms on a regular source:

* 25 fps (d=40 ms): every 5th frame, always 200 ms.
* 30 fps (d=33.3 ms): every 6th frame, always 200 ms.
* 29.97 fps (d=33.37 ms): mostly 200.2 ms; about once every 33 s 166.8 or 233.6 ms.
* 12.5 fps (d=80 ms): alternating 160 and 240 ms.
* 5 fps and slower: every frame.

The grid is re-anchored on a PTS discontinuity (backwards step, or a forward jump larger than
``max_gap_s``), which happens after a camera restart, a reconnect or a timestamp wrap.

``arrival_times``: the times are those at which the pictures came, so they vary by some ms. Pictures
about one ``period`` apart that lie half a period from the grid would then fall into the capture window
of the grid point before or after at random, and up to a quarter of them would be lost. For such a slow
source the grid follows the pictures: the next grid point is one ``period`` after the last sample.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


@dataclass(slots=True)
class SamplerStats:
    offered: int = 0
    selected: int = 0
    discontinuities: int = 0
    duplicate_pts: int = 0
    skipped_grid_points: int = 0  # grid points with no frame (source gaps), not processing loss


class PtsGridSampler:
    def __init__(self, period_s: float = 0.2, max_gap_s: float = 5.0, default_interval_s: float = 0.04) -> None:
        if period_s <= 0:
            raise ValueError("period_s must be positive")
        self.period = float(period_s)
        self.max_gap = float(max_gap_s)
        self._default_interval = float(default_interval_s)
        self._intervals: deque[float] = deque(maxlen=15)
        self._origin: float | None = None
        self._k = 0
        self._last_pts: float | None = None
        self.arrival_times = False
        self._missed = 0.0  # part of a period without a picture that is not counted yet (arrival times)
        self.stats = SamplerStats()

    @property
    def frame_interval(self) -> float:
        if not self._intervals:
            return self._default_interval
        ordered = sorted(self._intervals)
        return ordered[len(ordered) // 2]

    def reset(self) -> None:
        self._origin = None
        self._k = 0
        self._last_pts = None
        self._intervals.clear()

    def _anchor(self, pts_s: float) -> None:
        self._origin = pts_s
        self._k = 0

    def offer(self, pts_s: float) -> bool:
        """Offer the next frame (presentation order). Returns True if it is a sample."""
        self.stats.offered += 1
        last = self._last_pts
        if last is not None:
            delta = pts_s - last
            if delta == 0:
                # Repeated timestamp (broken stream or duplicated frame): never a new sample.
                self.stats.duplicate_pts += 1
                return False
            if delta < 0 or delta > self.max_gap:
                self.stats.discontinuities += 1
                self._intervals.clear()
                self._anchor(pts_s)
            else:
                self._intervals.append(delta)
        self._last_pts = pts_s

        if self._origin is None:
            self._anchor(pts_s)

        half = self.frame_interval / 2.0
        grid = self._origin + self._k * self.period
        if pts_s + 1e-9 < grid - half:
            return False

        if self.arrival_times and half >= 0.45 * self.period:
            self._missed += (pts_s - self._origin) / self.period - self._k
            skipped = max(0, int(self._missed))
            self._missed = max(-1.0, self._missed - skipped)
            self._anchor(pts_s)
            self._k = 1
        else:
            # Selected for grid point k. Advance k to the first grid point strictly later than this
            # frame's capture window, counting grid points that the source left without a frame.
            next_k = int(math.floor((pts_s + half - self._origin) / self.period)) + 1
            if next_k <= self._k:
                next_k = self._k + 1
            skipped = max(0, next_k - self._k - 1)
            self._k = next_k
        self.stats.skipped_grid_points += skipped
        self.stats.selected += 1
        return True


class AnalysisRateController:
    """Analysis-rate step-down under sustained overload (MUST-08 AC3: 5 -> 3 -> 2 fps).

    The sampler's grid stays at the base rate, so KPI-01 S_c still counts every 200 ms grid
    sample. The controller decides which grid samples are analysed: at a reduced level it keeps an
    evenly spread fraction of them (3/5, then 2/5 of the base rate); the rest are not analysed and
    count as ``dropped_rate``.

    Every ``window_s`` the channel runner reports cumulative outcome counts. If at least
    ``down_ratio`` of the samples analysed in the window missed (late, unless only because of B-frames,
    dropped for age or for lack of a slot), the rate steps one level down; the next judgement uses a fresh window. If at most
    ``up_ratio`` missed in ``up_windows`` consecutive windows, it steps one level up. Windows
    with fewer than ``min_samples`` outcomes are not judged. All values are proposals.

    The grid is one of media time. Of a camera that is caught up with (``PacketItem.hurried``: its timestamps run
    too fast, or it began with much older video) up to four times as many samples come as of another. The other
    cameras would pay for them: after a second's worth at once, at most ``HURRIED`` times the base rate is
    analysed in a second, and the rest counts as ``dropped_rate`` too. But never more than two samples in a row are
    left out, however unevenly they come: the lowest level leaves out as many, and with larger gaps the rules could
    miss what they look for.
    """

    LEVELS = (1.0, 0.6, 0.4)
    HURRIED = 1.5

    def __init__(self, base_fps: float, window_s: float = 10.0, down_ratio: float = 0.2, up_ratio: float = 0.02,
                 up_windows: int = 3, min_samples: int = 10) -> None:
        self.base_fps = float(base_fps)
        self.window_s = float(window_s)
        self.down_ratio = float(down_ratio)
        self.up_ratio = float(up_ratio)
        self.up_windows = int(up_windows)
        self.min_samples = int(min_samples)
        self.level = 0
        self.steps_down = 0
        self.steps_up = 0
        self._acc = 0.0
        self._quota, self._quota_at = 0.0, -math.inf  # samples in a hurry that may be analysed, and when that was so
        self._left_out = 0  # samples since the last one that was analysed
        self._window_start: float | None = None
        self._outcomes0 = 0
        self._missed0 = 0
        self._good_windows = 0

    @property
    def fps(self) -> float:
        return self.base_fps * self.LEVELS[self.level]

    def keep(self, hurried_at: float | None = None) -> bool:
        """For each grid sample: True if it is analysed at the current level. ``hurried_at``: the time (s), for a
        sample in a hurry."""
        self._left_out += 1
        if self.level > 0:
            self._acc = min(self._acc, 1.0) + self.LEVELS[self.level]
            if self._acc < 1.0 - 1e-9 and self._left_out < 3:
                return False
        if hurried_at is not None:
            more = (hurried_at - self._quota_at) * self.HURRIED * self.base_fps
            self._quota, self._quota_at = min(max(2.0, self.base_fps), self._quota + more), hurried_at
            if self._quota < 1.0 and self._left_out < 3:
                return False  # the next one instead, whatever the level
            self._quota -= 1.0
        if self.level > 0:
            self._acc -= 1.0
        self._left_out = 0
        return True

    def update(self, now_s: float, outcomes: int, missed: int) -> int:
        """Feed cumulative counts. Returns +1 after a step down, -1 after a step up, else 0."""
        if self._window_start is None:
            self._window_start, self._outcomes0, self._missed0 = now_s, outcomes, missed
            return 0
        if now_s - self._window_start < self.window_s:
            return 0
        n, bad = outcomes - self._outcomes0, missed - self._missed0
        self._window_start, self._outcomes0, self._missed0 = now_s, outcomes, missed
        if n < self.min_samples:
            return 0
        ratio = bad / n
        if ratio >= self.down_ratio:
            self._good_windows = 0
            if self.level < len(self.LEVELS) - 1:
                self.level += 1
                self.steps_down += 1
                self._acc = 0.0
                return 1
            return 0
        if ratio <= self.up_ratio and self.level > 0:
            self._good_windows += 1
            if self._good_windows >= self.up_windows:
                self._good_windows = 0
                self.level -= 1
                self.steps_up += 1
                self._acc = 0.0
                return -1
            return 0
        self._good_windows = 0
        return 0
