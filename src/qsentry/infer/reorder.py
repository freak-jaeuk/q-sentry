"""Per-channel reorder buffer.

AsyncInferQueue completes requests out of order (measured: 1, 2, 3, 4, 0, 5, 7, 6, ...). The
tracker and rules need each channel's results in sample order, and video-clock runs must be
reproducible, so results are released strictly by sequence number per channel. Samples that
were dropped before inference are marked as skipped so the buffer does not wait for them.
"""

from __future__ import annotations

import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class ReorderBuffer(Generic[T]):
    def __init__(self) -> None:
        self._next: dict[int, int] = {}
        self._pending: dict[int, dict[int, T | None]] = {}
        self._lock = threading.Lock()

    def _release(self, channel: int) -> list[T]:
        out: list[T] = []
        pending = self._pending.setdefault(channel, {})
        nxt = self._next.setdefault(channel, 0)
        while nxt in pending:
            item = pending.pop(nxt)
            if item is not None:
                out.append(item)
            nxt += 1
        self._next[channel] = nxt
        return out

    def push(self, channel: int, seq: int, item: T) -> list[T]:
        """Add a completed item; return the items now releasable in order."""
        with self._lock:
            if seq < self._next.setdefault(channel, 0):
                return [item]  # late duplicate or reset: pass through rather than lose it
            self._pending.setdefault(channel, {})[seq] = item
            return self._release(channel)

    def skip(self, channel: int, seq: int) -> list[T]:
        """Mark a sequence number that will never produce an item."""
        with self._lock:
            if seq < self._next.setdefault(channel, 0):
                return []
            self._pending.setdefault(channel, {})[seq] = None
            return self._release(channel)

    def skip_range(self, channel: int, start: int, stop: int) -> list[T]:
        """Mark sequence numbers ``start <= s < stop`` as skipped (never received upstream).

        Only pass numbers that are known not to be in flight; in-flight items are not in the
        pending map until they complete, so they cannot be distinguished here. A range that starts
        at the next expected number with nothing pending inside it is skipped in one step (a
        channel first seen at a high number, e.g. after the inference process restarted while its
        ingest worker kept counting, would otherwise cost one step per number).
        """
        with self._lock:
            nxt = self._next.setdefault(channel, 0)
            pending = self._pending.setdefault(channel, {})
            lo = max(start, nxt)
            if lo == nxt and stop > nxt and not any(nxt <= s < stop for s in pending):
                self._next[channel] = stop
            else:
                for s in range(lo, stop):
                    pending.setdefault(s, None)
            return self._release(channel)

    def waiting(self, channel: int) -> int:
        with self._lock:
            return len(self._pending.get(channel, {}))

    def channels(self) -> list[int]:
        with self._lock:
            return sorted(self._pending)

    def drain(self, channel: int) -> list[T]:
        """Release everything still pending for ``channel`` in sequence order, gaps included.

        Used at shutdown: a result that never completed must not hold back the ones behind it.
        """
        with self._lock:
            pending = self._pending.get(channel, {})
            out = [pending[s] for s in sorted(pending) if pending[s] is not None]
            if pending:
                self._next[channel] = max(pending) + 1
            pending.clear()
            return out
