"""In-process frame transport: a preallocated slot pool and a FIFO of published slots.

Free slots are reused last-in first-out, so a lightly loaded pipeline keeps writing the same
few slots and the rest of the pool is never touched (it stays non-resident).
"""

from __future__ import annotations

import queue
import threading

import numpy as np

from ..common.types import SampleMeta
from .base import FrameLease, ReceivedFrame, TransportStats


class InProcTransport:
    def __init__(self, frame_shape: tuple[int, int, int], n_slots: int) -> None:
        if n_slots < 1:
            raise ValueError("n_slots must be >= 1")
        self.frame_shape = tuple(frame_shape)
        self._pool = np.empty((n_slots, *self.frame_shape), dtype=np.uint8)
        self._free: list[int] = list(range(n_slots - 1, -1, -1))  # pop() hands out slot 0 first
        self._lock = threading.Lock()
        self._slot_freed = threading.Condition(self._lock)
        self._queue: queue.Queue[tuple[SampleMeta, int | None] | None] = queue.Queue()
        self._closed = False
        self.n_slots = n_slots
        self.stats = TransportStats()

    def acquire(self, timeout_s: float = 0.0) -> FrameLease | None:
        """Lease a free slot. ``timeout_s`` > 0 waits for one; see ``base.py`` for drop counting."""
        with self._lock:
            if timeout_s > 0 and not self._free and not self._closed:
                self._slot_freed.wait_for(lambda: self._free or self._closed, timeout_s)
            if self._closed or not self._free:
                if timeout_s <= 0:
                    self.stats.dropped_no_slot += 1
                return None
            slot = self._free.pop()
        return FrameLease(slot=slot, array=self._pool[slot])

    def publish(self, lease: FrameLease, meta: SampleMeta) -> None:
        with self._lock:
            self.stats.published += 1
            depth = self._queue.qsize() + 1
            if depth > self.stats.max_queue_depth:
                self.stats.max_queue_depth = depth
        self._queue.put((meta, lease.slot))

    def publish_drop(self, meta: SampleMeta) -> None:
        """Send the metadata of a sample dropped for lack of a slot (no frame, nothing to release)."""
        self._queue.put((meta, None))

    def abandon(self, lease: FrameLease) -> None:
        self.release(lease.slot)

    def receive(self, timeout_s: float) -> ReceivedFrame | None:
        try:
            item = self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return None
        if item is None:
            return None
        meta, slot = item
        if slot is None:
            # Never index the pool with None: that returns the whole pool instead of failing.
            return ReceivedFrame(meta=meta, array=None, slot=None)
        self.stats.received += 1
        view = self._pool[slot]
        view.flags.writeable = False
        return ReceivedFrame(meta=meta, array=view, slot=slot)

    def release(self, slot: int) -> None:
        with self._lock:
            self._free.append(slot)
            self._slot_freed.notify()

    @property
    def closed(self) -> bool:
        return self._closed

    def pending(self) -> int:
        return self._queue.qsize()

    def free_slots(self) -> int:
        with self._lock:
            return len(self._free)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._slot_freed.notify_all()
        self._queue.put(None)
