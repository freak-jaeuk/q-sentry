"""Frame transport contract.

The producer (a channel runner) leases a fixed-size slot, writes the resized frame into
``lease.array`` and publishes it with its metadata. The consumer (the inference engine)
receives ``(meta, array, slot)`` and releases the slot as soon as the frame has been handed to
the inference runtime.

Slot shortage:

* ``acquire(timeout_s=0.0)`` (live mode) returns ``None`` at once when no slot is free and counts
  the drop in ``stats.dropped_no_slot``. Only this non-blocking failure is a drop.
* ``acquire(timeout_s > 0)`` waits up to ``timeout_s`` for a slot (video-clock mode loops on it,
  so no sample is lost, MUST-13 AC2). An expired wait returns ``None`` and is not a drop; the
  caller retries or gives up when it is stopped or the transport is closed.
* A sample the producer drops for lack of a slot still keeps its sequence number. The producer
  sends its metadata with ``publish_drop(meta)``; the consumer then receives a ``ReceivedFrame``
  whose ``array`` and ``slot`` are ``None`` (nothing to release) and writes a
  ``dropped_no_slot`` record, so every sample has one result line.

Losses: ``publish`` may return ``False`` when the transport lost the sample on the way (the
shared-memory transport: no consumer, socket full, connection broken). The producer counts it in
``dropped_transport``; the consumer sees a sequence gap. ``None`` (in-process) or ``True`` means
delivered.

Implementations: ``InProcTransport`` (threads in one process) and the shared-memory slot ring for
separate ingest and inference processes (``shm.py``, analysis 6.2 프레임 전달).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..common.types import SampleMeta


@dataclass(slots=True)
class FrameLease:
    slot: int
    array: np.ndarray  # writable, shape = transport.frame_shape, dtype uint8


@dataclass(slots=True)
class ReceivedFrame:
    meta: SampleMeta
    array: np.ndarray | None  # read-only view of the slot, valid until release(slot); None for a drop record
    slot: int | None  # None for a drop record (publish_drop): nothing to release


@dataclass(slots=True)
class TransportStats:
    published: int = 0
    received: int = 0
    dropped_no_slot: int = 0
    max_queue_depth: int = 0


class FrameTransport(Protocol):
    frame_shape: tuple[int, int, int]
    stats: TransportStats

    @property
    def closed(self) -> bool:
        """True after ``close`` (optional: a transport that cannot be closed may leave it out)."""

    def acquire(self, timeout_s: float = 0.0) -> FrameLease | None: ...

    def publish(self, lease: FrameLease, meta: SampleMeta) -> bool | None: ...

    def publish_drop(self, meta: SampleMeta) -> bool | None: ...

    def abandon(self, lease: FrameLease) -> None: ...

    def receive(self, timeout_s: float) -> ReceivedFrame | None: ...

    def release(self, slot: int) -> None: ...

    def pending(self) -> int: ...

    def free_slots(self) -> int: ...

    def close(self) -> None: ...
