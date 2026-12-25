"""Event and candidate ids (analysis 7.3: ``event_id uuid``, UUIDv7 in operation).

* Live mode: UUIDv7 (RFC 9562, section 5.7): 48-bit Unix time in milliseconds, version 7, the
  12-bit ``rand_a`` field, variant ``10`` and 62 random bits (``os.urandom``). Within one
  factory the ids strictly increase: a new millisecond starts ``rand_a`` at a random value below
  2048, and later ids in the same millisecond (or after the wall clock stepped back) increment
  it as a counter (RFC 9562, section 6.2, method 1); a full counter moves on to the next
  millisecond.
* Video-clock mode: UUIDv8 (RFC 9562, section 5.8) from the first 128 bits of a SHA-256 over the
  identifying fields, with the version and variant bits set. Reruns over the same input give the
  same ids (MUST-13 AC2). Event ids hash the channel id, rule id, zone id, the per-key incident
  number and the first candidate's media time (6 decimals); candidate ids hash the channel id,
  sample number, the candidate's index in the sample, rule, zone, subject and media time.

Python 3.13's ``uuid`` module has no ``uuid7``/``uuid8`` and refuses version numbers above 5, so
the bit fields are set here.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import uuid
from typing import Callable

_VERSION_MASK = 0xF << 76
_VARIANT_MASK = 0x3 << 62
_RAND_A_MAX = 0xFFF


def _with_version(value: int, version: int) -> str:
    value = (value & ~_VERSION_MASK & ~_VARIANT_MASK) | (version << 76) | (0x2 << 62)
    return str(uuid.UUID(int=value))


def uuid8_from(*parts: object) -> str:
    """Deterministic UUIDv8 text from the given fields (joined with a unit separator)."""
    name = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return _with_version(int.from_bytes(hashlib.sha256(name).digest()[:16], "big"), 8)


class EventIdFactory:
    """Ids for incidents (``event_id``) and candidates (``candidate_id``).

    ``live`` selects UUIDv7 (time-ordered, random) or deterministic UUIDv8. Thread-safe.
    """

    def __init__(self, live: bool, *, time_ns: Callable[[], int] = time.time_ns,
                 urandom: Callable[[int], bytes] = os.urandom) -> None:
        self.live = bool(live)
        self._time_ns = time_ns
        self._urandom = urandom
        self._lock = threading.Lock()
        self._last_ms = -1
        self._counter = 0

    def uuid7(self) -> str:
        ms = self._time_ns() // 1_000_000
        rnd = int.from_bytes(self._urandom(10), "big")
        with self._lock:
            if ms > self._last_ms:
                counter = (rnd >> 62) & 0x7FF  # random start, room left to count up
            else:  # same millisecond or the wall clock went back: keep the order with the counter
                ms = self._last_ms
                counter = self._counter + 1
                if counter > _RAND_A_MAX:
                    ms += 1
                    counter = (rnd >> 62) & 0x7FF
            self._last_ms, self._counter = ms, counter
        value = ((ms & 0xFFFF_FFFF_FFFF) << 80) | (counter << 64) | (rnd & ((1 << 62) - 1))
        return _with_version(value, 7)

    def event_id(self, channel_id: str, rule_id: str, zone_id: str, number: int, t_s: float) -> str:
        if self.live:
            return self.uuid7()
        return uuid8_from("qsentry.event.v1", channel_id, rule_id, zone_id, int(number), f"{t_s:.6f}")

    def candidate_id(self, channel_id: str, seq: int, index: int, rule_id: str, zone_id: str, subject: str,
                     t_s: float) -> str:
        if self.live:
            return self.uuid7()
        return uuid8_from("qsentry.candidate.v1", channel_id, int(seq), int(index), rule_id, zone_id, subject,
                          f"{t_s:.6f}")
