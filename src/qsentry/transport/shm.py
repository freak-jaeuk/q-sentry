"""Shared-memory frame transport between processes (analysis 6.1, 6.2 프레임 전달).

One ``ShmProducer`` runs in every ingest worker process (qs-ingest@N) and owns a slot ring: a
POSIX shared-memory segment with a header page and ``n_slots`` fixed-size frame slots. One
``ShmConsumer`` runs in the inference process (qs-infer) and attaches to all producers. The pair
implements the ``FrameTransport`` contract of ``base.py``: the producer provides ``acquire``,
``publish``, ``publish_drop`` and ``abandon``; the consumer provides ``receive`` and ``release``.

Control channel
    A Unix domain socket of type SOCK_SEQPACKET (reliable, ordered, message boundaries kept).
    The consumer listens; each producer connects and sends HELLO with its segment name and
    layout. The consumer attaches the segment, checks its header and answers WELCOME, or REJECT
    with a reason. Then the producer sends one PUBLISH per frame: a fixed ``struct`` record with
    the slot index and every field of ``SampleMeta`` and its ``ResizeInfo``, followed by the
    channel id and the capture source in UTF-8. A sample the producer dropped for lack of a slot
    travels as the same record with the slot field set to ``DROP_SLOT`` (``publish_drop``): the
    consumer hands it out as a ``ReceivedFrame`` without array and slot, so the sample still gets
    its ``dropped_no_slot`` result. The consumer sends RELEASE for every slot it is done with,
    always to the producer that owns the slot. A producer may also send REPORT (an opaque
    payload such as JSON channel counters; the consumer keeps the latest one per worker) and BYE
    before a clean close. A report larger than one record (``MAX_REPORT_BYTES``) travels
    zlib-compressed in REPORT_PART records sent in order on one connection (protocol 4; a part
    waits briefly for room in the socket); the consumer keeps it once every part has arrived.
    The consumer may send FEEDBACK (an opaque payload, e.g. the inference
    side's per-channel outcome counters that the ingest worker's analysis-rate control needs);
    the producer keeps the latest one and passes it to ``on_feedback``.

Commands (protocol 3)
    The consumer may send COMMAND records to one producer (``send_command``; analysis 6.1: the
    event side asks the ingest worker that owns a channel to cut a clip): a uint64 command id and
    an opaque payload. The producer answers with COMMAND_RESULT records (``send_command_result``):
    the command id, a final flag and an opaque payload. A command may get several results (a clip
    reports GENERATING, then COMPLETE); exactly one is final, and at most ``max_partial_results``
    (16) are not: one more is a protocol violation. Each side sends with MSG_DONTWAIT and
    queues what does not fit into the socket (bounded, in order). Every command that
    ``send_command`` accepted gets exactly one final result on the consumer side: the producer's,
    or one with ``error`` set when the connection ends first (worker lost, closed or quarantined,
    consumer closed). Commands never move to a later connection or generation, and a producer
    sends a result only on the connection its command came on. A result for a command id the
    connection does not have open (unknown, not sent yet, already final, another worker's) is
    counted and ignored; a COMMAND from a producer or a malformed COMMAND_RESULT is a protocol
    violation like any other.

Segments
    ``SharedMemory(create=True, track=False)``: no resource tracker of either process may remove
    a segment behind the other's back (separate services each run their own tracker). The name
    is ``qs_<instance>_w<worker>_g<generation>`` and the mode the producer's ``mode`` (default
    ``SEGMENT_MODE`` 0660 for a layout of separate services, whose group is the creating process's
    group, so producer and consumer services need a common group; the built-in layout of
    ``qsentry.app``, where every process runs as one user, passes 0600). The size is reserved
    with ``posix_fallocate``, so a full /dev/shm fails at start-up instead of raising SIGBUS on a
    later frame write. The header records the creating pid; the consumer attaches a segment only
    when that pid is the one the producer states in its HELLO (against stale or mixed-up segments;
    who may connect is decided by the socket's mode).

Slot safety: the producer never writes a slot the consumer may still read
    * A producer slot is FREE, LEASED (a channel thread writes it) or IN_FLIGHT (published). It is
      FREE again only after a RELEASE for it, or after the connection has ended.
    * ``publish`` and ``abandon`` accept only the lease object ``acquire`` returned, then make that
      lease's array read-only, so a stale or forged lease can neither publish a slot another
      thread is writing nor write into a slot it no longer owns.
    * ``ReceivedFrame.slot`` is a token unique to one hand-out (hand-out counter << 16 | slot
      index). A token released twice, or never handed out, is counted and ignored: it cannot
      release a later frame that reuses the slot.
    * The consumer closes a producer's socket only when none of that producer's frames is handed
      out, whatever ended the connection (EOF, a read error, a zero-length record, a protocol
      violation). Until then a producer that is still alive sees the connection open and keeps
      the slots in flight.
    * Frame bytes written before the PUBLISH send are visible after the matching receive (and the
      consumer's reads finish before its RELEASE send): both ends are system calls on one socket
      queue, which the kernel serialises with locks.

Ownership and failures
    * A producer holds an ``flock`` on ``<lock_dir>/qs_<instance>_w<worker>.lock`` while it lives,
      so at most one producer per (instance, worker) exists. At start-up it unlinks every segment
      an earlier producer with its worker id left behind (with the lock held they can only be
      stale; one it cannot remove is logged and skipped) and takes a generation above all of
      them. A clean ``close`` unlinks its segment and its lock file; the consumer's ``close``
      removes the socket file and its lock file.
    * The consumer serves one connection per worker id. A second HELLO for a worker whose
      connection is still open is rejected, after the open connection's queued records (a dead
      producer's EOF among them) have been read.
    * Consumer gone (EOF or ECONNRESET on the producer side): the producer takes back every slot
      in flight and reconnects in the background. Samples offered meanwhile are dropped and
      counted (``acquire`` returns ``None``).
    * Producer gone: the consumer reads what the producer sent before it went (after an
      ECONNRESET too, so a final REPORT and BYE are not lost), discards that producer's queued
      frames, never writes to its socket again, and unmaps its segment once the frames already
      handed out are released. It does not unlink the segment, because in production it may lack
      the permission. The restarted producer or ``sweep_segments`` (supervisor) removes it. What it
      read of each channel on that connection (drop records, numbers never read, frames discarded
      unread) is then fixed in ``ProducerInfo.seqs``: the supervisor accounts with it for the
      samples of a worker that died between two reports.
    * The consumer holds ``<socket>.lock``; a new consumer removes a stale socket file only while
      it holds that lock.
    * Lock files are opened without following a symbolic link (``O_NOFOLLOW``) and used only when
      they are a regular file with a single name; consumer and producer also refuse one owned by
      another user before they truncate it and write their pid. A link or hard link planted in a
      shared run directory therefore raises ``ShmTransportError`` and its target stays untouched.
      The sweeps (``sweep_segments``, ``sweep_locks``) create no file at all. The consumer sets
      its socket's mode without following a link either: a name swapped between ``bind`` and
      the mode change raises ``ShmTransportError`` and the swapped-in target stays untouched.
      The consumer's socket and lock file get the consumer's ``mode``, a producer's segment and
      lock file the producer's ``mode`` (created with it, and set with ``fchmod`` when taken, so
      a lock file left with another mode is narrowed).
    * Channel ownership (``set_channel_owners``): with a map of channel index -> worker id set, a
      PUBLISH record (frame or drop record) for a channel the connection's worker does not own is
      a protocol violation (``foreign_channel_frames``): the record is never handed out and the
      connection is quarantined. Without a map every channel is accepted.
    * Reports: any exception while handling a REPORT or REPORT_PART record (parts out of order,
      joining, inflating, anything else) quarantines the connection and counts ``bad_reports``;
      it never leaves ``receive``. ``reject_report`` does the same for a report the reader of
      ``ProducerInfo.report`` (the supervisor) cannot use.
    * Backpressure: when no slot is free, ``acquire`` returns ``None`` and counts the drop (or
      waits, see ``acquire``'s ``timeout_s`` and the producer's ``wait_for_slot_s``).
    * Free slots are reused last-in first-out, so a lightly loaded worker keeps writing the same
      few slots and the rest of the ring is never touched.

Linux only: /dev/shm, SOCK_SEQPACKET, SO_PEERCRED, flock.
"""

from __future__ import annotations

import errno
import fcntl
import logging
import mmap
import operator
import os
import re
import selectors
import socket
import stat
import struct
import threading
import time
import zlib
from collections import deque
from dataclasses import dataclass, field, fields, replace
from multiprocessing import shared_memory
from pathlib import Path
from typing import Callable, Mapping, NamedTuple

import numpy as np

from ..common.masking import mask_text, safe_exc
from ..common.types import ResizeInfo, ResizeMode, SampleMeta
from .base import FrameLease, ReceivedFrame, TransportStats

log = logging.getLogger(__name__)

PROTOCOL_VERSION = 5  # 2: drop records (DROP_SLOT) and FEEDBACK; 3: COMMAND and COMMAND_RESULT; 4: REPORT_PART;
# 5: reorder_ns in PUBLISH
SHM_DIR = Path("/dev/shm")
SEGMENT_MODE = 0o660
SOCKET_MODE = 0o660
# Per producer. Every in-flight slot has one PUBLISH (producer -> consumer) or one RELEASE
# (consumer -> producer) queued at most; 256 records stay well inside one socket buffer
# (measured on this host: 555 records of 150 bytes fit in the 416 KiB maximum).
MAX_SLOTS = 256
MAX_REPORT_BYTES = 60_000  # one record's payload: REPORT, REPORT_PART, FEEDBACK, COMMAND, COMMAND_RESULT
MAX_COMMAND_BYTES = MAX_REPORT_BYTES
# A report larger than one record travels zlib-compressed in REPORT_PART records (JSON channel
# counters shrink about 10 to 20 times: 128 channels of about 1.2 KB fit in one part).
MAX_REPORT_TOTAL_BYTES = 4 << 20  # the largest report send_report takes (uncompressed)
MAX_REPORT_PARTS = 16  # REPORT_PART records of one report at most
DROP_SLOT = 0xFFFFFFFF  # slot field of a drop record (publish_drop): no frame, nothing to release

# Command channel bounds (proposed defaults of the ShmConsumer and ShmProducer keyword arguments).
# The socket itself holds about 330 records of 300 bytes, or 7 of the maximum size, on this host.
MAX_PENDING_COMMANDS = 256  # consumer, per producer connection: accepted commands without a final result
COMMAND_QUEUE_BYTES = 1 << 20  # consumer, per producer: COMMAND records waiting for room in the socket
RESULT_INBOX_BYTES = 4 << 20  # consumer: result payloads that poll_command_results has not taken yet
MAX_PARTIAL_RESULTS = 16  # consumer, per command: non-final results; one more is a protocol violation
MAX_OPEN_COMMANDS = 256  # producer: received commands without a final result
COMMAND_INBOX_BYTES = 1 << 20  # producer: command payloads waiting for poll_commands
RESULT_QUEUE_BYTES = 1 << 20  # producer: COMMAND_RESULT records waiting for room in the socket

_LAYOUT_VERSION = 1
_MAGIC = b"QSSLOTS\x00"
_PAGE = mmap.PAGESIZE
_SLOT_BITS = 16  # ReceivedFrame.slot = (hand-out counter << 16) | slot index
_SLOT_MASK = (1 << _SLOT_BITS) - 1
_SOCKET_BUFFER_BYTES = 4 << 20  # requested; Linux caps it at 2 x net.core.{w,r}mem_max
_RECV_BYTES = MAX_REPORT_BYTES + 1024
_SEND_FLAGS = socket.MSG_DONTWAIT | socket.MSG_NOSIGNAL
_SUN_PATH_MAX = 107
_HOUSEKEEPING_S = 0.05
_ACCEPT_PAUSE_S = 0.5  # no accept() for this long after it failed with EMFILE and the like
_LOG_REPEAT_S = 60.0  # an identical warning (reject reason, accept failure) at most this often
# A second close() waits at most this long for the first (which joins its thread for up to 5 s and,
# in the producer, then waits up to _LEASE_END_WAIT_S for leases).
_CLOSE_WAIT_S = 10.0
_LEASE_END_WAIT_S = 2.0  # producer close(): waits at most this long for leases still held to end
_RESULT_RETRY_S = 0.05  # producer: while results wait for room in the socket, the connection thread retries this often
_IDLE_WAKE_S = 1.0  # producer: otherwise it wakes this often (bounds the wait of a result queued meanwhile)
# Producer: the REPORT_PART records of one report wait for room in the socket at most this long in
# all (one report interval; the next report replaces it), looking again this often. The socket
# holds about 7 records of the maximum size, a report up to MAX_REPORT_PARTS.
_REPORT_WAIT_S = 0.5
_REPORT_RETRY_S = 0.005
_IDLE_IO_NS = 200_000_000  # consumer: poll_command_results reads itself when receive() has not run for 0.2 s ...
_IDLE_READY_MAX = 4096  # ... and while fewer samples than this wait for receive() (drop records are unbounded)
_RESULT_OVERHEAD = 128  # consumer: inbox bytes charged per result besides its payload and error text
_ERROR_TEXT_MAX = 2000  # bytes of an error reason carried in a COMMAND_RESULT
_NO_REASON = "error result without a reason"
_INBOX_FULL = "result dropped: the consumer's result inbox is full"

_INSTANCE_RE = re.compile(r"[A-Za-z0-9]{1,32}")
# Canonical numbers only (ASCII digits, no leading zero), so every (worker, generation) has one name.
_SEGMENT_RE = re.compile(r"qs_([A-Za-z0-9]{1,32})_w(0|[1-9][0-9]{0,8})_g(0|[1-9][0-9]{0,17})")

_T_HELLO, _T_WELCOME, _T_REJECT, _T_PUBLISH, _T_RELEASE, _T_REPORT, _T_BYE, _T_FEEDBACK = 1, 2, 3, 4, 5, 6, 7, 8
_T_COMMAND, _T_COMMAND_RESULT, _T_REPORT_PART = 9, 10, 11

# HELLO: type, protocol version, worker id, generation, pid, n_slots, frame h, w, c, slot stride,
# data offset, segment size, len(instance id), len(segment name); then both names (ASCII).
_HELLO_FMT = struct.Struct("<BHIQiIIIIQQQBB")
# WELCOME: type, protocol version, consumer pid, connection id. REJECT: type + UTF-8 reason.
_WELCOME_FMT = struct.Struct("<BHiI")
# PUBLISH: type, flags, resize mode, len(channel id), len(capture source), slot, channel_idx,
# seq, pts, pts_s, t_recv_ns, t_capture_ns, t_sampled_ns, t_publish_ns, src_w, src_h, dst_w,
# dst_h, scale_x, scale_y, pad_x, pad_y, reorder_ns, publish counter; then channel id and capture source.
_PUBLISH_FMT = struct.Struct("<BBBBBIIqqdqqqqIIIIddiiqQ")
# RELEASE: type, count, then count x uint32 slot index.
_RELEASE_FMT = struct.Struct("<BH")
_RELEASE_ONE = struct.Struct("<BHI")
# Segment header at offset 0: magic, layout version, protocol version, instance id, worker id,
# generation, creator pid, n_slots, frame h, w, c, slot stride, data offset, creation wall time.
_SEG_HEADER = struct.Struct("<8sHH32sIQiIIIIQQq")
_UCRED = struct.Struct("3i")
# COMMAND (consumer -> producer): type, command id; then the payload.
_COMMAND_FMT = struct.Struct("<BQ")
# COMMAND_RESULT (producer -> consumer): type, flags, command id; then the payload. With
# _RESULT_ERROR (valid only together with _RESULT_FINAL) the payload is a UTF-8 reason.
_RESULT_FMT = struct.Struct("<BBQ")
_RESULT_FINAL, _RESULT_ERROR = 0x01, 0x02
# REPORT_PART (producer -> consumer): type, report number, part index, part count; then the next
# slice of the report's zlib stream (MAX_REPORT_BYTES at most). The parts of one report go in
# order on one connection, no other REPORT or REPORT_PART between them (PUBLISH and the other
# records may come between); the consumer keeps a report only when all of them arrived.
_REPORT_PART_FMT = struct.Struct("<BIHH")
# struct timeval values for SO_RCVTIMEO on the producer's connection socket
_RCVTIMEO_RETRY = struct.pack("@ll", 0, int(_RESULT_RETRY_S * 1e6))
_RCVTIMEO_IDLE = struct.pack("@ll", int(_IDLE_WAKE_S), int(_IDLE_WAKE_S % 1 * 1e6))

_FLAG_KEYFRAME = 0x01
_MODE_CODE = {ResizeMode.STRETCH: 0, ResizeMode.LETTERBOX: 1}
_CODE_MODE = {code: mode for mode, code in _MODE_CODE.items()}

_FREE, _LEASED, _IN_FLIGHT = 0, 1, 2


class ShmTransportError(RuntimeError):
    """Configuration or environment problem of the shared-memory transport."""


class _ProtocolError(ValueError):
    pass


class _LimitedLog:
    """Logs each key at most once per ``interval_s`` and says how many repeats it held back."""

    def __init__(self, interval_s: float = _LOG_REPEAT_S) -> None:
        self._interval_ns = int(interval_s * 1e9)
        self._seen: dict[str, list[int]] = {}  # key -> [last logged ns, held back since]

    def __call__(self, level: int, key: str, msg: str, *args) -> None:
        now = time.monotonic_ns()
        entry = self._seen.get(key)
        if entry is not None and now - entry[0] < self._interval_ns:
            entry[1] += 1
            return
        if entry is not None and entry[1]:
            msg += " (%d more like this since the last report)"
            args = (*args, entry[1])
        if len(self._seen) >= 256:
            self._seen.clear()
        self._seen[key] = [now, 0]
        log.log(level, msg, *args)


# ---------------------------------------------------------------------------------- naming
class SegmentId(NamedTuple):
    name: str
    instance_id: str
    worker_id: int
    generation: int


def check_instance_id(instance_id: str) -> str:
    if not isinstance(instance_id, str) or not _INSTANCE_RE.fullmatch(instance_id):
        raise ValueError(f"instance_id must be 1-32 ASCII letters or digits, got {instance_id!r}")
    return instance_id


def _check_worker_id(worker_id: int) -> int:
    worker_id = int(worker_id)
    if not 0 <= worker_id < 10**9:
        raise ValueError(f"worker_id must be within 0..999999999, got {worker_id}")
    return worker_id


def segment_name(instance_id: str, worker_id: int, generation: int) -> str:
    check_instance_id(instance_id)
    worker_id = _check_worker_id(worker_id)
    if not 0 <= int(generation) < 10**18:
        raise ValueError(f"generation must be within 0..10**18-1, got {generation}")
    return f"qs_{instance_id}_w{worker_id}_g{int(generation)}"


def parse_segment_name(name: str) -> SegmentId | None:
    m = _SEGMENT_RE.fullmatch(name)
    if m is None:
        return None
    return SegmentId(name, m[1], int(m[2]), int(m[3]))


def list_segments(instance_id: str) -> list[SegmentId]:
    """Segments of ``instance_id`` that exist in /dev/shm, sorted by worker and generation."""
    check_instance_id(instance_id)
    try:
        names = os.listdir(SHM_DIR)
    except FileNotFoundError:
        return []
    found = [s for s in map(parse_segment_name, names) if s is not None and s.instance_id == instance_id]
    return sorted(found, key=lambda s: (s.worker_id, s.generation))


def worker_lock_path(lock_dir: str | os.PathLike, instance_id: str, worker_id: int) -> Path:
    return Path(lock_dir) / f"qs_{check_instance_id(instance_id)}_w{_check_worker_id(worker_id)}.lock"


def sweep_segments(instance_id: str, lock_dir: str | os.PathLike, worker_id: int | None = None) -> list[str]:
    """Unlink segments of ``instance_id`` whose producer is gone (its worker lock is free).

    For the supervisor: after reaping a worker that will not be restarted, and at service start
    and stop. Segments of live producers (lock held) are left alone, and so is a segment that
    cannot be removed (logged). Returns the removed names.

    Creates no file: an existing lock file is locked while the segment is unlinked (so no
    producer of that worker starts meanwhile); without one, no producer of that worker is alive
    (each holds its lock file from start to close), and a producer starting meanwhile numbers its
    segment above every one it finds, so unlinking the old name cannot hit it. A lock path that
    is a symbolic link or not a plain file is refused: that segment stays (logged).
    """
    removed: list[str] = []
    for seg in list_segments(instance_id):
        if worker_id is not None and seg.worker_id != worker_id:
            continue
        lock_path = worker_lock_path(lock_dir, instance_id, seg.worker_id)
        try:
            fd = _try_lock(lock_path, create=False)
        except FileNotFoundError:
            fd = None
        except (OSError, ShmTransportError) as exc:
            log.warning("cannot check the owner of segment %s: %s", seg.name, exc)
            continue
        else:
            if fd is None:
                continue  # a live producer holds it
        try:
            if _unlink_segment(seg.name):
                removed.append(seg.name)
        finally:
            if fd is not None:
                _drop_lock(lock_path, fd)
    if removed:
        log.info("unlinked %d stale segment(s): %s", len(removed), ", ".join(removed))
    return removed


_LOCK_RE = re.compile(r"qs_([A-Za-z0-9]{1,32})_w(0|[1-9][0-9]{0,8})\.lock")


def sweep_locks(instance_id: str, lock_dir: str | os.PathLike) -> list[str]:
    """Remove worker lock files of ``instance_id`` in ``lock_dir`` that no live producer holds (a
    producer killed with SIGKILL leaves its lock file; the kernel has released the lock). For the
    supervisor at service stop, after ``sweep_segments``. Returns the removed file names. Creates
    no file, and leaves alone (logged) a name that is a symbolic link or not a plain file."""
    check_instance_id(instance_id)
    removed: list[str] = []
    try:
        names = sorted(os.listdir(lock_dir))
    except FileNotFoundError:
        return removed
    for name in names:
        m = _LOCK_RE.fullmatch(name)
        if m is None or m[1] != instance_id:
            continue
        path = Path(lock_dir) / name
        try:
            fd = _try_lock(path, create=False)
        except FileNotFoundError:
            continue  # gone meanwhile
        except (OSError, ShmTransportError) as exc:
            log.warning("cannot check lock file %s: %s", path, exc)
            continue
        if fd is not None:
            _drop_lock(path, fd)
            removed.append(name)
    return removed


def _unlink_segment(name: str) -> bool:
    """Remove a segment name. False when it is already gone, or cannot be removed (logged):
    a stale segment of another user in the sticky /dev/shm must not stop a worker from starting."""
    try:
        os.unlink(SHM_DIR / name)  # what shm_unlink(3) does on Linux
        return True
    except FileNotFoundError:
        return False
    except OSError as exc:
        log.warning("cannot remove segment %s: %s", name, exc)
        return False


def _unlink_own_segment(name: str, ident: tuple[int, int] | None) -> None:
    """Unlink ``name`` only if it still is the file we created (``ident`` = st_dev, st_ino)."""
    if ident is not None:
        try:
            st = os.stat(SHM_DIR / name)
        except FileNotFoundError:
            return
        if (st.st_dev, st.st_ino) != ident:
            log.warning("%s was replaced by another file; leaving it alone", SHM_DIR / name)
            return
    _unlink_segment(name)


class _AttachedSegment(shared_memory.SharedMemory):
    """A producer's segment as the consumer maps it. ``unlink`` does nothing: when attaching fails
    after shm_open (an OSError from fstat or mmap, e.g. ENOMEM), CPython's SharedMemory unlinks
    the name, which would take a live producer's ring away for good. The consumer never removes
    segments; producers and ``sweep_segments`` do."""

    def unlink(self) -> None:
        pass


def _keep_mapping(shm: shared_memory.SharedMemory) -> None:
    """Close ``shm`` without unmapping it: the mapping goes to the frame views that may still use it.

    numpy views of a segment keep its mmap object as their base but hold no buffer export, so
    ``SharedMemory.close()`` unmaps the memory under a live view without raising BufferError, and
    the next access through the view is a SIGSEGV (measured with Python 3.13.5 and numpy 2.4.6).
    A segment whose frames may still be in use (a producer lease that outlived ``close()``, a
    frame the consumer handed out and ``close()`` found unreleased) is therefore closed this way:
    the SharedMemory object lets go of its memoryview and its mmap object and closes only its
    descriptor, and reference counting unmaps the mmap object when the last view is gone (at
    once when there is none). Nothing else unmaps it, not even ``SharedMemory.__del__`` when the
    interpreter exits. Its name is unlinked as usual. Relies on CPython's ``SharedMemory._buf``
    and ``_mmap`` (3.8 to 3.13)."""
    shm._buf = None  # not released: an export still held from it keeps it, and the mmap, alive
    shm._mmap = None
    shm.close()  # only the descriptor is left


# ---------------------------------------------------------------------------------- OS helpers
def _open_lock(path: Path, create: bool, mode: int = 0o660) -> int | None:
    """Open a lock file for flock. Never through a symbolic link (O_NOFOLLOW: a dangling link
    creates nothing), and only a regular file with one name: a link someone planted in a shared
    run directory must not make us lock, truncate or chmod its target. Refusals raise
    ``ShmTransportError``; a missing file (``create`` False) raises ``FileNotFoundError``.

    None when the regular file we opened has no name any more (no links): its holder unlinked it
    right after our open, as ``_drop_lock`` does before it unlocks. The caller opens the name
    again; that is the ordinary hand-over, not a planted file."""
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC | (os.O_CREAT if create else 0)
    try:
        fd = os.open(path, flags, mode)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ShmTransportError(f"lock file {path} is a symbolic link; refusing to use it") from None
        raise
    try:
        st = os.fstat(fd)
    except BaseException:
        os.close(fd)
        raise
    if stat.S_ISREG(st.st_mode) and st.st_nlink == 0:
        os.close(fd)
        return None
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        os.close(fd)
        raise ShmTransportError(f"lock file {path} is not a regular file with a single name "
                                f"(mode {st.st_mode:o}, {st.st_nlink} links); refusing to use it")
    return fd


def _try_lock(path: Path, create: bool = True, mode: int = 0o660) -> int | None:
    """flock ``path`` without waiting. Holders unlink the file before they unlock it, so after
    locking, check that the path still names the locked file (``lstat``: the name itself, never
    a link's target); otherwise try again on the new one. See ``_open_lock`` for refusals."""
    while True:
        fd = _open_lock(path, create, mode)
        if fd is None:
            continue  # its holder removed it just after our open: open the name again
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = os.fstat(fd)
            try:
                current = os.lstat(path)
            except FileNotFoundError:
                current = None
        except BlockingIOError:
            os.close(fd)
            return None
        except BaseException:
            os.close(fd)
            raise
        if current is not None and (current.st_dev, current.st_ino) == (locked.st_dev, locked.st_ino):
            return fd
        os.close(fd)  # we locked a file its previous holder had already unlinked


def _drop_lock(path: Path, fd: int) -> None:
    """Unlink the lock file while still holding it, then unlock (see ``_try_lock``)."""
    try:
        os.unlink(path)
    except OSError:
        pass
    os.close(fd)


def _lock_holder(path: Path) -> str:
    """The pid written in a held lock file, read through no link and only from a regular file
    (at most a few bytes, never echoed unless it is a number); "?" when unknown."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError:
        return "?"
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return "?"
        text = os.read(fd, 32).decode("ascii", "replace").strip()
    except OSError:
        return "?"
    finally:
        os.close(fd)
    return text if text.isdigit() else "?"


def _take_lock(path: Path, wait_s: float, what: str, mode: int = 0o660) -> int:
    """Hold ``path`` for this process and write its pid into it; its mode becomes ``mode``.
    Besides the refusals of ``_open_lock``, a lock file owned by another user is refused: we chmod
    and truncate it."""
    deadline = time.monotonic() + max(0.0, wait_s)
    while True:
        try:
            fd = _try_lock(path, mode=mode)
        except ShmTransportError:
            raise
        except OSError as exc:
            raise ShmTransportError(f"cannot open lock file {path}: {exc.strerror or exc}") from None
        if fd is not None:
            owner = os.fstat(fd).st_uid
            if owner != os.geteuid():
                os.close(fd)
                raise ShmTransportError(f"lock file {path} belongs to uid {owner}, not to this process "
                                        f"(uid {os.geteuid()}); refusing to use it")
            try:
                os.fchmod(fd, mode)
            except OSError:
                pass
            try:
                os.ftruncate(fd, 0)
                os.write(fd, f"{os.getpid()}\n".encode())
            except OSError:
                pass
            return fd
        if time.monotonic() >= deadline:
            raise ShmTransportError(f"{what} is already running (lock {path} is held by pid {_lock_holder(path)})")
        time.sleep(0.02)


def _chmod_socket(path: str, mode: int) -> None:
    """Set the mode of the socket just bound at ``path`` without following a link (Linux has no
    lchmod): open the name itself (``O_PATH | O_NOFOLLOW``), check that it is still a socket of
    this user with a single name, and change that very inode through ``/proc/self/fd`` (as glibc's
    fchmodat with AT_SYMLINK_NOFOLLOW does). A name someone swapped for a link or another file
    between ``bind`` and here (a group-shared run directory) raises ``ShmTransportError`` and its
    target stays untouched; other errors (no /proc) raise ``OSError``."""
    try:
        fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    except FileNotFoundError:
        raise ShmTransportError(f"socket {path} disappeared right after it was bound") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.geteuid() or st.st_nlink != 1:
            raise ShmTransportError(f"{path} was replaced right after it was bound (mode {st.st_mode:o}, uid "
                                    f"{st.st_uid}, {st.st_nlink} links); refusing to use it")
        os.chmod(f"/proc/self/fd/{fd}", mode)
    finally:
        os.close(fd)


def _round_up(n: int, k: int) -> int:
    return (n + k - 1) // k * k


def _free_shm_bytes() -> int:
    try:
        st = os.statvfs(SHM_DIR)
    except OSError:
        return -1
    return st.f_bavail * st.f_frsize


def _space_error(size: int) -> ShmTransportError:
    free = _free_shm_bytes()
    return ShmTransportError(
        f"{SHM_DIR} has {free / 2**20:.0f} MiB free but the slot ring needs {size / 2**20:.0f} MiB "
        "(containers: raise --shm-size; podman's default /dev/shm is 64 MiB)")


def _reserve_segment(name: str, size: int, mode: int) -> tuple[int, int] | None:
    """Allocate the segment's pages now (no SIGBUS later on a full tmpfs) and set its mode.
    Returns the file's (st_dev, st_ino)."""
    path = SHM_DIR / name
    try:
        fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    except FileNotFoundError:
        log.debug("%s not found: no space reservation and no chmod on this platform", path)
        return None
    try:
        try:
            os.posix_fallocate(fd, 0, size)
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, errno.ENOMEM, errno.EFBIG):
                raise _space_error(size) from None
            if exc.errno not in (errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL):
                raise
        try:
            os.fchmod(fd, mode)  # SharedMemory creates 0600 and the umask applies
        except OSError as exc:
            log.warning("cannot set mode %o on %s: %s", mode, path, exc)
        st = os.fstat(fd)
        return st.st_dev, st.st_ino
    finally:
        os.close(fd)


def _grow_buffers(sock: socket.socket) -> None:
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        try:
            sock.setsockopt(socket.SOL_SOCKET, opt, _SOCKET_BUFFER_BYTES)
        except OSError:
            pass


def _peer_cred(sock: socket.socket) -> tuple[int, int, int]:
    """(pid, uid, gid) of the peer; (-1, -1, -1) when unavailable."""
    try:
        return _UCRED.unpack(sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, _UCRED.size))
    except (OSError, AttributeError, struct.error):
        return (-1, -1, -1)


# ---------------------------------------------------------------------------------- codec
class _PublishCodec:
    """PUBLISH record <-> (slot, SampleMeta). Caches the strings and ResizeInfo objects that repeat."""

    _CACHE_LIMIT = 4096

    def __init__(self) -> None:
        self._bytes: dict[str, bytes] = {}
        self._strs: dict[bytes, str] = {}
        self._resize: dict[tuple, ResizeInfo] = {}

    def _encode_str(self, text: str) -> bytes:
        data = self._bytes.get(text)
        if data is None:
            data = text.encode("utf-8")
            if len(data) > 255:
                raise ValueError(f"string longer than 255 bytes in UTF-8: {text[:40]!r}")
            if len(self._bytes) >= self._CACHE_LIMIT:
                self._bytes.clear()
            self._bytes[text] = data
        return data

    def _decode_str(self, data: bytes) -> str:
        text = self._strs.get(data)
        if text is None:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                raise _ProtocolError("PUBLISH string is not UTF-8") from None
            if len(self._strs) >= self._CACHE_LIMIT:
                self._strs.clear()
            self._strs[data] = text
        return text

    def encode(self, slot: int, meta: SampleMeta, count: int, t_publish_ns: int) -> bytes:
        cid = self._encode_str(meta.channel_id)
        src = self._encode_str(meta.capture_source)
        r = meta.resize
        mode = r.mode if type(r.mode) is ResizeMode else ResizeMode(r.mode)
        head = _PUBLISH_FMT.pack(
            _T_PUBLISH, _FLAG_KEYFRAME if meta.keyframe else 0, _MODE_CODE[mode], len(cid), len(src),
            slot, meta.channel_idx, meta.seq, meta.pts, meta.pts_s, meta.t_recv_ns, meta.t_capture_ns,
            meta.t_sampled_ns, t_publish_ns, r.src_w, r.src_h, r.dst_w, r.dst_h, r.scale_x, r.scale_y,
            r.pad_x, r.pad_y, meta.reorder_ns, count,
        )
        return head + cid + src

    def decode(self, data: bytes) -> tuple[int, SampleMeta, int, int]:
        """Return (slot, meta, publish counter, t_publish_ns)."""
        n = _PUBLISH_FMT.size
        if len(data) < n:
            raise _ProtocolError(f"PUBLISH of {len(data)} bytes is too short")
        (_, flags, mode, n_cid, n_src, slot, channel_idx, seq, pts, pts_s, t_recv, t_capture, t_sampled,
         t_publish, src_w, src_h, dst_w, dst_h, scale_x, scale_y, pad_x, pad_y, reorder_ns,
         count) = _PUBLISH_FMT.unpack_from(data)
        if len(data) != n + n_cid + n_src:
            raise _ProtocolError("PUBLISH length does not match its string lengths")
        channel_id = self._decode_str(data[n:n + n_cid])
        source = self._decode_str(data[n + n_cid:])
        key = (mode, src_w, src_h, dst_w, dst_h, scale_x, scale_y, pad_x, pad_y)
        resize = self._resize.get(key)
        if resize is None:
            resize_mode = _CODE_MODE.get(mode)
            if resize_mode is None:
                raise _ProtocolError(f"unknown resize mode code {mode}")
            resize = ResizeInfo(mode=resize_mode, src_w=src_w, src_h=src_h, dst_w=dst_w, dst_h=dst_h,
                                scale_x=scale_x, scale_y=scale_y, pad_x=pad_x, pad_y=pad_y)
            if len(self._resize) >= 1024:
                self._resize.clear()
            self._resize[key] = resize
        meta = SampleMeta(
            channel_id=channel_id, channel_idx=channel_idx, seq=seq, pts=pts, pts_s=pts_s, t_recv_ns=t_recv,
            t_capture_ns=t_capture, capture_source=source, t_sampled_ns=t_sampled, resize=resize,
            keyframe=bool(flags & _FLAG_KEYFRAME), reorder_ns=reorder_ns,
        )
        return slot, meta, count, t_publish


# The fields the codec carries; a unit test compares them with the dataclasses so a new field
# in SampleMeta or ResizeInfo cannot be dropped silently on the way between processes.
CODEC_FIELDS = {
    "SampleMeta": ("channel_id", "channel_idx", "seq", "pts", "pts_s", "t_recv_ns", "t_capture_ns",
                   "capture_source", "t_sampled_ns", "resize", "keyframe", "reorder_ns"),
    "ResizeInfo": ("mode", "src_w", "src_h", "dst_w", "dst_h", "scale_x", "scale_y", "pad_x", "pad_y"),
}


def _stats_dict(stats) -> dict:
    return {f.name: getattr(stats, f.name) for f in fields(stats)}


# ---------------------------------------------------------------------------------- commands
@dataclass(frozen=True, slots=True)
class Command:
    """A COMMAND as the producer hands it out (``on_command``, ``poll_commands``).

    ``cmd_id`` is what ``send_command_result`` takes. It is unique within this producer and is not
    the consumer's number: a restarted consumer counts from 1 again, and a late result for a
    command of the earlier connection must never answer a newer command with the same number.
    ``remote_id`` is the consumer's ``cmd_id`` of the same command (for logs).
    """

    cmd_id: int
    payload: bytes
    remote_id: int


@dataclass(frozen=True, slots=True)
class CommandResult:
    """A COMMAND_RESULT as the consumer hands it out (``poll_command_results``).

    ``error`` is set (never empty), ``payload`` empty and ``final`` True when the command ended
    with an error: the connection ended before the final result (worker lost, closed or
    quarantined; consumer closed), the producer refused it, its handler failed or its result did
    not fit into the socket, the producer sent an error result, or the result did not fit into
    the consumer's inbox. The text is masked. Test it with ``error is not None``.
    """

    worker_id: int
    cmd_id: int
    payload: bytes
    final: bool
    error: str | None = None


def _error_result(remote_id: int, reason: str) -> bytes:
    """A final COMMAND_RESULT that ends the consumer's command ``remote_id`` with an error."""
    text = mask_text(reason).encode("utf-8", "replace")[:_ERROR_TEXT_MAX]
    return _RESULT_FMT.pack(_T_COMMAND_RESULT, _RESULT_FINAL | _RESULT_ERROR, remote_id) + text


def _as_bytes(payload) -> bytes:
    """A command or result payload as bytes. Anything not bytes-like raises TypeError, as
    ``send_report`` does: ``bytes(5)`` would silently make five zero bytes of an int."""
    if type(payload) is bytes:
        return payload
    return memoryview(payload).tobytes()


def _result_size(result: CommandResult) -> int:
    """What a result costs in the consumer's inbox: payload, error text and the objects."""
    return len(result.payload) + len(result.error or "") + _RESULT_OVERHEAD


def _report_parts(payload: bytes, number: int) -> list[bytes] | None:
    """A report over MAX_REPORT_BYTES as REPORT_PART records (zlib), or None when it does not fit
    into MAX_REPORT_PARTS of them."""
    packed = zlib.compress(payload, 1)
    count = -(-len(packed) // MAX_REPORT_BYTES)
    if count > MAX_REPORT_PARTS:
        return None
    n = MAX_REPORT_BYTES
    return [_REPORT_PART_FMT.pack(_T_REPORT_PART, number, i, count) + packed[i * n:(i + 1) * n] for i in range(count)]


def _inflate_report(packed: bytes) -> bytes:
    """The report of a complete set of REPORT_PART records: exactly one zlib stream of at most
    MAX_REPORT_TOTAL_BYTES (never more is decompressed); anything else is a protocol error."""
    d = zlib.decompressobj()
    try:
        out = d.decompress(packed, MAX_REPORT_TOTAL_BYTES + 1)
    except zlib.error as exc:
        raise _ProtocolError(f"REPORT_PART data is not a zlib stream: {exc}") from None
    if len(out) > MAX_REPORT_TOTAL_BYTES or not d.eof or d.unconsumed_tail or d.unused_data:
        raise _ProtocolError(f"REPORT_PART data is not one zlib stream of at most {MAX_REPORT_TOTAL_BYTES} bytes")
    return out


# Outcomes of a producer's attempt to send or queue a COMMAND_RESULT record.
_RES_OK, _RES_FULL, _RES_BROKEN, _RES_TOO_BIG = 0, 1, 2, 3


# ---------------------------------------------------------------------------------- producer
@dataclass(slots=True)
class ShmProducerStats(TransportStats):
    """Producer counters. ``max_queue_depth`` is the largest number of slots in flight.

    Every sample offered to ``acquire`` ends in exactly one of: ``published``,
    ``dropped_no_slot`` (ring full), ``dropped_no_consumer`` (not connected),
    ``dropped_disconnected`` (connection broke between acquire and publish),
    ``dropped_socket_full``, ``encode_errors``, or an ``abandon`` by the caller. An ``acquire``
    with an explicit ``timeout_s`` > 0 that expires counts nothing (the caller retries).
    Drop records (``publish_drop``) end in ``drop_records`` (sent) or ``drop_records_lost``.
    Every COMMAND received ends in ``commands_received`` (handed out) or ``commands_refused``
    (answered with an error at once); a handed-out command ends in a final result, a
    ``command_errors`` error result, or ``commands_abandoned`` when its connection ends.
    """

    released: int = 0  # slots the consumer gave back
    reclaimed: int = 0  # in-flight slots taken back after the consumer went away
    dropped_no_consumer: int = 0
    dropped_disconnected: int = 0
    dropped_socket_full: int = 0
    encode_errors: int = 0
    bad_releases: int = 0  # RELEASE for a slot that was not in flight (consumer bug)
    protocol_errors: int = 0
    connects: int = 0
    disconnects: int = 0
    rejects: int = 0
    reports_sent: int = 0
    # not connected, the connection ended between two parts, or no room in the socket in time (a
    # plain REPORT does not wait, parts at most _REPORT_WAIT_S): the next report replaces it
    reports_dropped: int = 0
    reports_split: int = 0  # of reports_sent: over MAX_REPORT_BYTES, sent compressed in REPORT_PART records
    # over MAX_REPORT_TOTAL_BYTES, more than MAX_REPORT_PARTS parts, or a part larger than the
    # socket buffer allows (EMSGSIZE): never sent whole (logged)
    reports_too_big: int = 0
    drop_records: int = 0
    drop_records_lost: int = 0  # no consumer, socket full or connection broken
    feedback_received: int = 0
    feedback_errors: int = 0  # the on_feedback callback raised
    commands_received: int = 0  # handed to on_command or queued for poll_commands
    commands_refused: int = 0  # answered with an error at once: too many open, or the inbox is full
    command_errors: int = 0  # the on_command callback raised (the command is answered with an error)
    commands_abandoned: int = 0  # still open when their connection ended (the consumer fails them)
    results_sent: int = 0  # COMMAND_RESULT records written to the socket
    results_refused: int = 0  # send_command_result returned False, or an error answer found the queue full
    result_retries: int = 0  # results queued because the socket was full (sent later)
    results_too_big: int = 0  # larger than the socket buffer allows: a final one became an error result, others dropped

    def as_dict(self) -> dict:
        return _stats_dict(self)


class ShmProducer:
    """Ingest side: one per ingest worker process, shared by all of its channel threads.

    ``acquire``, ``publish`` and ``abandon`` are thread-safe; sends use MSG_DONTWAIT. A background
    thread connects to the consumer, handles RELEASE messages, takes back all in-flight slots
    when the consumer goes away and reconnects.

    ``wait_for_slot_s`` sets what ``acquire()`` without ``timeout_s`` does when the ring is full: 0
    (live mode) drops at once and counts it; ``None`` waits until a slot comes back, so a
    video-clock run that decodes faster than it infers loses no sample (MUST-13 AC2); a positive
    value waits at most that long. That form never waits while no consumer is connected. An
    explicit ``acquire(timeout_s)`` follows the ``FrameTransport`` contract instead (``ChannelRunner``
    uses it). ``close`` wakes every waiter.

    ``on_feedback`` is called with every FEEDBACK payload from the consumer, on the producer's
    connection thread; it must be quick and should not raise (exceptions are counted and logged).

    Commands from the consumer arrive on the connection thread, in order. With ``on_command`` each
    ``Command`` is passed to it there. The callback must return at once and never block: the same
    thread handles RELEASE records, so a callback that waits stops slots from coming back and the
    channels drop frames. It should hand the work to another thread; it may call
    ``send_command_result``. If it raises, the command is answered with an error result. Without
    ``on_command`` commands wait for ``poll_commands``. At most ``max_open_commands`` commands may
    be open (received, no final result yet) and the waiting payloads may take at most
    ``command_inbox_bytes``; a command beyond that is answered with an error result at once.
    ``send_command_result`` is thread-safe and never blocks. When a connection ends, its open
    commands are forgotten (the consumer fails them): their results are refused, so no result
    ever reaches a later connection.

    A lease is good for exactly one ``publish`` or ``abandon``, and only the object ``acquire``
    returned is accepted (``ValueError`` otherwise). Afterwards its array is read-only.
    """

    def __init__(
        self,
        socket_path: str | os.PathLike,
        instance_id: str,
        worker_id: int,
        frame_shape: tuple[int, int, int],
        n_slots: int,
        *,
        generation: int | None = None,
        lock_dir: str | os.PathLike | None = None,
        lock_wait_s: float = 2.0,
        reconnect_max_s: float = 1.0,
        wait_for_slot_s: float | None = 0.0,
        mode: int = SEGMENT_MODE,
        on_feedback: Callable[[bytes], None] | None = None,
        on_command: Callable[[Command], None] | None = None,
        max_open_commands: int = MAX_OPEN_COMMANDS,
        command_inbox_bytes: int = COMMAND_INBOX_BYTES,
        result_queue_bytes: int = RESULT_QUEUE_BYTES,
    ) -> None:
        check_instance_id(instance_id)
        if wait_for_slot_s is not None and wait_for_slot_s < 0:
            raise ValueError("wait_for_slot_s must be None or >= 0")
        if int(max_open_commands) < 1:
            raise ValueError(f"max_open_commands must be at least 1, got {max_open_commands}")
        if int(command_inbox_bytes) < MAX_COMMAND_BYTES:
            raise ValueError(f"command_inbox_bytes must be at least {MAX_COMMAND_BYTES}, got {command_inbox_bytes}")
        if int(result_queue_bytes) < _RESULT_FMT.size + MAX_COMMAND_BYTES:
            raise ValueError(f"result_queue_bytes must be at least {_RESULT_FMT.size + MAX_COMMAND_BYTES}, "
                             f"got {result_queue_bytes}")
        shape = tuple(int(v) for v in frame_shape)
        if len(shape) != 3 or min(shape) <= 0:
            raise ValueError(f"frame_shape must be (h, w, c) with positive sizes, got {frame_shape}")
        if not 1 <= int(n_slots) <= MAX_SLOTS:
            raise ValueError(f"n_slots must be within 1..{MAX_SLOTS}, got {n_slots}")
        self.socket_path = os.fspath(socket_path)
        self.instance_id = instance_id
        self.worker_id = _check_worker_id(worker_id)
        self.frame_shape = shape
        self.n_slots = int(n_slots)
        self.stats = ShmProducerStats()
        self.last_error: str | None = None
        self.consumer_pid: int | None = None
        self._reconnect_max_s = max(0.05, float(reconnect_max_s))
        self._wait_for_slot_s = wait_for_slot_s
        self._on_feedback = on_feedback
        self._log_limited = _LimitedLog()
        self.feedback: bytes | None = None  # latest FEEDBACK payload from the consumer
        self.feedback_ns = 0  # time.monotonic_ns() when it arrived

        self._state = bytearray(self.n_slots)
        self._leases: list[tuple[FrameLease, np.ndarray] | None] = [None] * self.n_slots
        # Free slots, reused last-in first-out (pop from the right); slot 0 is handed out first.
        self._free: deque[int] = deque(range(self.n_slots - 1, -1, -1))
        self._in_flight = 0
        self._count = 0  # PUBLISH counter of the current connection, contiguous over successful sends
        self._codec = _PublishCodec()
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)  # nothing in flight (drain)
        self._slot_freed = threading.Condition(self._lock)  # a slot came back, or the connection changed
        self._sock: socket.socket | None = None
        self._pending: socket.socket | None = None
        self._connected = threading.Event()
        self._stop = threading.Event()
        self._closed = False
        self._close_done = threading.Event()
        # Commands of the current connection (all under self._lock).
        self._on_command = on_command
        self._max_open = int(max_open_commands)
        self._inbox_limit = int(command_inbox_bytes)
        self._results_limit = int(result_queue_bytes)
        self._open: dict[int, int] = {}  # Command.cmd_id -> consumer's id, until the final result
        self._next_cmd = 0
        self._inbox: deque[Command] = deque()  # for poll_commands
        self._inbox_bytes = 0
        self._results_out: deque[bytes] = deque()  # COMMAND_RESULT records waiting for room in the socket
        self._results_out_bytes = 0
        self._report_number = 0  # numbers the reports sent in parts (under self._report_lock)
        self._report_lock = threading.Lock()  # one send_report at a time: parts of two reports never interleave

        lock_root = Path(lock_dir) if lock_dir is not None else Path(self.socket_path).parent
        self.lock_path = worker_lock_path(lock_root, instance_id, self.worker_id)
        self._lock_fd = _take_lock(self.lock_path, lock_wait_s, f"producer {instance_id}/w{self.worker_id}", mode)
        self._shm = None
        self._seg_ident: tuple[int, int] | None = None
        try:
            self.generation, self.stale_unlinked = self._sweep(generation)
            self.segment_name = segment_name(instance_id, self.worker_id, self.generation)
            self._shm, self._pool, self._layout, self._seg_ident = self._create_segment(mode)
            self._hello = self._hello_bytes()
            self._thread = threading.Thread(target=self._run, name=f"shm-producer-w{self.worker_id}", daemon=True)
            self._thread.start()
        except BaseException:
            if self._shm is not None:
                self._pool = None
                self._shm.close()
                _unlink_own_segment(self._shm.name, self._seg_ident)
            _drop_lock(self.lock_path, self._lock_fd)
            raise

    # ------------------------------------------------------------------ set-up
    def _sweep(self, generation: int | None) -> tuple[int, list[str]]:
        mine = [s for s in list_segments(self.instance_id) if s.worker_id == self.worker_id]
        if generation is None:
            generation = max((s.generation for s in mine), default=0) + 1
        elif not 0 <= int(generation) < 10**18:
            raise ValueError(f"generation must be within 0..10**18-1, got {generation}")
        generation = int(generation)
        removed: list[str] = []
        for seg in mine:  # we hold the worker lock, so their producers are gone
            if seg.generation >= generation:
                log.warning("worker %d: stale segment %s is not older than generation %d", self.worker_id,
                            seg.name, generation)
            if _unlink_segment(seg.name):
                removed.append(seg.name)
        if removed:
            log.info("worker %d: unlinked stale segment(s) %s", self.worker_id, ", ".join(removed))
        return generation, removed

    def _create_segment(self, mode: int):
        h, w, c = self.frame_shape
        stride = _round_up(h * w * c, _PAGE)
        offset = _round_up(_SEG_HEADER.size, _PAGE)
        size = offset + stride * self.n_slots
        free = _free_shm_bytes()
        if 0 <= free < size:
            raise _space_error(size)
        try:
            shm = shared_memory.SharedMemory(name=self.segment_name, create=True, size=size, track=False)
        except FileExistsError:
            raise ShmTransportError(
                f"segment {self.segment_name} exists although worker lock {self.lock_path} is ours; "
                "do all producers of this instance use the same lock_dir?") from None
        ident = None
        try:
            ident = _reserve_segment(shm.name, size, mode)
            _SEG_HEADER.pack_into(
                shm.buf, 0, _MAGIC, _LAYOUT_VERSION, PROTOCOL_VERSION, self.instance_id.encode("ascii"),
                self.worker_id, self.generation, os.getpid(), self.n_slots, h, w, c, stride, offset, time.time_ns(),
            )
            pool = np.ndarray((self.n_slots, h, w, c), dtype=np.uint8, buffer=shm.buf, offset=offset,
                              strides=(stride, w * c, c, 1))
        except BaseException:
            shm.close()
            _unlink_own_segment(shm.name, ident)
            raise
        return shm, pool, (stride, offset, size), ident

    def _hello_bytes(self) -> bytes:
        h, w, c = self.frame_shape
        stride, offset, size = self._layout
        inst = self.instance_id.encode("ascii")
        seg = self.segment_name.encode("ascii")
        return _HELLO_FMT.pack(_T_HELLO, PROTOCOL_VERSION, self.worker_id, self.generation, os.getpid(), self.n_slots,
                               h, w, c, stride, offset, size, len(inst), len(seg)) + inst + seg

    # ------------------------------------------------------------------ FrameTransport (ingest side)
    def acquire(self, timeout_s: float | None = None) -> FrameLease | None:
        """Lease a free slot, or return ``None``.

        ``timeout_s`` None: the producer's ``wait_for_slot_s`` applies, and a sample that gets no
        slot is counted (``dropped_no_slot``, or ``dropped_no_consumer`` while not connected).
        Explicit ``timeout_s`` (``FrameTransport`` contract, ``base.py``): 0 returns at once and
        counts the drop; > 0 waits up to that long for a free slot, also for a consumer to
        (re)connect, and an expired wait returns ``None`` without counting anything (video-clock
        mode retries until it gets a slot, the run stops or the producer is closed).
        """
        with self._lock:
            if timeout_s is not None and timeout_s > 0:
                deadline = time.monotonic() + timeout_s
                while not self._closed and (self._sock is None or not self._free):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._slot_freed.wait(remaining)
                if self._closed:
                    return None
            else:
                if timeout_s is None and self._sock is not None and not self._free and self._wait_for_slot_s != 0:
                    self._wait_for_slot()
                if self._sock is None:
                    self.stats.dropped_no_consumer += 1
                    return None
                if not self._free:
                    self.stats.dropped_no_slot += 1
                    return None
            slot = self._free.pop()
            self._state[slot] = _LEASED
            view = self._pool[slot]  # a view of its own per lease, made read-only when the lease ends
            lease = FrameLease(slot=slot, array=view)
            self._leases[slot] = (lease, view)
        return lease

    def _wait_for_slot(self) -> None:  # with self._lock held
        limit = self._wait_for_slot_s
        deadline = None if limit is None else time.monotonic() + limit
        while self._sock is not None and not self._free:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return
            self._slot_freed.wait(remaining)

    def _end_lease(self, lease: FrameLease) -> int:  # with self._lock held
        """Check that ``lease`` is the live lease ``acquire`` returned for its slot, end it and
        return the slot. Anything else (a second publish, a forged or foreign lease) raises."""
        slot = lease.slot
        entry = None
        try:
            if 0 <= slot < self.n_slots:
                entry = self._leases[slot]
        except TypeError:
            pass
        if entry is None or entry[0] is not lease or self._state[slot] != _LEASED:
            raise ValueError(f"slot {slot!r} is not leased from this producer by this lease")
        self._leases[slot] = None
        entry[1].flags.writeable = False  # a late write through this lease now raises
        return slot

    def publish(self, lease: FrameLease, meta: SampleMeta) -> bool:
        """Hand the leased frame to the consumer. Returns False when the sample was lost on the
        way (not connected, socket full, connection broken, unencodable metadata); the slot is
        free again in every case. ``ChannelRunner`` counts such samples in ``dropped_transport``."""
        with self._lock:
            slot = self._end_lease(lease)
            sock = self._sock
            if sock is None:
                self._free_slot(slot)
                self.stats.dropped_disconnected += 1
                return False
            count = self._count + 1
            try:
                msg = self._codec.encode(slot, meta, count, time.monotonic_ns())
            except Exception as exc:  # malformed metadata: drop the sample but never keep the slot
                self._free_slot(slot)
                self.stats.encode_errors += 1
                if self.stats.encode_errors == 1:
                    log.error("worker %d: cannot encode sample metadata: %s: %s", self.worker_id,
                              type(exc).__name__, exc)
                return False
            try:
                sock.send(msg, _SEND_FLAGS)
            except BlockingIOError:
                self._free_slot(slot)
                self.stats.dropped_socket_full += 1
                return False
            except OSError:
                # The reader thread sees the broken connection and reclaims the other slots.
                self._free_slot(slot)
                self.stats.dropped_disconnected += 1
                return False
            self._count = count
            self._state[slot] = _IN_FLIGHT
            self._in_flight += 1
            self.stats.published += 1
            if self._in_flight > self.stats.max_queue_depth:
                self.stats.max_queue_depth = self._in_flight
            return True

    def publish_drop(self, meta: SampleMeta) -> bool:
        """Send the metadata of a sample dropped for lack of a slot (no frame; the consumer hands it
        out with ``array`` and ``slot`` None). Best effort: False, counted in ``drop_records_lost``,
        when no consumer is connected or the socket is full."""
        with self._lock:
            sock = self._sock
            if sock is None:
                self.stats.drop_records_lost += 1
                return False
            count = self._count + 1
            try:
                msg = self._codec.encode(DROP_SLOT, meta, count, time.monotonic_ns())
                sock.send(msg, _SEND_FLAGS)
            except Exception as exc:  # socket full or broken, or unencodable metadata
                self.stats.drop_records_lost += 1
                if not isinstance(exc, OSError):
                    self._log_limited(logging.ERROR, "drop-encode", "worker %d: cannot encode a drop record: %s: %s",
                                      self.worker_id, type(exc).__name__, exc)
                return False
            self._count = count
            self.stats.drop_records += 1
            return True

    def abandon(self, lease: FrameLease) -> None:
        with self._lock:
            self._free_slot(self._end_lease(lease))

    def receive(self, timeout_s: float) -> ReceivedFrame | None:
        raise NotImplementedError("ShmProducer is the ingest side; frames are received by ShmConsumer")

    def release(self, slot: int) -> None:
        raise NotImplementedError("ShmProducer is the ingest side; slots are released through ShmConsumer")

    def _free_slot(self, slot: int) -> None:  # with self._lock held
        self._state[slot] = _FREE
        self._free.append(slot)
        self._slot_freed.notify()

    # ------------------------------------------------------------------ extras
    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    @property
    def closed(self) -> bool:
        """True after ``close`` (``ChannelRunner`` stops waiting for a slot then)."""
        return self._closed

    def wait_connected(self, timeout_s: float) -> bool:
        return self._connected.wait(timeout_s)

    def free_slots(self) -> int:
        with self._lock:
            return len(self._free)

    def in_flight(self) -> int:
        with self._lock:
            return self._in_flight

    def drain(self, timeout_s: float) -> bool:
        """Wait until the consumer has released every published slot (for a clean shutdown)."""
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._idle:
            while self._in_flight > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle.wait(remaining)
            return True

    def send_report(self, payload: bytes) -> bool:
        """Send an opaque report (e.g. JSON channel counters) to the consumer; best effort.

        Up to ``MAX_REPORT_BYTES`` it goes as one REPORT record (MSG_DONTWAIT: dropped when the
        socket is full). A larger one, up to ``MAX_REPORT_TOTAL_BYTES``, is zlib-compressed and goes
        in at most ``MAX_REPORT_PARTS`` REPORT_PART records, in order on one connection
        (``reports_split``); the consumer keeps it only when every part arrived. The socket holds
        only about 7 parts, so a part that finds it full waits for room, at most ``_REPORT_WAIT_S``
        (0.5 s) for the whole report and without the producer lock (the channel threads keep
        publishing; the consumer reads PUBLISH records between two parts as usual).

        False when not connected, when the connection ended between two parts, or when a record
        found no room in time (``reports_dropped``: the next report replaces it); and when the
        report is larger than that or a part is larger than the socket buffer allows
        (``reports_too_big``, logged). A payload that is not bytes-like raises ``TypeError``.
        Called from one thread at a time (a second caller waits for the first).
        """
        payload = _as_bytes(payload)
        if len(payload) > MAX_REPORT_TOTAL_BYTES:
            return self._report_too_big(len(payload))
        with self._report_lock:  # also for a plain REPORT: it would make the consumer drop the parts before it
            if len(payload) <= MAX_REPORT_BYTES:
                with self._lock:
                    sock = self._sock
                    if sock is not None:
                        try:
                            sock.send(bytes((_T_REPORT,)) + payload, _SEND_FLAGS)
                        except OSError:
                            sock = None
                    if sock is None:
                        self.stats.reports_dropped += 1
                        return False
                    self.stats.reports_sent += 1
                    return True
            self._report_number = (self._report_number + 1) & 0xFFFFFFFF
            records = _report_parts(payload, self._report_number)  # without self._lock: about 1 ms per 300 KB
            if records is None:
                return self._report_too_big(len(payload))
            return self._send_parts(records, len(payload))

    def _report_too_big(self, size: int) -> bool:
        with self._lock:
            self.stats.reports_too_big += 1
        self._log_limited(logging.ERROR, "report-too-big", "worker %d: report of %d bytes is too large to send "
                          "(at most %d bytes, %d compressed parts of %d bytes)", self.worker_id, size,
                          MAX_REPORT_TOTAL_BYTES, MAX_REPORT_PARTS, MAX_REPORT_BYTES)
        return False

    def _send_parts(self, records: list[bytes], size: int) -> bool:  # with self._report_lock held
        """Send the REPORT_PART records of one report (``size`` bytes uncompressed) in order, all on
        one connection. Each send holds the producer lock (the connection thread closes a socket
        only after taking it away under that lock); the wait for room does not."""
        deadline = time.monotonic() + _REPORT_WAIT_S
        sock: socket.socket | None = None
        sent = 0
        while True:
            too_big = False
            with self._lock:
                if sent == 0:  # nothing sent yet: the current connection (also a new one after a reconnect)
                    sock = self._sock
                if sock is None or self._sock is not sock:  # not connected, or it ended between two parts
                    self.stats.reports_dropped += 1
                    return False
                try:
                    while sent < len(records):
                        sock.send(records[sent], _SEND_FLAGS)
                        sent += 1
                except BlockingIOError:
                    pass  # the socket is full: wait below for the consumer to read
                except OSError as exc:
                    if exc.errno != errno.EMSGSIZE:  # the connection broke: its thread sees the end
                        self.stats.reports_dropped += 1
                        return False
                    too_big = True  # a part larger than this socket's buffer allows, now and later
                else:
                    self.stats.reports_sent += 1
                    self.stats.reports_split += 1
                    return True
            if too_big:
                return self._report_too_big(size)
            if time.monotonic() >= deadline:
                with self._lock:
                    self.stats.reports_dropped += 1
                return False
            time.sleep(_REPORT_RETRY_S)

    # ------------------------------------------------------------------ commands
    def poll_commands(self) -> list[Command]:
        """Commands of the current connection received since the last call, in arrival order
        (thread-safe, never blocks). Always empty when the producer has an ``on_command`` callback."""
        with self._lock:
            if not self._inbox:
                return []
            out = list(self._inbox)
            self._inbox.clear()
            self._inbox_bytes = 0
        return out

    def send_command_result(self, cmd_id: int, payload: bytes, final: bool) -> bool:
        """Answer the command ``Command.cmd_id``; several results may precede the final one.

        Thread-safe and never blocks. True: sent, or queued behind earlier results while the
        socket is full (sent in order by later calls, after every record from the consumer, and by
        the connection thread: first within a second, then every 50 ms until the queue is empty).
        False, counted in ``results_refused``: not connected, the command is not open on the
        current connection (unknown, already answered finally, or of a connection that ended: the
        consumer has failed it), or the queue is full (``result_queue_bytes``; ``command_open`` is
        then still True and the caller may try again). A record larger than the socket buffer
        allows (EMSGSIZE: hosts with a small ``net.core.wmem_max``) can never be sent: a final one
        is replaced by an error result that ends the command (False, ``command_open`` False), a
        non-final one is dropped (False, the command stays open); both count in
        ``results_too_big``. A payload over ``MAX_COMMAND_BYTES`` raises ``ValueError``, one that
        is not bytes-like ``TypeError``.
        """
        payload = _as_bytes(payload)
        if len(payload) > MAX_COMMAND_BYTES:
            raise ValueError(f"command result of {len(payload)} bytes exceeds {MAX_COMMAND_BYTES}")
        with self._lock:
            try:
                remote = self._open.get(cmd_id)
            except TypeError:  # unhashable: never a command id
                remote = None
            if remote is None or self._sock is None:
                self.stats.results_refused += 1
                return False
            flags = _RESULT_FINAL if final else 0
            outcome = self._queue_result(_RESULT_FMT.pack(_T_COMMAND_RESULT, flags, remote) + payload)
            if outcome == _RES_OK:
                if final:
                    del self._open[cmd_id]
                return True
            self.stats.results_refused += 1
            if outcome == _RES_TOO_BIG:
                reason = self._too_big_reason(self._sock, len(payload))
                if final:  # never sendable: end the command with an error result instead
                    del self._open[cmd_id]
                    self._queue_result(_error_result(remote, reason))
            return False

    def open_commands(self) -> int:
        """Commands of the current connection without a final result."""
        with self._lock:
            return len(self._open)

    def command_open(self, cmd_id: int) -> bool:
        """True while ``cmd_id`` is open on the current connection. After ``send_command_result``
        returned False, True means the queue was full (try again later); False means give up."""
        with self._lock:
            try:
                return cmd_id in self._open
            except TypeError:
                return False

    def _on_command_msg(self, data: bytes) -> None:  # connection thread
        if len(data) < _COMMAND_FMT.size:
            self.stats.protocol_errors += 1
            self._log_limited(logging.WARNING, "short-command", "worker %d: COMMAND of %d bytes from consumer is too "
                              "short; ignored", self.worker_id, len(data))
            return
        _, remote = _COMMAND_FMT.unpack_from(data)
        payload = data[_COMMAND_FMT.size:]
        callback = self._on_command
        with self._lock:
            if self._sock is None:  # closing: the consumer fails it when it sees the connection end
                return
            refusal = None
            if len(self._open) >= self._max_open:
                refusal = f"worker {self.worker_id} has {len(self._open)} commands open"
            elif callback is None and self._inbox_bytes + len(payload) > self._inbox_limit:
                refusal = f"worker {self.worker_id}: command inbox full ({self._inbox_bytes} bytes waiting)"
            if refusal is not None:
                self.stats.commands_refused += 1
                self._log_limited(logging.WARNING, "command-refused", "worker %d: command %d refused: %s",
                                  self.worker_id, remote, refusal)
                if self._queue_result(_error_result(remote, refusal)) != _RES_OK:
                    self.stats.results_refused += 1  # the consumer fails it when the connection ends
                return
            self._next_cmd += 1
            cmd = Command(self._next_cmd, payload, remote)
            self._open[cmd.cmd_id] = remote
            self.stats.commands_received += 1
            if callback is None:
                self._inbox.append(cmd)
                self._inbox_bytes += len(payload)
                return
        try:
            callback(cmd)  # outside the lock: it may answer at once
        except Exception as exc:  # a handler bug must not end the connection
            self.stats.command_errors += 1
            reason = f"command handler failed: {safe_exc(exc)}"
            self._log_limited(logging.ERROR, "command-callback", "worker %d: %s", self.worker_id, reason)
            with self._lock:
                remote = self._open.pop(cmd.cmd_id, None)
                if remote is not None and self._sock is not None and self._queue_result(
                        _error_result(remote, reason)) != _RES_OK:
                    self.stats.results_refused += 1

    def _send_result(self, sock: socket.socket, record: bytes) -> int:  # with self._lock held
        try:
            sock.send(record, _SEND_FLAGS)
        except BlockingIOError:
            return _RES_FULL
        except OSError as exc:
            # EMSGSIZE: larger than this socket's buffer allows, now and later. Anything else: the
            # connection broke, and the consumer fails the command when it reads the end.
            return _RES_TOO_BIG if exc.errno == errno.EMSGSIZE else _RES_BROKEN
        self.stats.results_sent += 1
        return _RES_OK

    def _too_big_reason(self, sock: socket.socket, n_payload: int) -> str:  # with self._lock held
        try:
            room = f"{sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)} bytes"
        except OSError:
            room = "unknown size"
        self.stats.results_too_big += 1
        self._log_limited(logging.WARNING, "result-too-big", "worker %d: a command result of %d bytes does not fit "
                          "into the socket buffer (%s); check net.core.wmem_max", self.worker_id, n_payload, room)
        return f"result of {n_payload} bytes does not fit into the socket buffer ({room})"

    def _queue_result(self, record: bytes) -> int:  # with self._lock held
        """Send a COMMAND_RESULT now, or queue it behind earlier ones while the socket is full.
        Returns ``_RES_OK`` (sent or queued), ``_RES_FULL`` (the queue is full), ``_RES_BROKEN``
        or ``_RES_TOO_BIG`` (the caller decides what replaces it)."""
        sock = self._sock
        if sock is None:
            return _RES_BROKEN
        if self._results_out:
            self._flush_results(sock)
        if not self._results_out:
            outcome = self._send_result(sock, record)
            if outcome != _RES_FULL:
                return outcome
        if self._results_out_bytes + len(record) > self._results_limit:
            return _RES_FULL
        self._results_out.append(record)
        self._results_out_bytes += len(record)
        self.stats.result_retries += 1
        return _RES_OK

    def _flush_results(self, sock: socket.socket) -> None:  # with self._lock held
        out = self._results_out
        while out:
            record = out[0]
            outcome = self._send_result(sock, record)
            if outcome in (_RES_FULL, _RES_BROKEN):  # still full, or broken (the connection thread sees the end)
                return
            out.popleft()
            self._results_out_bytes -= len(record)
            if outcome == _RES_TOO_BIG:
                # Queued earlier, so its caller was told True: a final one must still end the
                # command, as an error result in its place (smaller, so the queue stays in bounds).
                reason = self._too_big_reason(sock, len(record) - _RESULT_FMT.size)
                if record[1] == _RESULT_FINAL:  # not an error result already (no endless replacing)
                    _, _, remote = _RESULT_FMT.unpack_from(record)
                    error = _error_result(remote, reason)
                    out.appendleft(error)
                    self._results_out_bytes += len(error)

    def _retry_results(self) -> None:  # connection thread
        with self._lock:
            if self._results_out and self._sock is not None:
                self._flush_results(self._sock)

    # ------------------------------------------------------------------ connection thread
    def _run(self) -> None:
        delay = 0.05
        while not self._stop.is_set():
            sock, wait_s = self._connect()
            if sock is None:
                self._stop.wait(wait_s if wait_s is not None else delay)
                delay = min(delay * 2, self._reconnect_max_s)
                continue
            delay = 0.05
            self._serve(sock)

    def _connect(self) -> tuple[socket.socket | None, float | None]:
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        except OSError as exc:
            self.last_error = f"socket: {exc}"
            return None, None
        with self._lock:
            if self._closed:
                sock.close()
                return None, None
            self._pending = sock
        reply = b""
        try:
            _grow_buffers(sock)
            sock.settimeout(1.0)  # connect blocks while the listen backlog is full
            sock.connect(self.socket_path)
            sock.settimeout(None)
            sock.send(self._hello, socket.MSG_NOSIGNAL)
            # Blocks until the consumer polls; close() wakes it with shutdown(). That works even
            # when close() comes before connect(): on Linux the shutdown of an unconnected Unix
            # socket sticks, so the send fails with EPIPE and the receive returns EOF at once.
            reply, _, _, _ = sock.recvmsg(_RECV_BYTES)
        except OSError as exc:
            self.last_error = f"consumer not reachable at {self.socket_path}: {exc.strerror or exc}"
        with self._lock:
            self._pending = None
            closed = self._closed
            welcome = len(reply) == _WELCOME_FMT.size and reply[0] == _T_WELCOME
            if welcome and not closed:
                _, _version, consumer_pid, conn_id = _WELCOME_FMT.unpack(reply)
                self._sock = sock
                self._count = 0  # the consumer counts PUBLISH records per connection
                self.consumer_pid = consumer_pid
                self.last_error = None
                self.stats.connects += 1
                self._connected.set()
                self._slot_freed.notify_all()  # timed acquire() calls wait for a consumer too
        if welcome and not closed:
            log.info("worker %d: connected to consumer pid %d (connection %d), segment %s", self.worker_id,
                     consumer_pid, conn_id, self.segment_name)
            return sock, None
        sock.close()
        if closed:
            return None, None
        if reply and reply[0] == _T_REJECT:
            reason = reply[1:].decode("utf-8", "replace")
            message = f"rejected by consumer: {reason}"
            if not (SHM_DIR / self.segment_name).exists():
                # Someone removed our name (systemd RemoveIPC=yes, or a sweep with another lock_dir);
                # the mapping still works but no consumer can attach any more: restart this worker.
                message += f"; {SHM_DIR / self.segment_name} was removed externally, restart this worker"
            if message != self.last_error:
                log.warning("worker %d: %s", self.worker_id, message)
            self.last_error = message
            self.stats.rejects += 1  # after last_error: whoever sees the count also sees the reason
            return None, self._reconnect_max_s
        if reply:
            self.stats.protocol_errors += 1
            self.last_error = f"unexpected reply type {reply[0]} to HELLO"
        return None, None

    def _serve(self, sock: socket.socket) -> None:
        reason = "connection closed without BYE"
        reset: str | None = None
        timer = None
        try:
            while True:
                # A receive timeout wakes this thread to retry results queued behind a full socket:
                # every 50 ms while there are some, else once a second (a result queued while this
                # thread waits is retried within a second).
                wanted = _RCVTIMEO_RETRY if self._results_out else _RCVTIMEO_IDLE
                if wanted is not timer:
                    try:
                        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, wanted)
                    except OSError as exc:  # pragma: no cover - Linux accepts it
                        log.debug("worker %d: cannot set a receive timeout: %s", self.worker_id, exc)
                    timer = wanted
                try:
                    data, _, flags, _ = sock.recvmsg(_RECV_BYTES)
                except BlockingIOError:  # the receive timeout expired: nothing arrived
                    if self._results_out:
                        self._retry_results()
                    continue
                except ConnectionResetError as exc:
                    if reset is None:
                        # The consumer closed with PUBLISH records unread. The kernel says so before
                        # handing out what the consumer sent last (RELEASE, BYE); read that first.
                        reset = exc.strerror or str(exc)
                        continue
                    break
                except OSError as exc:
                    reason = exc.strerror or str(exc)
                    break
                if not data:
                    break
                kind = data[0]
                if flags & socket.MSG_TRUNC:
                    self.stats.protocol_errors += 1
                    log.warning("worker %d: message of type %d from consumer is larger than %d bytes; ignored",
                                self.worker_id, kind, _RECV_BYTES)
                elif kind == _T_RELEASE:
                    self._on_release(data)
                elif kind == _T_FEEDBACK:
                    self._on_feedback_msg(data[1:])
                elif kind == _T_COMMAND:
                    self._on_command_msg(data)
                elif kind == _T_BYE:
                    reason = "consumer closed"
                else:
                    self.stats.protocol_errors += 1
                    log.warning("worker %d: unexpected message type %d from consumer", self.worker_id, kind)
                if self._results_out:  # a hint read without the lock; _retry_results checks again
                    self._retry_results()
        finally:
            if reset is not None and reason != "consumer closed":
                reason = reset
            self._on_disconnect(sock, reason)

    def _on_feedback_msg(self, payload: bytes) -> None:
        self.feedback = payload
        self.feedback_ns = time.monotonic_ns()
        self.stats.feedback_received += 1
        if self._on_feedback is None:
            return
        try:
            self._on_feedback(payload)
        except Exception as exc:  # a callback bug must not end the connection
            self.stats.feedback_errors += 1
            if self.stats.feedback_errors == 1:
                log.error("worker %d: feedback callback failed: %s: %s", self.worker_id, type(exc).__name__, exc)

    def _on_release(self, data: bytes) -> None:
        slots: tuple[int, ...] = ()
        if len(data) >= _RELEASE_FMT.size:
            _, count = _RELEASE_FMT.unpack_from(data)
            if count and len(data) == _RELEASE_FMT.size + 4 * count:
                slots = struct.unpack_from(f"<{count}I", data, _RELEASE_FMT.size)
        if not slots:
            self.stats.protocol_errors += 1
            return
        with self._lock:
            for slot in slots:
                if slot < self.n_slots and self._state[slot] == _IN_FLIGHT:
                    self._free_slot(slot)
                    self._in_flight -= 1
                    self.stats.released += 1
                else:
                    self.stats.bad_releases += 1
            if self._in_flight == 0:
                self._idle.notify_all()

    def _on_disconnect(self, sock: socket.socket, reason: str) -> None:
        with self._lock:
            if self._sock is sock:
                self._sock = None
            self._connected.clear()
            reclaimed = 0
            for slot in range(self.n_slots):
                if self._state[slot] == _IN_FLIGHT:
                    self._free_slot(slot)
                    reclaimed += 1
            self._in_flight = 0
            self.stats.reclaimed += reclaimed
            self.stats.disconnects += 1
            # The consumer fails the commands still open; none of them may reach a later connection.
            self.stats.commands_abandoned += len(self._open)
            self._open.clear()
            self._inbox.clear()
            self._inbox_bytes = 0
            self._results_out.clear()
            self._results_out_bytes = 0
            self._idle.notify_all()
            self._slot_freed.notify_all()  # waiters in acquire() give up: no consumer
            closing = self._closed
        try:
            sock.close()
        except OSError:
            pass
        if not closing:
            self.last_error = f"lost consumer: {reason}"
            level = logging.INFO if reason == "consumer closed" else logging.WARNING
            log.log(level, "worker %d: lost consumer (%s); took back %d slot(s), reconnecting", self.worker_id,
                    reason, reclaimed)

    # ------------------------------------------------------------------ shutdown
    def close(self) -> None:
        """Say BYE, stop the connection thread, unmap and unlink the segment, drop the lock.

        Stop the channel threads first. A lease still held when ``close`` runs (a channel thread
        still writing its slot) is waited for up to ``_LEASE_END_WAIT_S`` (it ends with ``publish``
        or ``abandon``); one held longer keeps the segment mapped until the lease's array is gone
        (logged; the segment name is unlinked all the same), so a late write through it never
        faults, also while the interpreter exits. A ``publish`` after ``close`` drops the sample;
        ``acquire`` returns ``None``. A second call, also from another thread while the first is
        still running, returns when the first has finished (the segment and the lock file are gone
        then).
        """
        with self._lock:
            again = self._closed
            if not again:
                self._closed = True
                self._stop.set()
                sock, pending = self._sock, self._pending
                self._sock = None  # acquire/publish drop from now on, and so do command results
                self._slot_freed.notify_all()
                if sock is not None:
                    if self._results_out:
                        self._flush_results(sock)  # best effort; the consumer fails what is still open
                    try:
                        sock.send(bytes((_T_BYE,)), _SEND_FLAGS)
                    except OSError:
                        pass
        if again:
            if threading.current_thread() is not self._thread:  # the first close() joins that thread
                self._close_done.wait(_CLOSE_WAIT_S)
            return
        try:
            self._close(sock, pending)
        finally:
            self._close_done.set()

    def _close(self, sock: socket.socket | None, pending: socket.socket | None) -> None:
        for s in (sock, pending):
            if s is not None:
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():  # pragma: no cover - would need a hung kernel call
            log.error("worker %d: connection thread did not stop", self.worker_id)
        with self._lock:
            # A channel thread may still write into a slot it leased before close(): publish and
            # abandon end the lease (and notify). Unmapping under it would fault the process.
            deadline = time.monotonic() + _LEASE_END_WAIT_S
            while _LEASED in self._state:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._slot_freed.wait(min(remaining, 0.05))
            leased = self._state.count(_LEASED)
            self._free.clear()
            self._pool = None
        if leased:
            _keep_mapping(self._shm)  # SharedMemory.close() would unmap under the lease
            log.warning("worker %d: %d leased frame(s) still in use %.0f s after close; %s stays mapped until "
                        "their arrays are gone", self.worker_id, leased, _LEASE_END_WAIT_S, self.segment_name)
        else:
            try:
                self._shm.close()
            except BufferError:  # an export other than a numpy view (those hold none, see _keep_mapping)
                _keep_mapping(self._shm)
                log.warning("worker %d: a segment export is still held; %s stays mapped until it is released",
                            self.worker_id, self.segment_name)
        _unlink_own_segment(self.segment_name, self._seg_ident)
        _drop_lock(self.lock_path, self._lock_fd)
        self._lock_fd = -1
        log.info("worker %d: producer closed, segment %s unlinked", self.worker_id, self.segment_name)

    def __enter__(self) -> "ShmProducer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ---------------------------------------------------------------------------------- consumer
@dataclass(slots=True)
class ShmConsumerStats(TransportStats):
    """Consumer counters. ``published`` counts PUBLISH records read from all producers,
    ``max_queue_depth`` the largest number of frames waiting in ``receive``'s queue.
    ``dropped_no_slot`` stays 0 here: each producer counts its own drops.

    ``send_command`` either refuses (``commands_refused``) or accepts a command; an accepted one
    ends in exactly one final result: the producer's (counted in ``command_results``) or a made-up
    error (``commands_failed``)."""

    released: int = 0
    discarded: int = 0  # queued frames dropped because their producer went away or misbehaved
    stale_releases: int = 0  # release() after close()
    bad_releases: int = 0  # release() of a token not handed out, or already released
    producers_connected: int = 0
    producers_closed: int = 0  # BYE, then EOF
    producers_lost: int = 0  # EOF or ECONNRESET without BYE (crash, SIGKILL)
    rejected: int = 0
    protocol_errors: int = 0
    publish_gaps: int = 0  # holes in a connection's PUBLISH counter (should stay 0)
    release_retries: int = 0
    accept_errors: int = 0  # accept() failed (EMFILE and the like); accepting pauses briefly
    drop_records: int = 0  # drop records (samples a producer dropped for lack of a slot) read
    feedback_sent: int = 0
    feedback_dropped: int = 0  # producer not connected or its socket full
    commands_sent: int = 0  # COMMAND records written to a socket
    commands_refused: int = 0  # send_command returned None: not connected, inbox full, too many pending, queue full
    commands_queued: int = 0  # accepted while the producer's socket was full: sent later, in order
    commands_failed: int = 0  # made-up final error results: the connection ended first, or close()
    command_results: int = 0  # COMMAND_RESULT records taken in (several per command possible)
    command_results_unknown: int = 0  # for a command id the connection does not have open: ignored
    command_results_dropped: int = 0  # inbox full: a non-final result dropped, a final one made an error
    reports_joined: int = 0  # reports that came in REPORT_PART records
    reports_incomplete: int = 0  # reports in parts given up before their last part (the producer could not send it)
    # PUBLISH records (frames or drop records) for a channel the connection's worker does not own
    # (set_channel_owners): each quarantined the connection, none was handed out
    foreign_channel_frames: int = 0
    # reports that could not be handled (REPORT or REPORT_PART: any exception) or that the supervisor
    # rejected (reject_report); the first of a connection quarantines it
    bad_reports: int = 0

    def as_dict(self) -> dict:
        return _stats_dict(self)


@dataclass(frozen=True, slots=True)
class ChannelSeqs:
    """One channel's sequence numbers as the consumer read them on one connection, fixed when the
    connection ended (``ProducerInfo.seqs``). The supervisor accounts with it for the samples of a
    worker that died between two reports (design 12장).

    ``first`` and ``last`` are the first and the last number read. ``drops`` are the numbers of
    drop records (no slot), ``gaps`` the [start, stop) ranges never read between two records
    (resize errors, samples lost on the producer side), ``discarded`` the frames the consumer
    dropped unread when the connection ended (never handed out: no outcome was counted for them).
    Drops and gaps are the newest ``_SEQ_LOG_MAX`` of each; they are complete from
    ``complete_from`` on.
    """

    first: int
    last: int
    drops: tuple[int, ...] = ()
    gaps: tuple[tuple[int, int], ...] = ()
    discarded: tuple[int, ...] = ()
    complete_from: int = 0

    def discarded_before(self, seq: int) -> int:
        """Frames discarded unread with a number below ``seq``."""
        return sum(1 for s in self.discarded if s < seq)

    def unreported(self, start: int) -> tuple[int, int] | None:
        """For the numbers ``start`` .. ``last`` (a dead producer's samples after its last report):
        (drop records, numbers that never reached the inference side: never read, or discarded
        unread). The rest were frames the inference side received. None when the notes do not
        cover all of them: ``start`` lies before the first number read on this connection (those
        may have travelled on an earlier one) or before ``complete_from``."""
        if start < self.first or start < self.complete_from:
            return None
        stop = self.last + 1
        drops = sum(1 for s in self.drops if s >= start)
        lost = sum(1 for s in self.discarded if s >= start)
        for lo, hi in self.gaps:
            lost += max(0, min(hi, stop) - max(lo, start))
        return drops, lost


_SEQ_LOG_MAX = 512  # consumer, per channel and connection: drop records and gaps remembered (the newest)


class _SeqLog:
    """The consumer's notes on one channel's sequence numbers while a connection is open."""

    __slots__ = ("first", "drops", "gaps", "complete_from")

    def __init__(self, first: int) -> None:
        self.first = first
        self.drops: deque[int] | None = None  # made at the first drop record
        self.gaps: deque[tuple[int, int]] | None = None
        self.complete_from = 0

    def drop(self, seq: int) -> None:
        if self.drops is None:
            self.drops = deque(maxlen=_SEQ_LOG_MAX)
        elif len(self.drops) == _SEQ_LOG_MAX:  # the oldest goes: below it the notes are incomplete
            self.complete_from = max(self.complete_from, self.drops[0] + 1)
        self.drops.append(seq)

    def gap(self, start: int, stop: int) -> None:
        if self.gaps is None:
            self.gaps = deque(maxlen=_SEQ_LOG_MAX)
        elif len(self.gaps) == _SEQ_LOG_MAX:
            self.complete_from = max(self.complete_from, self.gaps[0][1])
        self.gaps.append((start, stop))

    def freeze(self, last: int, discarded) -> ChannelSeqs:
        return ChannelSeqs(self.first, last, tuple(self.drops or ()), tuple(self.gaps or ()), tuple(sorted(discarded)),
                           self.complete_from)


@dataclass(slots=True)
class ProducerInfo:
    """What the consumer knows about one producer connection."""

    conn_id: int
    worker_id: int
    generation: int
    pid: int  # SO_PEERCRED pid (the HELLO pid when unavailable)
    uid: int
    segment: str
    n_slots: int
    state: str = "active"  # active | closed | lost | quarantined
    connected_ns: int = 0  # time.monotonic_ns()
    disconnected_ns: int = 0
    published: int = 0
    discarded: int = 0
    last_seq: dict[int, int] = field(default_factory=dict)  # channel_idx -> last seq published
    report: bytes | None = None  # latest complete REPORT payload (one record, or every part joined)
    report_ns: int = 0
    # channel_idx -> what the consumer read of that channel; None until the connection ended
    # (closed, lost, quarantined), then fixed (never changed again, shared by the copies).
    seqs: dict[int, ChannelSeqs] | None = None

    def copy(self) -> "ProducerInfo":
        return replace(self, last_seq=dict(self.last_seq))


@dataclass(frozen=True, slots=True)
class ProducerEvent:
    kind: str  # connected | closed | lost | quarantined
    info: ProducerInfo


class _Conn:
    __slots__ = ("id", "sock", "registered", "state", "accepted_ns", "creds", "info", "shm", "pool",
                 "busy", "out", "queued", "count", "bye", "unsent", "cmd_pending", "cmd_out", "cmd_out_bytes",
                 "cmd_partials", "seqs", "discarded_seqs", "parts", "parts_number", "parts_count")

    def __init__(self, conn_id: int, sock: socket.socket) -> None:
        self.id = conn_id
        self.sock: socket.socket | None = sock
        self.registered = False
        self.state = "hello"  # hello -> active -> gone | quarantined -> done
        self.accepted_ns = time.monotonic_ns()
        self.creds = (-1, -1, -1)
        self.info: ProducerInfo | None = None
        self.shm: shared_memory.SharedMemory | None = None
        self.pool: np.ndarray | None = None
        self.busy: set[int] = set()  # queued here or handed out
        self.out: set[int] = set()  # handed out by receive(), not yet released
        self.queued = 0
        self.count = 0
        self.bye = False
        self.unsent: list[int] = []
        self.cmd_pending: dict[int, bool] = {}  # cmd_id -> sent, until its final result (in send order)
        self.cmd_out: deque[tuple[int, bytes]] = deque()  # COMMAND records waiting for room in the socket
        self.cmd_out_bytes = 0
        self.cmd_partials: dict[int, int] = {}  # cmd_id -> non-final results so far, until its final result
        self.seqs: dict[int, _SeqLog] = {}  # channel_idx -> notes on its sequence numbers
        self.discarded_seqs: dict[int, list[int]] = {}  # channel_idx -> frames discarded unread at the end
        self.parts: list[bytes] = []  # REPORT_PART payloads of the report arriving now
        self.parts_number = 0
        self.parts_count = 0


_LISTENER = object()
_WAKE = object()


class ShmConsumer:
    """Inference side: listens for producers and hands out their frames in arrival order.

    Drop records come out of ``receive`` as a ``ReceivedFrame`` whose ``array`` and ``slot`` are
    ``None`` (nothing to release). ``send_feedback`` sends an opaque payload to one producer.

    There is no background thread: ``receive`` runs the socket loop (accept, HELLO, PUBLISH, EOF).
    Call it from one thread, as the inference engine's submit loop does; ``release`` may be called
    from any thread. Per-channel order is kept because a channel belongs to one producer and its
    records are read in order. ``on_event`` is called from inside ``receive`` (after its locks are
    released) for connected / closed / lost / quarantined producers.

    Commands: ``send_command`` and ``poll_command_results`` may be called from any thread and never
    block. A COMMAND that does not fit into the producer's socket waits in that producer's queue
    (in order, at most ``command_queue_bytes``). Queued commands are retried by ``receive`` (at
    least every 50 ms while it runs, whatever its timeout) and by every ``send_command`` and
    ``poll_command_results`` call, so they also go out while ``receive`` is not being called.
    Results are read by ``receive``; when no thread has been inside ``receive`` for 0.2 s (the
    engine stopped), ``poll_command_results`` reads the sockets itself, as long as fewer than
    4096 samples wait for ``receive``. At most ``max_pending_commands`` commands per producer
    connection may wait for their final result. Results not yet polled may take at most
    ``result_inbox_bytes``, counting 128 bytes per result besides its payload and error text;
    beyond that non-final results are dropped, final ones are kept (without their payload) and
    ``send_command`` refuses until the next ``poll_command_results``.
    """

    def __init__(
        self,
        socket_path: str | os.PathLike,
        instance_id: str,
        frame_shape: tuple[int, int, int],
        *,
        on_event: Callable[[ProducerEvent], None] | None = None,
        hello_timeout_s: float = 10.0,
        mode: int = SOCKET_MODE,
        max_pending_commands: int = MAX_PENDING_COMMANDS,
        command_queue_bytes: int = COMMAND_QUEUE_BYTES,
        result_inbox_bytes: int = RESULT_INBOX_BYTES,
        max_partial_results: int = MAX_PARTIAL_RESULTS,
    ) -> None:
        if int(max_pending_commands) < 1:
            raise ValueError(f"max_pending_commands must be at least 1, got {max_pending_commands}")
        if int(max_partial_results) < 0:
            raise ValueError(f"max_partial_results must be at least 0, got {max_partial_results}")
        if int(command_queue_bytes) < _COMMAND_FMT.size + MAX_COMMAND_BYTES:
            raise ValueError(f"command_queue_bytes must be at least {_COMMAND_FMT.size + MAX_COMMAND_BYTES}, "
                             f"got {command_queue_bytes}")
        if int(result_inbox_bytes) < MAX_COMMAND_BYTES:
            raise ValueError(f"result_inbox_bytes must be at least {MAX_COMMAND_BYTES}, got {result_inbox_bytes}")
        self.instance_id = check_instance_id(instance_id)
        self.frame_shape = tuple(int(v) for v in frame_shape)
        if len(self.frame_shape) != 3 or min(self.frame_shape) <= 0:
            raise ValueError(f"frame_shape must be (h, w, c) with positive sizes, got {frame_shape}")
        self.socket_path = os.fspath(socket_path)
        if len(os.fsencode(self.socket_path)) > _SUN_PATH_MAX:
            raise ShmTransportError(f"socket path longer than {_SUN_PATH_MAX} bytes: {self.socket_path}")
        self.stats = ShmConsumerStats()
        self._on_event = on_event
        self._hello_timeout_ns = int(hello_timeout_s * 1e9)
        self._conns: dict[int, _Conn] = {}
        self._next_id = 1
        self._ready: deque[tuple[_Conn, int | None, SampleMeta]] = deque()
        self._out: dict[int, _Conn] = {}  # hand-out token -> connection, until release()
        self._handouts = 1
        self._unmap_later: list[_Conn] = []
        self._latest: dict[int, ProducerInfo] = {}  # worker_id -> newest connection's info
        self._events: list[ProducerEvent] = []
        self._codec = _PublishCodec()
        self._io_lock = threading.Lock()  # held by receive() around the socket loop
        self._lock = threading.Lock()  # connection state, queue, counters
        self._closed = False
        self._close_done = threading.Event()
        self._next_housekeeping = 0.0
        self._accept_resume_ns = 0  # > 0 while accepting is paused
        self._log_limited = _LimitedLog()
        self._max_pending = int(max_pending_commands)
        self._cmd_queue_limit = int(command_queue_bytes)
        self._results_limit = int(result_inbox_bytes)
        self._max_partials = int(max_partial_results)
        self._next_cmd = 0  # command ids count from 1 per consumer
        self._results: list[CommandResult] = []  # for poll_command_results
        self._results_bytes = 0
        self._last_receive_ns = time.monotonic_ns()  # when a receive() call last ended
        self._owners: dict[int, int] | None = None  # channel index -> worker id (set_channel_owners)
        self._lock_path = Path(self.socket_path + ".lock")
        self._lock_fd = _take_lock(self._lock_path, 0.0, f"consumer on {self.socket_path}", mode)
        self._listener = self._sel = self._wake_r = self._wake_w = None
        try:
            self._listener = self._listen(mode)
            self._sel = selectors.DefaultSelector()
            self._sel.register(self._listener, selectors.EVENT_READ, _LISTENER)
            self._wake_r, self._wake_w = socket.socketpair()
            self._wake_r.setblocking(False)
            self._wake_w.setblocking(False)
            self._sel.register(self._wake_r, selectors.EVENT_READ, _WAKE)
        except BaseException:
            for obj in (self._sel, self._wake_r, self._wake_w, self._listener):
                if obj is not None:
                    obj.close()
            if self._listener is not None:
                try:
                    os.unlink(self.socket_path)
                except OSError:
                    pass
            _drop_lock(self._lock_path, self._lock_fd)
            raise
        log.info("consumer listening on %s (instance %s, frame %s)", self.socket_path, instance_id, self.frame_shape)

    def _listen(self, mode: int) -> socket.socket:
        path = self.socket_path
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISSOCK(st.st_mode):
                raise ShmTransportError(f"{path} exists and is not a socket")
            os.unlink(path)  # left by a consumer that died; we hold the lock
            log.info("removed stale socket %s", path)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        bound = False
        try:
            sock.bind(path)
            bound = True
            try:
                _chmod_socket(path, mode)  # never through a link swapped in meanwhile
            except ShmTransportError:
                raise
            except OSError as exc:
                log.warning("cannot set mode %o on %s: %s", mode, path, exc)
            sock.listen(128)
            sock.setblocking(False)
        except BaseException:
            sock.close()
            if bound:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            raise
        return sock

    # ------------------------------------------------------------------ FrameTransport (inference side)
    def receive(self, timeout_s: float) -> ReceivedFrame | None:
        timeout_s = max(0.0, float(timeout_s))
        deadline = time.monotonic() + timeout_s
        item = None
        events: list[ProducerEvent] = []
        with self._io_lock:
            closed = self._closed
            if not closed:
                self._poll(0.0)  # take in what is already there: accepts, HELLOs, EOFs, PUBLISHes
                item = self._pop()
                while item is None and not self._closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._poll(remaining)
                    item = self._pop()
                with self._lock:
                    events, self._events = self._events, []
            self._last_receive_ns = time.monotonic_ns()
        if closed:
            # Like an empty queue: a polling loop that has not noticed close() must not spin.
            time.sleep(timeout_s)
            return None
        if events and self._on_event is not None:
            for event in events:
                try:
                    self._on_event(event)
                except Exception:  # pragma: no cover - a callback must not break the transport
                    log.exception("producer event callback failed")
        return item

    def release(self, slot: int) -> None:
        try:
            token = operator.index(slot)
        except TypeError:
            token = None
        with self._lock:
            conn = self._out.pop(token, None) if token is not None else None
            if conn is None:
                if self._closed:
                    self.stats.stale_releases += 1
                else:
                    self.stats.bad_releases += 1
                return
            index = token & _SLOT_MASK
            conn.out.discard(index)
            conn.busy.discard(index)
            self.stats.released += 1
            if conn.state == "active":
                if conn.unsent:
                    conn.unsent.append(index)
                    self._flush_unsent(conn)
                else:
                    self._send_release(conn, index)
            elif not conn.out and conn.state in ("gone", "quarantined"):
                self._finish(conn)

    def acquire(self) -> FrameLease | None:
        raise NotImplementedError("ShmConsumer is the inference side; slots are acquired by ShmProducer")

    def publish(self, lease: FrameLease, meta: SampleMeta) -> None:
        raise NotImplementedError("ShmConsumer is the inference side; frames are published by ShmProducer")

    def abandon(self, lease: FrameLease) -> None:
        raise NotImplementedError("ShmConsumer is the inference side; leases belong to ShmProducer")

    def publish_drop(self, meta: SampleMeta) -> None:
        raise NotImplementedError("ShmConsumer is the inference side; drop records come from ShmProducer")

    # ------------------------------------------------------------------ extras
    @property
    def closed(self) -> bool:
        return self._closed

    def free_slots(self) -> int:
        """Not known on this side (each producer owns its free list); always 0."""
        return 0

    def send_feedback(self, worker_id: int, payload: bytes) -> bool:
        """Send an opaque payload to the producer of ``worker_id`` (best effort: False, counted in
        ``feedback_dropped``, when that producer is not connected or its socket is full)."""
        if len(payload) > MAX_REPORT_BYTES:
            raise ValueError(f"feedback of {len(payload)} bytes exceeds {MAX_REPORT_BYTES}")
        msg = bytes((_T_FEEDBACK,)) + bytes(payload)
        with self._lock:
            info = self._latest.get(worker_id)
            conn = self._conns.get(info.conn_id) if info is not None else None
            if conn is None or conn.state != "active" or conn.sock is None:
                self.stats.feedback_dropped += 1
                return False
            try:
                conn.sock.send(msg, _SEND_FLAGS)
            except OSError:
                self.stats.feedback_dropped += 1
                return False
            self.stats.feedback_sent += 1
            return True

    def send_command(self, worker_id: int, payload: bytes) -> int | None:
        """Send an opaque command to the producer of ``worker_id``; returns its ``cmd_id``.

        Never blocks. ``None`` (counted in ``commands_refused``): that producer is not connected
        (or said BYE), the result inbox is full (``poll_command_results`` has not been called for a
        while), the producer has ``max_pending_commands`` commands without a final result, or its
        send queue is full. An accepted command gets exactly one final ``CommandResult`` from
        ``poll_command_results``, with ``error`` set if the connection ends first. A payload over
        ``MAX_COMMAND_BYTES`` raises ``ValueError``, one that is not bytes-like ``TypeError``.
        """
        payload = _as_bytes(payload)
        if len(payload) > MAX_COMMAND_BYTES:
            raise ValueError(f"command of {len(payload)} bytes exceeds {MAX_COMMAND_BYTES}")
        size = _COMMAND_FMT.size + len(payload)
        with self._lock:
            conn = self._active_conn(worker_id)
            refusal = None
            if conn is None:
                refusal = "not connected"
            elif self._results_bytes + _RESULT_OVERHEAD > self._results_limit:
                # Not even an empty result fits. Every accepted command keeps its final result in a
                # full inbox, so refusing new ones while nobody polls is what bounds the inbox.
                refusal = f"result inbox full ({self._results_bytes} bytes not polled)"
            elif len(conn.cmd_pending) >= self._max_pending:
                refusal = f"{len(conn.cmd_pending)} commands wait for their final result"
            else:
                if conn.cmd_out:
                    self._flush_commands(conn)  # the older ones first
                if conn.cmd_out and conn.cmd_out_bytes + size > self._cmd_queue_limit:
                    refusal = f"send queue full ({conn.cmd_out_bytes} bytes waiting for room in the socket)"
            if refusal is not None:
                self.stats.commands_refused += 1
                self._log_limited(logging.WARNING, f"command-refused:{worker_id}:{refusal[:12]}",
                                  "command for worker %s refused: %s", worker_id, refusal)
                return None
            self._next_cmd += 1
            cmd_id = self._next_cmd
            conn.cmd_pending[cmd_id] = False
            conn.cmd_out.append((cmd_id, _COMMAND_FMT.pack(_T_COMMAND, cmd_id) + payload))
            conn.cmd_out_bytes += size
            self._flush_commands(conn)
            if conn.cmd_out:
                self.stats.commands_queued += 1
            return cmd_id

    def poll_command_results(self) -> list[CommandResult]:
        """Command results that arrived since the last call, in arrival order (thread-safe, never
        blocks). Also retries COMMAND records queued behind a full socket, and reads the sockets
        when no thread has been inside ``receive`` for 0.2 s, unless 4096 samples already wait
        for ``receive`` (a stalled engine: its producers then drop and count samples, as without
        this read). After ``close`` it still returns the results made up for the commands that
        were pending then."""
        if (not self._closed and time.monotonic_ns() - self._last_receive_ns > _IDLE_IO_NS
                and len(self._ready) < _IDLE_READY_MAX and self._io_lock.acquire(blocking=False)):
            try:
                if not self._closed:
                    self._poll(0.0)
            finally:
                self._io_lock.release()
        with self._lock:
            if not self._closed:
                for conn in self._conns.values():
                    if conn.cmd_out and conn.state == "active":
                        self._flush_commands(conn)
            if not self._results:
                return []
            out, self._results = self._results, []
            self._results_bytes = 0
        return out

    def pending_commands(self, worker_id: int | None = None) -> int:
        """Accepted commands without a final result (of one worker's current connection, or all)."""
        with self._lock:
            return sum(len(c.cmd_pending) for c in self._conns.values()
                       if worker_id is None or (c.info is not None and c.info.worker_id == worker_id))

    @property
    def n_slots(self) -> int:
        """Slots of all connected producers."""
        with self._lock:
            return sum(c.info.n_slots for c in self._conns.values() if c.state == "active" and c.info)

    def pending(self) -> int:
        with self._lock:
            return len(self._ready)

    def held(self) -> int:
        """Frames handed out by ``receive`` and not released yet."""
        with self._lock:
            return len(self._out)

    def producers(self) -> list[ProducerInfo]:
        """Copies of the newest connection info per worker id, including closed or lost ones."""
        with self._lock:
            return [info.copy() for info in self._latest.values()]

    def set_channel_owners(self, owners: Mapping[int, int] | None) -> None:
        """Channel index -> worker id: from now on a PUBLISH record for a channel that is not
        mapped to the connection's worker id quarantines that connection (``foreign_channel_frames``).
        Replaces the map (a copy is kept); None turns the check off. Thread-safe."""
        table = None if owners is None else {int(k): int(v) for k, v in owners.items()}
        with self._lock:
            self._owners = table

    def reject_report(self, conn_id: int, reason: str) -> bool:
        """The reader of ``ProducerInfo.report`` cannot use the report of connection ``conn_id``
        (``reason`` is logged masked): counts ``bad_reports`` and quarantines the connection when it
        is still active. True when it quarantined. Thread-safe."""
        with self._lock:
            self.stats.bad_reports += 1
            conn = self._conns.get(conn_id)
            if conn is None or conn.state != "active":
                return False
            self._quarantine(conn, f"bad report: {mask_text(str(reason))}")
        try:
            self._wake_w.send(b"\0", socket.MSG_DONTWAIT)  # receive() hands out the quarantine event
        except (OSError, AttributeError):
            pass
        return True

    def mapped_segments(self) -> int:
        with self._lock:
            return sum(1 for c in self._conns.values() if c.shm is not None) + len(self._unmap_later)

    # ------------------------------------------------------------------ socket loop (io lock held)
    def _poll(self, timeout: float) -> None:
        if timeout > _HOUSEKEEPING_S and self._retry_waiting():
            timeout = _HOUSEKEEPING_S  # nothing wakes select when the socket has room again: housekeeping retries
        try:
            ready = self._sel.select(timeout)
        except OSError as exc:  # pragma: no cover - EBADF after a forced close
            log.debug("select failed: %s", exc)
            return
        with self._lock:
            for key, _ in ready:
                tag = key.data
                if tag is _LISTENER:
                    self._accept()
                elif tag is _WAKE:
                    try:
                        while self._wake_r.recv(256):
                            pass
                    except OSError:
                        pass
                elif tag.state in ("hello", "active"):
                    self._read(tag)
            now = time.monotonic()
            if now >= self._next_housekeeping:
                self._next_housekeeping = now + _HOUSEKEEPING_S
                self._housekeeping()

    def _retry_waiting(self) -> bool:
        """COMMAND or RELEASE records wait for room in some producer's socket."""
        with self._lock:
            return any(c.state == "active" and (c.cmd_out or c.unsent) for c in self._conns.values())

    def _accept(self) -> None:
        while True:
            try:
                sock, _ = self._listener.accept()
            except BlockingIOError:
                return
            except OSError as exc:
                # EMFILE, ENFILE, ENOBUFS, ENOMEM: the connection stays queued and keeps the listener
                # readable, so trying again at once would spin. Stop accepting for a moment.
                self.stats.accept_errors += 1
                self._pause_accept(exc)
                return
            sock.setblocking(False)
            _grow_buffers(sock)
            conn = _Conn(self._next_id, sock)
            self._next_id += 1
            conn.creds = _peer_cred(sock)
            self._conns[conn.id] = conn
            self._sel.register(sock, selectors.EVENT_READ, conn)
            conn.registered = True

    def _pause_accept(self, exc: OSError) -> None:
        try:
            self._sel.unregister(self._listener)
        except (KeyError, ValueError):
            pass
        self._accept_resume_ns = time.monotonic_ns() + int(_ACCEPT_PAUSE_S * 1e9)
        self._log_limited(logging.WARNING, "accept", "accept failed: %s; not accepting producers for %.1f s",
                          exc.strerror or exc, _ACCEPT_PAUSE_S)

    def _read(self, conn: _Conn) -> None:
        sock = conn.sock
        reset: str | None = None
        while conn.state in ("hello", "active"):
            try:
                data, _, flags, _ = sock.recvmsg(_RECV_BYTES)
            except BlockingIOError:
                if reset is not None:  # pragma: no cover - the kernel queues the EOF with the reset
                    self._gone(conn, reset)
                return
            except ConnectionResetError as exc:
                if reset is None:
                    # The producer closed with RELEASEs unread. The kernel says so before handing out
                    # the records still queued here (a final REPORT, BYE); read them, then the EOF.
                    reset = exc.strerror or str(exc)
                    continue
                self._gone(conn, reset)
                return
            except OSError as exc:
                self._gone(conn, exc.strerror or str(exc))
                return
            if not data:
                self._gone(conn, reset or "end of stream")
                return
            kind = data[0]
            try:
                if flags & socket.MSG_TRUNC:
                    raise _ProtocolError("message larger than the receive buffer")
                if kind == _T_PUBLISH and conn.state == "active":
                    self._on_publish(conn, data)
                elif kind == _T_HELLO and conn.state == "hello":
                    self._on_hello(conn, data)
                elif kind == _T_COMMAND_RESULT and conn.state == "active":
                    self._on_command_result(conn, data)
                elif kind == _T_REPORT and conn.state == "active":
                    if conn.parts:  # a report in parts that the producer gave up; this one is newer
                        self.stats.reports_incomplete += 1
                        conn.parts = []
                    conn.info.report = data[1:]
                    conn.info.report_ns = time.monotonic_ns()
                elif kind == _T_REPORT_PART and conn.state == "active":
                    self._on_report_part(conn, data)
                elif kind == _T_BYE:
                    conn.bye = True
                else:
                    raise _ProtocolError(f"unexpected message type {kind} in state {conn.state}")
            except Exception as exc:
                report = kind in (_T_REPORT, _T_REPORT_PART) and conn.state == "active"
                if report:  # any exception while handling a report (MemoryError, a bug): never out of receive()
                    self.stats.bad_reports += 1
                    conn.parts = []
                elif not isinstance(exc, (_ProtocolError, struct.error)):
                    raise
                reason = str(exc) if isinstance(exc, (_ProtocolError, struct.error)) else safe_exc(exc)
                self._quarantine(conn, f"bad report: {reason}" if report else reason)
                return

    def _on_hello(self, conn: _Conn, data: bytes) -> None:
        n = _HELLO_FMT.size
        if len(data) < n:
            raise _ProtocolError("HELLO too short")
        (_, version, worker, generation, pid, n_slots, h, w, c, stride, offset, _size, n_inst,
         n_seg) = _HELLO_FMT.unpack_from(data)
        if len(data) != n + n_inst + n_seg:
            raise _ProtocolError("HELLO length does not match its string lengths")
        try:
            instance = data[n:n + n_inst].decode("ascii")
            seg = data[n + n_inst:].decode("ascii")
        except UnicodeDecodeError:
            raise _ProtocolError("HELLO names are not ASCII") from None
        if version != PROTOCOL_VERSION:
            return self._reject(conn, f"protocol version {version}, consumer speaks {PROTOCOL_VERSION} "
                                      "(ingest worker and inference process must come from the same release)")
        if instance != self.instance_id:
            return self._reject(conn, f"instance {instance!r}, consumer serves {self.instance_id!r}")
        if parse_segment_name(seg) != (seg, instance, worker, generation):
            return self._reject(conn, f"segment name {seg!r} does not match worker {worker} generation {generation}")
        if (h, w, c) != self.frame_shape:
            return self._reject(conn, f"frame shape {(h, w, c)}, consumer expects {self.frame_shape}")
        if not 1 <= n_slots <= MAX_SLOTS:
            return self._reject(conn, f"n_slots {n_slots} outside 1..{MAX_SLOTS}")
        previous = self._latest.get(worker)
        if previous is not None and previous.state == "active":
            old = self._conns.get(previous.conn_id)
            if old is not None and old is not conn and old.state == "active":
                self._read(old)  # a producer that died has its EOF queued: take it in first
                if old.state == "active" and not old.bye:
                    return self._reject(conn, f"worker {worker} is already connected "
                                              f"(connection {old.id}, pid {old.info.pid})")
        try:
            shm = _AttachedSegment(name=seg, create=False, track=False)
        except FileNotFoundError:
            return self._reject(conn, f"segment {seg} not found")
        except PermissionError:
            return self._reject(conn, f"no permission to open segment {seg} (check its group and mode 0660)")
        except (OSError, ValueError) as exc:
            return self._reject(conn, f"cannot open segment {seg}: {exc}")
        problem = self._check_header(shm, instance, worker, generation, pid, n_slots, (h, w, c), stride, offset)
        pool = None
        if problem is None:
            try:
                pool = np.ndarray((n_slots, h, w, c), dtype=np.uint8, buffer=shm.buf, offset=offset,
                                  strides=(stride, w * c, c, 1))
                pool.flags.writeable = False
            except (TypeError, ValueError) as exc:
                problem = f"cannot map slots: {exc}"
        if problem is None:
            try:
                conn.sock.send(_WELCOME_FMT.pack(_T_WELCOME, PROTOCOL_VERSION, os.getpid(), conn.id), _SEND_FLAGS)
            except OSError as exc:
                problem = f"cannot answer HELLO: {exc}"
        if problem is not None:
            del pool
            shm.close()
            return self._reject(conn, problem)
        peer_pid, uid, _gid = conn.creds
        info = ProducerInfo(conn_id=conn.id, worker_id=worker, generation=generation,
                            pid=peer_pid if peer_pid > 0 else pid, uid=uid, segment=seg, n_slots=n_slots,
                            connected_ns=time.monotonic_ns())
        conn.shm, conn.pool, conn.info, conn.state = shm, pool, info, "active"
        self._latest[worker] = info
        self.stats.producers_connected += 1
        self._events.append(ProducerEvent("connected", info.copy()))
        log.info("producer w%d g%d (pid %d) attached: %s, %d slots", worker, generation, info.pid, seg, n_slots)

    def _check_header(self, shm, instance, worker, generation, pid, n_slots, shape, stride, offset) -> str | None:
        if shm.size < _SEG_HEADER.size:
            return f"segment {shm.name} is too small for a header"
        (magic, layout, _proto, inst_b, h_worker, h_gen, h_pid, h_slots, h, w, c, h_stride, h_offset,
         _created) = _SEG_HEADER.unpack_from(shm.buf, 0)
        if magic != _MAGIC or layout != _LAYOUT_VERSION:
            return f"segment {shm.name} is not a slot ring of layout {_LAYOUT_VERSION}"
        if (inst_b.rstrip(b"\0"), h_worker, h_gen, h_slots, (h, w, c), h_stride, h_offset) != (
                instance.encode("ascii"), worker, generation, n_slots, shape, stride, offset):
            return f"segment {shm.name} header does not match HELLO"
        if h_pid != pid:
            # A stale segment of a dead producer, or another live producer's ring: never read it.
            return f"segment {shm.name} was created by pid {h_pid}, not by pid {pid} as its HELLO states"
        if stride < h * w * c or offset < _SEG_HEADER.size or shm.size < offset + stride * n_slots:
            return f"segment {shm.name} is smaller than its layout"
        return None

    def _reject(self, conn: _Conn, reason: str) -> None:
        self.stats.rejected += 1
        self._log_limited(logging.WARNING, f"reject:{reason}", "rejected producer connection %d (pid %d): %s",
                          conn.id, conn.creds[0], reason)
        try:
            conn.sock.send(bytes((_T_REJECT,)) + reason.encode("utf-8")[:2000], _SEND_FLAGS)
        except OSError:
            pass
        self._close_socket(conn)
        conn.state = "done"
        self._conns.pop(conn.id, None)

    def _on_report_part(self, conn: _Conn, data: bytes) -> None:  # with self._lock held
        """A REPORT_PART record. Part 0 starts a report (one still missing parts, which the
        producer could not finish sending, is dropped); every other part must continue it in
        order. The last one completes the report: its parts joined and inflated."""
        n = _REPORT_PART_FMT.size
        if len(data) <= n:
            raise _ProtocolError(f"REPORT_PART of {len(data)} bytes is too short")
        _, number, index, count = _REPORT_PART_FMT.unpack_from(data)
        if not 1 <= count <= MAX_REPORT_PARTS or index >= count:
            raise _ProtocolError(f"REPORT_PART {index} of {count} (at most {MAX_REPORT_PARTS} parts)")
        if index == 0:
            if conn.parts:
                self.stats.reports_incomplete += 1
            conn.parts, conn.parts_number, conn.parts_count = [], number, count
        elif (not conn.parts or (number, count) != (conn.parts_number, conn.parts_count)
              or index != len(conn.parts)):
            raise _ProtocolError(f"REPORT_PART {index} of {count} of report {number} out of order")
        conn.parts.append(data[n:])
        if len(conn.parts) == count:
            packed, conn.parts = b"".join(conn.parts), []
            conn.info.report = _inflate_report(packed)
            conn.info.report_ns = time.monotonic_ns()
            self.stats.reports_joined += 1

    def _on_publish(self, conn: _Conn, data: bytes) -> None:
        slot, meta, count, _t_publish = self._codec.decode(data)
        owners = self._owners
        if owners is not None and owners.get(meta.channel_idx) != conn.info.worker_id:
            # Another worker's channel (or none's): its counters and results must not change (P2D-13).
            self.stats.foreign_channel_frames += 1
            owner = owners.get(meta.channel_idx)
            raise _ProtocolError(f"PUBLISH for channel {meta.channel_idx}, which "
                                 + (f"worker {owner} owns" if owner is not None else "no worker owns"))
        drop = slot == DROP_SLOT  # a sample the producer dropped for lack of a slot: metadata only
        if not drop:
            if slot >= conn.info.n_slots:
                raise _ProtocolError(f"slot {slot} outside the ring of {conn.info.n_slots}")
            if slot in conn.busy:
                raise _ProtocolError(f"slot {slot} published again before it was released")
        if count != conn.count + 1:
            self.stats.publish_gaps += 1
        conn.count = count
        info = conn.info
        ch, seq = meta.channel_idx, meta.seq
        notes = conn.seqs.get(ch)
        if notes is None:
            notes = conn.seqs[ch] = _SeqLog(seq)
            info.last_seq[ch] = seq
        else:
            last = info.last_seq[ch]
            if seq > last:
                if seq > last + 1:
                    notes.gap(last + 1, seq)  # never read: a resize error or a loss on the producer side
                info.last_seq[ch] = seq
        conn.queued += 1
        if drop:
            notes.drop(seq)
            self._ready.append((conn, None, meta))
            self.stats.drop_records += 1
        else:
            conn.busy.add(slot)
            info.published += 1
            self._ready.append((conn, slot, meta))
            self.stats.published += 1
        if len(self._ready) > self.stats.max_queue_depth:
            self.stats.max_queue_depth = len(self._ready)

    def _on_command_result(self, conn: _Conn, data: bytes) -> None:  # with self._lock held
        n = _RESULT_FMT.size
        if len(data) < n:
            raise _ProtocolError(f"COMMAND_RESULT of {len(data)} bytes is too short")
        _, flags, cmd_id = _RESULT_FMT.unpack_from(data)
        if flags & ~(_RESULT_FINAL | _RESULT_ERROR) or flags == _RESULT_ERROR:
            raise _ProtocolError(f"COMMAND_RESULT with flags {flags:#04x}")
        if not conn.cmd_pending.get(cmd_id, False):  # never sent on this connection, or already final
            self.stats.command_results_unknown += 1
            self._log_limited(logging.WARNING, f"unknown-result:{conn.info.worker_id}",
                              "producer w%d: result for command %d, which it does not have open; ignored",
                              conn.info.worker_id, cmd_id)
            return
        payload, error = data[n:], None
        if flags & _RESULT_ERROR:  # an empty reason must still read as an error (`if r.error:`)
            payload, error = b"", mask_text(payload.decode("utf-8", "replace"))[:_ERROR_TEXT_MAX] or _NO_REASON
        final = bool(flags & _RESULT_FINAL)
        if final:
            del conn.cmd_pending[cmd_id]
            conn.cmd_partials.pop(cmd_id, None)
        else:
            partials = conn.cmd_partials.get(cmd_id, 0) + 1
            if partials > self._max_partials:  # a runaway or hostile producer: never unbounded results
                raise _ProtocolError(f"more than {self._max_partials} non-final results for command {cmd_id}")
            conn.cmd_partials[cmd_id] = partials
        self.stats.command_results += 1
        self._deliver(CommandResult(conn.info.worker_id, cmd_id, payload, final, error))

    def _deliver(self, result: CommandResult) -> None:  # with self._lock held
        """Put a result into the inbox. Every result costs its payload, its error text and
        ``_RESULT_OVERHEAD`` bytes, so empty results cannot pile up without bound either. Over the
        limit a non-final result is dropped and a final one with a payload loses it and becomes an
        error result; a final one without a payload stays as it is. Finals are always kept (one
        per accepted command), and ``send_command`` refuses while the inbox is full."""
        size = _result_size(result)
        if self._results_bytes + size > self._results_limit and (not result.final or result.payload):
            self.stats.command_results_dropped += 1
            self._log_limited(logging.WARNING, "result-inbox-full", "command result inbox full (%d bytes not "
                              "polled); results are dropped", self._results_bytes)
            if not result.final:
                return
            result = replace(result, payload=b"", error=_INBOX_FULL)
            size = _result_size(result)
        self._results.append(result)
        self._results_bytes += size

    def _active_conn(self, worker_id: int) -> _Conn | None:  # with self._lock held
        info = self._latest.get(worker_id)
        conn = self._conns.get(info.conn_id) if info is not None else None
        if self._closed or conn is None or conn.state != "active" or conn.sock is None or conn.bye:
            return None
        return conn

    def _flush_commands(self, conn: _Conn) -> None:  # with self._lock held
        out = conn.cmd_out
        while out:
            cmd_id, record = out[0]
            try:
                conn.sock.send(record, _SEND_FLAGS)
            except BlockingIOError:
                return  # retried by receive() housekeeping, send_command and poll_command_results
            except OSError as exc:
                if exc.errno != errno.EMSGSIZE:
                    return  # the producer is gone (the socket loop sees the end and fails these) or a transient error
                out.popleft()  # cannot be sent on this socket at all
                conn.cmd_out_bytes -= len(record)
                if conn.cmd_pending.pop(cmd_id, None) is not None:
                    self.stats.commands_failed += 1
                    self._deliver(CommandResult(conn.info.worker_id, cmd_id, b"", True,
                                                "command does not fit into the socket buffer"))
                continue
            out.popleft()
            conn.cmd_out_bytes -= len(record)
            conn.cmd_pending[cmd_id] = True
            self.stats.commands_sent += 1

    def _fail_commands(self, conn: _Conn, reason: str) -> None:  # with self._lock held
        """One final error result for every command of ``conn`` still pending (sent or queued)."""
        conn.cmd_out.clear()
        conn.cmd_out_bytes = 0
        conn.cmd_partials.clear()
        if not conn.cmd_pending:
            return
        worker = conn.info.worker_id
        for cmd_id in conn.cmd_pending:  # in send order
            self._deliver(CommandResult(worker, cmd_id, b"", True, reason))
        self.stats.commands_failed += len(conn.cmd_pending)
        log.info("producer w%d: %d pending command(s) failed: %s", worker, len(conn.cmd_pending), reason)
        conn.cmd_pending.clear()

    def _pop(self) -> ReceivedFrame | None:
        with self._lock:
            ready = self._ready
            while ready:
                conn, slot, meta = ready.popleft()
                conn.queued -= 1
                if conn.state != "active":  # pragma: no cover - entries are purged on disconnect
                    conn.busy.discard(slot)
                    continue
                if slot is None:  # drop record: nothing is handed out, nothing to release
                    return ReceivedFrame(meta=meta, array=None, slot=None)
                token = (self._handouts << _SLOT_BITS) | slot
                self._handouts += 1
                self._out[token] = conn
                conn.out.add(slot)
                self.stats.received += 1
                return ReceivedFrame(meta=meta, array=conn.pool[slot], slot=token)
        return None

    def _send_release(self, conn: _Conn, index: int) -> None:  # with self._lock held
        try:
            conn.sock.send(_RELEASE_ONE.pack(_T_RELEASE, 1, index), _SEND_FLAGS)
        except BlockingIOError:
            conn.unsent.append(index)
            self.stats.release_retries += 1
        except OSError:
            pass  # the producer is gone; the socket loop will see EOF

    def _flush_unsent(self, conn: _Conn) -> None:  # with self._lock held
        slots, conn.unsent = conn.unsent, []
        msg = _RELEASE_FMT.pack(_T_RELEASE, len(slots)) + struct.pack(f"<{len(slots)}I", *slots)
        try:
            conn.sock.send(msg, _SEND_FLAGS)
        except BlockingIOError:
            conn.unsent = slots
            self.stats.release_retries += 1
        except OSError:
            pass

    def _purge(self, conn: _Conn) -> int:  # with self._lock held
        if not conn.queued:
            return 0
        keep: deque = deque()
        dropped = 0
        for entry in self._ready:
            if entry[0] is conn:
                if entry[1] is not None:  # drop records are not frames
                    conn.busy.discard(entry[1])
                    dropped += 1
                    meta = entry[2]
                    conn.discarded_seqs.setdefault(meta.channel_idx, []).append(meta.seq)
            else:
                keep.append(entry)
        self._ready = keep
        conn.queued = 0
        return dropped

    def _end_seqs(self, conn: _Conn) -> None:  # with self._lock held, after the purge
        """Fix what the consumer read of each channel on this connection (``ProducerInfo.seqs``)."""
        info = conn.info
        info.seqs = {ch: notes.freeze(info.last_seq[ch], conn.discarded_seqs.get(ch, ()))
                     for ch, notes in conn.seqs.items()}
        conn.seqs, conn.discarded_seqs = {}, {}

    def _stop_reading(self, conn: _Conn) -> None:  # with self._lock held
        if conn.registered:
            try:
                self._sel.unregister(conn.sock)
            except (KeyError, ValueError):
                pass
            conn.registered = False

    def _gone(self, conn: _Conn, reason: str) -> None:
        """The producer's end closed (clean close, crash, SIGKILL), or reading it failed.

        The socket stays open, unread, while frames of this producer are handed out: if the
        producer is in fact alive (a zero-length record reads as EOF; a read error), it must not
        see the connection end and take back slots that are still being read."""
        if conn.state == "hello":
            self._close_socket(conn)
            conn.state = "done"
            self._conns.pop(conn.id, None)
            return
        self._stop_reading(conn)
        dropped = self._purge(conn)
        self._end_seqs(conn)
        info = conn.info
        info.state = "closed" if conn.bye else "lost"
        info.disconnected_ns = time.monotonic_ns()
        info.discarded += dropped
        self.stats.discarded += dropped
        self._fail_commands(conn, "worker closed" if conn.bye else f"worker lost: {reason}")
        if conn.bye:
            self.stats.producers_closed += 1
            log.info("producer w%d g%d closed (%d queued frame(s) discarded)", info.worker_id, info.generation,
                     dropped)
        else:
            self.stats.producers_lost += 1
            log.warning("producer w%d g%d (pid %d) lost: %s; %d queued frame(s) discarded, %d still held",
                        info.worker_id, info.generation, info.pid, reason, dropped, len(conn.out))
        conn.state = "gone"
        self._events.append(ProducerEvent(info.state, info.copy()))
        if not conn.out:
            self._finish(conn)

    def _quarantine(self, conn: _Conn, reason: str) -> None:
        """A protocol violation: stop reading, but keep the socket open until the frames handed
        out are released, so a live producer cannot reuse slots that are still being read."""
        self.stats.protocol_errors += 1
        if conn.state == "hello":
            return self._reject(conn, reason)
        log.warning("producer w%d: protocol error: %s; quarantined", conn.info.worker_id, reason)
        self._stop_reading(conn)
        dropped = self._purge(conn)
        self._end_seqs(conn)
        conn.info.state = "quarantined"
        conn.info.disconnected_ns = time.monotonic_ns()
        conn.info.discarded += dropped
        self.stats.discarded += dropped
        self._fail_commands(conn, f"worker quarantined: {reason}")
        conn.state = "quarantined"
        self._events.append(ProducerEvent("quarantined", conn.info.copy()))
        if not conn.out:
            self._finish(conn)

    def _finish(self, conn: _Conn) -> None:  # with self._lock held; nothing handed out any more
        self._close_socket(conn)
        self._conns.pop(conn.id, None)
        conn.state = "done"
        conn.pool = None
        self._unmap(conn)

    def _unmap(self, conn: _Conn) -> bool:
        if conn.shm is None:
            return True
        try:
            conn.shm.close()
        except BufferError:  # an export other than a numpy view (see _keep_mapping); retried by housekeeping
            if conn not in self._unmap_later:
                self._unmap_later.append(conn)
            return False
        conn.shm = None
        return True

    def _close_socket(self, conn: _Conn) -> None:
        if conn.sock is None:
            return
        self._stop_reading(conn)
        try:
            conn.sock.close()
        except OSError:
            pass
        conn.sock = None

    def _housekeeping(self) -> None:  # with self._lock held
        now = time.monotonic_ns()
        for conn in list(self._conns.values()):
            if conn.state == "hello" and now - conn.accepted_ns > self._hello_timeout_ns:
                log.warning("connection %d (pid %d) sent no HELLO; closing", conn.id, conn.creds[0])
                self._gone(conn, "no HELLO")
            elif conn.state == "active":
                if conn.unsent:
                    self._flush_unsent(conn)
                if conn.cmd_out:
                    self._flush_commands(conn)
        if self._unmap_later:
            self._unmap_later = [c for c in self._unmap_later if not self._unmap(c)]
        if self._accept_resume_ns and now >= self._accept_resume_ns:
            self._accept_resume_ns = 0
            self._sel.register(self._listener, selectors.EVENT_READ, _LISTENER)

    # ------------------------------------------------------------------ shutdown
    def close(self) -> None:
        """Close every connection, unmap every segment no frame is still handed out from, remove
        the socket file and the lock.

        Call it after the inference engine has stopped and released its frames: producers take
        their slots back as soon as the connection closes, so a frame still held may be
        overwritten (logged). The segment of a frame still held stays mapped until the frame's
        array is gone, so reading it never faults, also while the interpreter exits. A second
        call, also from another thread while the first is still running, returns when the first
        has finished (the socket and lock files are gone then).
        """
        with self._lock:
            again = self._closed
            self._closed = True
        if again:
            self._close_done.wait(_CLOSE_WAIT_S)
            return
        try:
            self._close()
        finally:
            self._close_done.set()

    def _close(self) -> None:
        try:
            self._wake_w.send(b"\0", socket.MSG_DONTWAIT)
        except OSError:
            pass
        with self._io_lock, self._lock:
            held = len(self._out)
            kept = 0
            for conn in list(self._conns.values()):
                if conn.info is not None:
                    self._fail_commands(conn, "consumer closed")  # poll_command_results still returns them
                if conn.state == "active" and conn.sock is not None:
                    try:
                        conn.sock.send(bytes((_T_BYE,)), _SEND_FLAGS)
                    except OSError:
                        pass
                self._close_socket(conn)
                if conn.info is not None and conn.info.state == "active":
                    conn.info.state = "closed"
                    conn.info.disconnected_ns = time.monotonic_ns()
                conn.state = "done"
                conn.pool = None
                if conn.out and conn.shm is not None:
                    # Frames of this producer are still handed out: never close() its segment, it
                    # would unmap under their views (see _keep_mapping).
                    _keep_mapping(conn.shm)
                    conn.shm = None
                    kept += 1
                else:
                    self._unmap(conn)
            self._conns.clear()
            self._ready.clear()
            self._out.clear()
            self._unmap_later = [c for c in self._unmap_later if not self._unmap(c)]
            if held:
                log.warning("closed with %d frame(s) not released; their producers may overwrite them now", held)
            if kept:
                log.warning("%d segment(s) of frames not released stay mapped until those frames' arrays are gone",
                            kept)
            if self._unmap_later:
                log.warning("%d segment(s) stay mapped: a segment export is still held", len(self._unmap_later))
            try:
                self._sel.unregister(self._listener)
            except (KeyError, ValueError):
                pass
            self._listener.close()
            try:
                os.unlink(self.socket_path)
            except FileNotFoundError:
                pass
            self._sel.close()
            self._wake_r.close()
            self._wake_w.close()
            _drop_lock(self._lock_path, self._lock_fd)
            self._lock_fd = -1
        log.info("consumer on %s closed", self.socket_path)

    def __enter__(self) -> "ShmConsumer":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
