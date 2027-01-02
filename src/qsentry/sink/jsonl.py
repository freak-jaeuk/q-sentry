"""JSON Lines result sink: one line per sample, in per-channel sample order.

Record fields (deterministic part)::

    ch      channel id
    seq     per-channel sample number
    pts     presentation timestamp (stream time base, offset across file loops)
    t       pts in seconds (6 decimals)
    src     [width, height] of the source frame
    status  ok | dropped_age | dropped_no_slot | error
            (every status but ok means "no observation" for that sample, not "nothing detected")
    model   model id@version, model_sha256 (first 16 hex), precision (effective)
    cfg     detector configuration hash (manifest + effective thresholds, first 16 hex)
    dets    [[class, score, x1, y1, x2, y2], ...] in source pixels, highest score first

With tracking on, ``ok`` lines add (``qsentry.track.records``)::

    det_tid      [id or null, ...] aligned with dets: the confirmed track each detection updated
    trk          [[id, class, state, score, x1, y1, x2, y2, first_t, last_t, hits, vx, vy], ...]
                 confirmed and lost tracks by id (state "confirmed" or "lost")
    trk_removed  [id, ...] published tracks that ended with this sample (only when not empty)

Live mode adds ``t_recv`` (UTC ISO-8601, receive time; capture time is estimated from it,
``capture_src`` says how). With ``include_perf`` it adds ``perf`` (age at inference start,
inference time, result latency, tracker CPU time and, for channels with rules, rule engine CPU
time, all in ms; ``reorder_ms``, only when it is not 0: the part of age and latency that the
B-frames cost, ``SampleMeta.reorder_ns``, which the age limit leaves out). Video-clock mode leaves out
wall-clock and perf fields, so two runs over the same input give the same line sequence for
every channel. Lines of different channels interleave in completion order, so compare runs per
channel (or after sorting the lines), not as whole files.

Files: without rotation the sink writes exactly ``path`` (truncated at start, or appended to with
``append``). With rotation (live mode) it writes ``<stem>-<UTC start>-<n><suffix>`` next to
``path`` in append mode (``n`` has 8 digits), starts a new file before a line that would take the
file past ``rotate_bytes`` (a file holds more only when it holds a single line) or when the file
has data and is ``rotate_s`` old, and deletes the oldest such files beyond ``retain_files`` or
``retain_bytes`` (0 = no limit), at start-up and after every rotation. Oldest means: files of
earlier runs first, by start tag and then by number (4-digit numbers of older versions included),
then this run's files by number; this run's files count as the newest even when the wall clock
was behind an earlier run at start. Names that do not have this form are never deleted or
counted. Rotation 0/0 means one file and no retention.

Writer thread (``LineWriter``, shared with ``qsentry.events.log``): ``__call__`` only encodes the
line and queues it; one writer thread per sink writes the queued lines at least once per
``flush_interval_s`` (or every 64 KiB, on ``flush()`` and ``close()``). The queue holds at most
8 MiB or 10,000 lines per file. Live mode never waits for the disk: a line that does not fit is
dropped and counted in ``lines_lost`` and ``queue_dropped``. Video-clock mode never drops for lack
of room: the caller waits until the writer has made room, so the file depends on the input only.
``tick()`` only wakes the writer, ``stats()`` and the counters never wait for I/O, and
``writer_stalled_s`` in ``stats()`` is how long the writer's current file operation (write, open,
close, retention) has been running (0.0 when idle).

A failed write (disk full) never raises: the complete lines of that batch that reached the file
are counted in ``lines``, the rest in ``lines_lost``, the failure in ``write_errors``, and a
warning is logged at most once per minute. A write cut off inside a line is followed by a line
break before the next line, so a broken line never swallows the next one; a file opened for
appending that does not end with a line break gets one before the first new line. ``close()``
writes what is queued and waits up to ``close_timeout_s`` (10 s) for the writer; lines still
unwritten then count in ``lines_lost``. After ``close()`` nothing is written and the file is never
reopened: a later line counts in ``lines_lost``.

Opening (P2D-10, ``qsentry.common.safe_files``): a new file is created 0640 and the folder the
sink makes 0750 (the umask can only narrow them); an existing file keeps its mode. An open never
follows a link, never waits (a FIFO) and never truncates before its checks; a path that is not
a regular file of this user with a single name (a link, a FIFO, a hard link, another user's
file) is refused like a failed open: ``write_errors`` + 1, the lines in ``lines_lost``, the
rate-limited warning, a retry at the next batch, the entry itself untouched. Appending opens read
the size and the last byte (torn tail) through the same descriptor.
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import errno
import json
import logging
import os
import re
import threading
import time
import weakref
from collections import deque
from pathlib import Path
from typing import Sequence

from ..common import safe_files
from ..common.clock import Clock
from ..common.masking import safe_exc
from ..common.types import InferResult, ProductClass

log = logging.getLogger(__name__)

_CLASS_NAMES = {int(c): c.label for c in ProductClass}
_FLUSH_BYTES = 64 * 1024
_WARN_INTERVAL_S = 60.0
QUEUE_MAX_BYTES = 8 * 1024 * 1024  # per file: about 7 s of results at 128 channels x 5 fps (proposal)
QUEUE_MAX_LINES = 10_000  # per file (proposal)
CLOSE_TIMEOUT_S = 10.0
_INDEX_DIGITS = 8


def _iso(ns: int) -> str:
    return _dt.datetime.fromtimestamp(ns / 1e9, tz=_dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def utc_start_tag() -> str:
    """The run's start tag in rotated file names: the UTC wall clock, ``YYYYMMDDTHHMMSSZ``."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _name_pattern(base: Path) -> re.Pattern:
    return re.compile(re.escape(base.stem) + r"-(\d{8}T\d{6}Z)-(\d{4,})" + re.escape(base.suffix))


def rotated_key(base: Path, name: str) -> tuple[str, int] | None:
    """(start tag, number) of a rotated file name of ``base``, or None for any other name."""
    m = _name_pattern(base).fullmatch(name)
    return (m.group(1), int(m.group(2))) if m else None


def rotated_files(base: Path) -> list[Path]:
    """The rotated files of ``base`` in its folder, oldest first by (start tag, number); names of
    another form are left out."""
    pattern = _name_pattern(base)
    found = []
    for p in base.parent.iterdir():
        m = pattern.fullmatch(p.name)
        if m:
            found.append(((m.group(1), int(m.group(2))), p))
    return [p for _, p in sorted(found)]


class LineFile:
    """One JSON Lines file of a ``LineWriter``: its queue, rotation state and counters.

    ``queue``, the counters and ``last_flush`` are guarded by the writer's lock; ``fh``, ``path``,
    ``size``, ``broken``, ``index`` and ``opened`` belong to the writer thread once it runs."""

    __slots__ = ("base", "path", "append", "fh", "queue", "queue_bytes", "urgent", "last_flush", "inflight",
                 "credit", "lines", "lines_lost", "write_errors", "queue_dropped", "files_deleted", "broken",
                 "index", "opened", "size")

    def __init__(self, path: Path, append: bool) -> None:
        self.base = Path(path)  # the plain name; rotated files are <stem>-<start>-<n><suffix> next to it
        self.path = self.base  # the file written now
        self.append = append
        self.fh = None
        self.queue: deque[bytes] = deque()
        self.queue_bytes = 0
        self.urgent = False
        self.last_flush = time.monotonic()
        self.inflight = 0  # lines taken by the writer and not yet counted written or lost
        self.credit = 0  # in-flight lines already counted lost by a close() that gave up waiting
        self.lines = 0  # lines written
        self.lines_lost = 0
        self.write_errors = 0
        self.queue_dropped = 0  # live mode: lines dropped because the queue was full (also in lines_lost)
        self.files_deleted = 0
        self.broken = False  # the last write stopped inside a line
        self.index = 0
        self.opened = time.monotonic()
        self.size = 0  # bytes in the current file

    def stats(self) -> dict:
        return {"file": self.path.name, "lines": self.lines, "lines_lost": self.lines_lost,
                "write_errors": self.write_errors}


class LineWriter:
    """Writer thread of one or more ``LineFile``s (the results sink has one, the event log two).

    Callers only queue encoded lines (``put``); the thread writes them, rotates and applies
    retention. No lock is held across I/O or logging, so ``stats()``, ``tick()`` and the counters
    never wait for the disk. Live mode drops a line that does not fit in the queue; video-clock
    mode makes the caller wait for room instead (``Condition.wait`` releases the lock)."""

    close_timeout_s = CLOSE_TIMEOUT_S

    def __init__(self, files: Sequence[LineFile], *, live: bool, flush_interval_s: float, rotate_bytes: int,
                 rotate_s: float, retain_bytes: int, retain_files: int, start_tag: str, logger: logging.Logger,
                 label: str, thread_name: str, max_bytes: int = QUEUE_MAX_BYTES,
                 max_lines: int = QUEUE_MAX_LINES) -> None:
        self.files = list(files)
        self.live = bool(live)
        self.flush_interval_s = max(0.0, float(flush_interval_s))
        self.rotate_bytes = max(0, int(rotate_bytes))
        self.rotate_s = max(0.0, float(rotate_s))
        self.retain_bytes = max(0, int(retain_bytes))
        self.retain_files = max(0, int(retain_files))
        self.rotating = self.rotate_bytes > 0 or self.rotate_s > 0
        self.start_tag = start_tag
        self.max_bytes = max(1, int(max_bytes))
        self.max_lines = max(1, int(max_lines))
        self._log = logger
        self._label = label  # "results file", "event log": the start of every warning
        self._thread_name = thread_name
        self.lock = threading.Lock()
        self._wake = threading.Condition(self.lock)  # the writer waits here
        self._room = threading.Condition(self.lock)  # video-clock callers wait here for room
        self._done_cv = threading.Condition(self.lock)  # flush() waits here
        self._closed = False  # no new lines (close() or shutdown() was called)
        self._stop = False  # the writer writes what is queued and ends
        self._abandoned = False  # close() stopped waiting for the writer
        self._ended = False  # the writer thread has ended
        self._room_waiters = 0
        self._ticket = 0  # lines queued so far
        self._done = 0  # every line queued up to this ticket is written or counted lost
        self._flush_want = 0
        self._io_since = 0.0  # monotonic start of the writer's current file operation, 0.0 when idle
        self._last_warn = float("-inf")
        self._last_drop_warn = float("-inf")
        self._last_retention_warn = float("-inf")
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ callers
    def start(self) -> None:
        """Open the files (on the caller's thread), apply start-up retention, start the writer."""
        for f in self.files:
            if self.rotating:
                f.path = self._rotated_path(f)
            self._open(f)
            if self.rotating:
                self._retain(f)
        self._thread = threading.Thread(target=self._run, name=self._thread_name, daemon=True)
        self._thread.start()

    def put(self, f: LineFile, line: bytes, urgent: bool = False) -> None:
        """Queue one encoded line. Live mode never waits; video-clock mode waits for room."""
        n = len(line)
        dropped = None
        with self.lock:
            if not self.live:
                while not (self._closed or self._ended or self._fits(f, n)):
                    self._room_waiters += 1
                    self._wake.notify()  # a full queue is due: let the writer take it
                    try:
                        self._room.wait(0.5)
                    finally:
                        self._room_waiters -= 1
            if self._closed or self._ended:
                f.lines_lost += 1  # after close(): never written
                return
            if not self._fits(f, n):  # live mode: drop, never wait for the disk
                f.lines_lost += 1
                f.queue_dropped += 1
                now = time.monotonic()
                if now - self._last_drop_warn >= _WARN_INTERVAL_S:
                    self._last_drop_warn = now
                    dropped = sum(x.queue_dropped for x in self.files)
            else:
                was_empty = not f.queue
                f.queue.append(line)
                f.queue_bytes += n
                self._ticket += 1
                if urgent:
                    f.urgent = True
                if (was_empty or urgent or f.queue_bytes >= _FLUSH_BYTES or len(f.queue) >= self.max_lines
                        or time.monotonic() - f.last_flush >= self.flush_interval_s):
                    self._wake.notify()
        if dropped is not None:
            self._log.warning("%s: queue full, line(s) dropped (%d so far)", self._label, dropped)

    def lost(self, f: LineFile, n: int = 1) -> None:
        """Count ``n`` lines of ``f`` as lost (for example a record that could not be encoded)."""
        with self.lock:
            f.lines_lost += n

    def tick(self) -> None:
        """Wake the writer when lines have waited longer than the flush interval (never blocks)."""
        with self.lock:
            now = time.monotonic()
            if any(f.queue and now - f.last_flush >= self.flush_interval_s for f in self.files):
                self._wake.notify()

    def flush(self) -> None:
        """Block until every line queued before the call is written or counted lost."""
        with self.lock:
            target = self._ticket
            if self._done >= target:
                return
            self._flush_want = max(self._flush_want, target)
            self._wake.notify()
            while self._done < target and not (self._ended or self._abandoned):
                self._done_cv.wait(1.0)

    def shutdown(self) -> None:
        """No new lines; the writer writes what is queued and ends (does not wait for it)."""
        with self.lock:
            self._closed = True
            self._stop = True
            self._wake.notify()
            self._room.notify_all()

    def close(self) -> None:
        """Write what is queued, end the writer and close the files. Idempotent; never raises for
        I/O. Waits at most ``close_timeout_s``; what is still unwritten then counts as lost."""
        self.shutdown()
        thread = self._thread
        if thread is None:  # never started
            for f in self.files:
                self._close_fh(f)
            return
        thread.join(self.close_timeout_s)
        if not thread.is_alive():
            return
        with self.lock:
            if self._abandoned or self._ended:
                return
            self._abandoned = True
            gone = 0
            for f in self.files:
                n = len(f.queue) + f.inflight - f.credit
                f.lines_lost += n
                f.credit = f.inflight
                f.queue.clear()
                f.queue_bytes = 0
                gone += n
            self._done_cv.notify_all()
        self._log.warning("%s: the writer did not finish within %.1f s; %d line(s) counted lost", self._label,
                          self.close_timeout_s, gone)

    def stalled_s(self) -> float:
        """How long the writer's current file operation has been running (0.0 when idle)."""
        since = self._io_since
        return round(max(0.0, time.monotonic() - since), 3) if since else 0.0

    def warn(self, exc: BaseException) -> None:
        """Rate-limited warning about a failed file operation (at most once per minute)."""
        now = time.monotonic()
        with self.lock:
            if now - self._last_warn < _WARN_INTERVAL_S:
                return
            self._last_warn = now
            errors = sum(f.write_errors for f in self.files)
            lost = sum(f.lines_lost for f in self.files)
        self._log.warning("%s write failed (%d failure(s), %d line(s) lost so far): %s", self._label, errors, lost,
                          safe_exc(exc))

    # ------------------------------------------------------------------ writer thread
    def _fits(self, f: LineFile, n: int) -> bool:
        return not f.queue or (f.queue_bytes + n <= self.max_bytes and len(f.queue) < self.max_lines)

    @contextlib.contextmanager
    def _io(self):
        """Marks a file operation of the writer for ``stalled_s``."""
        self._io_since = time.monotonic()
        try:
            yield
        finally:
            self._io_since = 0.0

    def _run(self) -> None:
        try:
            while True:
                with self.lock:
                    work = self._next_work()
                if work is None:
                    break
                batches, upto = work
                for f, lines in batches:
                    self._write_lines(f, lines)
                with self.lock:
                    if upto is not None:
                        self._done = max(self._done, upto)
                    self._done_cv.notify_all()
        except Exception as exc:  # pragma: no cover - a bug must not leave callers waiting
            self._log.error("%s: writer thread failed: %s", self._label, safe_exc(exc))
        finally:
            for f in self.files:
                self._close_fh(f)
            with self.lock:
                self._ended = True
                for f in self.files:  # left behind by a failed writer: counted, never written
                    f.lines_lost += len(f.queue) + f.inflight - f.credit
                    f.inflight = f.credit = 0
                    f.queue.clear()
                    f.queue_bytes = 0
                self._done = self._ticket
                self._done_cv.notify_all()
                self._room.notify_all()

    def _next_work(self):
        """Under the lock: wait until a file is due and take its lines; None when the writer ends.
        Also returns the ticket that is done once the batches are written, when nothing is left."""
        while True:
            now = time.monotonic()
            full = self._stop or self._flush_want > self._done or self._room_waiters > 0
            due, wait = [], None
            for f in self.files:
                if not f.queue:
                    continue
                if (full or f.urgent or f.queue_bytes >= _FLUSH_BYTES or len(f.queue) >= self.max_lines
                        or now - f.last_flush >= self.flush_interval_s):
                    due.append(f)
                else:
                    left = f.last_flush + self.flush_interval_s - now
                    wait = left if wait is None else min(wait, left)
            if due:
                batches = []
                for f in due:
                    lines = list(f.queue)
                    f.queue.clear()
                    f.queue_bytes = 0
                    f.urgent = False
                    f.last_flush = now
                    f.inflight += len(lines)
                    batches.append((f, lines))
                upto = self._ticket if not any(f.queue for f in self.files) else None
                self._room.notify_all()
                return batches, upto
            if self._stop:
                return None
            if self._done < self._ticket and wait is None:  # nothing queued: every taken line is done
                self._done = self._ticket
                self._done_cv.notify_all()
            self._wake.wait(wait)

    def _account(self, f: LineFile, written: int, lost: int) -> None:
        with self.lock:
            f.inflight -= written + lost
            take = min(f.credit, written + lost)
            if take:  # close() already counted these lost: count what really happened instead
                f.credit -= take
                f.lines_lost -= take
            f.lines += written
            f.lines_lost += lost

    def _write_lines(self, f: LineFile, lines: list[bytes]) -> None:
        """Write one batch in order, rotating before any line that would cross the bound."""
        i, n = 0, len(lines)
        limit = self.rotate_bytes
        while i < n:
            if self._abandoned:
                self._account(f, 0, n - i)
                return
            if self.rotating and f.fh is not None and f.size > 0:
                too_big = limit > 0 and f.size + (1 if f.broken else 0) + len(lines[i]) > limit
                too_old = self.rotate_s > 0 and time.monotonic() - f.opened >= self.rotate_s
                if too_big or too_old:
                    self._rotate(f)
            if f.fh is None:
                self._open(f)  # retry after an earlier failure (appends: never truncates)
                if f.fh is None:
                    self._account(f, 0, n - i)
                    return
            j, chunk = i + 1, f.size + (1 if f.broken else 0) + len(lines[i])
            while j < n and (limit <= 0 or chunk + len(lines[j]) <= limit):
                chunk += len(lines[j])
                j += 1
            if not self._write_chunk(f, lines[i:j]):
                self._account(f, 0, n - j)  # the rest of the batch after a failed write
                return
            i = j

    def _write_chunk(self, f: LineFile, chunk: list[bytes]) -> bool:
        lead = b"\n" if f.broken else b""
        data = lead + b"".join(chunk)
        view = memoryview(data)
        written = 0
        err: BaseException | None = None
        with self._io():
            try:
                while written < len(data):
                    k = f.fh.write(view[written:])
                    if not k:
                        raise OSError(errno.EIO, "write made no progress")
                    written += k
            except (OSError, ValueError) as exc:
                err = exc
        f.size += written
        if err is None:
            f.broken = False
            self._account(f, len(chunk), 0)
            return True
        done = view[:written].tobytes()
        full = max(0, done.count(b"\n") - (1 if lead and written > 0 else 0))
        f.broken = (written > 0 and not done.endswith(b"\n")) or (bool(lead) and written == 0)
        with self.lock:
            f.write_errors += 1
        self._account(f, full, len(chunk) - full)
        self.warn(err)
        return False

    def _rotated_path(self, f: LineFile) -> Path:
        name = f"{f.base.stem}-{self.start_tag}-{f.index:0{_INDEX_DIGITS}d}{f.base.suffix}"
        f.index += 1
        return f.base.with_name(name)

    def _rotate(self, f: LineFile) -> None:
        self._close_fh(f)
        f.path = self._rotated_path(f)
        f.broken = False  # a fresh file: a line cut off in the old one cannot swallow anything here
        self._open(f)
        self._retain(f)

    def _open(self, f: LineFile) -> None:
        """Open ``f.path`` by the rule of ``safe_files.open_output`` (appending, or truncating for
        the first open of a video-clock file); a refusal counts like any failed open."""
        f.opened = time.monotonic()
        err: OSError | None = None
        with self._io():
            fd = -1
            try:
                fd = safe_files.open_output(f.path, append=f.append)
                # The size from fstat: an O_APPEND descriptor's offset is 0 until its first write.
                size = os.fstat(fd).st_size if f.append else 0
                torn = f.append and not f.broken and safe_files.last_byte_is_not_newline(fd, size)
                f.fh = open(fd, "ab" if f.append else "wb", buffering=0)
            except OSError as exc:
                if fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(fd)
                f.fh = None
                f.size = 0
                err = exc
            else:
                f.size = size
                if torn:
                    f.broken = True  # an earlier run (or open) stopped inside a line
                f.append = True  # a later re-open (after a failure) must not truncate what was written
        if err is not None:
            with self.lock:
                f.write_errors += 1
            self.warn(err)

    def _close_fh(self, f: LineFile) -> None:
        fh, f.fh = f.fh, None
        if fh is None:
            return
        err: BaseException | None = None
        with self._io():
            try:
                fh.close()
            except (OSError, ValueError) as exc:
                err = exc
        if err is not None:
            with self.lock:
                f.write_errors += 1
            self.warn(err)

    def _retain(self, f: LineFile) -> None:
        """Delete the oldest rotated files of ``f`` beyond the retain limits (never the current one).

        Order: files of earlier runs first, by (start tag, number), then this run's by number, so
        this run's newest files are kept even when its start tag sorts before an earlier run's
        (a wall clock behind at start). Names of another form, links and folders are neither
        deleted nor counted."""
        if self.retain_files <= 0 and self.retain_bytes <= 0:
            return
        pattern = _name_pattern(f.base)
        entries = []
        try:
            with self._io(), os.scandir(f.base.parent) as it:
                for e in it:
                    m = pattern.fullmatch(e.name)
                    if m is None or e.name == f.path.name or not e.is_file(follow_symlinks=False):
                        continue
                    tag, idx = m.group(1), int(m.group(2))
                    entries.append(((tag == self.start_tag, tag, idx), e.path, e.stat(follow_symlinks=False).st_size))
        except OSError as exc:
            self._retention_warn("cannot list %s: %s", f.base.parent, exc)
            return
        entries.sort()
        total = sum(size for _, _, size in entries) + f.size
        count = len(entries) + 1
        for _, p, size in entries:
            if not ((self.retain_files > 0 and count > self.retain_files)
                    or (self.retain_bytes > 0 and total > self.retain_bytes)):
                break
            err: OSError | None = None
            with self._io():
                try:
                    os.unlink(p)
                except FileNotFoundError:
                    pass  # already gone
                except OSError as exc:
                    err = exc
            if err is not None:
                self._retention_warn("cannot delete %s: %s", os.path.basename(p), err)
                continue
            with self.lock:
                f.files_deleted += 1
            total -= size
            count -= 1

    def _retention_warn(self, fmt: str, what, exc: BaseException) -> None:
        now = time.monotonic()
        if now - self._last_retention_warn < _WARN_INTERVAL_S:
            return
        self._last_retention_warn = now
        self._log.warning("%s retention: " + fmt, self._label, what, safe_exc(exc))


class JsonlSink:
    def __init__(self, path: str | Path, clocks: list[Clock], live: bool, include_perf: bool = True, *,
                 append: bool = False, rotate_bytes: int = 0, rotate_s: float = 0.0, retain_bytes: int = 0,
                 retain_files: int = 0, flush_interval_s: float = 1.0, include_tracks: bool = True) -> None:
        from ..track.records import report_fields  # here, so the event log can share LineWriter cheaply

        self._report_fields = report_fields
        self.path = Path(path)
        safe_files.make_dir(self.path.parent)  # 0750 when the sink makes it (P2D-10)
        self._clocks = clocks
        self._live = live
        self._perf = include_perf and live
        self._tracks = include_tracks
        self._rotating = rotate_bytes > 0 or rotate_s > 0
        self._append = append or self._rotating
        self.rotate_bytes = int(rotate_bytes)
        self.rotate_s = float(rotate_s)
        self.retain_bytes = int(retain_bytes)
        self.retain_files = int(retain_files)
        self.flush_interval_s = float(flush_interval_s)
        self._start_tag = utc_start_tag()
        self._file = LineFile(self.path, append=self._append)
        self._writer = LineWriter([self._file], live=live, flush_interval_s=self.flush_interval_s,
                                  rotate_bytes=self.rotate_bytes, rotate_s=self.rotate_s, retain_bytes=self.retain_bytes,
                                  retain_files=self.retain_files, start_tag=self._start_tag, logger=log,
                                  label="results file", thread_name="results-writer")
        self._writer.start()
        weakref.finalize(self, self._writer.shutdown)  # an unclosed sink still writes its lines and ends

    # ------------------------------------------------------------------ records
    def record(self, r: InferResult) -> dict:
        m = r.meta
        d = r.detections
        dets = [
            [_CLASS_NAMES.get(int(c), str(int(c))), round(float(s), 4),
             round(float(b[0]), 1), round(float(b[1]), 1), round(float(b[2]), 1), round(float(b[3]), 1)]
            for b, s, c in zip(d.boxes, d.scores, d.classes)
        ]
        rec = {
            "ch": m.channel_id, "seq": m.seq, "pts": m.pts, "t": round(m.pts_s, 6),
            "src": [m.resize.src_w, m.resize.src_h], "status": r.status.value,
            "model": r.model_id, "model_sha256": r.model_sha256[:16], "precision": r.precision,
            "cfg": r.config_sha256[:16], "dets": dets,
        }
        if r.error:
            rec["error"] = r.error
        if r.track is not None and self._tracks:
            rec.update(self._report_fields(r.track))
        if self._live:
            clock = self._clocks[m.channel_idx]
            rec["t_recv"] = _iso(clock.wall_ns(m.t_recv_ns))
            rec["capture_src"] = m.capture_source
            if self._perf:
                rec["perf"] = {
                    "age_ms": round((r.t_infer_start_ns - m.t_recv_ns) / 1e6, 2),
                    "infer_ms": round((r.t_infer_end_ns - r.t_infer_start_ns) / 1e6, 2),
                    "latency_ms": round((r.t_emit_ns - m.t_recv_ns) / 1e6, 2),
                }
                if m.reorder_ns:
                    rec["perf"]["reorder_ms"] = round(m.reorder_ns / 1e6, 2)
                if r.track is not None:
                    rec["perf"]["track_ms"] = round(r.track.cpu_ms, 3)
                if r.rules_ms is not None:
                    rec["perf"]["rules_ms"] = round(r.rules_ms, 3)
        return rec

    def __call__(self, r: InferResult) -> None:
        """Encode and queue one result line (the writer thread writes it)."""
        line = (json.dumps(self.record(r), ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        self._writer.put(self._file, line)

    # ------------------------------------------------------------------ control
    def flush(self) -> None:
        """Block until every line queued before the call is written or counted lost."""
        self._writer.flush()

    def tick(self) -> None:
        """Wake the writer if lines have waited longer than the flush interval (never blocks)."""
        self._writer.tick()

    def close(self) -> None:
        """Write what is queued and close the file (bounded wait, see the module docstring).
        Idempotent; never raises for I/O errors (they are counted)."""
        self._writer.close()

    # ------------------------------------------------------------------ counters
    @property
    def lines(self) -> int:
        return self._file.lines

    @property
    def lines_lost(self) -> int:
        return self._file.lines_lost

    @property
    def write_errors(self) -> int:
        return self._file.write_errors

    @property
    def files_deleted(self) -> int:
        return self._file.files_deleted

    @property
    def queue_dropped(self) -> int:
        return self._file.queue_dropped

    @property
    def current_path(self) -> Path:
        return self._file.path

    @property
    def _fh(self):
        """The open file object (tests replace it with a fake disk before writing)."""
        return self._file.fh

    @_fh.setter
    def _fh(self, fh) -> None:
        self._file.fh = fh

    def stats(self) -> dict:
        f = self._file
        with self._writer.lock:
            out = {"file": f.path.name, "lines": f.lines, "lines_lost": f.lines_lost, "write_errors": f.write_errors,
                   "files_deleted": f.files_deleted, "queue_dropped": f.queue_dropped}
        out["writer_stalled_s"] = self._writer.stalled_s()
        return out
