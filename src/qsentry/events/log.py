"""Writer of ``events.jsonl`` and ``candidates.jsonl`` (one JSON object per line).

Files: video-clock mode truncates both at start (one fresh pair per run, comparable between
runs). Live mode appends. With rotation (``rotate_bytes`` or ``rotate_s``, the pipeline's live mode)
each kind is written to ``<stem>-<UTC start>-<n>.jsonl`` next to the plain name (``n`` has 8
digits), as the results are (``sink.jsonl``): a new file before a line that would take the file
past ``rotate_bytes`` (a file holds more only when it holds a single line) or when the file has
data and is ``rotate_s`` old, and the oldest files of the kind deleted beyond ``retain_files`` or
``retain_bytes`` (0 = no limit), at start-up and after every rotation. Oldest means: earlier runs'
files first, by start tag and number (4-digit numbers of older versions included), then this
run's by number, so this run's files are kept even when the wall clock was behind an earlier run
at start; names of another form are never deleted or counted. A restart starts new files and never
deletes the earlier run's files except through that retention. Rotation 0/0 means one file per
kind and no retention.

Writer thread (``sink.jsonl.LineWriter``, one per EventLog for both files): ``event()`` and
``candidate()`` only encode and queue the line. The writer writes the queued lines when
``flush_interval_s`` (1 s) has passed since its last write, when 64 KiB are waiting, on ``flush()``
(which blocks until every line queued before it is written or counted lost) and on ``close()``.
``tick()`` only wakes the writer and never blocks. Lines whose ``kind`` is in ``urgent_kinds`` wake
the writer at once: by default the alarm and media lines in live mode (``LIVE_URGENT_KINDS``), so a
consumer that follows the file sees an alarm within milliseconds (MUST-05 AC1 budgets 1 s from
capture to display), and a media line reaches the file within milliseconds of being handed over too,
not up to a flush interval later (decision P2D-17: an abrupt end of the process loses far fewer
media lines of snapshots and clips the media index already lists; nothing here is fsynced, so a
power cut can lose more than the queue). Video-clock mode has no urgent kinds. Each file's queue
holds at most 8 MiB or 10,000 lines. Live mode never waits for the disk: a line that does not fit is
dropped and counted in ``lines_lost`` and ``queue_dropped``. Video-clock mode never drops for lack
of room: the caller waits until the writer has made room, so the files depend on the input only.
``stats()`` and the counters never wait for I/O; ``writer_stalled_s`` is how long the writer's
current file operation has been running (0.0 when idle).

The folder is created when missing with mode 0750 (``common.safe_files.make_dir``: the umask can
narrow it; missing ancestors get the default mode; an existing folder keeps its mode; decision
P2D-10). A failed write (disk full)
never raises: the lines of that batch that did not reach the file are counted in ``lines_lost``, the
failure in ``write_errors``, and a warning is logged at most once per minute (as in ``sink.jsonl``).
A batch cut off in the middle of a line is followed by a line break before the next batch, so one
broken line never swallows the next one; this also holds across restarts in live mode (a file opened
for appending that does not end with a line break gets one before the first new line). Records that
cannot be encoded (a value that is not JSON) are counted in ``encode_errors`` and ``lines_lost``.
``close()`` writes what is queued and waits up to 10 s for the writer (lines still unwritten then
count in ``lines_lost``); after it nothing is written and no file is reopened: a later line counts
in ``lines_lost``.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import threading
import weakref
from pathlib import Path
from typing import Any, Iterable

from ..common import safe_files
from ..sink.jsonl import LineFile, LineWriter

log = logging.getLogger(__name__)

LIVE_URGENT_KINDS = frozenset(("alarm", "media"))  # live mode's default urgent kinds (P2R-12, P2D-17)


def utc_start_tag() -> str:
    """The run's start tag in rotated file names: the UTC wall clock, ``YYYYMMDDTHHMMSSZ``."""
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")


class EventLog:
    def __init__(self, out_dir: str | Path, live: bool, *, flush_interval_s: float = 1.0,
                 urgent_kinds: Iterable[str] | None = None, events_name: str = "events.jsonl",
                 candidates_name: str = "candidates.jsonl", rotate_bytes: int = 0, rotate_s: float = 0.0,
                 retain_bytes: int = 0, retain_files: int = 0) -> None:
        self.dir = Path(out_dir)
        self.live = bool(live)
        self.flush_interval_s = float(flush_interval_s)
        if urgent_kinds is None:
            self._urgent = LIVE_URGENT_KINDS if self.live else frozenset()
        else:
            self._urgent = frozenset(urgent_kinds)
        self._enc_lock = threading.Lock()
        self.encode_errors = 0
        self.rotate_bytes = max(0, int(rotate_bytes))
        self.rotate_s = max(0.0, float(rotate_s))
        self.retain_bytes = max(0, int(retain_bytes))
        self.retain_files = max(0, int(retain_files))
        self._rotating = self.rotate_bytes > 0 or self.rotate_s > 0
        self._start_tag = utc_start_tag()
        append = self.live or self._rotating
        self.events = LineFile(self.dir / events_name, append=append)
        self.candidates = LineFile(self.dir / candidates_name, append=append)
        self._writer = LineWriter([self.events, self.candidates], live=self.live,
                                  flush_interval_s=self.flush_interval_s, rotate_bytes=self.rotate_bytes,
                                  rotate_s=self.rotate_s, retain_bytes=self.retain_bytes,
                                  retain_files=self.retain_files, start_tag=self._start_tag, logger=log,
                                  label="event log", thread_name="events-writer")
        try:
            safe_files.make_dir(self.dir)  # 0750 when made here (P2D-10)
        except OSError as exc:
            self._writer.warn(exc)
        self._writer.start()
        weakref.finalize(self, self._writer.shutdown)  # an unclosed log still writes its lines and ends

    # ------------------------------------------------------------------ public
    def event(self, rec: dict[str, Any]) -> None:
        """Queue one events.jsonl line."""
        self._write(self.events, rec, rec.get("kind") in self._urgent)

    def candidate(self, rec: dict[str, Any]) -> None:
        """Queue one candidates.jsonl line."""
        self._write(self.candidates, rec, False)

    def tick(self) -> None:
        """Wake the writer if lines have waited longer than the flush interval (never blocks)."""
        self._writer.tick()

    def flush(self) -> None:
        """Block until every line queued before the call is written or counted lost."""
        self._writer.flush()

    def close(self) -> None:
        """Write what is queued and close both files (bounded wait). Idempotent; never raises
        for I/O errors."""
        self._writer.close()

    @property
    def lines_lost(self) -> int:
        return self.events.lines_lost + self.candidates.lines_lost

    @property
    def write_errors(self) -> int:
        return self.events.write_errors + self.candidates.write_errors

    @property
    def queue_dropped(self) -> int:
        return self.events.queue_dropped + self.candidates.queue_dropped

    def stats(self) -> dict:
        with self._writer.lock:
            out = {"events": self.events.stats(), "candidates": self.candidates.stats(),
                   "lines_lost": self.lines_lost, "write_errors": self.write_errors,
                   "encode_errors": self.encode_errors, "queue_dropped": self.queue_dropped}
            if self._rotating:
                out["files_deleted"] = self.events.files_deleted + self.candidates.files_deleted
        out["writer_stalled_s"] = self._writer.stalled_s()
        return out

    # ------------------------------------------------------------------ internals
    def _write(self, f: LineFile, rec: dict[str, Any], urgent: bool) -> None:
        try:
            line = (json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        except (TypeError, ValueError) as exc:
            with self._enc_lock:
                self.encode_errors += 1
            self._writer.lost(f)
            self._writer.warn(exc)
            return
        self._writer.put(f, line, urgent)
