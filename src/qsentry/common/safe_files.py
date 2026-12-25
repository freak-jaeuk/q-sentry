"""Output files and folders the product makes for itself (P2D-10; design 8장, 16장).

Every writer of the product's own output files (the results sink and the event log through
``LineWriter``, the status file, ``bench --json-out``, and the media files: snapshots and their
temporary files, clips, the media index, its lock and compaction file, the legal hold file of a new
media root and the destruction log) opens through ``open_output``:

* a new file is created with mode 0640 (``FILE_MODE``; the umask can only narrow it), a folder
  the product makes with 0750 (``DIR_MODE``; missing ancestors get the default mode). An
  existing file or folder keeps its mode: nothing is chmod-ed.
* the open never follows a link (``O_NOFOLLOW``: ELOOP) and never waits (``O_NONBLOCK``: a FIFO
  without a reader fails with ENXIO); it never truncates in the open call (``O_TRUNC``), so a
  planted entry is never cut before it is checked.
* the descriptor is then checked with ``fstat``: a regular file of this user (``geteuid``) with
  a single name (``st_nlink`` 1). Anything else (a FIFO, a device, another user's file, a hard
  link to a file elsewhere) is refused with ``RefusedFileError``, an ``OSError``, so every
  existing ``except OSError`` path counts it as a failed write. The descriptor is closed.
* only after the checks: a truncating open truncates (``ftruncate``).
* a refused entry that was there before the open is left as it was. An exclusive open (a
  temporary file, the legal hold file) or a truncating open (a clip, a fresh output file) that
  created the file itself and then refused it (the check, or the truncation; e.g. a volume that
  shows every file as another user's) removes it again, once ``lstat`` of the name still shows that
  file (``st_dev``, ``st_ino``), so such a refusal leaves no empty file behind. The removal is best
  effort: an error of ``fstat``, ``lstat`` or ``unlink`` is ignored (the refusal is what the caller
  reports), and the empty file then stays. ``remove_created`` says whether it unlinked the name (the
  legal hold file's warning says what is left); the open ignores that. An error of the descriptor's
  ``close`` after a refusal is ignored too: the refusal propagates (Linux releases the descriptor
  all the same). An exclusive open always
  created its file; a truncating open first opens the name without ``O_CREAT`` and creates only
  with ``O_EXCL`` when there was nothing (an entry made meanwhile by another writer is then opened
  as an existing one, at most ``_OPEN_TRIES`` rounds), so it knows whether the file is its own.
* an append open (``append``, also ``write_only``: the media index, its lock, a destruction log
  inside the media root, the append-mode results and event files) opens the name in one call with
  ``O_CREAT`` and removes nothing: a new file it created and then refused stays (empty). Such a
  file is shared from its creation on, as its name is: another writer may open it between this
  open and its check and use it (the media index lock: its ``flock`` is bound to that file), so the
  name is never taken away from it. The identity check shows only that the name still names the
  file, not that no one else uses it.
* ``dir_fd``: the name is opened, and a refused new file removed, relative to that open folder;
  the legal hold file of a new media root is made so, in the root folder the product just made.
* a temporary file that is renamed into place afterwards (``open_temp``): whatever entry has its
  name (a stale temporary file, or anything planted there; a link is removed, never followed) is
  unlinked, then the file is created exclusively (``O_EXCL``) and checked.
* ``operator_path``: a file an operator placed outside the product's own folders (a destruction log
  outside the media root) may be reached through a link and may belong to another user or have
  more names (an audit file, e.g. root-owned 0620); it must still be a regular file, and the open
  still never waits on a FIFO and never truncates. It is opened in one call (``O_CREAT``, a link
  followed, also a link to a file that does not exist yet); a file it creates is a regular file,
  which the regular-file check never refuses, so nothing it opens is removed.

Standard library only: ``qsentry.cli`` imports it for ``bench --json-out`` without numpy.
"""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

FILE_MODE = 0o640
DIR_MODE = 0o750

_COMMON = os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
# Appending opens read too: the torn-tail check reads the last byte on the same descriptor.
APPEND_FLAGS = os.O_RDWR | os.O_APPEND | os.O_NONBLOCK | _COMMON
TRUNCATE_FLAGS = os.O_WRONLY | os.O_NONBLOCK | _COMMON
EXCLUSIVE_FLAGS = os.O_WRONLY | os.O_EXCL | os.O_NONBLOCK | _COMMON  # O_NONBLOCK: no effect on a new file
_OPEN_TRIES = 5  # rounds of a truncating open while an entry keeps appearing and vanishing


class RefusedFileError(OSError):
    """The path is not a regular file of this user with a single name (P2D-10)."""


def check_descriptor(fd: int, path: str | os.PathLike, *, regular_only: bool = False) -> os.stat_result:
    """``fstat`` the descriptor and raise ``RefusedFileError`` unless it is a regular file of this
    user with one name (``regular_only``: unless it is a regular file). Returns the stat result."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        problem = f"not a regular file (mode {st.st_mode:o}: a FIFO, a device or a folder)"
    elif regular_only:
        return st
    elif st.st_uid != os.geteuid():
        problem = f"owned by uid {st.st_uid}, not by this user"
    elif st.st_nlink != 1:
        problem = f"a file with {st.st_nlink} names (a hard link)"
    else:
        return st
    raise RefusedFileError(errno.EPERM, f"refused: {problem}", os.fspath(path))


def open_output(path: str | os.PathLike, append: bool, *, exclusive: bool = False, write_only: bool = False,
                operator_path: bool = False, dir_fd: int | None = None) -> int:
    """Open one output file by the rule above and return the checked descriptor.

    ``append``: ``O_RDWR | O_APPEND``, the existing content kept; with ``write_only`` ``O_WRONLY``
    instead (a log the product may write but not read; its last byte cannot be checked then).
    Otherwise a truncating open: ``O_WRONLY``, truncated after the checks; with ``exclusive`` the
    file must not exist (``O_EXCL``, for a temporary file; nothing to truncate). ``operator_path``:
    a file outside the product's own folders (see above): links are followed, and only the
    regular-file check applies. ``dir_fd``: ``path`` is a name relative to that open folder."""
    if exclusive:
        flags = EXCLUSIVE_FLAGS
    else:
        flags = APPEND_FLAGS if append else TRUNCATE_FLAGS
    if write_only:
        flags = (flags & ~os.O_RDWR) | os.O_WRONLY
    if operator_path:
        flags &= ~os.O_NOFOLLOW
    at = {} if dir_fd is None else {"dir_fd": dir_fd}
    if exclusive:
        fd, created = os.open(path, flags, FILE_MODE, **at), True  # O_EXCL: the file is this call's
    elif append or operator_path:
        # One call, as in earlier versions: a new append file is shared from its creation on (see
        # above), and a new operator-path file is a regular file, never refused.
        fd, created = os.open(path, flags, FILE_MODE, **at), False
    else:
        fd, created = _open_existing_or_new(path, flags, at)
    try:
        check_descriptor(fd, path, regular_only=operator_path)
        if not append and not exclusive:
            os.ftruncate(fd, 0)
    except BaseException:
        try:
            if created:
                remove_created(path, fd, dir_fd=dir_fd)
        finally:
            try:
                os.close(fd)
            except OSError:  # never replaces the refusal; Linux releases the descriptor all the same
                pass
        raise
    return fd


def _open_existing_or_new(path: str | os.PathLike, flags: int, at: dict) -> tuple[int, bool]:
    """(descriptor, created by this call) of a truncating open with ``flags`` (``O_CREAT``
    included; ``at``: the ``dir_fd`` keyword, if any): the name is opened without ``O_CREAT`` first;
    only when nothing has it is a new file created, with ``O_EXCL``, so the call knows whether the
    file is its own. Either open keeps every other flag (``O_NOFOLLOW``: a link is never followed,
    also one planted between the two opens, which ``O_EXCL`` reports as existing). EEXIST of the
    create (another writer made the file meanwhile) starts the next round, which opens it as an
    existing file; after ``_OPEN_TRIES`` rounds that EEXIST is raised."""
    existing = flags & ~os.O_CREAT
    for round_no in range(_OPEN_TRIES):
        try:
            return os.open(path, existing, **at), False
        except FileNotFoundError:
            pass
        try:
            return os.open(path, existing | os.O_CREAT | os.O_EXCL, FILE_MODE, **at), True
        except FileExistsError:
            if round_no == _OPEN_TRIES - 1:
                raise
    raise AssertionError("unreachable")  # pragma: no cover


def remove_created(path: str | os.PathLike, fd: int, *, dir_fd: int | None = None) -> bool:
    """Unlink ``path`` (relative to the open folder ``dir_fd``, if given), a new file the caller
    created and then refused or failed to write, when its name still shows the file open on ``fd``
    (same ``st_dev`` and ``st_ino``): an entry that replaced it meanwhile is left alone. Best effort:
    errors are ignored (the refusal or the failure is what the caller reports), and the file then
    stays. True when this call unlinked the name; False otherwise: the name shows another entry or
    none, or an error of ``fstat``, ``lstat`` or ``unlink`` (the file then stays). A caller that
    reports what is left uses the value (the legal hold file of a new media root); others may ignore
    it. For files that writers do not share (made with ``O_EXCL`` or by a truncating open), never for
    a shared append file (module docstring)."""
    at = {} if dir_fd is None else {"dir_fd": dir_fd}
    try:
        st = os.fstat(fd)
        entry = os.lstat(path, **at)
        if (entry.st_dev, entry.st_ino) != (st.st_dev, st.st_ino):
            return False
        os.unlink(path, **at)
    except OSError:
        return False
    return True


def open_temp(path: str | os.PathLike) -> int:
    """Create a temporary output file (renamed into place by the caller) and return the checked
    descriptor: whatever entry has the name is unlinked first (a stale temporary file of this
    process, or anything planted there: a link is removed, never followed; a FIFO is never opened),
    then the file is created with ``O_EXCL`` (``open_output`` with ``exclusive``; a refused new file
    is removed again). An entry that cannot be unlinked (a folder) makes the create fail with
    EEXIST."""
    try:
        os.unlink(path)
    except OSError:
        pass
    return open_output(path, append=False, exclusive=True)


def last_byte_is_not_newline(fd: int, size: int) -> bool:
    """True when the file of ``size`` bytes does not end with a line break (read on the same
    descriptor, which must be open for reading; an error reads as False)."""
    if size <= 0:
        return False
    try:
        return os.pread(fd, 1, size - 1) != b"\n"
    except OSError:
        return False


def make_dir(path: str | os.PathLike) -> Path:
    """Create a folder the product owns: the last level 0750, missing ancestors the default mode,
    an existing folder unchanged."""
    p = Path(path)
    p.mkdir(mode=DIR_MODE, parents=True, exist_ok=True)
    return p


def write_new_file(path: str | os.PathLike, data: bytes) -> None:
    """Write ``data`` as the whole content of an output file (a truncating open by the rule)."""
    fd = open_output(path, append=False)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)
