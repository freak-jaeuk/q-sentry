"""Media storage: paths under the media root, the free-space watermark, atomic file writes and the
media index (MUST-06 AC4, AC5).

* ``MediaStore.resolve`` accepts only relative paths below the root with a media extension, no
  ``..`` and no hidden components (the index, lock and temporary files are hidden names).
* ``MediaStore.check_space``: new media below ``min_free_mb`` free is skipped, not attempted.
* ``MediaStore.make_parent`` creates the missing folders top-down: the media root and every folder
  below it with ``DIR_MODE`` (0750; the umask can only narrow it), missing folders above the root
  with the default mode; existing folders keep their mode. It raises ValueError when a folder
  between the root and the file is a symbolic link (to another disk, or even to another folder
  inside the root) or not a folder, checked level by level before anything is created below it.
  So media never land outside the root, where retention would not find them, and holds, index
  entries and destruction records name each file where it really is. ``write_atomic`` and the media
  worker call it before writing, so such a request ends FAILED. The media root itself may be a link
  or be spelled with '..' (``/srv/lnk/../media``): paths are never normalised as text, so the
  folders checked and created are the ones the kernel opens for the writers.
* Legal hold file of a new media root (decision P2D-11): when the product creates the media root
  itself (its own ``mkdir`` made it, through ``make_parent`` or ``MediaIndex.locked``, in either
  layout), it also creates ``legal_hold.json`` in it (``DEFAULT_HOLD_NAME``, the default of
  ``media.legal_hold_file``) holding exactly ``EMPTY_HOLD`` (no holds), mode ``FILE_MODE``, with
  O_EXCL and O_NOFOLLOW (another writer's file is kept); with ``fsync`` on, the file and the root are
  fsynced. Every folder is made with ``mkdir`` alone, so a folder that exists at the root's name or
  is made there meanwhile (another writer's root, an operator's empty folder) is never replaced and
  gets no hold file. The folder made as the root is the root as written or a missing component
  whose real path is the root's real path, both real paths taken at that component: a spelling
  that passes through the root itself (``/data/m/../m`` with ``/data/m`` missing) names it before
  its last component. The root is made with ``mkdir`` in its parent folder, opened as it is at that
  moment (links followed; with O_PATH, so write and search permission on it suffice, as for a
  ``mkdir`` by path), and then opened from there without following a link; the hold file is made
  in that descriptor, so only in the folder this call made (unless that folder is moved aside and
  another real folder takes its name between its ``mkdir`` and its open: design 16장, limit 12): a
  link above the root switched right after its ``mkdir``, or a link put at its name, never takes the
  hold file into another, existing root (one without a hold file on purpose, where retention must
  stop). An error of the parent's open or of the root's ``mkdir`` names the folder made as the root
  as written (as a ``mkdir`` by path did: the root as written, or the earlier component of a
  spelling through the root itself), never the parent or the bare name: the media worker masks the
  root's path as written in its records (not such an earlier component, nor a missing folder above
  the root, whose errors name them as in earlier versions). A new root that cannot be opened so gets
  no hold file and a warning (fail safe).
  With ``fsync`` on, ``make_parent`` then fsyncs the parent folder of each folder it made, opened by
  path for reading (as in earlier versions): below a parent the service may not read, the snapshot or
  clip whose ``make_parent`` made the root fails with PermissionError after the root and its hold
  file were made, and the next one finds the root existing. The hold file is created after every
  missing component was made (the written way of ``/data/m/legal_hold.json/..`` needs a folder of
  that name, so that root gets none). A retention sweep between the root's ``mkdir`` and its hold
  file finds the root without the file (it reports ``hold_error`` and deletes nothing) or, before
  the file's content is written, an empty file (an invalid hold file, which stops deletion the same
  way); the next sweep reads the file (fail safe). Any other error is logged as a warning that says
  exactly what is left, and changes nothing else. A failed write or ``fsync`` of the new hold file
  removes it, through the root's descriptor and only while its name still shows the file this call
  created (an operator's policy renamed over it meanwhile stays); then no file of this call is left.
  The removal is best effort: when it fails too, what stays depends on the bytes written (the sum
  of what each ``os.write`` stored): the 30 bytes of JSON or more (``EMPTY_HOLD`` is 31 bytes with
  its newline; a 30-byte file size limit stops a write there) leave the complete empty policy,
  perhaps not durable, and fewer leave a partial file (perhaps empty; not valid JSON). A failed
  ``fsync`` of the root folder leaves the complete file; after a crash its entry may be lost. What
  retention does with what is left, each warning says only for the case that it reads this file
  (the default ``media.legal_hold_file``; a hold file configured elsewhere is read instead): no
  file, an empty or a partial file stops deletion until a valid hold file is there; the complete
  policy is applied (no holds). An error of the hold file's ``close`` never propagates
  (``_create_hold_file``); after a successful write it is warned once (the file stays; with
  ``fsync`` on its complete content was synced before the close, with it off its content may be
  incomplete). A spelling through the root itself makes the root before a later
  missing component; when that later ``mkdir`` fails (ENOSPC, say), its error is raised before the
  hold file is made and later calls find the root existing, so the root stays without one (fail safe
  as well, until an operator creates it). An existing media root never gets one: from now on an
  absent hold file stops deletion, so an operator creates it once there.
* Media files open by the rule of ``common.safe_files`` (P2D-10): never through a link, never
  waiting on a FIFO, only a regular file of this user with one name, nothing truncated before these
  checks; new files 0640. A refused file is an ``OSError`` (``RefusedFileError``) that each writer
  handles like any write error. An entry that was there is left as it was. A new file that an
  exclusive or truncating open (a temporary file, a clip, the hold file) created itself and then
  refused (a volume that shows files as another user's) is removed; a new media index or lock file
  stays (an append open removes nothing: such a file is shared from its creation on).
* ``MediaStore.write_atomic``: temporary file ``.<name>.<pid>.tmp`` in the same directory
  (``safe_files.open_temp``: whatever has that name is unlinked first, a link removed and never
  followed, then the file is created with O_EXCL), fsync, rename, fsync of the directory (with
  ``fsync`` on: a file reported as written survives a power loss under its final name); on any
  error the temporary file is removed, so no partial file is left. A refused temporary file is
  reported under the final path (``RefusedFileError``), so the error text, which reaches the media
  record, carries no pid. The rename replaces whatever entry has the final name (a link, a FIFO, a
  hard link, another user's file: replaced, never followed or written through; a folder there
  fails the rename). ``make_parent`` makes new folders durable the same way.
* Product layout (contract K15; the events layer builds every media path this way)::

      <channel>/<YYYYMMDD>/<event>_snapshot.jpg | <event>_clip.mp4                (first alarm)
      <channel>/<YYYYMMDD>/<event>_<n>_snapshot.jpg | <event>_<n>_clip.mp4        (re-notification)

  with ``<channel>`` and ``<event>`` made by ``events.records.safe_component`` (1-64 ASCII letters,
  digits, '_', '.', '-', no leading dot) and ``<n>`` = 1, 2, ... per incident and kind for the media of
  re-notification alarms (decision P2D-03; a product event id is a 36-character UUID, so
  ``<event>_<n>`` stays within one 64-character component). ``is_product_path`` matches exactly this
  layout and ``temp_target`` names the file a temporary file of ``write_atomic`` stands for; the
  retention sweeper deletes nothing else (except files with an index entry).
* ``MediaIndex``: an append-only JSONL file (``.qsentry_media_index.jsonl``) with one line per
  created file (path, kind, event, size, sha256, creation time). The retention sweeper reads it for
  creation times and hashes and compacts it after deleting files. Appends and compaction hold an
  exclusive ``flock`` on ``.qsentry_media_index.lock``, so several processes (ingest workers, the
  housekeeper) can share one media root. Later lines for the same path supersede earlier ones. The
  index, its lock and the compaction's temporary file (one fixed name, written under the lock, a
  stale one removed first) are opened by the rule above (``safe_files``): a link, a FIFO, a hard
  link or another user's file planted there is refused for writing and never a target. For the
  sweeper a link or a FIFO at the index is an unreadable index (nothing is deleted), while a
  hard-linked or another user's regular index is still read (only appends to it are refused). The
  index is read without waiting (O_NONBLOCK) and only as a regular file, so a FIFO there never
  blocks the sweep or the compaction, which holds the lock every index append waits for. An append
  to an index that ends in a torn line (an earlier short write on a full disk) starts with a line
  break, so the new entry stays readable (``ends_torn``).
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import re
import stat
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterable, Iterator

from ..common import safe_files
from ..common.masking import mask_text, safe_exc

log = logging.getLogger(__name__)

INDEX_NAME = ".qsentry_media_index.jsonl"
LOCK_NAME = ".qsentry_media_index.lock"
TMP_SUFFIX = ".tmp"
COMPACT_TMP_NAME = INDEX_NAME + TMP_SUFFIX  # the index compaction's temporary file
MEDIA_EXTENSIONS = (".jpg", ".jpeg", ".mp4")
FILE_MODE = safe_files.FILE_MODE  # 0640
DIR_MODE = safe_files.DIR_MODE  # 0750
DEFAULT_HOLD_NAME = "legal_hold.json"  # media.legal_hold_file default; made with a new media root
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'  # the hold file of a new media root: no holds


class MediaStore:
    def __init__(self, root: Path | str, *, min_free_mb: float = 0.0, fsync: bool = True) -> None:
        self.root = Path(root)
        self.min_free_mb = float(min_free_mb)
        self.fsync = bool(fsync)

    def resolve(self, rel_path: str, extensions: tuple[str, ...] = MEDIA_EXTENSIONS) -> Path:
        """Absolute path of a media file; ValueError (message without the path) when not allowed."""
        if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path or "\\" in rel_path:
            raise ValueError("invalid media path")
        p = PurePosixPath(rel_path)
        if p.is_absolute() or not p.parts:
            raise ValueError("media path must be relative to the media root")
        for part in p.parts:
            if part in ("", ".", "..") or part.startswith("."):
                raise ValueError("media path must not contain '..' or hidden components")
        if not p.name.lower().endswith(extensions):
            raise ValueError(f"media path must end with one of {', '.join(extensions)}")
        return self.root.joinpath(*p.parts)

    def free_mb(self) -> float | None:
        try:
            st = os.statvfs(self.root if self.root.exists() else self.root.parent)
        except OSError:
            return None
        return st.f_bavail * st.f_frsize / (1024 * 1024)

    def check_space(self) -> tuple[bool, float | None]:
        """(enough free space for new media, free MiB or None if unknown)."""
        free = self.free_mb()
        if free is None or self.min_free_mb <= 0:
            return True, free
        return free >= self.min_free_mb, free

    def make_parent(self, path: Path) -> None:
        """Create the folders above ``path`` top-down (the root and the folders below it with
        DIR_MODE); with ``fsync`` on, the entries of new folders are made durable (each lives in
        its parent folder). ValueError when ``path`` is not below the root, or when a folder
        between the root and ``path`` is a symbolic link or not a folder (checked level by level
        with lstat before anything is created below it, also when the folders exist already).

        The paths are never normalised as text (no ``os.path.abspath``/``normpath``): the kernel
        resolves a '..' that follows a linked folder in the link's target, so a root spelled
        ``<x>/link/../media`` is checked and created exactly where the writers open it. The levels
        are walked from the root as given; the root's own components may be links or '..'."""
        root = Path(self.root).absolute()  # absolute() only puts the working folder in front
        parent = Path(path).absolute().parent
        try:
            below = parent.relative_to(root).parts  # lexical; pathlib keeps '..' as a part
        except ValueError:
            raise ValueError("media path outside the media root") from None
        if ".." in below:
            raise ValueError("media path outside the media root")
        created: list[Path] = []
        _make_root(root, created, fsync=self.fsync)
        cur = root
        for part in below:
            cur = cur / part
            try:
                st = os.lstat(cur)
            except FileNotFoundError:
                if _mkdir(cur, DIR_MODE):
                    created.append(cur)
                    continue
                st = os.lstat(cur)  # made meanwhile by another writer sharing the root
            if not stat.S_ISDIR(st.st_mode):
                raise ValueError("a folder below the media root is a symbolic link or not a folder; "
                                 "media are written only to plain folders below the media root")
        if self.fsync:
            for d in created:
                fsync_dir(d.parent)

    def write_atomic(self, path: Path, data: bytes) -> None:
        """Write ``data`` to ``path`` through a temporary file and a rename (no partial file)."""
        self.make_parent(path)
        tmp = path.with_name(f".{path.name}.{os.getpid()}{TMP_SUFFIX}")
        try:
            fd = safe_files.open_temp(tmp)  # what has the name is unlinked, never opened (P2D-10)
        except safe_files.RefusedFileError as exc:
            # Named by the final path: the temporary name holds the pid, and the error text reaches
            # the media record, which must not depend on the process (MUST-13 AC2).
            raise safe_files.RefusedFileError(exc.errno, exc.strerror, os.fspath(path)) from None
        try:
            _write_all(fd, data)
            if self.fsync:
                os.fsync(fd)
        except BaseException:
            os.close(fd)
            _remove(tmp)
            raise
        os.close(fd)
        try:
            os.replace(tmp, path)
        except BaseException:
            _remove(tmp)
            raise
        if self.fsync:
            try:
                fsync_dir(path.parent)  # the rename itself must survive a crash before we report it
            except BaseException:
                _remove(path)
                raise


def fsync_dir(path: Path) -> None:
    """fsync a folder, so that entries created or renamed in it survive a crash."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _mkdir(path: Path, mode: int) -> bool:
    """True when this call made the folder; False when it exists (several writers share a root)."""
    try:
        os.mkdir(path, mode)
        return True
    except FileExistsError:
        return False


def _make_root(root: Path, created: list[Path], *, fsync: bool = False) -> None:
    """Create a missing media root (DIR_MODE) and its missing ancestors (default mode), top-down;
    appends what was made to ``created``. ``root`` is walked up with ``Path.parent``, which keeps
    '..' (never normalised as text), so every folder is made where the kernel will look for it.
    Each folder is made with ``mkdir`` alone: a folder that exists or is made meanwhile at its name
    (another writer's root, an operator's empty folder) is used as it is, never replaced.

    A missing component is made as the root (DIR_MODE) when it is ``root`` itself or its real path
    is the root's real path, both taken at that component (missing components count as plain
    folders, which is what is made of them): a spelling that passes through the root itself
    (``/data/m/../m`` with ``/data/m`` missing) names it before its last component, which then
    exists. The first root folder is made by ``_mkdir_root``: in its parent folder's descriptor,
    then opened from there without following a link. If this call made it, it gets its empty legal
    hold file in that descriptor (``_create_hold_file``), after every missing component exists: the
    written way may need a folder of that name (``/data/m/legal_hold.json/..``; that root then gets
    none). A retention sweep before the hold file exists reports ``hold_error`` and deletes nothing
    (fail safe). An error of a later component's ``mkdir`` (after a spelling through the root made
    the root) skips the hold file, and later calls find the root existing: it stays without one,
    which the sweep reports the same way until an operator creates it. What stays open (design 16장,
    limit 12): a link switched between the two real paths of a component, or between components,
    can still make the root of a spelling through itself an ancestor (the default mode, no hold
    file: fail safe), and a new root moved aside and replaced by another folder between its
    ``mkdir`` and its open (which needs write access to its parent folder) gets the hold file in
    that folder."""
    missing = []
    p = root
    while not os.path.lexists(p) and p != p.parent:
        missing.append(p)
        p = p.parent
    if not missing:
        return
    made_root: Path | None = None
    root_fd: int | None = None
    try:
        for d in reversed(missing):
            is_root = d == root or os.path.realpath(d) == os.path.realpath(root)
            if is_root and made_root is None:
                made, root_fd = _mkdir_root(d)
                if made:
                    created.append(d)
                    made_root = d
            elif _mkdir(d, DIR_MODE if is_root else 0o777):
                created.append(d)
        if made_root is not None and root_fd is not None:
            _create_hold_file(made_root, fsync, root_fd)
    finally:
        if root_fd is not None:
            os.close(root_fd)


def _mkdir_root(path: Path) -> tuple[bool, int | None]:
    """Make the media root ``path`` (DIR_MODE) with ``mkdir`` in its parent folder, opened as it is
    at that moment (links on the way followed), then open the folder made from there with
    O_NOFOLLOW; (made by this call, its descriptor). The parent is opened with O_PATH, without read
    permission: its descriptor only names the folder for the ``mkdir`` and the open, so write and
    search permission on it suffice, as for a ``mkdir`` by path (a parent the service may write and
    search but not read, mode 0300 say, still gets its root). (False, None) when something has the
    name already (another writer's root, an operator's folder, or a '..' component). A new root that
    cannot be opened so (moved aside and replaced by a link, say) still counts as made, gets no hold
    file and a warning (fail safe): (True, None). Other errors are raised, as by ``mkdir``: an error
    of the parent's open or of the ``mkdir`` names ``path`` as written (``_names_root``), as a
    ``mkdir`` by path named it, never the parent folder or the bare name."""
    try:
        parent = os.open(path.parent, os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
    except OSError as exc:
        raise _names_root(exc, path)
    try:
        try:
            os.mkdir(path.name, DIR_MODE, dir_fd=parent)
        except FileExistsError:
            return False, None
        except OSError as exc:
            raise _names_root(exc, path)
        try:
            return True, os.open(path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                                 dir_fd=parent)
        except OSError as exc:
            _hold_file_warning(path / DEFAULT_HOLD_NAME, _names_root(exc, path))
            return True, None
    finally:
        os.close(parent)


def _names_root(exc: OSError, path: Path) -> OSError:
    """``exc`` naming ``path``, the folder made as the media root, as written (``os.fspath``), as
    ``os.mkdir(path)`` named its error in earlier versions; class, errno and strerror
    unchanged, so the text is the same. The open of the parent folder named the parent (an absolute
    installation path) and the relative ``mkdir`` the bare name; the media worker masks only the
    root's path as written ('<media>'), so either reached the media records (design 16장). For a
    spelling through the root itself ``path`` is the earlier component made as the root, which the
    worker does not mask either (as in earlier versions)."""
    exc.filename = os.fspath(path)
    return exc


def _create_hold_file(root: Path, fsync: bool, root_fd: int) -> None:
    """``legal_hold.json`` with ``EMPTY_HOLD`` in the media root this call just made, open on
    ``root_fd`` (decision P2D-11); ``root`` names it in warnings. EEXIST: another writer made it (or
    a folder has that name). Any other error is logged as a warning (``_hold_file_warning``) that
    says what is left and changes nothing else. A failed write or ``fsync`` of the file removes it,
    only while its name still shows that file (``safe_files.remove_created``): an operator's policy
    renamed over it meanwhile stays. The bytes written are counted from what each ``os.write``
    returned (the loop of ``_write_all``, counting): a failed write keeps the count of the writes
    before it. What is left, which each warning says:

    * nothing ('nothing'): the exclusive open failed, or the file was removed. An exclusive open
      that refused the file it had just made and could not remove it leaves that empty file; the
      same warning says so ('an empty one at most');
    * the complete empty policy ('complete'): the write or the ``fsync`` failed after at least the
      30 bytes of JSON were written (``EMPTY_HOLD`` is 31 bytes, the last a newline; a 30-byte file
      size limit stops a write there), and the removal failed too (an error of its ``fstat``,
      ``lstat`` or ``unlink``): the file stays, perhaps not durable;
    * a partial file ('partial', perhaps empty, not valid JSON): the write failed before that, and
      the removal failed;
    * the complete file of a root whose ``fsync`` failed ('unsynced root'; nothing is removed then):
      after a crash its entry may be lost;
    * the file whose ``close`` failed after every byte was written ('close'; nothing is removed
      then): with ``fsync`` on its complete content was synced before the close; with it off its
      content may be incomplete (a delayed write error, a quota); the root's ``fsync`` follows as
      usual (its own warning when it fails).

    A removal that found another entry at the name, or none, also counts as failed: those warnings
    say that the file stays unless its name was replaced or removed meanwhile. What retention does
    with what is left, each warning says only for the case that it reads this file (the default
    ``media.legal_hold_file``; a configured hold file elsewhere is read instead): no file or a
    partial one stops deletion until a valid hold file is there; the complete policy is applied (no
    holds); after a failed close, whichever the file turned out to be. A sweep that read the complete
    file before a failed ``fsync`` has applied the empty policy meanwhile (design 16장, limit 12).

    ``os.close`` of the file never raises from here, and the descriptor is never closed twice
    (Linux releases it all the same): on the failure path the write's or the ``fsync``'s error and
    its warning stand; on the success path a failing close gives the 'close' warning."""
    path = root / DEFAULT_HOLD_NAME
    try:
        # O_EXCL | O_NOFOLLOW, checked; in the root's descriptor, never through its path again
        fd = safe_files.open_output(DEFAULT_HOLD_NAME, append=False, exclusive=True, dir_fd=root_fd)
    except FileExistsError:
        return
    except OSError as exc:
        _hold_file_warning(path, exc)
        return
    view = memoryview(EMPTY_HOLD)
    done = 0  # bytes of EMPTY_HOLD in the file: the sum of what each os.write stored
    try:
        while done < len(view):  # _write_all, counting
            done += os.write(fd, view[done:])
        if fsync:
            os.fsync(fd)
    except OSError as exc:
        try:
            removed = safe_files.remove_created(DEFAULT_HOLD_NAME, fd, dir_fd=root_fd)  # no partial file
        finally:
            _close_quietly(fd)
        left = "nothing" if removed else "complete" if done >= len(EMPTY_HOLD) - 1 else "partial"
        _hold_file_warning(path, exc, left)
        return
    try:
        os.close(fd)
    except OSError as exc:  # a delayed write error (EIO, a quota): warned; the descriptor is released
        _hold_file_warning(path, exc, "close")
    if fsync:
        try:
            os.fsync(root_fd)
        except OSError as exc:
            _hold_file_warning(path, exc, "unsynced root")


def _close_quietly(fd: int) -> None:
    """``os.close`` whose error is ignored (Linux releases the descriptor all the same)."""
    try:
        os.close(fd)
    except OSError:
        pass


_IF_DEFAULT = "if retention reads this file (the default media.legal_hold_file), it"
_HOLD_FILE_WARNINGS = {  # what a failed hold file of a new media root leaves (_create_hold_file)
    "nothing": "cannot create the empty legal hold file %s of a new media root: %s; no file of this call "
               "is left there (an empty one at most, when the new file was refused and could not be "
               f"removed); {_IF_DEFAULT} deletes nothing until a valid hold file is there",
    "complete": "the empty legal hold file %s of a new media root holds the complete empty policy, but "
                "writing or syncing it failed: %s; it could not be removed: unless its name was replaced "
                "or removed meanwhile, the file stays, perhaps not durable; "
                f"{_IF_DEFAULT} applies the empty policy (no holds)",
    "partial": "the empty legal hold file %s of a new media root was not written completely: %s; it could "
               "not be removed: unless its name was replaced or removed meanwhile, a partial file stays "
               f"(perhaps empty; not valid JSON); {_IF_DEFAULT} reports the file unreadable and deletes "
               "nothing until a valid hold file is there",
    "unsynced root": "the empty legal hold file %s of a new media root is complete, but the fsync of the "
                     "media root failed: %s; unless its name was replaced or removed meanwhile, the file "
                     f"stays; {_IF_DEFAULT} applies the empty policy (no holds), and after a crash, which "
                     "may lose the file's entry, it deletes nothing until a valid hold file is there",
    "close": "closing the empty legal hold file %s of a new media root failed: %s; unless its name was "
             "replaced or removed meanwhile, the file stays: with media.fsync on, its complete content was "
             "synced before the close; with it off, its content may be incomplete (a write error the file "
             f"system reported only at the close); {_IF_DEFAULT} applies the empty policy (no holds) when "
             "the file is complete, and deletes nothing until a valid hold file is there when it is not",
}


def _hold_file_warning(path: Path, exc: OSError, left: str = "nothing") -> None:
    """The warning of a failed hold file ``path`` of a new media root: the error and what is left
    there (``_HOLD_FILE_WARNINGS``: nothing, the complete empty policy, a partial file, the
    complete file of a root whose fsync failed, or the file whose close failed), and what retention
    does with it if it reads this file (the default ``media.legal_hold_file``), both masked."""
    log.warning(_HOLD_FILE_WARNINGS[left], mask_text(str(path)), mask_text(safe_exc(exc)))


def open_read(path: Path | str, flags: int = 0) -> BinaryIO:
    """``os.open(path, O_RDONLY | flags)`` as a binary file object (IsADirectoryError for a folder,
    like ``open``); the descriptor is closed on any error."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | flags)
    try:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
        return open(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def ends_torn(fd: int) -> bool:
    """True when the open file is not empty and does not end with a line break: an earlier short
    write left part of a line, so the next line must start with b"\\n" or both are lost to readers."""
    size = os.fstat(fd).st_size
    return size > 0 and os.pread(fd, 1, size - 1) != b"\n"


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    done = 0
    while done < len(view):
        done += os.write(fd, view[done:])


def _is_file_or_unknown(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:  # EACCES on a folder above it: cannot tell, so the entry stays
        return True


def _remove(path: Path) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def is_media_name(name: str) -> bool:
    return not name.startswith(".") and name.lower().endswith(MEDIA_EXTENSIONS)


def is_temp_name(name: str) -> bool:
    return name.startswith(".") and name.endswith(TMP_SUFFIX)


_COMPONENT = r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,63}"  # events.records.safe_component
_PRODUCT_RE = re.compile(rf"{_COMPONENT}/[0-9]{{8}}/{_COMPONENT}_(?:snapshot\.jpg|clip\.mp4)")
_PRODUCT_DIR_RE = re.compile(rf"{_COMPONENT}(?:/[0-9]{{8}})?")
_TEMP_RE = re.compile(r"\.(?P<name>.+)\.[0-9]+" + re.escape(TMP_SUFFIX))


def is_product_path(rel_path: str) -> bool:
    """True for a path of the product layout ``<channel>/<YYYYMMDD>/<event>_snapshot.jpg`` or
    ``_clip.mp4``, the numbered ``<event>_<n>_snapshot.jpg`` / ``_clip.mp4`` of re-notifications
    included (``<event>_<n>`` is one component; relative to the media root, '/' separated)."""
    return _PRODUCT_RE.fullmatch(rel_path) is not None


def is_product_folder(rel_path: str) -> bool:
    """True for a channel folder ``<channel>`` or a day folder ``<channel>/<YYYYMMDD>`` of the
    product layout (relative to the media root): a folder in which layout files can lie. Not, for
    example, ``lost+found`` ('+' is not in a channel id made by ``safe_component``)."""
    return _PRODUCT_DIR_RE.fullmatch(rel_path) is not None


def temp_target(name: str) -> str | None:
    """The file name that a temporary file of ``write_atomic`` (``.<name>.<pid>.tmp``) stands
    for, None for any other name."""
    m = _TEMP_RE.fullmatch(name)
    return m.group("name") if m else None


class MediaIndex:
    def __init__(self, root: Path | str, *, fsync: bool = True) -> None:
        self.root = Path(root)
        self.path = self.root / INDEX_NAME
        self.lock_path = self.root / LOCK_NAME
        self.fsync = bool(fsync)  # for the hold file of a media root made here (appends are not fsynced)

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        # not abspath: a '..' after a link is the kernel's to resolve
        _make_root(self.root.absolute(), [], fsync=self.fsync)
        # By the rule of safe_files (another user's file there could be held locked forever). The
        # lock file is never written; O_NONBLOCK does not make flock() return early.
        fd = safe_files.open_output(self.lock_path, append=True)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)  # closing releases the lock

    def append(self, entry: dict) -> None:
        line = (json.dumps(entry, separators=(",", ":"), sort_keys=True) + "\n").encode()
        with self.locked():
            fd = safe_files.open_output(self.path, append=True)
            try:
                _write_all(fd, b"\n" + line if ends_torn(fd) else line)
            finally:
                os.close(fd)

    def load(self) -> dict[str, dict]:
        """Last entry per path, with the earliest recorded creation time of that path (a clip has a
        line when it starts and one when it ends). Unreadable lines (a torn last line) are skipped.
        A FIFO or a device at the index path is never read (``RefusedFileError``, an OSError)."""
        entries: dict[str, dict] = {}
        try:
            with open_read(self.path, os.O_NOFOLLOW | os.O_NONBLOCK) as fh:  # a FIFO must not block
                safe_files.check_descriptor(fh.fileno(), self.path, regular_only=True)
                for raw in fh:
                    try:
                        e = json.loads(raw)
                    except ValueError:
                        continue
                    if not (isinstance(e, dict) and isinstance(e.get("path"), str)):
                        continue
                    old = entries.get(e["path"])
                    if old is not None and isinstance(old.get("created_ns"), int) and (
                            not isinstance(e.get("created_ns"), int) or old["created_ns"] < e["created_ns"]):
                        e = {**e, "created_ns": old["created_ns"]}
                    entries[e["path"]] = e
        except FileNotFoundError:
            pass
        return entries

    def compact(self, deleted: Iterable[str] = ()) -> int:
        """Rewrite the index with one line per path, without ``deleted`` paths and paths whose file
        no longer exists (failed clips, files removed by hand). Re-reads the index under the lock,
        so lines appended meanwhile are kept. Returns the number of entries kept. An entry whose
        file cannot be checked (a folder that cannot be searched) is kept."""
        gone = set(deleted)
        with self.locked():
            entries = [e for p, e in self.load().items()
                       if p not in gone and _is_file_or_unknown(self.root / p)]
            tmp = self.root / COMPACT_TMP_NAME  # one name is enough: compaction holds the lock
            data = "".join(json.dumps(e, separators=(",", ":"), sort_keys=True) + "\n" for e in entries).encode()
            # left by a crashed compaction, or anything planted (unlinked, never followed or opened)
            fd = safe_files.open_temp(tmp)
            try:
                _write_all(fd, data)
                os.fsync(fd)
            except BaseException:
                os.close(fd)
                _remove(tmp)
                raise
            os.close(fd)
            os.replace(tmp, self.path)
        return len(entries)
