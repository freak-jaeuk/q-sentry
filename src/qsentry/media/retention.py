"""Retention of snapshots and clips with legal hold and destruction records (MUST-06 AC4; analysis
R-S1: 30 days by default; 표준 개인정보 보호지침 제42조 제2항(표준지침 42조②) 파기 기록 — file name, destruction time or automatic deletion
period, person in charge; ``actor`` is a fixed role name, not a person).

``RetentionSweeper.sweep(now_ns)`` deletes product media older than ``retention_days``. The age is
taken from the creation time recorded in the media index; files without an index entry (made
before the index existed, by a crashed writer, or in video-clock mode, which writes no index)
use the file's mtime. Files under legal hold are kept. Every deletion appends one line to
the destruction log::

    {"path", "sha256", "kind", "event_id", "size_bytes", "created_at", "deleted_at",
     "policy": "retention 30d", "actor": "housekeeper", "reason"}

Only product media are ever deleted: a media file (.jpg, .jpeg, .mp4) that has a media index entry
or lies in the product layout ``<channel>/<YYYYMMDD>/<event>_snapshot.jpg`` / ``_clip.mp4`` or
``<event>_<n>_snapshot.jpg`` / ``_clip.mp4`` (re-notifications; ``storage.is_product_path``;
video-clock media have no index entry), and an orphaned temporary file ``.<name>.<pid>.tmp`` of such
a file. Every other file below the media root (an operator's
export, an input clip, notes) is counted as ``ignored`` and never touched, nor are the index, its
lock, the legal hold file and the destruction log. Symbolic links are never followed or deleted;
a folder that is a link is counted in ``errors`` and logged, because nothing behind it is swept,
except a link that leads to the folder of the legal hold file or the destruction log (a legal
share: no media behind it). A folder that cannot be read counts in ``errors`` and is logged when
product media could lie in it (the root, a channel or day folder of the layout, a folder with index
entries below it); any other, such as ``lost+found`` at a mount point, is skipped, since nothing in
it would be deleted. A legal hold file that exists but cannot be read or is not valid, or a media
index that cannot be read, stops the sweep before anything is deleted (fail safe). Each file is
unlinked first (freeing space first matters on a full disk) and its record is appended right after,
before the next file is touched, so a sweep that is interrupted leaves at most one deletion without
a record; the log is fsynced at the end of the sweep. A record whose path is not valid UTF-8 is
written with ``\\udcXX`` escapes (``json.loads`` and ``os.fsencode`` give the name back). When the
log ends in a torn line (an earlier short write) the next record starts on a new line (a log the
housekeeper may write but not read, e.g. a 0200 audit file, is appended to without that check). A
destruction log inside the media root opens by the rule of ``common.safe_files`` (P2D-10: never
through a link, never waiting on a FIFO, only a regular file of this user with one name); one
outside it, at a path the operator chose, may be reached through a link and belong to another user
or have more names (an audit file), but must be a regular file and is never waited on either. If the
destruction log cannot be written or is refused, the records go to the error log instead. A media
index that is not a regular file (a FIFO) stops the sweep like an unreadable one, without waiting.
Folders the sweep emptied (day and channel folders) are removed upwards, below the media root only,
except every folder the kernel passes through to reach the root as written, also inside a link's
target and through a bind mount (``<d>/m/cam01`` for the root ``<d>/m/cam01/..``, for the root
``<d>/srv/current`` with the link ``current -> <d>/m/cam01/..``, or for the root
``<d>/alias/cam01/../../m`` with ``<d>/alias`` a bind mount of ``<d>/m``): without such a folder the
root no longer resolves, and every later sweep finds no root. The root as written is walked through
folder descriptors, one component per system call (``_walk_the_way``: system calls, memory and work
constant per component and link; the paths without links are kept as a tree of components, no path
text is built), and an emptied folder is kept when its identity (device and inode) is one the walk
reached, whatever path names it, or when its path without links is one the walk passed through.
The walk's final comparison checks only the root's own folder, so a folder on the way that another
process replaced meanwhile is kept by its path; one replaced so and reached only through an alias (a
bind mount) is not kept (a residual race). Of the same class (documented, not prevented): another
process that changes the root's route during a sweep, once the walk has read a link on it (after the
walk, or during it, before its final comparison), can make the sweep remove a folder the new route
needs, and the root then no longer resolves (the root ``<d>/srv/current`` with the link
``current -> <d>/data/m`` switched to ``<d>/data/m/cam01/20261001/../..`` after the walk read it: the
emptied ``cam01/20261001`` is removed). A folder whose identity the walk reached is kept even when
the root does not need it (the source of a bind mount on the way: it stays, empty, which is
harmless). When the walk cannot reach the root's own folder (a folder on the way missing, unreadable
or not a folder, a transient error such as EIO, a link loop or more than 40 links), the sweep
removes no folder and logs one INFO line; the files it deleted, their records and the report are as
they are, and the folders it emptied stay (later sweeps do not revisit them). A sweep that removed no
file skips this removal step and its path work (no walk, no resolving of folders); the sweep itself
still resolves paths (the hold file's, the destruction log's, the root's for the scan). Known limit
(as in earlier versions): a legal hold file or destruction log spelled through a folder below the
root (``<m>/cam01/../legal_hold.json``) does not keep that folder; see design 16장. The integrator
schedules ``sweep`` (e.g. hourly).

Legal hold file (JSON)::

    {"event_ids": ["<event id>", ...], "paths": ["cam01/20261126/<file>", "cam02/20261127/", ...]}

or a plain list of strings, each matched as an event id and as a path. Any other key (a typo such
as ``event_id``) makes the file invalid, except free-text ``comment`` and ``note``: a hold must
never be lost silently. A media root the product creates gets the empty hold file
``{"event_ids": [], "paths": []}`` with it (``storage.DEFAULT_HOLD_NAME``; decision P2D-11). No
directory entry at the hold path, at the default or a configured path, inside or outside the media
root, also when a folder above it is a dangling link (lstat finds no entry then either), makes the
sweep delete nothing: ``hold_error`` "legal hold file not found ...", ``errors`` + 1 and an error log
line on every sweep until the file exists (a typo in the path or a share that is not mounted must
not delete held media; an existing media root without the file needs one created once). Only a
sweeper built without a hold path (library use; the product always passes one) has no holds. An
entry that exists but cannot be read (a dangling link, a link loop, a folder that cannot be
searched, not a regular file, larger than 16 MiB) makes the file invalid. A path ending in '/'
holds everything below it, and so does a path naming a folder. Paths are relative to the media
root; they are normalised (surrounding blanks, ``./``, repeated or back slashes); '..' makes the
file invalid. An absolute path is accepted when
it names a path below the media root in any spelling (the root as configured, or any path whose
real path is below the root's real path, e.g. through a linked install); otherwise ``/cam01/...``
is read relative to the media root when ``cam01`` exists there, and any other absolute path makes
the file invalid ('names nothing below the media root'), so the sweep deletes nothing until the
hold file is corrected; this includes a stale ``/cam07/...`` whose channel folder is gone. An
event id holds the files whose index entry names it or whose file name contains it (the event
layer names files ``<event_id>_snapshot.jpg`` / ``_clip.mp4`` and ``<event_id>_<n>_snapshot.jpg`` /
``_clip.mp4``), without regard to case; a UUID may
be written in any spelling (upper case, ``{...}``, ``urn:uuid:``, without hyphens). Holds cover
orphaned temporary files too. Hold entries that match no product media file and name nothing that
exists below the media root are counted in ``holds_unmatched`` and logged as a warning (a typo
holds nothing; a hold on an operator's own file is not counted: the sweep never deletes it anyway).
The report also says whether the hold file was there (``hold_file_present``: True when a directory
entry exists at the hold path, False when none does, None when the sweep did not look or could not
tell) and how many entries a valid hold file has (``holds_loaded``: distinct non-blank entries,
event ids and paths together). Event ids hold the numbered media of re-notification alarms
(``<event_id>_<n>_snapshot.jpg`` / ``_clip.mp4``, decision P2D-03) like the first alarm's.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
import stat
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..common import safe_files
from ..common.masking import mask_text, safe_exc
from .storage import (COMPACT_TMP_NAME, INDEX_NAME, LOCK_NAME, MediaIndex, ends_torn, is_media_name,
                      is_product_folder, is_product_path, is_temp_name, open_read, temp_target)

log = logging.getLogger(__name__)

_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)
DAY_NS = 86_400 * 1_000_000_000


def iso_utc(ns: int | None) -> str | None:
    if ns is None:
        return None
    sec, rem = divmod(int(ns), 1_000_000_000)
    t = _EPOCH + _dt.timedelta(seconds=sec)
    return f"{t:%Y-%m-%dT%H:%M:%S}.{rem // 1_000_000:03d}Z"


_HOLD_KEYS = frozenset({"event_ids", "paths"})
_HOLD_NOTE_KEYS = frozenset({"comment", "note"})
HOLD_FILE_MAX_BYTES = 16 * 1024 * 1024  # a hold file is a short list; a larger file is a wrong path


def _inside(path: str, root: str) -> bool:
    """``path`` is ``root`` or below it (both real paths)."""
    return path == root or path.startswith(root.rstrip("/") + "/")


def _hold_path(text: str, roots: tuple[str, ...], real_root: str | None) -> str | None:
    """A hold path in the form the sweeper compares (``a/b/c``, ``a/b/`` for a folder, ``""`` for
    the whole media root: '.', '/' or the root itself), None for a blank entry. ValueError for '..'
    and for an absolute path that names nothing below the media root (a hold that cannot mean
    anything below it). Without ``real_root`` (no media root known) '/a/b' reads as 'a/b'."""
    s = text.strip().replace("\\", "/")
    if not s:
        return None
    if s.startswith("/") and real_root is not None:
        s = _below_root(s, roots, real_root)
    folder = s.endswith("/") or s.endswith("/.")
    parts = [x for x in s.split("/") if x not in ("", ".")]
    if ".." in parts:
        raise ValueError("legal hold paths must not contain '..'")
    return "/".join(parts) + ("/" if folder and parts else "")


def _below_root(s: str, roots: tuple[str, ...], real_root: str) -> str:
    """An absolute hold path as a path relative to the media root (folder marks kept)."""
    for root in roots:  # the root as configured or resolved
        if s == root or s.startswith(root + "/"):
            return s[len(root):]
    parts = [x for x in s.split("/") if x not in ("", ".")]
    if not parts or ".." in parts:
        return s  # '/' (the whole root), or the '..' error of the caller
    real = os.path.realpath(s)  # another spelling of a path below the root: a linked install, an alias
    if _inside(real, real_root):
        folder = s.endswith("/") or s.endswith("/.")
        return real[len(real_root.rstrip("/")):] + ("/" if folder else "")
    if os.path.lexists(os.path.join(real_root, parts[0])):
        return s  # '/cam01/...': relative to the media root
    raise ValueError("legal hold path names nothing below the media root: an absolute path outside the "
                     "media root, or '/<folder>/...' whose first folder does not exist there; nothing is "
                     "deleted until the hold file is corrected")


class HoldFileError(ValueError):
    """A hold file the sweep cannot use, with what lstat said about its directory entry:
    ``present`` False (no entry) or None (lstat failed otherwise, e.g. a folder that cannot be
    searched). Every other ValueError of ``LegalHold.load`` comes after a successful lstat."""

    def __init__(self, message: str, present: bool | None) -> None:
        super().__init__(message)
        self.present = present


def _event_id_forms(text: str) -> tuple[str, ...]:
    """The lower-case forms a hold's event id is matched in (UUID text is case-insensitive, RFC
    9562): the entry itself and, for a UUID in any spelling, its text as the events layer writes it.
    The last form is the entry's key."""
    e = text.strip().lower()
    if not e:
        return ()
    try:
        canonical = str(uuid.UUID(e))  # '{...}', 'urn:uuid:...', without hyphens
    except ValueError:
        return (e,)
    return tuple(dict.fromkeys((e, canonical)))


class LegalHold:
    def __init__(self, event_ids: set[str] | None = None, paths: set[str] | None = None,
                 root: Path | str | None = None) -> None:
        roots: tuple[str, ...] = ()
        real_root: str | None = None
        if root is not None:
            r = Path(root)
            roots = tuple(dict.fromkeys(str(x).rstrip("/") for x in (r, r.resolve())
                                        if x.is_absolute() and str(x).rstrip("/")))
            real_root = os.path.realpath(r)
        # Each id or path is kept with the entries (their stripped text) it comes from, so that an
        # entry of the plain list form, which is both, counts as matched when either form matched.
        self._ids: dict[str, tuple[str, ...]] = {}  # key (last form) -> lower-case forms
        self._id_entries: dict[str, set[str]] = {}
        for e in event_ids or ():
            forms = _event_id_forms(e) if isinstance(e, str) else ()
            if forms:
                self._ids.setdefault(forms[-1], forms)
                self._id_entries.setdefault(forms[-1], set()).add(e.strip())
        self.event_ids = {f for forms in self._ids.values() for f in forms}
        self._path_entries: dict[str, set[str]] = {}
        self.hold_all = False
        for text in paths or ():
            norm = _hold_path(text, roots, real_root)
            if norm == "":
                self.hold_all = True  # '.', '/' or the media root itself: keep everything
            elif norm is not None:
                self._path_entries.setdefault(norm, set()).add(text.strip())
        self.paths = set(self._path_entries)
        self._real_root = real_root
        self.entries: set[str] = set().union(*self._id_entries.values(), *self._path_entries.values())
        self.matched: set[str] = set()  # entries that covered a file passed to holds()
        # Distinct non-blank entries of the file, event ids and paths together ('.' and '/' too).
        self.loaded = len({t.strip() for t in (*(event_ids or ()), *(paths or ()))
                           if isinstance(t, str) and t.strip()})

    @staticmethod
    def load(path: Path | None, root: Path | str | None = None) -> "LegalHold":
        """Read the hold file. No path means no holds (library use; the product always passes one).
        ValueError, so that the sweep deletes nothing: ``HoldFileError`` (present False) when the
        path has no directory entry (decision P2D-11; also when a folder above it is a dangling
        link, which lstat cannot tell from an absent entry), ``HoldFileError`` (present None) when
        lstat fails otherwise, and a plain ValueError when the entry exists but cannot be read (a
        dangling link, a link loop, a folder that cannot be searched, not a regular file, more than
        HOLD_FILE_MAX_BYTES) or is not valid. ``root``: the media root, for absolute paths."""
        if path is None:
            return LegalHold()
        try:
            os.lstat(path)
        except FileNotFoundError:
            raise HoldFileError("legal hold file not found: nothing is deleted until it exists (for no holds "
                                "create it with {\"event_ids\": [], \"paths\": []}, or correct "
                                "media.legal_hold_file)", present=False) from None
        except OSError as exc:  # EACCES, ENOTDIR, ...: present or not, it cannot be read
            raise HoldFileError(f"legal hold file unreadable: {type(exc).__name__}", present=None) from None
        try:
            fh = open_read(path, os.O_NONBLOCK)  # a FIFO must not block the sweep; regular files read as usual
        except OSError as exc:  # a dangling link (ENOENT), a link loop (ELOOP), EACCES, a folder
            raise ValueError(f"legal hold file unreadable: {type(exc).__name__}") from None
        with fh:
            if not stat.S_ISREG(os.fstat(fh.fileno()).st_mode):  # a FIFO, a device (/dev/zero): never read
                raise ValueError("legal hold file unreadable: not a regular file")
            try:
                raw = fh.read(HOLD_FILE_MAX_BYTES + 1)  # bounded: a wrong path may name a recording
            except OSError as exc:
                raise ValueError(f"legal hold file unreadable: {type(exc).__name__}") from None
            if len(raw) > HOLD_FILE_MAX_BYTES:
                raise ValueError(f"legal hold file unreadable: larger than {HOLD_FILE_MAX_BYTES} bytes")
            try:
                data = json.loads(raw.decode("utf-8-sig"))  # a BOM from a Windows editor is fine
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"legal hold file unreadable: {type(exc).__name__}") from None
        if isinstance(data, list):
            if not all(isinstance(x, str) for x in data):
                raise ValueError("legal hold list must contain strings")
            return LegalHold(set(data), set(data), root)
        if isinstance(data, dict):
            unknown = sorted(str(k) for k in data if k not in _HOLD_KEYS | _HOLD_NOTE_KEYS)
            if unknown:
                raise ValueError(f"legal hold file has unknown key(s) {unknown}; "
                                 "expected 'event_ids' and 'paths'")
            ids, paths = data.get("event_ids", []), data.get("paths", [])
            if not (isinstance(ids, list) and isinstance(paths, list)
                    and all(isinstance(x, str) for x in ids) and all(isinstance(x, str) for x in paths)):
                raise ValueError("legal hold 'event_ids' and 'paths' must be lists of strings")
            return LegalHold(set(ids), set(paths), root)
        raise ValueError("legal hold file must be a JSON object or list")

    def holds(self, rel_path: str, event_id: str | None) -> bool:
        """True when a hold covers the file; every entry that covers it is noted (``unmatched``)."""
        if self.hold_all:
            return True
        eid = event_id.strip().lower() if isinstance(event_id, str) else None
        name = rel_path.rsplit("/", 1)[-1].lower()
        hit = False
        for key, forms in self._ids.items():
            if any(f == eid or f in name for f in forms):
                self.matched |= self._id_entries[key]
                hit = True
        for p, entries in self._path_entries.items():
            if rel_path.startswith(p) if p.endswith("/") else (rel_path == p or rel_path.startswith(p + "/")):
                self.matched |= entries
                hit = True
        return hit

    def unmatched(self) -> int:
        """Number of hold entries that covered no file passed to ``holds`` and, as paths, name
        nothing that exists below the media root (0 when holding all). A path entry naming an
        operator's own file or an empty folder is not a typo: it is not counted."""
        if self.hold_all:
            return 0
        named: set[str] = set()
        if self._real_root is not None:
            for p, entries in self._path_entries.items():
                if os.path.lexists(os.path.join(self._real_root, p.rstrip("/"))):
                    named |= entries
        return len(self.entries - self.matched - named)


@dataclass(slots=True)
class SweepReport:
    scanned: int = 0
    expired: int = 0
    deleted: int = 0
    held: int = 0
    orphans_deleted: int = 0
    orphans_held: int = 0
    ignored: int = 0
    errors: int = 0
    bytes_freed: int = 0
    holds_unmatched: int = 0  # legal hold entries that match no product media file (a typo?)
    hold_file_present: bool | None = None  # an entry at the hold path (None: not looked or unknown)
    holds_loaded: int = 0  # distinct non-blank entries of a valid hold file
    hold_error: str | None = None
    index_error: str | None = None
    log_error: str | None = None
    deleted_paths: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("deleted_paths")
        return d


class RetentionSweeper:
    def __init__(self, root: Path | str, *, retention_days: float = 30.0, legal_hold_file: Path | str | None = None,
                 destruction_log: Path | str | None = None, actor: str = "housekeeper",
                 policy: str | None = None, orphan_tmp_age_s: float = 3600.0) -> None:
        self.root = Path(root)
        self.retention_days = float(retention_days)
        self.legal_hold_file = Path(legal_hold_file) if legal_hold_file else None
        self.destruction_log = Path(destruction_log) if destruction_log else self.root / "destruction_log.jsonl"
        self.actor = actor
        days = self.retention_days
        self.policy = policy or (f"retention {int(days)}d" if days.is_integer() else f"retention {days:g}d")
        self.orphan_tmp_age_ns = int(orphan_tmp_age_s * 1e9)
        self.index = MediaIndex(self.root)

    def sweep(self, now_ns: int | None = None) -> SweepReport:
        now = time.time_ns() if now_ns is None else int(now_ns)
        report = SweepReport()
        if not self.root.is_dir():
            return report
        try:
            hold = LegalHold.load(self.legal_hold_file, self.root)
        except ValueError as exc:
            report.hold_file_present = getattr(exc, "present", True)  # lstat found the entry otherwise
            report.hold_error = str(exc)
            report.errors += 1
            log.error("retention sweep skipped, nothing deleted: %s", exc)
            return report
        report.hold_file_present = None if self.legal_hold_file is None else True
        report.holds_loaded = hold.loaded
        try:
            entries = self.index.load()
        except OSError as exc:  # without creation times and hashes nothing is deleted (fail safe)
            report.index_error = mask_text(safe_exc(exc))
            report.errors += 1
            log.error("retention sweep skipped, nothing deleted: media index unreadable: %s", report.index_error)
            return report
        cutoff = now - int(self.retention_days * DAY_NS)
        protected = {p.resolve() for p in (self.legal_hold_file, self.destruction_log) if p is not None}
        real_root = os.path.realpath(self.root)
        records = _RecordLog(self.destruction_log, report,
                             nofollow=_inside(os.path.realpath(self.destruction_log.parent), real_root))
        touched_dirs: set[Path] = set()

        def unreadable(exc: OSError) -> None:  # os.walk: a folder that cannot be listed is not swept
            if not self._may_hold_product_media(exc.filename, entries):
                log.debug("retention: skipped a folder that cannot be read and holds no product media: %s",
                          _printable(mask_text(safe_exc(exc))))
                return  # e.g. lost+found (root-owned, 0700) at the mount point of a media disk
            report.errors += 1
            log.error("retention: a folder below the media root cannot be read, nothing in it is swept: %s",
                      _printable(mask_text(safe_exc(exc))))

        try:
            for dirpath, dirnames, filenames in os.walk(self.root, onerror=unreadable):
                dirnames.sort()
                for d in [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]:
                    dirnames.remove(d)  # never followed (os.walk would skip it silently)
                    shown = _printable(mask_text((Path(dirpath) / d).relative_to(self.root).as_posix()))
                    if self._leads_to_records(Path(dirpath) / d):
                        log.debug("retention: %s is a link to the folder of the legal hold file or the "
                                  "destruction log; not swept", shown)
                        continue
                    report.errors += 1
                    log.error("retention: %s below the media root is a symbolic link to a folder; nothing "
                              "behind it is swept (media must stay in plain folders below the media root)", shown)
                for name in sorted(filenames):
                    full = Path(dirpath) / name
                    if name in (INDEX_NAME, LOCK_NAME, COMPACT_TMP_NAME) or full.resolve() in protected:
                        continue
                    rel = full.relative_to(self.root).as_posix()
                    try:
                        st = full.lstat()
                    except OSError:
                        continue
                    if not stat.S_ISREG(st.st_mode):  # symlinks, devices, sockets: never followed or deleted
                        report.ignored += 1
                        continue
                    if is_temp_name(name):
                        target = temp_target(name)
                        target_rel = None if target is None else rel[:len(rel) - len(name)] + target
                        if target_rel is None or not (target_rel in entries or is_product_path(target_rel)):
                            report.ignored += 1  # not a temporary file of product media
                            continue
                        held = hold.holds(rel, None)  # a partial file of held media is kept too
                        if st.st_mtime_ns < now - self.orphan_tmp_age_ns:
                            if held:
                                report.orphans_held += 1
                            elif self._delete(full, report):
                                report.orphans_deleted += 1
                                records.write(self._record(rel, None, st, None, now, "orphaned temporary file"))
                                touched_dirs.add(full.parent)
                        continue
                    if not is_media_name(name) or not (rel in entries or is_product_path(rel)):
                        report.ignored += 1  # not written by Q-SENTRY (an export, an input clip, notes)
                        continue
                    report.scanned += 1
                    entry = entries.get(rel) or {}
                    held = hold.holds(rel, entry.get("event_id"))
                    created = entry.get("created_ns")
                    if not isinstance(created, int) or isinstance(created, bool):
                        created = st.st_mtime_ns
                    created_ns = int(created)
                    if created_ns >= cutoff:
                        continue
                    report.expired += 1
                    if held:
                        report.held += 1
                        continue
                    if self._delete(full, report):
                        report.deleted += 1
                        report.bytes_freed += st.st_size
                        report.deleted_paths.append(rel)
                        records.write(self._record(rel, entry, st, created_ns, now, "retention period expired"))
                        touched_dirs.add(full.parent)
        finally:
            records.close()  # fsync what was written, also when the sweep is interrupted
        report.holds_unmatched = hold.unmatched()
        if report.holds_unmatched:
            log.warning("legal hold: %d of %d entries match no media file and name nothing below the media "
                        "root; check the hold file for typos", report.holds_unmatched, len(hold.entries))
        try:
            self.index.compact(report.deleted_paths)
        except OSError as exc:
            report.errors += 1
            log.error("media index compaction failed: %s", safe_exc(exc))
        self._remove_empty_dirs(touched_dirs)
        if report.deleted or report.orphans_deleted:
            log.info("retention sweep: %d deleted, %d held, %d orphaned temporary files, %.1f MB freed",
                     report.deleted, report.held, report.orphans_deleted, report.bytes_freed / 1e6)
        return report

    def _may_hold_product_media(self, folder: str | bytes | None, entries: dict[str, dict]) -> bool:
        """A folder (as os.walk names it) in which the sweep could find product media: the root, a
        channel or day folder of the layout, or a folder with index entries below it. True when
        the name cannot be placed (to report rather than to hide)."""
        if not isinstance(folder, str):
            return True
        try:
            rel = Path(folder).relative_to(self.root).as_posix()
        except ValueError:
            return True
        if rel == "." or is_product_folder(rel):
            return True
        prefix = rel + "/"
        return any(p.startswith(prefix) for p in entries)

    def _leads_to_records(self, link: Path) -> bool:
        """The folder link is (or is above) the folder of the legal hold file or the destruction
        log, e.g. ``legal`` linked to a legal share: no media behind it, so no error."""
        real = os.path.realpath(link)
        for f in (self.legal_hold_file, self.destruction_log):
            if f is None:
                continue
            if link.absolute() in f.absolute().parents or os.path.realpath(f.parent) == real:
                return True
        return False

    def _delete(self, path: Path, report: SweepReport) -> bool:
        try:
            os.unlink(path)
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            report.errors += 1
            log.error("retention: cannot delete a media file: %s", _printable(mask_text(safe_exc(exc))))
            return False

    def _record(self, rel: str, entry: dict | None, st: os.stat_result, created_ns: int | None, now: int,
                reason: str) -> dict:
        entry = entry or {}
        try:
            created_at = iso_utc(created_ns)
        except (OverflowError, ValueError):  # a damaged index value must not lose the record
            created_at = None
        return {
            "path": rel, "sha256": entry.get("sha256") or None, "kind": entry.get("kind"),
            "event_id": entry.get("event_id"), "size_bytes": int(st.st_size), "created_at": created_at,
            "deleted_at": iso_utc(now), "policy": self.policy, "actor": self.actor, "reason": reason,
        }

    def _remove_empty_dirs(self, dirs: set[Path]) -> None:
        """Remove the folders this sweep emptied, from each upwards while empty, below the media
        root only. A folder the kernel passes through to reach the root as written is kept: without
        it the root no longer resolves and every later sweep finds no root (and a media write cannot
        make the folder again when a link on the way exists). ``_walk_the_way`` walks the root as
        written through folder descriptors and gives the identities (device, inode) of the folders
        it reached, also inside link targets and through a bind mount, and their paths without
        links (a ``_Way``: a tree of components, memory linear in the walk; only ``in`` is used
        here). A folder is kept when its identity is one of them, whatever path names it:
        ``<d>/m/cam01`` for the root ``<d>/m/cam01/..``, for the root ``<d>/srv/current`` with the
        link ``current -> <d>/m/cam01/..``, or for the root ``<d>/alias/cam01/../../m`` with
        ``<d>/alias`` a bind mount of ``<d>/m``; or when its resolved path is one of those paths: the
        walk's final comparison checks only the root's own folder, so a folder on the way that
        another process replaced after the walk passed it (an emptied day folder of the root
        ``<d>/m/cam01/20261001/../..``) is kept by its path. One replaced so and reached only through
        an alias (a bind mount) is not kept (a residual race). Of the same class (documented, not
        prevented): another process that changes the root's route once the walk has read a link on
        it (after the walk, or during it, before its final comparison) can make this step remove a
        folder the new route needs, and the root then no longer resolves (the root
        ``<d>/srv/current`` with ``current -> <d>/data/m`` switched to
        ``<d>/data/m/cam01/20261001/../..`` after the walk read it: the emptied day folder is
        removed). A folder whose identity the walk reached is kept even when the root does not need
        it (the source of a bind mount on the way: it stays, empty, which is harmless). When the
        walk cannot reach the root's own folder (a folder on the way missing, unreadable or not a
        folder, a transient error such as EIO, a loop or more than ``_MAX_LINKS`` links), no folder
        is removed in this sweep and one INFO line says so: the emptied folders stay (later sweeps
        do not revisit them); the deleted files and the report are as they are. Nothing to remove:
        this step does no path work (no walk, no resolve)."""
        if not dirs:
            return
        way, complete = _walk_the_way(self.root)
        if not complete:
            log.info("retention: the way to the media root %s could not be walked to the root's own folder; "
                     "no folder emptied by this sweep is removed (they stay)", _printable(mask_text(str(self.root))))
            return
        root = self.root.resolve()
        for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
            cur = d.resolve()
            while cur != root and root in cur.parents:
                if str(cur) in way:
                    break  # the walk passed through this path to reach the root
                try:
                    st = os.lstat(cur)
                    if (st.st_dev, st.st_ino) in way:
                        break  # the kernel passes through this folder to reach the root
                    cur.rmdir()
                except OSError:
                    break
                cur = cur.parent


_MAX_LINKS = 40  # links one path lookup follows; the kernel fails the next with ELOOP (MAXSYMLINKS)
_WAY_FLAGS = os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC  # a folder's descriptor without read permission


def _identity(fd: int) -> tuple[int, int]:
    st = os.fstat(fd)
    return st.st_dev, st.st_ino


class _Way:
    """The folders a walk to the media root reached (``_walk_the_way``): their identities
    (``st_dev``, ``st_ino``) and their link-free paths, the paths as a tree of components, so that
    memory stays linear in the walk however deep the route (no full path text is built or kept).
    Node 0 is '/', its own parent; there is one node per distinct parent node and name. A folder
    reached is marked: its node and its identity.

    ``identity in way`` for a (st_dev, st_ino) tuple; ``text in way`` for an absolute link-free path
    (as ``str(Path.resolve())`` gives it: '/' or '/a/b', without '.', '..', '//' or a final '/';
    any other text is not in it), looked up from node 0 one component at a time (work linear in the
    text's components): True when the node reached is marked. ``paths()`` lists the marked paths,
    built on demand (tests, diagnostics)."""

    __slots__ = ("identities", "_parents", "_names", "_children", "_marked")

    def __init__(self) -> None:
        self.identities: set[tuple[int, int]] = set()
        self._parents: list[int] = [0]  # node -> its parent node
        self._names: list[str] = [""]  # node -> its last component
        self._children: dict[tuple[int, str], int] = {}  # (parent node, name) -> node
        self._marked = bytearray(1)  # node -> 1 when the walk reached that folder

    def child(self, node: int, name: str) -> int:
        """The node of ``name`` below ``node`` (made when missing)."""
        key = (node, name)
        found = self._children.get(key)
        if found is None:
            found = len(self._parents)
            self._parents.append(node)
            self._names.append(name)
            self._marked.append(0)
            self._children[key] = found
        return found

    def parent(self, node: int) -> int:
        return self._parents[node]

    def mark(self, node: int, identity: tuple[int, int]) -> None:
        """The walk reached the folder of ``node``, whose identity is ``identity``."""
        self._marked[node] = 1
        self.identities.add(identity)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, tuple):
            return item in self.identities
        if not isinstance(item, str) or not item.startswith("/"):
            return False
        node = 0
        if item != "/":
            for name in item[1:].split("/"):
                if name in ("", ".", ".."):
                    return False  # not as Path.resolve() spells a path: never recorded so
                node = self._children.get((node, name))
                if node is None:
                    return False
        return bool(self._marked[node])

    def paths(self) -> set[str]:
        """The link-free paths of the marked folders (each built here, on demand)."""
        texts = ["/"]
        for node in range(1, len(self._parents)):  # a parent is always made before its children
            up, name = texts[self._parents[node]], self._names[node]
            texts.append(f"/{name}" if up == "/" else f"{up}/{name}")
        return {texts[node] for node in range(len(texts)) if self._marked[node]}


def _walk_the_way(path: Path | str) -> tuple[_Way, bool]:
    """(way, complete): ``way`` (a ``_Way``) holds, for each folder the kernel passes through to reach
    ``path`` as written, its identity (``st_dev``, ``st_ino``) and its path without links (a node of
    its tree of components); ``complete`` says whether the walk reached ``path``'s own folder. The
    walk starts at a descriptor (``O_PATH``) of '/' for an absolute path, of the current folder for a
    relative one, and makes every step relative to the descriptor of the folder reached so far, one
    component per system call: ``os.lstat(name, dir_fd=)``, ``os.readlink(name, dir_fd=)`` for a
    link, ``os.open(name, O_PATH | O_DIRECTORY | O_NOFOLLOW, dir_fd=)`` for a folder, and
    ``os.open('..', dir_fd=)`` for '..', which the kernel resolves (across a mount, at a chroot's
    root); '' and '.' are skipped. A link's target is walked next, an absolute one from a new
    descriptor of '/', a relative one from the link's folder, at most ``_MAX_LINKS`` links (the
    kernel's limit; one more makes the walk incomplete). Every folder reached is marked: the start,
    each component, each folder '..' leads to, and '/' after an absolute link target; its identity
    by ``os.fstat`` of its descriptor, its path as ``os.path.realpath`` builds it, as a node: node 0
    ('/') for an absolute path, the node of ``os.getcwd()``'s components for a relative one; a
    component goes to the child node of its name, '..' to the parent node ('/' stays '/'), an
    absolute link target back to node 0, a relative one on from the link's folder. The walk is
    complete only when every component was walked without an error and the folder reached is the
    one ``os.stat(path)`` names. Never raises on a file-system error: any OSError or ValueError (no
    current folder, a missing or unreadable folder, a file on the way, a transient error, a NUL in
    the path) makes it incomplete, with what was recorded so far. System calls are constant per
    component and link (none gets the accumulated path; only the final ``os.stat`` gets ``path`` as
    written; a relative path also calls ``os.getcwd`` once), and so are memory and work: one node,
    one identity and one mark per step (component, '..', link), plus the components of
    ``os.getcwd()``; no path text is built. At most two descriptors are open at a time, and every
    descriptor is closed on every way out: the next one goes straight into ``fd`` (which the
    ``finally`` closes), the old one is closed next, and the step is recorded only then, so an error
    while recording (a MemoryError, which propagates) leaves no descriptor open."""
    way = _Way()
    fd = -1
    try:
        text = os.fspath(path)
        rest = text.split("/")[::-1]  # a stack: the next component last
        node = 0
        if text.startswith("/"):
            fd = os.open("/", _WAY_FLAGS)
        else:
            for name in os.getcwd().split("/"):  # an OSError here: no current folder, incomplete
                if name:
                    node = way.child(node, name)
            fd = os.open(".", _WAY_FLAGS)
        here = _identity(fd)
        way.mark(node, here)
        links = 0
        while rest:
            name = rest.pop()
            if not name or name == ".":
                continue
            if name == "..":
                old = fd
                fd = os.open("..", _WAY_FLAGS, dir_fd=old)
                os.close(old)
                node = way.parent(node)
            elif stat.S_ISLNK(os.lstat(name, dir_fd=fd).st_mode):
                links += 1
                if links > _MAX_LINKS:
                    return way, False
                target = os.readlink(name, dir_fd=fd)
                rest.extend(target.split("/")[::-1])  # walked next, from the link's folder or '/'
                if not target.startswith("/"):
                    continue
                old = fd
                fd = os.open("/", _WAY_FLAGS)
                os.close(old)
                node = 0
            else:  # a folder (anything else fails with ENOTDIR)
                old = fd
                fd = os.open(name, _WAY_FLAGS | os.O_NOFOLLOW, dir_fd=old)
                os.close(old)
                node = way.child(node, name)
            here = _identity(fd)
            way.mark(node, here)
        st = os.stat(text)
        return way, (st.st_dev, st.st_ino) == here
    except (OSError, ValueError):
        return way, False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


class _RecordLog:
    """The destruction log of one sweep: each record is appended as soon as its file is gone
    (opened on the first record; a torn last line left by an earlier short write is ended first);
    ``close`` fsyncs. The log opens by the rule of ``common.safe_files`` (P2D-10): appending, never
    waiting on a FIFO, a regular file only. ``nofollow``: the log lies inside the media root, where
    a link is never a target and the log must be a file of this user with one name; outside it the
    operator chose the path (``safe_files`` ``operator_path``: a link is followed, another owner and
    more names are accepted). When the log cannot be written or is refused, this and every later
    record of the sweep go to the error log instead."""

    def __init__(self, path: Path, report: SweepReport, nofollow: bool = False) -> None:
        self.path = path
        self.report = report
        self._fd: int | None = None
        self._broken = False
        self._operator_path = not nofollow

    def _open(self) -> tuple[int, bool]:
        """(descriptor, the log ends in a torn line). Read access is needed only for the tail
        check: a log the housekeeper may write but not read (a hardened 0200 audit file, or 0620
        root:qsentry outside the media root) is appended to without it, as before the check existed."""
        try:
            fd = safe_files.open_output(self.path, append=True, operator_path=self._operator_path)
        except PermissionError:  # EACCES of the open (a refusal is not a PermissionError)
            return safe_files.open_output(self.path, append=True, write_only=True,
                                          operator_path=self._operator_path), False
        try:
            return fd, ends_torn(fd)  # an earlier short write left part of a record
        except BaseException:
            os.close(fd)
            raise

    def write(self, record: dict) -> None:
        try:
            line = json.dumps(record, separators=(",", ":"), ensure_ascii=False)
            data = (line + "\n").encode()
        except UnicodeEncodeError:  # a name that is not valid UTF-8 (surrogate escapes from os.walk)
            line = json.dumps(record, separators=(",", ":"))  # \udcXX: json.loads + os.fsencode give it back
            data = (line + "\n").encode()
        if not self._broken:
            try:
                if self._fd is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    self._fd, torn = self._open()
                    if torn:
                        data = b"\n" + data
                done = 0
                while done < len(data):
                    done += os.write(self._fd, data[done:])
                return
            except Exception as exc:  # OSError above all: the record must still reach the error log
                self._broken = True
                self.report.errors += 1
                self.report.log_error = mask_text(safe_exc(exc))
                log.error("destruction log not writable (%s); records follow", _printable(self.report.log_error))
        log.error("destruction record: %s", line)

    def close(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            os.fsync(fd)
        except OSError as exc:
            self.report.errors += 1
            self.report.log_error = mask_text(safe_exc(exc))
            log.error("destruction log fsync failed: %s", self.report.log_error)
        finally:
            os.close(fd)


_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")  # C0, DEL and C1 control characters


def _printable(text: str) -> str:
    """Text for a log line, on one line: surrogate escapes of a name that is not valid UTF-8 shown as
    \\udcXX, and control characters (C0, DEL, C1) as Python's ``repr`` escapes them (a newline as
    \\n, an escape as \\x1b); other characters, letters of any script among them, stay. Masked
    text goes in (``mask_text`` first: a secret holding a newline is masked before it is escaped)."""
    text = text.encode("utf-8", "backslashreplace").decode("utf-8")
    return _CONTROL_RE.sub(lambda m: repr(m.group())[1:-1], text)
