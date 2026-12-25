"""A media root whose written path passes through itself (dev batch 1, item B3; review point R4,
2026-12-21, pre-existing), and two spellings from the review of dev batch 1 (S2, S7).

``media.dir: /data/m/../m`` with ``/data`` present and ``/data/m`` absent: the media root is
``/data/m``. ``_make_root`` walks the written path up with ``Path.parent`` (which keeps '..'), so it
made ``/data/m`` as an 'ancestor' (default mode, 0755 under umask 022), and its ``mkdir`` of
``/data/m/../m`` then found that folder existing: the branch that creates ``legal_hold.json`` never
ran. The new root had no hold file (every later sweep reported ``hold_error``, nothing deleted) and
not the root's mode 0750. Now a missing component is made as the root when it is the root as
written or its real path is the root's real path (since the second round below, both real paths are
taken at that component). Tests marked RED failed on the tree before lane B's fix; the others pin
spellings that worked before and must keep working (a '..' to a sibling, a root that exists, a '..'
after a linked folder is pinned in ``test_media_p2fix_store_spelling``).

The fix round after the review (tests marked RED (fix round) failed on the integrated tree
of dev batch 1):

* S2: lane B compared the real path of each missing component, taken when it was made, with the
  root's real path taken before. A link above the root switched in between (a deployment moving
  ``current``) made the root as written an 'ancestor': 0755 and no hold file, so every later sweep
  reported ``hold_error``. The root as written is always the root.
* S7: lane B created the hold file in the root before the rest of the written way was made, so
  ``/data/m/legal_hold.json/..`` (the root is ``/data/m``; the way needs a folder of that name)
  failed with ENOTDIR on every write. The hold file is now created after every missing component
  exists; this root gets none (a folder has the name), as before dev batch 1, and a configured
  ``media.legal_hold_file`` elsewhere is what retention reads.

The second round, after the review of the fix round (tests marked RED (second round) failed
on the tree of the fix round):

* T1: the hold file was opened through the root's path after the loop, so a link above the root
  switched right after the root's ``mkdir`` put the empty hold file into another, existing root (one
  without a hold file on purpose, where retention must stop), and a link that took the new root's
  name right after its ``mkdir`` was followed. Now the root is made in its parent folder opened as it
  is at that moment (``mkdir`` with ``dir_fd``), opened from there with O_NOFOLLOW, and the hold file
  is made in that descriptor: only in the folder this call made (outside the gap of design 16장,
  limit 12: the new root replaced by another real folder between its ``mkdir`` and its open). A new
  root that cannot be opened so gets no hold file and a warning (fail safe).
* S2 remainder: in a spelling through the root itself (``<current>/m/../m``) the fix round compared
  the first component's real path with the root's real path taken once before the loop; a link
  switched in between made the actual root an 'ancestor' (0755, no hold file). Both real paths are
  taken at the component now.
* T5: retention removed empty channel folders up to the root, also one that the root's written path
  needs (``<d>/m/cam01/..`` once cam01's last expired file was gone); the root then no longer resolved
  and every later sweep returned an empty report. Such a folder is kept now.
* Pins: a link switched right before the root's ``mkdir`` (the second review of the fix round, N4)
  and a failed later ``mkdir`` of a spelling through the root (no hold file, as documented).

The third round, after the review of the second round: the pin of the link switched right
before the root's ``mkdir`` accepted either target for the first root. It now pins the documented
behaviour: the root and its hold file are made in the old target (its parent folder was opened
before the switch), the first write then fails with FileNotFoundError while it makes the folders
below the root by path (the root as written names the new target, where no root exists), and the
next write makes the root, with its hold file, in the new target. A ``mkdir`` of the root by path
(the fix round's) makes the first root in the new target and fails it. The test of a link put at the
new root's name also checks that the warning of the failed reopen names the root as written (RED:
the second round named the bare name).
"""

from __future__ import annotations

import errno
import logging
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.common.masking import mask_text
from qsentry.media import storage
from qsentry.media.retention import DAY_NS, RetentionSweeper
from qsentry.media.storage import MediaIndex, MediaStore

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-00000000b003"
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'
LOG = "qsentry.media.retention"


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.data = self.base / "data"
        self.data.mkdir()
        self._umask = os.umask(0o022)

    def tearDown(self):
        os.umask(self._umask)
        self._tmp.cleanup()

    def spelled(self, text: str) -> Path:
        return Path(str(self.data) + "/" + text)  # kept as written: pathlib keeps '..'

    def assert_product_root(self, real_root: Path):
        hold = real_root / "legal_hold.json"
        self.assertTrue(hold.is_file(), "the product made the media root without its hold file")
        self.assertEqual(hold.read_bytes(), EMPTY_HOLD)
        self.assertEqual(mode(hold), 0o640)
        self.assertEqual(oct(mode(real_root)), oct(0o750), "the media root got the mode of an ancestor")
        self.assertFalse([n for n in os.listdir(real_root.parent) if n.endswith(".tmp")])

    def sweep(self, root: Path):
        return RetentionSweeper(root, legal_hold_file=root / "legal_hold.json").sweep(NOW)


class RootThroughItselfTests(Base):
    def test_media_store(self):  # RED: no hold file, mode 0755
        root = self.spelled("m/../m")
        store = MediaStore(root, fsync=True)
        rel = f"cam01/20261201/{EID}_snapshot.jpg"
        store.write_atomic(store.resolve(rel), b"jpeg")
        self.assert_product_root(self.data / "m")
        self.assertEqual((self.data / "m" / rel).read_bytes(), b"jpeg")
        self.assertEqual(sorted(os.listdir(self.data)), ["m"])

    def test_media_index(self):  # RED: no hold file, mode 0755
        root = self.spelled("m/../m")
        MediaIndex(root, fsync=False).append({"path": f"cam01/20261201/{EID}_clip.mp4", "created_ns": 1})
        self.assert_product_root(self.data / "m")
        self.assertIn(f"cam01/20261201/{EID}_clip.mp4", MediaIndex(self.data / "m").load())

    def test_later_sweeps_have_their_hold_file(self):  # RED: hold_error on every sweep, nothing deleted
        root = self.spelled("m/../m")
        store = MediaStore(root, fsync=False)
        store.make_parent(store.resolve(f"cam01/20261001/{EID}_clip.mp4"))
        clip = self.data / "m" / f"cam01/20261001/{EID}_clip.mp4"
        clip.write_bytes(b"old evidence")
        os.utime(clip, ns=(NOW - 40 * DAY_NS,) * 2)
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweep(root)
        self.assertEqual((report.hold_error, report.hold_file_present, report.deleted), (None, True, 1))
        self.assertFalse(clip.exists())

    def test_a_longer_way_through_itself(self):  # RED: no hold file, mode 0755
        root = self.spelled("m/x/../../m")  # makes /data/m, then /data/m/x on the way
        MediaStore(root, fsync=False).make_parent(root / "cam01" / f"{EID}_clip.mp4")
        self.assert_product_root(self.data / "m")
        self.assertEqual(sorted(os.listdir(self.data / "m")), ["cam01", "legal_hold.json", "x"])
        self.assertEqual(mode(self.data / "m" / "x"), 0o755)  # a folder on the written way: default mode


class SpellingsThatWorkedTests(Base):
    def test_dot_dot_to_a_sibling(self):  # pin
        root = self.spelled("a/../b")
        MediaStore(root, fsync=False).write_atomic(root / f"cam01/20261201/{EID}_snapshot.jpg", b"j")
        self.assert_product_root(self.data / "b")
        self.assertEqual(mode(self.data / "a"), 0o755)  # needed on the way, default mode, stays empty
        self.assertEqual(os.listdir(self.data / "a"), [])
        self.assertEqual(sorted(os.listdir(self.data)), ["a", "b"])

    def test_existing_root_spelled_through_itself(self):  # pin: an existing root never gets one
        (self.data / "m").mkdir()
        root = self.spelled("m/../m")
        MediaStore(root, fsync=False).write_atomic(root / f"cam01/20261201/{EID}_snapshot.jpg", b"j")
        MediaIndex(root).append({"path": f"cam01/20261201/{EID}_clip.mp4", "created_ns": 1})
        self.assertFalse(os.path.lexists(self.data / "m" / "legal_hold.json"))
        self.assertEqual(mode(self.data / "m"), 0o755)

    def test_root_ending_in_dot_dot_names_an_existing_folder(self):  # pin: /data existed, gets no hold file
        root = self.spelled("m/..")
        MediaStore(root, fsync=False).make_parent(root / "cam01" / f"{EID}_clip.mp4")
        self.assertFalse(os.path.lexists(self.data / "legal_hold.json"))
        self.assertTrue((self.data / "cam01").is_dir())

    def test_plain_root(self):  # pin
        root = self.data / "media"
        MediaStore(root, fsync=True).write_atomic(root / f"cam01/20261201/{EID}_snapshot.jpg", b"j")
        self.assert_product_root(root)
        self.assertEqual(sorted(os.listdir(self.data)), ["media"])



class SwitchedAncestorTests(Base):
    """S2: a link above a missing root switched after the walk found the root missing. T1 (second
    round): switched right after the root's mkdir, or the new root replaced by a link then. The root
    is made in its parent folder opened as it is at that moment, and its hold file in the folder made,
    opened from there (never through the root's path again)."""

    def disks(self) -> tuple[Path, Path, Path]:
        disk_a, disk_b = self.base / "disk_a", self.base / "disk_b"
        disk_a.mkdir()
        disk_b.mkdir()
        current = self.data / "current"
        current.symlink_to(disk_a)
        return disk_a, disk_b, current

    def switch(self, link: Path, target: Path) -> None:
        new = link.with_name(link.name + ".new")  # a deployment switches the link, in one rename
        new.symlink_to(target)
        os.replace(new, link)

    def test_the_root_as_written_is_the_root_after_a_link_switch(self):  # RED (fix round): 0755, no hold file
        # The switch comes right after the root's real path is taken (the fix round took it once,
        # before making anything) or, as the root as written needs no real path since the second
        # round, right before its parent folder is opened.
        disk_a, disk_b, current = self.disks()
        root = current / "media"  # neither disk_a/media nor disk_b/media exists
        real_realpath, real_open = os.path.realpath, os.open
        switched = []

        def switch_once():
            if not switched:
                switched.append(True)
                self.switch(current, disk_b)

        def realpath(path, *args, **kw):
            result = real_realpath(path, *args, **kw)
            if os.fspath(path) == os.fspath(root):
                switch_once()
            return result

        def open_(path, flags, *args, **kw):
            if os.fspath(path) == os.fspath(current) and flags & os.O_DIRECTORY:
                switch_once()
            return real_open(path, flags, *args, **kw)

        rel = f"cam01/20261201/{EID}_snapshot.jpg"
        with mock.patch.object(os.path, "realpath", realpath), mock.patch.object(os, "open", open_):
            MediaStore(root, fsync=True).write_atomic(root / rel, b"jpeg")
        self.assertEqual(switched, [True])
        self.assert_product_root(disk_b / "media")  # the root as written, where the kernel made it
        self.assertEqual((disk_b / "media" / rel).read_bytes(), b"jpeg")
        self.assertFalse(os.path.lexists(disk_a / "media"))
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweep(root)
        self.assertEqual((report.hold_error, report.hold_file_present), (None, True))

    def test_a_link_switched_right_after_the_roots_mkdir(self):  # RED (second round): T1
        disk_a, disk_b, current = self.disks()
        existing = disk_b / "media"  # an existing root, without a hold file on purpose
        clip = existing / f"cam01/20261001/{EID}_clip.mp4"
        clip.parent.mkdir(parents=True)
        clip.write_bytes(b"old evidence")
        os.utime(clip, ns=(NOW - 40 * DAY_NS,) * 2)
        root = current / "media"
        real_mkdir = os.mkdir
        switched = []

        def mkdir(path, mode=0o777, *a, **kw):
            real_mkdir(path, mode, *a, **kw)
            if not switched and os.path.isdir(disk_a / "media"):
                switched.append(True)
                self.switch(current, disk_b)  # right after the root's mkdir

        created = []
        with mock.patch.object(os, "mkdir", mkdir):
            storage._make_root(root, created, fsync=True)
        self.assertEqual(switched, [True])
        self.assertEqual(created, [root])
        self.assert_product_root(disk_a / "media")  # the folder this call made has the hold file
        self.assertEqual(os.listdir(disk_a / "media"), ["legal_hold.json"])
        self.assertFalse(os.path.lexists(existing / "legal_hold.json"), "the existing root got a hold file")
        with self.assertLogs(LOG, "ERROR"):
            report = self.sweep(root)  # the root as written is the existing root now: nothing deleted
        self.assertTrue(report.hold_error.startswith("legal hold file not found"), report.hold_error)
        self.assertEqual(report.deleted, 0)
        self.assertTrue(clip.is_file())

    def test_a_new_root_replaced_by_a_link_right_after_its_mkdir(self):  # RED (second round): T1
        other = self.base / "other"  # an existing root, without a hold file on purpose
        other.mkdir()
        root = self.data / "media"
        real_mkdir = os.mkdir
        replaced = []

        def mkdir(path, mode=0o777, *a, **kw):
            real_mkdir(path, mode, *a, **kw)
            if not replaced and os.path.isdir(root) and not os.path.islink(root):
                replaced.append(True)
                os.rename(root, self.data / "media.moved")  # the new root is moved aside
                root.symlink_to(other)  # and a link takes its name

        warnings: list[logging.LogRecord] = []
        catch = logging.Handler(logging.WARNING)
        catch.emit = warnings.append
        storage.log.addHandler(catch)
        created = []
        try:
            with mock.patch.object(os, "mkdir", mkdir):
                storage._make_root(root, created, fsync=True)
        finally:
            storage.log.removeHandler(catch)
        self.assertEqual(replaced, [True])
        self.assertEqual(os.listdir(other), [], "a hold file went through the link")
        self.assertEqual(os.listdir(self.data / "media.moved"), [])  # none in the folder made either (fail safe)
        self.assertEqual(created, [root])  # this call made the root: it counts as made
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn(mask_text(str(root / "legal_hold.json")), warnings[0].getMessage())  # masked, as shown
        # the failed reopen (ENOTDIR: O_DIRECTORY | O_NOFOLLOW on a link) names the root as written,
        # not its bare name (third round)
        self.assertIn(f"Not a directory: {mask_text(repr(str(root)))}; no file of this call is left there",
                      warnings[0].getMessage())
        self.assertTrue(root.is_symlink())

    def test_a_spelling_through_the_root_after_a_link_switch(self):  # RED (second round): S2 remainder
        # /srv/current/m/../m: the first missing component names the root. The fix round compared its
        # real path, taken when it was made, with the root's, taken once before: a link switched in
        # between made the actual root an 'ancestor' (0755, no hold file). Both are taken at the
        # component now; the switch comes right after the root's real path is first taken.
        disk_a, disk_b, current = self.disks()
        root = Path(str(current) + "/m/../m")  # neither disk_a/m nor disk_b/m exists
        real_realpath = os.path.realpath
        taken = []

        def realpath(path, *args, **kw):
            result = real_realpath(path, *args, **kw)
            if not taken and os.fspath(path) == os.fspath(root):
                taken.append(result)
                self.switch(current, disk_b)
            return result

        rel = f"cam01/20261201/{EID}_snapshot.jpg"
        with mock.patch.object(os.path, "realpath", realpath):
            MediaStore(root, fsync=True).write_atomic(root / rel, b"jpeg")
        self.assertEqual(taken, [str(disk_a / "m")])
        self.assert_product_root(disk_b / "m")  # the actual root: 0750 with its hold file
        self.assertEqual((disk_b / "m" / rel).read_bytes(), b"jpeg")
        self.assertFalse(os.path.lexists(disk_a / "m"))
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweep(root)
        self.assertEqual((report.hold_error, report.hold_file_present), (None, True))

    def test_a_link_switched_right_before_the_roots_mkdir(self):  # pin (second round; second review's N4)
        # The root's parent folder is opened before the switch, so the root and its hold file are
        # made in the old target. The write then makes the folders below the root by path, through
        # the root as written, which names the new target now: no root there, FileNotFoundError.
        # The next write makes the root, with its hold file, in the new target (design 16장).
        disk_a, disk_b, current = self.disks()
        root = current / "media"
        real_mkdir = os.mkdir
        switched = []

        def mkdir(path, mode=0o777, *a, **kw):
            if not switched and os.path.basename(os.fspath(path)) == "media":
                switched.append(True)
                self.switch(current, disk_b)  # right before the root's mkdir
            return real_mkdir(path, mode, *a, **kw)

        rel = f"cam01/20261201/{EID}_snapshot.jpg"
        with mock.patch.object(os, "mkdir", mkdir), self.assertRaises(FileNotFoundError) as cm:
            MediaStore(root, fsync=True).write_atomic(root / rel, b"jpeg")
        self.assertEqual(switched, [True])
        self.assertEqual(cm.exception.filename, str(root / "cam01"))  # the first folder below the root
        self.assert_product_root(disk_a / "media")  # the old target: 0750 with its hold file
        self.assertEqual(os.listdir(disk_a / "media"), ["legal_hold.json"])
        self.assertFalse(os.path.lexists(disk_b / "media"))
        MediaStore(root, fsync=True).write_atomic(root / rel, b"jpeg")  # the next write
        self.assert_product_root(disk_b / "media")  # the new target: 0750 with its hold file
        self.assertEqual((disk_b / "media" / rel).read_bytes(), b"jpeg")
        self.assertEqual(os.listdir(disk_a / "media"), ["legal_hold.json"])
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweep(root)
        self.assertEqual((report.hold_error, report.hold_file_present), (None, True))


class LaterMkdirFailureTests(Base):
    def test_a_failed_later_mkdir_leaves_the_root_without_a_hold_file(self):  # pin (second round)
        # A spelling through the root itself makes the root before a later component; when that
        # mkdir fails, the error is raised before the hold file is made, and later calls find the
        # root existing (fail safe; design chapter 16, limit 12).
        root = self.spelled("m/x/../../m")  # makes /data/m (the root), then /data/m/x on the way
        real_mkdir = os.mkdir

        def mkdir(path, mode=0o777, *a, **kw):
            if os.fspath(path) == str(self.data / "m" / "x"):
                raise OSError(errno.ENOSPC, "No space left on device")
            return real_mkdir(path, mode, *a, **kw)

        target = root / "cam01" / f"{EID}_clip.mp4"
        with mock.patch.object(os, "mkdir", mkdir), self.assertRaises(OSError) as cm:
            MediaStore(root, fsync=False).make_parent(target)
        self.assertEqual(cm.exception.errno, errno.ENOSPC)
        m = self.data / "m"
        self.assertEqual(mode(m), 0o750)
        self.assertEqual(os.listdir(m), [])
        MediaStore(root, fsync=False).make_parent(target)
        self.assertEqual(sorted(os.listdir(m)), ["cam01", "x"])


class RootWayRetentionTests(Base):
    """T5 (second round): retention never removes a folder the root's written path passes through."""

    def test_the_folder_on_the_roots_written_way_is_kept(self):  # RED (second round): T5
        root = self.spelled("m/cam01/..")  # the root is /data/m; its way needs /data/m/cam01 (a channel folder)
        store = MediaStore(root, fsync=False)
        rel = f"cam01/20261001/{EID}_clip.mp4"
        store.make_parent(store.resolve(rel))
        m = self.data / "m"
        self.assert_product_root(m)
        clip = m / rel
        clip.write_bytes(b"old evidence")
        os.utime(clip, ns=(NOW - 40 * DAY_NS,) * 2)
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweep(root)  # deletes the last expired file of cam01
        self.assertEqual((report.hold_error, report.deleted), (None, 1))
        self.assertFalse(clip.parent.exists())  # its empty day folder goes, as before
        self.assertTrue((m / "cam01").is_dir(), "retention removed the folder the root's written path needs")
        other = m / f"cam02/20261001/{EID}_snapshot.jpg"  # put there without a write through the root
        other.parent.mkdir(parents=True)
        other.write_bytes(b"old")
        os.utime(other, ns=(NOW - 40 * DAY_NS,) * 2)
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweep(root)  # the next sweep still finds the root
        self.assertEqual((report.hold_error, report.hold_file_present, report.deleted), (None, True, 1))
        self.assertFalse(other.exists())


class HoldNameOnTheWayTests(Base):
    """S7: a written way that needs a folder named like the hold file."""

    def test_a_root_spelled_through_a_folder_named_like_the_hold_file(self):  # RED (fix round): ENOTDIR
        root = self.spelled("m/legal_hold.json/..")  # the media root is /data/m
        policy = self.base / "policy" / "holds.json"  # media.legal_hold_file, configured elsewhere
        policy.parent.mkdir()
        policy.write_bytes(EMPTY_HOLD)
        store = MediaStore(root, fsync=True)
        rel = f"cam01/20261201/{EID}_snapshot.jpg"
        store.write_atomic(store.resolve(rel), b"jpeg")  # no ENOTDIR
        MediaIndex(root, fsync=False).append({"path": rel, "created_ns": NOW})
        m = self.data / "m"
        self.assertEqual((m / rel).read_bytes(), b"jpeg")
        self.assertTrue((m / "legal_hold.json").is_dir())  # the folder the way needs, as before dev batch 1
        self.assertEqual(os.listdir(m / "legal_hold.json"), [])
        self.assertEqual(mode(m), 0o750)  # made as the root (its real path is the root's)
        self.assertEqual(sorted(os.listdir(self.data)), ["m"])
        self.assertIn(rel, MediaIndex(m).load())
        with self.assertNoLogs(LOG, "ERROR"):
            report = RetentionSweeper(root, legal_hold_file=policy).sweep(NOW)
        self.assertEqual((report.hold_error, report.hold_file_present, report.deleted), (None, True, 0))


if __name__ == "__main__":
    unittest.main()
