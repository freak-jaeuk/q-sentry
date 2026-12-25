"""Retention keeps every folder the kernel passes through to reach the media root (dev batch 1, third
round, after the review of the second round: findings U2 and U5).

The second round kept the real paths of the written root's prefixes that lie below the resolved
root (T5: the root ``<d>/m/cam01/..`` needs ``<d>/m/cam01``). A folder needed inside a link's target
was not among them. With the root ``<d>/srv/current`` and the link ``current -> <m>/cam01/..``
(literal), the root resolves to ``<m>``, and a sweep that deleted the last expired file of cam01
removed ``<m>/cam01``: the link then dangled, the root no longer resolved, and every later sweep
returned an empty report (nothing deleted, no ``hold_error``). A media write could not make the
folder again either (the link exists). A link above the last component whose target passes through
a folder below the root (``<d>/srv/x -> <m>/cam01/../..``, the root ``<d>/srv/x/m``) fails the same
way. The removal of such a folder predates dev batch 1. Now the sweep walks the root as written the
way ``os.path.realpath`` does (link targets included), records every real folder reached on the way
and keeps those below the resolved root.

U5: the second round resolved every prefix of the root on every sweep, also when it had removed no
file (quadratic in the root's depth). A sweep that removed nothing now does no such work, and the
walk is linear in the components and link expansions. What this module pins of that is the number of
system calls (``test_the_way_is_walked_in_linear_work`` counts ``lstat`` calls: fewer than six per
folder of a 200-deep root); it cannot see the memory or the work the walk spends besides. The fifth
round kept a full path text per folder reached (quadratic memory again, with linear calls); the sixth
round's ``test_dev1_l_root_way`` pins the memory (linear in the depth).

Tests marked RED failed on the tree of the second round. The pins hold what must not change: an
ordinary root still loses an emptied day folder and channel folder, and a relative root is walked
from the current folder (the T5 case is pinned in ``test_dev1_b_root_spelling``).

Fourth round, after the review of the third round (findings V1, V2, V7, V8 and the coverage
notes): the walk now goes through folder descriptors and returns the identities of the folders on the
way and whether it reached the root (``retention._walk_the_way``, tested in ``test_dev1_j_root_way``,
also '..', which the relative-root pin called the old walk for: V8). Here, the empty sweep must not
resolve, realpath, stat, open or walk the root at all, and the walk-never-raises test became a pin of
the sweep: a root behind 40 links keeps the folder inside the last link's target, one behind 41 links
is not found (the kernel's ELOOP), and a root whose way has a loop, a missing folder or a file loses
no folder, without an exception. All tests of this module, as the fourth round left them, passed on
the third round's tree; the link target cases, the work tests and the 40-link pin fail on the second
round's. That no longer holds for the file as it is now: the fifth round's pin below calls
``retention._walk_the_way``, which the third round's tree does not have, so its four subtests that
call it are errors there (AttributeError); the other six tests pass there (sixth round, a run on a
copy of that tree).

Fifth round, after the review of the fourth round (finding W6): the roots of that last pin
lay below ``<base>/srv``, outside the emptied day folder's resolved way, so the removal loop would not
have reached the day folder even if it had ignored an incomplete walk. The pin is now
``test_a_way_that_cannot_be_walked_removes_no_folder``: each root (a link loop, a missing folder, a
file on the way, 41 links) resolves as text to the media root above the emptied day folder, the
kernel cannot walk it, and no folder goes (it fails when the removal ignores an incomplete walk).
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from qsentry.media import retention
from qsentry.media.retention import DAY_NS, RetentionSweeper

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-00000000b012"
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'
LOG = "qsentry.media.retention"


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.m = self.base / "data" / "m"  # the media root's real folder
        self.m.mkdir(parents=True)
        os.chmod(self.m, 0o750)
        (self.m / "legal_hold.json").write_bytes(EMPTY_HOLD)
        (self.base / "srv").mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def media(self, rel: str, age_days: float) -> Path:
        f = self.m / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"evidence")
        os.utime(f, ns=(NOW - int(age_days * DAY_NS),) * 2)
        return f

    def sweep(self, root: Path | str):
        with self.assertNoLogs(LOG, "ERROR"):
            return RetentionSweeper(root, legal_hold_file=Path(root) / "legal_hold.json").sweep(NOW)

    def check_kept(self, root: Path | str) -> None:
        """The last expired file of cam01 goes; cam01, which the root's way needs, stays; the next
        sweep still finds the root and deletes an expired file of another channel."""
        clip = self.media(f"cam01/20261001/{EID}_clip.mp4", 40)
        newer = self.media(f"cam02/20261120/{EID}_snapshot.jpg", 1)
        report = self.sweep(root)
        self.assertEqual((report.hold_error, report.hold_file_present, report.deleted), (None, True, 1))
        self.assertFalse(clip.exists())
        self.assertFalse(clip.parent.exists())  # its emptied day folder goes, as before
        self.assertTrue((self.m / "cam01").is_dir(), "retention removed a folder the root's way needs")
        self.assertTrue(os.path.isdir(root), "the root no longer resolves")
        older = self.media(f"cam02/20261001/{EID}_snapshot.jpg", 40)
        report = self.sweep(root)
        self.assertEqual((report.hold_error, report.hold_file_present, report.deleted), (None, True, 1))
        self.assertFalse(older.exists())
        self.assertTrue(newer.exists())


class LinkTargetTests(Base):
    def test_a_folder_inside_the_roots_link_target_is_kept(self):  # RED: cam01 removed, the link dangled
        root = self.base / "srv" / "current"
        root.symlink_to(f"{self.m}/cam01/..")  # literal: the kernel needs <m>/cam01 to reach <m>
        self.assertEqual(root.resolve(), self.m)
        self.check_kept(root)

    def test_a_folder_inside_a_link_above_the_last_component_is_kept(self):  # RED: cam01 removed
        (self.base / "srv" / "x").symlink_to(f"{self.m}/cam01/../..")  # <m>/cam01/../.. is <base>/data
        root = self.base / "srv" / "x" / "m"
        self.assertEqual(root.resolve(), self.m)
        self.check_kept(root)

    def test_a_relative_root_is_walked_from_the_current_folder(self):  # pin
        cwd = os.getcwd()
        os.chdir(self.base / "data")
        try:
            self.check_kept("m/cam01/..")
        finally:
            os.chdir(cwd)

    def test_an_ordinary_root_still_loses_its_emptied_folders(self):  # pin
        (self.base / "srv" / "plain").symlink_to(self.m)
        for label, root in (("plain", self.m), ("through a link", self.base / "srv" / "plain")):
            with self.subTest(label):
                clip = self.media(f"cam01/20261001/{EID}_clip.mp4", 40)
                newer = self.media(f"cam02/20261120/{EID}_snapshot.jpg", 1)
                report = self.sweep(root)
                self.assertEqual((report.hold_error, report.deleted), (None, 1))
                self.assertFalse((self.m / "cam01").exists(), "the emptied channel folder stayed")
                self.assertTrue(newer.exists())
                self.assertTrue(self.m.is_dir())
                self.assertFalse(clip.exists())


class WayWorkTests(Base):
    def deep_root(self, depth: int) -> Path:
        """``<base>/data/m/d/d/.../d`` (``depth`` folders ``d``), with an empty hold file."""
        root = self.m.joinpath(*["d"] * depth)
        root.mkdir(parents=True)
        (root / "legal_hold.json").write_bytes(EMPTY_HOLD)
        return root

    def test_a_sweep_with_nothing_to_remove_does_no_way_work(self):  # RED: every prefix resolved
        root = self.deep_root(60)
        newer = root / f"cam01/20261120/{EID}_snapshot.jpg"
        newer.parent.mkdir(parents=True)
        newer.write_bytes(b"newer evidence")
        os.utime(newer, ns=(NOW - DAY_NS,) * 2)
        real_realpath = os.path.realpath
        resolved = []

        def realpath(path, *args, **kw):
            resolved.append(os.fspath(path))
            return real_realpath(path, *args, **kw)

        walkers = [mock.Mock(side_effect=AssertionError("the way to the root was walked")) for _ in range(2)]
        with mock.patch.object(os.path, "realpath", realpath), \
                mock.patch.object(retention, "_folders_on_the_way", walkers[0], create=True), \
                mock.patch.object(retention, "_walk_the_way", walkers[1], create=True):
            report = self.sweep(root)
        self.assertEqual((report.hold_error, report.deleted, report.scanned), (None, 0, 1))
        for walker in walkers:  # the third round's walk and the fourth round's
            walker.assert_not_called()
        prefixes = {str(p) for p in root.parents}
        self.assertEqual([p for p in resolved if p in prefixes], [], "a prefix of the root was resolved")
        self.assertTrue(newer.exists())
        # With nothing emptied, _remove_empty_dirs returns before any path work: no resolve, realpath,
        # stat, lstat, open, readlink or walk of the root (fourth round, the review's coverage note).
        sweeper = RetentionSweeper(root, legal_hold_file=root / "legal_hold.json")
        calls = []

        def spy(name, real):
            def call(*args, **kw):
                calls.append((name, args[:1]))
                return real(*args, **kw)
            return call

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(Path, "resolve", spy("resolve", Path.resolve)))
            stack.enter_context(mock.patch.object(os.path, "realpath", spy("realpath", real_realpath)))
            for fn in ("stat", "lstat", "open", "readlink"):
                stack.enter_context(mock.patch.object(os, fn, spy(fn, getattr(os, fn))))
            for walker in ("_folders_on_the_way", "_walk_the_way"):
                stack.enter_context(mock.patch.object(retention, walker, spy(walker, lambda *a: None), create=True))
            sweeper._remove_empty_dirs(set())
        self.assertEqual(calls, [])

    def test_the_way_is_walked_in_linear_work(self):  # RED: quadratic (every prefix resolved)
        depth = 200
        root = self.deep_root(depth)
        day = root / "cam01" / "20261001"
        day.mkdir(parents=True)
        real_lstat = os.lstat
        calls = []

        def lstat(path, *args, **kw):
            calls.append(path)
            return real_lstat(path, *args, **kw)

        with mock.patch.object(os, "lstat", lstat):
            RetentionSweeper(root, legal_hold_file=root / "legal_hold.json")._remove_empty_dirs({day})
        self.assertFalse((root / "cam01").exists())  # the emptied folders went
        self.assertTrue(root.is_dir())
        self.assertLess(len(calls), 6 * depth, "path work grows faster than the root's depth")

    def test_a_way_that_cannot_be_walked_removes_no_folder(self):  # pin (fifth round: was the_walk_never_raises)
        cam02 = self.m / "cam02"
        cam02.mkdir()
        (cam02 / "loop").symlink_to("loop")  # a link to itself
        (cam02 / "file").write_bytes(b"x")
        chain = f"{self.m}/cam01/.."  # the last link's target passes through <m>/cam01
        for i in range(41):  # 41 links in a row, each to the one before: more than the kernel follows
            link = self.base / "srv" / f"l{i}"
            link.symlink_to(chain)
            chain = str(link)
        day = self.m / "cam01" / "20261001"
        day.mkdir(parents=True)
        cases = {"a link loop": f"{cam02}/loop/../..", "a missing folder": f"{cam02}/gone/../..",
                 "a file on the way": f"{cam02}/file/../..", "41 links": str(self.base / "srv" / "l40")}
        for label, root in cases.items():
            with self.subTest(label):
                # Resolved as text (realpath goes on past the error), each root is <m>, above the emptied
                # day folder: a removal that went on after the incomplete walk would reach that folder
                # and cam01. The kernel cannot walk the root; the walk says so without raising.
                self.assertEqual(Path(root).resolve(), self.m)
                self.assertFalse(os.path.isdir(root))
                self.assertIs(retention._walk_the_way(root)[1], False)
                with self.assertLogs(LOG, "INFO") as cm:
                    RetentionSweeper(root, legal_hold_file=self.m / "legal_hold.json")._remove_empty_dirs({day})
                self.assertEqual(len([line for line in cm.output if "could not be walked" in line]), 1, cm.output)
                self.assertTrue(day.is_dir(), "a folder was removed although the way was not walked")
                self.assertTrue((self.m / "cam01").is_dir())
        with self.subTest("40 links"):  # walked: the folder inside the last target is kept
            day.rmdir()
            self.check_kept(self.base / "srv" / "l39")
        with self.subTest("41 links"):  # the kernel gives up (ELOOP): the sweep finds no root
            clip = self.media(f"cam01/20261002/{EID}_clip.mp4", 40)
            root = self.base / "srv" / "l40"
            self.assertFalse(os.path.isdir(root))
            report = RetentionSweeper(root, legal_hold_file=root / "legal_hold.json").sweep(NOW)
            self.assertEqual((report.deleted, report.scanned, report.hold_error), (0, 0, None))
            self.assertTrue(clip.exists())


if __name__ == "__main__":
    unittest.main()
