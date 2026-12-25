"""Retention keeps a folder on the media root's way by its path as well as by its identity, the walk's
final comparison decides whether the way was walked, and the retention log lines that show names stay
one line (dev batch 1, fifth round, after the review of the fourth round: findings W1, W6 and
W8).

W1: the fourth round kept an emptied folder only when its identity (device, inode) was one the walk to
the root had reached. The walk's final comparison checks only the root's own folder, so a folder on
the way that another process replaced by a new one at the same path (``rmdir`` and ``mkdir``: a new
identity) after the walk, or before the walk's final ``stat``, was removed, and the root spelled
through it (``<m>/cam01/20261001/../..``) no longer resolved; every later sweep then found no root.
The third round kept such a folder by its path. Now the walk records the link-free path of every
folder it reaches as well, built like ``os.path.realpath`` builds its result, and the removal keeps a
folder whose identity or whose resolved path is on the way.

W6: the final comparison is the only thing that tells a walk that reached the root's own folder from
one that ended elsewhere (tests that fail when every successful final ``stat`` counts as complete).
The incomplete-walk cases are in ``test_dev1_h_root_way`` (roots that resolve above the emptied
folder: they fail when the removal ignores an incomplete walk). W8: ``retention._printable`` escapes
control characters (a newline as ``\\n``), so a log line that shows a name with a newline is one line;
the test of the linked folders holds each kind (C0, DEL, C1: the review of the fifth round found that
an escape of the newline alone passed).

Tests marked RED fail on the tree of the fourth round. The pins hold what must not change.

Sixth round, after the review of the fifth round (findings X4, X5, X6): the way holds the
link-free paths as a tree of components now (``retention._Way``; ``walk_texts`` lists them through
``way.paths()``, ``test_dev1_l_root_way``). A test that replaces a folder keeps the old one alive
(renamed aside, removed in ``tearDown``), so the new folder always gets a new identity whatever the
file system reuses (X5; XFS here reused no inode at once, so the old form could not be shown failing).
The one-line test builds the expected path with ``mask_text`` and ``retention._printable``, as the line
does, and counts 'xyz' only below the test's base folder, so a TMPDIR named like a parameter
(``.../token=blue``) or holding 'xyz' fits (X6).
"""

from __future__ import annotations

import os
import random
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry first)
from tests.unit.test_dev1_j_root_mask import registered
from tests.unit.test_dev1_j_root_way import EID, LOG, NOT_WALKED, NOW, Base, identity
from qsentry.common.masking import mask_text
from qsentry.media import retention

DAY =f"cam01/20261001/{EID}_clip.mp4"  # an expired clip in the day folder cam01/20261001


def walk_texts(way) -> set[str]:
    """The link-free paths the walk recorded: the listing of its way (``way.paths()``, sixth round: a
    tree of components), or the strings of a plain set (the fifth round's way, a mock)."""
    if hasattr(way, "paths"):
        return way.paths()
    return {x for x in way if isinstance(x, str)}


def walk_identities(way) -> set[tuple[int, int]]:
    """The identities (st_dev, st_ino) the walk recorded (``way.identities``, or the tuples of a plain
    set)."""
    if hasattr(way, "identities"):
        return set(way.identities)
    return {x for x in way if isinstance(x, tuple)}


def kernel_prefixes(text: str) -> set[str]:
    """The oracle: ``os.path.realpath`` of every prefix the kernel passes to reach ``text`` (the start,
    '/' or the current folder; each component and each '..'; inside a link's target, its components
    spelled from the link's folder, or from '/' for an absolute target, which passes '/' as well).
    Independent of the walk: it spells prefixes with their links and lets realpath resolve them."""
    found = {os.path.realpath("/" if text.startswith("/") else ".")}

    def walk(base: str, parts: list[str]) -> str:
        for name in parts:
            if name in ("", "."):
                continue
            spelled = f"/{name}" if base == "/" else f"{base}/{name}"
            if name != ".." and os.path.islink(spelled):
                target = os.readlink(spelled)
                if target.startswith("/"):
                    found.add("/")
                base = walk("/" if target.startswith("/") else base, target.split("/"))
            else:
                base = spelled
                found.add(os.path.realpath(base))
        return base

    walk("/" if text.startswith("/") else ".", text.split("/"))
    return found


class RaceTests(Base):
    """A folder on the way replaced concurrently: the same path, a new identity."""

    def setUp(self):
        super().setUp()
        self.day = self.m / "cam01" / "20261001"
        self.clip = self.media(self.m, DAY, 40)
        self.root = f"{self.m}/cam01/20261001/../.."  # the kernel needs <m>/cam01/20261001 to reach <m>
        self.hit = []
        self.aside = self.base / "day_replaced"  # the replaced day folder, kept alive until the cleanup

    def tearDown(self):
        if self.aside.is_dir():
            os.rmdir(self.aside)
        super().tearDown()

    def replace_day(self) -> None:
        """Another process replaces the emptied day folder once: a new folder at the same path. The
        old one is renamed aside (and removed in the cleanup) before the ``mkdir``, so it is still
        alive and the file system cannot give its inode to the new folder (sixth round, X5: a file
        system may reuse a freed inode at once; ``rmdir`` then ``mkdir`` did not always give a new
        identity)."""
        if not self.hit and self.day.is_dir() and not any(self.day.iterdir()):
            before = identity(self.day)
            os.rename(self.day, self.aside)
            os.mkdir(self.day, 0o750)
            self.hit.append((before, identity(self.day)))

    def check(self, walk) -> None:
        with mock.patch.object(retention, "_walk_the_way", walk), self.assertNoLogs(LOG, "ERROR"):
            report = self.sweeper(self.root).sweep(NOW)
        self.assertEqual(len(self.hit), 1, "the day folder was not replaced")
        self.assertNotEqual(*self.hit[0])  # a new identity at the same path
        self.assertEqual((report.hold_error, report.deleted), (None, 1))
        self.assertFalse(self.clip.exists())
        self.assertTrue(self.day.is_dir(), "a folder on the way, replaced concurrently, was removed")
        self.assertTrue(os.path.isdir(self.root), "the root no longer resolves")
        older = self.media(self.m, f"cam02/20261001/{EID}_snapshot.jpg", 40)  # the next sweep finds the root
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweeper(self.root).sweep(NOW)
        self.assertEqual((report.hold_error, report.deleted), (None, 1))
        self.assertFalse(older.exists())
        self.assertTrue(self.day.is_dir())

    def test_a_folder_on_the_way_replaced_after_the_walk_is_kept(self):  # RED: removed, the root lost
        real = retention._walk_the_way

        def walk(path):
            out = real(path)
            self.replace_day()  # between the walk and the removal
            return out

        self.check(walk)

    def test_a_folder_on_the_way_replaced_before_the_final_stat_is_kept(self):  # RED: removed, the root lost
        real_walk, real_stat = retention._walk_the_way, os.stat
        text = str(Path(self.root))  # the root as written, as the sweeper holds it
        finals = []

        def stat(p, *args, **kw):
            if os.fspath(p) == text:  # the walk's final comparison: the day folder is replaced first
                finals.append(p)
                self.replace_day()
            return real_stat(p, *args, **kw)

        def walk(path):
            with mock.patch.object(os, "stat", stat):
                return real_walk(path)

        self.check(walk)
        # The walk recorded the old day folder's identity and still reached the root's own folder (the
        # final stat resolved the root through the new day folder; the comparison checks the root's
        # folder only): the new day folder is kept by its path.
        self.assertEqual(len(finals), 1)


class TextTests(Base):
    def layout(self) -> Path:
        """Folders and links below ``<base>/lay``: absolute and relative targets, a link to a link, '..'
        in targets and after a link, an absolute target spelled with '//'."""
        lay = self.base / "lay"
        for d in ("a/b/c", "a/d", "e/f", "g"):
            (lay / d).mkdir(parents=True)
        for name, target in {
            "abs_ab": f"{lay}/a/b",  # absolute
            "rel_ef": "e/f",  # relative
            "a/up": "..",  # up
            "e/f/to_a": "../../a",  # '..' in a relative target
            "link_to_link": "abs_ab",  # a link to a link
            "g/dd": f"/{lay}/e",  # an absolute target spelled with '//'
            "a/b/c/deep": "../../../e/f/../../g",
            "e/via": "../abs_ab/../d",  # '..' after a link inside a target
        }.items():
            os.symlink(target, lay / name)
        return lay

    def random_roots(self, lay: Path, rng: random.Random, n: int) -> list[str]:
        """``n`` roots that resolve: each step an entry of the folder reached (a folder or a link),
        '..' (never above the test's base), '.' or '' (a doubled slash); absolute (sometimes with a
        leading '//') or relative to ``<base>`` (the current folder); sometimes a trailing slash."""
        roots = []
        while len(roots) < n:
            parts = ["lay"]
            for _ in range(rng.randint(0, 7)):
                real = os.path.realpath(self.base.joinpath(*[p for p in parts if p]))
                folders = [e for e in sorted(os.listdir(real)) if os.path.isdir(os.path.join(real, e))]
                options = folders + [".", ""] + ([".."] if real != str(self.base) else [])
                parts.append(rng.choice(options))
            text = "/".join(parts) + ("/" if rng.random() < 0.2 else "")
            if rng.random() < 0.7:  # absolute
                text = f"{'/' if rng.random() < 0.2 else ''}{self.base}/{text}"
            if os.path.isdir(text):
                roots.append(text)
        return roots

    def test_the_texts_are_the_real_paths_of_the_folders_the_kernel_passes(self):  # RED: no texts
        lay = self.layout()
        rng = random.Random(20261221)
        cwd = os.getcwd()
        os.chdir(self.base)  # relative roots are walked from here
        try:
            roots = [f"{lay}/a/up/e/via", f"//{str(lay)[1:]}/link_to_link/c/deep", f"{lay}/rel_ef/to_a/b/", "lay/g/dd/f",
                     "lay/abs_ab/../d", "./lay//e/./f/../f", f"{lay}/a/b/c/deep/dd/via"]
            roots += self.random_roots(lay, rng, 300)
            for root in roots:
                with self.subTest(root=root):
                    way, complete = retention._walk_the_way(root)
                    self.assertTrue(complete)
                    texts = walk_texts(way)
                    self.assertEqual(texts, kernel_prefixes(root))
                    self.assertIn(os.path.realpath(root), texts)  # the root's own folder
                    # one identity per folder: the identities are those of the recorded paths
                    self.assertEqual(walk_identities(way), {identity(t) for t in texts})
        finally:
            os.chdir(cwd)

    def test_an_ordinary_root_still_loses_its_emptied_folders(self):  # pin
        # The way of these spellings passes no folder below the root: the emptied day and channel
        # folders go, whatever the spelling (the paths on the way are the root's and those above it).
        (self.base / "srv" / "plain").symlink_to(self.m)
        cwd = os.getcwd()
        os.chdir(self.base)
        try:
            for label, root in (("plain", str(self.m)), ("a leading //", f"/{self.m}"),
                                ("a trailing slash", f"{self.m}/"), ("through a link", f"{self.base}/srv/plain"),
                                ("'..' above the root", f"{self.base}/data/../data/m"),
                                ("relative", "data/m"), ("relative through '..'", "srv/../data/./m")):
                with self.subTest(label):
                    clip = self.media(self.m, DAY, 40)
                    newer = self.media(self.m, f"cam02/20261120/{EID}_snapshot.jpg", 1)
                    with self.assertNoLogs(LOG, "ERROR"):
                        report = self.sweeper(root).sweep(NOW)
                    self.assertEqual((report.hold_error, report.deleted), (None, 1))
                    self.assertFalse(clip.exists())
                    self.assertFalse((self.m / "cam01").exists(), "the emptied channel folder stayed")
                    self.assertTrue(newer.exists())
                    self.assertTrue(self.m.is_dir())
        finally:
            os.chdir(cwd)


class FinalComparisonTests(Base):
    """The walk is complete only when its final ``os.stat`` of the root as written names the folder the
    walk reached (W6)."""

    def check_incomplete(self, stat, before) -> None:
        day = self.m / "cam01" / "20261001"
        day.mkdir(parents=True)
        real_walk = retention._walk_the_way
        results = []

        def walk(path):
            with mock.patch.object(os, "stat", stat):
                results.append(real_walk(path))
            return results[-1]

        with mock.patch.object(retention, "_walk_the_way", walk), self.assertLogs(LOG, "INFO") as cm:
            self.sweeper(self.m)._remove_empty_dirs({day})
        (way, complete), = results
        self.assertIs(complete, False)
        self.assertIn(before, walk_identities(way))  # the walk reached the folder that was the root
        self.assertEqual(len([line for line in cm.output if NOT_WALKED in line]), 1, cm.output)
        self.assertTrue((self.m / "cam01" / "20261001").is_dir(), "a folder was removed after an incomplete walk")
        self.assertTrue((self.m / "cam01").is_dir())

    def test_another_folder_at_the_final_stat_makes_the_walk_incomplete(self):  # pin
        real_stat = os.stat
        other = real_stat(self.base / "srv")

        def stat(p, *args, **kw):  # the final comparison names another folder
            return other if os.fspath(p) == str(self.m) else real_stat(p, *args, **kw)

        self.check_incomplete(stat, identity(self.m))

    def test_a_root_replaced_before_the_final_stat_makes_the_walk_incomplete(self):  # pin
        # The root's last component is replaced between the walk's last open and its final stat: the
        # new folder at the root's path has the emptied day folder's path below it too.
        real_stat = os.stat
        before = identity(self.m)

        def stat(p, *args, **kw):
            if os.fspath(p) == str(self.m) and not (self.base / "data" / "m_old").exists():
                os.rename(self.m, self.base / "data" / "m_old")
                (self.m / "cam01" / "20261001").mkdir(parents=True)
            return real_stat(p, *args, **kw)

        self.check_incomplete(stat, before)
        self.assertNotEqual(identity(self.m), before)
        self.assertTrue((self.base / "data" / "m_old" / "cam01" / "20261001").is_dir())


class OneLineTests(Base):
    """A newline in a folder name does not split a retention log line; the name is masked first."""

    def test_the_info_line_of_an_incomplete_walk_is_one_line(self):  # RED: the newline splits it
        m = self.make_root(self.base / "a\nb" / "pw\nxyz")
        day = m / "cam01" / "20261001"
        day.mkdir(parents=True)
        with registered("pw\nxyz"), \
                mock.patch.object(retention, "_walk_the_way", mock.Mock(return_value=(set(), False))), \
                self.assertLogs(LOG, "INFO") as cm:
            self.sweeper(m)._remove_empty_dirs({day})
            # masked first, then escaped; built from the actual path, so that any TMPDIR fits (sixth
            # round, X6 and NB1: '/tmp/xyz' or '.../token=blue' failed the literal expectations)
            shown = retention._printable(mask_text(str(m)))
            base_shown = retention._printable(mask_text(str(self.base)))
        lines = [r.getMessage() for r in cm.records if NOT_WALKED in r.getMessage()]
        self.assertEqual(len(lines), 1, cm.output)
        self.assertNotIn("\n", lines[0])
        self.assertIn(shown, lines[0])
        self.assertTrue(shown.endswith("\\nb/***/data/m"), shown)  # the secret below the base is masked
        # 'xyz' shows only as often as the base folder (the temporary folder) holds it
        self.assertEqual(lines[0].count("xyz"), base_shown.count("xyz"), lines[0])
        self.assertTrue(day.is_dir())

    def test_the_error_line_of_a_linked_folder_is_one_line(self):  # RED: the newline splits it
        (self.base / "elsewhere").mkdir()
        # a name for each kind of control character: C0 (newline, carriage return, escape), DEL and C1
        # (NEL), shown as repr escapes them; a letter of another script stays (the review of the
        # fifth round: only the newline was held)
        shown = {"x\ny": "x\\ny", "s3cr3t\n2": "***\\n2", "c\rd": "c\\rd", "e\x1bf": "e\\x1bf",
                 "g\x7fh": "g\\x7fh", "i\x85j": "i\\x85j", "카메라\x9f": "카메라\\x9f"}
        for name in shown:
            (self.m / name).symlink_to(self.base / "elsewhere")
        with registered("s3cr3t"), self.assertLogs(LOG, "ERROR") as cm:
            report = self.sweeper(self.m).sweep(NOW)
        self.assertEqual(report.errors, len(shown))
        lines = [r.getMessage() for r in cm.records if "symbolic link to a folder" in r.getMessage()]
        self.assertEqual(len(lines), len(shown), cm.output)
        for line in lines:
            self.assertEqual(line.splitlines(), [line])  # one line, also by str.splitlines (\r, \x85)
            self.assertNotIn("s3cr3t", line)
        named = [line.removeprefix("retention: ").split(" below the media root")[0] for line in lines]
        self.assertEqual(named, [shown[name] for name in sorted(shown)])  # in the sweep's (sorted) order


if __name__ == "__main__":
    unittest.main()
