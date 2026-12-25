"""The walk to the media root keeps its record of the way in memory linear in the walk, and holds each
descriptor it opens before anything else runs (dev batch 1, sixth round, after the review of
the fifth round: finding X4 and its descriptor note).

X4: the fifth round recorded the link-free path of every folder the walk reached as a new full text.
A chain of n folders kept about n²/2 characters: a plain root of 1,500 one-character folders kept
about 2.7 MB (1,800 bytes per folder, against about 300 now), and a route through links can be far
deeper than PATH_MAX. Between ``os.open`` of the next folder and the moment the descriptor variable
that the walk's ``finally`` closes (``fd``) held it, the walk built that text, so a ``MemoryError``
there left the new descriptor open. Now the walk records the paths as a tree of components
(``retention._Way``: one node per distinct parent node and name; node 0 is '/', its own parent) and
marks each folder reached (its node and its identity); it builds no path text. ``text in way`` looks
the text's components up from node 0; ``way.paths()`` lists the marked paths on demand (tests,
diagnostics). The next descriptor goes straight into ``fd``, the old one is closed next, and the
recording comes last.

Two memory tests, each at two depths, with a bound per folder that grows linearly. The first counts
what the walk keeps (allocated in ``retention`` and alive after the walk: ``tracemalloc``, filtered to
that file, so other threads do not count). The second, added after the review of this round's first
pass, counts the peak during the walk: in a fresh child process whose only thread makes the walks,
``tracemalloc`` traces from the start of each walk and gives the most bytes alive at any moment of it
(``get_traced_memory``). A walk that builds a full path text per step and drops it before it returns
(a quadratic peak, nothing kept) passed the first test and every other test of this module (the
review's mutation copy); it fails the second. The second test walks plain roots and roots whose route
runs through links (``LINKS`` links of ``LINK_STEP`` folders each behind a short root): a route
through links can be far deeper than its text. Tests marked RED fail on the tree of the fifth round.
The pins hold what must not change; the pin of a ``MemoryError`` in the recording step (``_Way``)
cannot run there (the fifth round has no such step: AttributeError), the one in ``_identity`` can.

Seventh round (the review of the sixth round, R1): a copy whose ``_Way.__contains__`` ignored the
marks (any node reached counts) passed every walk test. A pin now walks a relative root from a
current folder ``<base>/a/b``: ``<base>/a/b`` and ``<base>/a/b/m`` are in the way, ``<base>/a``,
``<base>`` and the folders above it are not (their nodes come from ``os.getcwd()`` and stay
unmarked). It passes on the sixth round's tree and fails on that copy.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tracemalloc
import unittest
from unittest import mock

from tests import ROOT
from tests.unit.test_dev1_j_root_way import Base, identity
from tests.unit.test_dev1_k_root_way import kernel_prefixes, walk_identities, walk_texts
from qsentry.media import retention

PER_FOLDER = 600  # bytes the walk may keep, or hold at its peak, per folder of the way (about 300-400 now)
SLACK = 32 * 1024  # the peak's fixed part (the walk's stack of components, first tables), bytes
DEPTHS = (750, 1500)  # one-character folders: the deeper root stays below PATH_MAX for a base below 1,000 bytes
LINKS = (8, 16)  # links of LINK_STEP folders each: routes of 800 and 1,600 folders behind a short root
LINK_STEP = 100

# The peak of each walk, measured in a fresh process: its only thread makes the walks, so no other
# allocation counts. argv: the roots. Prints {"threads", "walks": [[peak, alive after, complete], ...]}.
PEAK_SCRIPT = """import sys; sys.modules.setdefault('openvino.tools.ovc', None)
import gc, json, threading, tracemalloc
from qsentry.media import retention
walks = []
for root in sys.argv[1:]:
    gc.collect()
    tracemalloc.start()
    way, complete = retention._walk_the_way(root)
    alive, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del way
    walks.append([peak, alive, complete])
print(json.dumps({"threads": threading.active_count(), "walks": walks}))
"""


def open_descriptors() -> int:
    return len(os.listdir("/proc/self/fd"))


def chain(top, depth: int, link_every: int = 0, links: int = 0) -> None:
    """``depth`` folders 'a' below ``top``, each made relative to its parent (those an earlier call made
    are reused); with ``link_every``, the folder at each multiple of it below ``links * link_every``
    holds the link 'L' -> 'a/a/.../a' (``link_every`` components): ``<top>/L/L`` reaches
    ``<top>/a/.../a`` (2 * ``link_every`` folders)."""
    fd = os.open(top, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for level in range(depth):
            if link_every and level % link_every == 0 and level // link_every < links:
                try:
                    os.symlink("/".join(["a"] * link_every), "L", dir_fd=fd)
                except FileExistsError:
                    pass
            try:
                os.mkdir("a", dir_fd=fd)
            except FileExistsError:
                pass
            nxt = os.open("a", os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
            os.close(fd)
            fd = nxt
    finally:
        os.close(fd)


class MemoryTests(Base):
    def deep(self, depth: int) -> str:
        """``<base>/data/m`` and ``depth`` folders 'a' below it."""
        chain(self.m, depth)
        root = f"{self.m}" + "/a" * depth
        self.assertLess(len(root), 4096, "the test's base folder is too long for this root")
        return root

    def linked(self, links: int) -> str:
        """A short root whose route runs through ``links`` links of ``LINK_STEP`` folders each:
        ``<base>/route/L/.../L`` (``links`` times) reaches the folder ``links * LINK_STEP`` levels of
        'a' below ``<base>/route``."""
        top = self.base / "route"
        top.mkdir(exist_ok=True)
        chain(top, max(LINKS) * LINK_STEP, LINK_STEP, max(LINKS))
        root = f"{top}" + "/L" * links
        self.assertEqual(identity(root), identity(f"{top}" + "/a" * links * LINK_STEP))
        return root

    def peaks(self, roots: list[str]) -> list[tuple[int, int, bool]]:
        """(peak bytes during the walk, bytes alive after it, complete) per root, from ``PEAK_SCRIPT``."""
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
               "CUDA_VISIBLE_DEVICES": "", "ORT_DISABLE_TELEMETRY": "1"}
        done = subprocess.run([sys.executable, "-B", "-c", PEAK_SCRIPT, *roots], capture_output=True, text=True,
                              timeout=120, env=env, cwd=ROOT)
        self.assertEqual(done.returncode, 0, done.stderr)
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(out["threads"], 1)  # nothing else allocated while the walks were measured
        return [tuple(walk) for walk in out["walks"]]

    @staticmethod
    def kept(root: str) -> tuple[int, bool]:
        """(bytes allocated in retention.py and alive after the walk, complete)."""
        tracemalloc.start()
        try:
            way, complete = retention._walk_the_way(root)
            snapshot = tracemalloc.take_snapshot()
        finally:
            tracemalloc.stop()
        mine = snapshot.filter_traces([tracemalloc.Filter(True, retention.__file__)])
        size = sum(stat.size for stat in mine.statistics("filename"))
        del way
        return size, complete

    def test_the_record_of_the_way_grows_linearly_with_its_depth(self):  # RED: about n²/2 characters
        kept = {}
        for depth in DEPTHS:
            root = self.deep(depth)
            size, complete = self.kept(root)
            self.assertIs(complete, True)
            kept[depth] = size
        low, high = DEPTHS
        for depth, size in kept.items():  # a bound that grows with the depth, linearly
            self.assertLess(size, PER_FOLDER * depth, kept)
        self.assertLess(kept[high] - kept[low], PER_FOLDER * (high - low), kept)

    def test_the_peak_of_the_walk_grows_linearly_with_its_depth(self):  # RED: about n²/2 characters
        # The most bytes alive at any moment of the walk, not only what it keeps: a full path text
        # built per step and dropped before the walk returns (quadratic) fails here.
        kinds = {"plain": {depth: self.deep(depth) for depth in DEPTHS},
                 "links": {links * LINK_STEP: self.linked(links) for links in LINKS}}
        roots = [root for routes in kinds.values() for root in routes.values()]
        measured = dict(zip(roots, self.peaks(roots)))
        for kind, routes in kinds.items():
            with self.subTest(kind=kind):
                peak = {}
                for depth, root in routes.items():
                    top, _, complete = measured[root]
                    self.assertIs(complete, True)
                    peak[depth] = top
                low, high = sorted(peak)
                for depth, top in peak.items():  # a bound that grows with the depth, linearly
                    self.assertLess(top, PER_FOLDER * depth + SLACK, peak)
                self.assertLess(peak[high] - peak[low], PER_FOLDER * (high - low), peak)

    def test_the_text_of_a_deep_folder_is_looked_up_not_kept(self):  # pin
        root = self.deep(300)
        way, complete = retention._walk_the_way(root)
        self.assertIs(complete, True)
        prefix = str(self.m)
        for depth in (0, 1, 150, 300):
            self.assertIn(prefix + "/a" * depth, way)
        for other in (prefix + "/a" * 301, prefix + "/b", prefix + "/a" * 3 + "/", "/" + prefix,
                      prefix + "/./a", prefix + "//a", prefix + "/a/../a", "data/m", ""):
            self.assertNotIn(other, way)


class ListingTests(Base):
    def test_the_listing_is_the_oracles_and_every_listed_text_is_in_the_way(self):  # pin
        cwd = os.getcwd()
        os.chdir(self.base)
        try:
            for root in (self.link_heavy_root(), "lay/to_abs/c/../up/rel/../f/home/m", "data/m/cam01/.."):
                with self.subTest(root=root):
                    way, complete = retention._walk_the_way(root)
                    self.assertIs(complete, True)
                    texts = walk_texts(way)
                    self.assertEqual(texts, kernel_prefixes(root))  # the fifth round's realpath oracle
                    self.assertEqual(walk_identities(way), {identity(t) for t in texts})
                    for text in texts:
                        self.assertIn(text, way)
                        self.assertIn(identity(text), way)
                        for spelled in (text.rstrip("/") + "/", text + "/.", "//" + text.lstrip("/"),
                                        text.rstrip("/") + "/never-there"):
                            if spelled not in texts:
                                self.assertNotIn(spelled, way)
        finally:
            os.chdir(cwd)

    def test_the_folders_above_a_relative_roots_start_are_not_in_the_way(self):  # pin (seventh round)
        # A relative root is walked from the current folder: the nodes of os.getcwd()'s components are
        # made first and only the start is marked. A text is in the way only when its node is marked
        # (``_Way.__contains__``), so the folders above the start are not, although their nodes exist
        # (the review of the sixth round: a lookup that ignored the marks passed every walk test).
        start = self.base / "a" / "b"
        (start / "m").mkdir(parents=True)
        cwd = os.getcwd()
        os.chdir(start)
        try:
            way, complete = retention._walk_the_way("m")
        finally:
            os.chdir(cwd)
        self.assertIs(complete, True)
        self.assertEqual(way.paths(), {str(start), str(start / "m")})
        for marked in (start, start / "m"):
            self.assertIn(str(marked), way)
            self.assertIn(identity(marked), way)
        for above in (self.base / "a", self.base, *self.base.parents):  # nodes of os.getcwd(), unmarked
            with self.subTest(above=str(above)):
                self.assertNotIn(str(above), way)
                self.assertNotIn(identity(above), way)


class OwnershipTests(Base):
    def test_a_new_descriptor_is_held_by_fd_before_the_next_line_runs(self):  # RED: the next text came first
        # Every line of the walk that runs after one of its os.open calls sees the new descriptor in
        # ``fd``, the variable the walk's ``finally`` closes: nothing (no text, node, tuple or entry)
        # is made between the open and that moment. The fifth round built the next folder's path text
        # there (a line with the new descriptor held only by ``nxt``).
        root = self.link_heavy_root()
        code = retention._walk_the_way.__code__
        opened, late = [], []
        real_open = os.open

        def opening(*args, **kw):
            fd = real_open(*args, **kw)
            if sys._getframe(1).f_code is code:
                opened.append(fd)
            return fd

        def line(frame, event, arg):
            if event == "line" and opened and frame.f_locals.get("fd") != opened[-1]:
                late.append(frame.f_lineno)
            return line

        def calls(frame, event, arg):
            return line if frame.f_code is code else None

        previous = sys.gettrace()
        with mock.patch.object(os, "open", opening):
            sys.settrace(calls)
            try:
                way, complete = retention._walk_the_way(root)
            finally:
                sys.settrace(previous)
        self.assertIs(complete, True)
        self.assertGreater(len(opened), 10)  # '/', components, '..', '/' again for absolute targets
        self.assertEqual(late, [], "a line ran while a new descriptor was held outside fd")

    def inject(self, owner, name: str, root: str) -> None:
        """A MemoryError at the k-th call of ``owner.name``, for every k the walk reaches: it
        propagates, and the walk leaves no descriptor open."""
        real = getattr(owner, name)
        count = []

        def counting(*args, **kw):
            count.append(1)
            return real(*args, **kw)

        with mock.patch.object(owner, name, counting):
            self.assertIs(retention._walk_the_way(root)[1], True)
        self.assertGreater(len(count), 10)
        for k in range(1, len(count) + 1):
            with self.subTest(step=name, k=k):
                calls = []

                def failing(*args, **kw):
                    calls.append(1)
                    if len(calls) == k:
                        raise MemoryError(f"injected at call {k} of {name}")
                    return real(*args, **kw)

                before = open_descriptors()
                with mock.patch.object(owner, name, failing), self.assertRaises(MemoryError) as cm:
                    retention._walk_the_way(root)
                self.assertEqual(str(cm.exception), f"injected at call {k} of {name}")
                self.assertEqual(open_descriptors(), before, "a descriptor of the walk stayed open")

    def test_a_memory_error_in_the_recording_step_leaves_no_descriptor_open(self):  # pin (no such step before)
        root = self.link_heavy_root()
        for name in ("mark", "child"):  # the recording step: marking a folder, making a node
            self.inject(retention._Way, name, root)

    def test_a_memory_error_at_a_folders_identity_leaves_no_descriptor_open(self):  # pin
        self.inject(retention, "_identity", self.link_heavy_root())


if __name__ == "__main__":
    unittest.main()
