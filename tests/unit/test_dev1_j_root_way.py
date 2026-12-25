"""Retention walks the way to the media root through folder descriptors and keeps folders by
identity (dev batch 1, fourth round, after the review of the third round: findings V1, V2
and V7).

V1: the third round walked the root as written like ``os.path.realpath``, with ``os.lstat`` of the
accumulated path, and kept the folders it had found when a call failed. A transient error (EIO) on
the way, or a real path longer than PATH_MAX reached through short links (the kernel resolves the
short root as written all the same), ended that walk before it recorded a folder the root needs; the
sweep then removed that folder, and the root no longer resolved (a regression of the third round: the
second round's non-strict prefix resolution went on past such errors). V2: the kept folders were path
strings below the resolved root, so a folder reached through another path without links (a bind
mount) was not kept: with ``<b>/alias`` a bind mount of ``<b>/data/m`` and the root
``<b>/alias/cam01/../../data/m``, a sweep removed ``<b>/data/m/cam01`` (before dev batch 1 too). V7:
the walk made a linear number of calls, but each received the accumulated path.

Now the walk (``retention._walk_the_way``) opens each folder on the way relative to the one before
(``O_PATH``, one component per call; '..' is the kernel's own), records the identity (``st_dev``,
``st_ino``) of every folder it reaches, and says whether it reached the root's own folder. A sweep
keeps every emptied folder whose identity is on the way, and removes no folder when the way cannot be
walked (the deleted files and the report stay as they are).

Tests marked RED fail on the tree of the third round (the new walk is not there: its direct tests
fail with AttributeError). The pins hold what must not change; more pins of this behaviour are in
``test_dev1_h_root_way`` and ``test_dev1_b_root_spelling`` (T5).

Fifth round, after the review of the fourth round (finding W6): the work test's spy recorded
only calls made from the retention module's own frames and looked only at string arguments; it now
records every call of a file-system function of ``os`` during a direct call of the walk, from any
caller, and converts every path argument with ``os.fspath`` (an accumulated path object or bytes path
given with ``dir_fd`` fails it). The bind-mount test skips only when no user and mount namespace can
be made here (no ``unshare``, or ``unshare -Urm true`` failing with EPERM, EINVAL, ENOSPC or ENOSYS);
a failing ``mount --bind`` or setup inside a working namespace fails it. The walk's way now holds the
link-free paths of the folders reached as well (``test_dev1_k_root_way``).

Sixth round, after the review of the fifth round (finding X7 and the note on the spy): the
probe took any message holding one of the four error texts for a missing namespace (also
'unshare: failed to execute true: Operation not permitted', after the namespace was made). It now
skips only for util-linux's whole message for the unshare system call itself
(``unshare: unshare failed: <strerror>`` of EPERM, EINVAL, ENOSPC or ENOSYS, an exit status, not a
signal); fake ``unshare`` scripts check the classifier (RED against the fifth round's probe: the
execute failure and an unrelated 'Invalid argument' were skipped). The spy test walks a root through
links of every kind too (``Base.link_heavy_root``: absolute and relative targets, a link to a link,
'..' after a link), so an accumulated path given only while a link is expanded fails it (it passed
the fifth round's spy test: a mutation copy that reads each link through its accumulated path).

Seventh round, second pass (a review of the round, N1): on a host that lets an unprivileged user
namespace be made but refuses its setup (the review named AppArmor's restriction of such namespaces;
not seen on this server), util-linux fails after unshare(2) with ``unshare: write failed
/proc/self/uid_map: <strerror>``, and the probe failed the bind-mount test there instead of skipping
it. It now also skips for that whole message with EPERM or EACCES for the namespace's own
``uid_map``, ``gid_map`` or ``setgroups`` (an exit status, not a signal); the same message with
another error, for another file or followed by another line, or a signal, still fails (fake
``unshare`` scripts; the new skip cases fail with the first pass's classifier; the cases of another
file and of another line were added after the second pass's review, whose classifier mutants that
took the message as a part of the output or took any file passed without them).
"""

from __future__ import annotations

import contextlib
import errno
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT
from qsentry.media import retention
from qsentry.media.retention import DAY_NS, RetentionSweeper

NOW = 1_795_651_200 * 1_000_000_000  # 2026-11-26T00:00:00Z
EID = "0190a1b2-0000-7000-8000-00000000b013"
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'
LOG = "qsentry.media.retention"
NOT_WALKED = "could not be walked"  # the INFO line of a sweep that removes no folder
C = "c" * 250  # one deep component (251 bytes with its slash)
DEEP = 17  # 17 of them: more than PATH_MAX (4096) below any base folder


def identity(path: Path | str) -> tuple[int, int]:
    st = os.stat(path)
    return st.st_dev, st.st_ino


def eio() -> OSError:
    return OSError(errno.EIO, os.strerror(errno.EIO))


def by_the_walk(frame) -> bool:
    """A system call made by the retention module itself (not through pathlib or os.path), outside the
    removal loop of ``_remove_empty_dirs``: a call of the walk to the root."""
    return frame.f_globals.get("__name__") == retention.__name__ and frame.f_code.co_name != "_remove_empty_dirs"


# The file-system functions of ``os``: those that take a path, a descriptor or follow_symlinks, and
# the descriptor calls a walk may make.
FS_CALLS = sorted({f.__name__ for f in os.supports_dir_fd | os.supports_fd | os.supports_follow_symlinks}
                  | {"open", "close", "fstat", "lstat", "stat", "readlink", "listdir", "scandir", "getcwd", "chdir",
                     "fchdir", "access", "replace", "dup", "lseek", "read", "pread", "write"})
UNAVAILABLE = (errno.EPERM, errno.EINVAL, errno.ENOSPC, errno.ENOSYS)  # unshare without a namespace here
UNSHARE_FAILED = "unshare: unshare failed: "  # util-linux's message when unshare(2) fails, then strerror
SETUP_WRITE_FAILED = "unshare: write failed "  # util-linux's message when a file of the setup cannot be written
SETUP_FILES = ("/proc/self/uid_map", "/proc/self/gid_map", "/proc/self/setgroups")  # the new namespace's own
SETUP_REFUSED = (errno.EPERM, errno.EACCES)  # a namespace that can be made but not set up here


def namespace_unavailable(probe: subprocess.CompletedProcess) -> bool:
    """``unshare -Urm true`` failed in the unshare system call itself with one of ``UNAVAILABLE``, or
    in the new namespace's own setup with one of ``SETUP_REFUSED``: its status is an exit status (not a
    signal) and its whole message is util-linux's ``unshare: unshare failed: <strerror>``, or
    ``unshare: write failed <file>: <strerror>`` for a file of ``SETUP_FILES`` (seventh round, second
    pass: a host may let the namespace be made and refuse its setup). Any other failure is not taken
    for a missing namespace (sixth round, X7: the fifth round skipped on any message that held one of
    those texts, also 'unshare: failed to execute true: Operation not permitted', after the namespace
    was made)."""
    messages = {UNSHARE_FAILED + os.strerror(c) for c in UNAVAILABLE}
    messages |= {f"{SETUP_WRITE_FAILED}{path}: {os.strerror(c)}" for path in SETUP_FILES for c in SETUP_REFUSED}
    return probe.returncode > 0 and probe.stderr.strip() in messages


@contextlib.contextmanager
def every_os_call(calls: list):
    """Record (function, path arguments, dir_fd) of every call of a file-system function of ``os``
    (``FS_CALLS``) while the block runs, from any caller (no frame filter: pathlib and ``os.path``
    call these functions too). Every argument that is a path (str, bytes or a path object) is
    converted with ``os.fspath`` (bytes decoded with ``os.fsdecode``)."""
    fspath, fsdecode = os.fspath, os.fsdecode
    with contextlib.ExitStack() as stack:
        for fn in FS_CALLS:
            real = getattr(os, fn, None)
            if real is None:
                continue

            def spy(*args, _fn=fn, _real=real, **kw):
                paths = [fsdecode(fspath(a)) for a in (*args, *kw.values()) if isinstance(a, (str, bytes, os.PathLike))]
                calls.append((_fn, paths, kw.get("dir_fd")))
                return _real(*args, **kw)

            stack.enter_context(mock.patch.object(os, fn, spy))
        yield


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name).resolve()
        self.m = self.make_root(self.base)
        (self.base / "srv").mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    @staticmethod
    def make_root(under: Path) -> Path:
        """``<under>/data/m``, the media root's real folder, with an empty hold file."""
        m = under / "data" / "m"
        m.mkdir(parents=True)
        os.chmod(m, 0o750)
        (m / "legal_hold.json").write_bytes(EMPTY_HOLD)
        return m

    @staticmethod
    def media(m: Path, rel: str, age_days: float) -> Path:
        f = m / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"evidence")
        os.utime(f, ns=(NOW - int(age_days * DAY_NS),) * 2)
        return f

    @staticmethod
    def sweeper(root: Path | str) -> RetentionSweeper:
        return RetentionSweeper(root, legal_hold_file=Path(root) / "legal_hold.json")

    def link_heavy_root(self) -> str:
        """A root through links of every kind that resolves to ``<m>`` (sixth round): a link to a link,
        an absolute target, '..' after a link, a link whose target is '..', a relative target with
        '..', and an absolute target that '/' is walked again for; it ends with ``cam01/..``."""
        lay = self.base / "lay"
        for d in ("a/b/c", "e/f"):
            (lay / d).mkdir(parents=True)
        (self.m / "cam01").mkdir(exist_ok=True)
        for name, target in {
            "to_abs": "abs",  # a link to a link
            "abs": f"{lay}/a/b",  # an absolute target
            "a/b/up": "..",  # a link whose target is '..'
            "a/rel": "../e/f",  # a relative target with '..'
            "e/f/home": f"{self.base}/data",  # an absolute target, '/' walked again
        }.items():
            os.symlink(target, lay / name)
        root = f"{lay}/to_abs/c/../up/rel/../f/home/m/cam01/.."
        self.assertEqual(identity(root), identity(self.m))
        return root

    def check_kept(self, root: Path | str) -> None:
        """The last expired file of cam01 goes, its emptied day folder too; cam01, which the root's
        way needs, stays; the next sweep still finds the root and deletes an expired file of cam02."""
        clip = self.media(self.m, f"cam01/20261001/{EID}_clip.mp4", 40)
        newer = self.media(self.m, f"cam02/20261120/{EID}_snapshot.jpg", 1)
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweeper(root).sweep(NOW)
        self.assertEqual((report.hold_error, report.hold_file_present, report.deleted), (None, True, 1))
        self.assertFalse(clip.exists())
        self.assertFalse(clip.parent.exists())  # its emptied day folder goes, as before
        self.assertTrue((self.m / "cam01").is_dir(), "retention removed a folder the root's way needs")
        self.assertTrue(os.path.isdir(root), "the root no longer resolves")
        older = self.media(self.m, f"cam02/20261001/{EID}_snapshot.jpg", 40)
        with self.assertNoLogs(LOG, "ERROR"):
            report = self.sweeper(root).sweep(NOW)
        self.assertEqual((report.hold_error, report.hold_file_present, report.deleted), (None, True, 1))
        self.assertFalse(older.exists())
        self.assertTrue(newer.exists())


class DeepWayTests(Base):
    def deep_root(self) -> str:
        """A root whose way passes a real folder deeper than PATH_MAX, reached through short links:
        ``<base>/deep/c.../c...`` (DEEP folders of 250 'c', made relative to their parent, so any
        TMPDIR works) holds ``x...`` (100 'x'); ``<base>/srv/l1 -> ../deep/c/c/c``, ``l2 -> l1/c/c/c``,
        ... reach it (each target far below the 1,024 bytes XFS allows); enough '..' lead back to
        ``<base>``, then ``data/m/cam01/..``: the kernel resolves the short root as written, while
        the absolute path of ``x...`` exceeds PATH_MAX."""
        fd = os.open(self.base, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for name in ["deep"] + [C] * DEEP + ["x" * 100]:
                os.mkdir(name, dir_fd=fd)
                nxt = os.open(name, os.O_RDONLY | os.O_DIRECTORY, dir_fd=fd)
                os.close(fd)
                fd = nxt
        finally:
            os.close(fd)
        groups = [3] * (DEEP // 3) + ([DEEP % 3] if DEEP % 3 else [])
        prev = "../deep"
        for i, size in enumerate(groups, 1):
            (self.base / "srv" / f"l{i}").symlink_to("/".join([prev] + [C] * size))
            prev = f"l{i}"
        ups = 1 + DEEP + 1  # out of x..., out of the DEEP folders, out of deep
        root = f"{self.base}/srv/{prev}/{'x' * 100}/" + "../" * ups + "data/m/cam01/.."
        self.assertGreater(len(str(self.base)) + len("/deep") + DEEP * 251 + 101, 4096)
        self.assertLess(len(root), 4096)
        return root

    def test_a_way_deeper_than_path_max_keeps_the_folder_it_needs(self):  # RED: cam01 removed
        (self.m / "cam01").mkdir()
        root = self.deep_root()
        self.assertEqual(identity(root), identity(self.m))  # the kernel resolves the root as written
        self.check_kept(root)
        shutil.rmtree(self.base / "deep")  # works by descriptors: deeper than PATH_MAX is fine
        self.assertFalse(os.path.lexists(self.base / "deep"))


class TransientErrorTests(Base):
    def test_a_transient_error_on_the_way_removes_no_folder(self):  # RED: cam01 removed, the root lost
        for step in ("lstat", "open"):
            with self.subTest(step):
                m = self.make_root(self.base / step)
                root = f"{m}/cam01/.."  # the T5 spelling: the kernel needs <m>/cam01
                clip = self.media(m, f"cam01/20261001/{EID}_clip.mp4", 40)
                real = getattr(os, step)
                hit = []

                def once(name, *args, _real=real, **kw):
                    # the walk's call for the component 'data' fails once (EIO): a disk hiccup
                    if not hit and by_the_walk(sys._getframe(1)) and os.fspath(name).rsplit("/", 1)[-1] == "data":
                        hit.append(step)
                        raise eio()
                    return _real(name, *args, **kw)

                with mock.patch.object(os, step, once), self.assertLogs(LOG, "INFO") as cm:
                    report = self.sweeper(root).sweep(NOW)
                self.assertEqual(hit, [step])
                self.assertEqual((report.hold_error, report.deleted, report.errors), (None, 1, 0))
                self.assertFalse(clip.exists())  # the expired file is deleted and recorded as before
                self.assertEqual(len((m / "destruction_log.jsonl").read_bytes().splitlines()), 1)
                self.assertTrue(clip.parent.is_dir(), "a folder was removed although the way was not walked")
                self.assertTrue((m / "cam01").is_dir())
                self.assertTrue(os.path.isdir(root), "the root no longer resolves")
                lines = [line for line in cm.output if NOT_WALKED in line]
                self.assertEqual(len(lines), 1, cm.output)
                self.assertTrue(lines[0].startswith(f"INFO:{LOG}:"), lines[0])
                # the next sweep, without the error, removes what it empties as usual; the day folder
                # the first one left is not revisited
                later = self.media(m, f"cam01/20261002/{EID}_clip.mp4", 40)
                with self.assertNoLogs(LOG, "ERROR"):
                    report = self.sweeper(root).sweep(NOW)
                self.assertEqual((report.hold_error, report.deleted), (None, 1))
                self.assertFalse(later.parent.exists())
                self.assertTrue((m / "cam01").is_dir())
                self.assertTrue(clip.parent.is_dir())
                self.assertTrue(os.path.isdir(root))


BIND_SCRIPT = """import sys; sys.modules.setdefault('openvino.tools.ovc', None)
import json, os
from pathlib import Path
from qsentry.media.retention import RetentionSweeper
base, now = Path(sys.argv[1]), int(sys.argv[2])
m = base / "data" / "m"
root = f"{base}/alias/cam01/../../data/m"
out = {"alias": os.stat(base / "alias" / "cam01").st_ino == os.stat(m / "cam01").st_ino,
       "resolves": os.path.isdir(root)}
for n in (1, 2):
    r = RetentionSweeper(root, legal_hold_file=Path(root) / "legal_hold.json").sweep(now)
    out[f"sweep{n}"] = [r.deleted, r.hold_error, (m / "cam01").is_dir(), os.path.isdir(root)]
    if n == 1:  # one more expired file of another channel for the second sweep
        f = m / "cam02" / "20261001" / sys.argv[3]
        f.parent.mkdir(parents=True)
        f.write_bytes(b"old")
        os.utime(f, ns=(now - 40 * 86_400 * 10**9,) * 2)
print(json.dumps(out))
"""


class BindMountTests(Base):
    def unshare_or_skip(self) -> str:
        """The path of ``unshare``. The test skips only when a user and mount namespace cannot be made
        here at all: no ``unshare``, or ``unshare -Urm true`` failing in the unshare system call with
        EPERM, EINVAL, ENOSPC or ENOSYS (no user namespaces, or none left), or in the new namespace's
        own setup with EPERM or EACCES (made but not set up: ``namespace_unavailable``). Any other
        failure fails the test (fifth round, W6; sixth round, X7; seventh round)."""
        unshare = shutil.which("unshare")
        if unshare is None:
            self.skipTest("unshare is not installed")
        probe = subprocess.run([unshare, "-Urm", "true"], capture_output=True, text=True, timeout=60,
                               env={**os.environ, "LC_ALL": "C"})  # its messages as os.strerror gives them
        if probe.returncode != 0:
            if namespace_unavailable(probe):
                self.skipTest(f"no user and mount namespace here: {probe.stderr.strip()[:200]}")
            self.fail(f"unshare -Urm true failed (status {probe.returncode}): {probe.stderr.strip()[:200]}")
        return unshare

    def test_the_probe_skips_only_when_the_namespace_cannot_be_made(self):  # RED: two of these skipped
        # A fake ``unshare`` first in PATH answers the probe: util-linux's message for each of the four
        # errors of unshare(2) skips; a failure after the namespace was made (executing 'true'), an
        # unrelated message holding one of those texts, or a signal fails the test (sixth round, X7).
        folder = self.base / "fake_bin"
        folder.mkdir()
        fake = folder / "unshare"
        cases = [(f"unshare(2) {errno.errorcode[code]}", f"echo '{UNSHARE_FAILED}{os.strerror(code)}' >&2; exit 1",
                  "skip") for code in UNAVAILABLE]
        cases += [("executing true", "echo 'unshare: failed to execute true: Operation not permitted' >&2; exit 1",
                   "fail"),
                  ("an unrelated 'Invalid argument'", "echo 'sh: setup: Invalid argument' >&2; exit 1", "fail"),
                  ("a signal", "kill -KILL $$", "fail"),
                  ("a namespace", "exit 0", "pass")]
        # Seventh round, second pass: util-linux's message for the new namespace's own setup refused
        # (the write of a map or setgroups with EPERM or EACCES: the namespace was made but cannot be
        # set up) skips; the same message with another error, for another file, followed by another
        # line, or ended by a signal, fails.
        def setup_failed(path: str, code: int, end: str = "exit 1") -> str:
            return f"echo '{SETUP_WRITE_FAILED}{path}: {os.strerror(code)}' >&2; {end}"

        cases += [(f"setup {path} {errno.errorcode[code]}", setup_failed(path, code), "skip")
                  for path in SETUP_FILES for code in SETUP_REFUSED]
        cases += [(f"setup {path} EINVAL", setup_failed(path, errno.EINVAL), "fail") for path in SETUP_FILES]
        cases += [("setup /proc/self/uid_map EIO", setup_failed("/proc/self/uid_map", errno.EIO), "fail"),
                  ("setup refused, then a signal",
                   setup_failed("/proc/self/uid_map", errno.EPERM, "kill -KILL $$"), "fail"),
                  ("setup of another file refused", setup_failed("/proc/self/projid_map", errno.EPERM), "fail"),
                  ("setup refused, then another line",
                   setup_failed("/proc/self/uid_map", errno.EPERM, "echo 'unshare: more' >&2; exit 1"), "fail")]
        for label, script, expected in cases:
            with self.subTest(label):
                fake.write_text(f"#!/bin/sh\n{script}\n")
                fake.chmod(0o755)
                with mock.patch.dict(os.environ, {"PATH": str(folder)}):
                    try:
                        self.assertEqual(self.unshare_or_skip(), str(fake))
                        outcome = "pass"
                    except unittest.SkipTest:
                        outcome = "skip"
                    except self.failureException:
                        outcome = "fail"
                self.assertEqual(outcome, expected)

    def namespace(self, unshare: str, *command: str) -> subprocess.CompletedProcess:
        """``command`` after a bind mount of ``<m>`` at ``<base>/alias`` in a new user and mount
        namespace (``unshare -Urm``: no privileges needed; the mount ends with the process). A
        failing ``mount --bind`` ends the shell with its status (the caller requires 0)."""
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
               "CUDA_VISIBLE_DEVICES": "", "ORT_DISABLE_TELEMETRY": "1"}
        return subprocess.run([unshare, "-Urm", "sh", "-c", 'mount --bind "$1" "$2" && shift 2 && exec "$@"',
                               "sh", str(self.m), str(self.base / "alias"), *command],
                              capture_output=True, text=True, timeout=120, env=env, cwd=ROOT)

    def test_a_folder_reached_through_a_bind_mount_is_kept(self):  # RED: cam01 removed, the root lost
        (self.base / "alias").mkdir()
        unshare = self.unshare_or_skip()
        clip = self.media(self.m, f"cam01/20261001/{EID}_clip.mp4", 40)
        done = self.namespace(unshare, sys.executable, "-B", "-c", BIND_SCRIPT, str(self.base), str(NOW),
                              f"{EID}_snapshot.jpg")
        self.assertEqual(done.returncode, 0, done.stderr)  # a failing mount or setup fails here
        out = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual((out["alias"], out["resolves"]), (True, True))  # one folder, two paths
        # sweep 1 deletes the clip and removes its day folder, but keeps <m>/cam01: the root's way
        # passes it as <base>/alias/cam01; sweep 2 still finds the root
        self.assertEqual(out["sweep1"], [1, None, True, True])
        self.assertEqual(out["sweep2"], [1, None, True, True])
        self.assertFalse(clip.parent.exists())
        self.assertTrue((self.m / "cam01").is_dir())
        self.assertFalse((self.m / "cam02").exists())  # an ordinary emptied channel folder goes
        self.assertEqual(os.listdir(self.base / "alias"), [])  # the mount ended with its namespace


class IdentityTests(Base):
    def test_a_folder_whose_identity_is_on_the_way_is_kept(self):  # RED: kept by path only
        # An ordinary root; the walk says that <m>/cam01 is on the way (another path of it, as through
        # a bind mount): the sweep keeps it, although no path of the spelled way names it.
        clip = self.media(self.m, f"cam01/20261001/{EID}_clip.mp4", 40)
        walk = mock.Mock(return_value=({identity(self.m), identity(self.m / "cam01")}, True))
        with mock.patch.object(retention, "_walk_the_way", walk, create=True), self.assertNoLogs(LOG, "ERROR"):
            report = self.sweeper(self.m).sweep(NOW)
        self.assertEqual((report.hold_error, report.deleted), (None, 1))
        walk.assert_called_once_with(self.m)
        self.assertFalse(clip.exists())
        self.assertFalse(clip.parent.exists())  # the day folder is not on the way: removed
        self.assertTrue((self.m / "cam01").is_dir(), "a folder whose identity is on the way was removed")


class WalkTests(Base):
    def deep_m(self, depth: int) -> Path:
        root = self.m.joinpath(*["d"] * depth)
        root.mkdir(parents=True, exist_ok=True)
        return root

    def test_every_call_of_the_walk_names_one_component(self):  # RED: the accumulated path each time
        # Fifth round (W6): the spy records every os call during a direct call of the walk, from any
        # caller, and converts every path argument with os.fspath (an accumulated Path or bytes path
        # given with dir_fd is caught too). Sixth round (the review's note on this test): a root
        # through links of every kind as well, so that an accumulated path given only while a link is
        # expanded (to os.readlink or os.lstat) is caught; the plain deep roots never expand a link.
        with self.subTest("links of every kind"):
            root = self.link_heavy_root()
            calls = []
            with every_os_call(calls):
                way, complete = retention._walk_the_way(root)
            self.assertIs(complete, True)
            self.assertEqual([(fn, p) for fn, paths, _ in calls for p in paths if "/" in p and p != "/"],
                             [("stat", root)])
            self.assertEqual([(fn, paths) for fn, paths, at in calls if fn in ("lstat", "readlink") and at is None],
                             [])
            self.assertEqual(len([fn for fn, _, _ in calls if fn == "readlink"]), 5)  # each link expanded once
        counts = {}
        for depth in (100, 200):
            root = self.deep_m(depth)
            day = root / "cam01" / "20261001"
            day.mkdir(parents=True)
            calls = []
            with every_os_call(calls):
                way, complete = retention._walk_the_way(root)
            self.assertIs(complete, True)
            # Each call gets one component relative to a folder's descriptor (or '/' or '.' to start
            # from, or a descriptor); only the final comparison stats the root as written, once.
            many = [(fn, p) for fn, paths, _ in calls for p in paths if "/" in p and p != "/"]
            self.assertEqual(many, [("stat", str(root))])
            relative = [(fn, paths) for fn, paths, at in calls if fn in ("lstat", "readlink") and at is None]
            self.assertEqual(relative, [])
            counts[depth] = len(calls)
            self.sweeper(root)._remove_empty_dirs({day})
            self.assertFalse((root / "cam01").exists())  # the emptied folders went
            self.assertTrue(root.is_dir())
        self.assertLess(counts[200], 6 * 200, counts)
        self.assertLessEqual(counts[200] - counts[100], 5 * 100, counts)  # a constant number per component

    def test_dotdot_records_the_parent_folders_identity(self):  # RED (the third round's review, N4)
        cwd = os.getcwd()
        os.chdir(self.base / "data")
        try:
            for path in ("..", "m/../..", "m/cam01/../../.."):
                if "cam01" in path:
                    (self.m / "cam01").mkdir(exist_ok=True)
                way, complete = retention._walk_the_way(path)
                self.assertTrue(complete, path)
                self.assertIn(identity(self.base), way, path)  # where '..' led: the parent folder
                self.assertIn(identity(self.base / "data"), way, path)  # the start: the current folder
        finally:
            os.chdir(cwd)

    def test_the_walk_says_whether_it_reached_the_root(self):  # RED
        srv = self.base / "srv"
        (srv / "loop").symlink_to("loop")
        (srv / "file").write_bytes(b"x")
        (srv / "abs").symlink_to(f"{self.m}/cam01/..")
        (self.m / "cam01").mkdir()
        chain = self.m
        for i in range(41):  # 41 links in a row, each to the one before: more than the kernel follows
            (srv / f"l{i}").symlink_to(chain)
            chain = srv / f"l{i}"
        cases = {
            "a plain root": (self.m, True),
            "an absolute link target": (srv / "abs", True),
            "40 links": (srv / "l39", True),
            "41 links": (srv / "l40", False),
            "a link loop": (srv / "loop" / "m", False),
            "a missing folder": (srv / "gone" / "m", False),
            "a file on the way": (srv / "file" / "m", False),
            "a NUL in the path": (Path(f"{self.base}/da\0ta/m"), False),
        }
        for label, (path, complete) in cases.items():
            with self.subTest(label):
                way, done = retention._walk_the_way(path)  # never raises
                self.assertIs(done, complete)
                self.assertIn(identity("/"), way)  # the start
                if complete:
                    self.assertIn(identity(self.m), way)
                else:
                    self.assertNotIn(identity(self.m), way)
        way, _ = retention._walk_the_way(srv / "abs")
        self.assertIn(identity(self.m / "cam01"), way)  # inside the link's target

    def test_the_walk_closes_every_descriptor(self):  # RED
        srv = self.base / "srv"
        (srv / "loop").symlink_to("loop")
        (srv / "up").symlink_to("..")
        paths = [self.m, srv / "up" / "data" / "m", srv / "loop" / "m", srv / "gone" / "m"]
        fds = lambda: len(os.listdir("/proc/self/fd"))  # noqa: E731
        before = fds()
        for _ in range(200):
            for path in paths:
                retention._walk_the_way(path)
        self.assertEqual(fds(), before)
        # at most two descriptors of the walk are open at a time (the folder and the next one)
        live, peak = set(), [0]
        real_open, real_close = os.open, os.close

        def opening(*args, **kw):
            fd = real_open(*args, **kw)
            if by_the_walk(sys._getframe(1)):
                live.add(fd)
                peak[0] = max(peak[0], len(live))
            return fd

        def closing(fd):
            live.discard(fd)
            return real_close(fd)

        with mock.patch.object(os, "open", opening), mock.patch.object(os, "close", closing):
            for path in paths:
                retention._walk_the_way(path)
        self.assertEqual(live, set())
        self.assertEqual(peak[0], 2)


class PinTests(Base):
    def chain(self, target: str, n: int) -> Path:
        """``<base>/srv/l0 -> target``, ``l1 -> l0``, ...: the last of ``n`` links."""
        prev = target
        for i in range(n):
            link = self.base / "srv" / f"l{i}"
            link.symlink_to(prev)
            prev = str(link)
        return Path(prev)

    def test_a_root_behind_40_links_keeps_its_folder_and_one_behind_41_is_not_found(self):  # pin
        (self.m / "cam01").mkdir()
        last = self.chain(f"{self.m}/cam01/..", 41)
        with self.subTest("40 links"):
            self.check_kept(self.base / "srv" / "l39")  # inside the last link's target: <m>/cam01
        with self.subTest("41 links"):  # the kernel gives up (ELOOP): no root, nothing touched
            clip = self.media(self.m, f"cam01/20261003/{EID}_clip.mp4", 40)
            self.assertFalse(os.path.isdir(last))
            report = self.sweeper(last).sweep(NOW)
            self.assertEqual((report.deleted, report.hold_error, report.scanned), (0, None, 0))
            self.assertTrue(clip.exists())


if __name__ == "__main__":
    unittest.main()
