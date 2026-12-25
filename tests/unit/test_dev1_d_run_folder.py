"""Dev batch 1, lane D: the run folder of the ingest workers (review of fix round 3).

* D1 (R2): the pipeline derives its run folder from the output folder it already resolved
  (``Pipeline.out_dir``, passed to ``AppConfig.run_folder``). A relative ``output.dir`` through a
  link that a deployment switches during start-up no longer moves the run folder away from the
  folder the media-root check tested, for example into the media root of the new target (made
  there as the run folder, it would never get its empty ``legal_hold.json``).
* D2 (R1): parsing the configuration never calls ``tempfile.gettempdir()``, which keeps its first
  pick for the whole process: a TMPDIR that the start makes (here as the status folder) is still the
  fallback's temporary folder when the pipeline plans the run folder. The media-root check tests
  the fallback in every folder ``gettempdir`` could pick (``AppConfig.run_folders``).

The tests do not depend on the length of the environment's temporary folder (R3): where a socket
path limit would decide the layout for them, the limit is raised for that test.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
# Imported before any test patches qsentry.common.config.SUN_PATH_MAX: app binds the limit when it
# is first imported, and a first import under the patch would keep the raised limit for good.
import qsentry.app  # noqa: E402,F401
from qsentry.common.config import ConfigError, parse_config  # noqa: E402

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")
SUN_PATH_MAX = 107  # bytes of a Unix socket path
RAISED = 4096  # a socket path limit no path of these tests reaches


def raw_config(*, output: dict, media: dict | None = None, pipeline: dict | None = None) -> dict:
    raw: dict = {"pipeline": {"mode": "video", **(pipeline or {})}, "output": output,
                 "channels": [{"id": "c0", "url": CLIP, "pacing": "asap"}]}
    if media is not None:
        raw["media"] = media
    return raw


def fallback_name(run_dir: Path) -> str:
    """The name of the fallback run folder for the default run folder ``run_dir`` (resolved)."""
    return f"qsentry-{os.getuid()}-{hashlib.sha256(str(run_dir).encode()).hexdigest()[:12]}"


def sock_len(folder: Path) -> int:
    return len(os.fsencode(str(folder / "infer.sock")))


def plan(cfg, out_dir: Path) -> SimpleNamespace:
    """``Pipeline._plan_run_dir`` without the model: the run folder of a pipeline whose output folder
    (``Pipeline.out_dir``) is ``out_dir``. Makes the run folder, as the start does."""
    from qsentry.app import Pipeline

    ns = SimpleNamespace(cfg=cfg, out_dir=out_dir)
    Pipeline._plan_run_dir(ns)
    return ns


class ResolvedOutputFolderTests(unittest.TestCase):
    """D1 (R2): one resolution of a relative output.dir decides the output and the run folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="qsd1")
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name).resolve()

    def link(self, target: Path) -> None:
        """Point the link 'current' at ``target`` in one rename (as a deployment switches it)."""
        new = self.d / "current.new"
        new.symlink_to(target)
        os.replace(new, self.d / "current")

    def test_a_link_switched_after_the_output_folder_was_resolved_keeps_the_run_folder(self):
        a, b = self.d / "a", self.d / "b"
        a.mkdir()
        b.mkdir()
        self.link(a)
        # The default <output.dir>/run below the test's temporary folder whatever its length (R3).
        with mock.patch("qsentry.common.config.SUN_PATH_MAX", RAISED), mock.patch("qsentry.app._SUN_PATH_MAX", RAISED):
            cfg = parse_config(raw_config(output={"dir": "current"}, media={"dir": str(b / "run")},
                                          pipeline={"ingest_workers": 1}), self.d)  # the check tests a/run
            out_dir = cfg.resolve(cfg.output.dir)  # Pipeline.out_dir
            self.assertEqual(out_dir, a)
            self.link(b)  # after Pipeline.out_dir was set, before the run folder is planned
            ns = plan(cfg, out_dir)
            self.assertEqual(ns.run_dir, a / "run")
            self.assertTrue((a / "run").is_dir())
            self.assertFalse(os.path.lexists(b / "run"), "the media root was made as the run folder")
            self.assertEqual(cfg.run_folder(out_dir), (a / "run", False))
            self.assertEqual(cfg.run_folder(), (b / "run", False))  # without out_dir: output.dir resolved now

    def test_the_fallback_name_comes_from_the_resolved_output_folder(self):
        # Too deep for a Unix socket path: the fallback's name is the hash of <output.dir>/run of the
        # output folder the pipeline resolved, not of the link's new target.
        a, b, temp = self.d / ("a" * 100), self.d / ("b" * 100), self.d / "t"
        for folder in (a, b, temp):
            folder.mkdir()
        self.link(a)
        with mock.patch.object(tempfile, "tempdir", str(temp)), mock.patch("qsentry.app._SUN_PATH_MAX", RAISED):
            cfg = parse_config(raw_config(output={"dir": "current"}, pipeline={"ingest_workers": 1}), self.d)
            out_dir = cfg.resolve(cfg.output.dir)
            self.link(b)
            ns = plan(cfg, out_dir)
            self.assertEqual(ns.run_dir, temp / fallback_name(a / "run"))
            self.assertFalse(os.path.lexists(temp / fallback_name(b / "run")))
            self.assertEqual(cfg.run_folder(out_dir), (temp / fallback_name(a / "run"), True))


class TempFolderChoiceTests(unittest.TestCase):
    """D2 (R1): the temporary folder of the fallback is chosen when the pipeline plans the run
    folder, never while the configuration is parsed; the media-root check covers every folder the
    fallback could be put in."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="qsd2")
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name).resolve()
        self.deep = self.d / ("d" * 100) / "out"  # its <output.dir>/run socket path is always too long
        self.name = fallback_name((self.deep / "run").resolve())
        # A process that has not chosen its temporary folder yet, with this test's TMPDIR, TEMP and TMP
        # (both restored afterwards; cleanups run last in, first out: before the folder is removed).
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(tempfile, "tempdir", None))
        stack.enter_context(mock.patch.dict(os.environ))
        for key in ("TMPDIR", "TEMP", "TMP"):
            os.environ.pop(key, None)

    def raw(self, media_dir: Path | None = None, workers: int = 1, **output) -> dict:
        return raw_config(output={"dir": str(self.deep), **output},
                          media=None if media_dir is None else {"dir": str(media_dir)},
                          pipeline={"ingest_workers": workers})

    def test_parsing_never_chooses_the_temporary_folder(self):
        os.environ["TMPDIR"] = str(self.d / "state")  # missing while the configuration is parsed
        parse_config(self.raw(status_path=str(self.d / "state" / "status.json")), ROOT)
        self.assertIsNone(tempfile.tempdir, "parse_config chose the temporary folder for the whole process")

    def r1_layout(self) -> tuple[Path, Path, object]:
        """Review point R1: TMPDIR is missing while the configuration is parsed and is made at start as the
        status folder; TEMP names an existing folder too long for the fallback's socket path."""
        state, long_temp = self.d / "state", self.d / ("t" * 100)
        long_temp.mkdir()
        self.assertGreater(sock_len(long_temp / self.name), SUN_PATH_MAX)
        os.environ.update(TMPDIR=str(state), TEMP=str(long_temp))
        cfg = parse_config(self.raw(status_path=str(state / "status.json")), ROOT)
        from qsentry.app import _checked_folder

        out_dir = cfg.resolve(cfg.output.dir)
        _checked_folder(out_dir, "output folder")  # what Pipeline.__init__ makes before the run folder
        _checked_folder(state, "status folder")
        return state, out_dir, cfg

    def test_a_tmpdir_made_at_start_holds_the_fallback(self):
        state, out_dir, cfg = self.r1_layout()
        # The folder chosen, whatever the length of the test's temporary folder (R3).
        with mock.patch("qsentry.app._SUN_PATH_MAX", RAISED):
            ns = plan(cfg, out_dir)
        self.assertEqual(ns.run_dir, state / self.name)
        self.assertEqual(tempfile.gettempdir(), str(state))  # chosen when the run folder was planned

    def test_a_tmpdir_made_at_start_keeps_a_socket_path_that_fits(self):
        # The failure review point R1 describes: the socket path in TEMP is refused, the one in TMPDIR fits.
        if sock_len(self.d / "state" / self.name) > SUN_PATH_MAX:
            self.skipTest(f"TMPDIR too long for this test: {self.d / 'state' / self.name / 'infer.sock'} is longer "
                          f"than {SUN_PATH_MAX} bytes (use a shorter TMPDIR)")
        state, out_dir, cfg = self.r1_layout()
        ns = plan(cfg, out_dir)
        self.assertEqual(ns.run_dir, state / self.name)

    def test_the_media_root_check_tests_every_folder_gettempdir_could_pick(self):
        t1, t2, t3 = self.d / "t1", self.d / "t2", self.d / "t3"
        t2.mkdir()
        t3.mkdir()
        os.environ.update(TMPDIR=str(t1), TEMP=str(t2), TMP=str(t3))  # t1 is missing now; the start may make it
        for media_dir, folder in ((t1, t1 / self.name), (t2, t2 / self.name), (t3, t3 / self.name),
                                  (t1 / self.name, t1 / self.name), (t3 / self.name, t3 / self.name)):
            with self.subTest(media_dir=media_dir):
                with self.assertRaises(ConfigError) as ctx:
                    parse_config(self.raw(media_dir), ROOT)
                self.assertIn(f"media.dir: the media root {media_dir} is the run folder {folder} or a folder above "
                              f"it", str(ctx.exception))
        parse_config(self.raw(self.d / "media"), ROOT)  # a folder of its own
        parse_config(self.raw(t1, workers=0), ROOT)  # no ingest workers, no run folder
        self.assertIsNone(tempfile.tempdir)

    def test_a_temporary_folder_already_chosen_is_the_only_candidate(self):
        chosen, other = self.d / "chosen", self.d / "other"
        chosen.mkdir()
        other.mkdir()
        os.environ["TMPDIR"] = str(other)
        tempfile.tempdir = str(chosen)  # gettempdir() returns it as it is (restored after the test)
        with self.assertRaises(ConfigError) as ctx:
            parse_config(self.raw(chosen), ROOT)
        self.assertIn(f"is the run folder {chosen / self.name} or a folder above it", str(ctx.exception))
        parse_config(self.raw(other), ROOT)  # never picked in this process
        self.assertEqual(tempfile.gettempdir(), str(chosen))

    def test_the_folder_the_pipeline_picks_is_one_of_the_checked_ones(self):
        from qsentry.common.config import temp_folder_candidates

        t1, t2 = self.d / "t1", self.d / "t2"
        t2.mkdir()
        os.environ.update(TMPDIR=str(t1), TEMP=str(t2), TMP="")  # an empty variable is skipped
        expected = [str(t1), str(t2), "/tmp", "/var/tmp", "/usr/tmp", os.getcwd()]
        self.assertEqual(temp_folder_candidates(), list(dict.fromkeys(expected)))  # each folder once
        os.environ["TMP"] = "rel"  # made absolute against the current folder, as gettempdir does
        self.assertEqual(temp_folder_candidates()[2], os.path.join(os.getcwd(), "rel"))
        os.environ["TMP"] = str(t1)  # named twice: listed once
        self.assertEqual(temp_folder_candidates()[:3], [str(t1), str(t2), "/tmp"])
        cfg = parse_config(self.raw(), ROOT)
        out_dir = cfg.resolve(cfg.output.dir)
        checked = cfg.run_folders(out_dir)
        self.assertEqual(checked, [Path(c) / self.name for c in temp_folder_candidates()])
        used, fallback = cfg.run_folder(out_dir)  # gettempdir() now: t1 is missing, so t2
        self.assertEqual((used, fallback), (t2 / self.name, True))
        self.assertIn(used, checked)
        self.assertEqual(temp_folder_candidates(), [str(t2)])  # chosen: gettempdir() returns it from now on
        self.assertEqual(cfg.run_folders(out_dir), [used])

    def test_configured_and_default_run_folders_are_one_candidate(self):
        run = self.d / "run"
        cfg = parse_config(raw_config(output={"dir": str(self.deep)}, pipeline={"ingest_workers": 1,
                                                                                "run_dir": str(run)}), ROOT)
        self.assertEqual(cfg.run_folders(), [run])
        self.assertEqual(cfg.run_folder(), (run, False))
        with mock.patch("qsentry.common.config.SUN_PATH_MAX", RAISED):  # the default <output.dir>/run fits
            cfg = parse_config(self.raw(), ROOT)
            self.assertEqual(cfg.run_folders(), [(self.deep / "run").resolve()])
            self.assertEqual(cfg.run_folder(), ((self.deep / "run").resolve(), False))
        self.assertIsNone(tempfile.tempdir)


if __name__ == "__main__":
    unittest.main()
