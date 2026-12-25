"""The run folder the pipeline chooses is checked against the media root when it is chosen (finding
S3 of the review of dev batch 1; fix round).

Parsing never chooses the temporary folder of the fallback run folder (``tempfile.gettempdir()``
keeps its first pick for the whole process), so the media-root check tests the fallback in every
folder ``gettempdir`` could pick (``AppConfig.run_folders``). That list is made from the environment
at parsing: TMPDIR, TEMP and TMP, and the current folder (a relative TMPDIR is made absolute against
it). An application that builds the pipeline later in another current folder, or with another
TMPDIR, made the pipeline choose a folder that was never checked: with the media root there, the
pipeline made the media root as its private run folder (0700, no ``legal_hold.json``), and every
later sweep reported ``hold_error``. ``Pipeline._plan_run_dir`` now checks the folder it chose
(configured, default or fallback) by the rule the parsing check uses
(``common.config.media_root_conflict``: the media root is that folder or a folder above it, or is
passed through on its written path) and raises ``RunDirError`` (a ConfigError: exit 2) before the
run folder, the media root or a segment is made (in the pipeline the output and status folders exist
by then; these tests run the planning alone, so nothing at all is made).

Tests marked RED failed on the integrated tree of dev batch 1; the pins hold what must not change.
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
# Imported before any test patches a socket path limit (app binds it when it is first imported).
import qsentry.app  # noqa: E402,F401
from qsentry.app import Pipeline, RunDirError  # noqa: E402
from qsentry.common.config import ConfigError, parse_config  # noqa: E402

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")
RAISED = 4096  # a socket path limit no path of these tests reaches (R3: independent of TMPDIR's length)


def fallback_name(run_dir: Path) -> str:
    return f"qsentry-{os.getuid()}-{hashlib.sha256(str(run_dir).encode()).hexdigest()[:12]}"


def raw_config(out_dir: Path, media_dir: Path | None, **pipeline) -> dict:
    raw: dict = {"pipeline": {"mode": "video", "ingest_workers": 1, **pipeline}, "output": {"dir": str(out_dir)},
                 "channels": [{"id": "c0", "url": CLIP, "pacing": "asap"}]}
    if media_dir is not None:
        raw["media"] = {"dir": str(media_dir)}
    return raw


class PlannedRunFolderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="qsf")
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name).resolve()
        self.deep = self.d / ("d" * 100) / "out"  # its <output.dir>/run socket path is always too long
        self.name = fallback_name((self.deep / "run").resolve())
        self.a, self.b = self.d / "a", self.d / "b"
        self.a.mkdir()
        self.b.mkdir()
        # A process that has not chosen its temporary folder yet, with this test's TMPDIR, TEMP, TMP
        # and current folder (all restored afterwards, before the folder is removed).
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.object(tempfile, "tempdir", None))
        stack.enter_context(mock.patch.dict(os.environ))
        stack.callback(os.chdir, os.getcwd())
        for key in ("TMPDIR", "TEMP", "TMP"):
            os.environ.pop(key, None)

    def tree(self) -> list[str]:
        return sorted(str(p.relative_to(self.d)) for p in self.d.rglob("*"))

    def plan(self, cfg) -> SimpleNamespace:
        """``Pipeline._plan_run_dir`` without the model, for the output folder the pipeline resolved."""
        ns = SimpleNamespace(cfg=cfg, out_dir=cfg.resolve(cfg.output.dir))
        with mock.patch("qsentry.app._SUN_PATH_MAX", RAISED):
            Pipeline._plan_run_dir(ns)
        return ns

    def assert_refused_before_anything_is_made(self, cfg, media_root: Path) -> None:
        before = self.tree()
        with self.assertRaises(RunDirError) as cm:
            self.plan(cfg)
        self.assertIsInstance(cm.exception, ConfigError)  # 'config error: ...' and exit 2 in run and bench
        text = str(cm.exception)
        self.assertIn(f"media.dir: the media root {media_root} is the run folder {media_root} or a folder above it",
                      text)
        self.assertIn("pipeline.run_dir", text)
        self.assertFalse(os.path.lexists(media_root), "the media root was made as the run folder")
        self.assertEqual(self.tree(), before)  # nothing made

    def test_tmpdir_changed_between_parsing_and_planning(self):  # RED: the media root became the run folder
        os.environ["TMPDIR"] = str(self.a)
        media_root = self.b / self.name
        cfg = parse_config(raw_config(self.deep, media_root), ROOT)  # tests a/<name>, /tmp/<name>, ...
        os.environ["TMPDIR"] = str(self.b)  # an embedding application changes it before building the pipeline
        self.assert_refused_before_anything_is_made(cfg, media_root)

    def test_current_folder_changed_between_parsing_and_planning(self):  # RED: the media root became the run folder
        (self.a / "scratch").mkdir()
        (self.b / "scratch").mkdir()
        os.environ["TMPDIR"] = "scratch"  # relative: made absolute against the current folder
        os.chdir(self.a)
        media_root = self.b / "scratch" / self.name
        cfg = parse_config(raw_config(self.deep, media_root), ROOT)  # tests a/scratch/<name>, a/<name>, ...
        os.chdir(self.b)  # an embedding application changes its current folder before building the pipeline
        self.assert_refused_before_anything_is_made(cfg, media_root)

    def test_a_media_root_above_the_chosen_run_folder_is_refused(self):  # RED
        # The fallback of the new TMPDIR lies below the media root (here the root is TMPDIR itself).
        os.environ["TMPDIR"] = str(self.a)
        cfg = parse_config(raw_config(self.deep, self.b), ROOT)
        os.environ["TMPDIR"] = str(self.b)
        before = self.tree()
        with self.assertRaises(RunDirError) as cm:
            self.plan(cfg)
        self.assertIn(f"media.dir: the media root {self.b} is the run folder {self.b / self.name} or a folder above "
                      f"it", str(cm.exception))
        self.assertEqual(self.tree(), before)

    def test_the_planning_check_is_the_parsing_check(self):  # RED: one rule, the same message
        os.environ["TMPDIR"] = str(self.b)
        with self.assertRaises(ConfigError) as parsed:  # chosen folder known at parsing: refused there
            parse_config(raw_config(self.deep, self.b / self.name), ROOT)
        os.environ["TMPDIR"] = str(self.a)
        cfg = parse_config(raw_config(self.deep, self.b / self.name), ROOT)
        os.environ["TMPDIR"] = str(self.b)
        with self.assertRaises(RunDirError) as planned:
            self.plan(cfg)
        self.assertTrue(str(planned.exception).startswith(str(parsed.exception)), (planned.exception, parsed.exception))

    def test_an_unchanged_environment_plans_as_before(self):  # pin
        os.environ["TMPDIR"] = str(self.a)
        cfg = parse_config(raw_config(self.deep, self.b / self.name), ROOT)  # a media root of its own
        ns = self.plan(cfg)
        self.assertEqual(ns.run_dir, self.a / self.name)
        self.assertTrue(ns.run_dir.is_dir())
        self.assertFalse(os.path.lexists(self.b / self.name))

    def test_configured_and_default_run_folders_are_checked_too(self):  # pin: no conflict, planned as before
        run = self.d / "run"
        cfg = parse_config(raw_config(self.deep, self.d / "media", run_dir=str(run)), ROOT)
        self.assertEqual(self.plan(cfg).run_dir, run)
        short = self.d / "o"
        with mock.patch("qsentry.common.config.SUN_PATH_MAX", RAISED):  # the default <output.dir>/run fits
            cfg = parse_config(raw_config(short, None), ROOT)  # default run folder, media <output.dir>/media
            self.assertEqual(self.plan(cfg).run_dir, (short / "run").resolve())

    def test_a_configured_run_folder_moved_onto_the_media_root_is_refused(self):  # RED
        # A relative pipeline.run_dir through a link is resolved again when the run folder is planned.
        (self.d / "current").symlink_to(self.a)
        cfg = parse_config(raw_config(self.d / "o", self.b / "run", run_dir="current/run"), self.d)
        new = self.d / "current.new"
        new.symlink_to(self.b)
        os.replace(new, self.d / "current")  # a deployment switches the link after parsing
        before = self.tree()
        with self.assertRaises(RunDirError) as cm:
            self.plan(cfg)
        self.assertIn(f"the media root {self.b / 'run'} is the run folder {self.b / 'run'} or a folder above it",
                      str(cm.exception))
        self.assertEqual(self.tree(), before)

    def test_a_media_root_on_the_written_way_to_the_run_folder_is_refused(self):  # RED
        # The rule's second branch at planning: the media root is passed through on the written path of
        # the run folder ('..' kept). media.dir is a link that a deployment switches after parsing onto a
        # missing folder on that way; making the run folder's missing parents along the written path
        # would make that folder (the media root without its legal_hold.json).
        link = self.d / "media_link"
        link.symlink_to(self.a / "media")
        run = f"{self.d}/media/../run"
        cfg = parse_config(raw_config(self.d / "o", link, run_dir=run), self.d)  # root a/media: no conflict
        new = self.d / "media_link.new"
        new.symlink_to(self.d / "media")
        os.replace(new, link)
        before = self.tree()
        with self.assertRaises(RunDirError) as cm:
            self.plan(cfg)
        self.assertIn(f"media.dir: the media root {self.d / 'media'} is passed through on the way to the run folder "
                      f"{run}", str(cm.exception))
        self.assertFalse(os.path.lexists(self.d / "media"), "the media root was made on the run folder's way")
        self.assertEqual(self.tree(), before)


if __name__ == "__main__":
    unittest.main()
