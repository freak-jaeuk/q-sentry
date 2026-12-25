"""The output and status folders the pipeline makes are checked against the media root before they
are made, in the real pipeline (real model; dev batch 1, second round after the review of
the fix round, which qualified the fix of its finding S3).

A relative ``output.dir`` (``m/out``) or ``output.status_path`` is resolved against the folder of
the configuration; for ``parse_config(raw)`` (base folder '.') that is the current folder at each
resolution. An application parses in folder A and builds the pipeline after changing to folder B:
the parsing check tested ``A/m/out`` against the media root ``B/m`` and accepted it, and the
pipeline then made ``B/m/out`` with its parent, the media root ``B/m``, as a plain folder (no
``legal_hold.json``: every later sweep reported ``hold_error``). Now ``Pipeline(cfg)`` checks the
output and status folders it resolved against the media root by the rule of the parsing check
(``common.config.media_root_conflict``) and stops with ``ConfigError`` (``config error``, exit 2)
before it makes either: nothing exists in B afterwards. RED (second round): failed on the tree of
the fix round, in both layouts (without ingest workers the pipeline was built; with one, the run
folder's check stopped it after the output folder and the media root had been made).
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.integration.helpers import CLIPS, MANIFEST
from tests.integration.test_multiprocess import MultiProcessCase
from qsentry.app import Pipeline, RunDirError
from qsentry.common.config import ConfigError, parse_config

PEOPLE = str(CLIPS / "people_720p25_ippp.mp4")


class OutputFoldersPipelineTests(MultiProcessCase):
    def build(self, case: str, workers: int, output: dict) -> tuple[Path, Path, ConfigError]:
        """``parse_config`` in folder a (base folder '.'), ``Pipeline(cfg)`` in folder b; the error.
        ``output`` may name folders of b through ``{b}``."""
        d = self.out.resolve() / case
        a, b = d / "a", d / "b"
        a.mkdir(parents=True)
        b.mkdir()
        iid = f"tg{os.getpid()}{case}"  # registered before the pipeline is built: a segment it made counts
        self.instances.add(iid)
        raw = {"pipeline": {"mode": "video", "ingest_workers": workers, "instance_id": iid},
               "model": {"manifest": MANIFEST},
               "output": {**{k: v.format(b=b) for k, v in output.items()}, "status_interval_s": 0},
               "media": {"dir": str(b / "m"), "min_free_mb": 0},
               "channels": [{"id": "cam0", "url": PEOPLE, "pacing": "asap"}]}
        cwd = os.getcwd()
        p = None
        try:
            os.chdir(a)
            cfg = parse_config(raw)  # resolved here: a/m/... is no folder of the media root b/m
            os.chdir(b)  # the application changes its folder before it builds the pipeline
            with self.assertRaises(ConfigError) as cm:
                p = Pipeline(cfg)
        finally:
            os.chdir(cwd)
            if p is not None:  # only on a tree without the check: release what it made
                self.register(p)
                if p.sink is not None:
                    p.sink.close()
                p._release_transport()
        return a, b, cm.exception

    def check(self, a: Path, b: Path, exc: ConfigError, problem: str) -> None:
        self.assertFalse(os.path.lexists(b / "m"), "the media root was made as an output folder or on its way")
        self.assertEqual(os.listdir(b), [], "something was made")
        self.assertEqual(os.listdir(a), [])
        self.assertEqual(self.own_segments(), [])
        self.assertNotIsInstance(exc, RunDirError)  # the folders' own check, not the run folder's
        self.assertIn(f"media.dir: the media root {b / 'm'} is {problem}", str(exc))

    def test_a_relative_output_folder_resolved_in_another_folder(self):  # RED (second round)
        for workers in (0, 1):
            with self.subTest(ingest_workers=workers):
                a, b, exc = self.build(f"w{workers}", workers, {"dir": "m/out"})
                self.check(a, b, exc, f"the output folder {b / 'm' / 'out'} or a folder above it")

    def test_a_relative_status_folder_resolved_in_another_folder(self):  # RED (second round)
        a, b, exc = self.build("status", 0, {"dir": "{b}/out", "status_path": "m/state/status.json"})
        self.check(a, b, exc, f"the status folder {b / 'm' / 'state'} or a folder above it")


if __name__ == "__main__":
    unittest.main()
