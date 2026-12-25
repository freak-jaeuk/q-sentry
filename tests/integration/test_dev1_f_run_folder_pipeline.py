"""The run folder the pipeline chooses is checked against the media root when it is chosen, in the
real pipeline (real model; finding S3 of the review of dev batch 1, fix round).

TMPDIR changes between ``parse_config`` and ``Pipeline(cfg)`` (an application that embeds the
pipeline), and the output folder is too deep for a Unix socket path, so the fallback run folder lies
in the temporary folder that the pipeline chooses. The media root is that fallback folder under the
new TMPDIR: the parsing check, which tests the fallback in every folder the environment named at
parsing, accepted it. The pipeline made the media root as its private run folder (0700, no
``legal_hold.json``; every later sweep reported ``hold_error``). Now it stops with ``RunDirError``
(``config error``, exit 2) before the run folder, the media root or a segment is made: none of them
exists afterwards, and the output folder (made before the start here, as the pipeline makes the
output and status folders before it plans the run folder) holds nothing new. RED: failed on the
integrated tree of dev batch 1.

Second round, after the review of the fix round (its finding T6): the pipeline's instance
id is configured and registered before the pipeline is built, so a segment made before the refusal
is one of this test's segments (``own_segments``). Before, the test registered only a pipeline that
was built, so on the expected failure path it could never see a leaked segment.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.integration.helpers import CLIPS, MANIFEST
from tests.integration.test_multiprocess import MultiProcessCase
from qsentry.app import Pipeline, RunDirError
from qsentry.common.config import ConfigError, parse_config

PEOPLE = str(CLIPS / "people_720p25_ippp.mp4")
SUN_PATH_MAX = 107  # bytes of a Unix socket path


class PlannedRunFolderPipelineTests(MultiProcessCase):
    def test_a_tmpdir_changed_after_parsing_never_makes_the_media_root_the_run_folder(self):  # RED
        d = self.out.resolve()
        a, b = d / "a", d / "b"
        a.mkdir()
        b.mkdir()
        deep = d / ("d" * 100) / "out"  # too deep for a Unix socket path: the fallback is used
        deep.mkdir(parents=True)  # made before, so that the start makes nothing new there
        name = f"qsentry-{os.getuid()}-{hashlib.sha256(str((deep / 'run').resolve()).encode()).hexdigest()[:12]}"
        media_root = b / name
        if len(os.fsencode(str(media_root / "infer.sock"))) > SUN_PATH_MAX:
            self.skipTest(f"TMPDIR too long for this test: {media_root / 'infer.sock'} is longer than {SUN_PATH_MAX} "
                          "bytes (use a shorter TMPDIR)")
        iid = f"tf{os.getpid()}"  # the instance id of every segment this pipeline would make
        raw = {"pipeline": {"mode": "video", "ingest_workers": 1, "instance_id": iid},
               "model": {"manifest": MANIFEST},
               "output": {"dir": str(deep), "status_interval_s": 0},
               "media": {"dir": str(media_root), "min_free_mb": 0},
               "channels": [{"id": "cam0", "url": PEOPLE, "pacing": "asap"}]}
        p = None
        with mock.patch.dict(os.environ, {"TMPDIR": str(a)}), mock.patch.object(tempfile, "tempdir", None):
            os.environ.pop("TEMP", None)
            os.environ.pop("TMP", None)
            cfg = parse_config(raw, base_dir=ROOT)  # tests a/<name>, /tmp/<name>, ..., <current folder>/<name>
            os.environ["TMPDIR"] = str(b)  # the embedding application changes it before building the pipeline
            before = sorted(str(x) for x in d.rglob("*"))
            self.instances.add(iid)  # before the pipeline is built: a segment made before the refusal counts
            try:
                with self.assertRaises(RunDirError) as cm:
                    p = Pipeline(cfg)
            finally:
                if p is not None:  # only on a tree without the check: release what it made
                    self.register(p)
                    p._release_transport()
        self.assertIsInstance(cm.exception, ConfigError)
        self.assertIn(f"media.dir: the media root {media_root} is the run folder {media_root} or a folder above it",
                      str(cm.exception))
        self.assertFalse(os.path.lexists(media_root), "the media root was made as the run folder")
        self.assertEqual(sorted(str(x) for x in d.rglob("*")), before, "something was made")
        self.assertEqual(os.listdir(deep), [])
        self.assertEqual(self.own_segments(), [])


if __name__ == "__main__":
    unittest.main()
