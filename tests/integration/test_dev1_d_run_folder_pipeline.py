"""Dev batch 1, lane D: the run folder of the ingest workers in the real pipeline (real model,
test clip; review of fix round 3).

* D1 (R2): a relative ``output.dir`` through a link that a deployment switches while the pipeline
  is built, after the output folder was resolved: the run folder stays below that output folder
  (the one the media-root check tested), so the media root below the link's new target is not made
  as the run folder (it would exist without its empty ``legal_hold.json``, and the retention sweep
  would report ``hold_error``).
* D2 (R1): TMPDIR is missing while the configuration is parsed and is made at start as the status
  folder; TEMP names a long folder. The fallback run folder of a deep output folder lies in TMPDIR,
  whose socket path fits, as before fix round 3 (round 3 chose the temporary folder while parsing,
  so the pipeline refused the socket path in TEMP).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from tests.integration.helpers import CLIPS, MANIFEST, channel
from tests.integration.test_multiprocess import MultiProcessCase
from qsentry.app import Pipeline
from qsentry.common.config import parse_config

PEOPLE = str(CLIPS / "people_720p25_ippp.mp4")
SUN_PATH_MAX = 107  # bytes of a Unix socket path


def sock_len(folder: Path) -> int:
    return len(os.fsencode(str(folder / "infer.sock")))


def raw_config(output: dict, media: dict | None = None) -> dict:
    return {"pipeline": {"mode": "video", "ingest_workers": 1},
            "model": {"manifest": MANIFEST},
            "output": {"status_interval_s": 0, **output},
            "media": {"min_free_mb": 0, **(media or {})},
            "channels": [{"id": "cam0", "url": PEOPLE, "pacing": "asap"}]}


class RunFolderPipelineTests(MultiProcessCase):
    def run_pipeline(self, p: Pipeline, probe=None) -> tuple[dict, dict]:
        """Run ``p`` to the end of its clip; returns its status and what was seen while it ran (its
        run folder, plus ``probe()``)."""
        seen: dict = {}
        p.start()
        try:
            self.register(p)
            self.pids += p.workers.alive_pids()
            seen["run_dir"] = p.run_dir
            if probe is not None:
                seen.update(probe())
            p.wait()
        finally:
            p.stop()
        return p.status(), seen

    def test_a_link_switched_during_start_keeps_the_run_folder_below_the_resolved_output_folder(self):
        d = self.out.resolve()
        a, b = d / "a", d / "b"
        a.mkdir()
        b.mkdir()
        (d / "current").symlink_to(a)
        if sock_len(a / "run") > SUN_PATH_MAX:
            self.skipTest(f"TMPDIR too long for this test: {a / 'run' / 'infer.sock'} is longer than "
                          f"{SUN_PATH_MAX} bytes, so the fallback would be used (use a shorter TMPDIR)")
        cfg = parse_config(raw_config({"dir": "current"}, {"dir": str(b / "run")}), base_dir=d)  # checks a/run
        import qsentry.app as app

        real = app._checked_folder

        def checked_then_switched(path, what):
            real(path, what)
            if what == "output folder":  # Pipeline.out_dir is set: a deployment switches the link now
                new = d / "current.new"
                new.symlink_to(b)
                os.replace(new, d / "current")

        with mock.patch("qsentry.app._checked_folder", side_effect=checked_then_switched):
            p = Pipeline(cfg)
        self.assertEqual((d / "current").resolve(), b)  # the link was switched during the build
        status, seen = self.run_pipeline(p, lambda: {"media_root_made": os.path.lexists(b / "run")})
        self.assertEqual(p.out_dir, a)
        self.assertEqual(seen["run_dir"], a / "run")
        self.assertFalse(seen["media_root_made"], "the media root was made as the run folder")
        self.assertFalse(os.path.lexists(b / "run"))
        self.assertEqual(channel(status, "cam0")["samples"], 40)
        retention = status["media"]["retention"]
        self.assertIsNotNone(retention)
        self.assertIsNone(retention["hold_error"])
        self.assertFalse((a / "run").exists())  # removed at stop
        self.assertEqual(self.own_segments(), [])

    def test_a_tmpdir_made_at_start_as_the_status_folder_holds_the_fallback(self):
        d = self.out.resolve()
        state, long_temp = d / "state", d / ("t" * 100)
        deep = d / ("d" * 100) / "out"  # too deep for a Unix socket path: the fallback is used
        tag = hashlib.sha256(str((deep / "run").resolve()).encode()).hexdigest()[:12]
        name = f"qsentry-{os.getuid()}-{tag}"
        if sock_len(state / name) > SUN_PATH_MAX:
            self.skipTest(f"TMPDIR too long for this test: {state / name / 'infer.sock'} is longer than "
                          f"{SUN_PATH_MAX} bytes (use a shorter TMPDIR)")
        long_temp.mkdir()
        self.assertGreater(sock_len(long_temp / name), SUN_PATH_MAX)
        raw = raw_config({"dir": str(deep), "status_path": str(state / "status.json")})
        # A process that has not chosen its temporary folder yet (restored afterwards).
        with mock.patch.dict(os.environ, {"TMPDIR": str(state), "TEMP": str(long_temp)}), \
                mock.patch.object(tempfile, "tempdir", None):
            os.environ.pop("TMP", None)
            cfg = parse_config(raw, base_dir=ROOT)
            self.assertIsNone(tempfile.tempdir)  # not chosen while parsing
            self.assertFalse(state.exists())
            p = Pipeline(cfg)  # makes the status folder, then plans the run folder
            status, seen = self.run_pipeline(p)
        self.assertEqual(seen["run_dir"], state / name)
        self.assertEqual(channel(status, "cam0")["samples"], 40)
        self.assertTrue((state / "status.json").is_file())
        self.assertFalse((state / name).exists())  # removed at stop
        self.assertEqual(self.own_segments(), [])


if __name__ == "__main__":
    unittest.main()
