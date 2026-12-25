"""The built-in multi-process layout after P2D-13, a real 2-worker run.

* Modes: under umask 022 the control socket, the consumer lock (``infer.sock.lock``), both producer
  locks (``qs_<instance>_w<N>.lock``) and every segment are 0600, and the default run folder
  (``<output.dir>/run``) is 0700. A configured ``pipeline.run_dir`` that its group can write, or a
  link, is refused while the Pipeline is built: a ``ShmTransportError`` that is also a
  ``ConfigError``, raised before any socket or lock file exists.
* Channel ownership and report checks: status.json ``transport`` carries
  ``foreign_channel_frames`` and ``bad_reports``, both 0 in a normal run, and the results are the
  usual ones.
"""

from __future__ import annotations

import os
import stat
import unittest
from pathlib import Path

from tests.integration.helpers import CLIPS, MANIFEST, channel, run_pipeline, wait_until
from tests.integration.test_multiprocess import MultiProcessCase
from qsentry.app import Pipeline
from qsentry.common.config import ConfigError, parse_config
from qsentry.transport.shm import SHM_DIR, ShmTransportError, parse_segment_name
from tests import ROOT

IPPP = str(CLIPS / "people_720p25_ippp.mp4")


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


class OwnerOnlyLayoutTests(MultiProcessCase):
    def test_two_workers_use_owner_only_modes(self):
        seen: dict = {}

        def during(p: Pipeline) -> None:
            self.register(p)
            run = p.run_dir

            def segments() -> list[str]:
                return sorted(n for n in os.listdir(SHM_DIR)
                              if (s := parse_segment_name(n)) is not None and s.instance_id == p.instance_id)

            def ready() -> bool:
                locks = [n for n in os.listdir(run) if n.startswith(f"qs_{p.instance_id}_w") and n.endswith(".lock")]
                return len(locks) == 2 and len(segments()) >= 2

            self.assertTrue(wait_until(ready, 60.0, 0.02), "the two workers did not connect")
            seen["run"] = (run, mode(run))
            seen["files"] = {n: mode(run / n) for n in os.listdir(run)}
            seen["segments"] = {n: mode(SHM_DIR / n) for n in segments()}

        raw = {"pipeline": {"mode": "video", "ingest_workers": 2},  # realtime pacing: an 8 s window
               "channels": [{"id": f"cam{i}", "url": IPPP} for i in range(2)]}
        old = os.umask(0o022)
        try:
            status, rows = run_pipeline(raw, self.out / "o", during=during)
        finally:
            os.umask(old)
        run, run_mode = seen["run"]
        self.assertEqual(run, (self.out / "o" / "run").resolve())  # the default run folder
        self.assertEqual(oct(run_mode), oct(0o700))
        files = seen["files"]
        self.assertEqual(oct(files.pop("infer.sock")), oct(0o600))
        self.assertEqual(oct(files.pop("infer.sock.lock")), oct(0o600))
        self.assertEqual(len(files), 2, files)  # the two producer locks, nothing else
        self.assertEqual({oct(m) for m in files.values()}, {oct(0o600)})
        self.assertGreaterEqual(len(seen["segments"]), 2)
        self.assertEqual({oct(m) for m in seen["segments"].values()}, {oct(0o600)})
        transport = status["transport"]
        self.assertEqual((transport["foreign_channel_frames"], transport["bad_reports"],
                          transport["protocol_errors"]), (0, 0, 0))
        self.assertEqual([w["state"] for w in status["workers"]], ["finished", "finished"])
        for cid in ("cam0", "cam1"):
            self.assertEqual(channel(status, cid)["samples"], 40, cid)
        self.assertEqual(len(rows), 80)
        self.assert_clean()


class ConfiguredRunDirTests(MultiProcessCase):
    def build(self, run_dir: Path) -> Pipeline:
        raw = {"pipeline": {"mode": "video", "ingest_workers": 1, "run_dir": str(run_dir)},
               "model": {"manifest": MANIFEST}, "output": {"dir": str(self.out / "o"), "status_interval_s": 0},
               "channels": [{"id": "cam0", "url": IPPP, "pacing": "asap"}]}
        return Pipeline(parse_config(raw, base_dir=ROOT))

    def refused(self, run_dir: Path) -> Exception:
        try:
            p = self.build(run_dir)
        except ShmTransportError as exc:
            return exc
        # Built (the behaviour before P2D-13): tidy up before failing.
        self.register(p)
        p.start()
        p.stop()
        self.fail(f"run_dir {run_dir} was taken")

    def test_a_group_writable_run_dir_is_refused_before_any_lock_file(self):
        run_dir = self.out / "rundir"
        run_dir.mkdir()
        run_dir.chmod(0o770)
        exc = self.refused(run_dir)
        self.assertIsInstance(exc, ConfigError)  # qsentry run: 'config error:', exit 2
        self.assertIn("writable by group or others (mode 0770)", str(exc))
        self.assertIn("pipeline.run_dir", str(exc))
        self.assertEqual(os.listdir(run_dir), [])  # no infer.sock.lock, no socket

    def test_a_link_as_run_dir_is_refused(self):
        target = self.out / "private"
        target.mkdir(mode=0o700)
        link = self.out / "rundir"
        link.symlink_to(target)
        exc = self.refused(link)
        self.assertIsInstance(exc, ConfigError)
        self.assertIn("not a directory", str(exc))
        self.assertEqual(os.listdir(target), [])

    def test_missing_ancestors_of_a_configured_run_dir_are_made(self):
        run_dir = self.out / "a" / "b" / "run"
        modes: list[int] = []

        def during(p: Pipeline) -> None:
            self.register(p)
            modes.append(mode(run_dir))

        raw = {"pipeline": {"mode": "video", "ingest_workers": 1, "run_dir": str(run_dir)},
               "channels": [{"id": "cam0", "url": IPPP, "pacing": "asap"}]}
        status, _ = run_pipeline(raw, self.out / "o", during=during)
        self.assertEqual(oct(modes[0]), oct(0o700))
        self.assertEqual(channel(status, "cam0")["samples"], 40)
        self.assertFalse(run_dir.exists())  # made by the product: removed at stop when empty
        self.assertEqual(self.own_segments(), [])

    def test_an_existing_private_run_dir_is_kept_at_stop(self):
        # A configured run_dir that already exists (e.g. a systemd RuntimeDirectory) is used and kept;
        # only a run folder the pipeline made itself is removed at stop.
        run_dir = self.out / "rundir"
        run_dir.mkdir(mode=0o700)
        seen: list = []

        def during(p: Pipeline) -> None:
            self.register(p)
            seen.append(p.run_dir)

        raw = {"pipeline": {"mode": "video", "ingest_workers": 1, "run_dir": str(run_dir)},
               "channels": [{"id": "cam0", "url": IPPP, "pacing": "asap"}]}
        status, _ = run_pipeline(raw, self.out / "o", during=during)
        self.assertEqual(seen, [run_dir])
        self.assertEqual(channel(status, "cam0")["status"], "finished")
        self.assertTrue(run_dir.is_dir(), "an existing configured run_dir was removed at stop")
        self.assertEqual(oct(mode(run_dir)), oct(0o700))
        self.assertEqual(os.listdir(run_dir), [])  # socket and lock files removed
        self.assertEqual(self.own_segments(), [])


if __name__ == "__main__":
    unittest.main()
