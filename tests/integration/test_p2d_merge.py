"""P2D decisions across the incident layer, the media service and operations, in real runs.

* Re-notifications on configs/example_rules.yaml (renotify_s 2, renotify_new_person true, media on,
  video-clock mode; P2D-02, P2D-03, P2D-13): per channel, candidates = alarms raised by a candidate
  + suppressed candidates, in status.json and on the files; every emitted alarm counts once in
  ``alarms_by_cause``, which Prometheus exports as five labelled lines per channel; re-notifications
  ask for numbered media (``<event_id>:snapshot:<n>``, ``<event_id>_<n>_snapshot.jpg``) that the
  retention product pattern accepts; events.jsonl and candidates.jsonl are byte-identical across
  two runs and with 2 ingest workers.
* Legal hold file and its health (P2D-11, P2D-10): a run that makes its media root also makes the
  empty hold file (0640), the start-up sweep has no hold_error and Prometheus says
  ``qsentry_retention_hold_error 0``; on a pre-existing media root without the file nothing is
  deleted, status.json says why (``hold_error``, ``hold_file_present`` false) and the gauge is 1.
* File modes of the built-in multi-process layout with media (P2D-10, P2D-13): under umask 022 the
  control socket, the lock files and the segments are 0600 and the run folder 0700 while the run
  lasts; afterwards every file in the output folder, the media the workers wrote included, is 0640
  and every folder the product made 0750.
* The merged ``qsentry.app`` imports in a fresh interpreter.
* A multi-process Pipeline that fails while it is built removes the run folder it made (P2D-13):
  when the results sink cannot be created, and when a later step before the workers fails.
"""

from __future__ import annotations

import errno
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

from tests import ROOT
from tests.integration.helpers import CLIPS, channel, run_pipeline, wait_until
from tests.integration.test_multiprocess import MultiProcessCase
from qsentry import app as app_module
from qsentry.app import Pipeline
from qsentry.common.config import parse_config
from qsentry.common.event_types import ALARM_CAUSES
from qsentry.media import make_sweeper
from qsentry.media.storage import is_product_path
from qsentry.transport.shm import SHM_DIR, parse_segment_name

EXAMPLE = ROOT / "configs" / "example_rules.yaml"
EMPTY_HOLD = b'{"event_ids": [], "paths": []}\n'
EID = "0190a1b2-0000-7000-8000-00000000abcd"
ENTRY = [{"id": "entry", "polygon": [[0.8, 0.35], [1.0, 0.35], [1.0, 0.6], [0.8, 0.6]], "anchor": "bottom_center",
          "classes": ["person"]}]
NUMBERED = re.compile(r"(?P<eid>[0-9a-f-]{36})_(?P<n>[1-9][0-9]*)_(?P<kind>snapshot|clip)\.(?:jpg|mp4)")


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


def lines_of(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines()]


def by_cause_lines(text: str) -> dict[tuple[str, str], int]:
    out = {}
    for line in text.splitlines():
        m = re.fullmatch(r'qsentry_channel_alarms_by_cause_total\{channel="([^"]+)",cause="([^"]+)"\} (\d+)', line)
        if m:
            out[(m.group(1), m.group(2))] = int(m.group(3))
    return out


def run_config(cfg, during=None) -> tuple[dict, str]:
    """Run to the end; (status.json as written at stop, Prometheus text after stop)."""
    p = Pipeline(cfg)
    p.start()
    try:
        if during is not None:
            during(p)
        p.wait()
    finally:
        p.stop()
    status = json.loads(p.status_path.read_text())
    return status, p.prometheus_text()


class RenotifyExampleTests(MultiProcessCase):
    def example(self, out: Path, workers: int):
        raw = yaml.safe_load(EXAMPLE.read_text())
        raw["pipeline"]["ingest_workers"] = workers
        raw["output"] = {"dir": str(out), "status_interval_s": 0}
        raw["events"].update({"renotify_s": 2, "renotify_new_person": True})
        raw["media"]["min_free_mb"] = 0
        self.assertTrue(raw["media"]["enabled"])
        self.assertEqual(raw["pipeline"]["mode"], "video")
        return parse_config(raw, base_dir=EXAMPLE.parent)

    def test_kpi04_numbered_media_and_layouts(self):
        runs = {}
        for name, workers in (("a", 0), ("b", 0), ("mp", 2)):
            out = self.out / name
            runs[name] = (out, *run_config(self.example(out, workers), during=self.register))
        out, status, prom = runs["a"]
        self.assertEqual(runs["mp"][1]["layout"], "multiprocess")

        # Byte-identical across reruns and layouts.
        for f in ("events.jsonl", "candidates.jsonl"):
            data = (out / f).read_bytes()
            self.assertEqual(data, (runs["b"][0] / f).read_bytes(), f)
            self.assertEqual(data, (runs["mp"][0] / f).read_bytes(), f)

        events, cands = lines_of(out / "events.jsonl"), lines_of(out / "candidates.jsonl")
        alarms = [e for e in events if e["kind"] == "alarm"]
        self.assertTrue(any(a["notify"] == "renotify" for a in alarms), alarms)
        self.assertEqual(status["events"]["files"]["lines_lost"], 0)  # the file identity needs every line
        for name, (_, st, text) in runs.items():
            prom_values = by_cause_lines(text)
            for c in st["channels"]:
                cid, ev = c["channel_id"], c["events"]
                with self.subTest(run=name, channel=cid):
                    self.assertEqual(c["status"], "finished")
                    # KPI-04 in status.json
                    self.assertEqual(list(ev["alarms_by_cause"]), list(ALARM_CAUSES))
                    self.assertEqual(sum(ev["alarms_by_cause"].values()), ev["alarms"])
                    self.assertEqual(ev["alarms_from_candidates"],
                                     ev["alarms_by_cause"]["candidate"] + ev["alarms_by_cause"]["new_person_candidate"])
                    self.assertEqual(ev["candidates"], ev["alarms_from_candidates"] + sum(ev["suppressed"].values()))
                    # ... and on the files (equal in every run, checked above)
                    mine = [a for a in alarms if a["ch"] == cid]
                    self.assertEqual(len(mine), ev["alarms"])
                    self.assertEqual(sum(1 for x in cands if x["ch"] == cid),
                                     sum(1 for a in mine if a["candidate_id"] is not None)
                                     + sum(1 for x in cands if x["ch"] == cid and x["suppressed"]))
                    self.assertEqual(sum(1 for a in mine if a["candidate_id"] is not None), ev["alarms_from_candidates"])
                    # Prometheus: five lines per channel, the status values
                    self.assertEqual({cause: prom_values[(cid, cause)] for cause in ALARM_CAUSES},
                                     ev["alarms_by_cause"])
                    self.assertEqual(sum(1 for key in prom_values if key[0] == cid), len(ALARM_CAUSES))
        self.assertGreater(sum(status["channels"][0]["events"]["alarms_by_cause"][k]
                               for k in ("periodic", "new_person_candidate", "new_person_state")), 0)

        # Numbered media of re-notifications: requested, written, product paths.
        media = [e for e in events if e["kind"] == "media" and e["state"] != "generating"]
        numbered = []
        for m in media:
            self.assertTrue(is_product_path(m["path"]), m["path"])
            hit = NUMBERED.fullmatch(Path(m["path"]).name)
            if hit:
                numbered.append(m)
                self.assertEqual(hit["eid"], m["event_id"])
                self.assertEqual(m["request_id"], f'{m["event_id"]}:{hit["kind"]}:{hit["n"]}')
                self.assertEqual(m["media"], hit["kind"])
        self.assertTrue(any(m["media"] == "snapshot" for m in numbered), [m["path"] for m in media])
        for m in numbered:
            for o in (out, runs["mp"][0]):
                path = o / "media" / m["path"]
                self.assertTrue(path.is_file(), path)
                self.assertEqual(path.stat().st_size, m["size_bytes"])
        for path in (out / "media").rglob("*_snapshot.jpg"):  # every file on disk has its media line
            self.assertIn(path.relative_to(out / "media").as_posix(), {m["path"] for m in media})
        self.assertEqual(self.own_segments(), [])


class HoldFileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name).resolve()
        old = os.umask(0o022)
        self.addCleanup(os.umask, old)

    @staticmethod
    def raw(media: dict) -> dict:
        return {"pipeline": {"mode": "video"},
                "events": {"clip_post_s": 3.0},
                "media": {"min_free_mb": 0, **media},
                "channels": [{"id": "cam01", "url": str(CLIPS / "people_720p25_ippp.mp4"), "pacing": "asap",
                              "zones": ENTRY,
                              "rules": [{"id": "in", "type": "intrusion", "zone": "entry", "trigger": "id_free"}]}]}

    def run_raw(self, raw: dict, out: Path) -> tuple[dict, str]:
        raw = dict(raw, model={"manifest": str(ROOT / "models/dfine-n-coco/manifest.json")},
                   output={"dir": str(out), "status_interval_s": 0})
        return run_config(parse_config(raw, base_dir=ROOT))

    @staticmethod
    def gauge(text: str, name: str) -> str:
        values = [x.split(" ")[1] for x in text.splitlines() if x.startswith(f"qsentry_retention_{name} ")]
        assert len(values) == 1, text
        return values[0]

    def test_product_made_media_root(self):
        out = self.base / "out"
        status, prom = self.run_raw(self.raw({}), out)
        root = out / "media"
        hold = root / "legal_hold.json"
        self.assertEqual(hold.read_bytes(), EMPTY_HOLD)
        self.assertEqual(oct(mode(hold)), oct(0o640))
        retention = status["media"]["retention"]
        self.assertIsNone(retention["hold_error"])
        self.assertIsNone(retention["error"])
        # The start-up sweep usually runs before the media root exists (null); never false.
        self.assertIn(retention["hold_file_present"], (None, True))
        self.assertEqual(self.gauge(prom, "hold_error"), "0")
        self.assertEqual(self.gauge(prom, "errors"), "0")
        self.assertTrue(list(root.rglob("*_snapshot.jpg")))
        # The next sweep reads the empty hold file: present, no holds, no error.
        cfg = parse_config({**self.raw({}), "output": {"dir": str(out)},
                            "model": {"manifest": str(ROOT / "models/dfine-n-coco/manifest.json")}}, ROOT)
        report = make_sweeper(cfg.media, out).sweep()
        self.assertEqual((report.hold_error, report.hold_file_present, report.holds_loaded), (None, True, 0))

    def test_pre_existing_media_root_without_the_hold_file(self):
        out = self.base / "out"
        root = out / "media"
        old = [root / "cam01" / "20261001" / f"{EID}_clip.mp4", root / "cam01" / "20261001" / f"{EID}_1_snapshot.jpg"]
        for f in old:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(b"old product media")
            t = time.time() - 60 * 86400  # past retention_days (30)
            os.utime(f, (t, t))
        self.assertTrue(all(is_product_path(f.relative_to(root).as_posix()) for f in old))
        status, prom = self.run_raw(self.raw({}), out)
        for f in old:
            self.assertTrue(f.exists(), f"{f.name} deleted although the hold file is absent")
        retention = status["media"]["retention"]
        self.assertTrue(retention["hold_error"].startswith("legal hold file not found"), retention)
        self.assertIs(retention["hold_file_present"], False)
        self.assertEqual(retention["deleted"], 0)
        self.assertEqual(self.gauge(prom, "hold_error"), "1")
        self.assertFalse(os.path.lexists(root / "legal_hold.json"))  # an existing root never gets one
        self.assertTrue(list(root.rglob("*_snapshot.jpg")))  # new media are still written there


class MergedAppTests(MultiProcessCase):
    def test_the_merged_app_imports(self):
        code = ("import qsentry.app as a\n"
                "from qsentry.common.config import ConfigError\n"
                "from qsentry.transport.shm import ShmTransportError\n"
                "assert issubclass(a.RunDirError, ShmTransportError) and issubclass(a.RunDirError, ConfigError)\n"
                "assert callable(a.media_ring_min_s) and callable(a._private_run_dir)\n"
                "print('ok')\n")
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                             timeout=120)
        self.assertEqual((res.returncode, res.stdout.strip()), (0, "ok"), res.stderr)

    def test_two_workers_with_media_use_owner_only_and_output_modes(self):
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
            seen["run"] = mode(run)
            seen["files"] = {n: mode(run / n) for n in os.listdir(run)}
            seen["segments"] = {n: mode(SHM_DIR / n) for n in segments()}

        rules = [{"id": "in", "type": "intrusion", "zone": "entry", "trigger": "id_free"}]
        raw = {"pipeline": {"mode": "video", "ingest_workers": 2},
               "events": {"clip_post_s": 3.0},
               "media": {"min_free_mb": 0},
               "channels": [{"id": cid, "url": str(CLIPS / name), "pacing": "asap", "zones": ENTRY, "rules": rules}
                            for cid, name in (("cam0", "people_720p25_ippp.mp4"), ("cam1", "people_720p25_ibbp.mp4"))]}
        out = self.out / "o"
        old = os.umask(0o022)
        try:
            status, _ = run_pipeline(raw, out, during=during)
        finally:
            os.umask(old)
        self.assertEqual(oct(seen["run"]), oct(0o700))
        files = seen["files"]
        self.assertEqual(len(files), 4, files)  # socket, its lock, two producer locks
        self.assertEqual({oct(m) for m in files.values()}, {oct(0o600)}, files)
        self.assertGreaterEqual(len(seen["segments"]), 2)
        self.assertEqual({oct(m) for m in seen["segments"].values()}, {oct(0o600)})
        self.assertEqual(len(status["workers"]), 2)  # stopped at the end: workers with media linger
        for cid in ("cam0", "cam1"):
            self.assertEqual(channel(status, cid)["status"], "finished", cid)
            self.assertGreater(channel(status, cid)["events"]["alarms"], 0, cid)
        # Every file in the output folder, the workers' media included, is 0640; every folder 0750.
        made = {p.relative_to(out).as_posix(): mode(p) for p in out.rglob("*")}
        made["."] = mode(out)
        files = {k: m for k, m in made.items() if (out / k).is_file()}
        folders = {k: m for k, m in made.items() if (out / k).is_dir()}
        for name in ("results.jsonl", "events.jsonl", "candidates.jsonl", "status.json", "media/legal_hold.json"):
            self.assertIn(name, files)
        self.assertTrue(any(k.endswith("_clip.mp4") for k in files) and any(k.endswith("_snapshot.jpg") for k in files))
        self.assertEqual({k: oct(m) for k, m in files.items() if m != 0o640}, {})
        self.assertEqual({k: oct(m) for k, m in folders.items() if m != 0o750}, {})
        self.assertEqual(len(made), len(files) + len(folders))  # no link, FIFO or socket left
        self.assert_clean()


class FailedBuildTests(unittest.TestCase):
    """The default run folder ``<output.dir>/run`` is made before any output file is opened; a
    failure later in ``Pipeline.__init__`` must not leave it behind."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out = Path(self._tmp.name).resolve() / "out"
        raw = {"pipeline": {"mode": "video", "ingest_workers": 1},
               "model": {"manifest": str(ROOT / "models/dfine-n-coco/manifest.json")},
               "output": {"dir": str(self.out), "status_interval_s": 0},
               "channels": [{"id": "cam01", "url": str(CLIPS / "people_720p25_ippp.mp4"), "pacing": "asap"}]}
        self.cfg = parse_config(raw, base_dir=ROOT)

    def build_fails_at(self, name: str) -> None:
        def boom(*args, **kwargs):
            raise OSError(errno.ENOSPC, "No space left on device (planted)")

        with mock.patch.object(app_module, name, boom):
            with self.assertRaises(OSError):
                Pipeline(self.cfg)
        self.assertTrue(self.out.is_dir())
        self.assertFalse(os.path.lexists(self.out / "run"), sorted(os.listdir(self.out)))

    def test_the_results_sink_cannot_be_created(self):
        self.build_fails_at("JsonlSink")
        self.assertEqual(os.listdir(self.out), [])

    def test_a_step_after_the_sink_fails(self):
        self.build_fails_at("warn_video_ingest_lead")


if __name__ == "__main__":
    unittest.main()
