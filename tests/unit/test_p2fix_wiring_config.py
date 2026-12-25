"""P2 fix round, lane I3: configuration checks and the pure wiring helpers of app.py.

* P2R-29: thresholds measured between observed samples (``max_gap_s``, ``occupancy_gap_s``,
  ``events.release_s``) against the sample interval; the trajectory needed for steps across an
  occlusion is ``lost_buffer_s`` + 2 sample intervals (at least + 2 s).
* P2R-03: a media root that is '/', the home folder, the output folder (or above), the status
  file's folder (or above), the ingest workers' run folder (or above) or above a local channel
  source is rejected. So is a root on the written path of one of those folders (through '..'),
  which the start would make; the run folder is the one the workers use, the fallback in the
  temporary folder included (in every folder the pipeline's ``tempfile.gettempdir()`` could pick:
  parsing does not call it). Tests of the default ``<output.dir>/run`` raise the socket path limit,
  so a long TMPDIR does not turn them into fallback layouts (dev batch 1, review point R3).
* P2R-34, P2R-57: warnings for live rotation 0/0 with retain limits and ``events.enabled: false``
  with enabled rules. P2R-37 warned about ``media.pre_s`` different from ``events.clip_pre_s``;
  since P2D-14 ``media.pre_s``/``media.post_s`` are rejected instead.
* P2R-36: ``media_on``/``media_kinds`` from the effective incident settings of the running rules,
  crossed with the media kind switches; the masked settings the incident layer gets.
* P2R-24: the ring minimum includes ``confirm_s`` (base and rule overrides); P2D-14: it follows
  the events window alone (no ``media.pre_s`` term).
* P2R-11: the video-clock ingest-lead warning (transport slots x sample interval > 30 s margin).
* P2R-17: the private fallback run directory.
"""

from __future__ import annotations

import hashlib
import logging
import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
# Imported before any test patches qsentry.common.config.SUN_PATH_MAX: app binds the limit when it
# is first imported, and a first import under the patch would keep the raised limit for good.
import qsentry.app  # noqa: E402,F401
from qsentry.common.config import ConfigError, parse_config  # noqa: E402

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")
ZONES = [{"id": "z", "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}]
LINES = [{"id": "l", "points": [[0.5, 0.0], [0.5, 1.0]]}]
INTRUSION = {"id": "i", "type": "intrusion", "zone": "z"}
# Socket path limit for tests of the default run folder <output.dir>/run: with the real limit
# (107 bytes) a long TMPDIR puts the test's folders too deep, and the workers would use the
# fallback in the temporary folder instead (review point R3).
RAISED_SUN_PATH_MAX = 4096


def raw_config(rules=None, *, mode="video", fps=None, events=None, media=None, tracker=None, output=None,
               pipeline=None, url=CLIP, **channel) -> dict:
    ch = {"id": "c0", "url": url, "zones": ZONES, "lines": LINES, "rules": [INTRUSION] if rules is None else rules,
          **channel}
    if mode == "video":
        ch.setdefault("pacing", "asap")
    raw: dict = {"pipeline": {"mode": mode, **({"sample_fps": fps} if fps is not None else {}), **(pipeline or {})},
                 "channels": [ch]}
    for key, value in (("events", events), ("media", media), ("tracker", tracker), ("output", output)):
        if value is not None:
            raw[key] = value
    return raw


def warnings_of(raw: dict, logger: str = "qsentry.common.config") -> list[str]:
    """WARNING+ messages of one logger while parsing (assertLogs needs at least one record)."""
    records: list[logging.LogRecord] = []

    class _Keep(logging.Handler):
        def emit(self, record):
            records.append(record)

    lg = logging.getLogger(logger)
    h = _Keep(logging.WARNING)
    lg.addHandler(h)
    old = lg.level
    lg.setLevel(logging.WARNING)
    try:
        parse_config(raw, ROOT)
    finally:
        lg.removeHandler(h)
        lg.setLevel(old)
    return [r.getMessage() for r in records if r.levelno >= logging.WARNING]


class SampleIntervalTests(unittest.TestCase):
    """P2R-29: below the sample interval a gap threshold restarts its window at every sample."""

    def assert_error(self, raw: dict, *texts: str) -> None:
        with self.assertRaises(ConfigError) as ctx:
            parse_config(raw, ROOT)
        for text in texts:
            self.assertIn(text, str(ctx.exception))

    def test_default_id_free_intrusion_below_one_fps_is_rejected(self):
        self.assert_error(raw_config(fps=0.8), "max_gap_s", "1.25")  # 1.0 s < 1.25 s interval
        self.assert_error(raw_config([{**INTRUSION, "trigger": "both"}], fps=0.8), "max_gap_s")
        parse_config(raw_config([{**INTRUSION, "max_gap_s": 2.0}], fps=0.8), ROOT)  # long enough
        parse_config(raw_config([{**INTRUSION, "trigger": "track"}], fps=0.8), ROOT)  # tracks have no gap window
        parse_config(raw_config([{**INTRUSION, "enabled": False}, {**INTRUSION, "id": "j", "max_gap_s": 2}], fps=0.8),
                     ROOT)  # a disabled rule is not checked

    def test_occupancy_gap_below_the_interval_is_rejected(self):
        loit = {"id": "o", "type": "loitering", "zone": "z", "occupancy": True}
        self.assert_error(raw_config([loit], fps=0.5), "occupancy_gap_s", "the occupancy timer")
        parse_config(raw_config([{**loit, "occupancy": False}], fps=0.5), ROOT)
        parse_config(raw_config([{**loit, "occupancy_gap_s": 3.0}], fps=0.5), ROOT)

    def test_release_shorter_than_the_interval_is_rejected(self):
        rule = [{**INTRUSION, "max_gap_s": 3.0}]
        self.assert_error(raw_config(rule, fps=0.5, events={"release_s": 1}), "events.release_s", "never")
        self.assert_error(raw_config(rule, fps=0.5, events={"rule_overrides": {"i": {"release_s": 1}}}),
                          "events.rule_overrides.i.release_s")
        self.assert_error(raw_config(rule, fps=0.5, events={"rule_overrides": {"c0/i": {"release_s": 1.5}}}),
                          "events.rule_overrides.c0/i.release_s")
        parse_config(raw_config(rule, fps=0.5, events={"release_s": 0}), ROOT)  # 0: release at the first miss
        parse_config(raw_config(rule, fps=0.5, events={"release_s": 1, "rule_overrides": {"i": {"release_s": 4}}}),
                     ROOT)  # the only rule runs with its override

    def test_trajectory_needs_two_sample_intervals(self):
        line = [{"id": "x", "type": "line_crossing", "line": "l"}]
        self.assert_error(raw_config(line, fps=0.5, tracker={"trajectory_s": 3.5}), "trajectory_s", "5.5")
        parse_config(raw_config(line, fps=0.5, tracker={"trajectory_s": 5.5}), ROOT)
        self.assert_error(raw_config(line, fps=0.526, tracker={"lost_buffer_s": 2.0}), "trajectory_s")
        # At 1 fps and above the rule is the one of before: lost_buffer_s + 2 s.
        self.assert_error(raw_config(line, tracker={"trajectory_s": 3.0}), "trajectory_s")
        parse_config(raw_config(line, tracker={"trajectory_s": 3.5}), ROOT)

    def test_warnings_below_one_and_a_half_intervals_and_the_step_down_interval(self):
        self.assertTrue(any("max_gap_s" in m for m in warnings_of(raw_config(fps=1.0))))  # 1.0 < 1.5 s
        self.assertEqual(warnings_of(raw_config()), [])  # 5 fps defaults
        live = raw_config(mode="live", fps=2.0, loop=True)
        self.assertTrue(any("max_gap_s" in m and "step-down" in m for m in warnings_of(live)))  # 3 x 0.5 s > 1.0
        self.assertEqual(warnings_of(raw_config(fps=2.0)), [])
        self.assertEqual(warnings_of(raw_config(mode="live", fps=2.0, loop=True,
                                                pipeline={"overload_step_down": False})), [])
        line = [{"id": "x", "type": "line_crossing", "line": "l"}]
        self.assertTrue(any("trajectory_s" in m for m in warnings_of(raw_config(line, mode="live", fps=1.0,
                                                                              loop=True))))  # 1.5 + 2 x 3 s > 5


class MediaRootTests(unittest.TestCase):
    """P2R-03: the retention sweep deletes old media below the root, so it must be a folder of its own."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="qsroot")
        self.d = Path(self.tmp.name).resolve()

    def tearDown(self):
        self.tmp.cleanup()

    def cfg(self, media_dir: str, out: str | None = None, url: str = CLIP):
        return parse_config(raw_config(media={"dir": media_dir}, output={"dir": out or str(self.d / "out")}, url=url),
                            ROOT)

    def assert_rejected(self, media_dir: str, text: str, **kw) -> None:
        with self.assertRaises(ConfigError) as ctx:
            self.cfg(media_dir, **kw)
        self.assertIn("media.dir", str(ctx.exception))
        self.assertIn(text, str(ctx.exception))

    def test_dangerous_roots_are_rejected(self):
        self.assert_rejected("/", "file-system root")
        with mock.patch.dict(os.environ, {"HOME": str(self.d / "home")}):
            (self.d / "home").mkdir()
            self.assert_rejected(str(self.d / "home"), "home folder")
            self.assert_rejected("~", "home folder")
            self.assert_rejected(str(self.d), "home folder")  # a folder above the home folder
        self.assert_rejected(str(self.d), "output folder")  # above output.dir
        self.assert_rejected(str(self.d / "out"), "output folder")  # output.dir itself
        share = self.d / "share"
        self.assert_rejected(str(share), "source of channel c0", url=str(share / "input/people.mp4"))
        link = self.d / "link"
        link.symlink_to(self.d)  # a link to a folder above output.dir
        self.assert_rejected(str(link), "output folder")

    def test_own_folders_are_accepted(self):
        cfg = parse_config(raw_config(output={"dir": str(self.d / "out")}), ROOT)  # default <output.dir>/media
        self.assertEqual(cfg.media.root(cfg.resolve(cfg.output.dir)), self.d / "out/media")
        self.cfg(str(self.d / "media"))  # a sibling of the output folder
        self.cfg(str(self.d / "share/media"), url=str(self.d / "share/input/people.mp4"))
        parse_config(raw_config(mode="live", url="rtsp://10.0.0.5/s", media={"dir": str(self.d)},
                                output={"dir": str(self.d.parent / "elsewhere")}), ROOT)  # remote sources: no folder

    def test_a_status_folder_at_or_below_the_root_is_rejected(self):
        # The status folder is made before the media storage: a root made that way gets no empty
        # legal_hold.json, so the retention sweep would stay in hold_error for good
        out, media = self.d / "out", self.d / "out" / "media"
        (self.d / "link").symlink_to(media)  # the folder the status file really goes into
        for status_path, base, folder in ((str(media / "status.json"), ROOT, media),
                                          (str(media / "s" / "status.json"), ROOT, media / "s"),
                                          ("media/status.json", out, media),
                                          ("out/media/s/status.json", self.d, media / "s"),
                                          (str(self.d / "link" / "status.json"), ROOT, media)):
            with self.subTest(status_path=status_path):
                with self.assertRaises(ConfigError) as ctx:
                    parse_config(raw_config(output={"dir": str(out), "status_path": status_path}), base)
                self.assertIn(f"media.dir: the media root {media} is the status folder {folder} or a folder above "
                              f"it", str(ctx.exception))
        for status_path, base in ((str(out / "status.json"), ROOT), ("status.json", out),
                                  (str(self.d / "state" / "status.json"), ROOT), ("../state/status.json", out)):
            with self.subTest(status_path=status_path):
                parse_config(raw_config(output={"dir": str(out), "status_path": status_path}), base)

    def test_a_run_folder_at_or_below_the_root_is_rejected(self):
        # With ingest workers the run folder is made (with its missing parents) before the media
        # storage: a root at or above it would exist without the empty legal_hold.json
        out, m = self.d / "out", self.d / "m"

        def cfg(workers: int, run_dir: Path | None, media_dir: Path = m):
            pipeline = {"ingest_workers": workers, **({"run_dir": str(run_dir)} if run_dir is not None else {})}
            return parse_config(raw_config(media={"dir": str(media_dir)}, output={"dir": str(out)},
                                           pipeline=pipeline), ROOT)

        # The default <output.dir>/run is the run folder whatever the length of the test's folder (R3).
        with mock.patch("qsentry.common.config.SUN_PATH_MAX", RAISED_SUN_PATH_MAX):
            self.assertEqual(cfg(1, None).run_folder(), (out / "run", False))
            for run_dir, media_dir, folder in ((m / "run", m, m / "run"), (m, m, m),
                                               (None, out / "run", out / "run")):  # the default <output.dir>/run
                with self.subTest(run_dir=run_dir, media_dir=media_dir):
                    with self.assertRaises(ConfigError) as ctx:
                        cfg(1, run_dir, media_dir)
                    self.assertIn(f"media.dir: the media root {media_dir} is the run folder {folder} or a folder "
                                  f"above it", str(ctx.exception))
            for workers, run_dir, media_dir in ((0, m / "run", m), (0, None, out / "run"), (1, self.d / "run", m),
                                                (1, m.parent / "mrun", m)):
                with self.subTest(workers=workers, run_dir=run_dir, media_dir=media_dir):
                    cfg(workers, run_dir, media_dir)

    def test_a_root_on_the_written_path_of_a_folder_is_rejected(self):
        # The output, status and run folders are made with their missing parents along the path as
        # written, '..' included: a root on that path is made at start, before the media storage,
        # and gets no empty legal_hold.json, although the folder itself lies elsewhere
        from qsentry.common.safe_files import make_dir

        def case(i: int, what: str) -> tuple[dict, Path, str]:
            c = self.d / f"c{i}"
            out, m = c / "out", c / "m"
            out.mkdir(parents=True)
            if what == "status folder":  # the default root <output.dir>/media
                return raw_config(output={"dir": str(out), "status_path": f"{out}/media/../state/status.json"}), \
                    out / "media", f"{out}/media/../state"
            if what == "output folder":
                return raw_config(media={"dir": str(m)}, output={"dir": f"{m}/../out"}), m, f"{m}/../out"
            return raw_config(media={"dir": str(m)}, output={"dir": str(out)},
                              pipeline={"ingest_workers": 1, "run_dir": f"{m}/../run"}), m, f"{m}/../run"

        for i, what in enumerate(("status folder", "output folder", "run folder")):
            with self.subTest(what=what):
                raw, root, written = case(i, what)
                with self.assertRaises(ConfigError) as ctx:
                    parse_config(raw, ROOT)
                self.assertIn(f"media.dir: the media root {root} is passed through on the way to the {what} "
                              f"{written}; the retention sweep", str(ctx.exception))
                self.assertFalse(root.exists())
                make_dir(written)  # what the start would do with that folder
                self.assertTrue(root.is_dir())

    def test_plain_layouts_make_no_root_at_start(self):
        # The folders made at start, as written, for accepted layouts: none of them makes the root
        from qsentry.common.safe_files import make_dir

        for i, (output, media, pipeline, relative) in enumerate((
                ({}, None, {}, False),  # the default root <output.dir>/media
                ({}, "media", {}, False),  # a sibling of the output folder
                ({"status_path": "../state/status.json"}, None, {}, True),  # relative to the configuration
                ({"status_path": "state/status.json"}, "media", {}, True),
                ({}, None, {"ingest_workers": 1}, False),  # the default run folder <output.dir>/run
                ({}, "media", {"ingest_workers": 1, "run_dir": "run"}, False))):
            with self.subTest(layout=i):
                c = self.d / f"p{i}"
                out = c / "out"
                out.mkdir(parents=True)
                run_dir = pipeline.get("run_dir")
                raw = raw_config(output={"dir": str(out), **output}, media={"dir": str(c / media)} if media else None,
                                 pipeline={**pipeline, **({"run_dir": str(c / run_dir)} if run_dir else {})})
                # The default <output.dir>/run is the run folder whatever the length of the test's folder (R3).
                with mock.patch("qsentry.common.config.SUN_PATH_MAX", RAISED_SUN_PATH_MAX):
                    cfg = parse_config(raw, out if relative else ROOT)
                    folders = [cfg.resolve(cfg.output.dir)]
                    if cfg.output.status_path:
                        folders.append(cfg.resolve_file(cfg.output.status_path).parent)
                    if pipeline:
                        run_folder = c / run_dir if run_dir else out / "run"
                        self.assertEqual(cfg.run_folder(folders[0]), (run_folder, False))  # what the start makes
                        folders.append(run_folder)
                root = cfg.media.root(cfg.resolve(cfg.output.dir))
                for folder in folders:
                    make_dir(folder)
                self.assertFalse(os.path.lexists(root), root)

    def test_the_run_folder_checked_is_the_one_used(self):
        # Without pipeline.run_dir an output folder too deep for a Unix socket path runs the workers
        # in a folder of the temporary folder (qsentry-<uid>-<hash>): <output.dir>/run is not used
        # then, and the folder that is used is checked like any run folder. Parsing does not call
        # tempfile.gettempdir() (it keeps its first pick for the whole process, review point R1): here the
        # process has chosen tmp already, so gettempdir() returns it and it is the only candidate.
        deep = self.d / ("d" * 100) / "out"
        self.assertGreater(len(os.fsencode(str(deep / "run" / "infer.sock"))), 107)
        tmp = self.d / "tmp"
        tmp.mkdir()
        tag = hashlib.sha256(str((deep / "run").resolve()).encode()).hexdigest()[:12]
        fallback = tmp / f"qsentry-{os.getuid()}-{tag}"

        def cfg(media_dir: Path, workers: int = 1):
            return parse_config(raw_config(media={"dir": str(media_dir)}, output={"dir": str(deep)},
                                           pipeline={"ingest_workers": workers}), ROOT)

        with self.subTest(media_dir=deep / "run"):
            cfg(deep / "run")  # never used by the workers: accepted
        with mock.patch.object(tempfile, "tempdir", str(tmp)):
            for media_dir in (tmp, fallback):
                with self.subTest(media_dir=media_dir):
                    with self.assertRaises(ConfigError) as ctx:
                        cfg(media_dir)
                    self.assertIn(f"media.dir: the media root {media_dir} is the run folder {fallback} or a folder "
                                  f"above it", str(ctx.exception))
            cfg(tmp, workers=0)  # no ingest workers, no run folder
            used = cfg(self.d / "media")
            self.assertEqual(used.run_folder(used.resolve(used.output.dir)), (fallback, True))  # what the pipeline uses


class WarningTests(unittest.TestCase):
    def test_live_rotation_off_with_retain_limits_warns(self):
        def live(**output):
            return raw_config(mode="live", loop=True, output=output)

        msgs = warnings_of(live(results_rotate_mb=0, results_rotate_s=0))  # default results_retain_mb 2048
        self.assertEqual(len([m for m in msgs if "results files are not rotated" in m]), 1, msgs)
        msgs = warnings_of(live(events_rotate_mb=0, events_rotate_s=0, events_retain_files=3, events_retain_mb=0))
        self.assertEqual(len([m for m in msgs if "events files are not rotated" in m]), 1, msgs)
        self.assertEqual(warnings_of(live(results_rotate_mb=0, results_rotate_s=0, results_retain_mb=0)), [])
        self.assertEqual(warnings_of(live(results_rotate_mb=0, results_rotate_s=60)), [])  # rotating by age
        self.assertEqual(warnings_of(live(results_rotate_mb=0, results_rotate_s=0, results_jsonl=False)), [])
        self.assertEqual(warnings_of(raw_config(output={"results_rotate_mb": 0, "results_rotate_s": 0})), [])  # video

    def test_media_pre_s_and_post_s_are_rejected(self):
        # P2R-37 warned once when media.pre_s differed from events.clip_pre_s; P2D-14 removed the
        # keys: any value is rejected, naming the setting that has the effect.
        for media, removed, named in (({"pre_s": 15}, "media.pre_s was removed", "events.clip_pre_s"),
                                      ({"pre_s": 10}, "media.pre_s was removed", "channels[].ring_seconds"),
                                      ({"post_s": 60}, "media.post_s was removed", "events.clip_post_s")):
            with self.subTest(media=media), self.assertRaises(ConfigError) as ctx:
                parse_config(raw_config(media=media, events={"clip_pre_s": 10}), ROOT)
            self.assertIn(removed, str(ctx.exception))
            self.assertIn(named, str(ctx.exception))
        self.assertEqual(warnings_of(raw_config(events={"clip_pre_s": 4})), [])  # the events window alone

    def test_events_off_with_rules_warns(self):
        msgs = warnings_of(raw_config(events={"enabled": False}))
        self.assertEqual(len([m for m in msgs if "events.enabled is false" in m and "c0" in m]), 1, msgs)
        raw = raw_config(events={"enabled": False})
        del raw["channels"][0]["rules"]
        self.assertEqual(warnings_of(raw), [])
        self.assertEqual(warnings_of(raw_config([{**INTRUSION, "enabled": False}], events={"enabled": False})), [])


class MediaKindsTests(unittest.TestCase):
    """P2R-36: the media service runs for what some rule asks for and media makes; the rest is masked."""

    def cfg(self, events=None, media=None, rules=None):
        return parse_config(raw_config(rules, events=events, media=media), ROOT)

    def test_a_rule_override_alone_turns_media_on(self):
        cfg = self.cfg(events={"snapshot": False, "clip": False, "rule_overrides": {"i": {"snapshot": True}}})
        self.assertTrue(cfg.media_on)
        self.assertEqual(cfg.media_kinds, (True, False))
        events, overrides = cfg.masked_event_configs()
        self.assertEqual((events.snapshot, events.clip), (False, False))
        self.assertEqual(overrides, {"i": {"snapshot": True}})
        cfg = self.cfg(events={"snapshot": False, "clip": False, "rule_overrides": {"c0/i": {"clip": True}}})
        self.assertEqual(cfg.media_kinds, (False, True))

    def test_media_off_masks_the_overrides_too(self):
        ev = {"snapshot": False, "clip": False, "rule_overrides": {"i": {"snapshot": True, "release_s": 2}}}
        cfg = self.cfg(events=ev, media={"enabled": False})
        self.assertFalse(cfg.media_on)
        events, overrides = cfg.masked_event_configs()  # the incident layer never asks
        self.assertEqual(overrides, {"i": {"snapshot": False, "release_s": 2}})
        self.assertFalse(events.override(overrides["i"]).snapshot)
        self.assertEqual(cfg.event_overrides, {"i": {"snapshot": True, "release_s": 2}})  # the parsed config is kept

    def test_crossed_kind_switches_give_no_media(self):
        cfg = self.cfg(events={"clip": False}, media={"snapshot": False})  # events want snapshots, media makes clips
        self.assertFalse(cfg.media_on)
        self.assertEqual(cfg.media_kinds, (False, False))
        events, _ = cfg.masked_event_configs()
        self.assertEqual((events.snapshot, events.clip), (False, False))

    def test_a_kind_switched_off_in_media_is_never_requested(self):
        cfg = self.cfg(events={"rule_overrides": {"i": {"clip": True, "clip_pre_s": 3}}}, media={"clip": False})
        self.assertTrue(cfg.media_on)
        self.assertEqual(cfg.media_kinds, (True, False))
        events, overrides = cfg.masked_event_configs()
        self.assertEqual((events.snapshot, events.clip), (True, False))
        self.assertEqual(overrides, {"i": {"clip": False, "clip_pre_s": 3}})

    def test_only_running_rules_count(self):
        rules = [INTRUSION, {"id": "j", "type": "intrusion", "zone": "z", "enabled": False}]
        cfg = self.cfg(events={"snapshot": False, "clip": False, "rule_overrides": {"j": {"snapshot": True}}},
                       rules=rules)
        self.assertFalse(cfg.media_on)  # only the disabled rule would ask
        # '<channel>/<rule>' wins over '<rule>' (as in EventProcessor), also when it sets nothing.
        cfg = self.cfg(events={"snapshot": False, "clip": False,
                               "rule_overrides": {"i": {"snapshot": True}, "c0/i": {"release_s": 2}}})
        self.assertFalse(cfg.media_on)
        self.assertEqual((cfg.rule_events("c0", "i").release_s, cfg.rule_events("c0", "i").snapshot), (2.0, False))


class RingMinimumTests(unittest.TestCase):
    """P2R-24: a confirmed alarm asks for media at its evidence sample, up to confirm_s earlier."""

    def ring(self, live: bool, events=None, media=None) -> float:
        from qsentry.app import Pipeline

        raw = raw_config(mode="live" if live else "video", loop=live, events=events, media=media)
        cfg = parse_config(raw, ROOT)
        self.cfgs.append((cfg, live))
        return Pipeline._media_ring_min_s(SimpleNamespace(cfg=cfg, live=live))  # what Pipeline.__init__ uses

    def setUp(self):
        self.cfgs: list = []

    def test_confirm_s_is_part_of_the_pre_roll(self):
        self.assertEqual(self.ring(True), 15.0)  # defaults: clip_pre_s 10 + live margin 5
        self.assertEqual(self.ring(False), 40.0)  # video-clock margin 30
        self.assertGreaterEqual(self.ring(True, events={"confirm_s": 20}), 35.0)
        self.assertGreaterEqual(self.ring(True, events={"rule_overrides": {"i": {"confirm_s": 30}}}), 45.0)
        self.assertEqual(self.ring(True, events={"confirm_s": 5, "rule_overrides": {"i": {"clip_pre_s": 30}}}), 40.0)
        # P2D-14: no media.pre_s term (it is rejected): a window shorter than the default gives a shorter ring
        self.assertEqual(self.ring(True, events={"clip_pre_s": 4, "confirm_s": 2}), 11.0)
        self.assertEqual(self.ring(False, events={"clip_pre_s": 4, "confirm_s": 2}), 36.0)
        from qsentry.app import Pipeline, media_ring_min_s  # the pure function behind the method

        for cfg, live in self.cfgs:
            self.assertEqual(media_ring_min_s(cfg, live), Pipeline._media_ring_min_s(SimpleNamespace(cfg=cfg, live=live)))


class VideoLeadWarningTests(unittest.TestCase):
    """P2R-11: transport slots x sample interval against the 30 s video-clock media margin."""

    def check(self, live=False, media_on=True, **pipeline):
        from qsentry.app import warn_video_ingest_lead

        raw = raw_config(mode="live" if live else "video", loop=live, pipeline=pipeline)
        return warn_video_ingest_lead(parse_config(raw, ROOT), live, media_on)

    def test_warns_when_the_lead_exceeds_the_margin(self):
        with self.assertLogs("qsentry.app", "WARNING") as logs:
            self.assertEqual(self.check(transport_slots=64, sample_fps=2), 32.0)
        self.assertIn("32.0 s", logs.output[0])
        with self.assertNoLogs("qsentry.app", "WARNING"):
            self.assertIsNone(self.check(transport_slots=16, sample_fps=2))  # 8 s
            self.assertIsNone(self.check())  # default 16 slots at 5 fps: 3.2 s
            self.assertIsNone(self.check(media_on=False, transport_slots=64, sample_fps=2))
            self.assertIsNone(self.check(live=True, transport_slots=64, sample_fps=2))


class PrivateRunDirTests(unittest.TestCase):
    """P2R-17: the fallback run dir has a predictable name in the shared temporary folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="qsrun")
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_created_private_or_refused(self):
        from qsentry.app import _private_run_dir
        from qsentry.transport.shm import ShmTransportError

        fresh = self.d / "fresh"
        _private_run_dir(fresh)
        self.assertEqual(stat.S_IMODE(os.lstat(fresh).st_mode) & 0o077, 0)
        _private_run_dir(fresh)  # our own private folder is used again
        shared = self.d / "shared"
        shared.mkdir()
        shared.chmod(0o777)
        with self.assertRaisesRegex(ShmTransportError, "writable by group or others.*pipeline.run_dir"):
            _private_run_dir(shared)
        # fix round 2, G09 (review points C:A-2, D1:D1-1): the group write bit alone is refused too (a
        # member of a shared group could plant a folder there), and so is the other write bit alone
        for mode in (0o770, 0o720, 0o703):
            with self.subTest(mode=oct(mode)):
                planted = self.d / f"planted{mode:o}"
                planted.mkdir()
                planted.chmod(mode)
                with self.assertRaisesRegex(ShmTransportError, f"writable by group or others \\(mode 0{mode:o}\\)"):
                    _private_run_dir(planted)
        readable = self.d / "readable"
        readable.mkdir()
        readable.chmod(0o755)  # read and search bits for others are no write access: used
        _private_run_dir(readable)
        link = self.d / "link"
        link.symlink_to(fresh)
        with self.assertRaisesRegex(ShmTransportError, "not a directory"):
            _private_run_dir(link)
        (self.d / "file").write_text("x")
        with self.assertRaisesRegex(ShmTransportError, "not a directory"):
            _private_run_dir(self.d / "file")
        with mock.patch("os.geteuid", return_value=os.geteuid() + 1):
            with self.assertRaisesRegex(ShmTransportError, "owned by uid"):
                _private_run_dir(fresh)


if __name__ == "__main__":
    unittest.main()
