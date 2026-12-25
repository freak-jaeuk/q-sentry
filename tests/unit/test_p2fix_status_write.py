"""status.json on a full volume and at its own path (P2R-25; contract K13/K14).

``Pipeline.write_status`` never raises for an I/O error: it counts ``status_write_errors`` (a
server gauge), logs the first failure and then at most one a minute, and returns the path written
or None. When the temporary file cannot be written for lack of space it rewrites the existing
status.json in place if the text fits into the blocks the file holds, so the status, with its
error count, stays current on a full volume. ``output.status_path`` puts status.json on a volume
of its own (relative to the configuration file; a leading '~' is the home folder, expanded once).
The full volume is simulated: the next temporary-file write raises ENOSPC
(``fill_volume``). Until P2D-10 the temporary file's name was a link to /dev/full; since then the
writer unlinks the temporary name first and never follows a link, so such a link
would simply be removed and the write would succeed.

The Pipeline here is a stand-in without a model: ``status()`` is a small dict whose server part
comes from the real ``server_metrics``.
"""

import errno
import itertools
import json
import os
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT  # noqa: F401  (sets sys.path, imports qsentry before openvino)
from qsentry import app as app_module
from qsentry.app import Pipeline
from qsentry.common.config import ConfigError, parse_config

CLIP = str(ROOT / "tests/data/clips/people_720p25_ippp.mp4")


class _Transport:
    def pending(self) -> int:
        return 0

    def free_slots(self) -> int:
        return 16


def raw_config(d: Path, **output) -> dict:
    return {"pipeline": {"mode": "video"}, "output": {"dir": str(d / "out"), **output},
            "channels": [{"id": "c0", "url": CLIP, "pacing": "asap"}]}


def stand_in(d: Path, size: int = 0, **output) -> Pipeline:
    """A Pipeline with only what write_status() needs; ``size`` pads the status text."""
    cfg = parse_config(raw_config(d, **output), base_dir=d)
    p = Pipeline.__new__(Pipeline)
    p.cfg = cfg
    p.out_dir = cfg.resolve(cfg.output.dir)
    p.out_dir.mkdir(parents=True, exist_ok=True)
    p.transport, p.sink, p.event_log, p.workers, p.live_clock, p._cpu_mark = _Transport(), None, None, None, None, None
    ticks = itertools.count(1)
    p.pad = size
    p.status = lambda: {"written_at": f"tick-{next(ticks)}", "server": p.server_metrics(), "pad": "x" * p.pad}
    return p


def tmp_name(path: Path) -> Path:
    """The temporary file write_status() uses on this thread."""
    return path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def fill_volume(p: Pipeline) -> None:
    """The next temporary status file write of ``p`` fails with ENOSPC, as on a full volume (once:
    the write after it has space again). On whichever thread calls ``write_status``."""

    def full(tmp: Path, data: bytes) -> None:
        del p._status_write_new  # back to the real writer
        raise OSError(errno.ENOSPC, "No space left on device")

    p._status_write_new = full


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


class FullVolumeTests(unittest.TestCase):
    def test_full_volume_rewrites_the_status_in_place(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.out_dir / "status.json"
            self.assertEqual(p.write_status(), path)
            self.assertEqual(read(path)["written_at"], "tick-1")
            with self.assertLogs("qsentry.app", level="ERROR") as logs:
                for n in (1, 2):
                    fill_volume(p)
                    self.assertEqual(p.write_status(), path)  # never raises
                    st = read(path)  # the content still changes, with the error count
                    self.assertEqual((st["written_at"], st["server"]["status_write_errors"]), (f"tick-{n + 1}", n))
                    self.assertFalse(tmp_name(path).exists() or tmp_name(path).is_symlink())
            self.assertIn("No space left on device", logs.output[0])
            self.assertEqual(p.write_status(), path)  # space again: the normal write, without padding
            text = path.read_bytes()
            self.assertEqual(text, text.rstrip())
            self.assertEqual((read(path)["written_at"], read(path)["server"]["status_write_errors"]), ("tick-4", 2))
            self.assertEqual(sorted(x.name for x in p.out_dir.iterdir()), ["status.json"])

    def test_full_volume_without_a_previous_file_returns_none(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.out_dir / "status.json"
            fill_volume(p)
            with self.assertLogs("qsentry.app", level="ERROR") as logs:
                self.assertIsNone(p.write_status())
            self.assertIn("No space left on device", logs.output[0])
            self.assertFalse(path.exists())
            self.assertEqual(p.server_metrics()["status_write_errors"], 1)
            self.assertEqual(p.write_status(), path)
            self.assertEqual(read(path)["server"]["status_write_errors"], 1)

    def test_a_text_that_does_not_fit_is_not_written_in_place(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.out_dir / "status.json"
            path.write_text('{"written_at": "old"}')  # a small file without reserved room
            if os.stat(path).st_blocks * 512 > 64 * 1024:
                self.skipTest("the filesystem allocates large blocks")
            p.pad = 200_000
            fill_volume(p)
            with self.assertLogs("qsentry.app", level="ERROR"):
                self.assertIsNone(p.write_status())
            self.assertEqual(path.read_text(), '{"written_at": "old"}')  # never torn

    def test_other_errors_count_and_leave_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.out_dir / "status.json"
            p.write_status()
            tmp_name(path).mkdir()  # the temporary name is taken: EISDIR, not a lack of space
            with self.assertLogs("qsentry.app", level="ERROR"):
                self.assertIsNone(p.write_status())
            self.assertEqual(read(path)["written_at"], "tick-1")
            tmp_name(path).rmdir()
            p.write_status()
            self.assertEqual(read(path)["server"]["status_write_errors"], 1)

    def test_the_failure_log_is_rate_limited(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.out_dir / "status.json"
            p.write_status()
            with self.assertLogs("qsentry.app", level="ERROR") as logs:
                for _ in range(4):
                    fill_volume(p)
                    p.write_status()
                later = time.monotonic() + 61.0
                with mock.patch.object(app_module.time, "monotonic", lambda: later):
                    fill_volume(p)
                    p.write_status()
            self.assertEqual(len(logs.output), 2, logs.output)
            self.assertIn("(1 so far)", logs.output[0])
            self.assertIn("(5 so far)", logs.output[1])
            self.assertIn("rewritten in place", logs.output[1])

    def test_a_fifo_at_the_status_path_never_blocks(self):
        # fix round 2, G03 (review point C:A-1): the in-place fallback opens the final path; a FIFO
        # planted there without a reader blocked open() (and write_status with it) until one came
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.status_path
            os.mkfifo(path)
            out = {}

            def run():
                fill_volume(p)  # the next write, on this thread
                out["result"] = p.write_status()

            th = threading.Thread(target=run, daemon=True)
            with self.assertLogs("qsentry.app", level="ERROR"):
                th.start()
                th.join(2.0)
                hung = th.is_alive()
                if hung:  # release it (a reader lets open() return), so that no thread is left behind
                    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                    th.join(5.0)
                    os.close(fd)
            self.assertFalse(hung, "write_status blocked on the FIFO")
            self.assertEqual((out.get("result"), p._status_write_errors), (None, 1))
            self.assertTrue(stat.S_ISFIFO(os.lstat(path).st_mode))  # left as it is

    def test_a_fifo_with_a_reader_gets_no_status(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.status_path
            os.mkfifo(path)
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
            try:
                fill_volume(p)
                with self.assertLogs("qsentry.app", level="ERROR"):
                    self.assertIsNone(p.write_status())
                self.assertEqual(os.read(fd, 4096), b"")  # nothing was written into it (no writer: end of file)
                self.assertEqual(p._status_write_errors, 1)
            finally:
                os.close(fd)

    def test_a_link_at_the_status_path_is_not_followed(self):
        # the in-place fallback opens with O_NOFOLLOW: nothing is written through a link planted there
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.status_path
            target = Path(d) / "elsewhere.json"
            target.write_bytes(b" " * 8192)  # a regular file with room for the status text
            path.symlink_to(target)
            fill_volume(p)
            with self.assertLogs("qsentry.app", level="ERROR"):
                self.assertIsNone(p.write_status())
            self.assertEqual(target.read_bytes(), b" " * 8192)
            self.assertTrue(path.is_symlink())
            self.assertEqual(p._status_write_errors, 1)

    def test_new_status_files_reserve_room_for_a_rewrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.write_status()
            st = os.stat(path)
            if st.st_blocks * 512 < 256 * 1024:
                self.skipTest("no fallocate(FALLOC_FL_KEEP_SIZE) on this filesystem")
            self.assertLess(st.st_size, 4096)  # the size is the text's; the room is beyond it


class StatusPathTests(unittest.TestCase):
    def test_status_path_relative_to_the_configuration(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d), status_path="state/run.json")
            path = Path(d).resolve() / "state" / "run.json"
            self.assertEqual(p.status_path, path)
            self.assertEqual(p.write_status(), path)  # the folder is created
            self.assertEqual(read(path)["written_at"], "tick-1")
            self.assertEqual(sorted(x.name for x in path.parent.iterdir()), ["run.json"])
            self.assertFalse((p.out_dir / "status.json").exists())

    def test_default_and_home(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(stand_in(Path(d)).status_path, Path(d).resolve() / "out" / "status.json")
            cfg = parse_config(raw_config(Path(d), status_path="~/qs-status.json"), base_dir=d)
            self.assertEqual(cfg.output.status_path, "~/qs-status.json")
            self.assertEqual(cfg.resolve(cfg.output.status_path), Path.home() / "qs-status.json")

    def test_a_tilde_is_expanded_once(self):
        # '~/...' is in the home folder; './~/...' names a folder '~' next to the configuration
        # file: the folder of a relative path is resolved without expanding '~' a second time
        with tempfile.TemporaryDirectory() as d:
            d = Path(d).resolve()
            home, base = d / "home", d / "conf"
            home.mkdir()
            (base / "~").mkdir(parents=True)
            with mock.patch.dict(os.environ, {"HOME": str(home)}):
                for status_path, expected in (("./~/status.json", base / "~" / "status.json"),
                                              ("./~/s/status.json", base / "~" / "s" / "status.json"),
                                              ("~/status.json", home / "status.json")):
                    with self.subTest(status_path=status_path):
                        p = stand_in(base, status_path=status_path)
                        self.assertEqual(p.status_path, expected)
                        self.assertEqual(p.write_status(), expected)
                        self.assertEqual(read(expected)["written_at"], "tick-1")
                self.assertEqual(os.listdir(home), ["status.json"])  # only the one of '~/status.json'

    def test_new_status_file_is_0640_under_umask_027(self):
        # P2D-10: created 0640 whatever the umask (it can only narrow it); before, umask-inherited
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d), status_path=str(Path(d) / "s" / "status.json"))
            old = os.umask(0o027)
            try:
                path = p.write_status()
            finally:
                os.umask(old)
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o640)

    def test_invalid_status_paths(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "adir").mkdir()
            for value in ("state/", "adir", str(Path(d) / "adir"), ".", "..", "a\x00b", 5, True):
                with self.subTest(value=value), self.assertRaises(ConfigError):
                    parse_config(raw_config(Path(d), status_path=value), base_dir=d)


if __name__ == "__main__":
    unittest.main()
