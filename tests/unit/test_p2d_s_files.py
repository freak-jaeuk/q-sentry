"""P2D-10: output files of the product's own writers.

* New files are created 0640 and product-made folders 0750 whatever the umask (the umask can only
  narrow them): results.jsonl (``JsonlSink``), events.jsonl and candidates.jsonl (``EventLog``), the
  rotated live files and status.json (its temporary file). Existing files keep their mode.
* Every open refuses what someone else may have planted in a shared folder: a symbolic link
  (O_NOFOLLOW: ELOOP), a FIFO (O_NONBLOCK, then fstat: not a regular file; never blocks), a hard
  link (st_nlink 1) and another user's file (st_uid). A refusal is an OSError: counted as a write
  error, its lines as lost, logged at most once a minute; the target stays untouched.
* status.json: the temporary name is unlinked first (a stale temp of this process or a planted
  entry), then created with O_EXCL. The in-place fallback on a full volume also checks the owner
  and the link count. ENOSPC is simulated by a write error (the stale-temp unlink would remove a
  link to /dev/full). A link at the final name of ``output.status_path`` is replaced by the rename,
  never followed, for a relative path as for an absolute one.
"""

from __future__ import annotations

import errno
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT
from qsentry.common.clock import LiveClock, VideoClock
from qsentry.events import EventLog
from qsentry.sink.jsonl import JsonlSink, rotated_files
from tests.unit.test_p2fix_status_write import read, stand_in, tmp_name
from tests.unit.test_status_and_sink import result


def mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


class Umask:
    """Run a block under a given process umask (restored afterwards)."""

    def __init__(self, mask: int) -> None:
        self.mask = mask

    def __enter__(self):
        self.old = os.umask(self.mask)
        return self

    def __exit__(self, *exc):
        os.umask(self.old)


class NewFileModeTests(unittest.TestCase):
    def test_video_clock_files_are_0640_and_their_folder_0750(self):
        for mask in (0o022, 0o002):
            with self.subTest(umask=oct(mask)), tempfile.TemporaryDirectory() as d, Umask(mask):
                out = Path(d) / "out"
                sink = JsonlSink(out / "results.jsonl", [VideoClock()], live=False, flush_interval_s=0.0)
                sink(result(0))
                sink.close()
                log = EventLog(out, False)
                log.event({"kind": "alarm", "t": 1.0})
                log.candidate({"kind": "candidate", "t": 1.0})
                log.close()
                self.assertEqual(oct(mode(out)), oct(0o750))  # made by the sink
                for name in ("results.jsonl", "events.jsonl", "candidates.jsonl"):
                    self.assertEqual(oct(mode(out / name)), oct(0o640), name)
                self.assertEqual((sink.lines, log.events.lines, log.candidates.lines), (1, 1, 1))

    def test_rotated_live_files_are_0640(self):
        with tempfile.TemporaryDirectory() as d, Umask(0o002):
            sink = JsonlSink(Path(d) / "results.jsonl", [LiveClock()], live=True, rotate_bytes=600,
                             flush_interval_s=0.0, include_perf=False)
            for seq in range(12):
                sink(result(seq))
            sink.close()
            log = EventLog(Path(d), True, rotate_bytes=200, flush_interval_s=0.0)
            for i in range(10):
                log.event({"kind": "update", "t": float(i), "pad": "x" * 60})
            log.close()
            files = rotated_files(Path(d) / "results.jsonl") + rotated_files(Path(d) / "events.jsonl")
            self.assertGreater(len(files), 4)
            self.assertEqual({p.name: oct(mode(p)) for p in files}, {p.name: oct(0o640) for p in files})

    def test_an_existing_file_keeps_its_mode(self):
        # option (b): existing files keep their modes (an older version's 0644 file in live mode)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            path.write_bytes(b'{"seq":1}\n')
            os.chmod(path, 0o644)
            sink = JsonlSink(path, [LiveClock()], live=True, append=True, include_perf=False)
            sink(result(2))
            sink.close()
            self.assertEqual(oct(mode(path)), oct(0o644))
            self.assertEqual(len(path.read_text().splitlines()), 2)

    def test_append_accounts_the_existing_size_before_the_first_write(self):
        # the size comes from fstat: an O_APPEND descriptor's offset is 0 until its first write
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            path.write_bytes(b"x" * 99 + b"\n")
            sink = JsonlSink(path, [LiveClock()], live=True, append=True, include_perf=False)
            try:
                self.assertEqual(sink._file.size, 100)
                self.assertFalse(sink._file.broken)
            finally:
                sink.close()


class PlantedEntryTests(unittest.TestCase):
    def test_a_link_at_results_jsonl_leaves_its_target_alone(self):
        with tempfile.TemporaryDirectory() as d:
            victim = Path(d) / "victim.txt"
            victim.write_bytes(b"ORIGINAL\n")
            path = Path(d) / "results.jsonl"
            path.symlink_to(victim)
            with self.assertLogs("qsentry.sink.jsonl", level="WARNING") as logs:
                sink = JsonlSink(path, [VideoClock()], live=False, flush_interval_s=0.0)
                for seq in range(5):
                    sink(result(seq))
                sink.close()
            self.assertEqual(victim.read_bytes(), b"ORIGINAL\n")
            self.assertTrue(path.is_symlink())
        self.assertEqual((sink.lines, sink.lines_lost), (0, 5))
        self.assertGreaterEqual(sink.write_errors, 1)
        self.assertEqual(len(logs.output), 1)  # rate-limited
        self.assertIn("results file write failed", logs.output[0])

    def test_a_link_at_events_jsonl_leaves_its_target_alone(self):
        for live in (False, True):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                victim = Path(d) / "victim.txt"
                victim.write_bytes(b"ORIGINAL\n")
                (Path(d) / "events.jsonl").symlink_to(victim)
                with self.assertLogs("qsentry.events.log", level="WARNING"):
                    log = EventLog(Path(d), live, flush_interval_s=0.0)
                    log.event({"kind": "alarm", "ch": "cam01", "t": 1.0})
                    log.candidate({"kind": "candidate", "t": 1.0})
                    log.close()
                self.assertEqual(victim.read_bytes(), b"ORIGINAL\n")
                self.assertEqual((log.events.lines, log.events.lines_lost), (0, 1))
                self.assertGreaterEqual(log.events.write_errors, 1)
                self.assertEqual(log.candidates.lines, 1)  # the other file is written as usual

    def test_a_hard_link_at_events_jsonl_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "elsewhere.jsonl"
            other.write_bytes(b"KEEP\n")
            os.link(other, Path(d) / "events.jsonl")
            with self.assertLogs("qsentry.events.log", level="WARNING") as logs:
                log = EventLog(Path(d), False, flush_interval_s=0.0)
                log.event({"kind": "alarm", "t": 1.0})
                log.close()
            self.assertEqual(other.read_bytes(), b"KEEP\n")  # neither truncated nor written
        self.assertEqual((log.events.lines, log.events.lines_lost), (0, 1))
        self.assertGreaterEqual(log.events.write_errors, 1)
        self.assertIn("link", logs.output[0])

    def test_another_users_file_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "results.jsonl"
            path.write_bytes(b"THEIRS\n")
            with mock.patch("os.geteuid", return_value=os.geteuid() + 1), \
                    self.assertLogs("qsentry.sink.jsonl", level="WARNING"):
                sink = JsonlSink(path, [VideoClock()], live=False, flush_interval_s=0.0)
                sink(result(0))
                sink.close()
            self.assertEqual(path.read_bytes(), b"THEIRS\n")
        self.assertEqual((sink.lines, sink.lines_lost), (0, 1))
        self.assertGreaterEqual(sink.write_errors, 1)

    def test_a_fifo_with_a_reader_gets_no_line(self):
        for live in (False, True):
            with self.subTest(live=live), tempfile.TemporaryDirectory() as d:
                path = Path(d) / "events.jsonl"
                os.mkfifo(path)
                fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                try:
                    with self.assertLogs("qsentry.events.log", level="WARNING"):
                        log = EventLog(Path(d), live, flush_interval_s=0.0)
                        log.event({"kind": "alarm", "t": 1.0})
                        log.close()
                    try:
                        got = os.read(fd, 4096)
                    except BlockingIOError:  # a writer still holds it open: nothing to read
                        got = b""
                    self.assertEqual(got, b"")
                finally:
                    os.close(fd)
                self.assertEqual((log.events.lines, log.events.lines_lost), (0, 1))
                self.assertTrue(stat.S_ISFIFO(os.lstat(path).st_mode))

    def test_a_fifo_without_a_reader_never_blocks(self):
        # In a child process: on a writer that opens by path, open() blocks until a reader comes.
        child = (
            "import sys; sys.modules.setdefault('openvino.tools.ovc', None)\n"
            "import qsentry, logging\n"
            "from pathlib import Path\n"
            "from qsentry.events import EventLog\n"
            "logging.disable(logging.CRITICAL)\n"
            "for live in (False, True):\n"
            "    log = EventLog(Path(sys.argv[1]), live, flush_interval_s=0.0)\n"
            "    log.event({'kind': 'alarm', 't': 1.0})\n"
            "    log.candidate({'kind': 'candidate', 't': 1.0})\n"
            "    log.close()\n"
            "    print(live, log.events.lines, log.events.lines_lost, log.events.write_errors >= 1,"
            " log.candidates.lines)\n"
        )
        with tempfile.TemporaryDirectory() as d:
            os.mkfifo(Path(d) / "events.jsonl")
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
            try:
                res = subprocess.run([sys.executable, "-c", child, d], env=env, capture_output=True, text=True,
                                     timeout=60)
            except subprocess.TimeoutExpired:
                self.fail("the event log blocked on a FIFO without a reader")
            self.assertTrue(stat.S_ISFIFO(os.lstat(Path(d) / "events.jsonl").st_mode))
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout.split("\n")[:2], ["False 0 1 True 1", "True 0 1 True 1"])


class SimulatedFullVolumeTests(unittest.TestCase):
    def test_enospc_on_write_is_counted_not_raised(self):
        class Full:
            def write(self, b):
                raise OSError(errno.ENOSPC, "No space left on device")

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as d:
            sink = JsonlSink(Path(d) / "results.jsonl", [VideoClock()], live=False, flush_interval_s=0.0)
            real = sink._fh
            sink._fh = Full()
            real.close()
            with self.assertLogs("qsentry.sink.jsonl", level="WARNING") as logs:
                for seq in range(20):
                    sink(result(seq))
                sink.close()
        self.assertEqual((sink.lines, sink.lines_lost), (0, 20))
        self.assertGreaterEqual(sink.write_errors, 1)
        self.assertIn("No space left on device", logs.output[0])


class StatusFileTests(unittest.TestCase):
    def test_new_status_file_is_0640_whatever_the_umask(self):
        for mask in (0o022, 0o002, 0o027):
            with self.subTest(umask=oct(mask)), tempfile.TemporaryDirectory() as d, Umask(mask):
                p = stand_in(Path(d), status_path=str(Path(d) / "s" / "status.json"))
                path = p.write_status()
                self.assertEqual(oct(mode(path)), oct(0o640))
                self.assertEqual(oct(mode(path.parent)), oct(0o750))  # the status folder it made

    def test_a_link_at_the_temporary_name_is_removed_not_followed(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.status_path
            victim = Path(d) / "victim.txt"
            victim.write_bytes(b"ORIGINAL\n")
            tmp_name(path).symlink_to(victim)
            self.assertEqual(p.write_status(), path)
            self.assertEqual(victim.read_bytes(), b"ORIGINAL\n")
            self.assertEqual(read(path)["written_at"], "tick-1")
            self.assertFalse(path.is_symlink())
            self.assertFalse(os.path.lexists(tmp_name(path)))
            self.assertEqual(p.server_metrics()["status_write_errors"], 0)

    def test_a_link_at_the_status_name_is_replaced_not_followed(self):
        # A relative output.status_path behaves like an absolute one: only its folder is resolved,
        # so the rename replaces a link at the final name and the file it points to is left alone
        for relative in (False, True):
            with self.subTest(relative=relative), tempfile.TemporaryDirectory() as d:
                d = Path(d).resolve()
                private = d / "private"
                private.mkdir(mode=0o700)
                victim = private / "victim.json"
                victim.write_bytes(b"ORIGINAL\n")
                (d / "s").mkdir(mode=0o750)
                link = d / "s" / "status.json"
                link.symlink_to(victim)
                p = stand_in(d, status_path="s/status.json" if relative else str(link))
                written = p.write_status()
                self.assertEqual(victim.read_bytes(), b"ORIGINAL\n")
                self.assertEqual((p.status_path, written), (link, link))
                self.assertFalse(link.is_symlink())
                self.assertEqual(read(link)["written_at"], "tick-1")
                self.assertEqual(os.listdir(private), ["victim.json"])
                self.assertEqual(p.server_metrics()["status_write_errors"], 0)

    def test_a_fifo_at_the_temporary_name_never_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.status_path
            out = {}

            def run():
                out["tmp"] = tmp_name(path)  # the temporary name carries this thread's id
                os.mkfifo(out["tmp"])
                out["result"] = p.write_status()

            th = threading.Thread(target=run, daemon=True)
            th.start()
            th.join(10.0)
            hung = th.is_alive()
            if hung:  # pragma: no cover - release it so that no thread is left behind
                fd = os.open(out["tmp"], os.O_RDONLY | os.O_NONBLOCK)
                th.join(5.0)
                os.close(fd)
            self.assertFalse(hung, "write_status blocked on a FIFO at its temporary name")
            self.assertEqual(out.get("result"), path)
            self.assertEqual(read(path)["written_at"], "tick-1")

    def test_in_place_fallback_refuses_a_hard_linked_status_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.write_status()
            other = Path(d) / "other.json"
            os.link(path, other)
            before = other.read_bytes()

            def full(tmp, data):
                raise OSError(errno.ENOSPC, "No space left on device")

            p._status_write_new = full
            with self.assertLogs("qsentry.app", level="ERROR"):
                self.assertIsNone(p.write_status())
            self.assertEqual(other.read_bytes(), before)  # nothing written through the second name
            self.assertEqual(p._status_write_errors, 1)

    def test_in_place_fallback_refuses_another_users_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = stand_in(Path(d))
            path = p.write_status()
            before = path.read_bytes()

            def full(tmp, data):
                raise OSError(errno.ENOSPC, "No space left on device")

            p._status_write_new = full
            with mock.patch("os.geteuid", return_value=os.geteuid() + 1), \
                    self.assertLogs("qsentry.app", level="ERROR"):
                self.assertIsNone(p.write_status())
            self.assertEqual(path.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
