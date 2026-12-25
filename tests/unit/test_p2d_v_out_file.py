"""P2D-10 (b): the eval report file ``--out``.

A new report file is created 0640 whatever the umask leaves (the umask can only narrow it). The
open never follows a symbolic link and never blocks on a FIFO; the descriptor must be a regular
file owned by this user with one link, else the write is refused with exit 2 and the target is
left untouched. An existing own file keeps its mode and is truncated only after the checks. A FIFO
that has a reader opens, and the regular-file check refuses it; ``/dev/null`` and ``/dev/stdout``
are refused too (pins of documented behaviour). The owner check is pinned with a simulated other
effective uid.
"""

import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests import ROOT
from qsentry.eval import cli as eval_cli
from tests.unit.test_eval_cli import run_cli
from tests.unit.test_eval_support import alarm_line, clip, ev, write_json, write_jsonl


class OutFileTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.d = Path(self._tmp.name)
        self.gt = write_json(self.d / "gt.json", {"version": 1, "clips": [clip("c1", [ev("e1", 10.0)])]})
        self.events = write_jsonl(self.d / "events.jsonl", [alarm_line(10.5)])

    def tearDown(self):
        self._tmp.cleanup()

    def run_out(self, out: Path, umask: int = 0o022) -> tuple[int, str, str]:
        old = os.umask(umask)
        try:
            return run_cli("--gt", self.gt, "--events", self.events, "--out", out, "--quiet")
        finally:
            os.umask(old)

    def test_a_new_report_is_0640(self):
        for umask in (0o022, 0o002, 0o000):
            out = self.d / f"report_{umask:03o}.json"
            code, _, err = self.run_out(out, umask)
            self.assertEqual((code, err), (0, ""), umask)
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o640, umask)
        out = self.d / "narrow.json"
        self.assertEqual(self.run_out(out, 0o077)[0], 0)
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)  # the umask can only narrow it

    def test_an_existing_own_file_keeps_its_mode_and_is_truncated(self):
        out = self.d / "report.json"
        out.write_text("x" * 200_000)
        os.chmod(out, 0o600)
        code, _, err = self.run_out(out)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
        text = out.read_text()
        self.assertTrue(text.startswith("{") and text.endswith("}\n"), text[-20:])
        self.assertNotIn("xxxx", text)

    def test_a_planted_link_is_refused(self):
        target = self.d / "precious.txt"
        target.write_text("precious")
        out = self.d / "report.json"
        out.symlink_to(target)
        code, text, err = self.run_out(out)
        self.assertEqual((code, text), (2, ""))
        self.assertIn("cannot write", err)
        self.assertEqual(target.read_text(), "precious")
        self.assertTrue(out.is_symlink())

    def test_a_hard_link_is_refused(self):
        other = self.d / "other.txt"
        other.write_text("other")
        out = self.d / "report.json"
        os.link(other, out)
        code, _, err = self.run_out(out)
        self.assertEqual(code, 2)
        self.assertIn("cannot write", err)
        self.assertEqual((other.read_text(), out.read_text()), ("other", "other"))

    def test_a_file_of_another_user_is_refused(self):
        # The owner check (st_uid == geteuid); another user's file is simulated by a
        # different effective uid, since the tests cannot chown
        out = self.d / "report.json"
        out.write_text("theirs")
        os.chmod(out, 0o600)
        with mock.patch.object(eval_cli.os, "geteuid", return_value=os.geteuid() + 1):
            code, text, err = self.run_out(out)
        self.assertEqual((code, text), (2, ""))
        self.assertIn("cannot write", err)
        self.assertIn("belongs to another user", err)
        self.assertEqual((out.read_text(), stat.S_IMODE(out.stat().st_mode)), ("theirs", 0o600))

    def test_a_folder_is_refused(self):
        out = self.d / "folder"
        out.mkdir()
        code, _, err = self.run_out(out)
        self.assertEqual(code, 2)
        self.assertIn("cannot write", err)

    def test_a_fifo_with_a_reader_is_refused_as_not_a_regular_file(self):
        # with a reader the non-blocking open succeeds; only the S_ISREG check stands before the write
        fifo = self.d / "report.fifo"
        os.mkfifo(fifo)
        reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        try:
            code, text, err = self.run_out(fifo)
            try:
                got = os.read(reader, 1 << 16)
            except BlockingIOError:
                got = b""
        finally:
            os.close(reader)
        self.assertEqual((code, text, got), (2, "", b""))
        self.assertIn("cannot write", err)
        self.assertIn("not a regular file", err)
        self.assertTrue(stat.S_ISFIFO(fifo.stat().st_mode))

    def test_dev_null_and_dev_stdout_are_refused(self):
        code, text, err = self.run_out(Path("/dev/null"))
        self.assertEqual((code, text), (2, ""))
        self.assertIn("cannot write /dev/null", err)
        self.assertIn("not a regular file", err)
        if not os.path.islink("/dev/stdout"):
            self.skipTest("/dev/stdout is no symbolic link here")
        code, text, err = self.run_out(Path("/dev/stdout"))
        self.assertEqual((code, text), (2, ""))
        self.assertIn("cannot write /dev/stdout", err)

    def test_a_fifo_without_a_reader_does_not_block(self):
        fifo = self.d / "report.fifo"
        os.mkfifo(fifo)
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-m", "qsentry.eval", "--gt", str(self.gt), "--events", str(self.events), "--out",
               str(fifo), "--quiet"]
        try:
            res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:  # subprocess.run has killed the child
            self.fail("eval --out blocked on a FIFO without a reader")
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn("cannot write", res.stderr)
        self.assertTrue(stat.S_ISFIFO(fifo.stat().st_mode))


if __name__ == "__main__":
    unittest.main()
