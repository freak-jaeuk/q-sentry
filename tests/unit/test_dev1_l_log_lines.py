"""Registered secrets in the two retention log lines that are not masked before they are escaped
(dev batch 1, sixth round, after the review of its first pass; design 16장 보관과 파기).

The log lines that show folder names (the root path, link folders, unreadable folders, delete errors)
mask the text first and escape it after (``retention._printable``). Two lines do not, as before dev
batch 1: the destruction record that goes to the error log when the destruction log cannot be
written is the record's JSON, and the legal hold file's unknown-key line writes the keys as
Python's ``repr`` does. The product's logging (``setup_logging``) masks every line in its handlers
(``MaskingFilter``: ``mask_text`` of the whole line), so a registered secret that stands in such a
line as it is (a channel folder's name, a key) is masked there. One that the line's escaping changes
is not found and shows in its escaped form: a double quote and a backslash, which JSON writes as
\\" and \\\\ and ``repr`` writes with the backslash doubled. Without ``setup_logging`` (library use,
a handler without the filter) every registered secret shows. The first pass of the sixth round wrote
that a registered secret shows in both lines; these pins hold what the corrected sentence says. They
run in a child process (``setup_logging`` replaces the root logger's handlers, and the secrets stay
registered there).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests import ROOT

PLAIN = "S3cr3tPw"  # stands in the lines as it is: a channel folder's name, a key
ESCAPED = 'Q"uote\\pw'  # a double quote and a backslash: JSON and repr change both
RECORD = "destruction record: "
UNKNOWN = "legal hold file has unknown key(s) "

# argv: the base folder, 'product' (setup_logging) or 'library' (a handler without the filter).
# Sweep 1 deletes two expired files whose names hold the secrets, with a destruction log that cannot
# be written (a folder): the records go to the error log. Sweep 2 finds both secrets as keys of the
# legal hold file. Prints the deletions and the hold error.
LOG_SCRIPT = """import sys; sys.modules.setdefault('openvino.tools.ovc', None)
import json, logging, os
from pathlib import Path
from qsentry.common import masking
from qsentry.common.logging_setup import setup_logging
from qsentry.media.retention import DAY_NS, RetentionSweeper
from qsentry.media.storage import INDEX_NAME
base, mode, plain, escaped = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
log = base / "log.txt"
if mode == "product":
    setup_logging("INFO", str(log), ffmpeg_level=None)
else:
    handler = logging.FileHandler(log, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel("INFO")
masking.register_secret(plain)
masking.register_secret(escaped)
NOW = 1_795_651_200 * 1_000_000_000
old = NOW - 40 * DAY_NS
m = base / "m"
layout = m / plain / "20261001" / "0190a1b2-0000-7000-8000-00000000c0a9_clip.mp4"  # the product layout
indexed = m / f"{escaped}.jpg"  # any name with an index entry
layout.parent.mkdir(parents=True)
for f in (layout, indexed):
    f.write_bytes(b"evidence")
    os.utime(f, ns=(old, old))
(m / INDEX_NAME).write_text(json.dumps({"path": indexed.name, "created_ns": old, "kind": "snapshot"}) + "\\n")
hold = m / "legal_hold.json"
hold.write_bytes(b'{"event_ids": [], "paths": []}\\n')
(m / "dlog").mkdir()
first = RetentionSweeper(m, legal_hold_file=hold, destruction_log=m / "dlog").sweep(NOW)
hold.write_text(json.dumps({"event_ids": [], "paths": [], plain: 1, escaped: 2}))
second = RetentionSweeper(m, legal_hold_file=hold).sweep(NOW)
logging.shutdown()
print(json.dumps({"deleted": first.deleted, "hold_error": second.hold_error}))
"""


class LogLineTests(unittest.TestCase):
    def run_script(self, mode: str) -> tuple[list[str], list[str], dict]:
        """(the destruction-record lines, the unknown-key lines, the script's output) of a run."""
        with tempfile.TemporaryDirectory() as d:
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
                   "CUDA_VISIBLE_DEVICES": "", "ORT_DISABLE_TELEMETRY": "1"}
            done = subprocess.run([sys.executable, "-B", "-c", LOG_SCRIPT, d, mode, PLAIN, ESCAPED],
                                  capture_output=True, text=True, timeout=120, env=env, cwd=ROOT)
            self.assertEqual(done.returncode, 0, done.stderr)
            out = json.loads(done.stdout.strip().splitlines()[-1])
            lines = (Path(d) / "log.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(out["deleted"], 2)
        self.assertTrue(out["hold_error"].startswith(UNKNOWN), out)
        records = [line.split(RECORD, 1)[1] for line in lines if RECORD in line]
        unknown = [line for line in lines if UNKNOWN in line]
        self.assertEqual((len(records), len(unknown)), (2, 1), lines)
        return records, unknown, out

    def test_with_the_products_logging_only_a_secret_the_escaping_changes_shows(self):  # pin
        records, (unknown,), _ = self.run_script("product")
        by_kind = {json.loads(r)["kind"]: r for r in records}
        layout, indexed = by_kind[None], by_kind["snapshot"]
        # as it is in the line: masked by the handler
        self.assertIn('"path":"***/20261001/', layout)
        self.assertNotIn(PLAIN, layout + indexed + unknown)
        self.assertIn("'***'", unknown)
        # changed by the line's escaping: not found, shown escaped
        self.assertNotIn(ESCAPED, indexed + unknown)
        self.assertIn(json.dumps(ESCAPED)[1:-1], indexed)  # Q\"uote\\pw
        self.assertEqual(json.loads(indexed)["path"], f"{ESCAPED}.jpg")  # a reader gets the secret back
        self.assertIn(repr(ESCAPED), unknown)  # 'Q"uote\\pw'

    def test_without_the_products_logging_every_secret_shows(self):  # pin (library use)
        records, (unknown,), _ = self.run_script("library")
        by_kind = {json.loads(r)["kind"]: r for r in records}
        self.assertIn(f'"path":"{PLAIN}/20261001/', by_kind[None])
        self.assertIn(repr(PLAIN), unknown)
        self.assertIn(json.dumps(ESCAPED)[1:-1], by_kind["snapshot"])
        self.assertIn(repr(ESCAPED), unknown)


if __name__ == "__main__":
    unittest.main()
