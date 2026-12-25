"""Registered secrets of equal length are replaced in the order of their text, in every process (dev
batch 1, seventh round, second pass, after the adversarial review of the round, N5; the old order
dates from before dev batch 1).

``masking.register_secret`` kept the secrets longest first with ``sorted(..., key=len, reverse=True)``,
so secrets of equal length kept the order of the set, which depends on the process's hash seed
(``PYTHONHASHSEED``, random by default). Two registered secrets of equal length that overlap in a
text were then masked differently in different processes: with 'abcX' and 'Xdef', 'login abcXdef
failed' became 'login abc*** failed' for some seeds and 'login ***def failed' for others (each shows a
part of one secret, as any replacement order of overlapping secrets does). Now the key is
``(-len(s), s)``: longest first as before, and equal lengths in the order of their text.

The test is RED: it fails on the tree of the first pass of the seventh round (two outputs).
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest

from tests import ROOT
from tests.unit.test_dev1_j_root_mask import registered
from qsentry.common import masking

# A child process (the guard line first): two overlapping secrets of equal length, one text.
CHILD = ("import sys; sys.modules.setdefault('openvino.tools.ovc', None)\n"
         "from qsentry.common import masking\n"
         "masking.register_secret('abcX')\n"
         "masking.register_secret('Xdef')\n"
         "print(masking.mask_text('login abcXdef failed'))\n")


class SecretOrderTests(unittest.TestCase):
    def test_equal_lengths_are_masked_in_the_order_of_their_text_in_every_process(self):  # RED: two outputs
        outputs = {}
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1",
               "CUDA_VISIBLE_DEVICES": "", "ORT_DISABLE_TELEMETRY": "1"}
        for seed in range(8):
            done = subprocess.run([sys.executable, "-B", "-c", CHILD], capture_output=True, text=True, timeout=120,
                                  env={**env, "PYTHONHASHSEED": str(seed)}, cwd=ROOT)
            self.assertEqual(done.returncode, 0, done.stderr)
            outputs[seed] = done.stdout.strip()
        # 'Xdef' sorts before 'abcX' ('X' < 'a'), so it is replaced first in every process
        self.assertEqual(set(outputs.values()), {"login abc*** failed"}, outputs)
        # in this process too, among secrets of other lengths: longest first, then by text
        mine = ("zz9", "abcX", "longer1", "Xdef")
        with registered(*mine):
            order = [s for s in masking._secrets_longest_first if s in mine]
        self.assertEqual(order, ["longer1", "Xdef", "abcX", "zz9"])


if __name__ == "__main__":
    unittest.main()
