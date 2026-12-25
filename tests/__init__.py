"""Q-SENTRY tests (stdlib unittest). Run: tools/run_tests.sh"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import qsentry  # noqa: E402,F401  (blocks OpenVINO's import-time telemetry before any test imports openvino)
