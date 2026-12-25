"""Write the golden-image expectations used by the adapter contract test.

Runs the packaged model on tests/data/golden/*.jpg in each precision available on this host and
stores the detections (product classes, manifest thresholds) in tests/data/golden/expected.json.
Re-run only when the model package or the adapter changes on purpose, and review the diff.

Usage:  PYTHONPATH=src python3 tools/make_golden.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import av  # noqa: E402
import numpy as np  # noqa: E402

from qsentry.common.clock import LiveClock  # noqa: E402
from qsentry.common.types import SampleMeta  # noqa: E402
from qsentry.infer.adapters import make_adapter  # noqa: E402
from qsentry.infer.manifest import load_manifest  # noqa: E402
from qsentry.infer.precision import choose_precision  # noqa: E402
from qsentry.infer.runtime import OpenVINODetector  # noqa: E402
from qsentry.ingest.resize import Resizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/data/golden"
MANIFEST = ROOT / "models/dfine-n-coco/manifest.json"


def run_image(det: OpenVINODetector, resizer: Resizer, path: Path) -> list[list]:
    with av.open(str(path)) as c:
        frame = next(c.decode(video=0))
    h, w = det.manifest.preprocess.size_hw
    buf = np.empty((h, w, 3), np.uint8)
    info = resizer.resize_into(frame, buf)
    meta = SampleMeta("golden", 0, 0, 0, 0.0, 0, 0, "recv", 0, info)
    d = det.infer_sync(buf, meta)
    return [[int(c), round(float(s), 4), *[round(float(x), 2) for x in b]] for b, s, c in zip(d.boxes, d.scores, d.classes)]


def main() -> None:
    manifest = load_manifest(MANIFEST)
    adapter = make_adapter(manifest)
    h, w = manifest.preprocess.size_hw
    resizer = Resizer(w, h, manifest.preprocess.resize, manifest.preprocess.interpolation)
    clock = LiveClock()
    precisions = ["f32"] + (["bf16"] if choose_precision("auto") == "bf16" else [])
    out = {"model": manifest.full_id, "model_sha256": manifest.sha256, "thresholds": adapter.thresholds,
           "format": "[product_class, score, x1, y1, x2, y2] in source pixels", "images": {}}
    for prec in precisions:
        det = OpenVINODetector(manifest, adapter, clock_for=lambda m: clock, precision=prec)
        for img in sorted(GOLDEN.glob("*.jpg")):
            out["images"].setdefault(img.name, {})[prec] = run_image(det, resizer, img)
        det.close()  # its compiled model and threads go before the next precision's are made
    path = GOLDEN / "expected.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name, per in out["images"].items():
        print(name, {p: len(v) for p, v in per.items()})


if __name__ == "__main__":
    main()
