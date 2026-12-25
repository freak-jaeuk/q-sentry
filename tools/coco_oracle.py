"""Accuracy oracle for the ingest -> model path (MUST-02 AC5 groundwork).

Runs the packaged model through the product preprocessing (PyAV decode, swscale bilinear
stretch into a uint8 BGR buffer, PrePostProcessor inside the compiled model) on COCO val2017
images and scores the raw 80-class output with pycocotools. For comparison it also runs a
reference preprocessing (PIL bilinear) through the same compiled model.
Equal AP on the same images shows that the product path feeds the model correctly.

Needs pycocotools and PIL, which the project does not depend on, and the COCO val2017 images and
annotations below ``analysis/data/coco`` (not in the repository). Run it in an environment that has
them, for example:

    python3 tools/coco_oracle.py --images 500
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import qsentry  # noqa: E402,F401  (first: blocks OpenVINO's import-time telemetry)
import av  # noqa: E402
import numpy as np  # noqa: E402
import openvino as ov  # noqa: E402

from qsentry.common.clock import LiveClock  # noqa: E402
from qsentry.common.types import SampleMeta  # noqa: E402
from qsentry.infer.adapters import make_adapter  # noqa: E402
from qsentry.infer.manifest import load_manifest  # noqa: E402
from qsentry.infer.runtime import OpenVINODetector  # noqa: E402
from qsentry.ingest.resize import Resizer  # noqa: E402

COCO = ROOT / "analysis/data/coco"
VEH6 = [1, 2, 3, 4, 6, 8]  # person, bicycle, car, motorcycle, bus, truck (COCO category ids)


def frame_ours(path: Path, resizer: Resizer, h: int, w: int):
    with av.open(str(path)) as c:
        frame = next(c.decode(video=0))
    buf = np.empty((h, w, 3), np.uint8)
    info = resizer.resize_into(frame, buf)
    return buf, info


def frame_pil(path: Path, resizer: Resizer, h: int, w: int):
    from PIL import Image

    im = Image.open(path).convert("RGB")
    info = resizer.geometry(im.width, im.height)
    arr = np.asarray(im.resize((w, h), Image.BILINEAR))[:, :, ::-1]  # RGB -> BGR for the u8 BGR input
    return np.ascontiguousarray(arr), info


def run(det: OpenVINODetector, image_ids, coco_imgs, cat_ids, loader, resizer, h, w) -> list[dict]:
    results: list[dict] = []
    queue = ov.AsyncInferQueue(det.compiled, det.jobs)
    out_names = det._output_names

    def done(request, userdata):
        image_id = userdata
        outputs = {}
        for i, names in enumerate(out_names):
            data = request.get_output_tensor(i).data.copy()
            for name in names:
                outputs[name] = data
        labels = outputs["labels"].reshape(-1)
        boxes = outputs["boxes"].reshape(-1, 4)
        scores = outputs["scores"].reshape(-1)
        for lab, b, s in zip(labels, boxes, scores):
            results.append({"image_id": image_id, "category_id": cat_ids[int(lab)],
                            "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])], "score": float(s)})

    queue.set_callback(done)
    for image_id in image_ids:
        path = COCO / "val2017" / coco_imgs[image_id]["file_name"]
        buf, info = loader(path, resizer, h, w)
        meta = SampleMeta("oracle", 0, 0, 0, 0.0, 0, 0, "recv", 0, info)
        queue.start_async(det.adapter.inputs(buf, meta), image_id)
    queue.wait_all()
    return results


def score(gt, results, image_ids) -> dict:
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(results)
        out = {}
        e = COCOeval(gt, dt, "bbox")
        e.params.imgIds = image_ids
        e.evaluate(); e.accumulate(); e.summarize()
        out["AP"] = round(100 * float(e.stats[0]), 2)
        per = []
        for cid in VEH6:
            e = COCOeval(gt, dt, "bbox")
            e.params.imgIds = image_ids
            e.params.catIds = [cid]
            e.evaluate(); e.accumulate(); e.summarize()
            per.append(e.stats[0])
            if cid == 1:
                out["person_AP"] = round(100 * float(e.stats[0]), 2)
        valid = [x for x in per if x >= 0]
        out["veh6"] = round(100 * float(np.mean(valid)), 2) if valid else None
    return out


def main() -> None:
    from pycocotools.coco import COCO as CocoApi

    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=500)
    ap.add_argument("--precisions", default="bf16,f32")
    ap.add_argument("--out", default=str(ROOT / "out/coco_oracle.json"))
    args = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        gt = CocoApi(str(COCO / "annotations/instances_val2017.json"))
    cat_ids = sorted(gt.getCatIds())  # D-FINE label i -> i-th sorted COCO category id
    image_ids = sorted(gt.getImgIds())[: args.images]
    manifest = load_manifest(ROOT / "models/dfine-n-coco/manifest.json")
    adapter = make_adapter(manifest)
    h, w = manifest.preprocess.size_hw
    resizer = Resizer(w, h, manifest.preprocess.resize, manifest.preprocess.interpolation)
    clock = LiveClock()
    report = {"images": len(image_ids), "model": manifest.full_id, "runs": {}}
    for prec in args.precisions.split(","):
        det = OpenVINODetector(manifest, adapter, clock_for=lambda m: clock, precision=prec)
        for name, loader in (("product_pyav_swscale", frame_ours), ("reference_pil", frame_pil)):
            t0 = time.perf_counter()
            res = run(det, image_ids, gt.imgs, cat_ids, loader, resizer, h, w)
            report["runs"][f"{prec}/{name}"] = {**score(gt, res, image_ids), "seconds": round(time.perf_counter() - t0, 1),
                                                "precision_effective": det.precision}
            print(prec, name, report["runs"][f"{prec}/{name}"], flush=True)
        # run()'s own queue on det.compiled finished (wait_all) and was dropped when run() returned
        det.close()  # so its compiled model and threads go before the next precision's are made
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
