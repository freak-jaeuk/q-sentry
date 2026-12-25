"""Adapter for D-FINE / DEIM style DETR exports (labels, boxes, scores; NMS-free).

Export contract (the input and output names are in the model's ``manifest.json``):

* inputs: ``images`` [N,3,H,W] float32 RGB in 0..1 (stretch resize), and
  ``orig_target_sizes`` [N,2] int64 = [width, height];
* outputs: ``labels`` [N,300] int64 (0..79, contiguous COCO order), ``boxes`` [N,300,4]
  float32 xyxy scaled by ``orig_target_sizes``, ``scores`` [N,300] float32 (sigmoid).

The adapter feeds uint8 BGR NHWC frames; the PrePostProcessor converts them inside the
compiled model. With stretch resize it passes the source size as ``orig_target_sizes`` so the
boxes come out in source pixels directly; with letterbox it passes the model input size and
maps the boxes back through the resize geometry.
"""

from __future__ import annotations

import numpy as np

from ...common.types import NUM_PRODUCT_CLASSES, Detections, ProductClass, ResizeMode, SampleMeta
from ..manifest import ModelManifest
from ..nms import nms


def _find_input(model, wanted: str):
    for port in model.inputs:
        if wanted in port.get_names():
            return port
    raise ValueError(f"model has no input named {wanted!r}; inputs: {[sorted(p.get_names()) for p in model.inputs]}")


class DFineAdapter:
    def __init__(self, manifest: ModelManifest, thresholds: dict[str, float] | None = None) -> None:
        self.manifest = manifest
        self.image_input = manifest.input_names.get("image", "images")
        self.size_input = manifest.input_names.get("orig_size", "orig_target_sizes")
        self.out_labels = manifest.output_names.get("labels", "labels")
        self.out_boxes = manifest.output_names.get("boxes", "boxes")
        self.out_scores = manifest.output_names.get("scores", "scores")
        self.h, self.w = manifest.preprocess.size_hw

        max_label = max(manifest.class_map) if manifest.class_map else 0
        self._lut = np.full(max(max_label + 1, 1), -1, dtype=np.int16)
        for label, cls in manifest.class_map.items():
            self._lut[label] = int(cls)
        thr = dict(manifest.default_thresholds)
        for name, value in (thresholds or {}).items():
            thr[ProductClass.from_name(name)] = float(value)
        self._thr = np.ones(NUM_PRODUCT_CLASSES, dtype=np.float32)  # unmapped classes never pass
        for cls, value in thr.items():
            self._thr[int(cls)] = value
        self.thresholds = {cls.label: float(self._thr[int(cls)]) for cls in ProductClass}

    # ------------------------------------------------------------------ model setup
    def configure_model(self, model, ppp_module):
        import openvino as ov

        image_port = _find_input(model, self.image_input)
        size_port = _find_input(model, self.size_input)
        model.reshape({image_port: ov.PartialShape([1, 3, self.h, self.w]), size_port: ov.PartialShape([1, 2])})

        pre = self.manifest.preprocess
        ppp = ppp_module.PrePostProcessor(model)
        inp = ppp.input(self.image_input)
        inp.tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(ppp_module.ColorFormat.BGR)
        inp.model().set_layout(ov.Layout(pre.model_layout))
        steps = inp.preprocess().convert_element_type(ov.Type.f32)
        if pre.color == "RGB":
            steps = steps.convert_color(ppp_module.ColorFormat.RGB)
        if pre.scale:
            steps = steps.scale(pre.scale)
        if pre.mean:
            steps = steps.mean(list(pre.mean))
        if pre.std:
            steps = steps.scale(list(pre.std))
        return ppp.build()

    # ------------------------------------------------------------------ per frame
    def inputs(self, frame: np.ndarray, meta: SampleMeta) -> dict[str, np.ndarray]:
        r = meta.resize
        if r.mode is ResizeMode.STRETCH:
            size = np.array([[r.src_w, r.src_h]], dtype=np.int64)
        else:
            size = np.array([[r.dst_w, r.dst_h]], dtype=np.int64)
        return {self.image_input: frame[None], self.size_input: size}

    def decode(self, outputs: dict[str, np.ndarray], meta: SampleMeta) -> Detections:
        labels = np.asarray(outputs[self.out_labels]).reshape(-1)
        boxes = np.asarray(outputs[self.out_boxes], dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(outputs[self.out_scores], dtype=np.float32).reshape(-1)

        valid = (labels >= 0) & (labels < self._lut.shape[0])
        cls = np.full(labels.shape, -1, dtype=np.int16)
        cls[valid] = self._lut[labels[valid]]
        mapped = cls >= 0
        thr = np.where(mapped, self._thr[np.clip(cls, 0, None)], np.inf)
        keep = mapped & (scores >= thr)
        if not np.any(keep):
            return Detections.empty()
        boxes, scores, cls = boxes[keep], scores[keep], cls[keep]

        r = meta.resize
        if r.mode is not ResizeMode.STRETCH:
            boxes = r.boxes_to_source(boxes)
        boxes[:, 0] = np.clip(boxes[:, 0], 0, r.src_w)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, r.src_w)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, r.src_h)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, r.src_h)

        if self.manifest.nms_iou is not None:
            idx = nms(boxes, scores, self.manifest.nms_iou, classes=cls, max_keep=self.manifest.max_detections)
        else:
            idx = np.argsort(-scores, kind="stable")[: self.manifest.max_detections]
        return Detections(boxes=boxes[idx].astype(np.float32, copy=False),
                          scores=scores[idx].astype(np.float32, copy=False),
                          classes=cls[idx].astype(np.int16, copy=False))
