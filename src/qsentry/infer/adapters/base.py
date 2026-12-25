"""Detector adapter contract (analysis 7.5 (1)).

An adapter sits between the OpenVINO runtime and the tracker. It absorbs the differences
between model families:

* ``inputs`` turns one resized uint8 BGR frame (H, W, 3) plus its metadata into the
  compiled model's input dict. Colour order, scaling and layout are done by the
  PrePostProcessor inside the compiled model, built by ``configure_ppp``.
* ``decode`` turns the raw output tensors into ``Detections`` in source-frame pixel
  coordinates with product class ids, applies per-class thresholds, optional NMS and the
  detection cap.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ...common.types import Detections, SampleMeta
from ..manifest import ModelManifest


class DetectorAdapter(Protocol):
    manifest: ModelManifest

    def configure_model(self, model, ppp_module) -> object:
        """Reshape to static shapes and attach pre-processing; return the model to compile."""

    def inputs(self, frame: np.ndarray, meta: SampleMeta) -> dict[str, np.ndarray]:
        """Input tensors for one frame (batch 1)."""

    def decode(self, outputs: dict[str, np.ndarray], meta: SampleMeta) -> Detections:
        """Detections in source pixel coordinates."""
