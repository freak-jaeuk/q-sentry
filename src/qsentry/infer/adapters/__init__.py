"""Detector adapters: model-family specific input feeding and output decoding."""

from __future__ import annotations

from ..manifest import ModelManifest
from .base import DetectorAdapter


def make_adapter(manifest: ModelManifest, thresholds: dict[str, float] | None = None) -> DetectorAdapter:
    if manifest.decoder == "dfine":
        from .dfine import DFineAdapter

        return DFineAdapter(manifest, thresholds)
    raise ValueError(f"no adapter for decoder {manifest.decoder!r}")
