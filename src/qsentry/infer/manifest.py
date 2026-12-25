"""Model package manifest (subset of analysis 7.5 (2)) with integrity checks.

A model package is a directory with ``manifest.json``, the OpenVINO IR files it lists and the
licence texts. Loading verifies the sha256 of every listed file. The signature (ECDSA) and
golden-frame fields of the full manifest come with the model-management work (M-04).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from ..common.types import ProductClass, ResizeMode


class ManifestError(ValueError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class Preprocess:
    size_hw: tuple[int, int]
    resize: ResizeMode
    interpolation: str
    color: str  # colour order the model expects: "RGB" or "BGR"
    scale: float | None  # divide by this after converting to float (255.0 -> 0..1)
    mean: tuple[float, float, float] | None
    std: tuple[float, float, float] | None
    model_layout: str  # layout of the model's image input, e.g. "NCHW"


@dataclass(frozen=True, slots=True)
class ModelManifest:
    root: Path
    model_id: str
    version: str
    decoder: str
    xml: Path
    bin: Path
    files_sha256: dict[str, str]
    preprocess: Preprocess
    input_names: dict[str, str]
    output_names: dict[str, str]
    class_map: dict[int, ProductClass]
    default_thresholds: dict[ProductClass, float]
    max_detections: int
    nms_iou: float | None
    source: dict = field(default_factory=dict)
    licences: list[str] = field(default_factory=list)
    validated: dict = field(default_factory=dict)
    manifest_sha256: str = ""  # sha256 of the manifest.json bytes (class map, thresholds, NMS, cap)

    @property
    def full_id(self) -> str:
        return f"{self.model_id}@{self.version}"

    @property
    def sha256(self) -> str:
        """Hash identifying the exact model files (sha256 over the sorted per-file hashes)."""
        joined = "".join(f"{k}:{v};" for k, v in sorted(self.files_sha256.items()))
        return hashlib.sha256(joined.encode()).hexdigest()


def load_manifest(path: str | Path, verify: bool = True) -> ModelManifest:
    path = Path(path)
    if path.is_dir():
        path = path / "manifest.json"
    try:
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read manifest {path}: {exc}") from None
    root = path.parent

    def need(obj: dict, key: str, where: str):
        if key not in obj:
            raise ManifestError(f"manifest {where}: missing '{key}'")
        return obj[key]

    files = need(data, "files", "root")
    if not isinstance(files, dict) or not files:
        raise ManifestError("manifest 'files' must map file names to sha256")
    xml_name = next((n for n in files if n.endswith(".xml")), None)
    bin_name = next((n for n in files if n.endswith(".bin")), None)
    if not xml_name or not bin_name:
        raise ManifestError("manifest 'files' must list the IR .xml and .bin")
    if verify:
        for name, expected in files.items():
            fpath = root / name
            if not fpath.is_file():
                raise ManifestError(f"model file missing: {fpath}")
            actual = sha256_file(fpath)
            if actual != expected:
                raise ManifestError(f"sha256 mismatch for {name}: expected {expected[:12]}…, got {actual[:12]}…")

    pre = need(data, "preprocess", "root")
    size = need(pre, "size_hw", "preprocess")
    preprocess = Preprocess(
        size_hw=(int(size[0]), int(size[1])),
        resize=ResizeMode(need(pre, "resize", "preprocess")),
        interpolation=str(pre.get("interpolation", "bilinear")),
        color=str(need(pre, "color", "preprocess")).upper(),
        scale=float(pre["scale"]) if pre.get("scale") else None,
        mean=tuple(pre["mean"]) if pre.get("mean") else None,
        std=tuple(pre["std"]) if pre.get("std") else None,
        model_layout=str(pre.get("model_layout", "NCHW")),
    )
    if preprocess.color not in ("RGB", "BGR"):
        raise ManifestError("preprocess.color must be RGB or BGR")

    class_map: dict[int, ProductClass] = {}
    for label, name in need(data, "class_map", "root").items():
        try:
            class_map[int(label)] = ProductClass.from_name(name)
        except KeyError:
            raise ManifestError(f"class_map: unknown product class {name!r}") from None
    thresholds = {ProductClass.from_name(k): float(v) for k, v in data.get("default_thresholds", {}).items()}
    for cls in set(class_map.values()):
        thresholds.setdefault(cls, 0.5)

    nms = data.get("nms")
    return ModelManifest(
        root=root,
        model_id=str(need(data, "model_id", "root")),
        version=str(need(data, "version", "root")),
        decoder=str(need(data, "decoder", "root")),
        xml=root / xml_name,
        bin=root / bin_name,
        files_sha256=dict(files),
        preprocess=preprocess,
        input_names=dict(data.get("input_names", {})),
        output_names=dict(data.get("output_names", {})),
        class_map=class_map,
        default_thresholds=thresholds,
        max_detections=int(data.get("max_detections", 100)),
        nms_iou=float(nms["iou"]) if isinstance(nms, dict) and nms.get("iou") else None,
        source=dict(data.get("source", {})),
        licences=list(data.get("licences", [])),
        validated=dict(data.get("validated", {})),
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
    )
