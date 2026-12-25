"""Resize sampled frames into the model input buffer with swscale (via PyAV).

Only sampled frames are converted (analysis 6.2 전처리). The conversion YUV -> BGR24 and the
scaling happen in one swscale call. Colour order, normalisation and layout are left to the
OpenVINO PrePostProcessor inside the compiled model.

swscale runs single-threaded (``threads=1``). PyAV 19's default (``threads=0``, automatic) starts
one slice worker per CPU of the process affinity for every resizing thread, i.e. channels x CPUs
extra threads, with no CPU benefit at this frame size.
"""

from __future__ import annotations

import numpy as np

from ..common.types import ResizeInfo, ResizeMode

_INTERPOLATIONS = {"bilinear": "BILINEAR", "area": "AREA", "bicubic": "BICUBIC", "fast_bilinear": "FAST_BILINEAR"}


class Resizer:
    def __init__(
        self,
        dst_w: int,
        dst_h: int,
        mode: ResizeMode | str = ResizeMode.STRETCH,
        interpolation: str = "bilinear",
        pad_value: int = 114,
    ) -> None:
        if dst_w <= 0 or dst_h <= 0:
            raise ValueError("destination size must be positive")
        self.dst_w = int(dst_w)
        self.dst_h = int(dst_h)
        self.mode = ResizeMode(mode)
        key = interpolation.lower()
        if key not in _INTERPOLATIONS:
            raise ValueError(f"unknown interpolation {interpolation!r}")
        self.interpolation = _INTERPOLATIONS[key]
        self.pad_value = int(pad_value)
        self._geometry_cache: dict[tuple[int, int], ResizeInfo] = {}

    def geometry(self, src_w: int, src_h: int) -> ResizeInfo:
        key = (src_w, src_h)
        info = self._geometry_cache.get(key)
        if info is not None:
            return info
        if self.mode is ResizeMode.STRETCH:
            info = ResizeInfo(
                mode=self.mode, src_w=src_w, src_h=src_h, dst_w=self.dst_w, dst_h=self.dst_h,
                scale_x=self.dst_w / src_w, scale_y=self.dst_h / src_h,
            )
        else:
            scale = min(self.dst_w / src_w, self.dst_h / src_h)
            new_w = max(1, min(self.dst_w, int(round(src_w * scale))))
            new_h = max(1, min(self.dst_h, int(round(src_h * scale))))
            info = ResizeInfo(
                mode=self.mode, src_w=src_w, src_h=src_h, dst_w=self.dst_w, dst_h=self.dst_h,
                scale_x=new_w / src_w, scale_y=new_h / src_h,
                pad_x=(self.dst_w - new_w) // 2, pad_y=(self.dst_h - new_h) // 2,
            )
        self._geometry_cache[key] = info
        return info

    def resize_into(self, frame, out: np.ndarray) -> ResizeInfo:
        """Convert ``frame`` (a PyAV VideoFrame) into ``out`` (dst_h x dst_w x 3, uint8, BGR)."""
        if out.shape != (self.dst_h, self.dst_w, 3) or out.dtype != np.uint8:
            raise ValueError(f"output buffer must be uint8 {(self.dst_h, self.dst_w, 3)}, got {out.dtype} {out.shape}")
        info = self.geometry(frame.width, frame.height)
        if info.mode is ResizeMode.STRETCH:
            converted = frame.reformat(width=self.dst_w, height=self.dst_h, format="bgr24",
                                       interpolation=self.interpolation, threads=1)
            np.copyto(out, converted.to_ndarray())
        else:
            new_w = int(round(info.src_w * info.scale_x))
            new_h = int(round(info.src_h * info.scale_y))
            converted = frame.reformat(width=new_w, height=new_h, format="bgr24", interpolation=self.interpolation,
                                       threads=1)
            out.fill(self.pad_value)
            out[info.pad_y:info.pad_y + new_h, info.pad_x:info.pad_x + new_w] = converted.to_ndarray()
        return info
