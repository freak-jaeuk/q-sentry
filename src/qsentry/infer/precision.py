"""Inference precision policy (MUST-02 AC4, analysis 6.2 정밀도, R-P7).

Precision is chosen from the ISA flags visible to this process, not from the CPU model name,
because a VM can hide AMX. The effective precision is read back from the compiled model and
recorded with every result.

* AMX (amx_bf16 + amx_tile) -> bf16.
* Otherwise -> f32. INT8 on VNNI hosts needs an INT8 IR that passed the accuracy gate
  (MUST-02 AC5); none is packaged yet.
"""

from __future__ import annotations

from pathlib import Path


def cpu_flags(cpuinfo: str | Path = "/proc/cpuinfo") -> set[str]:
    try:
        text = Path(cpuinfo).read_text(encoding="ascii", errors="ignore")
    except OSError:
        return set()
    for line in text.splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return set()


def choose_precision(requested: str = "auto", flags: set[str] | None = None) -> str:
    if requested in ("bf16", "f32"):
        return requested
    if requested != "auto":
        raise ValueError(f"unsupported precision {requested!r}")
    flags = cpu_flags() if flags is None else flags
    if {"amx_bf16", "amx_tile"} <= flags:
        return "bf16"
    return "f32"


def isa_summary(flags: set[str] | None = None) -> dict:
    flags = cpu_flags() if flags is None else flags
    return {
        "amx": {"amx_bf16", "amx_tile"} <= flags,
        "amx_int8": "amx_int8" in flags,
        "avx512_vnni": "avx512_vnni" in flags,
        "avx_vnni": "avx_vnni" in flags,
        "avx512f": "avx512f" in flags,
        "avx2": "avx2" in flags,
    }
