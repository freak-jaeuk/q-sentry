"""Make small H.264 test clips with people and vehicles from a CC BY COCO image.

The clip pans a 1280x720 window across an upscaled COCO val2017 image (licence: CC BY 2.0).
Variants: 25 fps IPPP, 25 fps IBBP (2 B-frames), 30 fps and 29.97 fps.

Encoding uses libx264 from the development PyAV wheel (GPL). The generated clips are test data
only; nothing from this script ships in the product.

Usage:  python3 tools/make_test_clips.py [--out tests/data/clips] [--seconds 8]
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "tests/data/golden/000000192670.jpg"
VARIANTS = [
    ("people_720p25_ippp.mp4", Fraction(25), 0),
    ("people_720p25_ibbp.mp4", Fraction(25), 2),
    ("people_720p30_ippp.mp4", Fraction(30), 0),
    ("people_720p2997_ippp.mp4", Fraction(30000, 1001), 0),
]


def load_canvas(path: Path, height: int = 1080) -> np.ndarray:
    with av.open(str(path)) as c:
        frame = next(c.decode(video=0))
    width = int(round(frame.width * height / frame.height))
    return frame.reformat(width=width, height=height, format="rgb24", interpolation="BICUBIC").to_ndarray()


def write_clip(path: Path, canvas: np.ndarray, rate: Fraction, bframes: int, seconds: float) -> int:
    h, w = 720, 1280
    n = int(round(float(rate) * seconds))
    max_x = canvas.shape[1] - w
    y0 = (canvas.shape[0] - h) // 2
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"bf": str(bframes), "g": str(int(round(float(rate) * 2))), "crf": "26", "preset": "veryfast",
                          "x264-params": "scenecut=0"}
        for i in range(n):
            x = int(round(max_x * i / max(1, n - 1)))
            crop = np.ascontiguousarray(canvas[y0:y0 + h, x:x + w])
            frame = av.VideoFrame.from_ndarray(crop, format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "tests/data/clips"))
    ap.add_argument("--seconds", type=float, default=8.0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    canvas = load_canvas(IMAGE)
    for name, rate, bf in VARIANTS:
        n = write_clip(out / name, canvas, rate, bf, args.seconds)
        print(f"{name}: {n} frames, {rate} fps, bf={bf}, {(out / name).stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
