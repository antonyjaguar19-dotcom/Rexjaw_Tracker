"""Resampling and image I/O for plate renders.

Coordinates are RexJaw plate pixels: top-left origin, first pixel centre at
(0.5, 0.5).  Outside the source image, samples are black with zero alpha.

Filters: "nearest", "bilinear" (exact, NumPy, float64 weights), "bicubic" and
"lanczos" (OpenCV `remap`, whose interpolation weights are quantised to 1/32
pixel).  The distortion maps themselves come from the lens team
(`rexjaw.core.lens.stmap.eval_grid`); this module only samples images.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FILTERS = ("bilinear", "nearest", "bicubic", "lanczos")


def sample(img: np.ndarray, xy: np.ndarray, filt: str = "bilinear") -> np.ndarray:
    """Sample (H, W, C) img at (h', w', 2) pixel positions -> (h', w', C) float32."""
    img = np.asarray(img, np.float32)
    x = np.asarray(xy[..., 0], np.float64)
    y = np.asarray(xy[..., 1], np.float64)
    bad = ~(np.isfinite(x) & np.isfinite(y))
    x = np.where(bad, -1e6, x)
    y = np.where(bad, -1e6, y)
    if filt == "nearest":
        out = _nearest(img, x, y)
    elif filt == "bilinear":
        out = _bilinear(img, x, y)
    elif filt in ("bicubic", "lanczos"):
        out = _cv2(img, x, y, filt)
    else:
        raise ValueError(f"unknown filter {filt!r}; choose from {FILTERS}")
    out[bad] = 0.0
    return out


def _nearest(img, x, y):
    h, w = img.shape[:2]
    i = np.floor(x).astype(np.int64)
    j = np.floor(y).astype(np.int64)
    ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
    out = np.zeros(x.shape + img.shape[2:], np.float32)
    out[ok] = img[j[ok], i[ok]]
    return out


def _bilinear(img, x, y):
    """Bilinear with zero outside the image (texels at integer + 0.5)."""
    h, w = img.shape[:2]
    pad = np.zeros((h + 2, w + 2) + img.shape[2:], np.float32)
    pad[1:-1, 1:-1] = img
    fx = np.clip(x - 0.5, -1.0, w) + 1.0          # in padded texel coordinates
    fy = np.clip(y - 0.5, -1.0, h) + 1.0
    i0 = np.minimum(np.floor(fx).astype(np.int64), w)
    j0 = np.minimum(np.floor(fy).astype(np.int64), h)
    ax = (fx - i0)[..., None]
    ay = (fy - j0)[..., None]
    a, b = pad[j0, i0].astype(np.float64), pad[j0, i0 + 1].astype(np.float64)
    c, d = pad[j0 + 1, i0].astype(np.float64), pad[j0 + 1, i0 + 1].astype(np.float64)
    return ((a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay).astype(np.float32)


def _cv2(img, x, y, filt):
    import cv2

    interp = cv2.INTER_CUBIC if filt == "bicubic" else cv2.INTER_LANCZOS4
    mx = (x - 0.5).astype(np.float32)
    my = (y - 0.5).astype(np.float32)
    c = img.shape[2] if img.ndim == 3 else 1
    chans = [cv2.remap(np.ascontiguousarray(img[..., k] if c > 1 else img), mx, my, interp,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0) for k in range(c)]
    return np.stack(chans, -1) if c > 1 else chans[0]


# ----------------------------------------------------------------------- I/O


def frame_path(pattern: str, frame: int) -> str:
    """Replace a #### (or %04d) token with the frame number."""
    import re

    m = re.search(r"#+", pattern)
    if m:
        return pattern[:m.start()] + f"{frame:0{len(m.group(0))}d}" + pattern[m.end():]
    m = re.search(r"%0?(\d*)d", pattern)
    if m:
        return pattern[:m.start()] + f"{frame:0{int(m.group(1) or 0)}d}" + pattern[m.end():]
    if frame is None:
        return pattern
    p = Path(pattern)
    return str(p.with_name(f"{p.stem}.{frame:04d}{p.suffix}"))


def read_plate(camera, frame: int) -> np.ndarray:
    """Full-resolution float32 RGBA of a camera's plate at a plate frame."""
    from rexjaw.core import image_io
    from rexjaw.core.footage import detect

    if not camera.footage:
        raise ValueError(f"camera {camera.name!r} has no footage")
    seq = detect(camera.footage)
    if not seq.has(int(frame)):
        raise FileNotFoundError(f"{camera.name}: no plate frame {frame}")
    return image_io.read(seq.path(int(frame)), image_io.footage_layer(camera)).astype(np.float32)


def read_image(path: str) -> np.ndarray:
    from rexjaw.core import image_io

    return image_io.read(path).astype(np.float32)


def write_image(path: str, rgba: np.ndarray, half: bool = True, attrs: dict | None = None) -> str:
    """EXR keeps float values (half or 32-bit); JPEG/PNG get 8 bits (values clipped)."""
    import OpenImageIO as oiio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    rgba = np.ascontiguousarray(rgba, np.float32)
    h, w = rgba.shape[:2]
    c = rgba.shape[2] if rgba.ndim == 3 else 1
    exr = path.lower().endswith(".exr")
    if not exr and c == 4 and path.lower().endswith((".jpg", ".jpeg")):
        rgba, c = np.ascontiguousarray(rgba[..., :3]), 3
    fmt = (oiio.HALF if half else oiio.FLOAT) if exr else oiio.UINT8
    spec = oiio.ImageSpec(w, h, c, fmt)
    if exr:
        spec.attribute("compression", "zip")
    else:
        rgba = np.clip(rgba, 0.0, 1.0)
        if path.lower().endswith((".jpg", ".jpeg")):
            spec.attribute("Compression", "jpeg:95")
    for k, v in (attrs or {}).items():
        spec.attribute(k, str(v))
    out = oiio.ImageOutput.create(path)
    if out is None or not out.open(path, spec):
        raise OSError(f"cannot write {path}: {oiio.geterror()}")
    ok = out.write_image(rgba)
    out.close()
    if not ok:
        raise OSError(f"cannot write {path}")
    return path
