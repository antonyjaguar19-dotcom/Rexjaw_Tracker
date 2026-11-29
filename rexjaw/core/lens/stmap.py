"""Undistort / redistort maps (STMaps), the overscan box and viewport warp maps.

STMap orientation (the convention compositing packages expect):

* One map pixel per output pixel. Its R channel is s = x_src / W_src and its
  G channel is t = 1 - y_src / H_src, where (x_src, y_src) is the source
  position in RexJaw pixels (top-left origin, first pixel centre at 0.5) and
  W_src, H_src the source image size. In other words s, t are normalised
  coordinates with the origin at the **bottom-left** of the source image.
  The map is sampled at output pixel centres.
* Undistort map: output = the undistorted image (plate size plus overscan);
  source = the plate. s, t point at where each ideal pixel sits on the plate.
* Redistort map: output = the plate-size distorted image; source = the
  undistorted image *with its overscan* (so a render made at the overscan size
  goes back onto the plate exactly).
* Pixels with no source (outside the lens' valid domain) get s = t = -1.

Files are 32-bit float OpenEXR with exactly the channels R and G.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rexjaw.core.lens import LensContext, LensModel

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 in ideal pixels (x1, y1 exclusive)


def eval_grid(model: LensModel, p, ctx: LensContext, direction: str, x0: float, y0: float,
              dx: float, dy: float, nx: int, ny: int) -> np.ndarray:
    """distort/undistort at x0 + i*dx, y0 + j*dy -> float32 (ny, nx, 2) pixels."""
    g = getattr(model, "grid", None)
    if g is not None:
        return g(p, ctx, direction, x0, y0, dx, dy, nx, ny)
    from rexjaw.core.lens.models import _numpy_grid

    return _numpy_grid(model, p, ctx, direction, x0, y0, dx, dy, nx, ny)


def border_points(w: int, h: int, n: int = 256) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)
    top = np.c_[t * w, np.zeros(n)]
    bottom = np.c_[t * w, np.full(n, float(h))]
    left = np.c_[np.zeros(n), t * h]
    right = np.c_[np.full(n, float(w)), t * h]
    return np.concatenate([top, bottom, left, right])


def overscan_box(model: LensModel, p, ctx: LensContext, max_factor: float = 3.0) -> Box:
    """Smallest box, centred on the plate centre and at least the plate size,
    that holds the whole undistorted plate. Whole pixels."""
    w, h = ctx.width_px, ctx.height_px
    u = model.undistort(border_points(w, h), p, ctx)
    u = u[np.isfinite(u).all(1)]
    if not len(u):
        return 0, 0, w, h
    ox = max(0.0, float(np.max(np.abs(u[:, 0] - w / 2))) - w / 2)
    oy = max(0.0, float(np.max(np.abs(u[:, 1] - h / 2))) - h / 2)
    ox = int(math.ceil(min(ox, w * (max_factor - 1) / 2) - 1e-6))
    oy = int(math.ceil(min(oy, h * (max_factor - 1) / 2) - 1e-6))
    return -ox, -oy, w + ox, h + oy


def union_box(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def undistort_stmap(model: LensModel, p, ctx: LensContext, box: Box | None = None) -> np.ndarray:
    """(H', W', 2) float32 s, t map. box = output area in ideal px (default: plate)."""
    w, h = ctx.width_px, ctx.height_px
    x0, y0, x1, y1 = box or (0, 0, w, h)
    src = eval_grid(model, p, ctx, "distort", x0 + 0.5, y0 + 0.5, 1.0, 1.0, x1 - x0, y1 - y0).astype(np.float64)
    st = np.empty(src.shape, np.float32)
    st[..., 0] = src[..., 0] / w
    st[..., 1] = 1.0 - src[..., 1] / h
    st[~np.isfinite(st)] = -1.0
    return st


def redistort_stmap(model: LensModel, p, ctx: LensContext, box: Box | None = None) -> np.ndarray:
    """(H, W, 2) float32 s, t map from the plate back into the (overscan) undistorted image."""
    w, h = ctx.width_px, ctx.height_px
    x0, y0, x1, y1 = box or (0, 0, w, h)
    src = eval_grid(model, p, ctx, "undistort", 0.5, 0.5, 1.0, 1.0, w, h).astype(np.float64)
    st = np.empty(src.shape, np.float32)
    st[..., 0] = (src[..., 0] - x0) / (x1 - x0)
    st[..., 1] = 1.0 - (src[..., 1] - y0) / (y1 - y0)
    st[~np.isfinite(st)] = -1.0
    return st


def st_to_pixels(st: np.ndarray, src_w: int, src_h: int, origin: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Decode s, t back to source pixels (origin = source box top-left)."""
    out = np.empty(st.shape, np.float64)
    out[..., 0] = origin[0] + st[..., 0].astype(np.float64) * src_w
    out[..., 1] = origin[1] + (1.0 - st[..., 1].astype(np.float64)) * src_h
    return out


def sample_bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear sample of an (H, W, C) map at pixel coords (centres at +0.5)."""
    h, w = img.shape[:2]
    fx = np.clip(x - 0.5, 0, w - 1)
    fy = np.clip(y - 0.5, 0, h - 1)
    i0 = np.minimum(np.floor(fx).astype(np.int64), w - 2)
    j0 = np.minimum(np.floor(fy).astype(np.int64), h - 2)
    ax, ay = (fx - i0)[..., None], (fy - j0)[..., None]
    a = img[j0, i0].astype(np.float64)
    b = img[j0, i0 + 1].astype(np.float64)
    c = img[j0 + 1, i0].astype(np.float64)
    d = img[j0 + 1, i0 + 1].astype(np.float64)
    return (a * (1 - ax) + b * ax) * (1 - ay) + (c * (1 - ax) + d * ax) * ay


def write_stmap(path: str | Path, st: np.ndarray, attrs: dict[str, str] | None = None) -> Path:
    """Write a 32-bit float EXR with channels R, G."""
    import OpenImageIO as oiio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = st.shape[:2]
    spec = oiio.ImageSpec(w, h, 2, oiio.FLOAT)
    spec.channelnames = ("R", "G")
    spec.attribute("compression", "zip")
    for k, v in (attrs or {}).items():
        spec.attribute(k, str(v))
    out = oiio.ImageOutput.create(str(path))
    if out is None:
        raise OSError(oiio.geterror())
    if not out.open(str(path), spec):
        raise OSError(out.geterror())
    ok = out.write_image(np.ascontiguousarray(st, np.float32))
    out.close()
    if not ok:
        raise OSError(f"could not write {path}")
    return path


def read_stmap(path: str | Path) -> np.ndarray:
    import OpenImageIO as oiio

    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise OSError(oiio.geterror())
    try:
        data = inp.read_image(0, 2, oiio.FLOAT)
    finally:
        inp.close()
    return np.asarray(data, np.float32)


def view_warp(model: LensModel, p, ctx: LensContext, box: Box, step: int = 4) -> np.ndarray:
    """Viewport warp map for the undistorted view: float32 (mh, mw, 2) plate
    texture coordinates (u = x/W, v = y/H, top-down) at the texel centres of
    a texture covering `box` (ideal px)."""
    x0, y0, x1, y1 = box
    mw = max(2, int(math.ceil((x1 - x0) / step)))
    mh = max(2, int(math.ceil((y1 - y0) / step)))
    dx, dy = (x1 - x0) / mw, (y1 - y0) / mh
    src = eval_grid(model, p, ctx, "distort", x0 + 0.5 * dx, y0 + 0.5 * dy, dx, dy, mw, mh)
    uv = np.empty(src.shape, np.float32)
    uv[..., 0] = src[..., 0] / ctx.width_px
    uv[..., 1] = src[..., 1] / ctx.height_px
    uv[~np.isfinite(uv)] = -1.0
    return uv


def export_stmaps(model: LensModel, frames_params: list[tuple[int, dict, LensContext]], folder: str | Path,
                  base: str, undistort: bool = True, redistort: bool = True, overscan: bool = True,
                  progress=None) -> tuple[list[Path], Box]:
    """Write <base>_undistort.####.exr and <base>_redistort.####.exr for each
    (frame, params, ctx). One overscan box (the union over frames) is used
    for the whole sequence so every frame has the same size."""
    folder = Path(folder)
    if overscan:
        box = union_box([overscan_box(model, p, c) for _, p, c in frames_params])
    else:
        c = frames_params[0][2]
        box = (0, 0, c.width_px, c.height_px)
    paths = []
    n = len(frames_params)
    for i, (frame, p, c) in enumerate(frames_params):
        attrs = {"rexjaw/lens_model": model.name, "rexjaw/overscan_box": " ".join(map(str, box)),
                 "rexjaw/plate_size": f"{c.width_px} {c.height_px}"}
        if undistort:
            paths.append(write_stmap(folder / f"{base}_undistort.{frame:04d}.exr", undistort_stmap(model, p, c, box),
                                     attrs))
        if redistort:
            paths.append(write_stmap(folder / f"{base}_redistort.{frame:04d}.exr", redistort_stmap(model, p, c, box),
                                     attrs))
        if progress is not None and progress(i + 1, n) is False:
            break
    return paths, box
