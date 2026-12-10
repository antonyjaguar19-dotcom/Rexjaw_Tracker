"""Lens tools of the Distortion Grid window's Edit menu:

* Distortion Conversion: the distortion of one model refitted with another;
* Flatten Lens Rotation: the anamorphic lens rotation set to 0, the other
  parameters refitted to keep the distortion;
* Normalize Squeeze X/Y: anamorphic squeeze X and Y scaled so Y is 1 (the
  overall size goes into the focal length, as for focus driven lenses);
* Distortion 2D Lookup Table: the distortion written as a table of
  undistorted -> distorted pixel positions on a grid (CSV);
* Image Warp: an image undistorted (or distorted) through the lens.
No Qt.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def sample_points(ctx, n: int = 17) -> np.ndarray:
    w, h = ctx.width_px, ctx.height_px
    xs, ys = np.linspace(0, w, n), np.linspace(0, h, max(5, int(n * h / max(w, 1))))
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], 1)


def fit(dst_model, target_fn, ctx, start: dict | None = None, fixed: dict | None = None,
        n: int = 17) -> tuple[dict, float]:
    """Parameters of dst_model whose distortion best matches target_fn
    (undistorted px -> distorted px). Returns (params, rms px)."""
    from scipy.optimize import least_squares

    U = sample_points(ctx, n)
    T = np.asarray(target_fn(U), float)
    ok = np.all(np.isfinite(T), 1)
    U, T = U[ok], T[ok]
    names = [p.name for p in dst_model.params]
    p0 = {p.name: p.default for p in dst_model.params}
    p0.update(start or {})
    fixed = dict(fixed or {})
    free = [k for k in names if k not in fixed]

    def params(x):
        d = dict(p0)
        d.update(fixed)
        d.update(dict(zip(free, x)))
        return d

    def res(x):
        D = np.asarray(dst_model.distort(U, params(x), ctx), float)
        r = (D - T).ravel()
        return np.nan_to_num(r, nan=1e3)

    if free:
        sol = least_squares(res, np.array([p0[k] for k in free], float), method="lm" if len(U) * 2 > len(free)
                            else "trf")
        x = sol.x
    else:
        x = np.zeros(0)
    r = res(x).reshape(-1, 2)
    return params(x), float(np.sqrt(np.mean(np.sum(r ** 2, 1))))


def convert(src_model, src_params, dst_model, ctx) -> tuple[dict, float]:
    """Distortion Conversion: dst_model parameters matching src's distortion."""
    return fit(dst_model, lambda U: src_model.distort(U, src_params, ctx), ctx)


ROTATION = "Lens Rotation"
SQX, SQY = "Squeeze-X", "Squeeze-Y"


def flatten_rotation(model, params, ctx) -> tuple[dict, float]:
    names = {p.name for p in model.params}
    if ROTATION not in names:
        raise ValueError(f"{model.name} has no lens rotation")
    return fit(model, lambda U: model.distort(U, params, ctx), ctx, start=params, fixed={ROTATION: 0.0})


def normalize_squeeze(params: dict) -> dict:
    if SQX not in params or SQY not in params or not params[SQY]:
        raise ValueError("the lens model has no squeeze X/Y")
    out = dict(params)
    out[SQX] = float(params[SQX]) / float(params[SQY])
    out[SQY] = 1.0
    return out


def lookup_table(model, params, ctx, cols: int = 33, rows: int = 19) -> np.ndarray:
    """(rows * cols, 4): undistorted x, y and distorted x, y (plate px)."""
    w, h = ctx.width_px, ctx.height_px
    gx, gy = np.meshgrid(np.linspace(0, w, cols), np.linspace(0, h, rows))
    U = np.stack([gx.ravel(), gy.ravel()], 1)
    D = np.asarray(model.distort(U, params, ctx), float)
    return np.concatenate([U, D], 1)


def write_lookup_table(path, table: np.ndarray, header: str = "") -> Path:
    path = Path(path)
    lines = ["# " + header] if header else []
    lines.append("undistorted_x,undistorted_y,distorted_x,distorted_y")
    lines += [",".join(f"{v:.6f}" for v in row) for row in table]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def warp_image(img: np.ndarray, model, params, ctx, direction: str = "undistort") -> np.ndarray:
    """The plate undistorted ("undistort") or distorted ("distort") through
    the lens, same size, bilinear."""
    import cv2

    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    P = np.stack([gx.ravel(), gy.ravel()], 1)
    src = model.distort(P, params, ctx) if direction == "undistort" else model.undistort(P, params, ctx)
    src = np.asarray(src, np.float32).reshape(h, w, 2) - 0.5
    return cv2.remap(np.asarray(img, np.float32), src[..., 0], src[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
