"""Straight-line (plumb-line) calibration.

The artist traces edges that are straight in the real world as polylines on
the plate. The solver finds the distortion parameters that make every traced
line straight once undistorted. A line's residual is the perpendicular
distance of its undistorted points from their best-fit straight line,
converted back to plate pixels with the line's local scale (so shrinking the
image is never a way to "straighten" it).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rexjaw.core.lens import LensContext, get_model


@dataclass
class LineResult:
    params: dict[str, float]
    rms_px: float
    per_line_rms: list[float]
    success: bool
    message: str = ""


def _line_distances(ideal: np.ndarray, plate: np.ndarray) -> np.ndarray:
    c = ideal.mean(0)
    d = ideal - c
    _, _, vt = np.linalg.svd(d, full_matrices=False)
    normal = vt[-1]
    # fixed sign, so finite-difference Jacobians see a continuous residual
    chord = ideal[-1] - ideal[0]
    if normal[0] * chord[1] - normal[1] * chord[0] < 0:
        normal = -normal
    dist = d @ normal
    li = np.linalg.norm(np.diff(ideal, axis=0), axis=1).sum()
    lp = np.linalg.norm(np.diff(plate, axis=0), axis=1).sum()
    scale = li / lp if lp > 0 else 1.0
    return dist / max(scale, 1e-9)


def line_residuals(model_name: str, lines: list[np.ndarray], params: dict[str, float],
                   ctx: LensContext) -> list[np.ndarray]:
    """Per line, signed distances (plate px) of its points from straightness."""
    model = get_model(model_name)
    p = model.defaults()
    p.update(params)
    out = []
    for ln in lines:
        pts = np.asarray(ln, np.float64).reshape(-1, 2)
        if len(pts) < 3:
            out.append(np.zeros(0))
            continue
        ideal = model.undistort(pts, p, ctx)
        out.append(_line_distances(ideal, pts))
    return out


def solve_lines(model_name: str, lines: list[np.ndarray], ctx: LensContext,
                start: dict[str, float] | None = None, solve: list[str] | None = None) -> LineResult:
    from scipy.optimize import least_squares

    from rexjaw.core.lens.calib_grid import default_solve

    model = get_model(model_name)
    usable = [np.asarray(ln, np.float64).reshape(-1, 2) for ln in lines if len(ln) >= 3]
    if not usable:
        raise ValueError("draw at least one line with three or more points")
    p0 = model.defaults()
    p0.update(start or {})
    want = solve if solve is not None else default_solve(model_name)[:2]
    names = [s.name for s in model.params if s.name in want]
    if not names:
        raise ValueError("choose at least one parameter to solve")

    def residual(x):
        p = dict(p0)
        p.update(zip(names, map(float, x)))
        r = np.concatenate(line_residuals(model_name, usable, p, ctx))
        return np.where(np.isfinite(r), r, 1e3)

    sol = least_squares(residual, np.array([p0[n] for n in names]), method="trf", x_scale="jac")
    p = dict(p0)
    p.update(zip(names, map(float, sol.x)))
    per = [float(np.sqrt(np.mean(r * r))) if len(r) else 0.0
           for r in line_residuals(model_name, [np.asarray(ln, np.float64).reshape(-1, 2) for ln in lines], p, ctx)]
    allr = np.concatenate(line_residuals(model_name, usable, p, ctx))
    return LineResult({n: p[n] for n in names}, float(np.sqrt(np.mean(allr ** 2))), per,
                      bool(sol.success), str(sol.message))
