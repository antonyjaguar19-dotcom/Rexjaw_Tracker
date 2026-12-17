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


def trace_edge(img: np.ndarray, clicks, step: float = 6.0, reach: float = 8.0) -> np.ndarray | None:
    """Follow the picture edge that the clicked points lie on and return exact
    points (N, 2) along it, from the first to the last click. Two clicks are
    enough: from each click the edge is followed step by step, so it may bend
    away from the straight connection. None when there is no clear edge
    all along (the clicked points are then used as they are)."""
    import cv2
    from scipy.ndimage import map_coordinates

    from rexjaw.core.lens.calib_grid import to_gray8

    P = np.asarray(clicks, np.float64).reshape(-1, 2)
    if len(P) < 2:
        return None
    chord = P[-1] - P[0]
    length = float(np.linalg.norm(chord))
    if length < 4 * step:
        return None
    u = chord / length
    n = np.array([-u[1], u[0]])
    S, N = (P - P[0]) @ u, (P - P[0]) @ n                       # along the chord, off the chord
    if (np.diff(S) <= 0).any():
        return None
    g = cv2.GaussianBlur(to_gray8(img).astype(np.float32), (0, 0), 1.0)

    def profile(s: float, mid: float, half: float, slope: float):
        """Brightness change across the edge at `s`, averaged a little along it."""
        d = np.arange(-half - 1, half + 1.01, 0.5)
        tot = 0.0
        for a in (-2.0, 0.0, 2.0):
            q = P[0] + (s + a) * u + (mid + slope * a + d)[:, None] * n - 0.5
            tot = tot + map_coordinates(g, [q[:, 1], q[:, 0]], order=1, mode="nearest")
        return d[1:-1] + mid, (tot[2:] - tot[:-2]) / 3.0

    def peak(s, mid, half, sign, slope=0.0, near=None):
        at, dv = profile(s, mid, half, slope)
        v = sign * dv
        k = int(np.argmax(v if near is None else v * np.exp(-((at - mid) / near) ** 2)))
        if v[k] <= 0:
            return mid, 0.0
        off = 0.0
        if 0 < k < len(v) - 1:
            den = v[k - 1] - 2 * v[k] + v[k + 1]
            off = 0.5 * (v[k - 1] - v[k + 1]) / den if den < 0 else 0.0
        return float(at[k] + 0.5 * np.clip(off, -1, 1)), float(v[k])

    inner = np.clip(S, 2.5, length - 2.5)
    best = max((1.0, -1.0), key=lambda sg: min(peak(s, m, reach, sg, near=reach / 2)[1] for s, m in zip(inner, N)))
    seeds = [(s, *peak(s, m, reach, best, near=reach / 2)) for s, m in zip(inner, N)]
    ref = float(np.median([v for _s, _m, v in seeds]))
    if ref < 4.0:                                                 # 8-bit levels: nothing to follow
        return None
    found: dict[int, tuple[float, float]] = {}
    count = max(2, int(length // step))
    stations = np.linspace(inner[0], inner[-1], count + 1)
    guess = np.polyfit(inner, [m for _s, m, _v in seeds], min(len(seeds) - 1, 3))
    for s0, m0, _v in seeds:                                      # follow it both ways from every click
        for way in (1, -1):
            trail = [(s0, m0)]
            miss = 0
            for k in range(count + 1) if way > 0 else range(count, -1, -1):
                s = float(stations[k])
                if (s - s0) * way <= 0:
                    continue
                T = np.array(trail[-12:])
                if len(T) > 5:
                    c = np.polyfit(T[:, 0] - s, T[:, 1], 1 if len(T) < 10 else 2)
                    mid, slope = float(c[-1]), float(c[-2])
                else:                                            # the first steps: along the clicks
                    slope = float(np.polyval(np.polyder(guess), s))
                    mid = T[-1, 1] + slope * (s - T[-1, 0])
                m, v = peak(s, mid, 3.0 + min(miss, 3), best, slope)
                if v < 0.3 * ref or abs(m - mid) > 2.5:
                    miss += 1
                    if miss > 6:
                        break
                    continue
                miss = 0
                trail.append((s, m))
                d = abs(s - s0)
                if k not in found or d < found[k][1]:
                    found[k] = (m, d)
    if len(found) < 0.6 * (count + 1) or len(found) < 5:
        return None
    ks = sorted(found)
    s, m = stations[ks], np.array([found[k][0] for k in ks])
    x = 2 * s / length - 1
    ok = np.ones(len(s), bool)
    for _ in range(4):                                           # bumps and crossings are not the edge
        c = np.polyfit(x[ok], m[ok], min(4, max(1, int(ok.sum()) // 4)))
        r = np.abs(m - np.polyval(c, x))
        new = r <= max(0.35, 3.5 * float(np.median(r[ok])))
        if (new == ok).all() or new.sum() < 5:
            break
        ok = new
    if ok.sum() < 0.5 * (count + 1) or ok.sum() < 5 or float(np.sqrt(np.mean(r[ok] ** 2))) > 1.0:
        return None
    return P[0] + s[ok, None] * u + m[ok, None] * n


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


LINES_SOLVE = {
    "radial_standard_deg4": ["Distortion - Degree 2", "Quartic Distortion - Degree 4"],
}


def default_lines(model_name: str) -> list[str]:
    """The parameters straight lines can tell. Left out are U and V: they look
    almost like a tilted picture, which leaves lines straight as well."""
    from rexjaw.core.lens.calib_grid import default_solve

    return list(LINES_SOLVE.get(model_name, default_solve(model_name)))


def coverage(lines, ctx: LensContext) -> float:
    """How far out the lines reach, 0 (middle) to 1 (corners): the lens can only
    be measured where there are lines."""
    c = np.array([ctx.width_px, ctx.height_px]) / 2.0
    P = np.concatenate([np.asarray(ln, np.float64).reshape(-1, 2) for ln in lines]) if len(lines) else np.zeros((0, 2))
    return float(np.percentile(np.linalg.norm(P - c, axis=1), 98) / np.linalg.norm(c)) if len(P) else 0.0


def solve_lines(model_name: str, lines: list[np.ndarray], ctx: LensContext,
                start: dict[str, float] | None = None, solve: list[str] | None = None) -> LineResult:
    from scipy.optimize import least_squares

    model = get_model(model_name)
    usable = [np.asarray(ln, np.float64).reshape(-1, 2) for ln in lines if len(ln) >= 3]
    if not usable:
        raise ValueError("draw at least one line with three or more points")
    p0 = model.defaults()
    p0.update(start or {})
    want = solve if solve is not None else default_lines(model_name)
    names = [s.name for s in model.params if s.name in want]
    if not names:
        raise ValueError("choose at least one parameter to solve")

    def residual(x):
        p = dict(p0)
        p.update(zip(names, map(float, x)))
        r = np.concatenate(line_residuals(model_name, usable, p, ctx))
        return np.where(np.isfinite(r), r, 1e3)

    specs = {s.name: s for s in model.params}
    lo, hi = (np.array([float(getattr(specs[n], k)) for n in names]) for k in ("minimum", "maximum"))
    x0 = np.clip([p0[n] for n in names], lo + 1e-9, hi - 1e-9)
    sol = least_squares(residual, x0, bounds=(lo, hi), method="trf", x_scale="jac")
    if len(usable) > len(names) and np.abs(sol.fun).max() > 1.0:
        # one line on an edge that is not straight must not bend the lens
        sol = least_squares(residual, sol.x, bounds=(lo, hi), method="trf", x_scale="jac", loss="cauchy", f_scale=0.15)
    p = dict(p0)
    p.update(zip(names, map(float, sol.x)))
    per = [float(np.sqrt(np.mean(r * r))) if len(r) else 0.0
           for r in line_residuals(model_name, [np.asarray(ln, np.float64).reshape(-1, 2) for ln in lines], p, ctx)]
    allr = np.concatenate(line_residuals(model_name, usable, p, ctx))
    return LineResult({n: p[n] for n in names}, float(np.sqrt(np.mean(allr ** 2))), per,
                      bool(sol.success), str(sol.message))
