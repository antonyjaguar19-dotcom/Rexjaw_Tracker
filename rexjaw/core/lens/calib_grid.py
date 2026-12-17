"""Distortion-grid calibration: detect a checkerboard chart and solve the lens.

Detection uses OpenCV's checkerboard finder (the sector-based detector when it
is present, the classic one plus sub-pixel refinement otherwise). Corner
positions are converted to RexJaw pixels (OpenCV puts the first pixel centre at
0.0, RexJaw at 0.5).

The solve is a least-squares fit over all frames of the chart at once:

* ``solve_focal=True``: a pinhole camera per frame (rotation + translation of
  the flat chart) and one focal length, initialised from the chart homography
  (Zhang's constraints with the principal point at the lens centre). Needs a
  chart that is not square-on to the camera.
* ``solve_focal=False``: one free homography per frame; the focal from the
  lens is used as is (it only matters for the fisheye model).

Residuals are minimised in ideal pixels (plate corner undistorted vs. the
projected chart corner), then reported in plate pixels (projected corner
distorted vs. detected corner), which is what the artist sees.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from rexjaw.core.lens import LensContext, get_model


@dataclass
class GridDetection:
    frame: int
    pattern: tuple[int, int]          # inner corners (columns, rows)
    corners: np.ndarray               # (N, 2) plate px
    board: np.ndarray                 # (N, 2) chart coordinates in squares


@dataclass
class CalibResult:
    params: dict[str, float]
    focal_mm: float
    rms_px: float
    max_px: float
    per_frame_rms: dict[int, float]
    residuals: list[np.ndarray] = field(default_factory=list)  # per detection, (N, 2) plate px
    success: bool = True
    message: str = ""
    focal_sd: float = 0.0             # how sure the focal is, as a share of it (inf: the chart does not show it)


def to_gray8(img: np.ndarray) -> np.ndarray:
    """Linear float RGB(A) or 8-bit image -> 8-bit grey with a display gamma."""
    a = np.asarray(img)
    if a.ndim == 3:
        c = a[..., :3].astype(np.float32)
        g = c @ np.array([0.2126, 0.7152, 0.0722], np.float32) if c.shape[-1] == 3 else c[..., 0]
    else:
        g = a.astype(np.float32)
    if a.dtype == np.uint8:
        return np.clip(g, 0, 255).astype(np.uint8)
    lo, hi = np.percentile(g, [0.5, 99.5])
    g = np.clip((g - lo) / max(1e-6, hi - lo), 0, 1) ** (1 / 2.2)
    return (g * 255 + 0.5).astype(np.uint8)


def detect_grid(img: np.ndarray, pattern: tuple[int, int], frame: int = 0) -> GridDetection | None:
    """Find a checkerboard with `pattern` inner corners (columns, rows)."""
    import cv2

    gray = to_gray8(img)
    cols, rows = int(pattern[0]), int(pattern[1])
    pts = None
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, c = cv2.findChessboardCornersSB(gray, (cols, rows),
                                            cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if ok:
            pts = c.reshape(-1, 2).astype(np.float64)
    if pts is None:
        ok, c = cv2.findChessboardCorners(gray, (cols, rows),
                                          cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return None
        c = cv2.cornerSubPix(gray, c, (7, 7), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4))
        pts = c.reshape(-1, 2).astype(np.float64)
    pts = pts + 0.5  # OpenCV pixel centres at integers -> RexJaw at +0.5
    gx, gy = np.meshgrid(np.arange(cols, dtype=np.float64), np.arange(rows, dtype=np.float64))
    board = np.stack([gx, gy], -1).reshape(-1, 2)
    return GridDetection(frame, (cols, rows), pts, board)


def detect_any(img: np.ndarray, frame: int = 0) -> GridDetection | None:
    """Find a checkerboard of unknown size: the part of it that OpenCV sees
    whole (at least 4 x 4 corners; matrix.grow() then follows it outwards)."""
    import cv2

    gray = to_gray8(img)
    if not hasattr(cv2, "findChessboardCornersSBWithMeta"):
        return None
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_LARGER
    for size in (4, 3):
        ok, c, meta = cv2.findChessboardCornersSBWithMeta(gray, (size, size), flags)
        if ok and meta is not None:
            rows, cols = meta.shape[:2]
            pts = c.reshape(-1, 2).astype(np.float64) + 0.5
            if len(pts) != rows * cols:
                continue
            gx, gy = np.meshgrid(np.arange(cols, dtype=np.float64), np.arange(rows, dtype=np.float64))
            return GridDetection(frame, (cols, rows), pts, np.stack([gx, gy], -1).reshape(-1, 2))
    return None


# ------------------------------------------------------------------ solving


def _rodrigues(r: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _rvec(R: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.Rodrigues(R)[0].reshape(3)


def _pixel_focal(ctx: LensContext, focal_mm: float) -> tuple[float, float]:
    fx = focal_mm / ctx.filmback_mm[0] * ctx.width_px
    return fx, fx * ctx.pixel_aspect


def _homography(board: np.ndarray, pts: np.ndarray) -> np.ndarray:
    import cv2

    H, _ = cv2.findHomography(board, pts, 0)
    return H / H[2, 2]


def _init_pose(H: np.ndarray, cx: float, cy: float, pa: float, f: float):
    A = np.array([[1, 0, -cx], [0, 1 / pa, -cy / pa], [0, 0, 1.0]])
    M = np.diag([1 / f, 1 / f, 1.0]) @ A @ H
    lam = 1.0 / np.linalg.norm(M[:, 0])
    if (lam * M[:, 2])[2] < 0:
        lam = -lam
    r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
    R = np.stack([r1, r2, np.cross(r1, r2)], 1)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return _rvec(R), t


def zhang_focal(Hs: list[np.ndarray], cx: float, cy: float, pa: float) -> float | None:
    """Pixel focal (fx) from chart homographies with a known principal point."""
    A = np.array([[1, 0, -cx], [0, 1 / pa, -cy / pa], [0, 0, 1.0]])
    a, b = [], []
    for H in Hs:
        h = A @ H
        h1, h2 = h[:, 0], h[:, 1]
        a.append(h1[0] * h2[0] + h1[1] * h2[1])
        b.append(-h1[2] * h2[2])
        a.append(h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2)
        b.append(-(h1[2] ** 2 - h2[2] ** 2))
    a, b = np.array(a), np.array(b)
    den = float(a @ a)
    if den <= 0:
        return None
    w = float(a @ b) / den
    if not (w > 0):
        return None
    return 1 / math.sqrt(w)


def calibrate_grid(model_name: str, detections: list[GridDetection], ctx: LensContext,
                   start: dict[str, float] | None = None, solve: list[str] | None = None,
                   solve_focal: bool = True) -> CalibResult:
    """Solve the named distortion parameters (and the focal) from chart detections."""
    from scipy.optimize import least_squares

    from rexjaw.core.lens.models import frame_geometry

    model = get_model(model_name)
    if not detections:
        raise ValueError("no chart detections")
    p0 = model.defaults()
    p0.update(start or {})
    names = [s.name for s in model.params if s.name in (solve if solve is not None else default_solve(model_name))]
    specs = {s.name: s for s in model.params}
    cx, cy = frame_geometry(ctx)[:2]
    pa = float(ctx.pixel_aspect)
    Hs = [_homography(d.board, d.corners) for d in detections]
    focal_mm = float(np.clip(ctx.focal_mm, 0.1, 5000.0))
    if solve_focal:
        fpx = zhang_focal(Hs, cx, cy, pa)
        if fpx is not None and 0.05 < fpx / ctx.width_px < 50:
            focal_mm = float(np.clip(fpx * ctx.filmback_mm[0] / ctx.width_px, 0.11, 4999.0))

    n_d = len(names)
    x0 = [p0[n] for n in names]
    lo = [float(specs[n].minimum) for n in names]
    hi = [float(specs[n].maximum) for n in names]
    if solve_focal:
        x0.append(math.log(float(np.clip(focal_mm, 0.11, 4999.0))))
        lo.append(math.log(0.1))
        hi.append(math.log(5000.0))
        fx0, _ = _pixel_focal(ctx, focal_mm)
        for H in Hs:
            r, t = _init_pose(H, cx, cy, pa, fx0)
            x0.extend(r)
            x0.extend(t)
        per = 6
    else:
        for H in Hs:
            x0.extend(H.reshape(-1)[:8])
        per = 8
    lo.extend([-np.inf] * (per * len(detections)))
    hi.extend([np.inf] * (per * len(detections)))
    lo_arr = np.asarray(lo, np.float64)
    hi_arr = np.asarray(hi, np.float64)
    x0 = np.asarray(x0, np.float64)
    finite_lo = np.isfinite(lo_arr)
    finite_hi = np.isfinite(hi_arr)
    x0[finite_lo] = np.maximum(x0[finite_lo], lo_arr[finite_lo] + 1e-6)
    x0[finite_hi] = np.minimum(x0[finite_hi], hi_arr[finite_hi] - 1e-6)
    board3 = [np.c_[d.board, np.zeros(len(d.board))] for d in detections]

    def unpack(x):
        p = dict(p0)
        for i, n in enumerate(names):
            p[n] = float(x[i])
        k = n_d
        f = focal_mm
        if solve_focal:
            f = float(np.clip(math.exp(x[k]), 0.1, 5000.0))
            k += 1
        return p, f, k

    def project(x, f, k, i):
        if solve_focal:
            fx, fy = _pixel_focal(ctx, f)
            seg = x[k + per * i: k + per * (i + 1)]
            Xc = board3[i] @ _rodrigues(seg[:3]).T + seg[3:]
            return np.c_[cx + fx * Xc[:, 0] / Xc[:, 2], cy + fy * Xc[:, 1] / Xc[:, 2]]
        h = np.append(x[k + per * i: k + per * (i + 1)], 1.0).reshape(3, 3)
        q = np.c_[detections[i].board, np.ones(len(detections[i].board))] @ h.T
        return q[:, :2] / q[:, 2:3]

    def residual(x):
        p, f, k = unpack(x)
        c = dataclasses.replace(ctx, focal_mm=f)
        out = []
        for i, d in enumerate(detections):
            ideal = model.undistort(d.corners, p, c)
            out.append((ideal - project(x, f, k, i)).reshape(-1))
        r = np.concatenate(out)
        return np.where(np.isfinite(r), r, 1e3)

    sol = least_squares(residual, x0, bounds=(lo_arr, hi_arr), method="trf", x_scale="jac", max_nfev=400 * len(x0))
    p, f, k = unpack(sol.x)
    c = dataclasses.replace(ctx, focal_mm=f)
    focal_sd = 0.0
    if solve_focal:
        J = sol.jac / np.maximum(np.linalg.norm(sol.jac, axis=0), 1e-12)
        size = max(float(np.linalg.norm(sol.jac[:, n_d])), 1e-12)
        s2 = 2 * sol.cost / max(1, len(sol.fun) - len(sol.x))
        try:
            var = np.linalg.inv(J.T @ J + 1e-14 * np.eye(J.shape[1]))[n_d, n_d]
        except np.linalg.LinAlgError:
            var = np.inf
        focal_sd = float(np.sqrt(max(var, 0.0) * max(s2, 0.02 ** 2)) / size)
    res, per_frame = [], {}
    for i, d in enumerate(detections):
        plate = model.distort(project(sol.x, f, k, i), p, c)
        e = plate - d.corners
        res.append(e)
        per_frame[d.frame] = float(np.sqrt(np.nanmean(np.sum(e * e, 1))))
    allr = np.concatenate(res)
    dist = np.linalg.norm(allr, axis=1)
    return CalibResult(
        params={n: p[n] for n in names}, focal_mm=f,
        rms_px=float(np.sqrt(np.nanmean(dist ** 2))), max_px=float(np.nanmax(dist)),
        per_frame_rms=per_frame, residuals=res, success=bool(sol.success),
        message=str(sol.message), focal_sd=focal_sd)


FOCAL_SURE = 0.02      # a focal length known to 2 % or better is taken over


def calibrate_robust(model_name: str, detections: list[GridDetection], ctx: LensContext,
                     start: dict[str, float] | None = None, solve: list[str] | None = None,
                     solve_focal: bool = True) -> tuple[CalibResult, list[GridDetection], int]:
    """calibrate_grid, then once more without the points that are clearly on a
    wrong corner. A chart seen square-on does not show the focal length: it
    then stays as it was (the result's focal_sd is above FOCAL_SURE). Returns
    the result, the detections used and how many points were left out."""
    res = calibrate_grid(model_name, detections, ctx, start, solve, solve_focal)
    out = 0
    for _ in range(3):
        e = [np.linalg.norm(r, axis=1) for r in res.residuals]
        limit = max(1.0, 5.0 * float(np.median(np.concatenate(e))))
        keep = [np.isfinite(x) & (x <= limit) for x in e]
        bad = sum(int((~k).sum()) for k in keep)
        if not bad or any(k.sum() < 6 for k in keep):
            break
        detections = [dataclasses.replace(d, corners=d.corners[k], board=d.board[k]) for d, k in zip(detections, keep)]
        out += bad
        res = calibrate_grid(model_name, detections, ctx, start, solve, solve_focal)
    if solve_focal and res.focal_sd > FOCAL_SURE:
        sd = res.focal_sd
        res = calibrate_grid(model_name, detections, ctx, start, solve, False)
        res.focal_sd = sd
    return res, detections, out


DEFAULT_SOLVE = {
    "classic": ["Distortion", "Quartic Distortion"],
    "radial_standard_deg4": ["Distortion - Degree 2", "U - Degree 2", "V - Degree 2",
                             "Quartic Distortion - Degree 4"],
    "radial_fisheye_deg8": ["Distortion - Degree 2", "Quartic Distortion - Degree 4"],
    "anamorphic_standard_deg4": ["Cx02 - Degree 2", "Cy02 - Degree 2", "Cx22 - Degree 2", "Cy22 - Degree 2",
                                 "Cx04 - Degree 4", "Cy04 - Degree 4"],
    "anamorphic_deg6": ["Cx02 - Degree 2", "Cy02 - Degree 2", "Cx22 - Degree 2", "Cy22 - Degree 2",
                        "Cx04 - Degree 4", "Cy04 - Degree 4"],
    "anamorphic_rescaled_deg4": ["Cx02 - Degree 2", "Cy02 - Degree 2", "Cx22 - Degree 2", "Cy22 - Degree 2",
                                 "Cx04 - Degree 4", "Cy04 - Degree 4"],
}


def default_solve(model_name: str) -> list[str]:
    return list(DEFAULT_SOLVE.get(model_name, []))


# ------------------------------------------------------- synthetic charts


def render_chart(model_name: str, params: dict[str, float], ctx: LensContext, H_board_to_ideal: np.ndarray,
                 squares: tuple[int, int], supersample: int = 3) -> np.ndarray:
    """Render a checkerboard through a lens: float32 grey image (H, W).

    H_board_to_ideal maps chart coordinates (in squares, the top-left inner
    corner at 0,0) to ideal pixels. The board has squares[0] x squares[1]
    squares with a white margin. Used by the tests and tools/lens_* scripts.
    """
    model = get_model(model_name)
    W, Hh = ctx.width_px, ctx.height_px
    Hinv = np.linalg.inv(H_board_to_ideal)
    acc = np.zeros((Hh, W), np.float64)
    s = supersample
    offs = (np.arange(s) + 0.5) / s
    for oy in offs:
        for ox in offs:
            grid = getattr(model, "grid", None)
            if grid is not None:
                ideal = grid(params, ctx, "undistort", ox, oy, 1.0, 1.0, W, Hh).astype(np.float64)
            else:
                gx, gy = np.meshgrid(np.arange(W) + ox, np.arange(Hh) + oy)
                ideal = model.undistort(np.stack([gx, gy], -1), params, ctx)
            q = np.concatenate([ideal, np.ones(ideal.shape[:2] + (1,))], -1) @ Hinv.T
            u = q[..., 0] / q[..., 2] + 1.0   # chart starts one square before corner (0,0)
            v = q[..., 1] / q[..., 2] + 1.0
            inside = (u >= 0) & (u < squares[0]) & (v >= 0) & (v < squares[1]) & np.isfinite(u)
            black = ((np.floor(u).astype(np.int64) + np.floor(v).astype(np.int64)) % 2 == 0) & inside
            acc += np.where(black, 0.05, 0.9)
    return (acc / (s * s)).astype(np.float32)


def chart_homography(ctx: LensContext, squares: tuple[int, int], fill: float = 0.8,
                     tilt_deg: tuple[float, float, float] = (20.0, -15.0, 5.0)) -> np.ndarray:
    """Board -> ideal px homography of a chart tilted in front of a pinhole
    camera with the context's focal, filling about `fill` of the frame."""
    from rexjaw.core.lens.models import frame_geometry

    cx, cy = frame_geometry(ctx)[:2]
    fx, fy = _pixel_focal(ctx, ctx.focal_mm)
    rx, ry, rz = (math.radians(a) for a in tilt_deg)
    R = _rodrigues(np.array([rx, 0, 0])) @ _rodrigues(np.array([0, ry, 0])) @ _rodrigues(np.array([0, 0, rz]))
    n_in = (squares[0] - 2, squares[1] - 2)       # inner corner span in squares
    centre = np.array([n_in[0] / 2, n_in[1] / 2, 0.0])
    # distance so the board spans `fill` of the frame width
    size = squares[0]
    z = fx * size / (fill * ctx.width_px)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    t = np.array([0, 0, z]) - R @ centre
    return K @ np.c_[R[:, 0], R[:, 1], t]
