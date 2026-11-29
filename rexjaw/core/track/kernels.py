"""Tracking kernels: the C++ module rexjaw._track, or a NumPy/OpenCV fallback.

All coordinates are array coordinates (centre of pixel column j, row i is
x = j, y = i). A pattern sample at grid (row r, col q) of a w x h patch sits
at template offset u = (q - (w-1)/2, r - (h-1)/2) and maps to the image at
c + A u.

Images are sampled with cubic B-splines: pass the output of ``prefilter``
(spline coefficients) wherever an image is expected, unless kernel="keys"
(plain cubic convolution on raw pixels). B-splines reproduce sub-pixel motion
of smooth plates several times more accurately than cubic convolution.

Set REXJAW_TRACK_NO_CPP=1 to force the fallback (tests compare the two).
"""
from __future__ import annotations

import os

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - opencv is in requirements
    cv2 = None

_CPP = None
if not os.environ.get("REXJAW_TRACK_NO_CPP"):
    try:
        from rexjaw import _track as _CPP  # type: ignore[attr-defined]
    except ImportError:
        _CPP = None

from scipy import ndimage

MODELS = {"translation": 0, "similarity": 1, "affine": 2}
KERNELS = {"keys": 0, "bspline": 1}


def prefilter(img: np.ndarray) -> np.ndarray:
    """Cubic B-spline coefficients of an image (float32)."""
    return ndimage.spline_filter(np.asarray(img, np.float32), order=3, mode="mirror",
                                 output=np.float32)


def native_available() -> bool:
    return _CPP is not None


def _f32(a) -> np.ndarray:
    return np.ascontiguousarray(a, np.float32)


def _f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, np.float64).reshape(-1)


# ------------------------------------------------------------------ fallback

def _grid(c, A, w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u = np.arange(w, dtype=np.float64) - 0.5 * (w - 1)
    v = np.arange(h, dtype=np.float64) - 0.5 * (h - 1)
    uu, vv = np.meshgrid(u, v)
    A = np.asarray(A, np.float64).reshape(2, 2)
    x = c[0] + A[0, 0] * uu + A[0, 1] * vv
    y = c[1] + A[1, 0] * uu + A[1, 1] * vv
    return x, y, uu, vv


def _remap(img: np.ndarray, x: np.ndarray, y: np.ndarray, kernel: int = 1) -> np.ndarray:
    if kernel == 1:
        return ndimage.map_coordinates(img, [y, x], order=3, prefilter=False, mode="nearest",
                                       output=np.float32)
    if cv2 is not None:
        return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
    # bilinear numpy fallback (no OpenCV at all)
    h, w = img.shape
    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    fx, fy = x - x0, y - y0
    a = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    b = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return (a * (1 - fy) + b * fy).astype(np.float32)


def _sample_np(img, c, A, w, h, kernel=1):
    x, y, _, _ = _grid(c, A, w, h)
    return _remap(img, x, y, kernel)


def _ncc_np(search, templ):
    if cv2 is not None:
        return cv2.matchTemplate(search, templ, cv2.TM_CCOEFF_NORMED)
    sh, sw = search.shape
    th, tw = templ.shape
    t = templ - templ.mean()
    tn = np.sqrt((t * t).sum())
    out = np.zeros((sh - th + 1, sw - tw + 1), np.float32)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            s = search[i:i + th, j:j + tw]
            s = s - s.mean()
            d = np.sqrt((s * s).sum()) * tn
            out[i, j] = (s * t).sum() / d if d > 1e-12 else 0.0
    return out


def _lk_np(img, templ, weights, c0, A0, model, max_iter, eps, max_shift, kernel=1):
    def _remap(im, x, y):
        return _remap_k(im, x, y, kernel)

    h, w = templ.shape
    c = np.array(c0, np.float64)
    A = np.array(A0, np.float64).reshape(2, 2)
    A_init = A.copy()
    T = templ.astype(np.float64)
    W = np.ones_like(T) if weights is None else np.asarray(weights, np.float64)
    m = W > 0
    ng = {0: 2, 1: 4, 2: 6}[model]

    def warped(c, A):
        x, y, uu, vv = _grid(c, A, w, h)
        I = _remap(img, x, y).astype(np.float64)
        e = 0.05
        gx = (_remap(img, x + e, y).astype(np.float64) - _remap(img, x - e, y)) / (2 * e)
        gy = (_remap(img, x, y + e).astype(np.float64) - _remap(img, x, y - e)) / (2 * e)
        return I, gx, gy, uu, vv

    I, *_ = warped(c, A)
    gain, bias = 1.0, 0.0
    va = np.average((I - np.average(I, weights=W)) ** 2, weights=W)
    if va > 1e-12:
        cov = np.average((I - np.average(I, weights=W)) * (T - np.average(T, weights=W)), weights=W)
        g = cov / va
        if 0.05 < g < 20:
            gain = g
            bias = np.average(T, weights=W) - g * np.average(I, weights=W)

    def cost(c, A, gain, bias):
        I = _remap(img, *_grid(c, A, w, h)[:2]).astype(np.float64)
        e = gain * I + bias - T
        return float((W * e * e).sum() / W.sum())

    cur = cost(c, A, gain, bias)
    lam = 1e-4
    converged = diverged = False
    it = 0
    for it in range(max_iter):
        I, gx, gy, uu, vv = warped(c, A)
        e = gain * I + bias - T
        gx, gy = gx * gain, gy * gain
        cols = [gx, gy]
        if model == 1:
            cols += [gx * uu + gy * vv, -gx * vv + gy * uu]
        elif model == 2:
            cols += [gx * uu, gx * vv, gy * uu, gy * vv]
        cols += [I, np.ones_like(I)]
        J = np.stack([col[m] for col in cols], 1)
        wv = W[m]
        H = J.T @ (J * wv[:, None])
        g = J.T @ (wv * e[m])
        accepted = False
        d = np.zeros(len(cols))
        for _ in range(8):
            M = H + np.diag(np.diag(H) * lam + 1e-12)
            try:
                d = np.linalg.solve(M, -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            c2 = c + d[:2]
            A2 = A.copy()
            if model == 1:
                A2 += np.array([[d[2], -d[3]], [d[3], d[2]]])
            elif model == 2:
                A2 += d[2:6].reshape(2, 2)
            g2, b2 = gain + d[ng], bias + d[ng + 1]
            nc = cost(c2, A2, g2, b2)
            if nc <= cur * (1 + 1e-12):
                c, A, gain, bias, cur = c2, A2, g2, b2, nc
                lam = max(lam * 0.1, 1e-9)
                accepted = True
                break
            lam *= 10
        if max_shift > 0 and np.hypot(*(c - c0)) > max_shift:
            diverged = True
            break
        det0 = np.linalg.det(A_init)
        if det0 and not 0.25 < np.linalg.det(A) / det0 < 4.0:
            diverged = True
            break
        astep = np.abs(d[2:ng]).max() if ng > 2 else 0.0
        if not accepted or (np.hypot(d[0], d[1]) < eps and astep < eps * 0.1):
            converged = True
            it += 1
            break
    I = _remap(img, *_grid(c, A, w, h)[:2]).astype(np.float64)
    ncc = _wncc(I, T, W)
    return {"c": (float(c[0]), float(c[1])), "A": tuple(float(v) for v in A.ravel()), "gain": gain,
            "bias": bias, "ncc": ncc, "rms": float(np.sqrt(max(cur, 0.0))), "iterations": it,
            "converged": converged and not diverged, "diverged": diverged}


_remap_k = _remap


def _wncc(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    sw = w.sum()
    if sw <= 0:
        return 0.0
    am, bm = (w * a).sum() / sw, (w * b).sum() / sw
    da, db = a - am, b - bm
    den = np.sqrt((w * da * da).sum() * (w * db * db).sum())
    return float((w * da * db).sum() / den) if den > 1e-15 else 0.0


# ------------------------------------------------------------------- public

def sample_patch(img: np.ndarray, c, A, w: int, h: int, kernel: str = "bspline") -> np.ndarray:
    """Cubic w x h patch centred at c (array coords) with 2x2 matrix A."""
    k = KERNELS[kernel]
    if _CPP is not None:
        return _CPP.sample_patch(_f32(img), _f64(c), _f64(A), int(w), int(h), k)
    return _sample_np(_f32(img), _f64(c), _f64(A), int(w), int(h), k)


def ncc_map(search: np.ndarray, templ: np.ndarray) -> np.ndarray:
    """Zero-mean NCC of templ at every full overlap position in search."""
    if _CPP is not None:
        return _CPP.ncc_map(_f32(search), _f32(templ))
    return _ncc_np(_f32(search), _f32(templ))


def lk_refine(img: np.ndarray, templ: np.ndarray, c0, A0, model: str = "translation",
              weights: np.ndarray | None = None, max_iter: int = 40, eps: float = 1e-4,
              max_shift: float = 0.0, kernel: str = "bspline") -> dict:
    """Gauss-Newton alignment with gain and bias. Returns c, A, gain, bias, ncc,
    rms, iterations, converged, diverged."""
    mi, k = MODELS[model], KERNELS[kernel]
    wts = None if weights is None else _f32(weights)
    if _CPP is not None:
        return _CPP.lk_refine(_f32(img), _f32(templ), wts, _f64(c0), _f64(A0), mi, int(max_iter),
                              float(eps), float(max_shift), k)
    return _lk_np(_f32(img), _f32(templ), wts, _f64(c0), _f64(A0), mi, int(max_iter), float(eps),
                  float(max_shift), k)


def subpixel_peak(score: np.ndarray) -> tuple[float, float, float]:
    """(x, y, value) of the best score with a parabola fit through its neighbours."""
    iy, ix = np.unravel_index(int(np.argmax(score)), score.shape)
    v = float(score[iy, ix])
    dx = dy = 0.0
    if 0 < ix < score.shape[1] - 1:
        l, r = score[iy, ix - 1], score[iy, ix + 1]
        den = l - 2 * v + r
        if den < 0:
            dx = float(np.clip(0.5 * (l - r) / den, -0.5, 0.5))
    if 0 < iy < score.shape[0] - 1:
        t, b = score[iy - 1, ix], score[iy + 1, ix]
        den = t - 2 * v + b
        if den < 0:
            dy = float(np.clip(0.5 * (t - b) / den, -0.5, 0.5))
    return ix + dx, iy + dy, v
