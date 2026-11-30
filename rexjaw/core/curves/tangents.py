"""Per-key tangent modes for ``Curve``.

A curve may carry two optional per-key arrays (see ``Curve.__init__``):

* ``tangents``: int8 mode codes, one per key (``MODES`` below). Code 0
  ("auto") means "follow the curve's ``interp``", so a curve whose tangents are
  all auto (or None) evaluates exactly as before tangents existed.
* ``slopes``: float64 (n, 2) array of [in, out] slopes in value units per
  frame. NaN means "work it out from the neighbours". Only "smooth" (both sides
  share one slope) and "broken" (each side its own slope) read them.

Each segment between key i and key i+1 is a cubic Hermite span using the out
slope of key i and the in slope of key i+1, except when key i's out side is
"step", which holds key i's value until key i+1. Two linear sides give a
straight line, so "linear" keys match the old linear interpolation exactly.
"""
from __future__ import annotations

import numpy as np

MODES = ("auto", "linear", "flat", "smooth", "step", "broken")
AUTO, LINEAR, FLAT, SMOOTH, STEP, BROKEN = range(len(MODES))
_INTERP_MODE = {"linear": LINEAR, "step": STEP, "spline": -1}  # -1 = legacy Catmull-Rom


def code(mode: str) -> int:
    return MODES.index(mode)


def resolved_modes(tangents: np.ndarray, interp: str) -> np.ndarray:
    """Mode per key with "auto" replaced by what the curve interp implies
    (-1 for the legacy Catmull-Rom of a spline curve)."""
    t = np.asarray(tangents, np.int16).copy()
    t[t == AUTO] = _INTERP_MODE[interp]
    return t


def smooth_slopes(f: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Automatic smooth slope (value per frame) at each key: central secant
    inside, one-sided secant at the ends."""
    n = len(f)
    s = np.zeros(n)
    if n < 2:
        return s
    s[0] = (v[1] - v[0]) / (f[1] - f[0])
    s[-1] = (v[-1] - v[-2]) / (f[-1] - f[-2])
    if n > 2:
        s[1:-1] = (v[2:] - v[:-2]) / (f[2:] - f[:-2])
    return s


def key_slopes(f, v, tangents, slopes, interp: str) -> tuple[np.ndarray, np.ndarray]:
    """In and out slope (value per frame) of every key, as the evaluator uses
    them. Step out sides report 0 and the legacy spline its Catmull-Rom slope.
    Used by the graph editor to draw tangent handles."""
    f = np.asarray(f, np.float64)
    v = np.asarray(v, np.float64)
    n = len(f)
    mode = resolved_modes(tangents if tangents is not None else np.zeros(n, np.int8), interp)
    auto = smooth_slopes(f, v)
    sl = np.full((n, 2), np.nan) if slopes is None else np.asarray(slopes, np.float64).reshape(n, 2)
    s_in, s_out = auto.copy(), auto.copy()
    if n >= 2:
        sec = np.diff(v) / np.diff(f)
        sec_in = np.concatenate([[sec[0]], sec])     # secant of the segment before each key
        sec_out = np.concatenate([sec, [sec[-1]]])   # ...and after it
        # legacy spline: Catmull-Rom tangent in t-units (p[i+1]-p[i-1])/2, per segment length
        idx = np.arange(n)
        cr = 0.5 * (v[np.minimum(idx + 1, n - 1)] - v[np.maximum(idx - 1, 0)])
        seg_in = np.concatenate([[f[1] - f[0]], np.diff(f)])
        seg_out = np.concatenate([np.diff(f), [f[-1] - f[-2]]])
        for arr, sec_side, seg, side in ((s_in, sec_in, seg_in, 0), (s_out, sec_out, seg_out, 1)):
            arr[mode == LINEAR] = sec_side[mode == LINEAR]
            arr[mode == STEP] = sec_side[mode == STEP] if side == 0 else 0.0
            arr[mode == FLAT] = 0.0
            arr[mode == -1] = (cr / seg)[mode == -1]
            custom = (mode == SMOOTH) | (mode == BROKEN)
            have = custom & np.isfinite(sl[:, side])
            arr[have] = sl[have, side]
    return s_in, s_out


def evaluate(frames, values, interp: str, tangents, slopes, x) -> np.ndarray:
    """Evaluate a curve with per-key tangent modes at frames x (1-D array).
    Needs at least two keys; holds the end values outside the key range."""
    f = np.asarray(frames, np.float64)
    v = np.asarray(values, np.float64)
    n = len(f)
    x = np.asarray(x, np.float64)
    mode = resolved_modes(tangents, interp)
    xc = np.clip(x, f[0], f[-1])
    i = np.clip(np.searchsorted(f, xc, side="right") - 1, 0, n - 2)
    x0, x1 = f[i], f[i + 1]
    h = x1 - x0
    t = (xc - x0) / h
    s_in, s_out = key_slopes(f, v, tangents, slopes, interp)
    m0 = s_out[i] * h
    m1 = s_in[i + 1] * h
    # legacy Catmull-Rom works in t-units directly; keep it bit-identical
    idx = np.arange(n)
    cr = 0.5 * (v[np.minimum(idx + 1, n - 1)] - v[np.maximum(idx - 1, 0)])
    m0 = np.where(mode[i] == -1, cr[i], m0)
    m1 = np.where(mode[i + 1] == -1, cr[i + 1], m1)
    p0, p1 = v[i], v[i + 1]
    t2, t3 = t * t, t * t * t
    out = ((2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * m0
           + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * m1)
    step = mode[i] == STEP
    out = np.where(step, p0, out)
    out = np.where(xc >= f[-1], v[-1], out)
    return out
