"""Dynamic distortion: a parameter as a function of focal length, focus
distance, or both (2D lookup).

A table lives in ``Lens.dynamic[param]`` and is plain JSON::

    {"by": "focal", "focal": [18, 25, 35], "values": [-0.08, -0.04, -0.01]}
    {"by": "focus", "focus": [0.5, 1, 3, 1e3], "values": [...]}
    {"by": "focal_focus", "focal": [f0, f1, ...], "focus": [d0, d1, ...],
     "values": [[v(f0,d0), v(f0,d1), ...], [v(f1,d0), ...], ...]}

Focal is in mm, focus in metres. Values are interpolated with a monotone
piecewise cubic (Fritsch-Carlson), so the curve is smooth (C1) and never
overshoots between measured stops; outside the measured range the end value is
held. A 2D table is interpolated focus-wise along each focal row, then
focal-wise across the rows.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

BY = ("focal", "focus", "focal_focus")
BY_LABELS = {"focal": "Focal length", "focus": "Focus distance", "focal_focus": "Focal and focus"}


def pchip(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    """Monotone cubic interpolation through (xs, ys) at x, held outside."""
    xs = np.asarray(xs, np.float64)
    ys = np.asarray(ys, np.float64)
    n = len(xs)
    if n == 0:
        raise ValueError("empty table")
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    if n == 1 or x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    h = np.diff(xs)
    if np.any(h <= 0):
        raise ValueError("table stops must be distinct")
    d = np.diff(ys) / h
    m = np.zeros(n)
    if n == 2:
        m[:] = d[0]
    else:
        for k in range(1, n - 1):
            if d[k - 1] * d[k] <= 0:
                m[k] = 0.0
            else:
                w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
                m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
        m[0] = _end_slope(h[0], h[1], d[0], d[1])
        m[-1] = _end_slope(h[-1], h[-2], d[-1], d[-2])
    k = int(np.searchsorted(xs, x, side="right") - 1)
    t = (x - xs[k]) / h[k]
    t2, t3 = t * t, t * t * t
    return float((2 * t3 - 3 * t2 + 1) * ys[k] + (t3 - 2 * t2 + t) * h[k] * m[k]
                 + (-2 * t3 + 3 * t2) * ys[k + 1] + (t3 - t2) * h[k] * m[k + 1])


def _end_slope(h0: float, h1: float, d0: float, d1: float) -> float:
    m = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if np.sign(m) != np.sign(d0):
        return 0.0
    if np.sign(d0) != np.sign(d1) and abs(m) > abs(3 * d0):
        return 3 * d0
    return m


def evaluate_table(table: dict[str, Any], focal_mm: float, focus_m: float) -> float:
    by = table.get("by", "focal")
    vals = table["values"]
    if by == "focal":
        return pchip(table["focal"], vals, focal_mm)
    if by == "focus":
        return pchip(table["focus"], vals, focus_m)
    if by == "focal_focus":
        fo = table["focus"]
        rows = [pchip(fo, row, focus_m) for row in vals]
        return pchip(table["focal"], rows, focal_mm)
    raise ValueError(f"unknown dynamic table kind {by!r}")


def validate_table(table: dict[str, Any]) -> None:
    """Raise ValueError if a table is malformed."""
    by = table.get("by")
    if by not in BY:
        raise ValueError(f"'by' must be one of {BY}")
    vals = table.get("values")
    if by in ("focal", "focus"):
        xs = table.get(by)
        if not xs or len(xs) != len(vals):
            raise ValueError("stops and values must have the same, non-zero length")
        if len(set(float(x) for x in xs)) != len(xs):
            raise ValueError("stops must be distinct")
    else:
        fl, fo = table.get("focal"), table.get("focus")
        if not fl or not fo or len(vals) != len(fl) or any(len(r) != len(fo) for r in vals):
            raise ValueError("values must be a focal x focus grid")
        if len(set(map(float, fl))) != len(fl) or len(set(map(float, fo))) != len(fo):
            raise ValueError("stops must be distinct")
    evaluate_table(table, float(np.mean(table.get("focal", [35]))), float(np.mean(table.get("focus", [1]))))


def new_table(by: str, value: float, focal_mm: float, focus_m: float) -> dict[str, Any]:
    """A one-stop table holding the current value at the current focal/focus."""
    if by == "focal":
        return {"by": "focal", "focal": [float(focal_mm)], "values": [float(value)]}
    if by == "focus":
        return {"by": "focus", "focus": [float(focus_m)], "values": [float(value)]}
    return {"by": "focal_focus", "focal": [float(focal_mm)], "focus": [float(focus_m)],
            "values": [[float(value)]]}
