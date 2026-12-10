"""Image controls shared by the viewport (GPU) and the tracker (CPU).

Laid out as 3DEqualizer's Image Controls window: sections that each have their
own on/off switch.

* Curves: one tone curve through points (x, y) in 0..1, piecewise linear, on
  every channel. Stored as text ``"x,y;x,y;..."`` so it saves and undoes like
  any other attribute; ``""`` is the identity.
* Color Controls: contrast and saturation (multipliers, 1 neutral; the window
  shows them as offsets from 0 like 3DE), red / green / blue and brightness
  offsets (0 neutral), gamma (1 neutral).
* Blur/Sharpen: one amount, positive sharpens, negative blurs (3x3 kernel).

``effective`` turns a camera's stored values into the values to draw with:
a section switched off gives neutral values. The order the controls are
applied in is the same on GPU and CPU: blur/sharpen, exposure, display
transform, contrast, saturation, colour offsets, gamma, curve.

No Qt.
"""
from __future__ import annotations

import numpy as np

MAX_CURVE_POINTS = 16

NEUTRAL = {
    "ic_exposure": 0.0, "ic_gamma": 1.0, "ic_contrast": 1.0, "ic_saturation": 1.0,
    "ic_red": 0.0, "ic_green": 0.0, "ic_blue": 0.0, "ic_brightness": 0.0,
    "ic_sharpen": 0.0, "ic_curve": "", "ic_channel": "rgb", "ic_invert": False,
    "ic_color_on": True, "ic_curves_on": False, "ic_blur_on": True,
}

COLOR_KEYS = ("ic_gamma", "ic_contrast", "ic_saturation", "ic_red", "ic_green", "ic_blue", "ic_brightness")


def parse_curve(text: str) -> np.ndarray:
    """(n, 2) curve points sorted by x, clamped to 0..1; the identity (two points)
    for empty or unreadable text."""
    pts = []
    for part in str(text or "").split(";"):
        xy = part.split(",")
        if len(xy) != 2:
            continue
        try:
            x, y = float(xy[0]), float(xy[1])
        except ValueError:
            continue
        if np.isfinite(x) and np.isfinite(y):
            pts.append((min(1.0, max(0.0, x)), min(1.0, max(0.0, y))))
    if len(pts) < 2:
        return np.array([[0.0, 0.0], [1.0, 1.0]])
    a = np.array(sorted(pts)[:MAX_CURVE_POINTS], np.float64)
    return a


def curve_text(points) -> str:
    """Text for curve points (sorted, at most MAX_CURVE_POINTS); "" for the identity."""
    a = np.asarray(points, np.float64).reshape(-1, 2)
    a = a[np.argsort(a[:, 0], kind="stable")][:MAX_CURVE_POINTS]
    a = np.clip(a, 0.0, 1.0)
    if len(a) == 2 and np.allclose(a, [[0, 0], [1, 1]]):
        return ""
    return ";".join(f"{x:.4f},{y:.4f}" for x, y in a)


def is_identity(points) -> bool:
    a = np.asarray(points, np.float64)
    return bool(np.allclose(np.interp(np.linspace(0, 1, 33), a[:, 0], a[:, 1]), np.linspace(0, 1, 33), atol=1e-6))


def effective(values: dict) -> dict:
    """Values to draw with: stored values over neutral ones, sections that are
    switched off made neutral."""
    v = {**NEUTRAL, **{k: values[k] for k in values if k in NEUTRAL}}
    if not v["ic_color_on"]:
        for k in COLOR_KEYS:
            v[k] = NEUTRAL[k]
    if not v["ic_blur_on"]:
        v["ic_sharpen"] = 0.0
    if not v["ic_curves_on"]:
        v["ic_curve"] = ""
    return v


def blur_sharpen(rgb: np.ndarray, amount: float) -> np.ndarray:
    """3x3 cross kernel on (h, w, 3), edges replicated. amount > 0 sharpens,
    amount < 0 blends towards the 5-tap average (-1: fully)."""
    if amount == 0:
        return rgb
    p = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    n = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    if amount > 0:
        return rgb + np.float32(amount) * (4.0 * rgb - n)
    avg = (rgb + n) / np.float32(5.0)
    return rgb + np.float32(-amount) * (avg - rgb)


def color(rgb: np.ndarray, v: dict) -> np.ndarray:
    """Contrast, saturation, colour offsets, gamma and curve on display values (..., 3)."""
    luma = np.array([0.2126, 0.7152, 0.0722], np.float32)
    rgb = (rgb - 0.5) * np.float32(v["ic_contrast"]) + 0.5
    y = rgb @ luma
    rgb = y[..., None] + (rgb - y[..., None]) * np.float32(v["ic_saturation"])
    off = np.array([v["ic_red"], v["ic_green"], v["ic_blue"]], np.float32) + np.float32(v["ic_brightness"])
    rgb = rgb + off
    rgb = np.power(np.maximum(rgb, 0.0), np.float32(1.0 / max(0.05, float(v["ic_gamma"]))))
    if v["ic_curve"]:
        c = parse_curve(v["ic_curve"])
        rgb = np.interp(np.clip(rgb, 0.0, 1.0), c[:, 0], c[:, 1]).astype(np.float32)
    return rgb
