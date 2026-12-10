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
* Chroma Key (Manual Tracking's Pick + / Pick - / Reset): colours picked on
  the plate, stored as text ``"+r,g,b;-r,g,b;..."`` (display values 0..1).
  The image turns into a key: white where the colour is near a "+" pick (and
  nearer to it than to any "-" pick), black elsewhere. ``""`` is off.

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
    "ic_chroma": "", "ic_chroma_tol": 0.15, "ic_chroma_on": True, "ic_chroma_invert": False,
    "ic_chroma_contrast": 0.0,
}
MAX_CHROMA = 8


def parse_chroma(text: str) -> list[tuple[int, tuple[float, float, float]]]:
    """[(+1 | -1, (r, g, b)), ...] of a chroma key text."""
    out = []
    for part in str(text or "").split(";"):
        part = part.strip()
        if len(part) < 2 or part[0] not in "+-":
            continue
        try:
            r, g, b = (float(v) for v in part[1:].split(","))
        except ValueError:
            continue
        out.append((1 if part[0] == "+" else -1, (r, g, b)))
    return out[:MAX_CHROMA]


def chroma_text(picks) -> str:
    return ";".join(f"{'+' if s > 0 else '-'}{r:.4f},{g:.4f},{b:.4f}" for s, (r, g, b) in picks[:MAX_CHROMA])


def chroma_key(rgb: np.ndarray, text: str, tol: float = 0.15, invert: bool = False,
               contrast: float = 0.0) -> np.ndarray:
    """The key of display values (..., 3) as grey (..., 3): 1 near a + pick
    (0 with invert); contrast 0..1 hardens the key's edge."""
    picks = parse_chroma(text)
    if not any(s > 0 for s, _c in picks):
        return rgb
    dp = np.full(rgb.shape[:-1], 1e9, np.float32)
    dm = np.full(rgb.shape[:-1], 1e9, np.float32)
    for s, c in picks:
        d = np.linalg.norm(rgb - np.asarray(c, np.float32), axis=-1)
        if s > 0:
            dp = np.minimum(dp, d)
        else:
            dm = np.minimum(dm, d)
    k = np.clip(1.0 - dp / max(1e-4, float(tol)), 0.0, 1.0)
    k[dm < dp] = 0.0
    k = np.clip((k - 0.5) * (1.0 + 9.0 * float(contrast)) + 0.5, 0.0, 1.0)
    if invert:
        k = 1.0 - k
    return np.repeat(k[..., None], 3, -1).astype(np.float32)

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
    if not v["ic_chroma_on"]:
        v["ic_chroma"] = ""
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
    if v.get("ic_chroma"):
        rgb = chroma_key(np.clip(rgb, 0.0, 1.0), v["ic_chroma"], float(v.get("ic_chroma_tol", 0.15)),
                         bool(v.get("ic_chroma_invert", False)), float(v.get("ic_chroma_contrast", 0.0)))
    return rgb


def display(img: np.ndarray, v: dict, lut=None) -> np.ndarray:
    """The whole view pipeline on the CPU (Preferences: Use Legacy OpenGL Image
    Rendering): plate (h, w, 3|4) scene values to display values (h, w, 3), in
    the order the view's shader uses."""
    v = {**NEUTRAL, **v}
    img = np.asarray(img, np.float32)
    rgb = img[..., :3]
    ch = v.get("ic_channel", "rgb")
    if ch == "alpha":
        a = img[..., 3] if img.shape[-1] > 3 else np.ones(img.shape[:2], np.float32)
        out = np.repeat(a[..., None], 3, axis=-1)
    else:
        rgb = blur_sharpen(rgb, float(v["ic_sharpen"]))
        rgb = rgb * np.float32(2.0 ** float(v["ic_exposure"]))
        rgb = lut.apply(rgb) if lut is not None else np.clip(rgb, 0.0, 1.0)
        out = color(rgb, {**v, "ic_chroma": ""})
        idx = {"red": 0, "green": 1, "blue": 2}.get(ch)
        if idx is not None:
            out = np.repeat(out[..., idx:idx + 1], 3, axis=-1)
        elif ch == "luma":
            y = out @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            out = np.repeat(y[..., None], 3, axis=-1)
        if v.get("ic_chroma"):
            out = chroma_key(np.clip(out, 0.0, 1.0), v["ic_chroma"], float(v.get("ic_chroma_tol", 0.15)),
                             bool(v.get("ic_chroma_invert", False)), float(v.get("ic_chroma_contrast", 0.0)))
    if v.get("ic_invert"):
        out = 1.0 - out
    return np.clip(out, 0.0, 1.0).astype(np.float32)


ANIMATABLE = ("ic_exposure", "ic_gamma", "ic_contrast", "ic_saturation", "ic_red", "ic_green", "ic_blue",
              "ic_brightness", "ic_sharpen")


def at_frame(cam, frame: float | None) -> dict:
    """A camera's stored image controls, animated ones (Image Controls
    Animation Tool: ic_* curves on the camera) at `frame`."""
    v = {k: getattr(cam, k) for k in NEUTRAL if hasattr(cam, k)}
    if frame is not None:
        for k in ANIMATABLE:
            c = cam.curves.get(k)
            if c is not None and len(c):
                v[k] = float(c.evaluate(float(frame)))
    return v


def animated(cam) -> bool:
    return any(len(cam.curves.get(k, ())) for k in ANIMATABLE)
