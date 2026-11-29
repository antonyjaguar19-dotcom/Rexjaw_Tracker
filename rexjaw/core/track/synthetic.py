"""Synthetic shots with known point paths, for tests, benchmarks and demos.

A band-limited random texture is rendered at 4x resolution, moved with a
known similarity motion (pan, roll, zoom and sub-pixel shake), box-filtered
down to plate resolution, blurred and given noise. Because the texture is
smooth at the 4x scale, sub-pixel motion is reproduced exactly, so the true
plate position of every texture point is known on every frame.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

SS = 4  # supersampling factor


@dataclass
class Motion:
    """Texture point P (plate px of frame 0) appears at X = s R (P - o) + o + t."""

    pan: tuple[float, float] = (0.3, 0.18)     # px per frame
    roll_deg: float = 3.0                      # total over the shot
    zoom: float = 0.04                         # total scale change over the shot
    shake: float = 1.2                         # px amplitude of sub-pixel shake

    def matrix(self, i: int, n: int, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        t = i / max(1, n - 1)
        a = math.radians(self.roll_deg * t)
        s = 1.0 + self.zoom * t
        M = s * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        o = np.array([w / 2, h / 2])
        sh = self.shake * np.array([math.sin(i * 0.9) + 0.4 * math.sin(i * 2.3),
                                    math.cos(i * 1.1) + 0.3 * math.sin(i * 1.7 + 1)])
        b = o + np.array(self.pan) * i + sh - M @ o
        return M, b


def texture(w: int, h: int, seed: int = 1, margin: int = 160, contrast: float = 0.25) -> tuple[np.ndarray, int]:
    """Hi-res texture covering the plate plus a margin (plate px). Returns (tex, margin)."""
    rng = np.random.default_rng(seed)
    H, W = (h + 2 * margin) * SS, (w + 2 * margin) * SS
    tex = np.zeros((H, W), np.float32)
    for sigma, amp in ((SS * 1.2, 1.0), (SS * 3.0, 1.5), (SS * 8.0, 2.0)):
        n = rng.standard_normal((H, W)).astype(np.float32)
        tex += amp * cv2.GaussianBlur(n, (0, 0), sigma)
    tex = (tex - tex.mean()) / tex.std()
    return (0.45 + contrast * np.tanh(tex)).astype(np.float32), margin


def render(tex: np.ndarray, margin: int, w: int, h: int, M: np.ndarray, b: np.ndarray,
           blur: float = 0.7, noise: float = 0.01, rng=None) -> np.ndarray:
    """One plate frame (h, w) float32 for motion X = M P + b."""
    Minv = np.linalg.inv(M)
    # dst hi-res array coord q -> plate X = (q + 0.5) / SS -> P = Minv (X - b)
    # -> texture hi-res array coord = (P + margin) * SS - 0.5
    A = SS * Minv / SS
    c = SS * (Minv @ (0.5 / SS - b) + margin) - 0.5
    aff = np.hstack([A, c[:, None]]).astype(np.float64)
    hi = cv2.warpAffine(tex, aff, (w * SS, h * SS), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                        borderMode=cv2.BORDER_REFLECT)
    img = cv2.resize(hi, (w, h), interpolation=cv2.INTER_AREA)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if noise > 0:
        rng = rng or np.random.default_rng(0)
        img = img + rng.normal(0, noise, img.shape).astype(np.float32)
    return img.astype(np.float32)


@dataclass
class Shot:
    frames: dict[int, np.ndarray]           # frame -> (h, w, 4) float32 RGBA
    truth: np.ndarray                       # (n_points, n_frames, 2) plate px
    first: int
    w: int
    h: int


def make_shot(w: int = 480, h: int = 360, n: int = 100, points: int = 12, first: int = 1,
              motion: Motion | None = None, blur: float = 0.7, noise: float = 0.01, seed: int = 1,
              border: int = 90) -> Shot:
    """Render n frames and the true paths of `points` texture points on a grid."""
    motion = motion or Motion()
    tex, margin = texture(w, h, seed)
    rng = np.random.default_rng(seed + 100)
    cols = int(math.ceil(math.sqrt(points * w / h)))
    rows = int(math.ceil(points / cols))
    xs = np.linspace(border, w - border, cols)
    ys = np.linspace(border, h - border, rows)
    P = np.array([(x, y) for y in ys for x in xs])[:points] + rng.uniform(-3, 3, (points, 2))
    frames, truth = {}, np.zeros((points, n, 2))
    for i in range(n):
        M, b = motion.matrix(i, n, w, h)
        g = render(tex, margin, w, h, M, b, blur, noise, rng)
        frames[first + i] = np.dstack([g, g, g, np.ones_like(g)])
        truth[:, i] = P @ M.T + b
    return Shot(frames, truth, first, w, h)


def dot_frames(w: int, h: int, paths: np.ndarray, first: int = 1, radius: float = 3.0,
               noise: float = 0.01, bright: bool = True, seed: int = 3) -> dict[int, np.ndarray]:
    """Frames with Gaussian dots following paths (n_points, n_frames, 2) on a mild gradient."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    out = {}
    for i in range(paths.shape[1]):
        img = (0.3 if bright else 0.8) + 0.1 * xx / w
        for p in paths[:, i]:
            d = np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / (2 * radius ** 2))
            img = img + (0.5 if bright else -0.5) * d
        img = (img + rng.normal(0, noise, img.shape)).astype(np.float32)
        out[first + i] = np.dstack([img, img, img, np.ones_like(img)])
    return out


def corner_frames(w: int, h: int, path: np.ndarray, first: int = 1, blur: float = 0.8,
                  noise: float = 0.005) -> dict[int, np.ndarray]:
    """Checkerboard X-corner following path (n_frames, 2), with exact pixel-area coverage."""
    out = {}
    rng = np.random.default_rng(5)
    i = np.arange(w, dtype=np.float64)
    j = np.arange(h, dtype=np.float64)
    for k, (cx, cy) in enumerate(path):
        fx = np.clip(i + 1 - cx, 0, 1)[None, :]   # part of each pixel right of the corner
        fy = np.clip(j + 1 - cy, 0, 1)[:, None]   # part below it
        cover = fx * (1 - fy) + (1 - fx) * fy     # quadrants where exactly one holds
        img = (0.2 + 0.6 * cover).astype(np.float32)
        img = cv2.GaussianBlur(img, (0, 0), blur) + rng.normal(0, noise, (h, w)).astype(np.float32)
        out[first + k] = np.dstack([img, img, img, np.ones_like(img)]).astype(np.float32)
    return out
