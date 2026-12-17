"""Make plates with a known lens distortion, to try out the Distortion Grid
window (F3): a checkerboard seen at two angles and square-on, and a building
with straight edges. The true lens values are written next to them.

    python tools/make_lens_test_plates.py [folder]        (default Test/Lens_Test)
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rexjaw.core.lens import LensContext, get_model  # noqa: E402
from rexjaw.core.lens.calib_grid import chart_homography, render_chart  # noqa: E402

CTX = LensContext(1920, 1080, (36.0, 20.25), 1.0, focal_mm=24.0)
MODEL = "radial_standard_deg4"
TRUTH = {"Distortion - Degree 2": -0.10, "Quartic Distortion - Degree 4": 0.015}
SQUARES = (14, 9)                     # so 13 x 8 inner corners
CHARTS = {1: (24.0, -20.0, 4.0), 2: (-22.0, 24.0, -5.0), 3: (0.0, 0.0, 0.0)}      # frame: tilt, frame 3 square-on


def finish(img: np.ndarray, seed: int) -> np.ndarray:
    """What a camera adds: a little softness, light falling off, noise."""
    h, w = img.shape[:2]
    out = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 0.8)
    y, x = np.mgrid[0:h, 0:w]
    r2 = ((x - w / 2) ** 2 + (y - h / 2) ** 2) / (w / 2) ** 2
    out *= (1 - 0.22 * r2)[..., None]
    out += np.random.default_rng(seed).normal(0, 0.012, out.shape)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def building_ideal(k: int, pad: int) -> np.ndarray:
    """The building as a lens without distortion sees it, k times the size, `pad` px round it."""
    W, H = CTX.width_px, CTX.height_px
    f = CTX.focal_mm / CTX.filmback_mm[0] * W
    a = np.radians(34.0)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    t = np.radians(-9.0)                                       # the camera looks up a little
    R = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]) @ R
    T = np.array([-3.2, -0.6, 10.5])
    img = np.zeros(((H + 2 * pad) * k, (W + 2 * pad) * k, 3), np.float32)
    img[:] = np.linspace(0, 1, img.shape[0])[:, None, None] * np.array([0.25, 0.2, 0.1]) + (0.55, 0.68, 0.85)

    def px(P):
        c = np.asarray(P, float) @ R.T + T
        c[:, 2] = np.maximum(c[:, 2], 0.2)
        return (np.stack([W / 2 + f * c[:, 0] / c[:, 2], H / 2 + f * c[:, 1] / c[:, 2]], 1) + pad) * k

    def quad(P, col):
        cv2.fillConvexPoly(img, np.round(px(P) * 16).astype(np.int32), col, cv2.LINE_AA, 4)

    quad([(-40, 4, -9), (40, 4, -9), (40, 4, 60), (-40, 4, 60)], (0.42, 0.42, 0.40))          # street
    front = lambda x0, y0, x1, y1, z=0.0: [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]  # noqa: E731
    side = lambda z0, y0, z1, y1, x=6.0: [(x, y0, z0), (x, y0, z1), (x, y1, z1), (x, y1, z0)]  # noqa: E731
    quad(front(-9, -6, 6, 4), (0.78, 0.70, 0.58))
    quad(side(0, -6, 16, 4), (0.52, 0.46, 0.38))
    for floor in range(5):
        y = -5.4 + floor * 2.0
        for i in range(7):
            x = -8.4 + i * 2.05
            quad(front(x - 0.12, y - 0.12, x + 1.32, y + 1.32), (0.93, 0.91, 0.86))
            quad(front(x, y, x + 1.2, y + 1.2), (0.16, 0.21, 0.28))
            quad(front(x + 0.56, y, x + 0.64, y + 1.2), (0.93, 0.91, 0.86))
        for i in range(6):
            z = 1.0 + i * 2.5
            quad(side(z, y, z + 1.4, y + 1.2), (0.10, 0.13, 0.18))
        quad(front(-9, y + 1.5, 6, y + 1.62), (0.40, 0.33, 0.26))                              # ledges
        quad(side(0, y + 1.5, 16, y + 1.62), (0.27, 0.22, 0.17))
    quad(front(-9.3, -6.5, 6.3, -6), (0.35, 0.30, 0.26))
    return img


def building() -> np.ndarray:
    k, pad = 3, 420
    img = building_ideal(k, pad)
    m = get_model(MODEL)
    s = 2                                                       # samples a side per pixel
    out = np.zeros((CTX.height_px, CTX.width_px, 3), np.float32)
    for oy in (np.arange(s) + 0.5) / s:
        for ox in (np.arange(s) + 0.5) / s:
            gx, gy = np.meshgrid(np.arange(CTX.width_px) + ox, np.arange(CTX.height_px) + oy)
            q = (m.undistort(np.stack([gx, gy], -1).reshape(-1, 2), {**m.defaults(), **TRUTH}, CTX) + pad) * k - 0.5
            q = q.reshape(CTX.height_px, CTX.width_px, 2).astype(np.float32)
            out += cv2.remap(img, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out / s ** 2


def main(folder: str | Path) -> dict:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    m = get_model(MODEL)
    p = {**m.defaults(), **TRUTH}
    for f, tilt in CHARTS.items():
        g = render_chart(MODEL, p, CTX, chart_homography(CTX, SQUARES, 0.95, tilt), SQUARES)
        cv2.imwrite(str(folder / f"chart.{f:04d}.png"), finish(np.repeat(g[..., None], 3, 2), f))
    cv2.imwrite(str(folder / "building.0001.png"), finish(building(), 9)[..., ::-1])
    info = {"model": MODEL, "distortion": TRUTH, **dataclasses.asdict(CTX), "inner_corners": [SQUARES[0] - 1, SQUARES[1] - 1],
            "chart_frames": {f: list(t) for f, t in CHARTS.items()}}
    (folder / "true_lens.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "Test" / "Lens_Test"
    main(out)
    print(f"Test plates written to {out}")
