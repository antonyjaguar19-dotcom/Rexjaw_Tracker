"""Ground truth of a QC shot: camera pose and lens per frame, projection of
world points into the distorted plate (with rolling shutter), and ray casts
into the scene primitives to get the true 3D position of a tracked feature."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import ldmodel as L
from shots import FB_W, H, W


class GT:
    def __init__(self, shot_dir: Path):
        self.d = Path(shot_dir)
        self.j = json.loads((self.d / "gt.json").read_text())
        self.frames = list(range(self.j["first"], self.j["last"] + 1))
        self.rs = float(self.j["rs_readout"])

    def lens(self, f: int) -> dict:
        return self.j["frames"][str(f)]

    def matrix(self, f: int, dt: float = 0.0) -> np.ndarray:
        """Camera to world 4x4 at frame f + dt (dt within +-0.5), Blender axes."""
        fr = self.j["frames"][str(f)]
        if abs(dt) < 1e-9:
            return np.array(fr["matrix_world"])
        keys = sorted(fr["sub"], key=float)
        ts = np.array([float(k) for k in keys])
        dt = float(np.clip(dt, ts[0], ts[-1]))
        i = int(np.searchsorted(ts, dt) - 1)
        i = max(0, min(i, len(ts) - 2))
        a = (dt - ts[i]) / (ts[i + 1] - ts[i])
        m0, m1 = np.array(fr["sub"][keys[i]]), np.array(fr["sub"][keys[i + 1]])
        m = m0 * (1 - a) + m1 * a
        u, _s, vt = np.linalg.svd(m[:3, :3])        # re-orthonormalise the rotation
        m[:3, :3] = u @ vt
        return m

    def project(self, f: int, X: np.ndarray, distorted: bool = True) -> np.ndarray:
        """World points (N,3) to plate pixels (N,2) at frame f; NaN behind camera."""
        X = np.atleast_2d(np.asarray(X, np.float64))
        lens = self.lens(f)
        y_guess = np.full(len(X), H / 2)
        for _ in range(4 if self.rs > 0 else 1):
            out = np.full((len(X), 2), np.nan)
            for i in range(len(X)):
                dt = self.rs * (y_guess[i] / H - 0.5) if self.rs > 0 else 0.0
                m = self.matrix(f, dt)
                pc = np.linalg.inv(m) @ np.append(X[i], 1.0)
                if pc[2] >= -1e-6:
                    continue
                xm = lens["focal"] * pc[0] / -pc[2]
                ym = lens["focal"] * pc[1] / -pc[2]
                px = W / 2 + xm * W / FB_W
                py = H / 2 - ym * W / FB_W
                out[i] = (px, py)
            if distorted:
                ok = ~np.isnan(out[:, 0])
                dx, dy = L.distort_px(out[ok, 0], out[ok, 1], lens["c2"], lens["c4"])
                out[ok, 0], out[ok, 1] = dx, dy
            y_guess = np.where(np.isnan(out[:, 1]), H / 2, out[:, 1])
        return out

    def ray(self, f: int, x: float, y: float):
        """World ray (origin, direction) through distorted plate pixel (x, y) at frame f."""
        lens = self.lens(f)
        ux, uy = L.undistort_px(x, y, lens["c2"], lens["c4"])
        dt = self.rs * (y / H - 0.5) if self.rs > 0 else 0.0
        m = self.matrix(f, dt)
        d_cam = np.array([(float(ux) - W / 2) * FB_W / W, (H / 2 - float(uy)) * FB_W / W, -lens["focal"]])
        d = m[:3, :3] @ d_cam
        return m[:3, 3], d / np.linalg.norm(d)

    def raycast(self, o, d):
        """Nearest hit with the scene primitives, or None."""
        best = (np.inf, None)
        for b in self.j["boxes"]:
            c = np.array(b["center"])
            half = np.array(b["size"]) / 2
            a = math.radians(b["rot_z"])
            R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            ol, dl = R.T @ (o - c), R.T @ d
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (-half - ol) / dl, (half - ol) / dl
            tn = np.nanmax(np.minimum(t1, t2))
            tf = np.nanmin(np.maximum(t1, t2))
            if tn <= tf and tf > 0 and tn > 0 and tn < best[0]:
                best = (tn, o + tn * d)
        for p in self.j["planes"]:
            rx, ry, rz = (math.radians(v) for v in p["rot"])
            Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
            Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
            R = Rz @ Rx                                  # Blender XYZ Euler
            n = R @ np.array([0, 0, 1.0])
            c = np.array(p["center"])
            den = n @ d
            if abs(den) < 1e-9:
                continue
            t = (n @ (c - o)) / den
            if t <= 0 or t >= best[0]:
                continue
            q = o + t * d
            lu = R.T @ (q - c)
            if abs(lu[0]) <= p["size"][0] / 2 and abs(lu[1]) <= p["size"][1] / 2:
                best = (t, q)
        return best[1]
