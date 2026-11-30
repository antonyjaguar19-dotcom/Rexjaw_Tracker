"""Synthetic production shots with known answers, for QA of RexJaw Tracker.

Independent of the application code: NumPy ray casting + OpenImageIO only.

Scene: a ground plane, walls and oriented boxes, all with multi-octave value
noise albedo (high-frequency, trackable everywhere) and procedural tracking
markers (dark disc in a bright ring) whose centres are the truth feature points.
Lambert shading from one sun plus ambient, a sky gradient where nothing is hit.

Conventions (same as docs/CONVENTIONS.md of the app):
  * World right-handed, Y up, units cm.
  * Camera looks down local -Z, +Y up, +X right. Pose = camera-to-world:
    centre C and rotation R (columns = camera axes in world).
  * Euler angles in degrees, rotation order "ZXY" = Z applied first, then X,
    then Y:  R = Ry(ry) @ Rx(rx) @ Rz(rz).
  * Plate pixels: origin at the top-left corner, x right, y down, the centre of
    the first pixel is (0.5, 0.5). Principal point at the plate centre.
  * fx = focal_mm / filmback_w_mm * width_px, square pixels.
  * Ideal (pinhole) pixel of a camera-space point (X, Y, Z), Z < 0:
        x = W/2 + fx * X / -Z,   y = H/2 - fx * Y / -Z
  * Lens distortion (shot d), "QA radial", ideal -> plate:
        p = (pixel - centre) / R,  R = half the plate diagonal in pixels
        p_plate = p_ideal * (1 + k1 |p_ideal|^2 + k2 |p_ideal|^4)
    (the same polynomial in focal-normalised coordinates has
     k1_f = k1 (fx/R)^2 and k2_f = k2 (fx/R)^4; both are written to truth.json).
  * Rolling shutter (shot e): plate row y (continuous, pixels) is exposed at
        time = frame + readout * (y / H - 0.5)
    so the centre row is exposed at the frame time and the camera truth of a
    frame is the pose at the frame time.
  * Motion blur: shutter open from frame - s/2 to frame + s/2; the truth is at
    the frame time (the centre of the shutter interval).
  * Witness cameras: shot frame = camera frame + frame_offset.
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

GENERATOR = "rexjaw-qa-synth 1"

# ======================================================================= maths


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def euler_zxy(r_deg) -> np.ndarray:
    """R = Ry @ Rx @ Rz from (rx, ry, rz) degrees (Z applied first)."""
    rx, ry, rz = np.radians(r_deg)
    return rot_y(ry) @ rot_x(rx) @ rot_z(rz)


def zxy_from_matrix(R) -> np.ndarray:
    """(rx, ry, rz) degrees with R = Ry Rx Rz."""
    rx = math.asin(max(-1.0, min(1.0, -R[1, 2])))
    rz = math.atan2(R[1, 0], R[1, 1])
    ry = math.atan2(R[0, 2], R[2, 2])
    return np.degrees([rx, ry, rz])


def look_at(c, target, roll_deg=0.0) -> np.ndarray:
    """Camera-to-world rotation looking from c at target, world up +Y, then rolled."""
    f = np.asarray(target, float) - np.asarray(c, float)
    f /= np.linalg.norm(f)
    z = -f
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1) @ rot_z(math.radians(roll_deg))


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


@dataclass
class Pose:
    C: np.ndarray
    R: np.ndarray           # camera-to-world (or object-to-world)

    @staticmethod
    def of(c, R) -> "Pose":
        return Pose(np.asarray(c, float), np.asarray(R, float))


@dataclass
class Lens:
    k1: float = 0.0
    k2: float = 0.0

    @property
    def active(self) -> bool:
        return self.k1 != 0.0 or self.k2 != 0.0


def distort_px(xy, w, h, lens: Lens):
    """Ideal -> plate pixels (QA radial model)."""
    xy = np.asarray(xy, float)
    if not lens.active:
        return xy.copy()
    c = np.array([w / 2, h / 2])
    R = 0.5 * math.hypot(w, h)
    p = (xy - c) / R
    r2 = (p * p).sum(-1, keepdims=True)
    return c + R * p * (1 + lens.k1 * r2 + lens.k2 * r2 * r2)


def undistort_px(xy, w, h, lens: Lens, iters: int = 30):
    """Plate -> ideal pixels (Newton on the radius)."""
    xy = np.asarray(xy, float)
    if not lens.active:
        return xy.copy()
    c = np.array([w / 2, h / 2])
    R = 0.5 * math.hypot(w, h)
    pd = (xy - c) / R
    rd = np.sqrt((pd * pd).sum(-1))
    ru = rd.copy()
    for _ in range(iters):
        f = ru * (1 + lens.k1 * ru ** 2 + lens.k2 * ru ** 4) - rd
        df = 1 + 3 * lens.k1 * ru ** 2 + 5 * lens.k2 * ru ** 4
        ru = ru - f / df
    scale = np.where(rd > 1e-12, ru / np.maximum(rd, 1e-12), 1.0)
    return c + R * pd * scale[..., None]


# ======================================================================= scene


def _hash(ix, iy, seed):
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) ^ (int(seed) * 83492791)
    h = h & 0xFFFFFFFF
    h = ((h >> 16) ^ h) * 0x45D9F3B & 0xFFFFFFFF
    h = ((h >> 16) ^ h) * 0x45D9F3B & 0xFFFFFFFF
    h = (h >> 16) ^ h
    return (h & 0xFFFFFF).astype(np.float32) / float(0xFFFFFF)


def value_noise(u, v, seed, base_cm=24.0, octaves=5):
    """Multi-octave value noise in [0, 1], coordinates in cm."""
    out = np.zeros(u.shape, np.float32)
    amp, tot, f = 1.0, 0.0, 1.0 / base_cm
    for o in range(octaves):
        x, y = u * f, v * f
        ix, iy = np.floor(x), np.floor(y)
        fx, fy = x - ix, y - iy
        fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
        s = seed * 131 + o
        a = _hash(ix, iy, s)
        b = _hash(ix + 1, iy, s)
        c = _hash(ix, iy + 1, s)
        d = _hash(ix + 1, iy + 1, s)
        out += amp * (a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy)
        tot += amp
        amp *= 0.62
        f *= 2.0
    return out / tot


@dataclass
class Face:
    """A rectangle in its object's local space: centre, unit axes u, v, half sizes."""
    name: str
    c: np.ndarray
    u: np.ndarray
    v: np.ndarray
    hu: float
    hv: float
    seed: int
    tint: tuple = (1.0, 1.0, 1.0)
    marker_cell: float = 120.0      # cm between marker candidates
    marker_r: float = 6.0           # dark disc radius, cm
    marker_density: float = 0.5

    @property
    def n(self):
        return np.cross(self.u, self.v)

    def markers(self) -> list[tuple[str, float, float]]:
        """(id, a, b) face coordinates of every marker."""
        g, out = self.marker_cell, []
        na, nb = int(self.hu // g), int(self.hv // g)
        for i in range(-na, na + 1):
            for j in range(-nb, nb + 1):
                a0, b0 = self._marker_in_cell(np.array([i]), np.array([j]))
                if a0 is None:
                    continue
                a, b = float(a0[0]), float(b0[0])
                if np.isnan(a) or abs(a) > self.hu - 2.5 * self.marker_r or abs(b) > self.hv - 2.5 * self.marker_r:
                    continue
                out.append((f"{self.name}_{i}_{j}", a, b))
        return out

    def _marker_in_cell(self, i, j):
        g = self.marker_cell
        on = _hash(i, j, self.seed + 7) < self.marker_density
        ja = (_hash(i, j, self.seed + 11) - 0.5) * 0.5 * g
        jb = (_hash(i, j, self.seed + 13) - 0.5) * 0.5 * g
        a = np.where(on, i * g + ja, np.nan)
        b = np.where(on, j * g + jb, np.nan)
        return a, b

    def albedo(self, a, b):
        tex = value_noise(a, b, self.seed)
        alb = 0.12 + 0.8 * tex ** 1.4
        i, j = np.round(a / self.marker_cell), np.round(b / self.marker_cell)
        ma, mb = self._marker_in_cell(i.astype(np.int64), j.astype(np.int64))
        d = np.hypot(a - ma, b - mb)
        d = np.where(np.isnan(d), 1e9, d)
        inside = (np.abs(ma) <= self.hu - 2.5 * self.marker_r) & (np.abs(mb) <= self.hv - 2.5 * self.marker_r)
        d = np.where(inside, d, 1e9)
        r = self.marker_r
        alb = np.where(d < 1.7 * r, 0.92, alb)
        alb = np.where(d < r, 0.035, alb)
        return alb


def box_faces(name, size, seed, cell=40.0, r=4.5, density=0.6, tint=(1, 1, 1)) -> list[Face]:
    """Six faces of a box centred at the origin of its object space."""
    sx, sy, sz = (s / 2 for s in size)
    X, Y, Z = np.eye(3)
    spec = [("px", X * sx, Z * -1, Y, sz, sy), ("nx", -X * sx, Z, Y, sz, sy),
            ("py", Y * sy, X, -Z, sx, sz), ("ny", -Y * sy, X, Z, sx, sz),
            ("pz", Z * sz, X, Y, sx, sy), ("nz", -Z * sz, -X, Y, sx, sy)]
    return [Face(f"{name}_{n}", c, u, v, hu, hv, seed * 10 + k, tint, cell, r, density)
            for k, (n, c, u, v, hu, hv) in enumerate(spec)]


@dataclass
class SceneObject:
    name: str
    faces: list[Face]
    pose: Callable[[float], Pose] = field(default=lambda t: Pose.of((0, 0, 0), np.eye(3)))
    moving: bool = False


@dataclass
class Scene:
    objects: list[SceneObject]
    sun: np.ndarray = field(default_factory=lambda: np.array([0.45, 0.8, 0.35]) / np.linalg.norm([0.45, 0.8, 0.35]))

    def trace(self, O, D, t):
        """Nearest hit of rays O + s D (world). O: (N,3) or (3,), D: (N,3).
        t: scalar or (N,) times. Returns (s, obj index, face index, a, b, normal world)."""
        N = len(D)
        best = np.full(N, np.inf, np.float64)
        fo = np.full(N, -1, np.int32)
        ff = np.full(N, -1, np.int32)
        A = np.zeros(N)
        B = np.zeros(N)
        O = np.broadcast_to(np.asarray(O, float), D.shape)
        times = np.broadcast_to(np.asarray(t, float), (N,))
        for oi, obj in enumerate(self.objects):
            if obj.moving and np.ndim(t) and np.ptp(times) > 0:
                # per-ray object pose: group rays by unique time (rows / blur samples)
                uts, inv = np.unique(times, return_inverse=True)
                for k, ut in enumerate(uts):
                    m = inv == k
                    self._trace_obj(oi, obj, obj.pose(float(ut)), O[m], D[m], best, fo, ff, A, B, m)
            else:
                self._trace_obj(oi, obj, obj.pose(float(times[0])), O, D, best, fo, ff, A, B, None)
        return best, fo, ff, A, B

    @staticmethod
    def _trace_obj(oi, obj, pose, O, D, best, fo, ff, A, B, mask):
        Rt = pose.R.T
        Ol = (O - pose.C) @ Rt.T
        Dl = D @ Rt.T
        idx = np.nonzero(mask)[0] if mask is not None else None
        for fi, f in enumerate(obj.faces):
            n = f.n
            den = Dl @ n
            with np.errstate(divide="ignore", invalid="ignore"):
                s = ((f.c - Ol) @ n) / den
            P = Ol + s[:, None] * Dl
            a = (P - f.c) @ f.u
            b = (P - f.c) @ f.v
            cur = best if idx is None else best[idx]
            hit = (np.abs(den) > 1e-12) & (s > 1e-6) & (np.abs(a) <= f.hu) & (np.abs(b) <= f.hv) & (s < cur)
            if not hit.any():
                continue
            tgt = np.nonzero(hit)[0] if idx is None else idx[hit]
            best[tgt] = s[hit]
            fo[tgt] = oi
            ff[tgt] = fi
            A[tgt] = a[hit]
            B[tgt] = b[hit]

    def shade(self, D, s, fo, ff, A, B, t):
        N = len(D)
        rgb = np.zeros((N, 3), np.float32)
        sky = np.clip(D[:, 1], -0.2, 1.0)[:, None]
        rgb[:] = (np.array([0.55, 0.65, 0.85]) * (0.6 + 0.6 * sky)).astype(np.float32)
        times = np.broadcast_to(np.asarray(t, float), (N,))
        for oi, obj in enumerate(self.objects):
            for fi, f in enumerate(obj.faces):
                m = (fo == oi) & (ff == fi)
                if not m.any():
                    continue
                alb = f.albedo(A[m], B[m])
                # world normal (pose at the sample time; use the first time for speed)
                R = obj.pose(float(times[m][0])).R if obj.moving else obj.pose(0.0).R
                nw = R @ f.n
                facing = np.sign(-(D[m] @ nw))[:, None]
                lam = np.clip((facing * nw) @ self.sun, 0, None)
                light = 0.28 + 0.9 * lam
                rgb[m] = (alb[:, None] * light[:, None] * np.asarray(f.tint)).astype(np.float32)
        return rgb


# ====================================================================== camera


@dataclass
class CameraRig:
    name: str
    width: int
    height: int
    filmback_mm: tuple
    pose: Callable[[float], Pose]               # shot time -> camera pose
    focal: Callable[[float], float]             # shot time -> focal mm
    lens: Lens = field(default_factory=Lens)
    readout: float = 0.0                        # rolling shutter, frames
    shutter: float = 0.0                        # motion blur, frames (0 = none)
    frame_offset: int = 0                       # shot frame = camera frame + offset
    first_frame: int = 1001
    last_frame: int = 1072

    def fx(self, t) -> float:
        return self.focal(t) / self.filmback_mm[0] * self.width

    def rays(self, xs, ys, t):
        """World rays through plate pixels (xs, ys) at camera-frame time t (+ per-row RS)."""
        shot_t = t + self.frame_offset + self.readout * (ys / self.height - 0.5)
        ideal = undistort_px(np.stack([xs, ys], -1), self.width, self.height, self.lens)
        fx = self.fx(float(t + self.frame_offset))
        dc = np.stack([(ideal[:, 0] - self.width / 2) / fx, -(ideal[:, 1] - self.height / 2) / fx,
                       -np.ones(len(xs))], -1)
        dc /= np.linalg.norm(dc, axis=1, keepdims=True)
        if self.readout == 0.0 and np.ptp(shot_t) == 0:
            p = self.pose(float(shot_t[0]))
            return np.broadcast_to(p.C, dc.shape).copy(), dc @ p.R.T, shot_t
        O = np.zeros_like(dc)
        D = np.zeros_like(dc)
        uts, inv = np.unique(np.round(shot_t, 6), return_inverse=True)
        for k, ut in enumerate(uts):
            m = inv == k
            p = self.pose(float(ut))
            O[m] = p.C
            D[m] = dc[m] @ p.R.T
        return O, D, shot_t

    def project(self, Xw, shot_t: float):
        """World points -> (ideal xy, plate xy, depth) at a single shot time (no RS)."""
        p = self.pose(shot_t)
        Xc = (np.asarray(Xw, float) - p.C) @ p.R
        z = -Xc[:, 2]
        fx = self.fx(shot_t)
        with np.errstate(divide="ignore", invalid="ignore"):
            ideal = np.stack([self.width / 2 + fx * Xc[:, 0] / z, self.height / 2 - fx * Xc[:, 1] / z], -1)
        return ideal, distort_px(ideal, self.width, self.height, self.lens), z


# ====================================================================== render


def render_frame(scene: Scene, cam: CameraRig, frame: int, ss: int = 2, rows_per_chunk: int = 64) -> np.ndarray:
    """Linear RGB float32 (H, W, 3) of camera frame `frame`."""
    W, H = cam.width, cam.height
    out = np.zeros((H, W, 3), np.float32)
    n_time = ss * ss
    offs = [((i + 0.5) / ss, (j + 0.5) / ss) for j in range(ss) for i in range(ss)]
    rng = np.random.default_rng(frame)
    time_order = rng.permutation(n_time)
    for y0 in range(0, H, rows_per_chunk):
        y1 = min(H, y0 + rows_per_chunk)
        yy, xx = np.mgrid[y0:y1, 0:W]
        acc = np.zeros(((y1 - y0) * W, 3), np.float32)
        for k, (ox, oy) in enumerate(offs):
            xs = (xx + ox).ravel().astype(float)
            ys = (yy + oy).ravel().astype(float)
            dt = 0.0
            if cam.shutter > 0:
                dt = ((time_order[k] + 0.5) / n_time - 0.5) * cam.shutter
            O, D, shot_t = cam.rays(xs, ys, frame + dt)
            s, fo, ff, A, B = scene.trace(O, D, shot_t)
            acc += scene.shade(D, s, fo, ff, A, B, shot_t)
        out[y0:y1] = (acc / n_time).reshape(y1 - y0, W, 3)
    return out


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def write_exr(path: Path, rgb: np.ndarray) -> None:
    import OpenImageIO as oiio

    h, w, _ = rgb.shape
    rgba = np.concatenate([rgb, np.ones((h, w, 1), np.float32)], -1)
    out = oiio.ImageOutput.create(str(path))
    spec = oiio.ImageSpec(w, h, 4, oiio.HALF)
    spec.attribute("compression", "zip")
    spec.attribute("rexjaw_qa:generator", GENERATOR)
    if not out.open(str(path), spec):
        raise OSError(out.geterror())
    out.write_image(rgba)
    out.close()


def write_jpg(path: Path, rgb: np.ndarray) -> None:
    import OpenImageIO as oiio

    h, w, _ = rgb.shape
    out = oiio.ImageOutput.create(str(path))
    spec = oiio.ImageSpec(w, h, 3, oiio.UINT8)
    spec.attribute("Compression", "jpeg:95")
    if not out.open(str(path), spec):
        raise OSError(out.geterror())
    out.write_image(srgb_encode(rgb).astype(np.float32))
    out.close()


# ======================================================================= truth


def features(scene: Scene) -> list[dict]:
    out = []
    for oi, obj in enumerate(scene.objects):
        for fi, f in enumerate(obj.faces):
            for mid, a, b in f.markers():
                local = f.c + a * f.u + b * f.v
                out.append({"id": f"{obj.name}:{mid}", "object": obj.name, "moving": obj.moving,
                            "obj_index": oi, "face_index": fi, "local": local.tolist()})
    return out


def _world(scene, feat, t) -> np.ndarray:
    pose = scene.objects[feat["obj_index"]].pose(t)
    return pose.R @ np.asarray(feat["local"]) + pose.C


def track_truth(scene: Scene, cam: CameraRig, feats: list[dict], frame: int, margin: float = 2.0):
    """Per feature: (x, y, x_ideal, y_ideal) on the plate at camera frame `frame`, or None."""
    W, H = cam.width, cam.height
    res = []
    for f in feats:
        y_guess = H / 2.0
        ok = True
        for _ in range(12 if cam.readout else 1):
            t = frame + cam.frame_offset + cam.readout * (y_guess / H - 0.5)
            X = _world(scene, f, t)[None]
            ideal, plate, z = cam.project(X, t)
            if not z[0] > 1.0 or not np.isfinite(plate).all():
                ok = False
                break
            y_guess = float(plate[0, 1])
        if not ok:
            res.append(None)
            continue
        x, y = plate[0]
        if not (margin <= x <= W - margin and margin <= y <= H - margin):
            res.append(None)
            continue
        # visibility: the ray to the marker reaches it, on the same face, not at a grazing angle
        pose = cam.pose(t)
        Dv = X[0] - pose.C
        dist = np.linalg.norm(Dv)
        Dv = (Dv / dist)[None]
        s, fo, ff, _a, _b = scene.trace(pose.C[None], Dv, np.array([t]))
        obj = scene.objects[f["obj_index"]]
        nw = obj.pose(t).R @ obj.faces[f["face_index"]].n
        if not (fo[0] == f["obj_index"] and ff[0] == f["face_index"] and abs(s[0] - dist) < 0.5 + 1e-3 * dist
                and abs(float(Dv[0] @ nw)) > 0.15):
            res.append(None)
            continue
        res.append((float(x), float(y), float(ideal[0, 0]), float(ideal[0, 1])))
    return res


def camera_truth(cam: CameraRig) -> dict:
    frames = {}
    for f in range(cam.first_frame, cam.last_frame + 1):
        t = f + cam.frame_offset
        p = cam.pose(t)
        frames[str(f)] = {"shot_frame": t, "t": p.C.round(6).tolist(),
                          "r_deg": zxy_from_matrix(p.R).round(6).tolist(),
                          "R_cam2world": p.R.round(9).tolist(), "focal_mm": round(cam.focal(t), 6),
                          "fx_px": round(cam.fx(t), 6)}
    R = 0.5 * math.hypot(cam.width, cam.height)
    fx0 = cam.fx(cam.first_frame + cam.frame_offset)
    return {
        "name": cam.name, "width": cam.width, "height": cam.height, "pixel_aspect": 1.0,
        "filmback_mm": list(cam.filmback_mm), "rotation_order": "ZXY", "frame_offset": cam.frame_offset,
        "first_frame": cam.first_frame, "last_frame": cam.last_frame, "fps": 24.0,
        "lens": {"model": "qa_radial_halfdiag" if cam.lens.active else "none", "k1": cam.lens.k1,
                 "k2": cam.lens.k2, "norm_radius_px": R,
                 "focal_normalised_equivalent_at_first_frame": {"k1": cam.lens.k1 * (fx0 / R) ** 2,
                                                                "k2": cam.lens.k2 * (fx0 / R) ** 4}},
        "rolling_shutter": {"enabled": cam.readout > 0, "readout_frames": cam.readout,
                            "row_time": "frame + readout * (y / height - 0.5)"},
        "motion_blur": {"shutter_frames": cam.shutter, "truth_time": "frame (shutter centre)"},
        "frames": frames,
    }


# ================================================================ shot runner


@dataclass
class Shot:
    name: str
    description: str
    scene: Scene
    cameras: list[CameraRig]


_JOB: dict = {}


def _init_job(shot_fn_name, kwargs):
    from tools.synth import shots as S

    _JOB["shot"] = getattr(S, shot_fn_name)(**kwargs)


def _render_job(args):
    ci, frame, ss, paths = args
    shot = _JOB["shot"]
    cam = shot.cameras[ci]
    img = render_frame(shot.scene, cam, frame, ss)
    write_exr(Path(paths[0]), img)
    write_jpg(Path(paths[1]), img)
    return frame


def generate(shot_fn_name: str, out_root: Path, ss: int = 2, workers: int = 0, frames: int | None = None,
             scale: float = 1.0, log=print, render: bool = True) -> Path:
    """Render a shot (all its cameras) and write images + truth.json. Returns the shot folder."""
    from tools.synth import shots as S

    kwargs = {"scale": scale, "frames": frames}
    shot: Shot = getattr(S, shot_fn_name)(**kwargs)
    folder = Path(out_root) / shot.name
    folder.mkdir(parents=True, exist_ok=True)
    feats = features(shot.scene)
    truth = {"generator": GENERATOR, "shot": shot.name, "description": shot.description, "units": "cm",
             "conventions": __doc__.split("Conventions", 1)[1].strip(), "cameras": {}, "points": [],
             "objects": {}}
    jobs = []
    for ci, cam in enumerate(shot.cameras):
        cdir = folder / cam.name
        (cdir / "exr").mkdir(parents=True, exist_ok=True)
        (cdir / "jpg").mkdir(parents=True, exist_ok=True)
        ct = camera_truth(cam)
        ct["files"] = {"exr": str(Path(cam.name) / "exr" / f"{shot.name}_{cam.name}.####.exr"),
                       "jpg": str(Path(cam.name) / "jpg" / f"{shot.name}_{cam.name}.####.jpg"),
                       "exr_colorspace": "scene-linear Rec.709", "jpg_colorspace": "sRGB"}
        tracks: dict[str, dict] = {}
        for fr in range(cam.first_frame, cam.last_frame + 1):
            for feat, r in zip(feats, track_truth(shot.scene, cam, feats, fr)):
                if r is None:
                    continue
                tr = tracks.setdefault(feat["id"], {"frames": [], "xy": [], "xy_ideal": []})
                tr["frames"].append(fr)
                tr["xy"].append([round(r[0], 5), round(r[1], 5)])
                tr["xy_ideal"].append([round(r[2], 5), round(r[3], 5)])
            p = (folder / ct["files"]["exr"]).as_posix().replace("####", f"{fr:04d}")
            q = (folder / ct["files"]["jpg"]).as_posix().replace("####", f"{fr:04d}")
            jobs.append((ci, fr, ss, (p, q)))
        ct["tracks"] = tracks
        truth["cameras"][cam.name] = ct
    seen = set().union(*[set(c["tracks"]) for c in truth["cameras"].values()]) if truth["cameras"] else set()
    t_first = min(c.first_frame + c.frame_offset for c in shot.cameras)
    for f in feats:
        if f["id"] in seen:
            # static objects: world position; moving objects: position in the object's own space
            pos = f["local"] if f["moving"] else _world(shot.scene, f, t_first).tolist()
            truth["points"].append({"id": f["id"], "object": f["object"], "moving": f["moving"],
                                    "pos": [round(v, 6) for v in pos],
                                    "space": "object" if f["moving"] else "world"})
    first = min(c.first_frame + c.frame_offset for c in shot.cameras)
    last = max(c.last_frame + c.frame_offset for c in shot.cameras)
    for obj in shot.scene.objects:
        if obj.moving:
            truth["objects"][obj.name] = {"rotation_order": "ZXY", "frames": {
                str(f): {"t": obj.pose(f).C.round(6).tolist(), "r_deg": zxy_from_matrix(obj.pose(f).R).round(6).tolist(),
                         "R_obj2world": obj.pose(f).R.round(9).tolist()} for f in range(first, last + 1)}}
    (folder / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    if not render:
        return folder
    n = workers or max(1, (os.cpu_count() or 2) - 2)
    log(f"{shot.name}: {len(jobs)} frames, {len(truth['points'])} truth points, {n} workers")
    if n <= 1:
        _init_job(shot_fn_name, kwargs)
        for j in jobs:
            _render_job(j)
    else:
        with ProcessPoolExecutor(n, initializer=_init_job, initargs=(shot_fn_name, kwargs)) as ex:
            for _ in ex.map(_render_job, jobs, chunksize=1):
                pass
    return folder
