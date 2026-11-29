"""Synthetic shots with known answers, for the gate tests and benchmarks.

Everything follows docs/CONVENTIONS.md, so a shot built here is exactly what
an artist's tracked project looks like, plus the truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from rexjaw.api import Session
from rexjaw.core.scene import Curve, Track2D
from rexjaw.core.solve.transforms import compose, euler_to_matrix, invert


@dataclass
class SynthCamera:
    name: str
    frames: np.ndarray                       # camera frames
    pose: Callable                           # shot time -> (C (3,), angles deg (3,))
    focal: Callable = lambda s: 35.0         # shot time -> mm
    W: int = 1920
    H: int = 1080
    filmback_w: float = 36.0
    order: str = "ZXY"
    offset: int = 0
    rate: float = 1.0
    rs: float = 0.0                          # readout, frames
    kind: str = "sequence"
    pixel_aspect: float = 1.0


@dataclass
class SynthGroup:
    kind: str                                # camera | object | mocap
    points: np.ndarray | Callable            # (n, 3) rest positions, or mocap: shot -> (n, 3)
    motion: Callable | None = None           # object: shot -> 4x4 rest-to-world
    name: str = ""
    attrs: dict = field(default_factory=dict)


def project_point(cam: SynthCamera, s: float, X):
    C, ang = cam.pose(s)
    R = euler_to_matrix(ang, cam.order)
    xc = (np.asarray(X) - C) @ R
    z = -xc[..., 2]
    fx = cam.focal(s) * cam.W / cam.filmback_w
    fy = fx * cam.pixel_aspect
    u = cam.W / 2 + fx * xc[..., 0] / z
    v = cam.H / 2 - fy * xc[..., 1] / z
    return np.stack([u, v], -1), z


def build(cameras: list[SynthCamera], groups: list[SynthGroup], noise: float = 0.2, seed: int = 0,
          units: str = "cm", min_track: int = 3):
    """Session with lenses, cameras, groups, points and noisy tracks.

    Returns (session, truth) where truth maps camera names to their channel
    arrays and group names to point positions / motion."""
    rng = np.random.default_rng(seed)
    s = Session()
    s.project.units = units
    truth = {"cameras": {}, "points": {}, "groups": {}}
    plate = {}
    cam_nodes = []
    for c in cameras:
        lens = s.add_lens(focal_mm=float(c.focal(0.0)))
        node = s.add_camera(c.name, lens_id=lens.id, first_frame=int(c.frames[0]),
                            last_frame=int(c.frames[-1]), frame_offset=int(c.offset),
                            filmback=(c.filmback_w, c.filmback_w * c.H / (c.W * c.pixel_aspect)),
                            rotation_order=c.order, kind=c.kind, sync_rate=c.rate,
                            pixel_aspect=c.pixel_aspect, rolling_shutter=c.rs > 0)
        plate[node.id] = [c.W, c.H]
        cam_nodes.append((c, node, lens))
        sh = c.frames * c.rate + c.offset
        poses = [c.pose(t) for t in sh]
        truth["cameras"][c.name] = {
            "frames": np.asarray(c.frames), "C": np.array([p[0] for p in poses]),
            "angles": np.array([p[1] for p in poses]), "focal": np.array([c.focal(t) for t in sh]),
            "id": node.id, "lens_id": lens.id}
    s.project.extra["plate_size"] = plate
    for gi, g in enumerate(groups):
        grp = s.add_group(g.kind, name=g.name or f"{g.kind} {gi}", camera_id=cam_nodes[0][1].id, **g.attrs)
        n = len(g.points(0.0)) if callable(g.points) else len(g.points)
        ids = []
        for i in range(n):
            pt = s.add_point(grp.id, name=f"{grp.name} p{i}")
            ids.append(pt.id)
            tracks = {}
            for c, node, lens in cam_nodes:
                fr, xy = [], []
                for f in c.frames:
                    t = float(f)
                    uv = None
                    dt = 0.0
                    for _ in range(6 if c.rs > 0 else 1):
                        sh = (t + dt) * c.rate + c.offset
                        X = _world(g, i, sh)
                        uv, z = project_point(c, sh, X)
                        if c.rs <= 0:
                            break
                        dt = c.rs * (uv[1] / c.H - 0.5)
                    if z <= 0 or not (0 <= uv[0] < c.W and 0 <= uv[1] < c.H):
                        continue
                    fr.append(int(f))
                    xy.append(uv + rng.normal(0, noise, 2))
                if len(fr) >= (1 if c.kind == "reference" else min_track):
                    tracks[node.id] = Track2D(fr, xy, np.ones(len(fr), bool))
            for cid, tr in tracks.items():
                s.set_track(pt.id, cid, tr)
        truth["groups"][grp.name] = {"id": grp.id, "point_ids": ids}
        if not callable(g.points):
            for i, pid in enumerate(ids):
                truth["points"][pid] = np.asarray(g.points[i], np.float64)
    s.undo_stack.clear()
    return s, truth


def _world(g: SynthGroup, i: int, sh: float):
    if g.kind == "mocap":
        return np.asarray(g.points(sh))[i]
    X = np.asarray(g.points[i], np.float64)
    if g.kind == "object" and g.motion is not None:
        M = g.motion(sh)
        return M[:3, :3] @ X + M[:3, 3]
    return X


def box_points(rng, n, lo=(-250, -120, -700), hi=(250, 180, -250)):
    return rng.uniform(lo, hi, size=(n, 3))


def free_move(n_frames=60):
    def pose(s):
        t = (s - 1) / max(1, n_frames - 1)
        C = np.array([-90 + 180 * t, 15 * np.sin(2 * np.pi * t), 40 * t - 20])
        ang = np.array([-4 + 3 * np.sin(1.5 * t), 12 - 24 * t, 2 * np.sin(3 * t)])
        return C, ang
    return pose


def nodal_pan(n_frames=60, centre=(10.0, 150.0, -30.0)):
    def pose(s):
        t = (s - 1) / max(1, n_frames - 1)
        ang = np.array([-6 + 8 * t, 30 - 60 * t, 1.5 * np.sin(4 * t)])
        return np.asarray(centre, np.float64), ang
    return pose


def channels_of(motion_4x4: np.ndarray, order="ZXY"):
    from rexjaw.core.solve.transforms import channels_from_transform
    return channels_from_transform(motion_4x4, order)


__all__ = ["SynthCamera", "SynthGroup", "build", "box_points", "free_move", "nodal_pan",
           "project_point", "compose", "invert", "Curve"]


def door_shot(n_frames=60, noise=0.1, seed=7, open_deg=-70.0, rest_deg=40.0, hinge=(-50.0, 0.0, -400.0),
              order="ZXY", survey=8):
    """Static set plus a door swinging on a vertical hinge. The door panel's rest
    pose is turned ``rest_deg`` about the hinge; it opens by ``open_deg``.
    Returns (session, truth, theta(shot) function)."""
    rng = np.random.default_rng(seed)
    hinge = np.asarray(hinge, np.float64)
    P0 = compose(np.eye(3), hinge)

    def theta(s):
        return open_deg * max(0.0, (s - 1) / (n_frames - 1)) ** 1.2

    def motion(s):
        return P0 @ compose(euler_to_matrix([0.0, theta(s), 0.0], order)) @ invert(P0)

    gx, gy = np.meshgrid(np.linspace(5, 85, 5), np.linspace(-90, 90, 7))
    door = np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size)]
    door = np.r_[door, [[75, 0, 6], [75, 8, 6], [80, -4, 8]]]
    door = door @ euler_to_matrix([0, rest_deg, 0]).T + hinge
    static = box_points(rng, 80)
    cam = SynthCamera("Cam", np.arange(1, n_frames + 1), free_move(n_frames), focal=lambda s: 35.0)
    s, truth = build([cam], [SynthGroup("camera", static, name="Set"),
                             SynthGroup("object", door, motion, name="Door", attrs={"rotation_order": order})],
                     noise=noise, seed=seed)
    grp = next(g for g in s.project.groups if g.kind == "camera")
    for pt in grp.points[:survey]:
        s.set_attr(pt.id, "survey", "exact")
        s.set_attr(pt.id, "survey_pos", tuple(truth["points"][pt.id]))
    s.undo_stack.clear()
    truth["hinge"] = hinge
    return s, truth, theta
