"""Scene transforms for the 3D views, lineup and orientation tools. No Qt.

Built on the solver's ``rexjaw.core.solve.transforms`` (the single source of
truth for Euler orders, camera-to-world and the pivot hierarchy) so what the
3D views draw is exactly what the solver solved. This module only adds what
graphics needs on top: a projecting camera (``CameraView``), mesh placement
and a few small matrix helpers.

Projection (docs/CONVENTIONS.md and HANDOFF_solve.md):
``x_cam = R^T (X - C)``, looking down -Z, ``u = cx + fx x/(-z)``,
``v = cy - fy y/(-z)``, ``fx = focal * W / filmback_w``, ``fy = fx * pixel_aspect``,
``cx = W/2 + centre_x_mm * W / filmback_w``,
``cy = H/2 - centre_y_mm * W * pixel_aspect / filmback_w``; distortion through
``rexjaw.core.lens.distort`` / ``undistort``.

Meshes have no rotation-order attribute: their ``rotate`` uses ZXY like every
other node default. A mesh attached to a group (``group_id``) lives in that
group's rest space, so it moves with the group.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from rexjaw.core.solve import transforms as T

CAM_CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz")
DEFAULT_PLATE = (1920, 1080)

euler_to_matrix = T.euler_to_matrix          # (angles_deg (...,3), order) -> (...,3,3)
matrix_to_euler = T.matrix_to_euler          # (R, order, near=None) -> (3,) degrees
camera_to_world = T.camera_to_world


def trs(translate=(0, 0, 0), rotate=(0, 0, 0), scale=(1, 1, 1), order: str = "ZXY") -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = T.euler_to_matrix(rotate, order) @ np.diag(np.asarray(scale, np.float64))
    m[:3, 3] = translate
    return m


def rigid(r: np.ndarray, t) -> np.ndarray:
    return T.compose(r, t)


def apply(m: np.ndarray, pts) -> np.ndarray:
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    return p @ m[:3, :3].T + m[:3, 3]


def has_motion(node) -> bool:
    return any(len(node.curves.get(ch, ())) for ch in CAM_CHANNELS)


def frames_of(nodes: Iterable, chans: Iterable[str] = CAM_CHANNELS) -> np.ndarray:
    """Sorted union of the key frames of the given channels on the given nodes."""
    fr: set[int] = set()
    for n in nodes:
        for ch in chans:
            c = n.curves.get(ch)
            if c is not None:
                fr.update(int(f) for f in c.frames)
    return np.array(sorted(fr), np.int64)


# ------------------------------------------------------------------------- camera


def lens_of(project, camera):
    if camera is None or not camera.lens_id:
        return None
    n = project.try_find(camera.lens_id)
    return n if n is not None and n.KIND == "lens" else None


def focal_mm(camera, lens, frame: float) -> float:
    c = camera.curves.get("focal")
    if c is not None and len(c):
        return float(c.evaluate(frame))
    if lens is not None:
        return float(lens.value("focal_mm", frame))
    return 35.0


def plate_size(project, camera) -> tuple[int, int]:
    """Plate size the solver uses for this camera (camera width/height, footage...)."""
    if camera is None:
        return DEFAULT_PLATE
    try:
        from rexjaw.core.solve.build import plate_size as _ps

        (w, h), _known = _ps(project, camera)
        return int(w), int(h)
    except Exception:
        w, h = getattr(camera, "width", 0), getattr(camera, "height", 0)
        return (int(w), int(h)) if w and h else DEFAULT_PLATE


@dataclass
class CameraView:
    """A camera at one frame: pose, pinhole intrinsics and lens, for projecting."""

    cam2world: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    camera: object = None
    lens: object = None
    frame: float = 0.0

    @property
    def world2cam(self) -> np.ndarray:
        return T.invert(self.cam2world)

    @property
    def center(self) -> np.ndarray:
        return self.cam2world[:3, 3].copy()

    @property
    def distorting(self) -> bool:
        return self.lens is not None and getattr(self.lens, "model", "none") not in ("", "none")

    def project_ideal(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """Undistorted plate pixels and a mask of points in front of the camera."""
        pc = apply(self.world2cam, pts)
        depth = -pc[:, 2]
        front = depth > 1e-9
        d = np.where(front, depth, 1.0)
        uv = np.stack([self.cx + self.fx * pc[:, 0] / d, self.cy - self.fy * pc[:, 1] / d], 1)
        uv[~front] = np.nan
        return uv, front

    @property
    def mirrored(self) -> bool:
        """Camera: Synchronization > Mirror Points - the plate is a mirror image
        (beam splitter rigs): plate x runs the other way."""
        return bool(getattr(self.camera, "mirror_points", False))

    def distort(self, uv: np.ndarray) -> np.ndarray:
        out = np.array(uv, np.float64).reshape(-1, 2)
        if self.distorting:
            from rexjaw.core import lens as lensmod

            ok = np.all(np.isfinite(out), 1)
            if ok.any():
                out[ok] = lensmod.distort(self.camera, self.lens, self.frame, out[ok], self.width, self.height)
        if self.mirrored:
            out[:, 0] = self.width - out[:, 0]
        return out

    def undistort(self, xy: np.ndarray) -> np.ndarray:
        xy = np.array(xy, np.float64).reshape(-1, 2)
        if self.mirrored:
            xy[:, 0] = self.width - xy[:, 0]
        if not self.distorting:
            return xy
        from rexjaw.core import lens as lensmod

        return np.asarray(lensmod.undistort(self.camera, self.lens, self.frame, xy, self.width, self.height))

    def project(self, pts) -> tuple[np.ndarray, np.ndarray]:
        """Distorted plate pixels (where the plate shows the point) and the in-front mask."""
        uv, front = self.project_ideal(pts)
        return self.distort(uv), front

    def ray(self, xy, distorted: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """World ray origins and unit directions through plate pixels."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        if distorted:
            xy = self.undistort(xy)
        d = np.stack([(xy[:, 0] - self.cx) / self.fx, -(xy[:, 1] - self.cy) / self.fy,
                      -np.ones(len(xy))], 1)
        d = d @ self.cam2world[:3, :3].T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.broadcast_to(self.center, d.shape).copy(), d

    def gl_projection(self, near: float, far: float) -> np.ndarray:
        """OpenGL projection matching this pinhole over the full plate (ideal pixels):
        NDC x = 2u/W - 1, NDC y = 1 - 2v/H."""
        w, h = self.width, self.height
        m = np.zeros((4, 4))
        m[0, 0] = 2 * self.fx / w
        m[0, 2] = 1 - 2 * self.cx / w
        m[1, 1] = 2 * self.fy / h
        m[1, 2] = 2 * self.cy / h - 1
        m[2, 2] = -(far + near) / (far - near)
        m[2, 3] = -2 * far * near / (far - near)
        m[3, 2] = -1
        return m


def camera_view(project, camera, frame: float, width: int | None = None,
                height: int | None = None) -> CameraView:
    if width is None or height is None:
        width, height = plate_size(project, camera)
    w, h = int(width), int(height)
    lens = lens_of(project, camera)
    fbw = float(camera.filmback[0]) or 36.0
    fx = focal_mm(camera, lens, frame) / fbw * w
    pa = float(camera.pixel_aspect or 1.0)
    fy = fx * pa
    ox, oy = (lens.center_offset if lens is not None else (0.0, 0.0))
    cx = w / 2.0 + ox * w / fbw
    cy = h / 2.0 - oy * w * pa / fbw
    return CameraView(T.camera_to_world(camera, frame), fx, fy, cx, cy, w, h, camera, lens, float(frame))


# ------------------------------------------------------------------------- groups


def group_to_world(project, group, frame: float) -> np.ndarray:
    if group is None:
        return np.eye(4)
    try:
        return T.group_to_world(project, group, frame)
    except ValueError:  # pivot-parent loop: draw at rest
        return np.eye(4)


def pivot_world(project, group, frame: float) -> np.ndarray:
    """World pose of a group's pivot at a frame (for motion trails)."""
    return group_to_world(project, group, frame) @ T.pivot_frame(group)


def _pos(point, frame: float):
    """A point's rest-space position at a frame: mocap points move (pos_x/y/z curves)."""
    c = point.curves
    if c.get("pos_x") is not None and len(c["pos_x"]) and c.get("pos_y") is not None and c.get("pos_z") is not None:
        return tuple(float(c[k].evaluate(float(frame))) for k in ("pos_x", "pos_y", "pos_z"))
    return point.pos


def point_world(project, point, frame: float, group=None) -> np.ndarray:
    g = group if group is not None else project.group_of(point.id)
    return apply(group_to_world(project, g, frame), _pos(point, frame))[0]


def solved_points_world(project, frame: float, only_solved: bool = True):
    """(points, Nx3 world positions) of every (solved) point at a frame."""
    pts, chunks = [], []
    for g in project.groups:
        sel = [p for p in g.points if p.solved or not only_solved]
        if sel:
            pts.extend(sel)
            chunks.append(apply(group_to_world(project, g, frame), [_pos(p, frame) for p in sel]))
    return pts, (np.concatenate(chunks) if chunks else np.zeros((0, 3)))


def finite_points_world(project, frame: float) -> np.ndarray:
    """World positions (N, 3) of the solved points that show how big the scene
    is: Infinitely Distant points are only a direction, drawn very far away."""
    pts, xyz = solved_points_world(project, frame)
    return xyz[[not getattr(p, "infinite", False) for p in pts]] if pts else xyz


# ------------------------------------------------------------------------- meshes


def mesh_local_matrix(mesh) -> np.ndarray:
    return trs(mesh.translate, mesh.rotate, mesh.scale, "ZXY")


def mesh_to_world(project, mesh, frame: float) -> np.ndarray:
    m = mesh_local_matrix(mesh)
    if mesh.group_id:
        g = project.try_find(mesh.group_id)
        if g is not None and g.KIND == "group":
            m = group_to_world(project, g, frame) @ m
    if getattr(mesh, "snap_to_point", False) and getattr(mesh, "snap_point_id", ""):
        # Snap To Point: the model's origin sits on the point's solved position
        p = project.try_find(mesh.snap_point_id)
        if p is not None and p.KIND == "point" and p.solved:
            m = m.copy()
            m[:3, 3] = point_world(project, p, frame)
    return m


def row_time(camera, y: float, height: float) -> float:
    """How much later (frames) than the frame's middle the row at plate height ``y`` was
    exposed; 0 without rolling shutter."""
    rs = float(getattr(camera, "rs_readout", 0.0)) if getattr(camera, "rolling_shutter", False) else 0.0
    return rs * (float(y) / float(height) - 0.5) if rs > 0 and height else 0.0


def frame_motion(camera, frame: float):
    """(pose, speed, acceleration) of the camera in the middle of ``frame``: 4x4 camera to
    world, then 6 numbers each: centre (units per frame) and turn (radians per frame, camera
    axes), from the path through the frame and its neighbours, as the solver sees it."""
    f = float(frame)
    M = T.camera_to_world(camera, f)
    steps = []
    for a, b in ((f - 1.0, f), (f, f + 1.0)):
        if a < float(camera.first_frame) or b > float(camera.last_frame):
            continue
        A, B = (M if a == f else T.camera_to_world(camera, a)), (M if b == f else T.camera_to_world(camera, b))
        steps.append(np.r_[B[:3, 3] - A[:3, 3], T.matrix_to_rotvec((A[:3, :3].T @ B[:3, :3])[None])[0]])
    if not steps:
        return M, np.zeros(6), np.zeros(6)
    return M, np.mean(steps, 0), (steps[1] - steps[0] if len(steps) == 2 else np.zeros(6))


def moved(M: np.ndarray, speed: np.ndarray, acc: np.ndarray, dt: np.ndarray):
    """(rotations (n, 3, 3), centres (n, 3)) of a camera ``dt`` (n,) frames after its pose M."""
    dt = np.asarray(dt, float).reshape(-1, 1)
    way = speed * dt + 0.5 * acc * dt * dt
    return M[:3, :3] @ T.rotvec_to_matrix(way[:, 3:]), M[:3, 3] + way[:, :3]


def camera_pose_at(camera, frame: float, dt: float) -> np.ndarray:
    """Camera-to-world ``dt`` frames after ``frame``, moved the way the solver moves a
    rolling-shutter row."""
    M, v, a = frame_motion(camera, frame)
    if dt == 0.0:
        return M
    R, C = moved(M, v, a, np.array([dt]))
    out = M.copy()
    out[:3, :3], out[:3, 3] = R[0], C[0]
    return out


def rolling_shutter_project(project, camera, frame: float, X, width: int | None = None,
                            height: int | None = None, iterations: int = 6):
    """Plate pixels of world points as a rolling-shutter camera sees them: a
    row y is exposed at frame + readout * (y / height - 0.5), so each point is
    projected again at the time of the row it lands on (as the solver models
    it). Returns (pixels, in front). Points of an object group are taken as
    they are at `frame`."""
    X = np.asarray(X, np.float64).reshape(-1, 3)
    view = camera_view(project, camera, frame, width, height)
    px, front = view.project(X)
    rs = float(getattr(camera, "rs_readout", 0.0)) if getattr(camera, "rolling_shutter", False) else 0.0
    if rs <= 0 or not len(X):
        return px, front
    H = float(view.height)
    t = np.full(len(X), float(frame))
    for _ in range(iterations):
        t_new = float(frame) + rs * (np.nan_to_num(px[:, 1], nan=H / 2) / H - 0.5)
        if np.allclose(t_new, t, atol=1e-6):
            break
        t = t_new
        for tt in np.unique(np.round(t, 4)):
            k = np.isclose(np.round(t, 4), tt)
            v = camera_view(project, camera, float(tt), width, height)
            px[k], front[k] = v.project(X[k])
    return px, front
