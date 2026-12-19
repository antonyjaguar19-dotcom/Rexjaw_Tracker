"""Evaluate a project into per-frame values every exporter and renderer shares.

Nothing here writes files.  `Snapshot` samples the chosen cameras, point
groups and meshes over a frame range, in the target units, so each writer only
formats numbers.  All the maths comes from the solver and 3D teams:
camera-to-world and the pivot hierarchy from `rexjaw.core.solve.transforms`,
the projecting camera, plate size and mesh placement from
`rexjaw.core.geometry.xform`.  `project_world` is the reference projection the
export tests compare re-read files against.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from rexjaw.core.export.transforms import compose, unit_factor
from rexjaw.core.geometry import xform as X
from rexjaw.core.scene import Camera, Lens, Mesh, Point, PointGroup, Project

CAM_CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz")
MESH_ORDER = "ZXY"   # Mesh.rotate order (rexjaw.core.geometry.xform)


def camera_lens(project: Project, cam: Camera) -> Lens | None:
    return X.lens_of(project, cam)


def camera_channels(cam: Camera, frames) -> np.ndarray:
    """(n, 6) tx ty tz rx ry rz at camera frames (0 where a channel has no curve)."""
    f = np.atleast_1d(np.asarray(frames, np.float64))
    out = np.zeros((len(f), 6))
    for i, ch in enumerate(CAM_CHANNELS):
        c = cam.curves.get(ch)
        if c is not None and len(c):
            out[:, i] = c.evaluate(f)
    return out


def camera_focal(cam: Camera, lens: Lens | None, frames) -> np.ndarray:
    return np.array([X.focal_mm(cam, lens, float(f)) for f in np.atleast_1d(frames)], np.float64)


def plate_size(project: Project, cam: Camera, override=None) -> tuple[int, int]:
    if override:
        return int(override[0]), int(override[1])
    return X.plate_size(project, cam)


def project_world(project: Project, cam: Camera, frame: float, pts: np.ndarray,
                  width: int | None = None, height: int | None = None, distort: bool = True) -> np.ndarray:
    """Reference projection of world points (scene units) at a camera frame.

    distort=False gives the ideal pinhole image, which is what exported
    (undistorted) cameras see; True gives plate pixels.
    """
    view = X.camera_view(project, cam, frame, width, height)
    return (view.project(pts) if distort else view.project_ideal(pts))[0]


def pinhole(cam_to_world: np.ndarray, fx: float, fy: float, cx: float, cy: float, pts) -> np.ndarray:
    """Project world points through a camera looking down -Z (NaN behind it)."""
    return X.CameraView(np.asarray(cam_to_world, float), fx, fy, cx, cy, 0, 0).project_ideal(pts)[0]


def footage_pattern(cam: Camera, style: str = "hash") -> str:
    """The camera's footage path with the frame token in a host's style.

    style: "hash" (####), "printf" (%04d), "first" (the first frame's file name).
    """
    p = cam.footage
    if not p:
        return ""
    try:
        from rexjaw.core.footage import detect

        seq = detect(p)
    except Exception:
        return p
    if seq.is_still:
        return seq.still
    if style == "first":
        return seq.path(seq.first) if seq.frames else p
    tok = (f"%0{seq.padding}d" if seq.padding else "%d") if style == "printf" else "#" * max(seq.padding, 1)
    return f"{seq.head}{tok}{seq.tail}"


# --------------------------------------------------------------- snapshot


@dataclass
class CameraExport:
    node: Camera
    lens: Lens | None
    name: str
    frames: np.ndarray        # camera (plate) frames sampled
    out_frames: np.ndarray    # frames written to the target (shot frame + shift)
    channels: np.ndarray      # (n, 6) tx ty tz (target units) rx ry rz (deg)
    matrices: np.ndarray      # (n, 4, 4) camera-to-world, target units
    focal: np.ndarray         # (n,) mm
    width: int
    height: int
    filmback: tuple[float, float]
    pixel_aspect: float
    rotation_order: str
    fps: float
    plate: str                # plate path as the artist chose it (may contain ####)
    center_mm: tuple[float, float] = (0.0, 0.0)   # lens centre offset (x right, y up)
    plate_px: tuple[int, int] = (0, 0)            # plate size without overscan

    @property
    def lens_filmback(self) -> tuple[float, float]:
        """Filmback (mm) as the lens models use it: the height follows from the
        plate's shape, whatever height the camera has (36 x 24 on a 16:9 plate)."""
        w, h = self.plate_px
        fbw = float(self.node.filmback[0])
        return fbw, fbw * h / (w * self.pixel_aspect) if w and h else float(self.node.filmback[1])

    @property
    def animated_focal(self) -> bool:
        return bool(np.ptp(self.focal) > 0) if len(self.focal) else False

    def intrinsics(self, i: int) -> tuple[float, float, float, float]:
        """(fx, fy, cx, cy), the same rule as rexjaw.core.geometry.xform.camera_view."""
        fbw = self.filmback[0]
        fx = float(self.focal[i]) / fbw * self.width
        fy = fx * self.pixel_aspect
        cx = self.width / 2.0 + self.center_mm[0] * self.width / fbw
        cy = self.height / 2.0 - self.center_mm[1] * self.width * self.pixel_aspect / fbw
        return fx, fy, cx, cy

    def project(self, i: int, pts: np.ndarray) -> np.ndarray:
        return pinhole(self.matrices[i], *self.intrinsics(i), pts)


@dataclass
class PointExport:
    node: Point
    name: str
    local: np.ndarray         # (3,) in the group's rest space, target units
    color: str
    solved: bool


@dataclass
class GroupExport:
    node: PointGroup
    name: str
    kind: str
    points: list[PointExport]
    matrices: np.ndarray      # (n, 4, 4) rest-to-world per frame, target units
    animated: bool

    def world(self, i: int) -> np.ndarray:
        if not self.points:
            return np.zeros((0, 3))
        loc = np.array([p.local for p in self.points])
        m = self.matrices[i]
        return loc @ m[:3, :3].T + m[:3, 3]


@dataclass
class MeshExport:
    node: Mesh
    name: str
    source: str               # absolute file path, or "" for primitives / point meshes
    primitive: str            # "cube", "plane", ... or ""
    matrix: np.ndarray        # (4, 4) local-to-world at the first frame, target units
    group: str                # name of the group it is attached to, or ""
    translate: np.ndarray     # local, target units
    rotate: np.ndarray        # deg, ZXY (Mesh.rotate)
    scale: np.ndarray
    data: object = None       # rexjaw.core.geometry.mesh.MeshData in target units, or None


@dataclass
class Snapshot:
    project: Project
    options: object
    units: str
    factor: float             # scene length * factor = target length
    frames: np.ndarray        # shot frames sampled
    out_frames: np.ndarray
    fps: float
    cameras: list[CameraExport] = field(default_factory=list)
    groups: list[GroupExport] = field(default_factory=list)
    meshes: list[MeshExport] = field(default_factory=list)

    @property
    def primary(self) -> CameraExport:
        if not self.cameras:
            raise ValueError("nothing to export: the project has no camera")
        return self.cameras[0]


def pick_cameras(project: Project, ids) -> list[Camera]:
    cams = [c for c in project.cameras if not ids or c.id in ids or c.name in ids]
    if ids and not cams:
        raise ValueError(f"no camera matches {list(ids)}")
    return cams


def shot_to_camera(cam: Camera, shot) -> np.ndarray:
    """Camera frames of shot frames (shot = camera * sync_rate + frame_offset)."""
    return (np.asarray(shot, np.float64) - cam.frame_offset) / (cam.sync_rate or 1.0)


def build_snapshot(project: Project, options) -> Snapshot:
    """Sample the project for export. `options` is an ExportOptions."""
    cams = pick_cameras(project, options.camera_ids)
    if not cams:
        raise ValueError("nothing to export: the project has no camera")
    p0 = cams[0]
    rate = p0.sync_rate or 1.0
    first = options.first if options.first is not None else int(round(p0.first_frame * rate + p0.frame_offset))
    last = options.last if options.last is not None else int(round(p0.last_frame * rate + p0.frame_offset))
    if last < first:
        raise ValueError(f"frame range {first}-{last} is empty")
    shot = np.arange(int(first), int(last) + 1)
    out = shot + int(options.frame_shift)
    factor = unit_factor(project.units, options.units or project.units) * float(options.scale)
    snap = Snapshot(project, options, options.units or project.units, factor, shot, out, p0.fps)

    for cam in cams:
        lens = camera_lens(project, cam)
        cf = shot_to_camera(cam, shot)
        ch = camera_channels(cam, cf)
        ch[:, :3] *= factor
        w, h = plate_size(project, cam, options.resolution)
        ox, oy = options.overscan
        snap.cameras.append(CameraExport(
            node=cam, lens=lens, name=cam.name or "camera", frames=cf, out_frames=out,
            channels=ch, matrices=compose(ch[:, :3], ch[:, 3:], cam.rotation_order),
            focal=camera_focal(cam, lens, cf),
            width=int(round(w * ox)), height=int(round(h * oy)),
            filmback=(cam.filmback[0] * ox, cam.filmback[1] * oy),
            pixel_aspect=float(cam.pixel_aspect or 1.0), rotation_order=cam.rotation_order,
            fps=float(cam.fps), plate=options.plate_path or cam.footage,
            center_mm=tuple(lens.center_offset) if lens is not None else (0.0, 0.0),
            plate_px=(int(w), int(h))))

    sc = np.diag([factor, factor, factor, 1.0])
    inv = np.diag([1.0 / factor] * 3 + [1.0])
    if options.include_points:
        for g in project.groups:
            if g.kind != "camera" and not options.include_groups:
                continue
            pts = [PointExport(p, p.name or p.id, np.asarray(p.pos, float) * factor, p.color, p.solved)
                   for p in g.points if p.solved or not options.solved_only]
            m = np.array([sc @ X.group_to_world(project, g, float(f)) @ inv for f in shot])
            anim = (g.kind != "camera" and len(m) > 1
                    and bool(np.ptp(m.reshape(len(m), -1), axis=0).max() > 0))
            snap.groups.append(GroupExport(g, g.name or g.id, g.kind, pts, m, anim))

    if options.include_meshes:
        for mesh in project.meshes:
            snap.meshes.append(_mesh_export(project, mesh, factor, shot))
    return snap


def _mesh_export(project: Project, mesh: Mesh, factor: float, shot: np.ndarray) -> MeshExport:
    from rexjaw.core.geometry.loader import try_mesh_data
    from rexjaw.core.geometry.mesh import MeshData

    sc = np.diag([factor, factor, factor, 1.0])
    inv = np.diag([1.0 / factor] * 3 + [1.0])
    m = sc @ X.mesh_to_world(project, mesh, float(shot[0])) @ inv
    g = project.try_find(mesh.group_id) if mesh.group_id else None
    gname = g.name if isinstance(g, PointGroup) else ""
    src = mesh.source or ""
    prim = src.split(":", 1)[1] if src.startswith("primitive:") else ""
    path = "" if (prim or src.startswith("points:") or not src) else os.path.abspath(src)
    data = try_mesh_data(project, mesh, float(shot[0]))
    if data is not None:
        data = MeshData(data.vertices * factor, data.tris, data.edges, data.name)
    return MeshExport(mesh, mesh.name or mesh.id, path, prim, m, gname,
                      np.asarray(mesh.translate, float) * factor, np.asarray(mesh.rotate, float),
                      np.asarray(mesh.scale, float), data)
