"""What a 3D pane draws, as plain arrays (no GL), so it is testable offscreen.

``build_scene(ctx, view_cam)`` returns a DrawList: line batches (segment
pairs + RGBA), a point batch, and mesh items with world-space triangles.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rexjaw.core.geometry import xform

SELECT = (1.0, 0.64, 0.24, 1.0)
CAM_COL = (0.55, 0.78, 1.0, 1.0)
GROUP_COL = (0.85, 0.55, 1.0, 1.0)


@dataclass
class Lines:
    seg: np.ndarray            # (2N, 3) segment end points
    rgba: tuple | np.ndarray   # one colour, or (2N, 4)
    width: float = 1.0
    overlay: bool = False      # drawn on top (no depth test)


@dataclass
class MeshItem:
    mesh_id: str
    verts: np.ndarray          # (N, 3) world
    tris: np.ndarray
    edges: np.ndarray
    rgba: tuple
    display: str
    selected: bool = False


@dataclass
class DrawList:
    lines: list[Lines] = field(default_factory=list)
    pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    pt_rgba: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    pt_ids: list[str] = field(default_factory=list)
    meshes: list[MeshItem] = field(default_factory=list)
    labels: list[tuple[np.ndarray, str, tuple]] = field(default_factory=list)  # world pos, text, rgba


def error_color(err) -> np.ndarray:
    """Green at <= 0.5 px, yellow at 1 px, red at >= 2 px."""
    e = np.asarray(err, np.float64)
    t = np.clip((e - 0.5) / 1.5, 0, 1)
    r = np.clip(2 * t, 0, 1)
    g = np.clip(2 - 2 * t, 0, 1)
    return np.stack([r * 0.95 + 0.05, g * 0.85 + 0.1, np.full_like(t, 0.2), np.ones_like(t)], -1)


def hex_rgba(c: str, a: float = 1.0) -> tuple:
    c = (c or "#cccccc").lstrip("#")
    try:
        return int(c[0:2], 16) / 255, int(c[2:4], 16) / 255, int(c[4:6], 16) / 255, a
    except (ValueError, IndexError):
        return 0.8, 0.8, 0.8, a


def grid_spacing(extent: float) -> float:
    """A 1-2-5 grid step that gives about 10-20 lines across `extent`."""
    raw = max(extent, 1e-6) / 10
    p = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 5, 10):
        if m * p >= raw:
            return float(m * p)
    return float(10 * p)


def grid_lines(step: float, n: int = 10, plane: str = "xz") -> tuple[np.ndarray, np.ndarray]:
    """Minor lines and the two main axes lines of a grid centred on the origin."""
    r = step * n
    k = np.arange(-n, n + 1) * step
    seg = []
    for v in k:
        if abs(v) < 1e-12:
            continue
        if plane == "xz":
            seg += [(v, 0, -r), (v, 0, r), (-r, 0, v), (r, 0, v)]
        elif plane == "xy":
            seg += [(v, -r, 0), (v, r, 0), (-r, v, 0), (r, v, 0)]
        else:  # yz
            seg += [(0, v, -r), (0, v, r), (0, -r, v), (0, r, v)]
    return np.array(seg, np.float64).reshape(-1, 3), np.array([[-r, 0, 0], [r, 0, 0]], np.float64)


def frustum_lines(view: xform.CameraView, depth: float) -> np.ndarray:
    """Cone of a camera: apex to the four plate corners at `depth`, plus the frame."""
    w, h = view.width, view.height
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    o, d = view.ray(corners, distorted=False)
    fwd = -view.cam2world[:3, 2]
    far = o + d * (depth / np.maximum(1e-9, d @ fwd))[:, None]
    seg = []
    for i in range(4):
        seg += [o[i], far[i], far[i], far[(i + 1) % 4]]
    # an "up" tick above the top edge
    top = (far[0] + far[1]) / 2
    up = view.cam2world[:3, 1] * np.linalg.norm(far[0] - far[3]) * 0.15
    seg += [far[0] + (far[1] - far[0]) * 0.4, top + up, top + up, far[0] + (far[1] - far[0]) * 0.6]
    return np.array(seg)


def trail_range(ctx, cam) -> tuple[int, int]:
    first, last = cam.first_frame, cam.last_frame
    span = int(ctx.settings.trail_span)
    if span > 0:
        f = ctx.frame
        first, last = max(first, f - span), min(last, f + span)
    return int(first), int(max(first, last))


def path_lines(pos: np.ndarray, frames: np.ndarray, current: int, tick: float):
    """Polyline segments of a path plus per-frame tick crosses (bigger every 10 frames)."""
    seg = np.repeat(pos, 2, axis=0)[1:-1] if len(pos) > 1 else np.zeros((0, 3))
    ticks = []
    for p, f in zip(pos, frames):
        s = tick * (2.5 if f % 10 == 0 else 1.0)
        ticks += [p - (s, 0, 0), p + (s, 0, 0), p - (0, s, 0), p + (0, s, 0)]
    cur = []
    k = np.where(frames == current)[0]
    if len(k):
        p, s = pos[k[0]], tick * 4
        cur = [p - (s, 0, 0), p + (s, 0, 0), p - (0, s, 0), p + (0, s, 0), p - (0, 0, s), p + (0, 0, s)]
    return seg, np.array(ticks).reshape(-1, 3), np.array(cur).reshape(-1, 3)


def scene_extent(ctx) -> float:
    _pts, xyz = xform.solved_points_world(ctx.project, ctx.frame)
    if len(xyz) < 2:
        return 1000.0
    lo, hi = np.percentile(xyz, 5, 0), np.percentile(xyz, 95, 0)
    return float(max(np.linalg.norm(hi - lo), 1.0))


def build_scene(ctx, vcam=None) -> DrawList:
    s = ctx.settings
    proj = ctx.project
    frame = ctx.frame
    dl = DrawList()
    ext = scene_extent(ctx)
    pv = ctx.world_preview

    if s.show_grid:
        if vcam is not None and vcam.kind in ("front",):
            plane = "xy"
        elif vcam is not None and vcam.kind == "side":
            plane = "yz"
        else:
            plane = "xz"
        step = grid_spacing(ext if vcam is None or vcam.kind not in ("top", "front", "side")
                            else vcam.ortho_half * 2)
        minor, _ = grid_lines(step, 10, plane)
        dl.lines.append(Lines(minor, (0.32, 0.34, 0.37, 1.0)))
    if s.show_axes:
        L = grid_spacing(ext) * 2
        o = np.zeros(3)
        dl.lines.append(Lines(np.array([o, (L, 0, 0)]), (0.9, 0.3, 0.3, 1.0), 2.0))
        dl.lines.append(Lines(np.array([o, (0, L, 0)]), (0.4, 0.85, 0.35, 1.0), 2.0))
        dl.lines.append(Lines(np.array([o, (0, 0, L)]), (0.35, 0.55, 1.0, 1.0), 2.0))

    sel_pts = set(ctx.selected_point_ids())
    if s.show_points:
        pts, xyz = xform.solved_points_world(proj, frame)
        if len(pts):
            col = error_color([p.error_px for p in pts])
            for i, p in enumerate(pts):
                if p.id in sel_pts:
                    col[i] = SELECT
                elif p.passive:
                    col[i, 3] = 0.45
            dl.pts, dl.pt_rgba, dl.pt_ids = pv(xyz), col, [p.id for p in pts]
            if s.show_names:
                for p, x in zip(pts, dl.pts):
                    dl.labels.append((x, p.name, (0.8, 0.82, 0.85, 1.0)))

    tick = ext * 0.004
    active = ctx.camera()
    for cam in proj.cameras:
        if not xform.has_motion(cam):
            continue
        is_active = active is not None and cam.id == active.id
        col = CAM_COL if is_active else (0.45, 0.55, 0.65, 1.0)
        if s.show_frustums and (vcam is None or vcam.kind != "camera" or not is_active):
            view = ctx.camera_view(cam, frame)
            dl.lines.append(Lines(pv(frustum_lines(view, ext * 0.08)), col, 1.5 if is_active else 1.0))
            dl.labels.append((pv(view.center)[0], cam.name, col))
        if s.show_trails:
            a, b = trail_range(ctx, cam)
            frames = np.arange(a, b + 1)
            C = np.array([xform.camera_to_world(cam, f)[:3, 3] for f in frames])
            seg, ticks, cur = path_lines(pv(C), frames, frame, tick)
            dl.lines.append(Lines(seg, col[:3] + (0.8,)))
            dl.lines.append(Lines(ticks, col[:3] + (0.55,)))
            if len(cur):
                dl.lines.append(Lines(cur, (1, 1, 1, 0.9), 1.5))
    if s.show_trails and active is not None:
        for g in proj.groups:
            if g.kind != "object" or not xform.has_motion(g):
                continue
            a, b = trail_range(ctx, active)
            frames = np.arange(a, b + 1)
            P = np.array([xform.pivot_world(proj, g, f)[:3, 3] for f in frames])
            seg, ticks, cur = path_lines(pv(P), frames, frame, tick)
            dl.lines.append(Lines(seg, GROUP_COL[:3] + (0.8,)))
            dl.lines.append(Lines(ticks, GROUP_COL[:3] + (0.55,)))
            if len(cur):
                dl.lines.append(Lines(cur, (1, 1, 1, 0.9), 1.5))
            M = xform.pivot_world(proj, g, frame)
            dl.labels.append((pv(M[:3, 3])[0], g.name, GROUP_COL))

    if s.show_meshes:
        for m in proj.meshes:
            if m.display == "hidden":
                continue
            md = ctx.mesh_data(m)
            if not len(md.vertices):
                continue
            W = ctx.mesh_world(m)
            v = xform.apply(W, md.vertices)
            dl.meshes.append(MeshItem(m.id, v, md.tris, md.edges, hex_rgba(m.color),
                                      m.display, m.id in ctx.mesh_selection))
    return dl
