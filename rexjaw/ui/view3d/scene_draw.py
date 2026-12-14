"""What a 3D pane draws, as plain arrays (no GL), so it is testable offscreen.

``build_scene(ctx, view_cam)`` returns a DrawList: line batches (segment
pairs + RGBA), a point batch, and mesh items with world-space triangles.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging

import numpy as np

from rexjaw.core.geometry import xform
from rexjaw.core.scene import LINEUP_COLOR
from rexjaw.core.solve import transforms as T

SELECT = (1.0, 0.64, 0.24, 1.0)
CAM_COL = (0.55, 0.78, 1.0, 1.0)
GROUP_COL = (0.85, 0.55, 1.0, 1.0)


POINT_3D_RGB = {
    "red": "#ff3333", "green": "#33ff33", "blue": "#3399ff", "yellow": "#ffcc33",
    "black": "#000000", "white": "#ffffff", "gray": "#888888", "purple": "#cc33ff",
    "cyan": "#33ffff", "light_red": "#ff8080", "light_green": "#80ff80", "light_blue": "#80bfff",
}

_log = logging.getLogger("rexjaw.view3d")


def mesh_uses_gl(m) -> bool:
    """True when a mesh has surface shading, transparency, vertex colours, or texture mapping."""
    return (getattr(m, "display", "wireframe") in ("shaded", "transparent")
            or bool(getattr(m, "vertex_colors", False))
            or getattr(m, "texture_mapping", "none") != "none"
            or float(getattr(m, "alpha", 1.0)) < 0.999)


def effective_alpha(display: str, mat_alpha: float = 1.0, overlay_mode: str | None = None) -> float:
    """Effective surface opacity without double-multiplying transparent display mode with mat_alpha."""
    a = float(np.clip(mat_alpha, 0.0, 1.0))
    if display == "transparent" and a >= 0.999:
        a = 0.35
    if overlay_mode == "transparent":
        a = min(a, 0.4) if a < 0.999 else 0.4
    return a


def uv_texcoords(uv: np.ndarray | None) -> np.ndarray | None:
    """Convert per-vertex OBJ UVs (V up) into 4-column renderer coords (V down, w=1, d=1)."""
    if uv is None or len(uv) == 0:
        return None
    a = np.asarray(uv, np.float64)
    one = np.ones(len(a))
    return np.c_[a[:, 0], 1.0 - a[:, 1], one, one]


def load_uv_texture(cache: dict, path: str, linearize: bool = False) -> np.ndarray | None:
    """Load and cache a mesh UV map image; linearize sRGB images only when a viewer LUT is active."""
    if not path:
        return None
    raw_key = ("_raw", path)
    if raw_key not in cache:
        try:
            from rexjaw.core import image_io

            cache[raw_key] = image_io.read(path).astype(np.float32)
        except (OSError, ValueError):
            _log.warning("UV map %s could not be read", path)
            cache[raw_key] = None
    raw = cache[raw_key]
    if raw is None or not linearize or path.lower().endswith((".exr", ".hdr")):
        return raw
    lin_key = ("_lin", path)
    if lin_key not in cache:
        img = raw.copy()
        img[..., :3] = np.power(np.clip(img[..., :3], 0.0, 1.0), 2.2)
        cache[lin_key] = img
    return cache[lin_key]


def has_alpha_channel(img: np.ndarray | None) -> bool:
    """True if an uploaded image carries non-opaque per-pixel alpha."""
    return img is not None and img.ndim == 3 and img.shape[2] >= 4 and bool(np.min(img[..., 3]) < 0.999)


def material_batches(tris: np.ndarray, base_rgba: tuple, display: str, mat_alpha: float,
                     tex_mode: str, uv_map: str, materials, tri_material: np.ndarray | None,
                     overlay_mode: str | None = None) -> list[tuple[np.ndarray, tuple, float, str, str]]:
    """Split triangles into (tris, rgba, alpha, tex_mode, uv_map) batches, opaque before transparent."""
    if not materials or tri_material is None or len(tri_material) != len(tris) or len(materials) <= 1:
        return [(tris, base_rgba, effective_alpha(display, mat_alpha, overlay_mode), tex_mode, uv_map)]
    tm = np.asarray(tri_material, np.int32)
    _, first_pos = np.unique(tm, return_index=True)
    order = tm[np.sort(first_pos)]
    primary_map = next((mt.map_kd for mt in materials if mt.map_kd), "")
    user_override_map = bool(uv_map) and uv_map != primary_map
    opaque: list[tuple[np.ndarray, tuple, float, str, str]] = []
    trans: list[tuple[np.ndarray, tuple, float, str, str]] = []
    for mi in order:
        sub = tris[tm == mi]
        if not len(sub):
            continue
        if 0 <= int(mi) < len(materials):
            mt = materials[int(mi)]
            r, g, b = mt.kd
            if mt.map_kd and (r, g, b) == (0.0, 0.0, 0.0):
                r, g, b = 1.0, 1.0, 1.0
            b_rgba = (float(r), float(g), float(b), 1.0)
            b_alpha = effective_alpha(display, float(mt.alpha) * float(mat_alpha), overlay_mode)
            b_map = uv_map if user_override_map else mt.map_kd
            b_tex = tex_mode if (tex_mode != "uv" or b_map) else "none"
        else:
            b_rgba = base_rgba
            b_alpha = effective_alpha(display, mat_alpha, overlay_mode)
            b_tex, b_map = tex_mode, uv_map
        item = (sub, b_rgba, b_alpha, b_tex, b_map)
        (opaque if b_alpha >= 0.999 else trans).append(item)
    return opaque + trans


def draw_mesh_batches(r, mvp, mv, verts: np.ndarray, tris: np.ndarray, *,
                      base_rgba: tuple, display: str, mat_alpha: float,
                      tex_mode: str, uv_map: str, uv: np.ndarray | None,
                      vcols: np.ndarray | None, materials, tri_material: np.ndarray | None,
                      uv_cache: dict, proj_view=None, proj_view_fn=None, plate_img_fn=None,
                      overlay_mode: str | None = None, proj_verts: np.ndarray | None = None) -> None:
    """Draw shaded/textured/vertex-colored mesh batches through a Renderer cleanly."""
    from rexjaw.core.geometry import plate_proj

    batches = material_batches(tris, base_rgba, display, mat_alpha, tex_mode, uv_map,
                               materials, tri_material, overlay_mode=overlay_mode)
    tuv_uv = uv_texcoords(uv)
    lin = getattr(r, "lut", None) is not None
    pv_cache = None
    for b_tris, b_rgba, b_alpha, b_tex, b_map in batches:
        draw_mode, tuv, tex_alpha = 0, None, False
        if b_tex == "camera_projection":
            pv = proj_view if proj_view is not None else (proj_view_fn() if proj_view_fn else None)
            img = plate_img_fn() if plate_img_fn is not None else None
            if pv is not None and img is not None and r.plate.upload(img):
                if pv_cache is None:
                    pv_cache = plate_proj.texture_coords(pv, verts if proj_verts is None else proj_verts)
                tuv = pv_cache
                draw_mode = 1
        elif b_tex == "uv" and tuv_uv is not None:
            img = load_uv_texture(uv_cache, b_map, linearize=lin)
            if img is not None and r.plate.upload(img):
                tuv = tuv_uv
                draw_mode = 3
                tex_alpha = has_alpha_channel(img)
        blend = b_alpha < 0.999 or tex_alpha
        r.triangles(mvp, mv, verts, b_tris, b_rgba[:3] + (b_alpha,), tuv, draw_mode,
                    write_depth=not blend, blend=blend, vcol=vcols)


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
    key: tuple = ()            # same key = same world geometry: the GPU keeps it (gl_renderer)
    style: dict = field(default_factory=dict)   # Attribute Editor rendering: alpha, show_*, culling, ...


@dataclass
class DrawList:
    lines: list[Lines] = field(default_factory=list)
    pts: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    pt_rgba: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    pt_ids: list[str] = field(default_factory=list)
    meshes: list[MeshItem] = field(default_factory=list)
    labels: list[tuple[np.ndarray, str, tuple]] = field(default_factory=list)  # world pos, text, rgba
    constraint_segs: list[tuple[str, np.ndarray]] = field(default_factory=list)  # constraint id, (2N, 3)
    cam_segs: list[tuple[str, np.ndarray]] = field(default_factory=list)         # camera id, frustum (2N, 3)
    planes: list[tuple[str, np.ndarray, bool]] = field(default_factory=list)   # image planes: camera id,
    #                                                  (4, 3) corners (plate TL, TR, BR, BL), current camera


def image_plane(view, depth: float) -> np.ndarray:
    """World corners of the plate (top-left, top-right, bottom-right, bottom-left)
    at `depth` in front of the camera."""
    uv = np.array([(0, 0), (view.width, 0), (view.width, view.height), (0, view.height)], np.float64)
    pc = np.stack([(uv[:, 0] - view.cx) / view.fx * depth, -(uv[:, 1] - view.cy) / view.fy * depth,
                   np.full(4, -depth)], 1)
    return pc @ view.cam2world[:3, :3].T + view.cam2world[:3, 3]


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


def display_budget(ctx) -> int:
    """Preferences > Heavy Model Display: triangles drawn over the plate (0 = all)."""
    prefs = getattr(getattr(ctx, "window", None), "prefs", None)
    return int(getattr(prefs, "heavy_display_tris", 300_000))


PLAYBACK_DIVISOR = 4      # a heavy scan over the plate is this much lighter while playing


def display_data(ctx, mesh, scale: int = 1):
    """What is drawn of a model: the model, or for a heavy scan a lighter copy
    on its own vertices (rexjaw.core.geometry.heavy.proxy). The 3D views take
    `scale` times the plate overlay's budget (they keep geometry on the GPU).
    While the footage plays, the plate overlay (scale 1) uses a lighter copy
    still, so a lidar scan keeps up with the plate; the full copy is back as
    soon as playback stops."""
    from rexjaw.core.geometry import heavy

    md = ctx.mesh_data(mesh)
    b = display_budget(ctx)
    if b > 0 and scale == 1:
        pb = getattr(getattr(ctx, "window", None), "playback", None)
        if (pb is not None and bool(getattr(pb, "playing", False))) or getattr(ctx, "interacting", False):
            b = max(1, b // PLAYBACK_DIVISOR)       # playing, or a lineup drag in progress
    return heavy.proxy(md, b * scale) if b > 0 else md


def inherit_positions(project, verts_world: np.ndarray, frame: float) -> np.ndarray:
    """3D Model: Inherit Positions From Regular Points - a vertex lying on a
    point's survey position (within 0.1 % of the model's size) is drawn at the
    point's solved position, so a model built on surveyed points follows a new
    solve."""
    pts = [p for g in project.groups if g.kind == "camera" for p in g.points
           if p.solved and getattr(p, "survey", "free") != "free"]
    if not pts or not len(verts_world):
        return verts_world
    surv = np.array([p.survey_pos for p in pts], np.float64)
    size = float(np.linalg.norm(verts_world.max(0) - verts_world.min(0))) or 1.0
    from scipy.spatial import cKDTree

    d, k = cKDTree(surv).query(verts_world, distance_upper_bound=1e-3 * size)
    hit = np.isfinite(d)
    if not hit.any():
        return verts_world
    out = np.array(verts_world, np.float64, copy=True)
    solved = np.array([xform.point_world(project, p, frame) for p in pts])
    out[hit] = solved[k[hit]]
    return out


def scene_extent(ctx) -> float:
    _pts, xyz = xform.solved_points_world(ctx.project, ctx.frame)
    if len(xyz) < 2:
        return 1000.0
    lo, hi = np.percentile(xyz, 5, 0), np.percentile(xyz, 95, 0)
    return float(max(np.linalg.norm(hi - lo), 1.0))


CONSTRAINT_COL = (1.0, 0.85, 0.25, 0.9)


def _filter(ctx):
    """The 3DE window's display filter of this environment (3D Orientation's
    Show Points / Cameras / Paths / 3D Models), or None: show as the settings say."""
    fn = getattr(ctx, "display_filter", None)
    return fn() if fn is not None else None


def build_scene(ctx, vcam=None) -> DrawList:
    s = ctx.settings
    proj = ctx.project
    frame = ctx.frame
    dl = DrawList()
    ext = scene_extent(ctx)
    pv = ctx.world_preview
    vf = _filter(ctx)                  # (options, current group, active camera id) or None
    vo, cur_group = (vf[0], vf[1]) if vf is not None else (None, None)

    def in_current(group_id: str) -> bool:
        return cur_group is None or group_id == cur_group.id or (cur_group.kind == "camera" and not group_id)

    if (s.show_grid if vo is None else vo.grid):
        if vcam is not None and vcam.kind in ("front",):
            plane = "xy"
        elif vcam is not None and vcam.kind == "side":
            plane = "yz"
        else:
            plane = "xz"
        step = grid_spacing(ext if vcam is None or vcam.kind not in ("top", "front", "side")
                            else vcam.ortho_half * 2)
        if getattr(proj, "grid_size", 0.0) > 0:           # Grid Size (project, cm): one cell
            from rexjaw.core.scene import cm_to_units

            step = cm_to_units(proj.grid_size, getattr(proj, "units", "cm"))
        minor, _ = grid_lines(step, 10, plane)
        dl.lines.append(Lines(minor, (0.32, 0.34, 0.37, 1.0)))
    if s.show_axes:
        L = grid_spacing(ext) * 2
        o = np.zeros(3)
        dl.lines.append(Lines(np.array([o, (L, 0, 0)]), (0.9, 0.3, 0.3, 1.0), 2.0))
        dl.lines.append(Lines(np.array([o, (0, L, 0)]), (0.4, 0.85, 0.35, 1.0), 2.0))
        dl.lines.append(Lines(np.array([o, (0, 0, L)]), (0.35, 0.55, 1.0, 1.0), 2.0))

    sel_pts = set(ctx.selected_point_ids())
    win = getattr(ctx, "window", None)
    sel_all = set(win.browser.selected_ids()) if win is not None and hasattr(win, "browser") else sel_pts
    if s.show_points if vo is None else vo.points != "none":
        pts, xyz = xform.solved_points_world(proj, frame)
        if vo is not None and vo.points == "current" and cur_group is not None and len(pts):
            keep = [i for i, p in enumerate(pts) if proj.group_of(p.id) is cur_group]
            pts, xyz = [pts[i] for i in keep], np.asarray(xyz).reshape(-1, 3)[keep]
        if len(pts):
            col = error_color([p.error_px for p in pts])
            for i, p in enumerate(pts):
                if p.id in sel_pts:
                    col[i] = SELECT
                elif p.survey == "lineup":
                    col[i] = hex_rgba(LINEUP_COLOR)        # lineup points (from a model)
                elif getattr(p, "color3d", "same") != "same":
                    col[i] = hex_rgba(POINT_3D_RGB.get(p.color3d, "#ffffff"))
                elif p.passive:
                    col[i, 3] = 0.45
            dl.pts, dl.pt_rgba, dl.pt_ids = pv(xyz), col, [p.id for p in pts]
            if s.show_names if vo is None else vo.names:
                for p, x in zip(pts, dl.pts):
                    dl.labels.append((x, p.name, (0.8, 0.82, 0.85, 1.0)))

    tick = ext * 0.004
    active = ctx.camera()
    for cam in proj.cameras:
        if not xform.has_motion(cam):
            continue
        is_active = active is not None and cam.id == active.id
        col = SELECT if cam.id in sel_all else (CAM_COL if is_active else (0.45, 0.55, 0.65, 1.0))
        shown = s.show_frustums
        paths = s.show_trails
        if vo is not None:
            which = "all" if vo.all_cameras else vo.cameras
            shown = (which == "all" or (which == "current" and is_active)
                     or (which == "ref" and cam.kind == "reference") or (which == "seq" and cam.kind != "reference"))
            paths = vo.camera_paths == "all" or (vo.camera_paths == "current" and is_active)
        planes = vo is not None and (vo.imageplanes == "all" or (vo.imageplanes == "current" and is_active))
        if planes and (vcam is None or vcam.kind != "camera" or not is_active):
            pview = ctx.camera_view(cam, frame)
            if pview is not None:
                dl.planes.append((cam.id, pv(image_plane(pview, ext * 0.25)), is_active))
        if shown and (vcam is None or vcam.kind != "camera" or not is_active):
            view = ctx.camera_view(cam, frame)
            fseg = pv(frustum_lines(view, ext * 0.08))
            dl.lines.append(Lines(fseg, col, 1.5 if is_active else 1.0))
            dl.cam_segs.append((cam.id, fseg))
            dl.labels.append((pv(view.center)[0], cam.name, col))
        if paths and (vcam is None or vcam.kind != "camera" or not is_active):
            a, b = trail_range(ctx, cam)
            frames = np.arange(a, b + 1)
            C = T.cameras_to_world(cam, frames)[:, :3, 3]
            seg, ticks, cur = path_lines(pv(C), frames, frame, tick)
            dl.lines.append(Lines(seg, col[:3] + (0.8,)))
            dl.lines.append(Lines(ticks, col[:3] + (0.55,)))
            if len(cur):
                dl.lines.append(Lines(cur, (1, 1, 1, 0.9), 1.5))
    if (s.show_trails if vo is None else vo.pg_paths != "none") and active is not None:
        for g in proj.groups:
            if g.kind != "object" or not xform.has_motion(g):
                continue
            if vo is not None and vo.pg_paths == "current" and g is not cur_group:
                continue
            a, b = trail_range(ctx, active)
            frames = np.arange(a, b + 1)
            try:
                P = (T.groups_to_world(proj, g, frames) @ T.pivot_frame(g))[:, :3, 3]
            except ValueError:            # pivot-parent loop
                P = np.zeros((len(frames), 3))
            seg, ticks, cur = path_lines(pv(P), frames, frame, tick)
            dl.lines.append(Lines(seg, GROUP_COL[:3] + (0.8,)))
            dl.lines.append(Lines(ticks, GROUP_COL[:3] + (0.55,)))
            if len(cur):
                dl.lines.append(Lines(cur, (1, 1, 1, 0.9), 1.5))
            M = xform.pivot_world(proj, g, frame)
            dl.labels.append((pv(M[:3, 3])[0], g.name, GROUP_COL))

    if vo is not None and getattr(vo, "mocap", "none") != "none" and active is not None:
        # Show Mocap Point Trajectories
        from rexjaw.core.geometry import mocap as MC

        a, b = trail_range(ctx, active)
        frames = np.arange(a, b + 1)
        for g in proj.groups:
            if g.kind != "mocap":
                continue
            for p in g.points:
                if not MC.animated(p) or (vo.mocap == "selected" and p.id not in sel_pts):
                    continue
                seg, ticks, cur = path_lines(pv(MC.trajectory(proj, p, frames)), frames, frame, tick)
                dl.lines.append(Lines(seg, (0.95, 0.6, 0.2, 0.8)))
                dl.lines.append(Lines(ticks, (0.95, 0.6, 0.2, 0.5)))

    if vo is not None and vo.pgroups != "none":
        # Show Point Groups: each object group's own axes at its pivot
        L = ext * 0.05
        for g in proj.groups:
            if g.kind != "object" or (vo.pgroups == "current" and g is not cur_group):
                continue
            try:
                M = xform.pivot_world(proj, g, frame)
            except ValueError:            # pivot-parent loop
                continue
            o = M[:3, 3]
            for k, c in enumerate(((0.9, 0.3, 0.3, 1.0), (0.4, 0.85, 0.35, 1.0), (0.35, 0.55, 1.0, 1.0))):
                ax = M[:3, k] / max(np.linalg.norm(M[:3, k]), 1e-12)
                dl.lines.append(Lines(pv(np.array([o, o + ax * L])), c, 1.5))
    if vo is not None and vo.constraints and proj.constraints:
        # Show Constraints: lines through each constraint's points (closed for planes)
        pts, xyz = xform.solved_points_world(proj, frame)
        where = {p.id: x for p, x in zip(pts, np.asarray(xyz).reshape(-1, 3))}
        for c in proj.constraints:
            P = [where[i] for i in c.point_ids if i in where]
            if len(P) < 2:
                continue
            if c.kind == "plane" and len(P) > 2:
                P.append(P[0])
            P = pv(np.array(P))
            seg = np.repeat(P, 2, axis=0)[1:-1]
            dl.lines.append(Lines(seg, SELECT if c.id in sel_all else CONSTRAINT_COL, 1.5))
            dl.constraint_segs.append((c.id, seg))

    model_mode = vo.models if vo is not None else ("all" if s.show_meshes else "none")
    geo_mode = getattr(vo, "geo", "all") if vo is not None else model_mode
    if model_mode != "none" or geo_mode != "none":
        from rexjaw.core.geometry.geo import is_geo

        for m in proj.meshes:
            if m.display == "hidden":
                continue
            mode = geo_mode if is_geo(m) else model_mode   # Show Geo / Show 3D Models
            if mode == "none" or (mode == "current" and vo is not None and not in_current(m.group_id)):
                continue
            md = display_data(ctx, m, scale=10)
            if not len(md.vertices):
                continue
            W = ctx.mesh_world(m)
            v = xform.apply(W, md.vertices)
            if getattr(m, "inherit_positions", False):        # vertices on surveyed points follow them
                v = inherit_positions(proj, v, ctx.frame)
            tris = md.tris
            tri_mat = md.tri_material
            q = int(getattr(m, "quality", 100))
            if q < 100 and len(tris) > 50:            # Rendering Quality: that % of the polygons
                step = max(1, int(round(100 / max(q, 1))))
                tris = tris[::step]
                if tri_mat is not None and len(tri_mat) == len(md.tris):
                    tri_mat = tri_mat[::step]
            style = {"alpha": float(getattr(m, "alpha", 1.0)), "points": bool(getattr(m, "show_points", False)),
                     "lines": bool(getattr(m, "show_lines", True)),
                     "polygons": bool(getattr(m, "show_polygons", True)),
                     "hidden_lines": bool(getattr(m, "hidden_lines", False)),
                     "culling": getattr(m, "culling", "off"), "proxy": getattr(m, "proxy", "off"),
                     "vcolors": md.colors if getattr(m, "vertex_colors", False) and md.colors is not None
                     and len(md.colors) == len(md.vertices) else None,
                     "texture": getattr(m, "texture_mapping", "none"), "uv_map": getattr(m, "uv_map", ""),
                     "uv": md.uv if md.uv is not None and len(md.uv) == len(md.vertices) else None,
                     "materials": list(md.materials), "tri_material": tri_mat}
            if style["proxy"] == "bounding_box" or (getattr(m, "performance", False) and getattr(ctx, "moving", False)):
                lo, hi = v.min(0), v.max(0)
                v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                tris = np.zeros((0, 3), np.int64)
                edges = np.array([[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7],
                                  [0, 4], [1, 5], [2, 6], [3, 7]])
                style["lines"], style["polygons"] = True, False
            elif style["proxy"] == "points":
                tris, edges = np.zeros((0, 3), np.int64), np.zeros((0, 2), np.int64)
                style["points"] = True
            else:
                edges = md.edges
            dl.meshes.append(MeshItem(m.id, v, tris, edges, hex_rgba(m.color),
                                      m.display, m.id in ctx.mesh_selection,
                                      (m.id, id(md), len(md.vertices), W.tobytes(), q, style["proxy"]), style))
    return dl
