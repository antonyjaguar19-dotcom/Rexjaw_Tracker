"""Drawing for overlay renders and playblasts (OpenCV, 8-bit RGB, no Qt).

Everything is projected with the 3D team's `rexjaw.core.geometry.xform.camera_view`
including the lens distortion, so lines bend the way the plate does: mesh
edges are subdivided before projection.  Meshes come from
`rexjaw.core.geometry.loader` (primitives, OBJ, FBX, Alembic, point meshes).

Cones: one per solved point, its base circle centred on the point in the
group's horizontal plane and its tip `2 * size` above (the group's local +Y),
shaded with a fixed light so sliding shows clearly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EDGE_STEPS = 8
SHORT_EDGE = 12.0          # px: a shorter edge is drawn straight, the lens bends it less than can be seen
PX_LIMIT = 1e6             # keeps far-off ends of a line inside OpenCV's whole numbers
CONE_SEGMENTS = 12
WIRE_BGR = (90, 200, 250)


def _rgb(color: str) -> tuple[int, int, int]:
    c = (color or "#ffcc33").lstrip("#")
    try:
        return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]
    except ValueError:
        return (255, 204, 51)


@dataclass
class OverlayContext:
    meshes: list = field(default_factory=list)       # (mesh node, MeshData)
    cone_size: float = 1.0

    @classmethod
    def build(cls, project, camera, settings) -> "OverlayContext":
        from rexjaw.core.geometry.loader import try_mesh_data
        from rexjaw.core.geometry.xform import finite_points_world

        meshes = []
        if settings.wireframe:
            for m in project.meshes:
                if not getattr(m, "visible", True):
                    continue
                d = try_mesh_data(project, m, float(camera.first_frame))
                if d is not None and len(d.edges):
                    meshes.append((m, d))
        size = float(settings.cone_size)
        if size <= 0:
            X = finite_points_world(project, float(camera.first_frame))
            spread = float(np.ptp(X, axis=0).max()) if len(X) > 1 else 100.0
            size = max(spread * 0.02, 1e-6)
        return cls(meshes, size)


def plate_bounds(view) -> np.ndarray:
    """Undistorted pixels the plate covers, with a margin: (low, high) corners."""
    W, H = float(view.width), float(view.height)
    n = np.linspace(0.0, 1.0, 33)
    edge = np.concatenate([np.stack([n * W, 0 * n], 1), np.stack([n * W, 0 * n + H], 1),
                           np.stack([0 * n, n * H], 1), np.stack([0 * n + W, n * H], 1)])
    uv = view.undistort(edge)
    uv = np.concatenate([uv[np.isfinite(uv).all(1)], [(0.0, 0.0), (W, H)]])
    lo, hi = uv.min(0), uv.max(0)
    pad = 0.1 * (hi - lo)
    return np.array([lo - pad, hi + pad])


def wire_segments(view, verts: np.ndarray, edges: np.ndarray) -> list[np.ndarray]:
    """Mesh edges as plate polylines, batches of (N, points, 2). Edges off the
    plate are left out, short ones are one straight piece, and long ones follow
    the lens in EDGE_STEPS pieces. A lidar scan has hundreds of thousands of
    edges, so nothing here goes edge by edge."""
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    if not len(edges):
        return []
    ideal, front = view.project_ideal(verts)
    lo, hi = plate_bounds(view)
    a, b = ideal[edges[:, 0]], ideal[edges[:, 1]]
    fa, fb = front[edges[:, 0]], front[edges[:, 1]]
    both = fa & fb
    with np.errstate(invalid="ignore"):
        off = both & (((a < lo) & (b < lo)) | ((a > hi) & (b > hi))).any(1)
        short = both & ~off & (np.abs(b - a).max(1) <= SHORT_EDGE)
    out = []
    if short.any():
        e = edges[short]
        used, inv = np.unique(e, return_inverse=True)
        seg = view.distort(ideal[used])[inv.reshape(-1, 2)]
        out.append(seg[np.isfinite(seg).all((1, 2))])
    rest = edges[(fa | fb) & ~off & ~short]
    if len(rest):
        p, q = verts[rest[:, 0]], verts[rest[:, 1]]
        s = np.linspace(0.0, 1.0, EDGE_STEPS + 1)
        pts = p[:, None, :] + (q - p)[:, None, :] * s[None, :, None]           # (E, S+1, 3)
        uv, ok = view.project(pts.reshape(-1, 3))
        uv = uv.reshape(len(rest), EDGE_STEPS + 1, 2)
        ok = ok.reshape(len(rest), EDGE_STEPS + 1) & np.isfinite(uv).all(-1)
        whole = ok.all(1)
        out.append(uv[whole])
        # partly behind the camera: the pieces that are in front
        part, keep = uv[~whole], ok[~whole]
        pieces = np.stack([part[:, :-1], part[:, 1:]], 2)
        out.append(pieces[keep[:, :-1] & keep[:, 1:]])
    return [np.clip(x, -PX_LIMIT, PX_LIMIT) for x in out if len(x)]


def overlay(rgb: np.ndarray, project, camera, frame: int, w: int, h: int, settings,
            ctx: OverlayContext) -> np.ndarray:
    import cv2

    from rexjaw.core.geometry import xform as X

    view = X.camera_view(project, camera, float(frame), w, h)
    img = np.ascontiguousarray(rgb[..., ::-1])   # BGR for OpenCV
    sh = 4                                        # sub-pixel bits for cv2 drawing
    k = float(1 << sh)

    def pts_px(uv):
        return np.round(uv * k).astype(np.int32)

    for mesh, data in ctx.meshes:
        m = X.mesh_to_world(project, mesh, float(frame))
        v = X.apply(m, data.vertices)
        col = tuple(int(c) for c in _rgb(getattr(mesh, "color", "#5ac8fa"))[::-1])
        for seg in wire_segments(view, v, data.edges):
            cv2.polylines(img, list(pts_px(seg)), False, col, 1, cv2.LINE_AA, sh)

    if settings.cones or settings.points:
        light = np.array([0.4, 0.8, 0.45])
        light /= np.linalg.norm(light)
        tris = []
        marks = []
        for g in project.groups:
            gm = X.group_to_world(project, g, float(frame))
            up = gm[:3, :3] @ np.array([0.0, 1.0, 0.0])
            up /= np.linalg.norm(up) or 1.0
            side = np.cross(up, [0.0, 0.0, 1.0])
            if np.linalg.norm(side) < 1e-6:
                side = np.cross(up, [1.0, 0.0, 0.0])
            side /= np.linalg.norm(side)
            fwd = np.cross(side, up)
            for p in g.points:
                if not p.solved:
                    continue
                P = X.apply(gm, p.pos)[0]
                col = _rgb(p.color)
                if settings.points:
                    marks.append((P, col))
                if settings.cones:
                    r = ctx.cone_size
                    ang = np.linspace(0, 2 * np.pi, CONE_SEGMENTS, endpoint=False)
                    ring = P + r * (np.cos(ang)[:, None] * side + np.sin(ang)[:, None] * fwd)
                    tip = P + 2 * r * up
                    for i in range(CONE_SEGMENTS):
                        a3, b3 = ring[i], ring[(i + 1) % CONE_SEGMENTS]
                        n = np.cross(b3 - a3, tip - a3)
                        n /= np.linalg.norm(n) or 1.0
                        tris.append((np.array([a3, b3, tip]), n, col))
        if tris:
            cam_c = view.center
            tris.sort(key=lambda t: -np.linalg.norm(t[0].mean(0) - cam_c))   # far to near
            for tri, n, col in tris:
                if np.dot(n, cam_c - tri.mean(0)) < 0:
                    continue                      # back face
                uv, front = view.project(tri)
                if not front.all() or not np.isfinite(uv).all():
                    continue
                shade = 0.35 + 0.65 * max(0.0, float(np.dot(n, light)))
                bgr = tuple(int(c * shade) for c in col[::-1])
                cv2.fillConvexPoly(img, pts_px(uv), bgr, cv2.LINE_AA, sh)
        for P, col in marks:
            uv, front = view.project(P[None])
            if front[0] and np.isfinite(uv).all():
                x, y = uv[0]
                c = tuple(int(v) for v in col[::-1])
                for dx, dy in ((4, 0), (0, 4)):
                    cv2.line(img, (int((x - dx) * k), int((y - dy) * k)), (int((x + dx) * k), int((y + dy) * k)),
                             c, 1, cv2.LINE_AA, sh)
    return np.ascontiguousarray(img[..., ::-1])


def frame_error(project, camera, frame: int) -> float | None:
    """Average solve error (px) of the points at a frame, from Point.errors."""
    vals = []
    for p in project.points():
        c = p.errors.get(camera.id)
        if c is not None and len(c) and frame in set(int(f) for f in c.frames):
            vals.append(float(c.evaluate(frame)))
    return float(np.mean(vals)) if vals else None


def burn_in(rgb: np.ndarray, project, camera, lens, frame: int, settings) -> np.ndarray:
    import cv2

    from rexjaw.core.geometry.xform import focal_mm

    img = np.ascontiguousarray(rgb[..., ::-1])
    h, w = img.shape[:2]
    scale = max(0.35, min(w, h) / 900.0)
    th = max(1, int(round(scale * 1.5)))
    err = frame_error(project, camera, frame)
    if err is None:
        solved = [p.error_px for p in project.points() if p.solved]
        err_txt = f"solve {np.mean(solved):.3f} px avg" if solved else "solve -"
    else:
        err_txt = f"solve {err:.3f} px"
    texts = [(settings.shot_name or project.name or "shot", "tl"), (f"frame {frame}", "tr"),
             (f"focal {focal_mm(camera, lens, frame):.2f} mm", "bl"), (err_txt, "br")]
    for text, corner in texts:
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
        pad = int(6 * scale) + 2
        x = pad if corner[1] == "l" else w - tw - pad
        y = tht + pad if corner[0] == "t" else h - pad - base
        cv2.rectangle(img, (x - pad // 2, y - tht - pad // 2), (x + tw + pad // 2, y + base + pad // 2),
                      (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (235, 235, 235), th, cv2.LINE_AA)
    return np.ascontiguousarray(img[..., ::-1])
