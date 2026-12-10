"""Depth maps (Overview > Render > Save out Depth Maps...): per frame, the
distance along the camera's view axis to the nearest 3D model surface, in
scene units, for every plate pixel (0 where no model covers it). The models
are projected through the lens (distorted plate pixels). No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry import xform


def depth_map(project, cam, frame: float, scale: int = 1) -> np.ndarray:
    from rexjaw.core.geometry.loader import try_mesh_data

    w, h = xform.plate_size(project, cam)
    W, H = max(1, w // scale), max(1, h // scale)
    Z = np.full((H, W), np.inf, np.float32)
    view = xform.camera_view(project, cam, float(frame), w, h)
    for m in project.meshes:
        if getattr(m, "display", "") == "hidden":
            continue
        md = try_mesh_data(project, m, frame)
        if md is None or not len(md.tris):
            continue
        V = xform.apply(xform.mesh_to_world(project, m, frame), md.vertices)
        pc = xform.apply(view.world2cam, V)
        depth = -pc[:, 2]
        px, front = view.project(V)
        px = px / scale
        for t in np.asarray(md.tris, int):
            if not front[t].all():
                continue
            P = px[t]
            if not np.all(np.isfinite(P)):
                continue
            x0, y0 = np.floor(P.min(0)).astype(int)
            x1, y1 = np.ceil(P.max(0)).astype(int)
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            a, b, c = P
            den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(den) < 1e-12:
                continue
            l1 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
            l2 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
            l3 = 1 - l1 - l2
            inside = (l1 >= 0) & (l2 >= 0) & (l3 >= 0)
            if not inside.any():
                continue
            d = 1.0 / (l1 / depth[t[0]] + l2 / depth[t[1]] + l3 / depth[t[2]])    # perspective-correct
            sub = Z[y0:y1 + 1, x0:x1 + 1]
            upd = inside & (d < sub)
            sub[upd] = d[upd]
    Z[~np.isfinite(Z)] = 0.0
    return Z


def write_depth_maps(project, cam, folder, first: int, last: int, scale: int = 1, progress=None) -> list[str]:
    from pathlib import Path

    from rexjaw.core import image_io

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i, f in enumerate(range(int(first), int(last) + 1)):
        Z = depth_map(project, cam, float(f), scale)
        rgba = np.dstack([Z, Z, Z, (Z > 0).astype(np.float32)])
        path = folder / f"{cam.name}_depth.{f:04d}.exr"
        image_io.write(str(path), rgba, half=False)
        out.append(str(path))
        if progress is not None and not progress(i + 1, last - first + 1):
            break
    return out
