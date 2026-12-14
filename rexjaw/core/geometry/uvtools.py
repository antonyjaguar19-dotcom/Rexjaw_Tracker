"""3D model tools of the 3D Orientation window's 3D Models menu:

* Setup UV Coordinates: per-vertex UVs by planar (X / Y / Z), cylindrical,
  spherical or camera projection;
* Generate UV Texture Map: the plate seen by a camera painted into the
  model's UV space (an image file), set as the model's UV Map;
* Lambertizer: shading taken out of such a texture map (each texel divided by
  the Lambert term of the light coming from the camera);
* Advanced Skinning: a triangle mesh through 3D points (Delaunay over the
  points' best-fit plane, or their convex hull), long edges left out;
* Blocking Objects: a box, plane, cylinder or sphere fitted to 3D points
  (oriented by their principal axes).
No Qt.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry.mesh import MeshData, make_primitive

UV_METHODS = ("planar_x", "planar_y", "planar_z", "cylindrical", "spherical", "camera")
BLOCKS = ("box", "plane", "cylinder", "sphere")


def _norm01(a: np.ndarray) -> np.ndarray:
    lo, hi = a.min(0), a.max(0)
    return (a - lo) / np.where(hi - lo > 1e-12, hi - lo, 1.0)


def setup_uv(data: MeshData, method: str, project_fn=None) -> MeshData:
    """MeshData with UVs (0..1) by `method`. "camera" needs project_fn(V) ->
    (n, 2) in 0..1 (plate x / width, 1 - y / height)."""
    V = np.asarray(data.vertices, float)
    if not len(V):
        return data
    c = V.mean(0)
    if method in ("planar_x", "planar_y", "planar_z"):
        drop = "xyz".index(method[-1])
        uv = _norm01(np.delete(V, drop, 1))
    elif method == "cylindrical":
        d = V - c
        u = (np.arctan2(d[:, 0], d[:, 2]) / (2 * np.pi)) + 0.5
        v = _norm01(V[:, 1:2])[:, 0]
        uv = np.stack([u, v], 1)
    elif method == "spherical":
        d = V - c
        r = np.linalg.norm(d, axis=1)
        r[r == 0] = 1
        u = (np.arctan2(d[:, 0], d[:, 2]) / (2 * np.pi)) + 0.5
        v = np.arcsin(np.clip(d[:, 1] / r, -1, 1)) / np.pi + 0.5
        uv = np.stack([u, v], 1)
    elif method == "camera":
        if project_fn is None:
            raise ValueError("camera projection needs a camera")
        uv = np.asarray(project_fn(V), float)
    else:
        raise ValueError(f"unknown UV method {method!r}")
    return MeshData(data.vertices, data.tris, data.edges, data.name, uv=np.nan_to_num(uv), parts=list(data.parts),
                    colors=data.colors, materials=list(data.materials), tri_material=data.tri_material)


def _bary_raster(tri_uv: np.ndarray, size: int):
    """Texel centres inside a UV triangle: (ix, iy, barycentric (n, 3))."""
    P = tri_uv * (size - 1)
    x0, y0 = np.floor(P.min(0)).astype(int)
    x1, y1 = np.ceil(P.max(0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, size - 1), min(y1, size - 1)
    if x1 < x0 or y1 < y0:
        return None
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
    Q = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    a, b, c = P
    m = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
    det = np.linalg.det(m)
    if abs(det) < 1e-12:
        return None
    st = np.linalg.solve(m, (Q - a).T).T
    w = np.stack([1 - st[:, 0] - st[:, 1], st[:, 0], st[:, 1]], 1)
    ok = np.all(w >= -1e-6, 1)
    if not ok.any():
        return None
    return gx.ravel()[ok], gy.ravel()[ok], w[ok]


def texture_map(data: MeshData, world_V: np.ndarray, project_px, image: np.ndarray, size: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Generate UV Texture Map: (texture (size, size, c), coverage mask).
    project_px(world (n, 3)) -> plate px (n, 2) (nan behind the camera).
    Texels no triangle covers, or that the camera does not see, stay 0."""
    if data.uv is None:
        raise ValueError("the model has no UV coordinates (Setup UV Coordinates first)")
    img = np.asarray(image, np.float32)
    if img.ndim == 2:
        img = img[..., None]
    h, w = img.shape[:2]
    tex = np.zeros((size, size, img.shape[2]), np.float32)
    cov = np.zeros((size, size), bool)
    uv = np.asarray(data.uv, float)
    W = np.asarray(world_V, float)
    for t in np.asarray(data.tris, int):
        r = _bary_raster(uv[t], size)
        if r is None:
            continue
        ix, iy, bw = r
        X = bw @ W[t]
        px = np.asarray(project_px(X), float)
        ok = np.all(np.isfinite(px), 1) & (px[:, 0] >= 0) & (px[:, 1] >= 0) & (px[:, 0] < w - 1) & (px[:, 1] < h - 1)
        if not ok.any():
            continue
        px, ix, iy = px[ok], ix[ok], iy[ok]
        x0, y0 = np.floor(px[:, 0]).astype(int), np.floor(px[:, 1]).astype(int)
        fx, fy = (px[:, 0] - x0)[:, None], (px[:, 1] - y0)[:, None]
        val = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy)
               + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
        row = size - 1 - iy                      # v up
        tex[row, ix] = val
        cov[row, ix] = True
    return tex, cov


def lambert_term(data: MeshData, world_V: np.ndarray, light_pos, size: int = 1024) -> np.ndarray:
    """(size, size) Lambert term (n . l) of each texel, light at light_pos."""
    uv = np.asarray(data.uv, float)
    W = np.asarray(world_V, float)
    L = np.asarray(light_pos, float)
    out = np.zeros((size, size), np.float32)
    for t in np.asarray(data.tris, int):
        a, b, c = W[t]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n /= nn
        r = _bary_raster(uv[t], size)
        if r is None:
            continue
        ix, iy, bw = r
        X = bw @ W[t]
        ldir = L - X
        ldir /= np.maximum(np.linalg.norm(ldir, axis=1, keepdims=True), 1e-12)
        out[size - 1 - iy, ix] = np.abs(ldir @ n)
    return out


def lambertize(tex: np.ndarray, term: np.ndarray, floor: float = 0.15, strength: float = 1.0) -> np.ndarray:
    """Divide out the shading: tex / mix(1, term, strength), the term no lower
    than `floor`, rescaled so the brightest well-lit texels keep their level."""
    t = np.maximum(term, floor)[..., None]
    t = 1.0 + (t - 1.0) * float(strength)
    out = tex / t
    lit = term > 0.8
    if lit.any():
        k = np.median(tex[lit]) / max(np.median(out[lit]), 1e-6)
        out = out * k
    return out.astype(np.float32)


def skin(points: np.ndarray, mode: str = "plane", max_edge: float = 0.0, name: str = "Skin") -> MeshData:
    """Advanced Skinning: triangles through the points."""
    from scipy.spatial import ConvexHull, Delaunay

    P = np.asarray(points, float).reshape(-1, 3)
    if len(P) < 3:
        raise ValueError("needs 3 or more points")
    if mode == "hull":
        if len(P) < 4:
            raise ValueError("a hull needs 4 or more points")
        tris = ConvexHull(P).simplices
    else:
        c = P.mean(0)
        _u, _s, Vt = np.linalg.svd(P - c)
        Q = (P - c) @ Vt[:2].T
        tris = Delaunay(Q).simplices
    tris = np.asarray(tris, int)
    if max_edge > 0:
        e = np.max(np.stack([np.linalg.norm(P[tris[:, i]] - P[tris[:, (i + 1) % 3]], axis=1) for i in range(3)], 1), 1)
        tris = tris[e <= max_edge]
    if not len(tris):
        raise ValueError("no triangles left (Max Edge Length too small)")
    return MeshData.from_polygons(P, tris.tolist(), name)


def block(points: np.ndarray, kind: str) -> tuple[MeshData, np.ndarray]:
    """Blocking Objects: (unit-placed primitive in its local space, 4x4 local
    to world) fitted to the points' extent along their principal axes."""
    P = np.asarray(points, float).reshape(-1, 3)
    if len(P) < 3:
        raise ValueError("needs 3 or more points")
    c = P.mean(0)
    _u, _s, Vt = np.linalg.svd(P - c)
    R = Vt.T.copy()                               # columns: principal axes
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    if kind in ("plane", "cylinder"):            # their axis is +Y: the least spread axis for a plane
        R = R[:, [0, 2, 1]] if kind == "plane" else R[:, [1, 0, 2]]
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
    Q = (P - c) @ R
    lo, hi = Q.min(0), Q.max(0)
    size = np.maximum(hi - lo, 1e-3)
    mid = (lo + hi) / 2
    if kind == "box":
        md = make_primitive("cube", {"size_x": size[0], "size_y": size[1], "size_z": size[2]})
    elif kind == "plane":
        md = make_primitive("plane", {"width": size[0], "depth": size[2], "divisions": 1})
    elif kind == "cylinder":
        md = make_primitive("cylinder", {"radius": max(size[0], size[2]) / 2, "height": size[1], "segments": 24})
    elif kind == "sphere":
        md = make_primitive("sphere", {"radius": float(np.max(size)) / 2})
    else:
        raise ValueError(f"unknown block {kind!r}")
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = c + R @ mid
    return md, M
