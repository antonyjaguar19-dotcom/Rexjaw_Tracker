"""Heavy models (lidar scans, photogrammetry): the work that would otherwise
touch every vertex or triangle on each mouse move or frame. No Qt.

A scan has millions of vertices; the plain tools project, transform or test
all of them. Here each MeshData gets, once, and kept while it lives:

* ``face_labels`` - the polygon each triangle belongs to (Extract Face),
  worked out for the whole model in one go instead of per click.
* spatial chunks of its triangles and vertices (sorted along a Morton curve,
  each chunk with its bounding box). ``ray_hit`` tests only the triangles of
  the chunks a ray passes through, nearest first; ``near_vertices`` projects
  only the vertices of the chunks that land near a screen spot.
* ``proxy`` - a lighter copy for drawing (vertex clustering): one vertex per
  grid cell, triangles and edges re-wired to them, degenerate ones dropped.
  Every proxy vertex is a real scan vertex (``proxy_source`` maps back), so
  what is drawn sits exactly on the scan.

Everything works in mesh-local space, so moving a model costs nothing: rays
are brought into the model's space instead of the model into the world.
"""
from __future__ import annotations

import weakref

import numpy as np

from rexjaw.core.geometry import raycast
from rexjaw.core.geometry.mesh import MeshData

HEAVY_TRIS = 200_000          # above this a model is "heavy": the tools use the chunks and proxies
CHUNK = 2048                  # triangles (or vertices) per chunk

_store: dict[int, dict] = {}


def _cache(md: MeshData) -> dict:
    """Per-model scratch kept until the MeshData is gone."""
    key = id(md)
    c = _store.get(key)
    if c is None:
        c = {}
        _store[key] = c
        weakref.finalize(md, _store.pop, key, None)
    return c


def is_heavy(md: MeshData) -> bool:
    return len(md.tris) > HEAVY_TRIS or (not len(md.tris) and len(md.vertices) > HEAVY_TRIS)


# ------------------------------------------------------------------ polygons


def face_labels(md: MeshData) -> np.ndarray:
    """(M,) polygon id of every triangle: triangles sharing a side that is not an
    outline edge of the model (a quad's diagonal) belong to one polygon."""
    c = _cache(md)
    if "faces" in c:
        return c["faces"]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    T = np.asarray(md.tris, np.int64)
    n = len(T)
    if not n:
        c["faces"] = np.zeros(0, np.int64)
        return c["faces"]
    N = np.int64(max(len(md.vertices), int(T.max()) + 1))
    sides = np.sort(np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], 1).reshape(-1, 2), 1)
    key = sides[:, 0] * N + sides[:, 1]
    if len(md.edges):
        E = np.sort(np.asarray(md.edges, np.int64), 1)
        inner = ~np.isin(key, E[:, 0] * N + E[:, 1])
    else:
        inner = np.ones(len(key), bool)
    tri = np.repeat(np.arange(n), 3)[inner]
    key = key[inner]
    order = np.argsort(key, kind="stable")
    key, tri = key[order], tri[order]
    same = key[1:] == key[:-1]
    a, b = tri[:-1][same], tri[1:][same]
    g = coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(n, n))
    c["faces"] = connected_components(g, directed=False)[1].astype(np.int64)
    return c["faces"]


def face_triangles(md: MeshData, tri: int) -> list[int]:
    """Triangles of the polygon a triangle belongs to."""
    c = _cache(md)
    lab = face_labels(md)
    if "face_order" not in c:
        order = np.argsort(lab, kind="stable")
        c["face_order"] = (order, lab[order])
    order, sorted_lab = c["face_order"]
    f = lab[int(tri)]
    lo, hi = np.searchsorted(sorted_lab, [f, f + 1])
    return sorted(int(k) for k in order[lo:hi])


# -------------------------------------------------------------------- chunks


def _morton(p: np.ndarray) -> np.ndarray:
    """Morton (Z-order) codes of points: nearby points get nearby codes."""
    lo, hi = p.min(0), p.max(0)
    q = ((p - lo) / np.maximum(hi - lo, 1e-12) * 1023).astype(np.uint64)
    code = np.zeros(len(p), np.uint64)
    for bit in range(10):
        for axis in range(3):
            code |= ((q[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return code


def _chunks(points: np.ndarray, size: int):
    """(order, starts, lo, hi): items sorted along the Morton curve, cut every
    `size`, with each chunk's bounding box."""
    order = np.argsort(_morton(points), kind="stable")
    starts = np.arange(0, len(order), size)
    ps = points[order]
    lo = np.minimum.reduceat(ps, starts, axis=0)
    hi = np.maximum.reduceat(ps, starts, axis=0)
    return order, starts, lo, hi


def tri_chunks(md: MeshData):
    c = _cache(md)
    if "tri_chunks" not in c:
        V = np.asarray(md.vertices, np.float64)
        T = np.asarray(md.tris, np.int64)
        order, starts, _lo, _hi = _chunks(V[T].mean(1), CHUNK)
        tv = V[T[order]]                                     # (M, 3, 3) sorted
        lo = np.minimum.reduceat(tv.min(1), starts, axis=0)
        hi = np.maximum.reduceat(tv.max(1), starts, axis=0)
        c["tri_chunks"] = (order, starts, lo, hi, tv)
    return c["tri_chunks"]


def vertex_chunks(md: MeshData):
    c = _cache(md)
    if "vert_chunks" not in c:
        c["vert_chunks"] = _chunks(np.asarray(md.vertices, np.float64), CHUNK)
    return c["vert_chunks"]


def _slab(o, d, lo, hi):
    """(t_enter, t_leave) of a ray through boxes (inf when it misses)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(np.abs(d) > 1e-300, d, 1e-300)
        t1, t2 = (lo - o) * inv, (hi - o) * inv
    tn = np.nanmax(np.minimum(t1, t2), 1)
    tf = np.nanmin(np.maximum(t1, t2), 1)
    miss = (tf < np.maximum(tn, 0.0))
    tn = np.where(miss, np.inf, np.maximum(tn, 0.0))
    return tn, tf


def ray_hit(md: MeshData, mesh_world: np.ndarray | None, origin, direction) -> raycast.Hit | None:
    """Nearest hit of a world ray with the model (``tri`` indexes md.tris).
    ``t`` is measured along `direction` as given, so hits on several models
    compare directly."""
    if not len(md.tris):
        return None
    o = np.asarray(origin, np.float64)
    d = np.asarray(direction, np.float64)
    if mesh_world is not None:
        inv = np.linalg.inv(mesh_world)
        o_l, d_l = inv[:3, :3] @ o + inv[:3, 3], inv[:3, :3] @ d
    else:
        o_l, d_l = o, d
    order, starts, lo, hi, tv = tri_chunks(md)
    tn, _tf = _slab(o_l, d_l, lo, hi)
    ends = np.r_[starts[1:], len(order)]
    best = None
    for k in np.argsort(tn):
        if not np.isfinite(tn[k]) or (best is not None and tn[k] > best.t):
            break
        h = raycast.ray_triangles(o_l, d_l, tv[starts[k]:ends[k]])
        if h is not None and (best is None or h.t < best.t):
            best = raycast.Hit(h.t, h.point, int(order[starts[k] + h.tri]), h.bary)
    if best is not None and mesh_world is not None:
        best.point = mesh_world[:3, :3] @ best.point + mesh_world[:3, 3]
    return best


def visible(md: MeshData, mesh_world, eye, pts, rel: float = 1e-3) -> np.ndarray:
    """Which world points no triangle of the model hides from the eye."""
    out = []
    eye = np.asarray(eye, np.float64)
    for p in np.asarray(pts, np.float64).reshape(-1, 3):
        v = p - eye
        dist = float(np.linalg.norm(v))
        if dist <= 0:
            out.append(True)
            continue
        h = ray_hit(md, mesh_world, eye, v / dist)
        out.append(h is None or h.t >= dist * (1 - rel))
    return np.array(out, bool)


_CORNERS = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], np.float64)


def near_vertices(md: MeshData, mesh_world, to_screen, at, radius: float) -> np.ndarray:
    """Indices of the vertices whose chunk lands within `radius` pixels of the
    screen spot `at` (a superset of the vertices that do). `to_screen`: world
    points to (pixels (N, 2), in-front mask)."""
    order, starts, lo, hi = vertex_chunks(md)
    corners = lo[:, None, :] + (hi - lo)[:, None, :] * _CORNERS[None]           # (C, 8, 3)
    flat = corners.reshape(-1, 3)
    if mesh_world is not None:
        flat = flat @ mesh_world[:3, :3].T + mesh_world[:3, 3]
    px, ok = to_screen(flat)
    px = np.asarray(px, np.float64).reshape(-1, 8, 2)
    ok = np.asarray(ok, bool).reshape(-1, 8) & np.isfinite(px).all(2)
    at = np.asarray(at, np.float64)
    with np.errstate(invalid="ignore"):
        bl = np.nanmin(np.where(ok[..., None], px, np.inf), 1)
        bh = np.nanmax(np.where(ok[..., None], px, -np.inf), 1)
    pad = radius + 0.05 * np.nan_to_num(np.max(bh - bl, 1), posinf=0.0, neginf=0.0)  # lens bend on big chunks
    inside = ok.all(1) & (bl[:, 0] - pad <= at[0]) & (bh[:, 0] + pad >= at[0]) \
        & (bl[:, 1] - pad <= at[1]) & (bh[:, 1] + pad >= at[1])
    partly = ok.any(1) & ~ok.all(1)            # crosses the camera plane: keep, to be safe
    keep = np.nonzero(inside | partly)[0]
    if not len(keep):
        return np.zeros(0, np.int64)
    ends = np.r_[starts[1:], len(order)]
    return np.concatenate([order[starts[k]:ends[k]] for k in keep])


# --------------------------------------------------------------------- proxy


def proxy(md: MeshData, max_tris: int) -> MeshData:
    """A lighter copy for drawing: about `max_tris` triangles (or vertices of a
    point cloud), by vertex clustering. The model itself when it is light."""
    if max_tris <= 0 or (len(md.tris) <= max_tris and len(md.edges) <= 2 * max_tris
                         and (len(md.tris) or len(md.vertices) <= max_tris)):
        return md
    c = _cache(md)
    hit = c.get(("proxy", max_tris))
    if hit is not None:
        return hit
    V = np.asarray(md.vertices, np.float64)
    if not len(md.tris) and not len(md.edges):            # point cloud: every n-th point
        idx = np.arange(0, len(V), int(np.ceil(len(V) / max_tris)))
        cols = md.colors[idx] if md.colors is not None and len(md.colors) == len(V) else None
        out = MeshData(V[idx], md.tris[:0], md.edges[:0], md.name, colors=cols)
        c[("proxy", max_tris)] = out
        c[("source", id(out))] = idx
        return out
    lo, hi = V.min(0), V.max(0)
    ext = np.maximum(hi - lo, 1e-9)
    # a scan is a surface: about max_tris / 2 vertices spread over its two largest extents
    big = np.sort(ext)[1:]
    cell = float(np.sqrt(big[0] * big[1] / max(max_tris / 2.0, 1.0)))
    T0 = np.asarray(md.tris, np.int64)
    E0 = np.asarray(md.edges, np.int64)
    for _ in range(8):
        q = np.floor((V - lo) / cell).astype(np.int64)
        dims = q.max(0) + 1
        key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
        _u, first, inv = np.unique(key, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        T = inv[T0]
        T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
        if len(T):
            _s, keep = np.unique(np.sort(T, 1), axis=0, return_index=True)   # doubles go, winding stays
            T = T[np.sort(keep)]
        if len(T) <= max_tris * 1.25:
            break
        cell *= 1.35
    E = inv[E0] if len(E0) else E0
    if len(E):
        E = np.sort(E, 1)
        E = np.unique(E[E[:, 0] != E[:, 1]], axis=0)
    uv = md.uv[first] if md.uv is not None and len(md.uv) == len(V) else None
    col = md.colors[first] if md.colors is not None and len(md.colors) == len(V) else None
    out = MeshData(V[first], T, E, md.name, uv=uv, colors=col)
    c[("proxy", max_tris)] = out
    c[("source", id(out))] = first
    return out


def proxy_source(md: MeshData, px: MeshData) -> np.ndarray | None:
    """Scan vertex index of each proxy vertex (None when `px` is the model itself)."""
    return None if px is md else _cache(md).get(("source", id(px)))


# ------------------------------------------------------------- shared tools


def screen_candidates(md: MeshData, mesh_world, to_screen, at, radius: float):
    """(vertex indices, world positions, pixels) to test for a pick near a
    screen spot: all vertices of a light model, the nearby chunks of a heavy
    one. Pixels of points behind the camera are NaN."""
    if is_heavy(md):
        idx = near_vertices(md, mesh_world, to_screen, at, radius)
        Vl = np.asarray(md.vertices, np.float64)[idx]
    else:
        idx = np.arange(len(md.vertices))
        Vl = np.asarray(md.vertices, np.float64)
    Vw = Vl if mesh_world is None else Vl @ mesh_world[:3, :3].T + mesh_world[:3, 3]
    if not len(Vw):
        return idx, Vw, np.zeros((0, 2))
    px, ok = to_screen(Vw)
    px = np.where(np.asarray(ok, bool)[:, None], np.asarray(px, np.float64), np.nan)
    return idx, Vw, px


def nearest_vertex(md: MeshData, mesh_world, to_screen, at, radius: float):
    """(vertex index, pixel distance) of the vertex nearest a screen spot within
    radius, or (-1, inf)."""
    idx, _Vw, px = screen_candidates(md, mesh_world, to_screen, at, radius)
    if not len(idx):
        return -1, float("inf")
    d = np.linalg.norm(px - np.asarray(at, np.float64), axis=1)
    d = np.where(np.isfinite(d), d, np.inf)
    k = int(np.argmin(d))
    return (int(idx[k]), float(d[k])) if d[k] <= radius else (-1, float("inf"))


def closest_point(md: MeshData, mesh_world, x):
    """(world point, triangle) on the model nearest the world point x."""
    from scipy.spatial import cKDTree

    W = np.eye(4) if mesh_world is None else np.asarray(mesh_world, np.float64)
    x = np.asarray(x, np.float64)
    if not is_heavy(md):
        tris = md.triangles(W)
        p, k, _w, _d = raycast.closest_point_triangles(x, tris)
        return p, int(k)
    c = _cache(md)
    if "kdtree" not in c:
        c["kdtree"] = cKDTree(np.asarray(md.vertices, np.float64))
    inv = np.linalg.inv(W)
    xl = inv[:3, :3] @ x + inv[:3, 3]
    r0, _i = c["kdtree"].query(xl)
    sv = np.linalg.svd(W[:3, :3], compute_uv=False)
    reach = r0 * float(sv.max() / max(sv.min(), 1e-12)) * 1.001 + 1e-9     # a non-uniform scale bends distances
    order, starts, lo, hi, tv = tri_chunks(md)
    gap = np.linalg.norm(np.maximum(0, np.maximum(lo - xl, xl - hi)), axis=1)
    ends = np.r_[starts[1:], len(order)]
    best = None
    for k in np.nonzero(gap <= reach)[0]:
        t = tv[starts[k]:ends[k]]
        tw = t @ W[:3, :3].T + W[:3, 3]
        p, j, _w, dist = raycast.closest_point_triangles(x, tw)
        if best is None or dist < best[2]:
            best = (p, int(order[starts[k] + j]), dist)
    if best is None:                         # cannot happen with a tree hit; be safe
        p, k, _w, _d = raycast.closest_point_triangles(x, md.triangles(W))
        return p, int(k)
    return best[0], best[1]


def warm(md: MeshData) -> None:
    """Work out the chunks and polygons of a heavy model ahead of the first pick
    (run in a background thread; any part a tool needs earlier it builds itself)."""
    if not is_heavy(md):
        return
    try:
        vertex_chunks(md)
        if len(md.tris):
            tri_chunks(md)
            face_labels(md)
    except Exception:          # a warm-up must never hurt; the tools build what they need
        pass


def warm_in_background(md: MeshData) -> None:
    import threading

    if is_heavy(md) and not _cache(md).get("warming"):
        _cache(md)["warming"] = True
        threading.Thread(target=warm, args=(md,), name="heavy-model-warm", daemon=True).start()
