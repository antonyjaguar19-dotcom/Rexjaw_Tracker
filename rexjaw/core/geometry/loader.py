"""Mesh geometry for a Mesh node: primitives, built-from-points meshes and files.

``mesh_data(project, mesh)`` returns the node's MeshData in mesh-local space.
File meshes are cached by (path, modification time), in memory and, for big
scans, as a binary copy in the config folder (``mesh_cache``) so the next
open of the same file takes a moment instead of a minute. Imported files are read
as centimetres (OBJ and Alembic as stored, FBX via UnitScaleFactor) and scaled
to the project's units when ``Mesh.params["unit_scale"]`` is absent.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from rexjaw.core.geometry.mesh import MeshData, make_primitive

FILE_TYPES = {".obj": "OBJ", ".abc": "Alembic", ".fbx": "FBX", ".ply": "PLY", ".xyz": "XYZ points",
              ".pts": "PTS points"}
_cache: dict[tuple[str, float], MeshData] = {}
_scaled: dict[tuple[int, float], MeshData] = {}
DISK_CACHE_MB = 8          # files bigger than this keep a binary copy
DISK_CACHE_KEEP = 12       # newest copies kept


def read_file(path) -> MeshData:
    ext = Path(path).suffix.lower()
    if ext == ".obj":
        from rexjaw.core.geometry.io_obj import read_obj
        from rexjaw.core.geometry.io_scan import read_obj_fast

        try:
            fast = read_obj_fast(path)
        except (ValueError, MemoryError):
            fast = None
        return fast if fast is not None else read_obj(path)
    if ext == ".ply":
        from rexjaw.core.geometry.io_scan import read_ply
        return read_ply(path)
    if ext in (".xyz", ".pts"):
        from rexjaw.core.geometry.io_scan import read_points_text
        return read_points_text(path)
    if ext == ".fbx":
        from rexjaw.core.geometry.io_fbx import read_fbx
        return read_fbx(path)
    if ext == ".abc":
        from rexjaw.core.geometry.io_abc import read_abc
        return read_abc(path)
    raise ValueError(f"unsupported geometry file type {ext!r} (use OBJ, Alembic or FBX)")


def _disk_path(p: str, mtime: float, size: int) -> Path:
    import hashlib

    from rexjaw.core.config import config_dir

    h = hashlib.sha1(f"{os.path.abspath(p)}|{mtime}|{size}".encode()).hexdigest()[:20]
    return config_dir() / "mesh_cache" / f"{h}.npz"


def _disk_read(f: Path, name: str) -> MeshData | None:
    try:
        with np.load(f, allow_pickle=False) as z:
            uv = z["uv"] if "uv" in z.files else None
            col = z["colors"] if "colors" in z.files else None
            return MeshData(z["vertices"], z["tris"], z["edges"], name, uv=uv, colors=col)
    except (OSError, ValueError, KeyError):
        return None


def _disk_write(f: Path, m: MeshData) -> None:
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.stem + ".tmp.npz")
        arrays = {"vertices": m.vertices, "tris": m.tris, "edges": m.edges}
        if m.uv is not None:
            arrays["uv"] = m.uv
        if m.colors is not None:
            arrays["colors"] = m.colors
        np.savez(tmp, **arrays)
        os.replace(tmp, f)
        old = sorted(f.parent.glob("*.npz"), key=lambda q: q.stat().st_mtime, reverse=True)
        for q in old[DISK_CACHE_KEEP:]:
            q.unlink(missing_ok=True)
    except OSError:
        pass


def load_file(path) -> MeshData:
    p = str(Path(path))
    st = os.stat(p)
    key = (p, st.st_mtime)
    m = _cache.get(key)
    if m is None:
        big = st.st_size > DISK_CACHE_MB * 1024 * 1024
        f = _disk_path(p, st.st_mtime, st.st_size) if big else None
        m = _disk_read(f, Path(p).stem) if f is not None and f.exists() else None
        if m is None:
            m = read_file(p)
            if f is not None and not m.parts and not m.materials:
                _disk_write(f, m)
        for k in [k for k in _cache if k[0] == p]:      # an older version of the file
            del _cache[k]
        _cache[key] = m
    return m


def is_sequence(src: str) -> bool:
    """A file sequence: '#' stands for the frame number's digits (OBJ Sequence)."""
    return "#" in src.replace("\\", "/").rsplit("/", 1)[-1]


def sequence_file(src: str, frame: float, params=None) -> str:
    """The file of a sequence for a frame (the nearest file that exists when
    the frame is outside it); `params["seq_offset"]` shifts the numbering."""
    if not is_sequence(src):
        return src
    import os
    import re

    head, tail = src.replace("\\", "/").rsplit("/", 1) if "/" in src.replace("\\", "/") else ("", src)
    m = re.search(r"#+", tail)
    pad = len(m.group(0))
    n = int(round(frame)) + int((params or {}).get("seq_offset", 0))

    def name(k):
        return (head + "/" if head else "") + tail[:m.start()] + str(k).zfill(pad) + tail[m.end():]
    if os.path.exists(name(n)):
        return name(n)
    rx = re.compile(re.escape(tail[:m.start()]) + r"(\d+)" + re.escape(tail[m.end():]) + "$")
    try:
        have = sorted(int(mm.group(1)) for f in os.listdir(head or ".") if (mm := rx.match(f)))
    except OSError:
        have = []
    if not have:
        return name(n)
    return name(min(have, key=lambda k: abs(k - n)))


def mesh_data(project, mesh, frame: float = 0.0) -> MeshData:
    src = mesh.source or ""
    if src.startswith("primitive:"):
        return make_primitive(src.split(":", 1)[1], mesh.params)
    if src.startswith("points:"):
        from rexjaw.core.geometry.build import points_mesh
        return points_mesh(project, src, frame, (mesh.geometry or {}).get("removed"))
    if src.startswith("inline:"):
        return inline_data(mesh)
    if src.startswith("geo:"):
        from rexjaw.core.geometry.geo import geo_mesh
        return geo_mesh(project, mesh, frame)
    m = load_file(sequence_file(src, frame, mesh.params))
    s = float(mesh.params.get("unit_scale", 1.0))
    if s != 1.0:
        # one scaled copy per file version: a lidar scan keeps its picking tables (heavy.py)
        key = (id(m), s)
        hit = _scaled.get(key)
        if hit is None:
            import weakref

            hit = MeshData(m.vertices * s, m.tris, m.edges, m.name, uv=m.uv, parts=list(m.parts),
                           colors=m.colors, materials=list(m.materials), tri_material=m.tri_material)
            _scaled[key] = hit
            weakref.finalize(m, _scaled.pop, key, None)
        m = hit
    return m


_inline: dict[int, tuple[dict, MeshData]] = {}


def inline_data(mesh) -> MeshData:
    """MeshData of a model whose vertices are kept in the project (Mesh.geometry)."""
    g = mesh.geometry or {}
    hit = _inline.get(id(g))
    if hit is not None and hit[0] is g:
        return hit[1]
    v = np.asarray(g.get("v", []), np.float64).reshape(-1, 3)
    t = np.asarray(g.get("t", []), np.int64).reshape(-1, 3)
    e = np.asarray(g.get("e", []), np.int64).reshape(-1, 2)
    uv = np.asarray(g["uv"], np.float64).reshape(-1, 2) if g.get("uv") else None
    col = np.asarray(g["c"], np.float64).reshape(-1, 3) if g.get("c") else None
    m = MeshData(v, t, e, mesh.name, uv=uv if uv is not None and len(uv) == len(v) else None,
                 colors=col if col is not None and len(col) == len(v) else None)
    if len(_inline) > 256:
        _inline.clear()
    _inline[id(g)] = (g, m)
    return m


def geometry_of(data: MeshData) -> dict:
    """Mesh.geometry for MeshData (the inverse of inline_data)."""
    g = {"v": np.asarray(data.vertices, float).round(9).tolist(),
         "t": np.asarray(data.tris, int).tolist(), "e": np.asarray(data.edges, int).tolist()}
    if data.uv is not None and len(data.uv) == len(data.vertices):
        g["uv"] = np.asarray(data.uv, float).round(7).tolist()
    if data.colors is not None and len(data.colors) == len(data.vertices):
        g["c"] = np.asarray(data.colors, float).round(5).tolist()
    return g


def try_mesh_data(project, mesh, frame: float = 0.0) -> MeshData | None:
    try:
        return mesh_data(project, mesh, frame)
    except Exception:
        return None


def empty() -> MeshData:
    return MeshData(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2), np.int64))
