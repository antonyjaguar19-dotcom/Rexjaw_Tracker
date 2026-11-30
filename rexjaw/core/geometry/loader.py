"""Mesh geometry for a Mesh node: primitives, built-from-points meshes and files.

``mesh_data(project, mesh)`` returns the node's MeshData in mesh-local space.
File meshes are cached by (path, modification time). Imported files are read
as centimetres (OBJ and Alembic as stored, FBX via UnitScaleFactor) and scaled
to the project's units when ``Mesh.params["unit_scale"]`` is absent.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from rexjaw.core.geometry.mesh import MeshData, make_primitive

FILE_TYPES = {".obj": "OBJ", ".abc": "Alembic", ".fbx": "FBX"}
_cache: dict[tuple[str, float], MeshData] = {}


def read_file(path) -> MeshData:
    ext = Path(path).suffix.lower()
    if ext == ".obj":
        from rexjaw.core.geometry.io_obj import read_obj
        return read_obj(path)
    if ext == ".fbx":
        from rexjaw.core.geometry.io_fbx import read_fbx
        return read_fbx(path)
    if ext == ".abc":
        from rexjaw.core.geometry.io_abc import read_abc
        return read_abc(path)
    raise ValueError(f"unsupported geometry file type {ext!r} (use OBJ, Alembic or FBX)")


def load_file(path) -> MeshData:
    p = str(Path(path))
    key = (p, os.path.getmtime(p))
    m = _cache.get(key)
    if m is None:
        m = read_file(p)
        _cache[key] = m
    return m


def mesh_data(project, mesh, frame: float = 0.0) -> MeshData:
    src = mesh.source or ""
    if src.startswith("primitive:"):
        return make_primitive(src.split(":", 1)[1], mesh.params)
    if src.startswith("points:"):
        from rexjaw.core.geometry.build import points_mesh
        return points_mesh(project, src, frame)
    m = load_file(src)
    s = float(mesh.params.get("unit_scale", 1.0))
    if s != 1.0:
        m = MeshData(m.vertices * s, m.tris, m.edges, m.name)
    return m


def try_mesh_data(project, mesh, frame: float = 0.0) -> MeshData | None:
    try:
        return mesh_data(project, mesh, frame)
    except Exception:
        return None


def empty() -> MeshData:
    return MeshData(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2), np.int64))
