"""Triangle meshes and the built-in primitives. No Qt.

A MeshData keeps the original polygons' outline edges for wireframe drawing
(so a quad shows four edges, not its triangulation diagonal) and a triangle
list for shading, picking and ray casting. Vertices are in mesh-local space;
``rexjaw.core.geometry.xform.mesh_to_world`` places them in the scene.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PRIMITIVES = ("plane", "cube", "cylinder", "sphere", "cone")

# Default primitive sizes in scene units (cm by default) and their editable
# parameters, in the order the Geometry panel shows them.
PRIMITIVE_PARAMS: dict[str, dict[str, float]] = {
    "plane": {"width": 100.0, "depth": 100.0, "divisions": 1},
    "cube": {"size_x": 100.0, "size_y": 100.0, "size_z": 100.0},
    "cylinder": {"radius": 50.0, "height": 100.0, "segments": 24},
    "cone": {"radius": 50.0, "height": 100.0, "segments": 24},
    "sphere": {"radius": 50.0, "segments": 24, "rings": 12},
}
INT_PARAMS = {"divisions", "segments", "rings"}


@dataclass
class Material:
    name: str = ""
    kd: tuple[float, float, float] = (0.8, 0.8, 0.8)   # diffuse RGB 0..1
    alpha: float = 1.0                                 # opacity 0..1 (d / 1-Tr)
    map_kd: str = ""                                   # resolved diffuse texture file path


@dataclass
class MeshData:
    vertices: np.ndarray                      # (N, 3) float64, mesh-local
    tris: np.ndarray                          # (M, 3) int
    edges: np.ndarray                         # (K, 2) int, polygon outlines (unique)
    name: str = ""
    uv: np.ndarray | None = None
    parts: list[str] = field(default_factory=list)
    colors: np.ndarray | None = None          # (N, 3) per vertex colours 0..1 (OBJ "v x y z r g b")
    materials: list[Material] = field(default_factory=list)
    tri_material: np.ndarray | None = None    # (M,) int index into `materials`, or None

    @classmethod
    def from_polygons(cls, vertices, polygons, name: str = "") -> "MeshData":
        v = np.asarray(vertices, np.float64).reshape(-1, 3)
        tris, edges = [], set()
        for poly in polygons:
            poly = [int(i) for i in poly]
            if len(poly) < 2:
                continue
            for a, b in zip(poly, poly[1:] + poly[:1]):
                if a != b:
                    edges.add((min(a, b), max(a, b)))
            for k in range(1, len(poly) - 1):  # fan; fine for the convex faces we meet
                tris.append((poly[0], poly[k], poly[k + 1]))
        t = np.array(tris, np.int64).reshape(-1, 3)
        e = np.array(sorted(edges), np.int64).reshape(-1, 2)
        if len(v) and (len(t) and (t.max() >= len(v) or t.min() < 0)):
            raise ValueError("face index out of range")
        return cls(v, t, e, name)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.vertices):
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(0), self.vertices.max(0)

    def triangles(self, m: np.ndarray | None = None) -> np.ndarray:
        """(M, 3, 3) triangle corners, transformed by the 4x4 m if given."""
        v = self.vertices if m is None else self.vertices @ m[:3, :3].T + m[:3, 3]
        return v[self.tris]

    def vertex_normals(self, m: np.ndarray | None = None) -> np.ndarray:
        v = self.vertices if m is None else self.vertices @ m[:3, :3].T + m[:3, 3]
        n = np.zeros_like(v)
        if len(self.tris):
            a, b, c = v[self.tris[:, 0]], v[self.tris[:, 1]], v[self.tris[:, 2]]
            fn = np.cross(b - a, c - a)
            for k in range(3):
                np.add.at(n, self.tris[:, k], fn)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.where(ln > 0, ln, 1)

    @staticmethod
    def merge(meshes: list["MeshData"], name: str = "") -> "MeshData":
        vs, ts, es, off = [], [], [], 0
        for m in meshes:
            vs.append(m.vertices)
            ts.append(m.tris + off)
            es.append(m.edges + off)
            off += len(m.vertices)
        if not vs:
            return MeshData(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2), np.int64), name)
        return MeshData(np.concatenate(vs), np.concatenate(ts), np.concatenate(es), name,
                        parts=[m.name for m in meshes])


def primitive_params(kind: str, params: dict | None = None) -> dict[str, float]:
    out = dict(PRIMITIVE_PARAMS.get(kind, {}))
    for k, v in (params or {}).items():
        if k in out:
            out[k] = float(v)
    for k in INT_PARAMS & out.keys():
        out[k] = max(1, int(round(out[k])))
    return out


def make_primitive(kind: str, params: dict | None = None) -> MeshData:
    """Plane in XZ (normal +Y), cube, Y-axis cylinder and sphere, centred on the origin.

    Cube vertex order (for lineup by vertex index), with half sizes hx, hy, hz:
    0 (-,-,-) 1 (+,-,-) 2 (+,+,-) 3 (-,+,-) 4 (-,-,+) 5 (+,-,+) 6 (+,+,+) 7 (-,+,+).
    """
    p = primitive_params(kind, params)
    if kind == "plane":
        n = int(p["divisions"])
        xs = np.linspace(-p["width"] / 2, p["width"] / 2, n + 1)
        zs = np.linspace(-p["depth"] / 2, p["depth"] / 2, n + 1)
        v = np.array([(x, 0.0, z) for z in zs for x in xs])
        polys = []
        for j in range(n):
            for i in range(n):
                a = j * (n + 1) + i
                polys.append([a, a + (n + 1), a + (n + 1) + 1, a + 1])  # CCW seen from +Y
        return MeshData.from_polygons(v, polys, "plane")
    if kind == "cube":
        hx, hy, hz = p["size_x"] / 2, p["size_y"] / 2, p["size_z"] / 2
        v = np.array([(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
                      (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)])
        polys = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [3, 7, 6, 2], [0, 4, 7, 3], [1, 2, 6, 5]]
        return MeshData.from_polygons(v, polys, "cube")
    if kind == "cylinder":
        n, r, h = int(max(3, p["segments"])), p["radius"], p["height"] / 2
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([r * np.cos(a), np.zeros(n), -r * np.sin(a)], 1)
        v = np.concatenate([ring + (0, -h, 0), ring + (0, h, 0)])
        polys = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
        polys.append(list(range(n))[::-1])              # bottom, facing -Y
        polys.append([n + i for i in range(n)])          # top, facing +Y
        return MeshData.from_polygons(v, polys, "cylinder")
    if kind == "sphere":
        seg, rings, r = int(max(3, p["segments"])), int(max(2, p["rings"])), p["radius"]
        verts = [(0.0, r, 0.0)]
        for j in range(1, rings):
            th = np.pi * j / rings
            for i in range(seg):
                ph = 2 * np.pi * i / seg
                verts.append((r * np.sin(th) * np.cos(ph), r * np.cos(th), -r * np.sin(th) * np.sin(ph)))
        verts.append((0.0, -r, 0.0))
        bottom = len(verts) - 1
        polys = []
        ring = lambda j, i: 1 + (j - 1) * seg + (i % seg)  # noqa: E731
        for i in range(seg):
            polys.append([0, ring(1, i), ring(1, i + 1)])
        for j in range(1, rings - 1):
            for i in range(seg):
                polys.append([ring(j, i), ring(j + 1, i), ring(j + 1, i + 1), ring(j, i + 1)])
        for i in range(seg):
            polys.append([ring(rings - 1, i), bottom, ring(rings - 1, i + 1)])
        return MeshData.from_polygons(np.array(verts), polys, "sphere")
    if kind == "cone":
        n, r, h = int(max(3, p["segments"])), p["radius"], p["height"] / 2
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.stack([r * np.cos(a), np.full(n, -h), -r * np.sin(a)], 1)
        v = np.concatenate([ring, [(0.0, h, 0.0)]])
        polys = [[i, (i + 1) % n, n] for i in range(n)]
        polys.append(list(range(n))[::-1])              # bottom, facing -Y
        return MeshData.from_polygons(v, polys, "cone")
    raise ValueError(f"unknown primitive {kind!r}; choose one of {PRIMITIVES}")
