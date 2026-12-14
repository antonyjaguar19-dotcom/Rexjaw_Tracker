"""Fast reading of big scans: OBJ without a Python loop per line, PLY (binary
and ASCII, meshes and point clouds) and XYZ / PTS point clouds. No Qt.

``read_obj_fast`` handles the OBJ files lidar and photogrammetry tools write
(``v`` lines, ``f`` lines with any ``v/vt/vn`` tokens, positive indices); it
returns None for anything else (negative indices, ``l`` lines ...), and the
plain reader takes over.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from rexjaw.core.geometry.mesh import MeshData

_SLASH = re.compile(rb"/[^\s]*")


def from_faces(vertices: np.ndarray, groups: list[np.ndarray], name: str = "") -> MeshData:
    """MeshData from polygons given as (P, k) index arrays, one array per corner
    count k: fan triangles and unique outline edges, all vectorised."""
    V = np.asarray(vertices, np.float64).reshape(-1, 3)
    tris, edges = [], []
    for F in groups:
        F = np.asarray(F, np.int64)
        if not len(F):
            continue
        k = F.shape[1]
        if k >= 3:          # fan, polygon by polygon
            tris.append(np.stack([F[:, [0, j, j + 1]] for j in range(1, k - 1)], 1).reshape(-1, 3))
        if k >= 2:
            ring = np.stack([F, np.roll(F, -1, 1)], 2).reshape(-1, 2) if k > 2 else F
            edges.append(ring)
    T = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
    E = np.concatenate(edges) if edges else np.zeros((0, 2), np.int64)
    if len(T) and (T.max() >= len(V) or T.min() < 0):
        raise ValueError("face index out of range")
    if len(E):
        E = np.sort(E, 1)
        E = E[E[:, 0] != E[:, 1]]
        n = np.int64(max(len(V), 1))
        key = np.unique(E[:, 0] * n + E[:, 1])                # 1-D unique: much faster than rows
        E = np.stack([key // n, key % n], 1)
    return MeshData(V, T, E, name)


def _parse(text: bytes, dtype, cols: int) -> np.ndarray:
    """Numbers of a whitespace separated text."""
    a = np.array(text.split(), dtype)
    if a.size % cols:
        raise ValueError("ragged rows")
    return a.reshape(-1, cols)


def read_obj_fast(path) -> MeshData | None:
    raw = Path(path).read_bytes()
    if (b"\\\n" in raw or b"\nl " in raw or b"\nvt " in raw or raw.startswith(b"vt ")
            or b"mtllib" in raw or b"usemtl" in raw):
        return None                                  # UVs / materials / line continuations: plain reader
    lines = raw.split(b"\n")
    vl = [ln[2:] for ln in lines if ln.startswith(b"v ")]
    if not vl:
        return None
    for ln in vl[:16]:
        if len(ln.split(b"#", 1)[0].split()) >= 6:
            return None                              # per-vertex colours: plain reader
    try:
        if all(ln.count(b" ") == 2 and b"#" not in ln for ln in vl[:1000]):
            V = _parse(b" ".join(vl), np.float64, 3)                           # plain "x y z"
        else:                                        # comments: first three only
            first3 = [ln.split(b"#", 1)[0].split() for ln in vl]
            if any(len(parts) >= 6 for parts in first3):
                return None                          # per-vertex colours anywhere in file
            V = _parse(b" ".join(b" ".join(parts[:3]) for parts in first3), np.float64, 3)
        if len(V) != len(vl):
            return None
    except ValueError:
        return None
    fl = [ln[2:] for ln in lines if ln.startswith(b"f ")]
    groups = []
    if fl:
        counts = np.fromiter((len(x.split()) for x in fl), np.int64, len(fl))
        for k in np.unique(counts):
            sel = fl if len(np.unique(counts)) == 1 else [fl[i] for i in np.nonzero(counts == k)[0]]
            text = b" ".join(sel)
            if b"/" in text:
                text = _SLASH.sub(b"", text)
            try:
                F = _parse(text, np.int64, int(k))
            except ValueError:
                return None
            if len(F) != len(sel):
                return None
            if F.min() < 1:
                return None                          # relative (negative) indices
            groups.append(F - 1)
    return from_faces(V, groups, Path(path).stem)


# ------------------------------------------------------------------------ PLY

_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
              "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
              "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply(path) -> MeshData:
    raw = Path(path).read_bytes()
    end = raw.find(b"end_header")
    if not raw.startswith(b"ply") or end < 0:
        raise ValueError(f"{path}: not a PLY file")
    body = raw[raw.index(b"\n", end) + 1:]
    fmt, elements = "", []
    for line in raw[:end].decode("ascii", "replace").splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "format":
            fmt = t[1]
        elif t[0] == "element":
            elements.append([t[1], int(t[2]), []])
        elif t[0] == "property" and elements:
            elements[-1][2].append(t[1:])
    V = np.zeros((0, 3))
    C = None
    faces: list[np.ndarray] = []
    if fmt == "ascii":
        rows = body.split(b"\n")
        at = 0
        for name, count, props in elements:
            chunk = rows[at:at + count]
            at += count
            if name == "vertex":
                names = [p[-1] for p in props]
                A = np.array(b" ".join(chunk).split(), np.float64).reshape(count, -1)
                V = A[:, [names.index("x"), names.index("y"), names.index("z")]]
                if all(c in names for c in ("red", "green", "blue")):
                    C = A[:, [names.index("red"), names.index("green"), names.index("blue")]]
                    if len(C) and C.max() > 1.0:
                        C = C / 255.0
            elif name == "face" and count:
                k = np.array([int(r.split(None, 1)[0]) for r in chunk])
                for n in np.unique(k):
                    sel = [chunk[i] for i in np.nonzero(k == n)[0]]
                    F = np.array(b" ".join(sel).split(), np.int64).reshape(len(sel), -1)[:, 1:1 + n]
                    faces.append(F)
        md = from_faces(V, faces, Path(path).stem)
        md.colors = C
        return md
    if fmt not in ("binary_little_endian", "binary_big_endian"):
        raise ValueError(f"{path}: PLY format {fmt!r} is not supported")
    e = "<" if fmt == "binary_little_endian" else ">"
    pos = 0
    for name, count, props in elements:
        if any(p[0] == "list" for p in props):
            lst = next(p for p in props if p[0] == "list")
            ct, it = e + _PLY_TYPES[lst[1]], e + _PLY_TYPES[lst[2]]
            others = [p for p in props if p[0] != "list"]
            if len(props) == 1:
                # usual case: every face has the same corner count -> one structured read
                n0 = int(np.frombuffer(body, ct, 1, pos)[0]) if count else 0
                dt = np.dtype([("n", ct), ("i", it, (n0,))])
                rec = np.frombuffer(body, dt, count, pos) if count else np.zeros(0, dt)
                if count and np.all(rec["n"] == n0):
                    pos += dt.itemsize * count
                    if name == "face":
                        faces.append(rec["i"].astype(np.int64))
                    continue
            # mixed corner counts (or extra properties): walk the records
            isz, csz = np.dtype(it).itemsize, np.dtype(ct).itemsize
            osz = sum(np.dtype(e + _PLY_TYPES[p[0]]).itemsize for p in others)
            out: dict[int, list] = {}
            for _ in range(count):
                n = int(np.frombuffer(body, ct, 1, pos)[0])
                idx = np.frombuffer(body, it, n, pos + csz)
                pos += csz + n * isz + osz
                out.setdefault(n, []).append(idx)
            if name == "face":
                faces += [np.array(v, np.int64) for v in out.values()]
            continue
        dt = np.dtype([(p[-1], e + _PLY_TYPES[p[0]]) for p in props])
        rec = np.frombuffer(body, dt, count, pos)
        pos += dt.itemsize * count
        if name == "vertex":
            V = np.stack([rec["x"], rec["y"], rec["z"]], 1).astype(np.float64)
            vfields = rec.dtype.names or ()
            if all(c in vfields for c in ("red", "green", "blue")):
                C = np.stack([rec["red"], rec["green"], rec["blue"]], 1).astype(np.float64)
                if len(C) and C.max() > 1.0:
                    C = C / 255.0
    md = from_faces(V, faces, Path(path).stem)
    md.colors = C
    return md


# ------------------------------------------------------------------- XYZ/PTS


def read_points_text(path) -> MeshData:
    """XYZ / PTS / TXT point clouds: the first three numbers of each line (a PTS
    count line is skipped)."""
    lines = [ln for ln in Path(path).read_bytes().split(b"\n") if ln.strip() and not ln.lstrip().startswith(b"#")]
    if lines and len(lines[0].split()) == 1:
        lines = lines[1:]                            # PTS: the point count
    rows = [b" ".join(ln.replace(b",", b" ").split()[:3]) for ln in lines]
    V = np.array(b" ".join(rows).split(), np.float64).reshape(-1, 3)
    return MeshData(V, np.zeros((0, 3), np.int64), np.zeros((0, 2), np.int64), Path(path).stem)
