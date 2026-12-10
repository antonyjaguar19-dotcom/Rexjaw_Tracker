"""Wavefront OBJ reading and writing (geometry only: v, vt, f, o/g names)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rexjaw.core.geometry.mesh import MeshData


def read_obj(path) -> MeshData:
    verts: list[tuple[float, float, float]] = []
    cols: list[tuple[float, float, float]] = []
    polys: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        pending = ""
        for raw in fh:
            line = raw.rstrip("\n").rstrip("\r")
            if line.endswith("\\"):  # line continuation
                pending += line[:-1] + " "
                continue
            line, pending = pending + line, ""
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split()
            tag = parts[0]
            if tag == "v" and len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                if len(parts) >= 7:                  # vertex colours after the position
                    cols.append((float(parts[4]), float(parts[5]), float(parts[6])))
            elif tag == "f" and len(parts) >= 3:
                face = []
                n = len(verts)
                for tok in parts[1:]:
                    i = int(tok.split("/", 1)[0])
                    face.append(i - 1 if i > 0 else n + i)
                polys.append(face)
            elif tag == "l" and len(parts) >= 3:
                n = len(verts)
                idx = [int(t.split("/", 1)[0]) for t in parts[1:]]
                idx = [i - 1 if i > 0 else n + i for i in idx]
                for a, b in zip(idx, idx[1:]):
                    polys.append([a, b])
    if not verts:
        raise ValueError(f"{path}: no vertices found")
    md = MeshData.from_polygons(np.array(verts), polys, Path(path).stem)
    if cols and len(cols) == len(verts):
        c = np.array(cols, np.float64)
        md.colors = c / 255.0 if c.max() > 1.0 else c
    return md


def write_obj(path, mesh: MeshData, polygons: list[list[int]] | None = None) -> None:
    """Write vertices and faces (the given polygons, else the triangles)."""
    faces = polygons if polygons is not None else mesh.tris.tolist()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# RexJaw Tracker\n")
        if mesh.name:
            fh.write(f"o {mesh.name}\n")
        for x, y, z in mesh.vertices:
            fh.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        for f in faces:
            fh.write("f " + " ".join(str(int(i) + 1) for i in f) + "\n")
