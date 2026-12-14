"""Wavefront OBJ and MTL reading and writing (vertices, UVs, vertex colours, materials, edges)."""
from __future__ import annotations

from pathlib import Path
import shlex

import numpy as np

from rexjaw.core.geometry.mesh import Material, MeshData

_MTL_TEX_OPTS_1 = {"-blendu", "-blendv", "-clamp", "-cc", "-imfchan", "-texres", "-bm", "-boost"}
_MTL_TEX_OPTS_2 = {"-mm"}
_MTL_TEX_OPTS_3 = {"-o", "-s", "-t"}


def _parse_map_path(spec: str, base_dirs: list[Path]) -> str:
    """Resolve the texture filename from an MTL map_Kd value, skipping map options."""
    try:
        tokens = shlex.split(spec)
    except ValueError:
        tokens = spec.split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _MTL_TEX_OPTS_1:
            i += 2
        elif tok in _MTL_TEX_OPTS_2:
            i += 3
        elif tok in _MTL_TEX_OPTS_3:
            # -o/-s/-t take 1..3 numbers
            i += 1
            for _ in range(3):
                if i < len(tokens):
                    try:
                        float(tokens[i])
                        i += 1
                        continue
                    except ValueError:
                        pass
                break
        elif tok.startswith("-"):
            i += 1
        else:
            break
    raw_name = " ".join(tokens[i:]).strip() if i < len(tokens) else spec.strip()
    if not raw_name:
        return ""
    p = Path(raw_name)
    if p.is_file():
        return str(p)
    for d in base_dirs:
        cand = d / raw_name
        if cand.is_file():
            return str(cand)
        cand_name = d / Path(raw_name.replace("\\", "/")).name
        if cand_name.is_file():
            return str(cand_name)
    return str(base_dirs[0] / raw_name) if base_dirs else raw_name


def read_mtl(path, obj_dir: Path | None = None) -> dict[str, Material]:
    """Read a Wavefront .mtl file into {material_name: Material}."""
    p = Path(path)
    if not p.is_file():
        return {}
    base_dirs = [p.parent] + ([obj_dir] if obj_dir is not None and obj_dir != p.parent else [])
    mats: dict[str, Material] = {}
    cur: Material | None = None
    has_kd: set[str] = set()
    with open(p, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.split(None, 1)
            tag = parts[0].lower()
            rest = parts[1].strip() if len(parts) > 1 else ""
            if tag == "newmtl" and rest:
                cur = mats[rest] = Material(name=rest)
            elif cur is None:
                continue
            elif tag == "kd" and rest:
                vals = [float(x) for x in rest.split()[:3]]
                if len(vals) == 3:
                    cur.kd = tuple(float(np.clip(v, 0.0, 1.0)) for v in vals)
                    has_kd.add(cur.name)
            elif tag == "d" and rest:
                cur.alpha = float(np.clip(float(rest.split()[0]), 0.0, 1.0))
            elif tag == "tr" and rest:
                cur.alpha = float(np.clip(1.0 - float(rest.split()[0]), 0.0, 1.0))
            elif tag == "map_kd" and rest:
                cur.map_kd = _parse_map_path(rest, base_dirs)
                if cur.name not in has_kd:
                    cur.kd = (1.0, 1.0, 1.0)
    return mats


def _iter_lines(path):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        pending = ""
        for raw in fh:
            line = raw.rstrip("\n").rstrip("\r")
            if line.endswith("\\"):
                pending += line[:-1] + " "
                continue
            line, pending = pending + line, ""
            line = line.split("#", 1)[0].strip()
            if line:
                yield line


def _resolve_mtl_path(obj_dir: Path, spec: str) -> Path | None:
    cand = obj_dir / spec.strip()
    if cand.is_file():
        return cand
    for tok in spec.split():
        p = obj_dir / tok
        if p.is_file():
            return p
    return None


def _idx(tok: str, count: int) -> int:
    i = int(tok)
    return i - 1 if i > 0 else count + i


def read_obj(path) -> MeshData:
    obj_path = Path(path)
    verts: list[tuple[float, float, float]] = []
    cols: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[list[tuple[int, int | None]], int | None]] = []
    polylines: list[list[int]] = []
    mtl_lib: dict[str, Material] = {}
    used_mats: dict[str, int] = {}
    mat_list: list[Material] = []
    cur_mat: int | None = None

    for line in _iter_lines(obj_path):
        head, _, rest = line.partition(" ")
        parts = line.split()
        tag = parts[0]
        if tag == "v" and len(parts) >= 4:
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            if len(parts) >= 7:
                cols.append((float(parts[4]), float(parts[5]), float(parts[6])))
        elif tag == "vt" and len(parts) >= 3:
            uvs.append((float(parts[1]), float(parts[2])))
        elif tag == "mtllib" and rest:
            mp = _resolve_mtl_path(obj_path.parent, rest)
            if mp is not None:
                mtl_lib.update(read_mtl(mp, obj_dir=obj_path.parent))
        elif tag == "usemtl" and rest:
            name = rest.strip()
            if name not in used_mats:
                used_mats[name] = len(mat_list)
                mat_list.append(mtl_lib.get(name, Material(name=name)))
            cur_mat = used_mats[name]
        elif tag == "f" and len(parts) >= 3:
            nv, nt = len(verts), len(uvs)
            corners: list[tuple[int, int | None]] = []
            for tok in parts[1:]:
                segs = tok.split("/")
                vi = _idx(segs[0], nv)
                vti = _idx(segs[1], nt) if len(segs) > 1 and segs[1] and nt else None
                corners.append((vi, vti))
            faces.append((corners, cur_mat))
        elif tag == "l" and len(parts) >= 3:
            nv = len(verts)
            idx = [_idx(t.split("/", 1)[0], nv) for t in parts[1:]]
            for a, b in zip(idx, idx[1:]):
                polylines.append([a, b])

    if not verts:
        raise ValueError(f"{path}: no vertices found")

    V = np.array(verts, np.float64)
    C = None
    if cols and len(cols) == len(verts):
        C = np.array(cols, np.float64)
        if C.max() > 1.0:
            C = C / 255.0

    any_uv = bool(uvs) and any(vti is not None for corners, _ in faces for _vi, vti in corners)
    UV = None
    if any_uv:
        # Keep original 0..N-1 slots when each vertex sees only one vt, splitting seams past N.
        first_vt: dict[int, int] = {}
        split_map: dict[tuple[int, int], int] = {}
        extra_v: list[np.ndarray] = []
        extra_uv: list[tuple[float, float]] = []
        extra_c: list[np.ndarray] = []
        base_uv = np.zeros((len(V), 2), np.float64)
        polys: list[list[int]] = []
        poly_mats: list[int | None] = []
        for corners, m_idx in faces:
            poly = []
            for vi, vti in corners:
                if vti is None:
                    poly.append(vi)
                elif vi not in first_vt or first_vt[vi] == vti:
                    first_vt[vi] = vti
                    base_uv[vi] = uvs[vti]
                    poly.append(vi)
                elif (vi, vti) in split_map:
                    poly.append(split_map[(vi, vti)])
                else:
                    new_i = len(V) + len(extra_v)
                    split_map[(vi, vti)] = new_i
                    extra_v.append(V[vi])
                    extra_uv.append(uvs[vti])
                    if C is not None:
                        extra_c.append(C[vi])
                    poly.append(new_i)
            polys.append(poly)
            poly_mats.append(m_idx)
        for line_pair in polylines:
            polys.append(line_pair)
            poly_mats.append(None)
        if extra_v:
            V = np.vstack([V, np.array(extra_v, np.float64)])
            UV = np.vstack([base_uv, np.array(extra_uv, np.float64)])
            if C is not None:
                C = np.vstack([C, np.array(extra_c, np.float64)])
        else:
            UV = base_uv
    else:
        polys = [[vi for vi, _ in corners] for corners, _ in faces] + polylines
        poly_mats = [m_idx for _c, m_idx in faces] + [None] * len(polylines)

    md = MeshData.from_polygons(V, polys, obj_path.stem)
    md.uv = UV
    md.colors = C
    if mat_list:
        tri_mats: list[int] = []
        for poly, m_idx in zip(polys, poly_mats):
            ntri = max(0, len(poly) - 2) if len(poly) >= 3 else 0
            tri_mats.extend([-1 if m_idx is None else m_idx] * ntri)
        md.materials = mat_list
        if len(tri_mats) == len(md.tris) and any(i >= 0 for i in tri_mats):
            md.tri_material = np.array(tri_mats, np.int64)
    return md


def write_obj(path, mesh: MeshData, polygons: list[list[int]] | None = None) -> None:
    """Write vertices and faces (the given polygons, else the triangles)."""
    faces = polygons if polygons is not None else mesh.tris.tolist()
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# RexJaw Tracker\n")
        if mesh.name:
            fh.write(f"o {mesh.name}\n")
        has_c = mesh.colors is not None and len(mesh.colors) == len(mesh.vertices)
        for i, (x, y, z) in enumerate(mesh.vertices):
            if has_c:
                r, g, b = mesh.colors[i][:3]
                fh.write(f"v {x:.9g} {y:.9g} {z:.9g} {r:.6g} {g:.6g} {b:.6g}\n")
            else:
                fh.write(f"v {x:.9g} {y:.9g} {z:.9g}\n")
        has_uv = mesh.uv is not None and len(mesh.uv) == len(mesh.vertices)
        if has_uv:
            for u, v in mesh.uv:
                fh.write(f"vt {u:.9g} {v:.9g}\n")
        for f in faces:
            if has_uv:
                fh.write("f " + " ".join(f"{int(i) + 1}/{int(i) + 1}" for i in f) + "\n")
            else:
                fh.write("f " + " ".join(str(int(i) + 1) for i in f) + "\n")
