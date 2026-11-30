"""FBX mesh import, binary and ASCII, without the Autodesk SDK. No Qt.

Written from the publicly documented FBX node-record layout. Reads every
``Geometry`` of class "Mesh" (``Vertices`` + ``PolygonVertexIndex``, where a
negative index ``-(i+1)`` closes a polygon), places it with its Model's
``Lcl Translation / Rotation / Scaling`` (rotation order XYZ, the FBX default;
parent models are followed through the ``Connections`` section) and merges
the parts. Units are taken as stored (FBX files are usually centimetres) and
scaled by ``GlobalSettings.UnitScaleFactor`` / 1 so 1 unit = 1 cm.
Not read: animation, skinning, NURBS, pivots/pre-rotations beyond Lcl values.
"""
from __future__ import annotations

import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rexjaw.core.geometry.mesh import MeshData

_MAGIC = b"Kaydara FBX Binary  \x00"


@dataclass
class FbxNode:
    name: str
    props: list = field(default_factory=list)
    children: list["FbxNode"] = field(default_factory=list)

    def find(self, name: str) -> "FbxNode | None":
        for c in self.children:
            if c.name == name:
                return c
        return None

    def find_all(self, name: str) -> list["FbxNode"]:
        return [c for c in self.children if c.name == name]


# ---------------------------------------------------------------------- binary


def _read_binary(data: bytes) -> FbxNode:
    version = struct.unpack_from("<I", data, 23)[0]
    wide = version >= 7500
    pos = 27
    root = FbxNode("")

    def read_props(p: int, n: int) -> tuple[list, int]:
        out = []
        for _ in range(n):
            t = chr(data[p])
            p += 1
            if t == "Y":
                out.append(struct.unpack_from("<h", data, p)[0]); p += 2
            elif t == "C":
                out.append(bool(data[p])); p += 1
            elif t == "I":
                out.append(struct.unpack_from("<i", data, p)[0]); p += 4
            elif t == "F":
                out.append(struct.unpack_from("<f", data, p)[0]); p += 4
            elif t == "D":
                out.append(struct.unpack_from("<d", data, p)[0]); p += 8
            elif t == "L":
                out.append(struct.unpack_from("<q", data, p)[0]); p += 8
            elif t in "fdlib":
                length, enc, clen = struct.unpack_from("<III", data, p)
                p += 12
                raw = data[p:p + clen]
                p += clen
                if enc == 1:
                    raw = zlib.decompress(raw)
                dt = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "u1"}[t]
                out.append(np.frombuffer(raw, dt, count=length).copy())
            elif t in "SR":
                ln = struct.unpack_from("<I", data, p)[0]
                p += 4
                raw = data[p:p + ln]
                p += ln
                out.append(raw.decode("utf-8", "replace") if t == "S" else raw)
            else:
                raise ValueError(f"FBX: unknown property type {t!r}")
        return out, p

    def read_node(p: int) -> tuple[FbxNode | None, int]:
        if wide:
            end, nprops, _plen = struct.unpack_from("<QQQ", data, p)
            p += 24
        else:
            end, nprops, _plen = struct.unpack_from("<III", data, p)
            p += 12
        nlen = data[p]
        p += 1
        if end == 0:
            return None, p
        name = data[p:p + nlen].decode("ascii", "replace")
        p += nlen
        props, p = read_props(p, nprops)
        node = FbxNode(name, props)
        while p < end:
            child, p = read_node(p)
            if child is None:
                break
            node.children.append(child)
        return node, end

    while pos < len(data) - 13:
        node, pos = read_node(pos)
        if node is None:
            break
        root.children.append(node)
    return root


# ----------------------------------------------------------------------- ASCII

_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|;[^\n]*|[A-Za-z_][\w|\-]*:|\*\d+|[{},]|[^\s{},"]+')


def _read_ascii(text: str) -> FbxNode:
    toks = [t for t in _TOKEN.findall(text) if not t.startswith(";")]
    root = FbxNode("")
    stack = [root]
    i, n = 0, len(toks)

    def value(t: str):
        if t.startswith('"'):
            return t[1:-1]
        try:
            return int(t)
        except ValueError:
            try:
                return float(t)
            except ValueError:
                return t

    while i < n:
        t = toks[i]
        if t == "}":
            if len(stack) > 1:
                stack.pop()
            i += 1
            continue
        if t.endswith(":") and not t.startswith('"'):
            node = FbxNode(t[:-1])
            stack[-1].children.append(node)
            i += 1
            # properties until a newline-free sentinel: next key, '{' or '}'
            while i < n:
                t = toks[i]
                if t == "{":
                    stack.append(node)
                    i += 1
                    break
                if t == "}" or (t.endswith(":") and not t.startswith('"')):
                    break
                if t == ",":
                    i += 1
                    continue
                if t.startswith("*"):  # array: *N { a: v, v, ... }
                    i += 1
                    if i < n and toks[i] == "{":
                        i += 1
                        vals = []
                        if i < n and toks[i] == "a:":
                            i += 1
                        while i < n and toks[i] != "}":
                            if toks[i] != ",":
                                vals.append(float(toks[i]))
                            i += 1
                        i += 1
                        node.props.append(np.array(vals))
                    continue
                node.props.append(value(t))
                i += 1
            continue
        i += 1
    return root


# ---------------------------------------------------------------- extraction


def _nums(node: FbxNode | None) -> np.ndarray:
    if node is None:
        return np.zeros(0)
    parts = []
    for p in node.props:
        if isinstance(p, np.ndarray):
            parts.append(p.astype(np.float64))
        elif isinstance(p, (int, float)) and not isinstance(p, bool):
            parts.append(np.array([float(p)]))
    return np.concatenate(parts) if parts else np.zeros(0)


def _p70(node: FbxNode | None) -> dict[str, list]:
    out = {}
    if node is None:
        return out
    holder = node.find("Properties70") or node.find("Properties60")
    if holder is None:
        return out
    for p in holder.children:
        if p.props and isinstance(p.props[0], str):
            out[p.props[0]] = p.props[1:]
    return out


def _vec(props: dict, key: str, default) -> np.ndarray:
    v = props.get(key)
    if not v:
        return np.asarray(default, np.float64)
    nums = [float(x) for x in v if isinstance(x, (int, float)) and not isinstance(x, bool)]
    return np.asarray(nums[-3:] if len(nums) >= 3 else default, np.float64)


def _model_matrix(props: dict) -> np.ndarray:
    from rexjaw.core.geometry.xform import trs

    t = _vec(props, "Lcl Translation", (0, 0, 0))
    r = _vec(props, "Lcl Rotation", (0, 0, 0))
    s = _vec(props, "Lcl Scaling", (1, 1, 1))
    return trs(t, r, s, "XYZ")


def _polygons(idx: np.ndarray) -> list[list[int]]:
    polys, cur = [], []
    for i in idx.astype(np.int64):
        if i < 0:
            cur.append(int(-i - 1))
            polys.append(cur)
            cur = []
        else:
            cur.append(int(i))
    if cur:
        polys.append(cur)
    return polys


def _id(node: FbxNode):
    return node.props[0] if node.props else None


def mesh_from_tree(root: FbxNode, name: str = "") -> MeshData:
    objects = root.find("Objects")
    if objects is None:
        raise ValueError("FBX: no Objects section")
    geoms = {}
    models = {}
    for c in objects.children:
        if c.name == "Geometry" and ("Mesh" in c.props[1:] or c.find("Vertices") is not None):
            geoms[_id(c)] = c
        elif c.name == "Model":
            models[_id(c)] = c
    # ASCII 6.x keeps the mesh data on the Model itself
    for mid, m in list(models.items()):
        if m.find("Vertices") is not None and m.find("PolygonVertexIndex") is not None:
            geoms[("model", mid)] = m
    parent_of: dict = {}
    conns = root.find("Connections")
    if conns is not None:
        for c in conns.children:
            if c.name in ("C", "Connect") and len(c.props) >= 3 and c.props[0] in ("OO", "OP"):
                parent_of.setdefault(c.props[1], c.props[2])

    def world(model_id, depth=0) -> np.ndarray:
        m = models.get(model_id)
        if m is None or depth > 64:
            return np.eye(4)
        return world(parent_of.get(model_id), depth + 1) @ _model_matrix(_p70(m))

    scale = 1.0
    gs = root.find("GlobalSettings")
    if gs is not None:
        f = _p70(gs).get("UnitScaleFactor")
        if f:
            nums = [float(x) for x in f if isinstance(x, (int, float)) and not isinstance(x, bool)]
            if nums:
                scale = nums[-1]
    parts = []
    for gid, g in geoms.items():
        v = _nums(g.find("Vertices")).reshape(-1, 3)
        idx = _nums(g.find("PolygonVertexIndex"))
        if not len(v):
            continue
        if isinstance(gid, tuple):
            m = world(gid[1])
        else:
            m = world(parent_of.get(gid))
        v = v @ m[:3, :3].T + m[:3, 3]
        gname = g.props[1] if len(g.props) > 1 and isinstance(g.props[1], str) else ""
        parts.append(MeshData.from_polygons(v * scale, _polygons(idx), gname.split("\x00")[0]))
    if not parts:
        raise ValueError("FBX: no mesh geometry found")
    mesh = MeshData.merge(parts, name)
    return mesh


def read_fbx(path) -> MeshData:
    data = Path(path).read_bytes()
    if data.startswith(_MAGIC):
        root = _read_binary(data)
    else:
        root = _read_ascii(data.decode("utf-8", "replace"))
    return mesh_from_tree(root, Path(path).stem)


def write_fbx_ascii(path, mesh: MeshData, polygons: list[list[int]] | None = None) -> None:
    """Minimal ASCII FBX 7.x writer (one mesh, no model transform); for tests and export."""
    polys = polygons if polygons is not None else mesh.tris.tolist()
    idx = []
    for p in polys:
        idx += [int(i) for i in p[:-1]] + [-int(p[-1]) - 1]
    v = ",".join(f"{x:.9g}" for x in mesh.vertices.reshape(-1))
    i = ",".join(str(k) for k in idx)
    text = (
        "; FBX 7.4.0 project file\n"
        "FBXHeaderExtension:  {\n\tFBXVersion: 7400\n}\n"
        "GlobalSettings:  {\n\tProperties70:  {\n\t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",1\n\t}\n}\n"
        "Objects:  {\n"
        f"\tGeometry: 100, \"Geometry::{mesh.name}\", \"Mesh\" {{\n"
        f"\t\tVertices: *{mesh.vertices.size} {{\n\t\t\ta: {v}\n\t\t}}\n"
        f"\t\tPolygonVertexIndex: *{len(idx)} {{\n\t\t\ta: {i}\n\t\t}}\n"
        "\t}\n"
        f"\tModel: 200, \"Model::{mesh.name}\", \"Mesh\" {{\n\t}}\n"
        "}\n"
        "Connections:  {\n\tC: \"OO\",100,200\n\tC: \"OO\",200,0\n}\n"
    )
    Path(path).write_text(text, encoding="utf-8")
