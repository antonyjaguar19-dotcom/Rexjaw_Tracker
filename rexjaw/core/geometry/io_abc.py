"""Alembic (Ogawa) mesh import without the Alembic library. No Qt.

Reads the static (first-sample) geometry of every PolyMesh / SubD in an Ogawa
archive (``P``, ``.faceIndices``, ``.faceCounts``), placed by the matrix of its
parent Xforms' first sample, and merges them. HDF5 archives (pre-2013) and
animated samples are not read; the PyAlembic module is used instead when it is
installed. Alembic polygons are wound clockwise, so they are reversed.

Layout notes (written from the format's public description):
* Ogawa: "Ogawa" magic, frozen byte, 2-byte version, u64 root group offset.
  A group is u64 child count + u64 children; the high bit marks a data child,
  whose payload is u64 size + bytes.
* Archive root group: [0] version, [1] library version, [2] top object,
  [3] archive metadata, [4] time samplings, [5] indexed metadata.
* Object group: [0] property compound, [1..n] children, [last] child headers.
* Compound property group: children = sub-properties, [last] property headers.
  Array property: per sample a data child (16-byte key + values) and a
  dimensions child. Scalar property: per sample a data child.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from rexjaw.core.geometry.mesh import MeshData

_DATA_BIT = 1 << 63
_POD = {0: ("?", 1), 1: ("u1", 1), 2: ("i1", 1), 3: ("<u2", 2), 4: ("<i2", 2), 5: ("<u4", 4),
        6: ("<i4", 4), 7: ("<u8", 8), 8: ("<i8", 8), 9: ("<f2", 2), 10: ("<f4", 4), 11: ("<f8", 8)}


class _Ogawa:
    def __init__(self, data: bytes):
        if not data.startswith(b"Ogawa"):
            raise ValueError("not an Ogawa Alembic archive (HDF5 Alembic needs PyAlembic)")
        self.d = data
        self.root = struct.unpack_from("<Q", data, 8)[0]

    def group(self, pos: int) -> list[int]:
        if pos == 0:
            return []
        n = struct.unpack_from("<Q", self.d, pos)[0]
        return list(struct.unpack_from(f"<{n}Q", self.d, pos + 8)) if n else []

    def data(self, child: int) -> bytes:
        pos = child & ~_DATA_BIT
        if pos == 0:
            return b""
        n = struct.unpack_from("<Q", self.d, pos)[0]
        return self.d[pos + 8:pos + 8 + n]

    @staticmethod
    def is_data(child: int) -> bool:
        return bool(child & _DATA_BIT)


def _indexed_metadata(buf: bytes) -> list[str]:
    out, p = [""], 0
    while p < len(buf):
        n = buf[p]
        p += 1
        out.append(buf[p:p + n].decode("utf-8", "replace"))
        p += n
    return out


def _object_headers(buf: bytes, meta: list[str]) -> list[tuple[str, str]]:
    out, p, end = [], 0, len(buf) - 32  # trailing 32 bytes: hashes
    while p < end:
        n = struct.unpack_from("<I", buf, p)[0]
        p += 4
        name = buf[p:p + n].decode("utf-8", "replace")
        p += n
        mi = buf[p]
        p += 1
        if mi == 0xFF:
            m = struct.unpack_from("<I", buf, p)[0]
            p += 4
            md = buf[p:p + m].decode("utf-8", "replace")
            p += m
        else:
            md = meta[mi] if mi < len(meta) else ""
        out.append((name, md))
    return out


def _property_headers(buf: bytes, meta: list[str]) -> list[dict]:
    out, p = [], 0
    while p < len(buf):
        info = struct.unpack_from("<I", buf, p)[0]
        p += 4
        ptype = info & 0x3
        hint = (info & 0xC) >> 2
        fmt, sz = [("<B", 1), ("<H", 2), ("<I", 4)][min(hint, 2)]

        def u():
            nonlocal p
            v = struct.unpack_from(fmt, buf, p)[0]
            p += sz
            return v

        h = {"ptype": ptype}
        if ptype != 0:
            h["pod"] = (info & 0xF0) >> 4
            h["extent"] = (info & 0xFF000) >> 12
            h["nsamples"] = u()
            if info & 0x200:
                h["first"], h["last"] = u(), u()
            if info & 0x100:
                h["ts"] = u()
        nlen = u()
        h["name"] = buf[p:p + nlen].decode("utf-8", "replace")
        p += nlen
        mi = (info & 0xFF00000) >> 20
        if mi == 0xFF:
            m = u()
            h["meta"] = buf[p:p + m].decode("utf-8", "replace")
            p += m
        else:
            h["meta"] = meta[mi] if mi < len(meta) else ""
        out.append(h)
    return out


class _Reader:
    def __init__(self, data: bytes):
        self.o = _Ogawa(data)
        top = self.o.group(self.o.root)
        self.meta = _indexed_metadata(self.o.data(top[5])) if len(top) > 5 else [""]
        self.top = top[2]

    def props(self, group_pos: int) -> dict[str, tuple[dict, int]]:
        kids = self.o.group(group_pos)
        if not kids:
            return {}
        hdrs = _property_headers(self.o.data(kids[-1]), self.meta)
        return {h["name"]: (h, kids[i]) for i, h in enumerate(hdrs) if i < len(kids) - 1}

    def array0(self, h: dict, child: int) -> np.ndarray | None:
        kids = self.o.group(child)
        if not kids:
            return None
        raw = self.o.data(kids[0])[16:]
        dt, _ = _POD.get(h.get("pod", 10), ("<f4", 4))
        return np.frombuffer(raw, dt).copy()

    def scalar0(self, h: dict, child: int) -> np.ndarray | None:
        kids = self.o.group(child)
        if not kids:
            return None
        raw = self.o.data(kids[0])
        raw = raw[16:] if len(raw) >= 16 else raw
        dt, _ = _POD.get(h.get("pod", 11), ("<f8", 8))
        return np.frombuffer(raw, dt).copy()

    def xform_matrix(self, props: dict) -> np.ndarray:
        """First-sample local matrix of an Xform (.xform compound: .ops + .vals)."""
        from rexjaw.core.geometry.xform import euler_to_matrix

        m = np.eye(4)
        xf = props.get(".xform")
        if xf is None:
            return m
        sub = self.props(xf[1])
        ops_e, vals_e = sub.get(".ops"), sub.get(".vals")
        if ops_e is None:
            return m
        ops = self.scalar0(*ops_e)
        if ops is None:
            return m
        vals = None
        if vals_e is not None:
            vals = (self.array0 if vals_e[0]["ptype"] == 2 else self.scalar0)(*vals_e)
        vals = np.zeros(0) if vals is None else vals.astype(np.float64)
        k = 0
        for op in ops.astype(int):
            kind = op >> 4
            if kind == 3:  # matrix, row-major with translation in the last row
                mm = vals[k:k + 16].reshape(4, 4).T
                k += 16
                m = m @ mm
            elif kind == 1:  # translate
                t = np.eye(4)
                t[:3, 3] = vals[k:k + 3]
                k += 3
                m = m @ t
            elif kind == 0:  # scale
                s = np.eye(4)
                s[0, 0], s[1, 1], s[2, 2] = vals[k:k + 3]
                k += 3
                m = m @ s
            elif kind == 2:  # rotate axis (3) + angle (deg)
                ax, ang = vals[k:k + 3], vals[k + 3]
                k += 4
                from scipy.spatial.transform import Rotation

                n = np.linalg.norm(ax)
                r = np.eye(4)
                if n > 0:
                    r[:3, :3] = Rotation.from_rotvec(ax / n * np.radians(ang)).as_matrix()
                m = m @ r
            elif kind in (4, 5, 6):  # rotate X / Y / Z
                a = vals[k]
                k += 1
                angles = [0.0, 0.0, 0.0]
                angles[kind - 4] = a
                r = np.eye(4)
                r[:3, :3] = euler_to_matrix(angles, "XYZ")
                m = m @ r
        return m

    def walk(self, obj_pos: int, parent: np.ndarray, out: list, depth: int = 0) -> None:
        kids = self.o.group(obj_pos)
        if not kids or depth > 128:
            return
        hdrs = _object_headers(self.o.data(kids[-1]), self.meta) if self.o.is_data(kids[-1]) else []
        for i, (name, md) in enumerate(hdrs):
            child = kids[1 + i] if 1 + i < len(kids) - 1 else 0
            if not child:
                continue
            ckids = self.o.group(child)
            props = self.props(ckids[0]) if ckids else {}
            m = parent
            if "Xform" in md:
                m = parent @ self.xform_matrix(props)
            if "PolyMesh" in md or "SubD" in md:
                geom = props.get(".geom")
                if geom is not None:
                    g = self.props(geom[1])
                    P = self.array0(*g["P"]) if "P" in g else None
                    fi = self.array0(*g[".faceIndices"]) if ".faceIndices" in g else None
                    fc = self.array0(*g[".faceCounts"]) if ".faceCounts" in g else None
                    if P is not None and fi is not None and fc is not None:
                        v = P.astype(np.float64).reshape(-1, 3)
                        v = v @ m[:3, :3].T + m[:3, 3]
                        polys, k = [], 0
                        for c in fc.astype(int):
                            polys.append([int(x) for x in fi[k:k + c][::-1]])
                            k += c
                        out.append(MeshData.from_polygons(v, polys, name))
            self.walk(child, m, out, depth + 1)


def read_abc(path) -> MeshData:
    path = Path(path)
    try:
        import alembic  # noqa: F401  (PyAlembic, optional)
        return _read_with_pyalembic(path)
    except ImportError:
        pass
    r = _Reader(path.read_bytes())
    parts: list[MeshData] = []
    r.walk(r.top, np.eye(4), parts)
    if not parts:
        raise ValueError(f"{path.name}: no polygon meshes found")
    return MeshData.merge(parts, path.stem)


def _read_with_pyalembic(path: Path) -> MeshData:  # pragma: no cover - optional dependency
    from alembic import Abc, AbcGeom

    arch = Abc.IArchive(str(path))
    parts = []

    def visit(obj, m):
        md = obj.getMetaData()
        if AbcGeom.IXform.matches(md):
            s = AbcGeom.IXform(obj, Abc.WrapExistingFlag.kWrapExisting).getSchema().getValue()
            mm = np.array(s.getMatrix(), np.float64).reshape(4, 4).T
            m = m @ mm
        if AbcGeom.IPolyMesh.matches(md):
            s = AbcGeom.IPolyMesh(obj, Abc.WrapExistingFlag.kWrapExisting).getSchema().getValue()
            v = np.array([[p.x, p.y, p.z] for p in s.getPositions()], np.float64)
            fi, fc = list(s.getFaceIndices()), list(s.getFaceCounts())
            v = v @ m[:3, :3].T + m[:3, 3]
            polys, k = [], 0
            for c in fc:
                polys.append(fi[k:k + c][::-1])
                k += c
            parts.append(MeshData.from_polygons(v, polys, obj.getName()))
        for i in range(obj.getNumChildren()):
            visit(obj.getChild(i), m)

    visit(arch.getTop(), np.eye(4))
    if not parts:
        raise ValueError(f"{path.name}: no polygon meshes found")
    return MeshData.merge(parts, path.stem)
