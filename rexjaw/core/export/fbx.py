"""FBX 7.4 ASCII writer, written from scratch (no FBX SDK needed).

Contents: one Camera model per camera (keyed translation/rotation, keyed focal
length), Null models for point groups and points (object groups keyed every
frame with their baked transform) and, for primitives and OBJ meshes, Mesh
geometry.  Y-up, `UnitScaleFactor` = centimetres per unit.

FBX cameras look down their +X axis.  We keep Lcl Rotation equal to our
rotation channels and put a PostRotation of (0, -90, 0) on the camera model
(RotationActive), which in FBX's transform order turns +X into our -Z.

FBX stores animation keys as 32-bit floats (KeyValueFloat); keep scenes near
the origin in sensible units (the default is cm) for sub-1e-4 precision.
On the plate this costs ~1e-3 px even on unoriented solves; `readback.verify`
compares only points that show on the plate (a point next to the camera plane
projects to 1e5 px, where any rounding becomes whole pixels).

Alembic: there is no Alembic SDK in this build and the Ogawa container is not
reasonable to write by hand, so we do not write .abc.  Convert this FBX (or the
Maya/Houdini/Blender scene) to Alembic in the host package; see the hand-off.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import HEADER_NOTE, num
from rexjaw.core.export.scene_eval import MESH_ORDER, Snapshot
from rexjaw.core.export.transforms import UNIT_METRES, decompose, euler_filter, matrix_to_euler

KTIME_PER_SECOND = 46186158000
ROTATION_ORDER = {"XYZ": 0, "XZY": 1, "YZX": 2, "YXZ": 3, "ZXY": 4, "ZYX": 5}
TIME_MODES = {120.0: 1, 100.0: 2, 60.0: 3, 50.0: 4, 48.0: 5, 30.0: 6, 25.0: 10, 24.0: 11}
MM_PER_INCH = 25.4
# Key flags for linear interpolation, constant tangents (as FBX writers use).
KEY_FLAGS_LINEAR = 24836


def ktime(frame: float, fps: float) -> int:
    return int(round(frame * KTIME_PER_SECOND / fps))


class _Fbx:
    def __init__(self):
        self.objects: list[str] = []
        self.links: list[str] = []
        self.next_id = 100000
        self.counts: dict[str, int] = {}

    def uid(self) -> int:
        self.next_id += 1
        return self.next_id

    def add(self, block: str, kind: str) -> None:
        self.objects.append(block)
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def oo(self, child: int, parent: int) -> None:
        self.links.append(f'\tC: "OO",{child},{parent}')

    def op(self, child: int, parent: int, prop: str) -> None:
        self.links.append(f'\tC: "OP",{child},{parent}, "{prop}"')


def _props(rows: list[str]) -> str:
    return "\t\tProperties70:  {\n" + "".join(f"\t\t\tP: {r}\n" for r in rows) + "\t\t}\n"


def _model(fx: _Fbx, name: str, mtype: str, t, r, order: str, extra: list[str] = ()) -> int:
    uid = fx.uid()
    rows = [f'"RotationOrder", "enum", "", "",{ROTATION_ORDER[order]}',
            '"InheritType", "enum", "", "",1',
            *extra,
            f'"Lcl Translation", "Lcl Translation", "", "A",{num(t[0])},{num(t[1])},{num(t[2])}',
            f'"Lcl Rotation", "Lcl Rotation", "", "A",{num(r[0])},{num(r[1])},{num(r[2])}',
            '"Lcl Scaling", "Lcl Scaling", "", "A",1,1,1']
    fx.add(f'\tModel: {uid}, "Model::{name}", "{mtype}" {{\n\t\tVersion: 232\n'
           + _props(rows) + '\t\tShading: Y\n\t\tCulling: "CullingOff"\n\t}\n', "Model")
    return uid


def _curve(fx: _Fbx, times, values) -> int:
    uid = fx.uid()
    v = np.asarray(values, np.float32)
    n = len(v)
    fx.add(
        f'\tAnimationCurve: {uid}, "AnimCurve::", "" {{\n'
        f"\t\tDefault: {num(float(v[0]))}\n\t\tKeyVer: 4009\n"
        f"\t\tKeyTime: *{n} {{\n\t\t\ta: {','.join(str(t) for t in times)}\n\t\t}}\n"
        f"\t\tKeyValueFloat: *{n} {{\n\t\t\ta: {','.join(repr(float(x)) for x in v)}\n\t\t}}\n"
        f"\t\tKeyAttrFlags: *1 {{\n\t\t\ta: {KEY_FLAGS_LINEAR}\n\t\t}}\n"
        f"\t\tKeyAttrDataFloat: *4 {{\n\t\t\ta: 0,0,255790911,0\n\t\t}}\n"
        f"\t\tKeyAttrRefCount: *1 {{\n\t\t\ta: {n}\n\t\t}}\n\t}}\n", "AnimationCurve")
    return uid


def _anim(fx: _Fbx, layer: int, target: int, prop: str, times, cols, comps) -> None:
    """Curve node for target.prop with one curve per component (d|X ...)."""
    cols = [np.asarray(c, float) for c in cols]
    if all(np.ptp(c) == 0 for c in cols):
        return
    uid = fx.uid()
    short = {"Lcl Translation": "T", "Lcl Rotation": "R"}.get(prop, prop)
    rows = [f'"d|{c}", "Number", "", "A",{num(col[0])}' for c, col in zip(comps, cols)]
    fx.add(f'\tAnimationCurveNode: {uid}, "AnimCurveNode::{short}", "" {{\n' + _props(rows) + "\t}\n",
           "AnimationCurveNode")
    fx.oo(uid, layer)
    fx.op(uid, target, prop)
    for c, col in zip(comps, cols):
        fx.op(_curve(fx, times, col), uid, f"d|{c}")


def _null_attr(fx: _Fbx, name: str, model: int) -> None:
    uid = fx.uid()
    fx.add(f'\tNodeAttribute: {uid}, "NodeAttribute::{name}", "Null" {{\n'
           + _props(['"Look", "enum", "", "",0']) + '\t\tTypeFlags: "Null"\n\t}\n', "NodeAttribute")
    fx.oo(uid, model)


def _mesh_geo(fx: _Fbx, name: str, model: int, v: np.ndarray, faces) -> None:
    uid = fx.uid()
    idx = []
    for f in faces:
        idx += list(f[:-1]) + [-f[-1] - 1]
    fx.add(f'\tGeometry: {uid}, "Geometry::{name}", "Mesh" {{\n'
           f"\t\tVertices: *{v.size} {{\n\t\t\ta: {','.join(num(x) for x in v.reshape(-1))}\n\t\t}}\n"
           f"\t\tPolygonVertexIndex: *{len(idx)} {{\n\t\t\ta: {','.join(str(i) for i in idx)}\n\t\t}}\n"
           "\t\tGeometryVersion: 124\n\t}\n", "Geometry")
    fx.oo(uid, model)


def write_fbx(snap: Snapshot, path: Path) -> ExportResult:
    fps = snap.fps
    times = [ktime(f, fps) for f in snap.out_frames]
    fx = _Fbx()
    stack, layer = fx.uid(), fx.uid()
    t0, t1 = times[0], times[-1]
    fx.add(f'\tAnimationStack: {stack}, "AnimStack::Take 001", "" {{\n'
           + _props([f'"LocalStart", "KTime", "Time", "",{t0}', f'"LocalStop", "KTime", "Time", "",{t1}',
                     f'"ReferenceStart", "KTime", "Time", "",{t0}', f'"ReferenceStop", "KTime", "Time", "",{t1}'])
           + "\t}\n", "AnimationStack")
    fx.add(f'\tAnimationLayer: {layer}, "AnimLayer::BaseLayer", "" {{\n\t}}\n', "AnimationLayer")
    fx.oo(layer, stack)

    for cam in snap.cameras:
        ch = cam.channels
        model = _model(fx, cam.name, "Camera", ch[0, :3], ch[0, 3:], cam.rotation_order,
                       ['"PostRotation", "Vector3D", "Vector", "",0,-90,0',
                        '"RotationActive", "bool", "", "",1'])
        fx.oo(model, 0)
        attr = fx.uid()
        rows = [f'"FilmWidth", "double", "Number", "",{num(cam.filmback[0] / MM_PER_INCH)}',
                f'"FilmHeight", "double", "Number", "",{num(cam.filmback[1] / MM_PER_INCH)}',
                f'"FilmSqueezeRatio", "double", "Number", "",{num(cam.pixel_aspect)}',
                '"ApertureMode", "enum", "", "",3',
                '"GateFit", "enum", "", "",2',
                '"AspectRatioMode", "enum", "", "",2',
                f'"AspectWidth", "double", "Number", "",{cam.width}',
                f'"AspectHeight", "double", "Number", "",{cam.height}',
                f'"PixelAspectRatio", "double", "Number", "",{num(cam.pixel_aspect)}',
                f'"FocalLength", "Number", "", "A",{num(cam.focal[0])}',
                f'"FilmOffsetX", "Number", "", "A",{num(cam.center_mm[0] / MM_PER_INCH)}',
                f'"FilmOffsetY", "Number", "", "A",{num(cam.center_mm[1] / MM_PER_INCH)}',
                '"NearPlane", "double", "Number", "",0.1',
                '"FarPlane", "double", "Number", "",1000000']
        fx.add(f'\tNodeAttribute: {attr}, "NodeAttribute::{cam.name}", "Camera" {{\n' + _props(rows)
               + '\t\tTypeFlags: "Camera"\n\t\tGeometryVersion: 124\n\t\tPosition: 0,0,0\n'
               '\t\tUp: 0,1,0\n\t\tLookAt: 1,0,0\n\t\tShowInfoOnMoving: 1\n\t\tShowAudio: 0\n'
               '\t\tAudioColor: 0,1,0\n\t\tCameraOrthoZoom: 1\n\t}\n', "NodeAttribute")
        fx.oo(attr, model)
        _anim(fx, layer, model, "Lcl Translation", times, ch[:, :3].T, "XYZ")
        _anim(fx, layer, model, "Lcl Rotation", times, ch[:, 3:].T, "XYZ")
        _anim(fx, layer, attr, "FocalLength", times, [cam.focal], ["FocalLength"])

    gmodels: dict[str, int] = {}
    for g in snap.groups:
        order = g.node.rotation_order if g.kind != "camera" else "XYZ"
        t = g.matrices[:, :3, 3]
        r = euler_filter(matrix_to_euler(g.matrices[:, :3, :3], order), order)
        gm = _model(fx, g.name, "Null", t[0], r[0], order)
        _null_attr(fx, g.name, gm)
        fx.oo(gm, 0)
        gmodels[g.node.id] = gm
        if g.animated:
            _anim(fx, layer, gm, "Lcl Translation", times, t.T, "XYZ")
            _anim(fx, layer, gm, "Lcl Rotation", times, r.T, "XYZ")
        for p in g.points:
            pm = _model(fx, p.name, "Null", p.local, (0, 0, 0), "XYZ")
            _null_attr(fx, p.name, pm)
            fx.oo(pm, gm)

    for m in snap.meshes:
        geo = m.data if (m.data is not None and len(m.data.tris)) else None
        parent = gmodels.get(m.node.group_id, 0)
        if parent:
            tt, rr, ss = m.translate, m.rotate, m.scale
        else:
            tt, rr, ss = decompose(m.matrix, MESH_ORDER)
        mm = _model(fx, m.name, "Mesh" if geo is not None else "Null", tt, rr, MESH_ORDER)
        fx.objects[-1] = fx.objects[-1].replace('"Lcl Scaling", "Lcl Scaling", "", "A",1,1,1',
                                                f'"Lcl Scaling", "Lcl Scaling", "", "A",{num(ss[0])},'
                                                f'{num(ss[1])},{num(ss[2])}')
        fx.oo(mm, parent)
        if geo is not None:
            _mesh_geo(fx, m.name, mm, np.asarray(geo.vertices, float), geo.tris.tolist())
        else:
            _null_attr(fx, m.name, mm)

    cm_per_unit = UNIT_METRES[snap.units] / 0.01
    tm = next((v for k, v in TIME_MODES.items() if abs(k - fps) < 1e-6), 14)
    out = [
        "; FBX 7.4.0 project file",
        f"; {HEADER_NOTE}",
        "FBXHeaderExtension:  {",
        "\tFBXHeaderVersion: 1003",
        "\tFBXVersion: 7400",
        '\tCreator: "RexJaw Tracker"',
        "}",
        "GlobalSettings:  {",
        "\tVersion: 1000",
        _props(['"UpAxis", "int", "Integer", "",1', '"UpAxisSign", "int", "Integer", "",1',
                '"FrontAxis", "int", "Integer", "",2', '"FrontAxisSign", "int", "Integer", "",1',
                '"CoordAxis", "int", "Integer", "",0', '"CoordAxisSign", "int", "Integer", "",1',
                '"OriginalUpAxis", "int", "Integer", "",1', '"OriginalUpAxisSign", "int", "Integer", "",1',
                f'"UnitScaleFactor", "double", "Number", "",{num(cm_per_unit)}',
                f'"OriginalUnitScaleFactor", "double", "Number", "",{num(cm_per_unit)}',
                f'"TimeMode", "enum", "", "",{tm}',
                f'"CustomFrameRate", "double", "Number", "",{num(fps)}',
                f'"TimeSpanStart", "KTime", "Time", "",{t0}',
                f'"TimeSpanStop", "KTime", "Time", "",{t1}']).replace("\t\t", "\t", 1).rstrip("\n"),
        "}",
        "Definitions:  {",
        "\tVersion: 100",
        f"\tCount: {sum(fx.counts.values()) + 1}",
        '\tObjectType: "GlobalSettings" {\n\t\tCount: 1\n\t}',
        *[f'\tObjectType: "{k}" {{\n\t\tCount: {v}\n\t}}' for k, v in sorted(fx.counts.items())],
        "}",
        "Objects:  {",
        "".join(fx.objects).rstrip("\n"),
        "}",
        "Connections:  {",
        *fx.links,
        "}",
        "Takes:  {",
        '\tCurrent: "Take 001"',
        '\tTake: "Take 001" {',
        '\t\tFileName: "Take_001.tak"',
        f"\t\tLocalTime: {t0},{t1}",
        f"\t\tReferenceTime: {t0},{t1}",
        "\t}",
        "}",
        "",
    ]
    path.write_text("\n".join(out), encoding="utf-8", newline="\n")
    return ExportResult([str(path)], [
        "FBX 7.4 ASCII; keys are 32-bit floats as in every FBX file",
        "no Alembic writer in this build: convert the FBX or a host scene to .abc"])


register_format(ExportFormat(
    "fbx", "FBX ASCII (.fbx)", ".fbx", "cm", write_fbx,
    "FBX 7.4 ASCII: animated camera, nulls for points and groups, primitive/OBJ meshes."))
