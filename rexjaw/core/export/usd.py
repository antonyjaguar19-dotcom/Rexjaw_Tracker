"""USD scene (.usda, plain text USD) for any USD-reading package.

Layout::

    /<shot>                      Xform, the scene root (default prim)
        /<camera>                Camera: xformOp:transform and focalLength
                                 keyed every frame, apertures in mm
        /<group>                 Xform per point group (keyed when it moves)
            /<point>             Xform with a translate: one locator per point
        /<mesh>                  Mesh (points, faces) at its first-frame place

USD is Y-up with cameras looking down -Z like RexJaw, so matrices go over
unchanged (written row-major as USD expects). Camera apertures and focal
lengths are in millimetres, the USD convention; lengths are in the export
units with ``metersPerUnit`` set to match.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import HEADER_NOTE, Namer, num
from rexjaw.core.export.scene_eval import Snapshot

METERS = {"mm": 0.001, "cm": 0.01, "m": 1.0, "in": 0.0254, "ft": 0.3048}


def _matrix(m) -> str:
    """A 4x4 column-vector transform as USD's row-major matrix4d text."""
    rows = np.asarray(m, float).T
    return "( " + ", ".join("(" + ", ".join(num(v) for v in r) + ")" for r in rows) + " )"


def _vec(v) -> str:
    return "(" + ", ".join(num(x) for x in v) + ")"


def _samples(frames, values, fmt) -> str:
    body = ",\n".join(f"            {int(f)}: {fmt(v)}" for f, v in zip(frames, values))
    return "{\n" + body + ",\n        }"


def write_usd(snap: Snapshot, path: Path) -> ExportResult:
    names = Namer(prefix="n")
    root = names(snap.options.shot_name or path.stem or "shot")
    f0, f1 = int(snap.out_frames[0]), int(snap.out_frames[-1])
    out = ["#usda 1.0", "(",
           f'    doc = "{HEADER_NOTE}"',
           f'    defaultPrim = "{root}"',
           f"    startTimeCode = {f0}", f"    endTimeCode = {f1}",
           f"    timeCodesPerSecond = {num(snap.fps)}", f"    framesPerSecond = {num(snap.fps)}",
           '    upAxis = "Y"', f"    metersPerUnit = {num(METERS.get(snap.units, 0.01))}", ")", "",
           f'def Xform "{root}"', "{"]
    for cam in snap.cameras:
        fbw, fbh = float(cam.filmback[0]), float(cam.filmback[1])
        out += [f'    def Camera "{names(cam.name)}"', "    {",
                f"        float horizontalAperture = {num(fbw)}",
                f"        float verticalAperture = {num(fbh)}",
                f"        float horizontalApertureOffset = {num(cam.center_mm[0])}",
                f"        float verticalApertureOffset = {num(cam.center_mm[1])}",
                f"        float focalLength.timeSamples = {_samples(cam.out_frames, cam.focal, num)}",
                f"        matrix4d xformOp:transform.timeSamples = "
                f"{_samples(cam.out_frames, cam.matrices, _matrix)}",
                '        uniform token[] xformOpOrder = ["xformOp:transform"]',
                "    }"]
    for g in snap.groups:
        gname = names(g.name)
        out += [f'    def Xform "{gname}"', "    {"]
        if g.animated:
            out.append(f"        matrix4d xformOp:transform.timeSamples = "
                       f"{_samples(snap.out_frames, g.matrices, _matrix)}")
        else:
            out.append(f"        matrix4d xformOp:transform = {_matrix(g.matrices[0])}")
        out.append('        uniform token[] xformOpOrder = ["xformOp:transform"]')
        pn = Namer(prefix="p")
        for p in g.points:
            out += [f'        def Xform "{pn(p.name)}"', "        {",
                    f"            double3 xformOp:translate = {_vec(p.local)}",
                    '            uniform token[] xformOpOrder = ["xformOp:translate"]', "        }"]
        out.append("    }")
    for m in snap.meshes:
        data = m.data
        if data is None or not len(data.vertices) or not len(data.tris):
            continue
        out += [f'    def Mesh "{names(m.name)}"', "    {",
                "        point3f[] points = [" + ", ".join(_vec(v) for v in data.vertices) + "]",
                "        int[] faceVertexCounts = [" + ", ".join("3" for _ in data.tris) + "]",
                "        int[] faceVertexIndices = [" + ", ".join(str(int(i)) for i in data.tris.reshape(-1)) + "]",
                f"        matrix4d xformOp:transform = {_matrix(m.matrix)}",
                '        uniform token[] xformOpOrder = ["xformOp:transform"]',
                '        uniform token subdivisionScheme = "none"', "    }"]
    out.append("}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    return ExportResult([str(path)], [f"{len(snap.cameras)} camera(s), {len(snap.groups)} point group(s)"])


register_format(ExportFormat(
    "usd", "USD", ".usda", "cm", write_usd,
    "Plain text USD: cameras, point groups as locators, 3D models."))
