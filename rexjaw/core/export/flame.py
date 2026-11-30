"""Flame: camera and points as a documented ASCII file, plus an FBX companion.

Flame's Action imports FBX cameras and nulls, so the export also writes
<name>.fbx next to the text file (same writer as File > Export > FBX).  The
text file is our own documented format, easy to read into Flame's channel
editor or any script:

    # RexJaw camera ASCII 1
    # units cm
    # fps 24
    # resolution 1920 1080
    # pixel_aspect 1
    # filmback_mm 36 24
    camera "Camera 1" rotation_order ZXY frames 3
    # frame tx ty tz rx ry rz focal_mm hfov_deg vfov_deg
    1001 0 150 600 -2 10 0 35 54.432 37.849
    ...
    end
    group "Object Group 1" rotation_order ZXY frames 3     (object groups only)
    # frame tx ty tz rx ry rz
    ...
    end
    points 2
    # name x y z (world, first frame)
    "Point 1" 10 0 -20
    ...
    end

Lines starting with # are comments.  Names are double-quoted.  Angles in
degrees applied in the stated rotation order (camera-to-world, Y up, camera
looking down -Z).  hfov = 2 atan(filmback_w / 2 focal); vfov uses the plate
aspect and pixel aspect.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import num, nums
from rexjaw.core.export.scene_eval import Snapshot
from rexjaw.core.export.transforms import euler_filter, matrix_to_euler

MAGIC = "# RexJaw camera ASCII 1"


def _q(s: str) -> str:
    return '"' + s.replace('"', "'") + '"'


def write_flame(snap: Snapshot, path: Path) -> ExportResult:
    c0 = snap.primary
    lines = [MAGIC, f"# units {snap.units}", f"# fps {num(snap.fps)}",
             f"# resolution {c0.width} {c0.height}", f"# pixel_aspect {num(c0.pixel_aspect)}",
             f"# filmback_mm {num(c0.filmback[0])} {num(c0.filmback[1])}"]
    for cam in snap.cameras:
        lines.append(f"camera {_q(cam.name)} rotation_order {cam.rotation_order} frames {len(cam.frames)}")
        lines.append("# frame tx ty tz rx ry rz focal_mm hfov_deg vfov_deg")
        for i, f in enumerate(cam.out_frames):
            fx, fy, _, _ = cam.intrinsics(i)
            hfov = np.degrees(2 * np.arctan(cam.width / 2 / fx))
            vfov = np.degrees(2 * np.arctan(cam.height / 2 / fy))
            lines.append(f"{int(f)} {nums(cam.channels[i])} {num(cam.focal[i])} {num(hfov)} {num(vfov)}")
        lines.append("end")
    pts = []
    for g in snap.groups:
        if g.kind != "camera":
            order = g.node.rotation_order
            r = euler_filter(matrix_to_euler(g.matrices[:, :3, :3], order), order)
            lines.append(f"group {_q(g.name)} rotation_order {order} frames {len(snap.out_frames)}")
            lines.append("# frame tx ty tz rx ry rz")
            for i, f in enumerate(snap.out_frames):
                lines.append(f"{int(f)} {nums(g.matrices[i, :3, 3])} {nums(r[i])}")
            lines.append("end")
        w = g.world(0)
        pts += [(p.name, w[k]) for k, p in enumerate(g.points)]
    lines.append(f"points {len(pts)}")
    lines.append("# name x y z (world, first frame)")
    lines += [f"{_q(n)} {nums(x)}" for n, x in pts]
    lines.append("end")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")

    from rexjaw.core.export.fbx import write_fbx

    fbx_path = path.with_suffix(".fbx")
    write_fbx(snap, fbx_path)
    return ExportResult([str(path), str(fbx_path)],
                        ["Flame: import the .fbx in Action; the .txt is the documented channel data"])


def read_flame(path: str | Path) -> dict:
    """Parse a file written by write_flame: {"cameras": {name: rows}, "groups": ..., "points": ...}."""
    import shlex

    out: dict = {"header": {}, "cameras": {}, "groups": {}, "points": {}}
    block = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("# ") and block is None and len(line.split()) >= 3 and not out["cameras"]:
            k, *v = line[2:].split()
            out["header"][k] = v
            continue
        if not line.strip() or line.startswith("#"):
            continue
        tok = shlex.split(line)
        if tok[0] in ("camera", "group"):
            block = (tok[0] + "s", tok[1], [])
            out[block[0]][tok[1]] = {"rotation_order": tok[3], "rows": block[2]}
        elif tok[0] == "points":
            block = ("points", "", [])
        elif tok[0] == "end":
            block = None
        elif block and block[0] == "points":
            out["points"][tok[0]] = [float(x) for x in tok[1:4]]
        elif block:
            block[2].append([float(x) for x in tok])
    return out


register_format(ExportFormat(
    "flame", "Flame (ASCII + FBX)", ".txt", "", write_flame,
    "Documented ASCII camera/point channels plus an FBX for Flame Action."))
