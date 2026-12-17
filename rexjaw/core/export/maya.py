"""Maya ASCII (.ma) scene: camera, image plane, locators, object groups, geometry.

Layout of the written scene:

    rexjaw_scene                    (transform, no animation)
      <camera>          transform, translate/rotate keyed every frame,
                        rotateOrder = the camera's rotation order
        <camera>Shape   camera: focalLength (keyed when it changes),
                        cameraAperture = filmback in inches, filmFit horizontal,
                        lensSqueezeRatio = pixel aspect
          <camera>_plate / ...Shape   imagePlane with the plate, frame extension on
      <camera group>    transform holding one locator per point (world positions)
      <object group>    transform keyed every frame with the group's baked
                        local-to-world transform; its points are child locators
      <mesh>            primitives as poly nodes, files as references

defaultResolution carries the plate size and pixel aspect.  Keys are written in
the file's time unit (fps from the first camera), lengths in the target units.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import HEADER_NOTE, Namer, num, nums
from rexjaw.core.export.scene_eval import MESH_ORDER, CameraExport, GroupExport, Snapshot
from rexjaw.core.export.transforms import decompose, euler_filter, matrix_to_euler, unit_factor

MAYA_UNITS = {"mm": "millimeter", "cm": "centimeter", "m": "meter", "in": "inch", "ft": "foot"}
MAYA_TIME = {24.0: "film", 25.0: "pal", 30.0: "ntsc", 48.0: "show", 50.0: "palf",
             60.0: "ntscf", 15.0: "game"}
ROTATE_ORDER = {"XYZ": 0, "YZX": 1, "ZXY": 2, "XZY": 3, "YXZ": 4, "ZYX": 5}
MM_PER_INCH = 25.4
REFERENCE_TYPES = {".obj": ("OBJ", "objExport"), ".abc": ("Alembic", "AbcImport"),
                   ".fbx": ("FBX", "fbxmaya"), ".ma": ("mayaAscii", ""), ".mb": ("mayaBinary", "")}


def time_unit(fps: float) -> str:
    for k, v in MAYA_TIME.items():
        if abs(fps - k) < 1e-6:
            return v
    return f"{fps:g}fps"


class _Ma:
    def __init__(self):
        self.lines: list[str] = []
        self.connections: list[str] = []
        self.curves = 0

    def node(self, ntype: str, name: str, parent: str = "") -> None:
        p = f' -p "{parent}"' if parent else ""
        self.lines.append(f'createNode {ntype} -n "{name}"{p};')

    def set(self, attr: str, value: str, typ: str = "") -> None:
        t = f' -type "{typ}"' if typ else ""
        self.lines.append(f'\tsetAttr "{attr}"{t} {value};')

    def connect(self, src: str, dst: str, na: bool = False) -> None:
        self.connections.append(f'connectAttr "{src}" "{dst}"{" -na" if na else ""};')

    def anim(self, ctype: str, name: str, frames, values, target: str) -> None:
        """Keyed curve on every given frame, connected to target."""
        frames = np.asarray(frames)
        values = np.asarray(values, float)
        self.node(ctype, name)
        self.set(".tan", "18")    # linear tangents between per-frame keys
        self.set(".wgt", "no")
        n = len(frames)
        pairs = " ".join(f"{int(f)} {num(v)}" for f, v in zip(frames, values))
        self.lines.append(f'\tsetAttr -s {n} ".ktv[0:{n - 1}]" {pairs};')
        self.connect(f"{name}.o", target)

    def channel(self, node: str, attr: str, ctype: str, frames, values) -> None:
        values = np.asarray(values, float)
        if len(values) and np.ptp(values) == 0:
            self.set(f"{node}.{attr}", num(values[0]))
        else:
            self.anim(ctype, f"{node}_{attr}", frames, values, f"{node}.{attr}")


def _camera(ma: _Ma, names: Namer, cam: CameraExport, parent: str, snap: Snapshot) -> str:
    tn = names(cam.name)
    sn = names(f"{tn}Shape")
    ma.node("transform", tn, parent)
    ma.set(".ro", str(ROTATE_ORDER[cam.rotation_order]))
    fr = cam.out_frames
    for i, attr in enumerate(("tx", "ty", "tz")):
        ma.channel(tn, attr, "animCurveTL", fr, cam.channels[:, i])
    for i, attr in enumerate(("rx", "ry", "rz")):
        ma.channel(tn, attr, "animCurveTA", fr, cam.channels[:, 3 + i])
    ma.node("camera", sn, tn)
    ma.set(".cap", f"{num(cam.filmback[0] / MM_PER_INCH)} {num(cam.filmback[1] / MM_PER_INCH)}", "double2")
    ma.set(".ff", "1")  # horizontal film fit: the filmback width sets the field of view
    ma.set(".lsr", num(cam.pixel_aspect))
    ma.set(".hfo", num(cam.center_mm[0] / MM_PER_INCH))   # lens centre offset = film offset
    ma.set(".vfo", num(cam.center_mm[1] / MM_PER_INCH))

    ma.set(".ncp", num(0.1 * unit_factor("cm", snap.units)))
    ma.set(".fcp", num(1e6 * unit_factor("cm", snap.units)))
    ma.channel(sn, "fl", "animCurveTU", fr, cam.focal)
    if cam.plate:
        _image_plane(ma, names, cam, sn)
    return tn


def _maya_image_name(plate: str, first_frame: int) -> str:
    """Maya wants a real file name; the frame number in it is replaced per frame."""
    from rexjaw.core.footage import detect

    try:
        seq = detect(plate)
        return (seq.still or seq.path(seq.first)).replace("\\", "/")
    except Exception:
        return plate.replace("\\", "/")


def _image_plane(ma: _Ma, names: Namer, cam: CameraExport, shape: str) -> None:
    tn = names(f"{cam.name}_plate")
    sn = names(f"{tn}Shape")
    ex = names(f"{tn}_frame")
    image = _maya_image_name(cam.plate, int(cam.frames[0]))
    ma.node("transform", tn, shape)
    ma.node("imagePlane", sn, tn)
    ma.set(".imn", f'"{image}"', "string")
    ma.set(".ufe", "yes")
    # The plate files are numbered in camera frames; the scene is keyed in shot frames.
    ma.set(".fo", str(int(cam.frames[0] - cam.out_frames[0])))
    ma.set(".cov", f"{cam.width} {cam.height}", "short2")
    ma.set(".s", f"{num(cam.filmback[0] / MM_PER_INCH)} {num(cam.filmback[1] / MM_PER_INCH)}", "double2")
    ma.set(".d", "1000")
    ma.connect(f"{sn}.msg", f"{shape}.ip", na=True)
    ma.node("expression", ex)
    ma.set(".ixp", '".O[0]=frame"', "string")
    ma.connect(f"{ex}.out[0]", f"{sn}.fe")
    ma.connect(":time1.o", f"{ex}.tim")


def _group(ma: _Ma, names: Namer, g: GroupExport, parent: str, snap: Snapshot) -> str:
    tn = names(g.name)
    ma.node("transform", tn, parent)
    order = g.node.rotation_order if g.kind != "camera" else "XYZ"
    ma.set(".ro", str(ROTATE_ORDER[order]))
    if g.kind != "camera":
        t = g.matrices[:, :3, 3]
        r = euler_filter(matrix_to_euler(g.matrices[:, :3, :3], order), order)
        fr = snap.out_frames
        for i, attr in enumerate(("tx", "ty", "tz")):
            ma.channel(tn, attr, "animCurveTL", fr, t[:, i])
        for i, attr in enumerate(("rx", "ry", "rz")):
            ma.channel(tn, attr, "animCurveTA", fr, r[:, i])
    size = num(_locator_scale(snap))
    for p in g.points:
        pn = names(p.name)
        ma.node("transform", pn, tn)
        ma.set(".t", nums(p.local), "double3")
        ma.node("locator", names(f"{pn}Shape"), pn)
        ma.set(".los", f"{size} {size} {size}", "double3")
    return tn


def _locator_scale(snap: Snapshot) -> float:
    # Infinitely Distant points are only a direction: they say nothing about the scene's size
    pts = [g.world(0)[near] for g in snap.groups
           if any(near := [not getattr(p.node, "infinite", False) for p in g.points])]
    if not pts:
        return 1.0
    allp = np.concatenate(pts)
    ext = float(np.ptp(allp, axis=0).max()) if len(allp) > 1 else 1.0
    return max(ext * 0.01, 1e-3)


def _mesh_data(ma: _Ma, names: Namer, tn: str, data) -> None:
    """Embed triangles as a Maya mesh (vertices, edges, faces)."""
    sn = names(f"{tn}Shape")
    ma.node("mesh", sn, tn)
    v = np.asarray(data.vertices, float)
    tris = np.asarray(data.tris, int)
    edges: dict[tuple[int, int], int] = {}
    faces = []
    for tri in tris:
        fe = []
        for a, b in zip(tri, np.roll(tri, -1)):
            key = (min(a, b), max(a, b))
            if key not in edges:
                edges[key] = len(edges)
            e = edges[key]
            fe.append(e if a < b else -e - 1)
        faces.append(fe)
    nv, ne, nf = len(v), len(edges), len(faces)
    ma.lines.append(f'	setAttr -s {nv} ".vt[0:{nv - 1}]" {nums(v)};')
    ed = " ".join(f"{a} {b} 0" for (a, b) in edges)
    ma.lines.append(f'	setAttr -s {ne} ".ed[0:{ne - 1}]" {ed};')
    fc = " ".join("f 3 " + " ".join(str(e) for e in fe) for fe in faces)
    ma.lines.append(f'	setAttr -s {nf} -ch {3 * nf} ".fc[0:{nf - 1}]" -type "polyFaces" {fc};')


def _mesh(ma: _Ma, names: Namer, m, parent: str, local: bool, refs: list[str],
          requires: set[str]) -> None:
    tn = names(m.name)
    ma.node("transform", tn, parent)
    ma.set(".ro", str(ROTATE_ORDER[MESH_ORDER]))
    if local:   # parented under its group: the mesh's own transform
        t, r, s = m.translate, m.rotate, m.scale
    else:
        t, r, s = decompose(m.matrix, MESH_ORDER)
    ma.set(".t", nums(t), "double3")
    ma.set(".r", nums(r), "double3")
    ma.set(".s", nums(s), "double3")
    if m.source:
        ext = os.path.splitext(m.source)[1].lower()
        typ, plugin = REFERENCE_TYPES.get(ext, ("", ""))
        if not typ:
            ma.lines.append(f"// {m.name}: {m.source} has no Maya reference type; not referenced")
            return
        if plugin:
            requires.add(plugin)
        ns = names(f"{tn}_geo")
        path = m.source.replace("\\", "/")
        refs.append(f'file -rdi 1 -ns "{ns}" -rfn "{ns}RN" -typ "{typ}" "{path}";')
        refs.append(f'file -r -ns "{ns}" -dr 1 -rfn "{ns}RN" -typ "{typ}" "{path}";')
        # Parent the referenced top nodes under the transform once the file opens.
        ma.node("script", names(f"{tn}_parent"))
        mel = (f'string $n[] = `ls -assemblies "{ns}:*"`; '
               f'for ($x in $n) catch(`parent $x "{tn}"`);')
        ma.set(".b", '"' + mel.replace('"', '\\"') + '"', "string")
        ma.set(".st", "1")   # run on open (GUI and batch)
    elif m.data is not None and len(m.data.tris):
        _mesh_data(ma, names, tn, m.data)


def write_ma(snap: Snapshot, path: Path) -> ExportResult:
    cams = snap.cameras
    fps = snap.fps
    ma = _Ma()
    names = Namer(prefix="n")
    for reserved in ("persp", "top", "front", "side", "time1"):
        names.used.add(reserved)
    root = names(snap.options.shot_name or "rexjaw_scene")
    ma.node("transform", root)
    for cam in cams:
        _camera(ma, names, cam, root, snap)
    group_nodes = {g.node.id: _group(ma, names, g, root, snap) for g in snap.groups}
    refs: list[str] = []
    requires: set[str] = set()
    for m in snap.meshes:
        gnode = group_nodes.get(m.node.group_id, "")
        _mesh(ma, names, m, gnode or root, bool(gnode), refs, requires)

    c = cams[0]
    first, last = int(snap.out_frames[0]), int(snap.out_frames[-1])
    head = [
        "//Maya ASCII 2018 scene",
        f"//Name: {path.name}",
        f"//{HEADER_NOTE}",
        "//Codeset: UTF-8",
        *refs,
        'requires maya "2018";',
        *[f'requires "{p}" "1.0";' for p in sorted(requires)],
        f"currentUnit -l {MAYA_UNITS[snap.units]} -a degree -t {time_unit(fps)};",
        'fileInfo "application" "maya";',
        f'fileInfo "rexjaw_units" "{snap.units}";',
    ]
    tail = [
        'select -ne :defaultResolution;',
        f'\tsetAttr ".w" {c.width};',
        f'\tsetAttr ".h" {c.height};',
        f'\tsetAttr ".pa" {num(c.pixel_aspect)};',
        '\tsetAttr ".al" yes;',
        f'\tsetAttr ".dar" {num(c.width * c.pixel_aspect / c.height)};',
        'createNode script -n "sceneConfigurationScriptNode";',
        f'\tsetAttr ".b" -type "string" "playbackOptions -min {first} -max {last} -ast {first} -aet {last} ";',
        '\tsetAttr ".st" 6;',
    ]
    text = "\n".join(head + ma.lines + tail + ma.connections + [f"// End of {path.name}", ""])
    path.write_text(text, encoding="utf-8", newline="\n")
    notes = [f"{len(cams)} camera(s), {sum(len(g.points) for g in snap.groups)} locators, "
             f"frames {first}-{last}, units {snap.units}"]
    if any(m.source and not m.primitive for m in snap.meshes):
        notes.append("geometry files are referenced, not embedded")
    return ExportResult([str(path)], notes)


register_format(ExportFormat(
    "maya", "Maya ASCII (.ma)", ".ma", "cm", write_ma,
    "Camera with focal, filmback and image plane; locators; object groups; geometry."))
