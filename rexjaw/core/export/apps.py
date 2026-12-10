"""Camera exports for 3ds Max, After Effects, Cinema 4D, Fusion, LightWave,
Softimage XSI and Alembic (3DE's Export Project submenu).

Each writes the cameras (keyed every frame, focal length, film back, plate
size), the calculated points as nulls / locators and object point groups as
keyed nulls, in that application's own conventions:

* 3ds Max (.ms MAXScript): Z up; cameras are Free Cameras with a
  horizontal field of view; run with Scripting > Run Script.
* After Effects (.jsx ExtendScript): a comp of the plate's size; y down, z
  into the screen, lengths in comp pixels (1 target unit = 1 px, the world
  origin at the comp centre); the camera has no point of interest; its
  orientation is keyed through X / Y / Z Rotation (applied X, then Y, then Z).
  Run with File > Scripts > Run Script File.
* Cinema 4D (.py, Script Manager): y up, z forward (left-handed): z is
  mirrored; cameras keyed through position and HPB rotation tracks.
* Fusion (.setting, paste into the Flow / Nodes view): Camera3D nodes,
  Y up, rotation order as the camera's, aperture in inches.
* LightWave (.lws scene, version 3): y up, z forward (left-handed): z is
  mirrored; heading / pitch / bank in radians, keys linear.
* Softimage XSI (.py, Script Editor, Python): Y up, cameras keyed through
  kine.local, rotation order as the camera's.
* Alembic (.abc): written by Blender in the background (the Blender scene
  script of File > Export > Blender, then Blender's Alembic export); needs
  Blender installed. Without Blender the script is kept for running by hand.

Written from each application's documented scripting interfaces; not run
inside them on the build machine.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import Namer, num
from rexjaw.core.export.scene_eval import Snapshot, footage_pattern
from rexjaw.core.export.transforms import Y_TO_Z_UP, euler_filter, matrix_to_euler

HEADER = "Written by RexJaw Tracker"


def _hfov(cam, i: int) -> float:
    return math.degrees(2 * math.atan(cam.filmback[0] / (2 * float(cam.focal[i]))))


def _vfov(cam, i: int) -> float:
    h_mm = cam.filmback[0] * cam.height / cam.width * cam.pixel_aspect
    return math.degrees(2 * math.atan(h_mm / (2 * float(cam.focal[i]))))


def _points_world(snap: Snapshot) -> list[tuple[str, np.ndarray]]:
    out = []
    for g in snap.groups:
        if g.kind != "camera":
            continue
        W = g.world(0)
        out += [(p.name, W[k]) for k, p in enumerate(g.points)]
    return out


def _object_groups(snap: Snapshot):
    return [g for g in snap.groups if g.kind == "object"]


def _plate(cam) -> str:
    if not cam.plate:
        return ""
    return (footage_pattern(cam.node, "hash") if cam.plate == cam.node.footage else cam.plate).replace("\\", "/")


# ------------------------------------------------------------------ 3ds Max


def _max_matrix(M: np.ndarray) -> str:
    rows = [M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3]]
    return "(matrix3 " + " ".join("[" + ",".join(num(v) for v in r) + "]" for r in rows) + ")"


def write_max(snap: Snapshot, path: Path) -> ExportResult:
    names = Namer(prefix="n")
    L = [f"-- {HEADER}: 3ds Max camera export (units {snap.units}, Z up)", "(", "local f, c, p"]
    L.append(f"frameRate = {int(round(snap.fps))}")
    L.append(f"animationRange = interval {int(snap.out_frames[0])} {int(snap.out_frames[-1])}")
    for cam in snap.cameras:
        n = names(cam.name)
        L += [f"renderWidth = {cam.width}", f"renderHeight = {cam.height}",
              f"renderPixelAspect = {num(cam.pixel_aspect)}",
              f'c = Freecamera name:"{n}"', "c.fovType = 1"]
        L.append("animate on (")
        for i, f in enumerate(cam.out_frames):
            M = Y_TO_Z_UP @ cam.matrices[i]
            L.append(f"  at time {int(f)} (c.transform = {_max_matrix(M)}; c.fov = {num(_hfov(cam, i))})")
        L.append(")")
        if _plate(cam):
            L.append(f'try (backgroundImageFileName = "{_plate(cam)}") catch ()')
    for name, X in _points_world(snap):
        P = Y_TO_Z_UP[:3, :3] @ X
        L.append(f'p = Point name:"{names(name)}" pos:[{num(P[0])},{num(P[1])},{num(P[2])}] size:2 cross:true')
    for g in _object_groups(snap):
        L.append(f'p = Point name:"{names(g.name)}" size:5 box:true')
        L.append("animate on (")
        for i, f in enumerate(snap.out_frames):
            L.append(f"  at time {int(f)} (p.transform = {_max_matrix(Y_TO_Z_UP @ g.matrices[i])})")
        L.append(")")
    L.append(")")
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return ExportResult([str(path)], ["run in 3ds Max: Scripting > Run Script"])


# ------------------------------------------------------------- After Effects

F_AE = np.diag([1.0, -1.0, -1.0])


def _ae_pose(M: np.ndarray, w: int, h: int) -> tuple[list[float], list[float]]:
    """AE position (px) and X / Y / Z Rotation (deg, X applied first)."""
    R = F_AE @ M[:3, :3] @ F_AE
    pos = F_AE @ M[:3, 3] + np.array([w / 2.0, h / 2.0, 0.0])
    rx, ry, rz = matrix_to_euler(R[None], "XYZ")[0]
    return pos.tolist(), [float(rx), float(ry), float(rz)]


def write_after_effects(snap: Snapshot, path: Path) -> ExportResult:
    p0 = snap.primary
    w, h = p0.width, p0.height
    data = {"name": snap.options.shot_name or "RexJaw", "w": w, "h": h, "pa": p0.pixel_aspect, "fps": snap.fps,
            "first": int(snap.out_frames[0]), "n": len(snap.out_frames), "cams": [], "nulls": [], "groups": []}
    for cam in snap.cameras:
        keys = []
        rot_prev = None
        for i, f in enumerate(cam.out_frames):
            pos, rot = _ae_pose(cam.matrices[i], w, h)
            if rot_prev is not None:
                rot = [r + 360.0 * round((q - r) / 360.0) for r, q in zip(rot, rot_prev)]
            rot_prev = rot
            zoom = float(cam.focal[i]) / cam.filmback[0] * w
            keys.append([int(f), pos, rot, zoom])
        data["cams"].append({"name": cam.name, "keys": keys, "plate": _plate(cam)})
    for name, X in _points_world(snap):
        data["nulls"].append([name, (F_AE @ X + [w / 2.0, h / 2.0, 0.0]).tolist()])
    for g in _object_groups(snap):
        data["groups"].append({"name": g.name, "keys": [[int(f), *_ae_pose(g.matrices[i], w, h)]
                                                       for i, f in enumerate(snap.out_frames)]})
    js = AE_SCRIPT.replace("%DATA%", json.dumps(data, separators=(",", ":")))
    path.write_text(js, encoding="utf-8", newline="\n")
    return ExportResult([str(path)], ["run in After Effects: File > Scripts > Run Script File",
                                      "1 scene unit = 1 comp pixel; world origin at the comp centre"])


AE_SCRIPT = """// Written by RexJaw Tracker: After Effects camera export
(function () {
var D = %DATA%;
app.beginUndoGroup("RexJaw camera");
var comp = app.project.items.addComp(D.name, D.w, D.h, D.pa, D.n / D.fps, D.fps);
comp.displayStartTime = D.first / D.fps;
function t(f) { return (f - D.first) / D.fps; }
for (var c = 0; c < D.cams.length; c++) {
  var cd = D.cams[c];
  if (cd.plate) {
    try {
      var io = new ImportOptions(File(cd.plate.replace(/#+/, function (m) { return Array(m.length + 1).join("0"); })));
      io.sequence = cd.plate.indexOf("#") >= 0;
      var item = app.project.importFile(io);
      item.mainSource.conformFrameRate = D.fps;
      comp.layers.add(item).moveToEnd();
    } catch (e) {}
  }
  var cam = comp.layers.addCamera(cd.name, [D.w / 2, D.h / 2]);
  cam.autoOrient = AutoOrientType.NO_AUTO_ORIENT;
  var tr = cam.property("ADBE Transform Group");
  var P = tr.property("ADBE Position"), RX = tr.property("ADBE Rotate X"),
      RY = tr.property("ADBE Rotate Y"), RZ = tr.property("ADBE Rotate Z");
  var Z = cam.property("ADBE Camera Options Group").property("ADBE Camera Zoom");
  var times = [], pv = [], xv = [], yv = [], zv = [], zm = [];
  for (var k = 0; k < cd.keys.length; k++) {
    var K = cd.keys[k];
    times.push(t(K[0])); pv.push(K[1]); xv.push(K[2][0]); yv.push(K[2][1]); zv.push(K[2][2]); zm.push(K[3]);
  }
  P.setValuesAtTimes(times, pv); RX.setValuesAtTimes(times, xv); RY.setValuesAtTimes(times, yv);
  RZ.setValuesAtTimes(times, zv); Z.setValuesAtTimes(times, zm);
}
for (var n = 0; n < D.nulls.length; n++) {
  var nl = comp.layers.addNull(); nl.name = D.nulls[n][0]; nl.threeDLayer = true;
  nl.property("ADBE Transform Group").property("ADBE Position").setValue(D.nulls[n][1]);
}
for (var g = 0; g < D.groups.length; g++) {
  var gd = D.groups[g], gl = comp.layers.addNull(); gl.name = gd.name; gl.threeDLayer = true;
  var gt = gl.property("ADBE Transform Group"), tt = [], gp = [], gx = [], gy = [], gz = [];
  for (var q = 0; q < gd.keys.length; q++) {
    tt.push(t(gd.keys[q][0])); gp.push(gd.keys[q][1]);
    gx.push(gd.keys[q][2][0]); gy.push(gd.keys[q][2][1]); gz.push(gd.keys[q][2][2]);
  }
  gt.property("ADBE Position").setValuesAtTimes(tt, gp);
  gt.property("ADBE Rotate X").setValuesAtTimes(tt, gx);
  gt.property("ADBE Rotate Y").setValuesAtTimes(tt, gy);
  gt.property("ADBE Rotate Z").setValuesAtTimes(tt, gz);
}
comp.openInViewer();
app.endUndoGroup();
})();
"""


# ------------------------------------------------------------------ Cinema 4D

S_Z = np.diag([1.0, 1.0, -1.0])


def write_cinema4d(snap: Snapshot, path: Path) -> ExportResult:
    data = {"fps": snap.fps, "first": int(snap.out_frames[0]), "last": int(snap.out_frames[-1]),
            "cams": [], "nulls": [], "groups": []}

    def mat(M):
        R, t = S_Z @ M[:3, :3] @ S_Z, S_Z @ M[:3, 3]
        return [t.tolist(), R[:, 0].tolist(), R[:, 1].tolist(), R[:, 2].tolist()]

    for cam in snap.cameras:
        data["cams"].append({"name": cam.name, "w": cam.width, "h": cam.height, "aperture": cam.filmback[0],
                             "keys": [[int(f), mat(cam.matrices[i]), float(cam.focal[i])]
                                      for i, f in enumerate(cam.out_frames)], "plate": _plate(cam)})
    for name, X in _points_world(snap):
        data["nulls"].append([name, (S_Z @ X).tolist()])
    for g in _object_groups(snap):
        data["groups"].append({"name": g.name, "keys": [[int(f), mat(g.matrices[i])]
                                                       for i, f in enumerate(snap.out_frames)]})
    path.write_text(C4D_SCRIPT.replace("%DATA%", json.dumps(data, separators=(",", ":"))), encoding="utf-8",
                    newline="\n")
    return ExportResult([str(path)], ["run in Cinema 4D: Extensions > Script Manager, Execute"])


C4D_SCRIPT = '''# Written by RexJaw Tracker: Cinema 4D camera export (Script Manager, Python)
import json
import c4d

D = json.loads(r"""%DATA%""")


def track(obj, pid, sub):
    did = c4d.DescID(c4d.DescLevel(pid, c4d.DTYPE_VECTOR, 0), c4d.DescLevel(sub, c4d.DTYPE_REAL, 0))
    tr = obj.FindCTrack(did)
    if tr is None:
        tr = c4d.CTrack(obj, did)
        obj.InsertTrackSorted(tr)
    return tr.GetCurve()


def key(curve, frame, value, fps):
    k = curve.AddKey(c4d.BaseTime(frame, fps))["key"]
    k.SetValue(curve, value)
    k.SetInterpolation(curve, c4d.CINTERPOLATION_LINEAR)


def animate(doc, obj, keys, fps, focal=False):
    subs = (c4d.VECTOR_X, c4d.VECTOR_Y, c4d.VECTOR_Z)
    pc = [track(obj, c4d.ID_BASEOBJECT_REL_POSITION, s) for s in subs]
    rc = [track(obj, c4d.ID_BASEOBJECT_REL_ROTATION, s) for s in subs]
    fc = None
    if focal:
        did = c4d.DescID(c4d.DescLevel(c4d.CAMERA_FOCUS, c4d.DTYPE_REAL, 0))
        ft = c4d.CTrack(obj, did)
        obj.InsertTrackSorted(ft)
        fc = ft.GetCurve()
    prev = None
    for K in keys:
        off, v1, v2, v3 = (c4d.Vector(*v) for v in K[1])
        obj.SetMg(c4d.Matrix(off, v1, v2, v3))
        p, r = obj.GetRelPos(), obj.GetRelRot()
        if prev is not None:
            r = c4d.utils.GetOptimalAngle(prev, r, c4d.ROTATIONORDER_DEFAULT)
        obj.SetRelRot(r)
        prev = r
        for c, v in zip(pc, (p.x, p.y, p.z)):
            key(c, K[0], v, fps)
        for c, v in zip(rc, (r.x, r.y, r.z)):
            key(c, K[0], v, fps)
        if fc is not None:
            key(fc, K[0], K[2], fps)


def main():
    doc = c4d.documents.GetActiveDocument()
    fps = int(round(D["fps"]))
    doc.SetFps(fps)
    doc.SetMinTime(c4d.BaseTime(D["first"], fps))
    doc.SetMaxTime(c4d.BaseTime(D["last"], fps))
    rd = doc.GetActiveRenderData()
    for cd in D["cams"]:
        cam = c4d.BaseObject(c4d.Ocamera)
        cam.SetName(cd["name"])
        cam[c4d.CAMERAOBJECT_APERTURE] = cd["aperture"]
        doc.InsertObject(cam)
        animate(doc, cam, cd["keys"], fps, focal=True)
        rd[c4d.RDATA_XRES] = cd["w"]
        rd[c4d.RDATA_YRES] = cd["h"]
    for name, p in D["nulls"]:
        n = c4d.BaseObject(c4d.Onull)
        n.SetName(name)
        n.SetAbsPos(c4d.Vector(*p))
        doc.InsertObject(n)
    for g in D["groups"]:
        n = c4d.BaseObject(c4d.Onull)
        n.SetName(g["name"])
        doc.InsertObject(n)
        animate(doc, n, g["keys"], fps)
    c4d.EventAdd()


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------- Fusion

MM_PER_INCH = 25.4


def _spline(name: str, frames, values) -> str:
    keys = ", ".join(f"[{int(f)}] = {{ {num(v)}, Flags = {{ Linear = true }} }}" for f, v in zip(frames, values))
    return f"\t\t{name} = BezierSpline {{\n\t\t\tSplineColor = {{ Red = 255, Green = 128, Blue = 0 }},\n" \
           f"\t\t\tNameSet = true,\n\t\t\tKeyFrames = {{ {keys} }}\n\t\t}},\n"


def write_fusion(snap: Snapshot, path: Path) -> ExportResult:
    names = Namer(prefix="n")
    tools = []
    chans = (("Transform3DOp.Translate.X", 0), ("Transform3DOp.Translate.Y", 1), ("Transform3DOp.Translate.Z", 2),
             ("Transform3DOp.Rotate.X", 3), ("Transform3DOp.Rotate.Y", 4), ("Transform3DOp.Rotate.Z", 5))
    for cam in snap.cameras:
        n = "".join(c for c in names(cam.name) if c.isalnum()) or "Camera"
        inputs = []
        for k, (inp, col) in enumerate(chans):
            sp = f"{n}{inp.split('.', 1)[1].replace('.', '')}"
            inputs.append(f'\t\t\t\t["{inp}"] = Input {{ SourceOp = "{sp}", Source = "Value", }},\n')
            tools.append(_spline(sp, cam.out_frames, cam.channels[:, col]))
        tools.append(_spline(f"{n}FLength", cam.out_frames, cam.focal))
        inputs += [f'\t\t\t\t["Transform3DOp.RotOrder"] = Input {{ Value = FuID {{ "{cam.rotation_order}" }}, }},\n',
                   f'\t\t\t\tFLength = Input {{ SourceOp = "{n}FLength", Source = "Value", }},\n',
                   '\t\t\t\tFilmGate = Input { Value = FuID { "User" }, },\n',
                   f"\t\t\t\tApertureW = Input {{ Value = {num(cam.filmback[0] / MM_PER_INCH)}, }},\n",
                   f"\t\t\t\tApertureH = Input {{ Value = {num(cam.filmback[1] / MM_PER_INCH)}, }},\n",
                   '\t\t\t\tAovType = Input { Value = 1, },\n',
                   f"\t\t\t\t[\"SurfacePlaneInputs.Width\"] = Input {{ Value = {cam.width}, }},\n"]
        tools.append(f"\t\t{n} = Camera3D {{\n\t\t\tInputs = {{\n{''.join(inputs)}\t\t\t}},\n"
                     f"\t\t\tViewInfo = OperatorInfo {{ Pos = {{ 0, 0 }} }},\n\t\t}},\n")
    pts = _points_world(snap)
    if pts:
        locs = []
        for k, (name, X) in enumerate(pts):
            ln = "".join(c for c in names(name) if c.isalnum()) or f"Point{k}"
            locs.append(f"\t\t{ln} = Locator3D {{\n\t\t\tInputs = {{\n"
                        f"\t\t\t\t[\"Transform3DOp.Translate.X\"] = Input {{ Value = {num(X[0])}, }},\n"
                        f"\t\t\t\t[\"Transform3DOp.Translate.Y\"] = Input {{ Value = {num(X[1])}, }},\n"
                        f"\t\t\t\t[\"Transform3DOp.Translate.Z\"] = Input {{ Value = {num(X[2])}, }},\n"
                        f"\t\t\t}},\n\t\t\tViewInfo = OperatorInfo {{ Pos = {{ 110, {33 * (k + 1)} }} }},\n\t\t}},\n")
        tools += locs
    text = f"-- {HEADER}: Fusion camera export (paste into the Nodes view)\n{{\n\tTools = ordered() {{\n" \
           + "".join(tools) + "\t},\n}\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return ExportResult([str(path)], ["Fusion: drag the .setting file onto the Nodes view, or paste its text"])


# ------------------------------------------------------------------- LightWave


def _hpb(M: np.ndarray) -> tuple[float, float, float]:
    """LightWave heading / pitch / bank (radians) of a camera-to-world matrix
    after mirroring z (LightWave camera looks down +z, y up)."""
    fwd = S_Z @ (-M[:3, 2])          # our view direction (-z), z mirrored
    h = math.atan2(fwd[0], fwd[2])
    p = -math.asin(max(-1.0, min(1.0, fwd[1])))
    up = S_Z @ M[:3, 1]
    right0 = np.array([math.cos(h), 0.0, -math.sin(h)])
    up0 = np.cross(fwd, right0)
    b = math.atan2(-float(np.dot(up, right0)), float(np.dot(up, up0)))
    return h, p, b


def _envelope(values, times) -> list[str]:
    L = ["{ Envelope", f"  {len(values)}"]
    L += [f"  Key {num(v)} {num(t)} 3 0 0 0 0 0 0" for v, t in zip(values, times)]
    L += ["  Behaviors 1 1", "}"]
    return L


def _motion(values6, times) -> list[str]:
    L = ["NumChannels 6"]
    for k in range(6):
        L.append(f"Channel {k}")
        L += _envelope(values6[:, k], times)
    return L


def write_lightwave(snap: Snapshot, path: Path) -> ExportResult:
    fps = snap.fps or 24.0
    times = (snap.out_frames - 0) / fps
    L = ["LWSC", "3", "", f"FirstFrame {int(snap.out_frames[0])}", f"LastFrame {int(snap.out_frames[-1])}",
         "FrameStep 1", f"FramesPerSecond {num(fps)}", ""]
    obj = 0
    for name, X in _points_world(snap):
        P = S_Z @ X
        L += [f"AddNullObject 1{obj:07X}", f"{name}", "ShowObject 6 3", "ObjectMotion"]
        L += _motion(np.array([[P[0], P[1], P[2], 0, 0, 0]]), [0.0])
        L.append("")
        obj += 1
    for g in _object_groups(snap):
        rows = []
        prev = None
        for i in range(len(snap.out_frames)):
            hpb = np.array(_hpb(g.matrices[i]))
            if prev is not None:
                hpb = hpb + 2 * np.pi * np.round((prev - hpb) / (2 * np.pi))
            prev = hpb
            rows.append([*(S_Z @ g.matrices[i][:3, 3]), *hpb])
        L += [f"AddNullObject 1{obj:07X}", g.name, "ShowObject 6 3", "ObjectMotion"]
        L += _motion(np.array(rows), times)
        L.append("")
        obj += 1
    for cam in snap.cameras:
        rows, prev = [], None
        for i in range(len(cam.out_frames)):
            hpb = np.array(_hpb(cam.matrices[i]))
            if prev is not None:
                hpb = hpb + 2 * np.pi * np.round((prev - hpb) / (2 * np.pi))
            prev = hpb
            rows.append([*(S_Z @ cam.matrices[i][:3, 3]), *hpb])
        aspect_h = cam.height * cam.pixel_aspect / cam.width
        # LightWave zoom factor: tan(vertical half angle) = 0.8 * (height / width) / zoom
        zooms = [0.8 * aspect_h / math.tan(math.radians(_vfov(cam, i)) / 2) for i in range(len(cam.focal))]
        L += ["AddCamera 30000000", f"CameraName {cam.name}", "ShowCamera 1 -1 0.125490 0.878431 0.125490",
              "CameraMotion"]
        L += _motion(np.array(rows), cam.out_frames / fps)
        L += ["", "ZoomFactor (envelope)"] + _envelope(zooms, cam.out_frames / fps)
        L += [f"FrameSize {cam.width} {cam.height}", f"PixelAspect {num(cam.pixel_aspect)}",
              f"ApertureHeight {num(cam.filmback[0] * aspect_h / 1000.0)}"]
        if _plate(cam):
            L += [f"LoadImage {_plate(cam)}"]
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    return ExportResult([str(path)], ["LightWave Layout: File > Load > Load Items From Scene"])


# ---------------------------------------------------------------- Softimage XSI

ROTORDER_XSI = {"XYZ": 0, "XZY": 1, "YXZ": 2, "YZX": 3, "ZXY": 4, "ZYX": 5}


def write_xsi(snap: Snapshot, path: Path) -> ExportResult:
    data = {"fps": snap.fps, "first": int(snap.out_frames[0]), "last": int(snap.out_frames[-1]), "cams": [],
            "nulls": [[n, X.tolist()] for n, X in _points_world(snap)], "groups": []}
    for cam in snap.cameras:
        data["cams"].append({"name": cam.name, "order": ROTORDER_XSI.get(cam.rotation_order, 4),
                             "w": cam.width, "h": cam.height, "pa": cam.pixel_aspect,
                             "frames": [int(f) for f in cam.out_frames], "ch": np.round(cam.channels, 8).tolist(),
                             "fov": [round(_hfov(cam, i), 8) for i in range(len(cam.focal))]})
    for g in _object_groups(snap):
        order = g.node.rotation_order
        r = euler_filter(matrix_to_euler(g.matrices[:, :3, :3], order), order)
        data["groups"].append({"name": g.name, "order": ROTORDER_XSI.get(order, 4),
                               "frames": [int(f) for f in snap.out_frames],
                               "ch": np.round(np.concatenate([g.matrices[:, :3, 3], r], 1), 8).tolist()})
    text = XSI_SCRIPT.replace("%DATA%", json.dumps(data, separators=(",", ":")))
    path.write_text(text, encoding="utf-8", newline="\n")
    return ExportResult([str(path)], ["run in Softimage: Script Editor, language Python, Run"])


XSI_SCRIPT = '''# Written by RexJaw Tracker: Softimage XSI camera export (Script Editor, Python)
import json
xsi = Application
D = json.loads(r"""%DATA%""")
CH = ("posx", "posy", "posz", "rotx", "roty", "rotz")

def keys(obj, frames, rows):
    for k, c in enumerate(CH):
        p = obj.Kinematics.Local.Parameters(c)
        fc = p.AddFCurve2([v for f, r in zip(frames, rows) for v in (f, r[k])])
        fc.Interpolation = 2

for cd in D["cams"]:
    cam = xsi.GetPrimCamera("Camera", cd["name"])
    cam.Kinematics.Local.Parameters("rotorder").Value = cd["order"]
    keys(cam, cd["frames"], cd["ch"])
    cam.Parameters("fovtype").Value = 1
    cam.Parameters("fov").AddFCurve2([v for f, x in zip(cd["frames"], cd["fov"]) for v in (f, x)])
    cam.Parameters("aspect").Value = float(cd["w"]) / cd["h"] / cd["pa"]
for name, p in D["nulls"]:
    n = xsi.ActiveSceneRoot.AddNull(name)
    for c, v in zip(CH[:3], p):
        n.Kinematics.Local.Parameters(c).Value = v
for g in D["groups"]:
    n = xsi.ActiveSceneRoot.AddNull(g["name"])
    n.Kinematics.Local.Parameters("rotorder").Value = g["order"]
    keys(n, g["frames"], g["ch"])
xsi.SetValue("PlayControl.In", D["first"])
xsi.SetValue("PlayControl.Out", D["last"])
'''


# --------------------------------------------------------------------- Alembic


def find_blender() -> str | None:
    exe = os.environ.get("REXJAW_BLENDER") or shutil.which("blender")
    if exe:
        return exe
    for root in (Path(os.environ.get("ProgramFiles", r"C:\\Program Files")) / "Blender Foundation",
                 Path("/Applications/Blender.app/Contents/MacOS"), Path("/usr/bin")):
        if root.is_dir():
            hits = sorted(root.glob("**/blender.exe")) + sorted(root.glob("blender"))
            if hits:
                return str(hits[-1])
    return None


ABC_TAIL = '''

# ---- RexJaw: Alembic export ----
import bpy as _bpy
for _o in list(_bpy.data.objects):             # Blender's start-up cube, light and camera
    if _o.users_collection and all(c.name == "Collection" for c in _o.users_collection):
        _bpy.data.objects.remove(_o, do_unlink=True)
_bpy.ops.wm.alembic_export(filepath=%(abc)r, start=%(first)d, end=%(last)d, selected=False,
                           flatten=False, uvs=True, normals=True, face_sets=False, global_scale=1.0)
'''


def write_alembic(snap: Snapshot, path: Path) -> ExportResult:
    from rexjaw.core.export.blender import write_blender

    script = path.with_name(path.stem + "_alembic_blender.py")
    write_blender(snap, script)
    with open(script, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(ABC_TAIL % {"abc": str(path.resolve()), "first": int(snap.out_frames[0]),
                             "last": int(snap.out_frames[-1])})
    exe = find_blender()
    if exe is None:
        return ExportResult([str(script)], ["Blender not found: run the script with "
                                            "blender -b --factory-startup --python <script> to write the .abc"])
    r = subprocess.run([exe, "-b", "--factory-startup", "--python", str(script)], capture_output=True, text=True,
                       timeout=600)
    if r.returncode != 0 or not path.is_file():
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
        raise RuntimeError("Blender could not write the Alembic file: " + " | ".join(tail))
    script.unlink(missing_ok=True)
    return ExportResult([str(path)], [f"written by {exe}", "Alembic is Y up; lengths in metres (Blender's units)"])


for _fmt in (ExportFormat("max", "3DS MAX script (.ms)", ".ms", "cm", write_max,
                          "MAXScript that builds the cameras, points and object groups in 3ds Max."),
             ExportFormat("aftereffects", "After Effects script (.jsx)", ".jsx", "cm", write_after_effects,
                          "ExtendScript that builds a comp with the cameras and 3D nulls in After Effects."),
             ExportFormat("cinema4d", "Cinema 4D script (.py)", ".py", "cm", write_cinema4d,
                          "Script Manager script that builds the cameras and nulls in Cinema 4D."),
             ExportFormat("fusion", "Fusion nodes (.setting)", ".setting", "", write_fusion,
                          "Camera3D and Locator3D nodes to paste into Fusion."),
             ExportFormat("lightwave", "LightWave scene (.lws)", ".lws", "m", write_lightwave,
                          "LightWave Layout scene with the cameras and nulls."),
             ExportFormat("xsi", "Softimage XSI script (.py)", ".py", "cm", write_xsi,
                          "Python script that builds the cameras and nulls in Softimage."),
             ExportFormat("alembic", "Alembic (.abc)", ".abc", "m", write_alembic,
                          "Alembic cache written by Blender in the background.")):
    register_format(_fmt)
