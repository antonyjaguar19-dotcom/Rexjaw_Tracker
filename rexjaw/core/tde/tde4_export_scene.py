# 3DE4.script.name: Export Scene for RexJaw...
# 3DE4.script.comment: Writes the open 3DEqualizer project (cameras, lenses, 2D tracks, survey, solved 3D, object groups, 3D models and 3DE's own backprojections) to a RexJaw .3de.json file.
"""Export the open 3DEqualizer4 project for RexJaw Tracker's "Open 3DEqualizer Scene".

Run it inside 3DEqualizer4: from the Python console (execfile / exec), or
install it as a custom script (copy it to a folder on 3DE's script path; it
appears in the menu as "Export Scene for RexJaw...").

It uses only 3DE's public tde4 Python API. RexJaw never reads 3DE's own
project format. It writes one JSON file (format "rexjaw-3de-scene") holding:

* cameras: footage, frame range, plate size, solved pose and focal per frame
* lenses: model, parameters (per frame when the distortion is dynamic),
  filmback, pixel aspect, lens centre, plus a grid of 3DE's own
  remove-distortion samples so RexJaw can check its lens maths against 3DE
* point groups (camera and object) with their pose per frame
* points: 2D tracks per camera, survey data, calculated 3D position, and 3DE's
  backprojection of the solved point per frame (with and without distortion),
  which is what RexJaw compares its own projection against
* 3D models: file path, or vertices and faces, and their placement

UNTESTED INSIDE 3DEQUALIZER: written from the public tde4 documentation
(3DE4 R5 and later; Python 2.7 and 3). Every tde4 call goes through a guard,
so a missing or changed function is listed under "problems" in the JSON (and
printed) instead of stopping the export. The list of tde4 functions found is
saved too ("api"), to make fixing this script easy.
"""
import json
import os

import tde4

FORMAT = "rexjaw-3de-scene"
VERSION = 1
SCRIPT_VERSION = "1.1"
SAMPLES = (17, 11)          # lens check grid (x, y)
PROBLEMS = []
_SEEN = set()
OBJ = {}                     # str(id) -> the tde4 id object (ids are kept as 3DE gives them)


def call(name, *args):
    """tde4.<name>(*args), or None (and a note in PROBLEMS) if missing or failing."""
    fn = getattr(tde4, name, None)
    if fn is None:
        if name not in _SEEN:
            _SEEN.add(name)
            PROBLEMS.append("tde4.%s is not available" % name)
        return None
    try:
        return fn(*args)
    except Exception as exc:  # noqa: BLE001 - report every failure, keep going
        key = (name, str(exc))
        if key not in _SEEN:
            _SEEN.add(key)
            PROBLEMS.append("tde4.%s%r failed: %s" % (name, tuple(args[:3]), exc))
        return None


def first(*names_args):
    """The first of several (name, args) alternatives that works and returns a
    value. Signatures differ between 3DE releases, so a failing alternative is
    only reported when none of them works."""
    errors = []
    for name, args in names_args:
        fn = getattr(tde4, name, None)
        if fn is None:
            errors.append("tde4.%s is not available" % name)
            continue
        try:
            v = fn(*args)
        except Exception as exc:  # noqa: BLE001
            errors.append("tde4.%s with %d arguments failed: %s" % (name, len(args), exc))
            continue
        if v is not None:
            return v
    if errors:
        key = "first:" + "|".join(n for n, _a in names_args)
        if key not in _SEEN:
            _SEEN.add(key)
            PROBLEMS.append("; ".join(errors))
    return None


def num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def vec(v, n=3):
    if v is None:
        return None
    try:
        out = [float(x) for x in v]
    except (TypeError, ValueError):
        return None
    return out if len(out) == n else None


def mat3(v):
    if v is None:
        return None
    try:
        rows = [[float(x) for x in r] for r in v]
    except (TypeError, ValueError):
        return None
    if len(rows) == 3 and all(len(r) == 3 for r in rows):
        return rows
    return None


def progress(text, pct):
    if getattr(tde4, "postProgressRequesterAndContinue", None) is not None and pct == 0:
        call("postProgressRequesterAndContinue", "Export for RexJaw", text, 100, "Stop")
    elif getattr(tde4, "updateProgressRequester", None) is not None:
        call("updateProgressRequester", int(pct), text)


# ------------------------------------------------------------------ cameras


def cameras():
    out = []
    for cam in call("getCameraList", 0) or []:
        n = int(num(call("getCameraNoFrames", cam), 0))
        attr = call("getCameraSequenceAttr", cam) or [1, n, 1]
        start, end, step = int(num(attr[0], 1)), int(num(attr[1], n)), int(num(attr[2], 1)) or 1
        lens = call("getCameraLens", cam)
        OBJ[str(cam)] = cam
        frames = list(range(1, n + 1))
        focal = [num(call("getCameraFocalLength", cam, f)) for f in frames]
        focus = [num(first(("getCameraFocus", (cam, f)), ("getLensFocus", (lens,)))) for f in frames]
        out.append({
            "id": str(cam), "name": call("getCameraName", cam) or "Camera",
            "type": call("getCameraType", cam) or "SEQUENCE",
            "footage": call("getCameraPath", cam) or "",
            "start": start, "end": end, "step": step,
            "frame_offset": int(num(call("getCameraFrameOffset", cam), 1)),
            "fps": num(call("getCameraFPS", cam), 24.0),
            "width": int(num(call("getCameraImageWidth", cam), 0)),
            "height": int(num(call("getCameraImageHeight", cam), 0)),
            "lens": str(lens) if lens is not None else "",
            "zooming": bool(call("getCameraZoomingFlag", cam)),
            "frames": frames, "focal_cm": focal, "focus_cm": focus,
        })
    return out


# ------------------------------------------------------------------- lenses


def model_params(model):
    """(names, {name: type}) of a lens model's parameters. Values are read for
    every parameter; non-numeric ones are dropped when their value is read."""
    names, types = [], {}
    k = int(num(call("getLDModelNoParameters", model), 0))
    for i in range(k):
        name = call("getLDModelParameterName", model, i)
        if not name:
            continue
        types[name] = str(call("getLDModelParameterType", model, name))
        names.append(name)
    return names, types


def lens_samples(cam, frame, w, h):
    """3DE's remove-distortion on a grid of plate positions (unit coordinates)."""
    nx, ny = SAMPLES
    plate, ideal = [], []
    for j in range(ny):
        for i in range(nx):
            p = [i / float(nx - 1), j / float(ny - 1)]
            u = vec(call("removeDistortion2D", cam, frame, p), 2)
            if u is None:
                return None
            plate.append(p)
            ideal.append(u)
    return {"camera": str(cam), "frame": frame, "plate_unit": plate, "ideal_unit": ideal}


def lenses(cams):
    out = []
    users = {}
    for c in cams:
        users.setdefault(c["lens"], []).append(c)
    for lens in call("getLensList", 0) or []:
        model = call("getLensLDModel", lens) or ""
        focal = num(call("getLensFocalLength", lens))
        focus = num(call("getLensFocus", lens))
        names, types = model_params(model) if model else ([], {})
        params = {}
        for name in names:
            v = call("getLensLDAdjustableParameter", lens, name, focal, focus)
            try:
                params[name] = float(v)
            except (TypeError, ValueError):
                pass
        names = [n for n in names if n in params]
        mode = call("getLensDynamicDistortionMode", lens) or "DISTORTION_STATIC"
        per_frame = {}
        samples = []
        for c in users.get(str(lens), []):
            if str(mode) != "DISTORTION_STATIC" and names:
                per = {}
                for name in names:
                    per[name] = [num(call("getLensLDAdjustableParameter", lens, name, fc, fo))
                                 for fc, fo in zip(c["focal_cm"], c["focus_cm"])]
                per_frame[c["id"]] = per
            cam = OBJ[c["id"]]
            for f in sorted(set([1, max(1, len(c["frames"]) // 2), max(1, len(c["frames"]))])):
                s = lens_samples(cam, f, c["width"], c["height"])
                if s is not None:
                    samples.append(s)
        out.append({
            "id": str(lens), "name": call("getLensName", lens) or "Lens", "model": model,
            "focal_cm": focal, "focus_cm": focus,
            "filmback_cm": [num(call("getLensFBackWidth", lens)), num(call("getLensFBackHeight", lens))],
            "pixel_aspect": num(call("getLensPixelAspect", lens), 1.0),
            "center_cm": [num(call("getLensLensCenterX", lens)), num(call("getLensLensCenterY", lens))],
            "dynamic": str(mode), "params": params, "param_types": types, "per_frame": per_frame,
            "samples": samples,
        })
    return out


# ------------------------------------------------------------ point groups


def track(pg, p, cam, n):
    rows = []
    block = call("getPointPosition2DBlock", pg, p, cam, 1, n) if n else None
    for f in range(1, n + 1):
        if not call("isPointPos2DValid", pg, p, cam, f):
            continue
        xy = vec(block[f - 1], 2) if block is not None and len(block) >= f else None
        if xy is None:
            xy = vec(call("getPointPosition2D", pg, p, cam, f), 2)
        if xy is None:
            continue
        status = call("getPointStatus2D", pg, p, cam, f) or "POINT_TRACKED"
        rows.append([f, xy[0], xy[1], str(status)])
    return rows


def backprojection(pg, p, cam, n, distort):
    rows = []
    for f in range(1, n + 1):
        xy = vec(call("calcPointBackProjection2D", pg, p, cam, f, 1 if distort else 0), 2)
        if xy is not None:
            rows.append([f, xy[0], xy[1]])
    return rows


def models(pg, cams):
    out = []
    cam0 = OBJ[cams[0]["id"]] if cams else None
    for m in call("get3DModelList", pg, 0) or []:
        d = {"id": str(m), "name": call("get3DModelName", pg, m) or "Model",
             "file": first(("get3DModelFilepath", (pg, m)), ("get3DModelReferenceFilepath", (pg, m))) or "",
             "visible": bool(call("get3DModelVisibleFlag", pg, m) if getattr(tde4, "get3DModelVisibleFlag", None)
                             else True)}
        col = call("get3DModelColor", pg, m)            # [r, g, b, a]
        if col:
            d["color"] = [float(c) for c in col][:4]
        flags = call("get3DModelRenderingFlags", pg, m)   # [points, lines, polygons]
        if flags:
            d["render_flags"] = [int(f) for f in flags][:3]
        if cam0 is not None:
            d["position"] = vec(first(("get3DModelPosition3D", (pg, m, cam0, 1)), ("get3DModelPosition3D", (pg, m))))
            d["rotation_scale"] = mat3(first(("get3DModelRotationScale3D", (pg, m)),
                                             ("get3DModelRotationScale3D", (pg, m, cam0, 1))))
        nv = int(num(call("get3DModelNoVertices", pg, m), 0))
        verts = []
        for i in range(nv):
            v = vec(first(("get3DModelVertex", (pg, m, i, cam0, 1)), ("get3DModelVertex", (pg, m, i))))
            if v is None:
                verts = []
                break
            verts.append(v)
        d["vertices"] = verts
        faces = []
        nf = int(num(call("get3DModelNoFaces", pg, m), 0)) if getattr(tde4, "get3DModelNoFaces", None) else 0
        for i in range(nf):
            f = first(("get3DModelFaceVertexIndices", (pg, m, i)), ("get3DModelFace", (pg, m, i)))
            if f:
                faces.append([int(x) for x in f])
        if not faces:
            nl = int(num(call("get3DModelNoLines", pg, m), 0)) if getattr(tde4, "get3DModelNoLines", None) else 0
            lines = []
            for i in range(nl):
                ln = first(("get3DModelLineVertexIndices", (pg, m, i)), ("get3DModelLine", (pg, m, i)))
                if ln:
                    lines.append([int(x) for x in ln])
            d["lines"] = lines
        d["faces"] = faces
        out.append(d)
    return out


def calculated(pg, p):
    """Whether 3DE has a calculated 3D position for the point (the call's name
    differs between releases)."""
    v = first(("isPointCalculated3D", (pg, p)), ("getPointCalculated3D", (pg, p)))
    if v is None and getattr(tde4, "getPointCalculated3DStatus", None) is not None:
        st = str(call("getPointCalculated3DStatus", pg, p) or "").upper()
        return "CALCULATED" in st and "NOT" not in st
    return bool(v)


def groups(cams):
    out = []
    pgs = call("getPGroupList", 0) or []
    total = max(1, len(pgs))
    for gi, pg in enumerate(pgs):
        progress("Point group %d of %d" % (gi + 1, total), 10 + 80.0 * gi / total)
        kind = str(call("getPGroupType", pg) or "CAMERA")
        g = {"id": str(pg), "name": call("getPGroupName", pg) or "Group", "kind": kind,
             "position": {}, "rotation": {}, "points": [], "models": models(pg, cams)}
        for c in cams:
            cam = OBJ[c["id"]]
            pos, rot = [], []
            for f in c["frames"]:
                pos.append(vec(call("getPGroupPosition3D", pg, cam, f)))
                rot.append(mat3(call("getPGroupRotation3D", pg, cam, f)))
            g["position"][c["id"]] = pos
            g["rotation"][c["id"]] = rot
        pts = call("getPointList", pg, 0) or []
        for p in pts:
            d = {"id": str(p), "name": call("getPointName", pg, p) or "Point",
                 "calc_mode": str(call("getPointCalcMode", pg, p) or "CALC_ACTIVE"),
                 "weight": num(call("getPointWeight", pg, p), 1.0) if getattr(tde4, "getPointWeight", None) else 1.0,
                 "survey": str(call("getPointSurveyMode", pg, p) or "SURVEY_FREE"),
                 "survey_position": vec(call("getPointSurveyPosition3D", pg, p)),
                 "calculated": calculated(pg, p),
                 "position": vec(call("getPointCalcPosition3D", pg, p)),
                 "tracks": {}, "backprojection": {}, "backprojection_ideal": {}}
            for c in cams:
                cam = OBJ[c["id"]]
                n = len(c["frames"])
                rows = track(pg, p, cam, n)
                if not rows:
                    continue
                d["tracks"][c["id"]] = rows
                if d["calculated"]:
                    d["backprojection"][c["id"]] = backprojection(pg, p, cam, n, True)
                    d["backprojection_ideal"][c["id"]] = backprojection(pg, p, cam, n, False)
            g["points"].append(d)
        out.append(g)
    return out


# --------------------------------------------------------------------- main


def scene_node():
    return {"position": vec(call("getScenePosition3D")) if getattr(tde4, "getScenePosition3D", None) else None,
            "rotation": mat3(call("getSceneRotation3D")) if getattr(tde4, "getSceneRotation3D", None) else None,
            "scale": num(call("getSceneScale3D"), 1.0) if getattr(tde4, "getSceneScale3D", None) else 1.0}


def build():
    progress("Cameras", 0)
    cams = cameras()
    progress("Lenses", 5)
    lens_list = lenses(cams)
    grp = groups(cams)
    return {
        "format": FORMAT, "version": VERSION, "script_version": SCRIPT_VERSION,
        "source": "3DEqualizer4 " + str(call("get3DEVersion") or ""),
        "project": call("getProjectPath") or "", "units": "cm",
        "conventions": {"2d": "unit coordinates, origin bottom-left", "3d": "cm, y up",
                        "rotation": "3x3 as returned by getPGroupRotation3D (rows)",
                        "frames": "3DE frame index, 1 = first frame of the camera"},
        "scene": scene_node(), "cameras": cams, "lenses": lens_list, "groups": grp,
        "api": sorted(n for n in dir(tde4) if not n.startswith("_")),
        "problems": PROBLEMS,
    }


def out_path():
    path = os.environ.get("REXJAW_3DE_OUT", "")
    if path:
        return path
    proj = call("getProjectPath") or ""
    default = (os.path.splitext(proj)[0] + ".3de.json") if proj else "scene.3de.json"
    req = getattr(tde4, "postFileRequester", None)
    if req is not None:
        try:
            got = req("Export scene for RexJaw", "*.json", default)
        except TypeError:
            got = req("Export scene for RexJaw", "*.json")
        return got or ""
    return default


def main():
    path = out_path()
    if not path:
        return None
    if not path.lower().endswith(".json"):
        path += ".3de.json"
    data = build()
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1)
    call("unpostProgressRequester") if getattr(tde4, "unpostProgressRequester", None) else None
    msg = "RexJaw export written to %s" % path
    if PROBLEMS:
        msg += " with %d problem(s); see the console" % len(PROBLEMS)
        for p in PROBLEMS[:60]:
            print("  " + p)
    print(msg)
    if getattr(tde4, "postQuestionRequester", None) is not None and not os.environ.get("REXJAW_3DE_OUT"):
        call("postQuestionRequester", "Export for RexJaw", msg, "Ok")
    return path


main()
