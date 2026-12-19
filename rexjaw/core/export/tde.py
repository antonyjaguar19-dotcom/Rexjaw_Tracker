"""3DEqualizer hand-over: an open JSON interchange file plus an import script.

We never read or write 3DE's own project format.  Instead:

* `<name>.rjx.json` - RexJaw interchange, documented below, readable by any tool;
* `<name>_3de_import.py` - a script the artist runs inside 3DEqualizer4
  (Python console, or installed as a custom script) that builds cameras,
  lenses, point groups, points, 2D tracks, 3D positions and the camera path
  through 3DE's public `tde4` Python API.  It looks for the JSON next to
  itself.  The script is written from the public API documentation and is
  UNTESTED INSIDE 3DE (not available on the build machine).  Every API call
  goes through a guard that reports a missing or changed function instead of
  stopping the import.

Interchange file (format "rexjaw-interchange", version 1):

    {"format": "rexjaw-interchange", "version": 1, "units": "cm",
     "cameras": [{"id", "name", "footage" (#### pattern), "first", "last", "fps",
                  "width", "height", "pixel_aspect", "filmback_cm": [w, h],
                  "lens": {"name", "model", "focal_cm", "focus_cm", "center_offset_cm",
                           "squeeze", "distortion": {param: value},
                           "animated": {param: [[frame, value], ...]}},
                  "frames": [plate frames], "focal_cm": [per frame],
                  "position": [[x, y, z] per frame], "rotation": [3x3 per frame],
                  "euler_deg": [[rx, ry, rz] per frame], "rotation_order": "ZXY"}],
     "groups": [{"id", "name", "kind", "frames", "position", "rotation",   (object groups)
                 "points": [{"id", "name", "color", "weight", "passive", "solved",
                             "position" (group space), "survey", "survey_position",
                             "tracks": {camera_id: [[frame, x, y, status], ...]}}]}]}

2D positions in "tracks" are 3DE-style: normalised 0..1, origin bottom-left
(x = px / width, y = 1 - py / height).  status is "keyframe" or "tracked".
Matrices are camera-to-world (or group local-to-world), row-major.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rexjaw.core.track import weights as W_
from rexjaw.core.export import ExportFormat, ExportResult, register_format
from rexjaw.core.export._util import HEADER_NOTE
from rexjaw.core.export.scene_eval import Snapshot, footage_pattern
from rexjaw.core.lens import lens_params

FORMAT = "rexjaw-interchange"


def _r(a, nd=10):
    a = np.asarray(a, float)
    return np.round(a, nd).tolist()


def build_data(snap: Snapshot) -> dict:
    cams = []
    for cam in snap.cameras:
        n = cam.node
        lens = cam.lens
        ld = None
        if lens is not None:
            anim = {}
            for ch, c in lens.curves.items():
                if ch.startswith("dist:") and len(c):
                    anim[ch[5:]] = [[int(f), float(v)] for f, v in zip(c.frames, c.values)]
            ld = {"name": lens.name, "model": lens.model, "focal_cm": lens.focal_mm / 10.0,
                  "focus_cm": lens.focus_m * 100.0,
                  "center_offset_cm": [lens.center_offset[0] / 10.0, lens.center_offset[1] / 10.0],
                  "squeeze": lens.squeeze, "distortion": lens_params(lens, float(cam.frames[0])),
                  "animated": anim}
        cams.append({
            "id": n.id, "name": cam.name, "footage": footage_pattern(n, "hash") or cam.plate,
            "first": int(n.first_frame), "last": int(n.last_frame), "fps": cam.fps,
            "width": cam.width, "height": cam.height, "pixel_aspect": cam.pixel_aspect,
            "filmback_cm": [cam.filmback[0] / 10.0, cam.filmback[0] / 10.0 * cam.height / (cam.width * cam.pixel_aspect)], "lens": ld,
            "frames": [int(f) for f in cam.frames],
            "focal_cm": _r(cam.focal / 10.0),
            "position": _r(cam.matrices[:, :3, 3]), "rotation": _r(cam.matrices[:, :3, :3]),
            "euler_deg": _r(cam.channels[:, 3:]), "rotation_order": cam.rotation_order,
        })
    groups = []
    for g in snap.groups:
        pts = []
        for p in g.points:
            node = p.node
            tracks = {}
            for cid, tr in node.tracks.items():
                cam = next((c for c in snap.cameras if c.node.id == cid), None)
                if cam is None:
                    continue
                rows = []
                for f, xy, ok, key in zip(tr.frames, tr.xy, tr.valid, tr.keyed):
                    if ok:
                        rows.append([int(f), round(float(xy[0]) / cam.width, 12),
                                     round(1.0 - float(xy[1]) / cam.height, 12),
                                     "keyframe" if key else "tracked"])
                tracks[cid] = rows
            pts.append({"id": node.id, "name": p.name, "color": p.color, "weight": W_.static_weight(node, next(iter(node.tracks), "")),
                        "passive": node.passive, "solved": node.solved, "position": _r(p.local),
                        "survey": node.survey,
                        "survey_position": _r(np.asarray(node.survey_pos, float) * snap.factor),
                        "tracks": tracks})
        gd = {"id": g.node.id, "name": g.name, "kind": g.kind, "points": pts}
        if g.kind != "camera":
            gd["frames"] = [int(f) for f in snap.frames]
            gd["position"] = _r(g.matrices[:, :3, 3])
            gd["rotation"] = _r(g.matrices[:, :3, :3])
        groups.append(gd)
    return {"format": FORMAT, "version": 1, "units": snap.units, "note": HEADER_NOTE,
            "cameras": cams, "groups": groups}


IMPORT_SCRIPT = r'''# 3DE4.script.name: Import RexJaw Interchange...
# 3DE4.script.comment: Builds cameras, lenses, point groups, 2D tracks and 3D data from a RexJaw .rjx.json file.
"""Import a RexJaw Tracker interchange file into 3DEqualizer4.  %(note)s

UNTESTED INSIDE 3DEQUALIZER: written from the public tde4 Python API
documentation.  Run it from 3DE's Python console or install it as a custom
script.  It reads %(json)r from the folder this script is in, or asks for a
file.  Any tde4 function that is missing or fails is reported and skipped.
"""
import json
import os

import tde4

JSON_NAME = %(json)r
MODELS = {   # RexJaw model -> 3DE lens model name (public names of the LDPK models)
    "classic": "3DE Classic LD Model",
    "radial_standard_deg4": "3DE4 Radial - Standard, Degree 4",
    "radial_fisheye_deg8": "3DE4 Radial - Fisheye, Degree 8",
    "anamorphic_standard_deg4": "3DE4 Anamorphic - Standard, Degree 4",
    "anamorphic_deg6": "3DE4 Anamorphic, Degree 6",
    "anamorphic_rescaled_deg4": "3DE4 Anamorphic - Rescaled, Degree 4",
}
PROBLEMS = []


def call(name, *args):
    fn = getattr(tde4, name, None)
    if fn is None:
        PROBLEMS.append("tde4.%%s is not available" %% name)
        return None
    try:
        return fn(*args)
    except Exception as exc:
        PROBLEMS.append("tde4.%%s%%r failed: %%s" %% (name, args[:2], exc))
        return None


def find_json():
    here = os.path.dirname(os.path.abspath(globals().get("__file__", "") or "."))
    path = os.path.join(here, JSON_NAME)
    if os.path.isfile(path):
        return path
    return call("postFileRequester", "Open RexJaw interchange", "*.json")


def build(data):
    cams = {}
    for c in data["cameras"]:
        cam = call("createCamera", "SEQUENCE")
        cams[c["id"]] = (cam, c)
        call("setCameraName", cam, c["name"])
        call("setCameraPath", cam, c["footage"])
        call("setCameraSequenceAttr", cam, c["first"], c["last"], 1)
        call("setCameraFPS", cam, c["fps"])
        lens = call("createLens")
        L = c.get("lens") or {}
        call("setLensName", lens, L.get("name") or (c["name"] + " lens"))
        call("setLensFBackWidth", lens, c["filmback_cm"][0])
        call("setLensFBackHeight", lens, c["filmback_cm"][1])
        call("setLensPixelAspect", lens, c["pixel_aspect"])
        call("setLensFocalLength", lens, L.get("focal_cm", c["focal_cm"][0]))
        if L.get("center_offset_cm"):
            call("setLensLensCenterX", lens, L["center_offset_cm"][0])
            call("setLensLensCenterY", lens, L["center_offset_cm"][1])
        model = MODELS.get(L.get("model", "none"))
        if model:
            call("setLensLDModel", lens, model)
            for k, v in (L.get("distortion") or {}).items():
                call("setLensLDAdjustableParameter", lens, k, L["focal_cm"], L["focus_cm"], v)
        call("setCameraLens", cam, lens)
        if len(set(c["focal_cm"])) > 1:
            call("setCameraZoomingFlag", cam, 1)
            for i, f in enumerate(c["frames"]):
                call("setCameraFocalLength", cam, f - c["first"] + 1, c["focal_cm"][i])

    for g in data["groups"]:
        pg = call("createPGroup", "CAMERA" if g["kind"] == "camera" else "OBJECT")
        call("setPGroupName", pg, g["name"])
        for p in g["points"]:
            pt = call("createPoint", pg)
            call("setPointName", pg, pt, p["name"])
            if p.get("survey") == "exact":
                call("setPointSurveyMode", pg, pt, "SURVEY_EXACT")
                call("setPointSurveyPosition3D", pg, pt, p["survey_position"])
            elif p.get("survey") == "approximate":
                call("setPointSurveyMode", pg, pt, "SURVEY_APPROX")
                call("setPointSurveyPosition3D", pg, pt, p["survey_position"])
            elif p.get("survey") == "lineup":
                call("setPointSurveyMode", pg, pt, "SURVEY_LINEUP")
                call("setPointSurveyPosition3D", pg, pt, p["survey_position"])
            if p.get("solved"):
                call("setPointCalculated3D", pg, pt, 1)
                call("setPointCalcPosition3D", pg, pt, p["position"])
            for cid, rows in p.get("tracks", {}).items():
                if cid not in cams:
                    continue
                cam, c = cams[cid]
                for frame, x, y, status in rows:
                    f3 = frame - c["first"] + 1
                    call("setPointPosition2D", pg, pt, cam, f3, [x, y])
                    call("setPointStatus2D", pg, pt, cam, f3,
                         "POINT_KEYFRAME" if status == "keyframe" else "POINT_TRACKED")
        if g["kind"] == "camera":
            for cam, c in cams.values():
                for i, frame in enumerate(c["frames"]):
                    f3 = frame - c["first"] + 1
                    call("setPGroupPosition3D", pg, cam, f3, c["position"][i])
                    call("setPGroupRotation3D", pg, cam, f3, c["rotation"][i])
        else:
            for cam, c in cams.values():
                for i, frame in enumerate(g.get("frames", [])):
                    f3 = frame - c["first"] + 1
                    call("setPGroupPosition3D", pg, cam, f3, g["position"][i])
                    call("setPGroupRotation3D", pg, cam, f3, g["rotation"][i])
    call("updateGUI")


def main():
    path = find_json()
    if not path:
        return
    with open(path) as fh:
        data = json.load(fh)
    if data.get("format") != "rexjaw-interchange":
        raise RuntimeError("%%s is not a RexJaw interchange file" %% path)
    build(data)
    if PROBLEMS:
        print("RexJaw import finished with %%d problem(s):" %% len(PROBLEMS))
        for p in PROBLEMS[:50]:
            print("  " + p)
    else:
        print("RexJaw import finished")


main()
'''


def write_tde(snap: Snapshot, path: Path) -> ExportResult:
    stem = path.name
    for suf in (".json", ".rjx"):
        if stem.lower().endswith(suf):
            stem = stem[: -len(suf)]
    jpath = path.parent / f"{stem}.rjx.json"
    spath = path.parent / f"{stem}_3de_import.py"
    jpath.write_text(json.dumps(build_data(snap), indent=1), encoding="utf-8", newline="\n")
    spath.write_text(IMPORT_SCRIPT % {"note": HEADER_NOTE, "json": jpath.name}, encoding="utf-8",
                     newline="\n")
    return ExportResult([str(jpath), str(spath)],
                        ["run the _3de_import.py script inside 3DEqualizer4 (untested inside 3DE)"])


register_format(ExportFormat(
    "3de", "3DEqualizer (JSON + import script)", ".rjx.json", "cm", write_tde,
    "Open JSON interchange plus a script that builds the project through 3DE's public API."))
