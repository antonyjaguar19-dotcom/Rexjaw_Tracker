"""A stand-in for 3DEqualizer's tde4 module, backed by a solved RexJaw project.

It answers the public tde4 calls the export script makes, with values a 3DE
project of the same shot would hold (cm, unit coordinates from the bottom
left, frames from 1). Backprojections and remove-distortion samples come from
RexJaw's own maths, so an import of the result must reproduce them exactly.

Modes mimic readings 3DE might use: rotations handed out transposed, object
group poses relative to the camera.
"""
from __future__ import annotations

import os
import runpy
import sys
import types

import numpy as np

from rexjaw.core import lens as lensmod
from rexjaw.core.geometry import xform
from rexjaw.core.geometry.mesh import make_primitive
from rexjaw.core.scene import Curve, Mesh, Track2D
from rexjaw.core.solve import transforms as T
from rexjaw.core.tde.scene_import import SCRIPT_PATH

NAMES = {"radial_standard_deg4": "3DE4 Radial - Standard, Degree 4", "classic": "3DE Classic LD Model"}


def shot(n_frames=16, n_points=24, seed=0, distortion=True, object_group=True, mesh=True):
    """Solved project: camera, lens with distortion, camera points, a moving object."""
    from tests.phase9_util import solved_shot

    s, _truth, cam, _pts = solved_shot(n_frames, n_points, seed)
    p = s.project
    cam.width, cam.height = 1920, 1080
    lens = p.find(cam.lens_id)
    if distortion:
        lens.model = "radial_standard_deg4"
        lens.distortion = {"Distortion - Degree 2": 0.04, "Quartic Distortion - Degree 4": -0.008,
                           "U - Degree 2": 0.002}
    if object_group:
        g = s.add_group("object", name="Prop", camera_id=cam.id)
        frames = np.arange(1, n_frames + 1, dtype=float)
        for ch, vals in (("tx", 20 + 1.5 * frames), ("ty", -10 + 0.2 * frames), ("tz", -480 + 0.0 * frames),
                         ("rx", 5 + 0.3 * frames), ("ry", 2.0 * frames), ("rz", -3 + 0.1 * frames)):
            g.curves[ch] = Curve(frames, vals)
        rng = np.random.default_rng(seed + 7)
        for i, X in enumerate(rng.uniform(-30, 30, (8, 3))):
            pt = s.add_point(g.id, name=f"prop {i}")
            pt.pos, pt.solved = tuple(float(v) for v in X), True
    if mesh:
        m = Mesh(name="Box", source="primitive:cube", translate=(10.0, -5.0, -400.0), rotate=(0.0, 30.0, 0.0),
                 scale=(1.0, 2.0, 1.0), params={"size_x": 40.0, "size_y": 40.0, "size_z": 40.0})
        p.meshes.append(m)
    retrack(p)
    return s


def retrack(p) -> None:
    """Exact 2D tracks: every solved point projected through camera and lens."""
    for cam in p.cameras:
        frames = xform.frames_of([cam])
        for g in p.groups:
            for pt in g.points:
                fr, xy = [], []
                for f in frames:
                    view = xform.camera_view(p, cam, float(f))
                    uv, front = view.project(xform.point_world(p, pt, float(f), g)[None])
                    if front[0] and np.all(np.isfinite(uv)) and 5 < uv[0, 0] < cam.width - 5 \
                            and 5 < uv[0, 1] < cam.height - 5:
                        fr.append(int(f))
                        xy.append(uv[0])
                if len(fr) >= 3:
                    keyed = np.zeros(len(fr), bool)
                    keyed[0] = keyed[-1] = True
                    pt.tracks[cam.id] = Track2D(fr, xy, np.ones(len(fr), bool), keyed)
                else:
                    pt.tracks.pop(cam.id, None)


class Fake:
    def __init__(self, project, transposed=False, object_mode="world", missing=()):
        self.p = project
        self.transposed = transposed
        self.object_mode = object_mode
        self.missing = set(missing)
        self.cams = {f"cam{i}": c for i, c in enumerate(project.cameras)}
        self.lenses = {f"lens{i}": l for i, l in enumerate(project.lenses)}
        self.groups = {f"pg{i}": g for i, g in enumerate(project.groups)}
        self.points = {f"p{i}_{j}": (g, pt) for i, g in enumerate(project.groups) for j, pt in enumerate(g.points)}
        self.models = {}
        for i, m in enumerate(project.meshes):
            gid = next((k for k, g in self.groups.items() if g.id == m.group_id),
                       next(k for k, g in self.groups.items() if g.kind == "camera"))
            self.models[f"m{i}"] = (gid, m)

    # ---- helpers
    def _cam(self, cid):
        return self.cams[cid]

    def _frame(self, cid, f3):
        return float(self._cam(cid).first_frame + f3 - 1)

    def _lens_of(self, cid):
        return xform.lens_of(self.p, self._cam(cid))

    def _unit(self, cam, px):
        px = np.asarray(px, float).reshape(-1, 2)
        return np.stack([px[:, 0] / cam.width, 1 - px[:, 1] / cam.height], 1)

    def _px(self, cam, u):
        u = np.asarray(u, float).reshape(-1, 2)
        return np.stack([u[:, 0] * cam.width, (1 - u[:, 1]) * cam.height], 1)

    def _rot(self, R):
        R = np.asarray(R)
        return (R.T if self.transposed else R).tolist()

    # ---- module
    def module(self):
        mod = types.ModuleType("tde4")
        for name in dir(self):
            if name[0].isalpha() and name not in ("module", "run") and name not in self.missing \
                    and callable(getattr(self, name)) and name[0].islower():
                setattr(mod, name, getattr(self, name))
        return mod

    def run(self, out_path):
        sys.modules["tde4"] = self.module()
        os.environ["REXJAW_3DE_OUT"] = str(out_path)
        try:
            runpy.run_path(str(SCRIPT_PATH), run_name="__main__")
        finally:
            sys.modules.pop("tde4", None)
            os.environ.pop("REXJAW_3DE_OUT", None)

    # ---- project
    def get3DEVersion(self):
        return "fake r1"

    def getProjectPath(self):
        return "C:/shots/fake_shot.3de"

    # ---- cameras
    def getCameraList(self, sel):
        return list(self.cams)

    def getCameraName(self, c):
        return self._cam(c).name

    def getCameraType(self, c):
        return "SEQUENCE"

    def getCameraPath(self, c):
        return "C:/plates/fake.####.exr"

    def getCameraNoFrames(self, c):
        cam = self._cam(c)
        return cam.last_frame - cam.first_frame + 1

    def getCameraSequenceAttr(self, c):
        cam = self._cam(c)
        return [cam.first_frame, cam.last_frame, 1]

    def getCameraFrameOffset(self, c):
        return 1

    def getCameraFPS(self, c):
        return 24.0

    def getCameraImageWidth(self, c):
        return self._cam(c).width

    def getCameraImageHeight(self, c):
        return self._cam(c).height

    def getCameraLens(self, c):
        lens = self._lens_of(c)
        return next(k for k, l in self.lenses.items() if l is lens)

    def getCameraFocalLength(self, c, f3):
        return xform.focal_mm(self._cam(c), self._lens_of(c), self._frame(c, f3)) / 10.0

    def getCameraZoomingFlag(self, c):
        return 0

    # ---- lenses
    def getLensList(self, sel):
        return list(self.lenses)

    def getLensName(self, l):
        return self.lenses[l].name

    def getLensLDModel(self, l):
        return NAMES.get(self.lenses[l].model, "")

    def getLensFocalLength(self, l):
        return self.lenses[l].focal_mm / 10.0

    def getLensFocus(self, l):
        return self.lenses[l].focus_m * 100.0

    def _model(self, name):
        key = next(k for k, v in NAMES.items() if v == name)
        return lensmod.get_model(key)

    def getLDModelNoParameters(self, model):
        return len(self._model(model).params)

    def getLDModelParameterName(self, model, i):
        return self._model(model).params[i].name

    def getLDModelParameterType(self, model, name):
        return "LDP_DOUBLE"

    def getLensLDAdjustableParameter(self, l, name, focal, focus):
        lens = self.lenses[l]
        return lensmod.lens_params(lens, 0.0).get(name, 0.0)

    def getLensDynamicDistortionMode(self, l):
        return "DISTORTION_STATIC"

    def _cam_of_lens(self, l):
        return next(c for c in self.p.cameras if c.lens_id == self.lenses[l].id)

    def getLensFBackWidth(self, l):
        return self._cam_of_lens(l).filmback[0] / 10.0

    def getLensFBackHeight(self, l):
        return self._cam_of_lens(l).filmback[1] / 10.0

    def getLensPixelAspect(self, l):
        return self._cam_of_lens(l).pixel_aspect

    def getLensLensCenterX(self, l):
        return self.lenses[l].center_offset[0] / 10.0

    def getLensLensCenterY(self, l):
        return self.lenses[l].center_offset[1] / 10.0

    def removeDistortion2D(self, c, f3, xy):
        cam = self._cam(c)
        px = self._px(cam, xy)
        u = lensmod.undistort(cam, self._lens_of(c), self._frame(c, f3), px, cam.width, cam.height)
        return self._unit(cam, u)[0].tolist()

    # ---- point groups
    def getPGroupList(self, sel):
        return list(self.groups)

    def getPGroupName(self, g):
        return self.groups[g].name

    def getPGroupType(self, g):
        return self.groups[g].kind.upper()

    def _group_pose(self, g, c, f3):
        grp = self.groups[g]
        f = self._frame(c, f3)
        C = T.camera_to_world(self._cam(c), f)
        if grp.kind == "camera":
            return C
        G = T.group_to_world(self.p, grp, f)
        return T.invert(C) @ G if self.object_mode == "camera" else G

    def getPGroupPosition3D(self, g, c, f3):
        return self._group_pose(g, c, f3)[:3, 3].tolist()

    def getPGroupRotation3D(self, g, c, f3):
        return self._rot(self._group_pose(g, c, f3)[:3, :3])

    # ---- points
    def getPointList(self, g, sel):
        return [k for k, (grp, _pt) in self.points.items() if grp is self.groups[g]]

    def getPointName(self, g, p):
        return self.points[p][1].name

    def getPointCalcMode(self, g, p):
        return "CALC_PASSIVE" if self.points[p][1].passive else "CALC_ACTIVE"

    def getPointSurveyMode(self, g, p):
        return {"exact": "SURVEY_EXACT", "approximate": "SURVEY_APPROX",
                "lineup": "SURVEY_LINEUP"}.get(self.points[p][1].survey, "SURVEY_FREE")

    def getPointSurveyPosition3D(self, g, p):
        return list(self.points[p][1].survey_pos)

    def isPointCalculated3D(self, g, p):
        return 1 if self.points[p][1].solved else 0

    def getPointCalcPosition3D(self, g, p):
        return list(self.points[p][1].pos)

    def _track(self, p, c):
        return self.points[p][1].tracks.get(self._cam(c).id)

    def isPointPos2DValid(self, g, p, c, f3):
        tr = self._track(p, c)
        return 1 if tr is not None and tr.at(int(self._frame(c, f3))) is not None else 0

    def getPointPosition2D(self, g, p, c, f3):
        tr = self._track(p, c)
        xy = tr.at(int(self._frame(c, f3))) if tr is not None else None
        return [-1.0, -1.0] if xy is None else self._unit(self._cam(c), xy)[0].tolist()

    def getPointPosition2DBlock(self, g, p, c, a, b):
        return [self.getPointPosition2D(g, p, c, f) for f in range(a, b + 1)]

    def getPointStatus2D(self, g, p, c, f3):
        tr = self._track(p, c)
        f = int(self._frame(c, f3))
        if tr is None or tr.at(f) is None:
            return "POINT_UNDEFINED"
        i = int(np.searchsorted(tr.frames, f))
        return "POINT_KEYFRAME" if tr.keyed[i] else "POINT_TRACKED"

    def calcPointBackProjection2D(self, g, p, c, f3, distort):
        grp, pt = self.points[p]
        cam = self._cam(c)
        f = self._frame(c, f3)
        view = xform.camera_view(self.p, cam, f)
        X = xform.point_world(self.p, pt, f, grp)[None]
        uv = (view.project(X) if distort else view.project_ideal(X))[0]
        return self._unit(cam, uv)[0].tolist()

    # ---- 3D models
    def get3DModelList(self, g, sel):
        return [k for k, (gid, _m) in self.models.items() if gid == g]

    def get3DModelName(self, g, m):
        return self.models[m][1].name

    def get3DModelFilepath(self, g, m):
        return ""

    def get3DModelVisibleFlag(self, g, m):
        return 1

    def _md(self, m):
        mesh = self.models[m][1]
        return make_primitive(mesh.source.split(":", 1)[1], mesh.params)

    def get3DModelNoVertices(self, g, m):
        return len(self._md(m).vertices)

    def get3DModelVertex(self, g, m, i, c, f3):
        return self._md(m).vertices[i].tolist()

    def get3DModelNoFaces(self, g, m):
        return len(self._md(m).tris)

    def get3DModelFaceVertexIndices(self, g, m, i):
        return self._md(m).tris[i].tolist()

    def get3DModelPosition3D(self, g, m, c, f3):
        return list(self.models[m][1].translate)

    def get3DModelRotationScale3D(self, g, m):
        mesh = self.models[m][1]
        M = xform.trs((0, 0, 0), mesh.rotate, mesh.scale, "ZXY")
        return M[:3, :3].tolist()
