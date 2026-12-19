"""Open a 3DEqualizer scene exported by ``tde4_export_scene.py`` (format
"rexjaw-3de-scene") as a RexJaw project.

RexJaw never reads 3DE's own project files. The artist runs the export script
inside 3DE; it writes everything through the public tde4 API to one JSON file,
which this module turns into lenses, cameras, point groups, points (2D tracks,
survey, solved 3D), object motion and 3D models.

The 3DE solve is also kept, unchanged, in ``Project.extra["tde_reference"]``
so a RexJaw solve of the same data can be compared with it afterwards
(``rexjaw.core.tde.compare``).

Conventions (3DE side, as the script writes them):

* lengths in cm (RexJaw projects use cm too); focal, filmback and lens centre
  in cm (RexJaw: mm); focus in cm (RexJaw: m)
* 2D positions in unit coordinates, origin bottom-left; RexJaw uses plate
  pixels, origin top-left: ``px = x * W``, ``py = (1 - y) * H``
* 3DE frame ``f`` (1 = first frame of the camera) is plate frame
  ``start + (f - 1) * step``
* poses are 3x3 rotations plus positions per frame. How 3DE hands out a
  rotation (rows or columns) and an object group's pose (in world space or
  relative to the camera) is not taken on trust: when 3DE's backprojections
  are in the file, every reading is tried and the one that reproduces 3DE's
  own pinhole backprojection is used. The choice is in the report.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rexjaw.core.lens import MODELS as LENS_MODELS
from rexjaw.core.lens import get_model
from rexjaw.core.scene import Camera, Curve, Lens, Mesh, Point, PointGroup, Project, Track2D
from rexjaw.core.solve import transforms as T

FORMAT = "rexjaw-3de-scene"
SCRIPT_PATH = Path(__file__).with_name("tde4_export_scene.py")

# 3DE lens model name (normalised) -> RexJaw model key
_MODEL_NAMES = {
    "3de classic ld model": "classic",
    "3de4 radial - standard, degree 4": "radial_standard_deg4",
    "3de4 radial - decentered cylindric, degree 4": "radial_standard_deg4",
    "3de4 radial - fisheye, degree 8": "radial_fisheye_deg8",
    "3de4 anamorphic - standard, degree 4": "anamorphic_standard_deg4",
    "3de4 anamorphic, degree 6": "anamorphic_deg6",
    "3de4 anamorphic - rescaled, degree 4": "anamorphic_rescaled_deg4",
}
_SURVEY = {"SURVEY_EXACT": "exact", "SURVEY_APPROX": "approximate", "SURVEY_FREE": "free",
           "SURVEY_LINEUP": "lineup"}


def rexjaw_model(name: str) -> str:
    """RexJaw lens model key for a 3DE lens model name ("" if unknown, "none" if empty)."""
    if not name:
        return "none"
    key = re.sub(r"\s+", " ", name.strip().lower())
    if key in _MODEL_NAMES:
        return _MODEL_NAMES[key]
    for k, v in _MODEL_NAMES.items():           # tolerate small naming changes between releases
        if k.replace(" ", "") == key.replace(" ", ""):
            return v
    return ""


def write_export_script(path) -> Path:
    """Copy the 3DE export script to `path` (for the artist to run inside 3DE)."""
    path = Path(path)
    path.write_text(SCRIPT_PATH.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    return path


@dataclass
class ImportResult:
    project: Project
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    conventions: dict = field(default_factory=dict)
    data: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    point_map: dict = field(default_factory=dict)   # (3DE group id, 3DE point id) -> (PointGroup, Point)
    cam_map: dict = field(default_factory=dict)     # 3DE camera id -> (Camera, camera dict)


# ------------------------------------------------------------------ helpers


def unit_to_px(xy, w: int, h: int) -> np.ndarray:
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return np.stack([xy[:, 0] * w, (1.0 - xy[:, 1]) * h], 1)


def plate_frame(cam: dict, f3) -> np.ndarray:
    return int(cam.get("start", 1)) + (np.asarray(f3, np.int64) - 1) * int(cam.get("step", 1) or 1)


def _pose(pos, rot, transpose: bool) -> np.ndarray | None:
    if pos is None or rot is None:
        return None
    R = np.asarray(rot, np.float64)
    if transpose:
        R = R.T
    # tolerate a tiny scale from rounding: re-orthonormalise
    u, _s, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:
        return None
    return T.compose(R, np.asarray(pos, np.float64))


def _poses(g: dict, cam_id: str, transpose: bool) -> list:
    pos = g.get("position", {}).get(cam_id) or []
    rot = g.get("rotation", {}).get(cam_id) or []
    return [_pose(p, r, transpose) for p, r in zip(pos, rot)]


def _intrinsics(cam: Camera, lens: Lens | None, focal_mm: float, w: int, h: int):
    fbw = float(cam.filmback[0]) or 36.0
    fx = focal_mm / fbw * w
    fy = fx * float(cam.pixel_aspect or 1.0)
    ox, oy = lens.center_offset if lens is not None else (0.0, 0.0)
    return fx, fy, w / 2.0 + ox * w / fbw, h / 2.0 - oy * w * float(cam.pixel_aspect or 1.0) / fbw


def _pinhole(c2w: np.ndarray, K, X: np.ndarray) -> np.ndarray:
    fx, fy, cx, cy = K
    w2c = T.invert(c2w)
    pc = X @ w2c[:3, :3].T + w2c[:3, 3]
    d = -pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.stack([cx + fx * pc[:, 0] / d, cy - fy * pc[:, 1] / d], 1)
    out[d <= 1e-9] = np.nan
    return out


def _curve(frames, values) -> Curve:
    return Curve(np.asarray(frames, np.float64), np.asarray(values, np.float64), "linear")


def _channels(mats: list[np.ndarray], order: str = "ZXY") -> np.ndarray:
    out = np.zeros((len(mats), 6))
    prev = None
    for i, M in enumerate(mats):
        out[i] = T.channels_from_transform(M, order, prev)
        prev = out[i]
    return out


# ------------------------------------------------------------------ import


def load(path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT:
        raise ValueError(f"{path} is not a RexJaw 3DE scene export (format {data.get('format')!r}); "
                         "export it from 3DEqualizer with the 'Export Scene for RexJaw' script")
    if int(data.get("version", 0)) > 1:
        raise ValueError(f"{path} was written by a newer export script (version {data.get('version')})")
    return data


def import_scene(path) -> ImportResult:
    """Read an export and build a new Project from it (nothing else is touched)."""
    path = Path(path)
    data = load(path)
    res = ImportResult(Project(name=Path(data.get("project") or path.stem).stem.replace(".3de", "")),
                       data=data)
    proj = res.project
    proj.units = "cm"
    res.problems += [f"3DE export: {p}" for p in data.get("problems", [])]
    if any("getPointCalculated3D is not available" in p for p in data.get("problems", [])):
        # script 1.0 on 3DE 7.1: the calculated flag was not read, but the positions were
        for g in data.get("groups", []):
            if str(g.get("kind", "")).upper() == "CAMERA" or any(
                    abs(float(v)) > 1e-12 for pd in g.get("points", []) for v in (pd.get("position") or ())):
                for pd in g.get("points", []):
                    if str(pd.get("calc_mode", "")).upper() != "CALC_OFF":
                        pd["legacy_calc"] = True
        res.notes.append("export from script 1.0: points with a 3D position are taken as calculated; re-export "
                         "with the current script to get 3DE's backprojections and lens values for the checks")

    lens_by_id = _lenses(data, proj, res)
    cam_by_id = _cameras(data, proj, lens_by_id, res)
    _groups(data, proj, cam_by_id, lens_by_id, res, path)

    res.cam_map = cam_by_id
    from rexjaw.core.tde import compare

    res.checks = compare.import_checks(proj, data, cam_by_id, res.point_map)
    proj.extra["tde_reference"] = compare.reference_from_project(
        proj, source=str(path.resolve()), conventions=res.conventions,
        deviation_3de=_deviation_3de(data, proj, cam_by_id), checks=res.checks)
    return res


def _lenses(data, proj: Project, res: ImportResult) -> dict[str, tuple[Lens, dict]]:
    out = {}
    for d in data.get("lenses", []):
        model = rexjaw_model(d.get("model", ""))
        if model == "":
            res.problems.append(f"lens {d.get('name')!r}: 3DE model {d.get('model')!r} has no RexJaw "
                                "equivalent; imported without distortion")
            model = "none"
        lens = Lens(name=d.get("name") or "Lens", model=model,
                    focal_mm=float(d.get("focal_cm", 3.5)) * 10.0,
                    focus_m=float(d.get("focus_cm", 1000.0)) / 100.0,
                    center_offset=tuple(float(v) * 10.0 for v in (d.get("center_cm") or (0.0, 0.0))))
        known = {p.name for p in get_model(model).params} if model != "none" else set()
        params = {}
        for k, v in (d.get("params") or {}).items():
            if k in known:
                params[k] = float(v)
            elif model != "none":
                res.problems.append(f"lens {lens.name!r}: parameter {k!r} is not in RexJaw's {model} model")
        lens.distortion = params
        proj.lenses.append(lens)
        out[str(d.get("id"))] = (lens, d)
    return out


def _cameras(data, proj: Project, lens_by_id, res: ImportResult) -> dict[str, tuple[Camera, dict]]:
    out = {}
    for d in data.get("cameras", []):
        lens, ld = lens_by_id.get(str(d.get("lens")), (None, {}))
        n = len(d.get("frames", []))
        cam = Camera(name=d.get("name") or "Camera",
                     kind="reference" if "REF" in str(d.get("type", "")).upper() else "sequence",
                     footage=str(d.get("footage") or ""),
                     width=int(d.get("width") or 0), height=int(d.get("height") or 0),
                     fps=float(d.get("fps") or 24.0),
                     lens_id=lens.id if lens is not None else "")
        if n:
            frames = plate_frame(d, d["frames"])
            cam.first_frame, cam.last_frame = int(frames.min()), int(frames.max())
        if ld:
            fb = ld.get("filmback_cm") or (3.6, 2.4)
            cam.filmback = (float(fb[0]) * 10.0, float(fb[1]) * 10.0)
            cam.pixel_aspect = float(ld.get("pixel_aspect") or 1.0)
            if cam.width and cam.height and fb[1]:
                shape = cam.width * cam.pixel_aspect / cam.height
                if abs(float(fb[0]) / float(fb[1]) / shape - 1) > 0.002:
                    res.problems.append(f"camera {cam.name!r}: the filmback in 3DE does not have the shape of the plate; "
                                        "RexJaw takes the height from the plate, so the distortion can differ")
        if not cam.width or not cam.height:
            res.problems.append(f"camera {cam.name!r}: 3DE gave no plate size; 2D positions need it")
        focal = np.asarray(d.get("focal_cm") or [], np.float64) * 10.0
        if len(focal) == n and n and np.ptp(focal) > 1e-9:
            cam.curves["focal"] = _curve(plate_frame(d, d["frames"]), focal)
        elif len(focal) and lens is not None and abs(focal[0] - lens.focal_mm) > 1e-9:
            lens.focal_mm = float(focal[0])
        if lens is not None and ld.get("per_frame", {}).get(str(d.get("id"))):
            per = ld["per_frame"][str(d.get("id"))]
            known = set(lens.distortion) | ({p.name for p in get_model(lens.model).params}
                                            if lens.model != "none" else set())
            for name, vals in per.items():
                vals = np.asarray(vals, np.float64)
                if name in known and len(vals) == n and np.ptp(vals) > 1e-12:
                    if f"dist:{name}" in lens.curves:
                        res.problems.append(f"lens {lens.name!r}: dynamic distortion is used by more than one "
                                            f"camera; RexJaw keeps the curve of the first")
                        continue
                    lens.curves[f"dist:{name}"] = _curve(plate_frame(d, d["frames"]), vals)
        proj.cameras.append(cam)
        out[str(d.get("id"))] = (cam, d)
    return out


def _camera_world(cam_d: dict, cam: Camera, lens, mats, X_by_frame, K_by_frame):
    """Median px error of 3DE's ideal backprojections against a pinhole reading."""
    errs = []
    for f3, pts in X_by_frame.items():
        i = f3 - 1
        if i >= len(mats) or mats[i] is None:
            continue
        X = np.array([p[0] for p in pts])
        uv = np.array([p[1] for p in pts])
        G = np.array([p[2] if p[2] is not None else np.eye(4) for p in pts])
        Xw = np.einsum("nij,nj->ni", G[:, :3, :3], X) + G[:, :3, 3]
        e = np.linalg.norm(_pinhole(mats[i], K_by_frame(i), Xw) - uv, axis=1)
        errs.append(e[np.isfinite(e)])
    errs = np.concatenate(errs) if errs else np.zeros(0)
    return float(np.median(errs)) if len(errs) else float("nan"), len(errs)


def _groups(data, proj: Project, cam_by_id, lens_by_id, res: ImportResult, path: Path) -> None:
    groups = data.get("groups", [])
    cam_groups = [g for g in groups if str(g.get("kind", "")).upper() == "CAMERA"]
    if not cam_groups:
        res.problems.append("the 3DE project has no camera point group: cameras are imported without motion")
    if len(cam_groups) > 1:
        res.problems.append(f"{len(cam_groups)} camera point groups; RexJaw takes the camera motion from "
                            f"{cam_groups[0].get('name')!r}")
    cgroup = cam_groups[0] if cam_groups else None

    def K_for(cam: Camera, lens: Lens | None):
        def k(i):
            return _intrinsics(cam, lens, T_focal(cam, lens, i), cam.width or 1, cam.height or 1)
        return k

    def T_focal(cam, lens, i):
        c = cam.curves.get("focal")
        if c is not None and len(c):
            return float(c.values[min(i, len(c.values) - 1)])
        return lens.focal_mm if lens is not None else 35.0

    def ideal_samples(g, cam_id, cam: Camera, group_mats=None):
        """{3DE frame: [(local X, ideal px, group-to-world or None)]} from 3DE's backprojections."""
        out = {}
        for p in g.get("points", []):
            if not p.get("calculated") or p.get("position") is None:
                continue
            rows = (p.get("backprojection_ideal") or {}).get(cam_id) or []
            for f3, x, y in rows:
                M = None
                if group_mats is not None:
                    M = group_mats[f3 - 1] if f3 - 1 < len(group_mats) else None
                    if M is None:
                        continue
                uv = unit_to_px([x, y], cam.width, cam.height)[0]
                out.setdefault(int(f3), []).append((np.asarray(p["position"], np.float64), uv, M))
        return out

    # ---- camera motion: pick the rotation reading that reproduces 3DE's pinhole backprojection
    cam_mats: dict[str, list] = {}
    transpose = False
    if cgroup is not None:
        scores = {}
        for tr in (False, True):
            errs, n = [], 0
            for cid, (cam, d) in cam_by_id.items():
                lens = lens_by_id.get(str(d.get("lens")), (None, {}))[0]
                e, k = _camera_world(d, cam, lens, _poses(cgroup, cid, tr),
                                     ideal_samples(cgroup, cid, cam), K_for(cam, lens))
                if k:
                    errs.append(e)
                    n += k
            scores[tr] = (float(np.nanmedian(errs)) if errs else float("nan"), n)
        if all(v[1] for v in scores.values()):
            transpose = scores[True][0] < scores[False][0]
            res.conventions["camera_rotation"] = "transposed" if transpose else "as given"
            res.conventions["camera_check_px"] = scores[transpose][0]
            res.notes.append(f"camera rotation read {'transposed' if transpose else 'as given'} "
                             f"(3DE pinhole backprojection matched to {scores[transpose][0]:.4f} px median; "
                             f"other reading {scores[not transpose][0]:.2f} px)")
        else:
            res.conventions["camera_rotation"] = "as given (unverified: no backprojections in the file)"
            res.notes.append("camera rotation taken as given: the file has no 3DE backprojections to check it")
        for cid, (cam, d) in cam_by_id.items():
            mats = _poses(cgroup, cid, transpose)
            cam_mats[cid] = mats
            good = [(f3, M) for f3, M in zip(d.get("frames", []), mats) if M is not None]
            if not good:
                continue
            ch = _channels([M for _f, M in good], cam.rotation_order)
            fr = plate_frame(d, [f for f, _M in good])
            for k, name in enumerate(("tx", "ty", "tz", "rx", "ry", "rz")):
                cam.curves[name] = _curve(fr, ch[:, k])

    # ---- point groups
    for g in groups:
        kind = str(g.get("kind", "CAMERA")).upper()
        rk = {"CAMERA": "camera", "OBJECT": "object", "MOCAP": "mocap"}.get(kind, "object")
        if kind == "CAMERA" and g is not cgroup:
            rk = "object"   # a second camera group: keep its points, without its own camera motion
            res.problems.append(f"point group {g.get('name')!r} is a second camera group; imported as a static "
                                "object group")
        grp = PointGroup(name=g.get("name") or "Group", kind=rk)
        first_cam = next(iter(cam_by_id.values()), (None, None))[0]
        grp.camera_id = first_cam.id if first_cam is not None else ""
        if rk != "camera" and g is not cgroup and kind != "CAMERA":
            _object_motion(g, grp, cam_by_id, cam_mats, lens_by_id, res, ideal_samples, K_for, transpose)
        for pd in g.get("points", []):
            pt = _point(pd, cam_by_id)
            grp.points.append(pt)
            res.point_map[(str(g.get("id")), str(pd.get("id")))] = (grp, pt)
        proj.groups.append(grp)
        for md in g.get("models", []):
            m = _model(md, grp, path, res)
            if m is not None:
                proj.meshes.append(m)


def _object_motion(g, grp: PointGroup, cam_by_id, cam_mats, lens_by_id, res, ideal_samples, K_for,
                   cam_transpose) -> None:
    """Object group motion per frame (world = M(frame), pivot at the origin)."""
    cid = next((c for c in cam_by_id if g.get("position", {}).get(c)), None)
    if cid is None:
        res.problems.append(f"object group {g.get('name')!r} has no motion in the file")
        return
    cam, d = cam_by_id[cid]
    grp.camera_id = cam.id
    if len([c for c in cam_by_id if g.get("position", {}).get(c)]) > 1:
        res.problems.append(f"object group {g.get('name')!r} has motion in several cameras; RexJaw keeps "
                            f"the motion seen by {cam.name!r}")
    lens = lens_by_id.get(str(d.get("lens")), (None, {}))[0]
    C = cam_mats.get(cid) or [None] * len(d.get("frames", []))
    readings = {}
    for tr in (False, True):
        O = _poses(g, cid, tr)
        readings[("world", tr)] = O
        readings[("camera", tr)] = [None if (o is None or c is None) else c @ o for o, c in zip(O, C)]
        readings[("world inverse", tr)] = [None if o is None else T.invert(o) for o in O]
        readings[("camera inverse", tr)] = [None if (o is None or c is None) else c @ T.invert(o)
                                            for o, c in zip(O, C)]
    scores = {}
    for key, mats in readings.items():
        e, k = _camera_world(d, cam, lens, C, ideal_samples(g, cid, cam, mats), K_for(cam, lens))
        if k:
            scores[key] = e
    if scores:
        best = min(scores, key=lambda k: scores[k])
        res.conventions[f"object:{g.get('name')}"] = f"{best[0]}{', rotation transposed' if best[1] else ''}"
        res.notes.append(f"object group {g.get('name')!r}: pose read as {best[0]}"
                         f"{' (rotation transposed)' if best[1] else ''}, matching 3DE's pinhole "
                         f"backprojection to {scores[best]:.4f} px median")
    else:
        best = ("world", cam_transpose)
        res.notes.append(f"object group {g.get('name')!r}: pose taken as world space (unverified: no "
                         "backprojections in the file)")
    mats = readings[best]
    good = [(f3, M) for f3, M in zip(d.get("frames", []), mats) if M is not None]
    if not good:
        return
    ch = _channels([M for _f, M in good], grp.rotation_order)
    fr = plate_frame(d, [f for f, _M in good])
    for k, name in enumerate(("tx", "ty", "tz", "rx", "ry", "rz")):
        grp.curves[name] = _curve(fr, ch[:, k])


def _point(pd: dict, cam_by_id) -> Point:
    p = Point(name=pd.get("name") or "Point")
    mode = str(pd.get("calc_mode", "CALC_ACTIVE")).upper()
    p.passive = mode in ("CALC_PASSIVE", "CALC_OFF")
    p.weight = float(pd.get("weight", 1.0)) if mode != "CALC_OFF" else 0.0
    survey = str(pd.get("survey", "SURVEY_FREE")).upper()
    p.survey = _SURVEY.get(survey, "free")
    if pd.get("survey_position") is not None and p.survey != "free":
        p.survey_pos = tuple(float(v) for v in pd["survey_position"])
        p.survey_source = "3DEqualizer survey"
    if pd.get("calculated") is False and pd.get("legacy_calc") and pd.get("position") is not None             and any(abs(float(v)) > 1e-12 for v in pd["position"]):
        pd["calculated"] = True       # export script 1.0 on 3DE 7.1 could not read the flag
    if pd.get("calculated") and pd.get("position") is not None:
        p.pos = tuple(float(v) for v in pd["position"])
        p.solved = True
    errs_all = []
    for cid, rows in (pd.get("tracks") or {}).items():
        if cid not in cam_by_id or not rows:
            continue
        cam, d = cam_by_id[cid]
        f3 = np.array([r[0] for r in rows], np.int64)
        xy = unit_to_px([[r[1], r[2]] for r in rows], cam.width, cam.height)
        keyed = np.array(["KEYFRAME" in str(r[3]).upper() for r in rows], bool)
        frames = plate_frame(d, f3)
        order = np.argsort(frames, kind="stable")
        p.tracks[cam.id] = Track2D(frames[order], xy[order], np.ones(len(rows), bool), keyed[order])
        bp = {int(r[0]): (r[1], r[2]) for r in (pd.get("backprojection") or {}).get(cid) or []}
        ef, ev = [], []
        for f, (x, y) in zip(f3, [(r[1], r[2]) for r in rows]):
            if int(f) in bp:
                a = unit_to_px([x, y], cam.width, cam.height)[0]
                b = unit_to_px(bp[int(f)], cam.width, cam.height)[0]
                ef.append(int(plate_frame(d, f)))
                ev.append(float(np.hypot(*(a - b))))
        if ef:
            o = np.argsort(ef)
            p.errors[cam.id] = _curve(np.asarray(ef)[o], np.asarray(ev)[o])
            errs_all += ev
    if errs_all:
        p.error_px = float(np.mean(errs_all))
    return p


def _model(md: dict, grp: PointGroup, path: Path, res: ImportResult) -> Mesh | None:
    from rexjaw.core.geometry import loader

    name = md.get("name") or "Model"
    src = ""
    f = md.get("file") or ""
    if f and Path(f).is_file():
        try:
            loader.read_file(f)
            src = str(Path(f).resolve())
        except Exception as exc:  # unsupported type or unreadable: fall back to the dumped vertices
            res.notes.append(f"model {name!r}: could not read {f} ({exc}); using the vertices 3DE exported")
    if not src and md.get("vertices"):
        from rexjaw.core.geometry.io_obj import write_obj
        from rexjaw.core.geometry.mesh import MeshData

        verts = np.asarray(md["vertices"], np.float64)
        polys = [list(map(int, f)) for f in (md.get("faces") or []) if len(f) >= 3]
        polys += [list(map(int, ln)) for ln in (md.get("lines") or []) if len(ln) == 2]
        if not polys:
            res.problems.append(f"model {name!r}: 3DE gave vertices but no faces or lines; skipped")
            return None
        folder = path.parent / (path.name.split(".")[0] + "_3de_models")
        folder.mkdir(exist_ok=True)
        out = folder / (re.sub(r"[^\w.-]+", "_", name) + ".obj")
        md_obj = MeshData.from_polygons(verts, polys, name)
        write_obj(out, md_obj, polys)
        src = str(out.resolve())
    if not src:
        res.problems.append(f"model {name!r}: no readable file and no vertices from 3DE; skipped")
        return None
    m = Mesh(name=name, source=src, visible=bool(md.get("visible", True)),
             alpha=0.32, color="#3873a6")            # 3DE's default look: lines over a faint fill
    col = md.get("color")
    if col and len(col) >= 3:
        r, g, b = (int(round(max(0.0, min(1.0, float(c))) * 255)) for c in col[:3])
        m.color = f"#{r:02x}{g:02x}{b:02x}"
        if len(col) > 3:
            m.alpha = max(0.0, min(1.0, float(col[3])))
    flags = md.get("render_flags")
    if flags and len(flags) >= 3:
        m.show_points, m.show_lines, m.show_polygons = (bool(f) for f in flags[:3])
    if grp.kind != "camera":
        m.group_id = grp.id
    pos, rs = md.get("position"), md.get("rotation_scale")
    if pos is not None:
        m.translate = tuple(float(v) for v in pos)
    if rs is not None:
        M = np.asarray(rs, np.float64)
        s = np.linalg.norm(M, axis=0)
        s[s < 1e-12] = 1.0
        R = M / s
        if np.linalg.det(R) < 0:
            R[:, 0] *= -1
            s[0] *= -1
        m.rotate = tuple(float(v) for v in T.matrix_to_euler(R, "ZXY"))
        m.scale = tuple(float(v) for v in s)
    return m


def _deviation_3de(data, proj: Project, cam_by_id) -> dict:
    """3DE's own deviation (2D track vs 3DE's distorted backprojection), px."""
    per_point, allv = {}, []
    for g, grp in zip(data.get("groups", []), proj.groups):
        for pd, pt in zip(g.get("points", []), grp.points):
            if pt.errors:
                vals = np.concatenate([c.values for c in pt.errors.values()])
                per_point[pt.id] = float(np.mean(vals))
                allv.append(vals)
    allv = np.concatenate(allv) if allv else np.zeros(0)
    return {"points": per_point, "mean": float(np.mean(allv)) if len(allv) else None,
            "max": float(np.max(allv)) if len(allv) else None, "samples": int(len(allv))}


__all__ = ["FORMAT", "ImportResult", "import_scene", "load", "rexjaw_model", "write_export_script",
           "unit_to_px", "plate_frame", "LENS_MODELS"]
