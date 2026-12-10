"""Compare RexJaw with a 3DEqualizer solve of the same shot.

Two questions are answered:

1. **Was the scene read the same way?** (``import_checks``, right after the
   import, before anything is solved). RexJaw projects 3DE's solved points
   through 3DE's solved cameras with its own maths and compares the result with
   the numbers 3DE itself wrote: the pinhole backprojection (camera, focal,
   filmback, pixel aspect, lens centre), the distorted backprojection (plus the
   lens model) and 3DE's remove-distortion samples (the lens model alone).
   Near-zero differences mean RexJaw sees exactly what 3DE sees.

2. **Does a RexJaw solve agree with 3DE's?** (``compare_solve``, after Calc in
   RexJaw). The 3DE solve is kept unchanged in ``Project.extra["tde_reference"]``
   at import. A solve is only defined up to a similarity (position,
   orientation and, without survey, scale), so the current solve is aligned to
   the reference first (Umeyama on camera centres and camera-group points) and
   both the aligned and the raw differences are reported. Object groups are
   compared in camera space, which does not depend on that alignment.

Nothing here touches Qt.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from rexjaw.core.commands import Command, SetCurve, SetData, SetResult
from rexjaw.core.geometry import xform
from rexjaw.core.scene import Curve, Project
from rexjaw.core.solve import transforms as T

KEY = "tde_reference"
CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz")

# what "the same" means in the verdict
TOL = {"pos_frac": 1e-3,      # camera / point position, fraction of the scene size
       "rot_deg": 0.1,        # camera / object rotation
       "focal_frac": 1e-3,    # focal length
       "obj_frac": 1e-2,      # object points in camera space, fraction of the object's size
       "dev_px": 0.05,        # average deviation
       "check_px": 0.01}      # import checks (same numbers, same maths)


def _stats(v) -> dict:
    v = np.asarray(v, np.float64).ravel()
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0, "mean": None, "median": None, "max": None, "rms": None}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(np.median(v)), "max": float(v.max()),
            "rms": float(np.sqrt(np.mean(v * v)))}


# ------------------------------------------------------------- reference


def _curve_rows(c: Curve | None):
    if c is None or not len(c):
        return None
    return [[float(f), float(v)] for f, v in zip(c.frames, c.values)]


def reference_from_project(project: Project, source: str = "", conventions=None, deviation_3de=None,
                           checks=None) -> dict:
    """JSON-safe snapshot of the solve now in the project (taken right after the import)."""
    ref = {"source": source, "conventions": dict(conventions or {}), "deviation_3de": deviation_3de or {},
           "checks": checks or {}, "cameras": {}, "groups": {}, "points": {}, "lenses": {}}
    for cam in project.cameras:
        ref["cameras"][cam.id] = {"name": cam.name, "order": cam.rotation_order,
                                  "curves": {ch: _curve_rows(cam.curves.get(ch)) for ch in CHANNELS + ("focal",)}}
    for g in project.groups:
        ref["groups"][g.id] = {"name": g.name, "kind": g.kind, "order": g.rotation_order,
                               "pivot_pos": list(g.pivot_pos), "pivot_rot": list(g.pivot_rot),
                               "curves": {ch: _curve_rows(g.curves.get(ch)) for ch in CHANNELS}}
        for p in g.points:
            ref["points"][p.id] = {"pos": [float(v) for v in p.pos], "solved": bool(p.solved),
                                   "error_px": float(p.error_px)}
    for lens in project.lenses:
        ref["lenses"][lens.id] = {"name": lens.name, "model": lens.model, "focal_mm": lens.focal_mm,
                                  "distortion": dict(lens.distortion),
                                  "curves": {ch: _curve_rows(c) for ch, c in lens.curves.items()
                                             if ch.startswith("dist:")}}
    return ref


def reference(project: Project) -> dict | None:
    return project.extra.get(KEY)


def _rows_curve(rows) -> Curve | None:
    if not rows:
        return None
    a = np.asarray(rows, np.float64)
    return Curve(a[:, 0], a[:, 1], "linear")


def restore_commands(project: Project, ref: dict) -> list[Command]:
    """Commands that put the 3DE solve back (cameras, object motion, points, lens)."""
    cmds: list[Command] = []
    for cid, c in ref.get("cameras", {}).items():
        if project.try_find(cid) is None:
            continue
        for ch, rows in c["curves"].items():
            cmds.append(SetCurve(cid, ch, _rows_curve(rows)))
    for gid, g in ref.get("groups", {}).items():
        if project.try_find(gid) is None or g.get("kind") == "camera":
            continue
        for ch, rows in g["curves"].items():
            cmds.append(SetCurve(gid, ch, _rows_curve(rows)))
        cmds.append(SetResult(gid, "pivot_pos", tuple(g.get("pivot_pos", (0, 0, 0)))))
        cmds.append(SetResult(gid, "pivot_rot", tuple(g.get("pivot_rot", (0, 0, 0)))))
    for pid, p in ref.get("points", {}).items():
        if project.try_find(pid) is None:
            continue
        cmds.append(SetResult(pid, "pos", tuple(p["pos"])))
        cmds.append(SetResult(pid, "solved", bool(p["solved"])))
        cmds.append(SetResult(pid, "error_px", float(p.get("error_px", 0.0))))
    for lid, L in ref.get("lenses", {}).items():
        lens = project.try_find(lid)
        if lens is None:
            continue
        cmds.append(SetData(lid, "distortion", dict(L["distortion"]), "Restore 3DE lens"))
        cmds.append(SetResult(lid, "focal_mm", float(L["focal_mm"])))
        for ch in [c for c in lens.curves if c.startswith("dist:")]:
            if ch not in L["curves"]:
                cmds.append(SetCurve(lid, ch, None))
        for ch, rows in L["curves"].items():
            cmds.append(SetCurve(lid, ch, _rows_curve(rows)))
    return cmds


def with_reference(project: Project) -> Project:
    """A copy of the project holding the 3DE solve (the project itself is untouched)."""
    ref = reference(project)
    p = copy.deepcopy(project)
    if ref:
        for cmd in restore_commands(p, ref):
            cmd.do(p)
    return p


# -------------------------------------------------------------- deviation


def _project_batches(project: Project, samples):
    """samples: iterable of (camera, frame, group, point, observed px, tag). Yields
    (tag, point, camera, frame, error px, distorted?) per sample, projecting each
    camera frame once. tag "ideal" compares against the pinhole image."""
    batches: dict = {}
    for cam, f, grp, pt, uv, tag in samples:
        batches.setdefault((cam.id, float(f)), (cam, []))[1].append((grp, pt, uv, tag))
    for (_cid, f), (cam, items) in batches.items():
        view = xform.camera_view(project, cam, f)
        gm = {}
        X = np.zeros((len(items), 3))
        for i, (grp, pt, _uv, _tag) in enumerate(items):
            if grp.id not in gm:
                gm[grp.id] = xform.group_to_world(project, grp, f)
            X[i] = xform.apply(gm[grp.id], pt.pos)[0]
        obs = np.array([it[2] for it in items], np.float64)
        ideal = np.array([it[3] == "ideal" for it in items])
        got = np.full((len(items), 2), np.nan)
        if (~ideal).any():
            got[~ideal] = view.project(X[~ideal])[0]
        if ideal.any():
            got[ideal] = view.project_ideal(X[ideal])[0]
        err = np.linalg.norm(got - obs, axis=1)
        for (grp, pt, _uv, tag), e in zip(items, err):
            yield tag, pt, cam, f, float(e)


def deviation(project: Project) -> dict:
    """Average distance (px) between each solved point's 2D track and its
    projection through the solved camera and lens, RexJaw's maths."""
    def samples():
        for g in project.groups:
            for p in g.points:
                if not p.solved:
                    continue
                for cid, tr in p.tracks.items():
                    cam = project.try_find(cid)
                    if cam is None or cam.KIND != "camera" or not xform.has_motion(cam):
                        continue
                    for f, xy, ok in zip(tr.frames, tr.xy, tr.valid):
                        if ok:
                            yield cam, f, g, p, xy, "plate"

    per: dict = {}
    for _tag, pt, _cam, _f, e in _project_batches(project, samples()):
        per.setdefault(pt.id, []).append(e)
    s = _stats(np.concatenate([np.asarray(v) for v in per.values()]) if per else [])
    s["points"] = {k: float(np.nanmean(v)) for k, v in per.items()}
    return s


# ---------------------------------------------------------- import checks


def import_checks(project: Project, data: dict, cam_map: dict, point_map: dict) -> dict:
    """RexJaw's projection of the imported 3DE solve against 3DE's own numbers.

    cam_map: 3DE camera id -> (Camera, camera dict); point_map: (3DE group id,
    3DE point id) -> (PointGroup, Point)."""
    from rexjaw.core import lens as lensmod
    from rexjaw.core.tde.scene_import import plate_frame, unit_to_px

    out = {}
    # lens model alone: 3DE's remove-distortion grid vs RexJaw undistort
    lens_err = {}
    for ld in data.get("lenses", []):
        errs = []
        for s in ld.get("samples", []):
            if str(s.get("camera")) not in cam_map:
                continue
            cam, d = cam_map[str(s["camera"])]
            lens = xform.lens_of(project, cam)
            if lens is None or not cam.width:
                continue
            f = float(plate_frame(d, int(s["frame"])))
            plate = unit_to_px(s["plate_unit"], cam.width, cam.height)
            ideal = unit_to_px(s["ideal_unit"], cam.width, cam.height)
            got = lensmod.undistort(cam, lens, f, plate, cam.width, cam.height)
            errs.append(np.linalg.norm(got - ideal, axis=1))
        if errs:
            lens_err[ld.get("name") or ld.get("id")] = _stats(np.concatenate(errs))
    out["lens"] = lens_err

    # pinhole and distorted backprojection
    gd = {str(g.get("id")): {str(p.get("id")): p for p in g.get("points", [])} for g in data.get("groups", [])}

    def samples():
        for (gid, pid), (grp, pt) in point_map.items():
            pd = gd.get(gid, {}).get(pid)
            if pd is None or not pt.solved:
                continue
            for key, tag in (("backprojection_ideal", "ideal"), ("backprojection", "plate")):
                for cid, rows in (pd.get(key) or {}).items():
                    if cid not in cam_map or not rows:
                        continue
                    cam, d = cam_map[cid]
                    for f3, x, y in rows:
                        yield cam, float(plate_frame(d, int(f3))), grp, pt,                             unit_to_px([x, y], cam.width, cam.height)[0], tag

    ideal_e, dist_e, worst = [], [], []
    for tag, pt, cam, f, e in _project_batches(project, samples()):
        if tag == "ideal":
            ideal_e.append(e)
        else:
            dist_e.append(e)
            worst.append((e, pt.name, cam.name, int(f)))
    out["pinhole"] = _stats(ideal_e)
    out["distorted"] = _stats(dist_e)
    worst.sort(key=lambda w: -w[0] if np.isfinite(w[0]) else 0)
    out["worst"] = [{"px": w[0], "point": w[1], "camera": w[2], "frame": w[3]} for w in worst[:5]]
    dv = deviation(project)
    out["deviation_rexjaw"] = {k: dv[k] for k in ("n", "mean", "max", "rms")}
    return out


# ------------------------------------------------------------ alignment


def umeyama(src: np.ndarray, dst: np.ndarray, scale: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """s, R, t minimising |s R src + t - dst|^2."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var = (a * a).sum() / len(src)
    s = float(np.trace(np.diag(S) @ D) / var) if scale and var > 1e-18 else 1.0
    return s, R, mu_d - s * R @ mu_s


def _angle(Ra, Rb) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


# ---------------------------------------------------------- solve compare


@dataclass
class Comparison:
    ok: bool
    verdict: str
    lines: list[str] = field(default_factory=list)
    data: dict = field(default_factory=dict)


def compare_solve(project: Project) -> Comparison:
    """The solve now in the project against the 3DE solve kept at import."""
    ref = reference(project)
    if not ref:
        return Comparison(False, "No 3DEqualizer reference in this project. Open a 3DE scene first.")
    refp = with_reference(project)
    out: dict = {}
    L: list[str] = []
    differences: list[str] = []

    # ---- gather camera centres / rotations and camera-group points in both solves
    src, dst = [], []
    cams = []
    for cam in project.cameras:
        rc = refp.try_find(cam.id)
        if rc is None or not xform.has_motion(rc) or not xform.has_motion(cam):
            continue
        frames = xform.frames_of([rc])
        cur = np.array([T.camera_to_world(cam, float(f)) for f in frames])
        rf = np.array([T.camera_to_world(rc, float(f)) for f in frames])
        cams.append((cam, rc, frames, cur, rf))
        src.append(cur[:, :3, 3])
        dst.append(rf[:, :3, 3])
    pts_cur, pts_ref = [], []
    for g in project.groups:
        if g.kind != "camera":
            continue
        for p in g.points:
            rp = refp.try_find(p.id)
            if p.solved and rp is not None and rp.solved:
                pts_cur.append(p.pos)
                pts_ref.append(rp.pos)
    if pts_cur:
        src.append(np.asarray(pts_cur, np.float64))
        dst.append(np.asarray(pts_ref, np.float64))
    if not src or sum(len(s) for s in src) < 3:
        return Comparison(False, "Nothing to compare: solve the shot in RexJaw first (Calc).")
    S, D = np.concatenate(src), np.concatenate(dst)
    surveyed = any(p.survey == "exact" for p in project.points())
    s, R, t = umeyama(S, D, scale=True)
    extent = float(np.linalg.norm(np.ptp(D, 0))) or 1.0
    out["alignment"] = {"scale": s, "rotation_deg": _angle(np.eye(3), R), "translation": t.tolist(),
                        "scene_size": extent, "surveyed": surveyed}

    def aligned(x):
        return (s * (R @ np.asarray(x, np.float64).T)).T + t

    L.append(f"Scene size (3DE): {extent:.4g} {project.units}")
    L.append(f"Gauge between the solves: scale {s:.6f}, rotation {out['alignment']['rotation_deg']:.4f} deg, "
             f"shift {np.linalg.norm(t):.4g} {project.units}"
             + ("" if not surveyed else "   (survey present: the raw numbers below should already match)"))

    # ---- deviation
    dv_cur = deviation(project)
    dv_ref = ref.get("checks", {}).get("deviation_rexjaw") or {}
    dv_3de = ref.get("deviation_3de") or {}
    out["deviation"] = {"rexjaw_solve": {k: dv_cur[k] for k in ("n", "mean", "max", "rms")},
                        "3de_solve_rexjaw_maths": dv_ref, "3de_reported": dv_3de}
    L.append("")
    L.append("Average deviation (2D track to solved point, px)")
    L.append(f"  RexJaw solve                       {_f(dv_cur['mean'])}   (max {_f(dv_cur['max'])})")
    L.append(f"  3DE solve, measured by RexJaw      {_f(dv_ref.get('mean'))}   (max {_f(dv_ref.get('max'))})")
    L.append(f"  3DE solve, as 3DE measures it      {_f(dv_3de.get('mean'))}   (max {_f(dv_3de.get('max'))})")
    if dv_cur["mean"] is not None and dv_ref.get("mean") is not None:
        d = dv_cur["mean"] - dv_ref["mean"]
        L.append(f"  RexJaw minus 3DE                   {d:+.4f} px "
                 + ("(RexJaw fits the tracks better)" if d < -TOL["dev_px"] else
                    "(3DE fits the tracks better)" if d > TOL["dev_px"] else "(the same)"))
        if d > TOL["dev_px"]:
            differences.append(f"deviation {d:+.3f} px worse than 3DE")

    # ---- cameras
    L.append("")
    L.append("Cameras (RexJaw solve aligned onto 3DE's)")
    cam_out = {}
    for cam, rc, frames, cur, rf in cams:
        pos_al = np.linalg.norm(aligned(cur[:, :3, 3]) - rf[:, :3, 3], axis=1)
        pos_raw = np.linalg.norm(cur[:, :3, 3] - rf[:, :3, 3], axis=1)
        rot_al = np.array([_angle(R @ a[:3, :3], b[:3, :3]) for a, b in zip(cur, rf)])
        rot_raw = np.array([_angle(a[:3, :3], b[:3, :3]) for a, b in zip(cur, rf)])
        lens_c, lens_r = xform.lens_of(project, cam), xform.lens_of(refp, rc)
        foc_c = np.array([xform.focal_mm(cam, lens_c, float(f)) for f in frames])
        foc_r = np.array([xform.focal_mm(rc, lens_r, float(f)) for f in frames])
        foc = np.abs(foc_c - foc_r)
        worst = int(np.argmax(pos_al)) if len(pos_al) else 0
        cam_out[cam.name] = {"frames": len(frames), "pos_aligned": _stats(pos_al), "pos_raw": _stats(pos_raw),
                             "rot_aligned_deg": _stats(rot_al), "rot_raw_deg": _stats(rot_raw),
                             "focal_mm": _stats(foc), "worst_frame": int(frames[worst]) if len(frames) else None}
        L.append(f"  {cam.name}: {len(frames)} frames")
        L.append(f"    position   aligned rms {_f(_stats(pos_al)['rms'])}  max {_f(pos_al.max())} {project.units}"
                 f" ({100 * pos_al.max() / extent:.3f}% of scene, worst frame {cam_out[cam.name]['worst_frame']})"
                 f"   raw max {_f(pos_raw.max())}")
        L.append(f"    rotation   aligned mean {_f(rot_al.mean())}  max {_f(rot_al.max())} deg"
                 f"   raw max {_f(rot_raw.max())} deg")
        L.append(f"    focal      max difference {_f(foc.max())} mm ({100 * (foc / foc_r).max():.3f}%)")
        if pos_al.max() > TOL["pos_frac"] * extent:
            differences.append(f"{cam.name} path differs by up to {100 * pos_al.max() / extent:.2f}% of the scene")
        if rot_al.max() > TOL["rot_deg"]:
            differences.append(f"{cam.name} rotation differs by up to {rot_al.max():.3f} deg")
        if (foc / foc_r).max() > TOL["focal_frac"]:
            differences.append(f"{cam.name} focal differs by up to {foc.max():.3f} mm")
    out["cameras"] = cam_out

    # ---- points (camera groups)
    if pts_cur:
        e = np.linalg.norm(aligned(pts_cur) - np.asarray(pts_ref), axis=1)
        names = [p.name for g in project.groups if g.kind == "camera" for p in g.points
                 if p.solved and refp.try_find(p.id) is not None and refp.try_find(p.id).solved]
        order = np.argsort(e)[::-1][:5]
        out["points"] = {"aligned": _stats(e), "worst": [[names[i], float(e[i])] for i in order]}
        L.append("")
        L.append(f"3D points (camera groups, {len(e)} solved in both)")
        L.append(f"  aligned rms {_f(_stats(e)['rms'])}  max {_f(e.max())} {project.units}"
                 f" ({100 * e.max() / extent:.3f}% of scene)")
        L.append("  largest: " + ", ".join(f"{names[i]} {e[i]:.4g}" for i in order))
        if e.max() > TOL["pos_frac"] * extent:
            differences.append(f"3D points differ by up to {100 * e.max() / extent:.2f}% of the scene")
    only_3de = [p for p in project.points() if not p.solved and (refp.try_find(p.id) or p).solved]
    tracked = [p.name for p in only_3de if _track_frames(p) >= 2]
    untracked = [p.name for p in only_3de if _track_frames(p) < 2]
    if tracked:
        L.append(f"  solved by 3DE but not by RexJaw: {', '.join(tracked[:10])}"
                 + (" ..." if len(tracked) > 10 else ""))
        differences.append(f"{len(tracked)} tracked point(s) solved by 3DE only")
    if untracked:
        L.append(f"  solved by 3DE without a usable 2D track (survey or kept from an older solve; not compared): "
                 f"{', '.join(untracked[:10])}" + (" ..." if len(untracked) > 10 else ""))

    # ---- object groups: compared in camera space. An object is a rigid body of
    # its own: its scale (and the axes of its rest space) are free in any solve,
    # so one scale per object is fitted; its point positions in camera space over
    # the shot then capture the whole object motion.
    obj_out = {}
    for g in project.groups:
        if g.kind == "camera" or not g.points:
            continue
        rg = refp.try_find(g.id)
        cam = project.try_find(g.camera_id)
        if rg is None or cam is None or cam.KIND != "camera":
            continue
        rc = refp.try_find(cam.id)
        frames = xform.frames_of([rg]) if xform.has_motion(rg) else xform.frames_of([rc])
        pts = [(p, refp.try_find(p.id)) for p in g.points]
        pts = [(a, b) for a, b in pts if a.solved and b is not None and b.solved]
        if not pts or not len(frames):
            continue
        Xc, Xr = [], []
        for f in frames:
            Cc, Cr = T.camera_to_world(cam, float(f)), T.camera_to_world(rc, float(f))
            Gc, Gr = T.group_to_world(project, g, float(f)), T.group_to_world(refp, rg, float(f))
            Xc.append(xform.apply(T.invert(Cc) @ Gc, [a.pos for a, _b in pts]))
            Xr.append(xform.apply(T.invert(Cr) @ Gr, [b.pos for _a, b in pts]))
        Xc, Xr = np.concatenate(Xc), np.concatenate(Xr)
        k = float(np.sum(Xc * Xr) / max(np.sum(Xc * Xc), 1e-18))
        e = np.linalg.norm(k * Xc - Xr, axis=1)
        size = float(np.linalg.norm(np.ptp(np.array([b.pos for _a, b in pts]), 0))) or 1.0
        obj_out[g.name] = {"points_camera_space": _stats(e), "scale_vs_3de": k, "object_size": size}
        L.append("")
        L.append(f"Object group {g.name} ({len(pts)} points, {len(frames)} frames, compared in camera space)")
        L.append(f"  object scale vs 3DE {k:.6f} (free in any object solve)")
        L.append(f"  points rms {_f(_stats(e)['rms'])}  max {_f(e.max())} {project.units}"
                 f" ({100 * e.max() / size:.3f}% of the object's size)")
        if e.max() > TOL["obj_frac"] * size:
            differences.append(f"object group {g.name} differs by up to {100 * e.max() / size:.2f}% of its size")
    out["objects"] = obj_out

    # ---- lens
    lens_out = {}
    lens_lines = []
    for lens in project.lenses:
        rl = refp.try_find(lens.id)
        if rl is None:
            continue
        cam = next((c for c in project.cameras if c.lens_id == lens.id), None)
        f0 = float(cam.first_frame) if cam is not None else 0.0
        from rexjaw.core.lens import lens_params

        a, b = lens_params(lens, f0, cam), lens_params(rl, f0, refp.try_find(cam.id) if cam else None)
        diffs = {k: float(a.get(k, 0.0) - b.get(k, 0.0)) for k in sorted(set(a) | set(b))}
        lens_out[lens.name] = {"model": lens.model, "rexjaw": a, "3de": b, "difference": diffs}
        changed = {k: v for k, v in diffs.items() if abs(v) > 1e-9}
        if changed:
            lens_lines.append(f"  {lens.name} ({lens.model}):")
            for k, v in changed.items():
                lens_lines.append(f"    {k:34s} RexJaw {a.get(k, 0.0):+.6f}   3DE {b.get(k, 0.0):+.6f}"
                                  f"   difference {v:+.6f}")
            differences.append(f"lens {lens.name} parameters differ")
        else:
            lens_lines.append(f"  {lens.name} ({lens.model}): identical parameters")
    out["lenses"] = lens_out
    L.append("")
    L.append("Lens distortion")
    L += lens_lines

    untouched = bool(cams) and all(np.allclose(cur, rf, atol=1e-12) for _c, _r, _f, cur, rf in cams) and         (not pts_cur or np.allclose(pts_cur, pts_ref, atol=1e-12))
    missing = []
    if not pts_cur:
        missing.append("no 3D points solved in both (were the points calculated in 3DE, and is the export "
                       "from script 1.1 or later?)")
    if dv_cur["mean"] is None:
        missing.append("no deviation could be measured (no solved point has a 2D track)")
    if untouched:
        L.insert(0, "Note: the project still holds 3DE's solve unchanged. Run Calc in RexJaw before comparing.")
        L.insert(1, "")
    if missing or untouched:
        ok = False
        why = list(missing) + (["the solve has not been changed since the import: solve in RexJaw (Calc) first"]
                               if untouched else [])
        verdict = "NOT COMPARED: " + "; ".join(why) + "."
    else:
        ok = not differences
        verdict = ("SAME RESULT: RexJaw's solve matches 3DEqualizer's within tolerance." if ok else
                   "DIFFERENT: " + "; ".join(differences) + ".")
    return Comparison(ok, verdict, L, out)


def import_lines(checks: dict, notes=(), problems=()) -> list[str]:
    """Readable summary of ``import_checks`` (shown after opening a 3DE scene)."""
    L = ["Import check: RexJaw's maths on 3DE's solve, against 3DE's own numbers"]
    for name, st in (checks.get("lens") or {}).items():
        L.append(f"  lens {name}: remove-distortion vs 3DE  mean {_f(st['mean'])}  max {_f(st['max'])} px"
                 f"  ({st['n']} samples)  {_ok(st['max'])}")
    if not checks.get("lens"):
        L.append("  lens: no 3DE distortion samples in the file (not checked)")
    for key, label in (("pinhole", "pinhole backprojection (camera, focal, filmback)"),
                       ("distorted", "distorted backprojection (plus lens)")):
        st = checks.get(key) or {}
        if st.get("n"):
            L.append(f"  {label}: mean {_f(st['mean'])}  max {_f(st['max'])} px  ({st['n']} samples)"
                     f"  {_ok(st['max'])}")
        else:
            L.append(f"  {label}: no 3DE backprojections in the file (not checked)")
    if checks.get("worst") and (checks.get("distorted") or {}).get("max", 0) > TOL["check_px"]:
        L.append("  largest: " + ", ".join(f"{w['point']} in {w['camera']} frame {w['frame']} {w['px']:.3f} px"
                                           for w in checks["worst"][:3]))
    dv = checks.get("deviation_rexjaw") or {}
    if dv.get("mean") is not None:
        L.append(f"  deviation of the 3DE solve measured by RexJaw: mean {_f(dv['mean'])}  max {_f(dv['max'])} px")
    if notes:
        L.append("")
        L += [f"  {n}" for n in notes]
    if problems:
        L.append("")
        L.append(f"Problems ({len(problems)}):")
        L += [f"  {p}" for p in list(problems)[:40]]
    return L


def _track_frames(p) -> int:
    return int(sum(int(np.count_nonzero(t.valid)) for t in p.tracks.values()))


def _ok(v) -> str:
    if v is None:
        return ""
    return "OK" if v <= TOL["check_px"] else ("close" if v <= 0.5 else "DIFFERENT")


def _f(v) -> str:
    return "-" if v is None else f"{float(v):.4f}"
