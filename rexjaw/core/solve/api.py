"""Public solver API. Other teams code against these names.

    from rexjaw.core.solve import SolveOptions, solve
    result = solve(session.project, SolveOptions(solve_focal=True))
    print(result.report.average_px)
    session.batch("Solve", result.commands())     # one undo step

The solver is pure: it reads the project and never changes it.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from rexjaw.core.commands import Command, SetAttr, SetCurve, SetData, SetResult
from rexjaw.core.scene import Curve
from rexjaw.core.solve.build import OBJ_CH, build_problem
from rexjaw.core.solve.bundle import SolveCancelled
from rexjaw.core.solve.transforms import (axis_matrix, convert_pivot_curves, euler_to_matrix,
                                          matrix_to_euler, pivot_frame)

MODES = ("free", "nodal", "fixed_position", "nodal_offset")
LOSSES = ("huber", "cauchy", "none")


@dataclass
class SolveOptions:
    cameras: list[str] = field(default_factory=list)       # empty = all cameras
    groups: list[str] = field(default_factory=list)        # empty = all groups
    frame_range: tuple[int, int] | None = None             # shot frames, inclusive
    mode: str = "free"                                     # free | nodal | fixed_position | nodal_offset
    solve_focal: bool = False
    solve_distortion: list[str] = field(default_factory=list)
    solve_lens_center: bool = False
    solve_rolling_shutter: bool = False
    refine: bool = False                                   # start from the current values
    robust_loss: str = "huber"
    max_iterations: int = 50
    # extras
    animated_focal: bool = False         # solve focal per frame (zoom) as the camera "focal" curve
    focal_smoothness: float = 1.0        # weight of the zoom curve smoothness
    frames: list[int] | None = None      # solve only these shot frames (others held)
    solve_points: bool = True            # False: points with positions are held (resection only)
    solve_stereo: bool = False           # solve interocular and convergence of stereo rigs
    stereo_rig: bool = True              # partner cameras follow their rig master
    robust_scale_px: float = 2.0         # robust loss scale (pixels)
    focal_search: bool = True            # retry other start focals when a focal solve fails
    outer_iterations: int = 4            # rolling shutter / lens refresh passes
    plate_sizes: dict = field(default_factory=dict)   # camera id -> (w, h) override

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.robust_loss not in LOSSES:
            raise ValueError(f"robust_loss must be one of {LOSSES}")


@dataclass
class SolveReport:
    average_px: float = 0.0
    worst_px: float = 0.0
    frames_solved: int = 0
    params_solved: list[str] = field(default_factory=list)
    seconds: float = 0.0
    per_point: dict = field(default_factory=dict)          # point id -> average px
    per_frame: dict = field(default_factory=dict)          # camera id -> {frame: average px}
    messages: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)      # the result is suspect: read before using it
    focal_mm: dict = field(default_factory=dict)           # lens/camera name -> solved static focal
    extra: dict = field(default_factory=dict)              # rs readout, rig, nodal offset, ...
    lost_points: list[str] = field(default_factory=list)   # point ids without a position
    weak_points: dict = field(default_factory=dict)        # point id -> degrees of parallax (under 1)

    weak_frames: list = field(default_factory=list)        # (camera id, first, last, why) from the shot check

    def summary(self) -> str:
        return (f"average {self.average_px:.3f} px, worst {self.worst_px:.3f} px, "
                f"{self.frames_solved} frames, {self.seconds:.2f} s"
                + (f" - {len(self.warnings)} warning(s), see the report" if self.warnings else ""))


class SolveResult:
    def __init__(self, report: SolveReport, commands: list[Command]):
        self.report = report
        self._commands = commands

    def commands(self) -> list[Command]:
        """Fresh command objects (a result can be applied more than once)."""
        return copy.deepcopy(self._commands)


# --------------------------------------------------------------------- solve

def solve(project, options: SolveOptions | None = None, progress=None, cancel=None) -> SolveResult:
    """Solve cameras, objects, points and the parameters ``options`` enable.

    progress(fraction, text) is called from the calling thread; cancel() -> bool
    stops the solve (SolveCancelled is raised)."""
    from rexjaw.core.solve.pipeline import run

    opts = options or SolveOptions()
    opts.validate()
    notes = []
    if opts.animated_focal and not opts.solve_focal:
        # an animated focal is a solved focal: never ignore the zoom tick silently
        opts = copy.copy(opts)
        opts.solve_focal = True
        notes.append("animated focal (zoom) implies solving the focal length; focal solved per frame")
    opts, more = _from_attributes(project, opts)
    notes += more
    t0 = time.perf_counter()
    out = run(project, opts, progress, cancel)
    report, cmds = _results(project, out)
    report.messages[:0] = notes
    cmds += _postfilter(project, opts, report, cmds)
    from rexjaw.core.solve.after_calc import after_calc

    extra, warn = after_calc(project, cmds)
    cmds += extra
    report.warnings += warn
    report.seconds = time.perf_counter() - t0
    if progress is not None:
        progress(1.0, report.summary())
    return SolveResult(report, cmds)


def _from_attributes(project, opts):
    """Calc options the Attribute Editor sets: a camera whose Focal Length is
    Animated solves a zoom curve; the project's End Finetuning limits the
    final bundle's iterations."""
    notes = []
    sel = set(opts.cameras or [])
    cams = [c for c in project.cameras if getattr(c, "enabled", True) and (not sel or c.id in sel)]
    if any(getattr(c, "focal_mode", "fixed") == "animated" for c in cams) and not opts.animated_focal:
        opts = copy.copy(opts)
        opts.solve_focal = opts.animated_focal = True
        notes.append("a camera's focal length is set to Animated (zoom): focal solved per frame")
    lo = int(getattr(project, "min_end_finetune", 0))
    hi = int(getattr(project, "zoom_end_finetune" if opts.animated_focal else "max_end_finetune", 50))
    it = int(np.clip(opts.max_iterations, max(1, lo), max(1, lo, hi)))
    if it != opts.max_iterations:
        opts = copy.copy(opts)
        opts.max_iterations = it
    return opts, notes


def _postfilter(project, opts, report, cmds) -> list[Command]:
    """Post filter commands for a solve's result (solve/postfilter.py), with the
    deviation before and after filtering in report.extra["postfilter"]."""
    from rexjaw.core.solve import postfilter as PF

    solved = {(c.node_id, c.channel) for c in cmds if isinstance(c, SetCurve) and c.curve is not None}
    if not PF.needed(project, solved):
        return []
    trial = copy.deepcopy(project)
    for c in copy.deepcopy(cmds):
        c.do(trial)
    pf, done = PF.after_solve_cmds(trial, solved)
    if not pf:
        return []
    if done:
        raw_px = evaluate_error(trial, opts)
        for c in copy.deepcopy(pf):
            c.do(trial)
        filt_px = evaluate_error(trial, opts)
        report.extra["postfilter"] = {"raw_px": raw_px, "filtered_px": filt_px, "channels": done}
        report.messages.append(f"post filter: {'; '.join(done)} - deviation {raw_px:.3f} px raw, "
                               f"{filt_px:.3f} px filtered")
    return pf


def evaluate_error(project, options: SolveOptions | None = None) -> float:
    """Average reprojection error (px) of the CURRENT project values, without
    solving. Only frames with camera curves and points with positions count."""
    opts = copy.copy(options or SolveOptions())
    opts.refine = True
    opts.solve_focal = False
    opts.solve_distortion = []
    opts.solve_lens_center = opts.solve_rolling_shutter = opts.solve_stereo = False
    from rexjaw.core.solve.initialize import place_infinite

    try:
        b = build_problem(project, opts)
    except ValueError:
        return float("nan")
    p, st = b.problem, b.state
    place_infinite(p, st, b.has_value)
    obj_ok = b.obj_known
    ok = b.has_value[p.o_prow] & b.pt_known[p.o_pt]
    if len(p.objs):
        ok &= np.where(p.o_orow >= 0, obj_ok[np.maximum(p.o_orow, 0)], True)
    sel = np.nonzero(ok)[0]
    if not len(sel):
        return float("nan")
    e = _plate_errors(p, st, sel)
    return float(np.mean(e))


def _plate_errors(p, st, sel):
    uv, depth = p.predict(st, sel, distort=np.ones(len(sel), bool))
    e = np.linalg.norm(uv - p.o_raw[sel], axis=1)
    e[~(depth > 0) | ~np.isfinite(e)] = 1e3
    return e


# --------------------------------------------------------------- pivots

def convert_pivot(project, group_id: str, new_pos, new_rot) -> list[Command]:
    """Commands that move a group's static pivot to ``new_pos`` / ``new_rot``
    (degrees, the group's rotation order) and re-express its tx..rz curves so
    the on-screen motion stays identical (exact at every key). Points do not
    move: they are stored in rest space."""
    g = project.find(group_id)
    old = pivot_frame(g)
    tmp = copy.copy(g)
    tmp.pivot_pos = tuple(float(v) for v in new_pos)
    tmp.pivot_rot = tuple(float(v) for v in new_rot)
    new = pivot_frame(tmp)
    cmds: list[Command] = [SetAttr(g.id, "pivot_pos", tmp.pivot_pos), SetAttr(g.id, "pivot_rot", tmp.pivot_rot)]
    keys = sorted({int(f) for ch in OBJ_CH for f in getattr(g.curves.get(ch), "frames", [])})
    if not keys:
        return cmds
    ch = np.array([[g.value(c, f, 0.0) for c in OBJ_CH] for f in keys])
    newch = convert_pivot_curves(old, new, ch, g.rotation_order)
    interp = next((g.curves[c].interp for c in OBJ_CH if c in g.curves), "linear")
    for k, c in enumerate(OBJ_CH):
        if np.allclose(newch[:, k], 0.0, atol=1e-12) and c not in g.curves:
            continue
        cmds.append(SetCurve(g.id, c, Curve(keys, newch[:, k], interp)))
    return cmds


# -------------------------------------------------------------- results

def _merge_curve(node, channel, frames, values):
    """New curve with keys at ``frames``, keeping existing keys elsewhere.
    Frames in a locked range of the channel keep the curve's current values."""
    from rexjaw.core.curves.frame_locks import mask as locked_mask

    old = node.curves.get(channel)
    frames = np.asarray(frames, np.int64)
    values = np.asarray(values, np.float64).copy()
    if old is not None and len(old):
        lk = locked_mask(node, channel, frames)
        if lk.any():
            values[lk] = old.evaluate(frames[lk].astype(np.float64))
    if old is not None and len(old):
        keep = ~np.isin(old.frames, frames)
        frames = np.r_[old.frames[keep], frames]
        values = np.r_[old.values[keep], values]
        interp = old.interp
    else:
        interp = "linear"
    return Curve(frames, values, interp)


def _unwrap(v):
    return np.degrees(np.unwrap(np.radians(np.asarray(v, np.float64))))


def _results(project, out):
    b, st = out.b, out.st
    p = b.problem
    rep = SolveReport(messages=list(b.messages), warnings=list(getattr(out, "warnings", [])) + list(b.warnings))
    if b.unknown_size:
        rep.messages.append("plate size unknown, assumed 1920x1080: " + ", ".join(b.unknown_size))
    cmds: list[Command] = []
    # ---------------------------------------------------------- errors
    ok_obs = out.row_ok[p.o_prow] & out.pt_ok[p.o_pt]
    if len(p.objs):
        ok_obs &= np.where(p.o_orow >= 0, out.obj_ok[np.maximum(p.o_orow, 0)], True)
    sel = np.nonzero(ok_obs)[0]
    err = np.full(p.n_obs, np.nan)
    if len(sel):
        err[sel] = _plate_errors(p, st, sel)
    cam_ids = [c.id for c in p.cams]
    frames_of = np.array([p.cams[ci].frames[r - p.cams[ci].row0] for ci, r in zip(p.o_cam, p.o_row)],
                         np.int64) if p.n_obs else np.zeros(0, np.int64)
    solve_cam = np.array([p.cams[ci].role == "solve" for ci in p.o_cam], bool) if p.n_obs else np.zeros(0, bool)
    rep_sel = sel[solve_cam[sel]] if len(sel) else sel
    all_err = list(err[rep_sel])
    for ci, cid in enumerate(cam_ids):
        m = rep_sel[p.o_cam[rep_sel] == ci]
        if not len(m):
            continue
        d: dict[int, float] = {}
        fr = frames_of[m]
        for f in np.unique(fr):
            d[int(f)] = float(err[m[fr == f]].mean())
        rep.per_frame[cid] = d
    # ---------------------------------------------------------- cameras
    params = []
    for ci, c in enumerate(p.cams):
        if c.role != "solve":
            continue
        cam = b.cam_nodes[ci]
        rows = np.arange(c.row0, c.row0 + len(c.frames))
        good = out.row_ok[rows] & ~b.held_row[rows]
        if not good.any():
            rep.messages.append(f"{cam.name}: no frame could be solved")
            rep.warnings.append(f"{cam.name}: no frame could be solved; it needs at least 6 solved points "
                                f"in view per frame (or a closer start focal)")
            continue
        if (~good & ~b.held_row[rows]).any():
            rep.messages.append(f"{cam.name}: {int((~good & ~b.held_row[rows]).sum())} frames could not be solved")
        rr = rows[good]
        fr = c.frames[good]
        rep.frames_solved += len(rr)
        pose = np.zeros((len(rr), 6))
        prev = None
        for n, r in enumerate(rr):
            R, C = _row_world_pose(p, st, ci, r)
            pose[n, :3] = C
            near = st.CH[r, 3:6] if c.master < 0 else prev
            pose[n, 3:] = matrix_to_euler(R, c.order, near=near) if near is not None else matrix_to_euler(R, c.order)
            prev = pose[n, 3:]
        free = b.final_fCH[rows]
        written = []
        for k, ch in enumerate(OBJ_CH):
            if ch in cam.locked:
                continue
            derived = (c.master >= 0) or (k < 3 and c.pose_mode in ("nodal", "nodal_offset"))
            if not (free[:, k].any() or derived):
                continue
            v = pose[:, k] if k < 3 else _unwrap(pose[:, k])
            cmds.append(SetCurve(cam.id, ch, _merge_curve(cam, ch, fr, v)))
            written.append(ch)
        if free[:, 6].any():
            cmds.append(SetCurve(cam.id, "focal", _merge_curve(cam, "focal", fr, st.CH[rr, 6])))
            written.append("focal (animated)")
        if c.g_rs >= 0:
            v = float(np.clip(st.G[c.g_rs], 0.0, 1.0))
            cmds.append(SetAttr(cam.id, "rs_readout", v))
            written.append("rs_readout")
            rep.extra[f"{cam.name}.rs_readout"] = v
        if c.g_io >= 0:
            cmds.append(SetAttr(cam.id, "interocular", float(st.G[c.g_io])))
            written.append("interocular")
            rep.extra[f"{cam.name}.interocular"] = float(st.G[c.g_io])
        if c.g_conv >= 0:
            cmds.append(SetAttr(cam.id, "convergence", float(st.G[c.g_conv])))
            written.append("convergence")
            rep.extra[f"{cam.name}.convergence"] = float(st.G[c.g_conv])
        if c.g_piv >= 0:
            piv = [float(v) for v in st.G[c.g_piv:c.g_piv + 3]]
            off = [float(v) for v in st.G[c.g_off:c.g_off + 3]] if c.g_off >= 0 else [0.0, 0.0, 0.0]
            rep.extra[f"{cam.name}.pivot"] = piv
            rep.extra[f"{cam.name}.nodal_offset"] = off
            extra = copy.deepcopy(project.extra)
            extra.setdefault("solve", {}).setdefault("nodal", {})[cam.id] = {"pivot": piv, "offset": off}
            cmds.append(SetData(project.id, "extra", extra, label="Solve nodal offset"))
        if written:
            params.append(f"{cam.name}: {' '.join(written)}")
    # ------------------------------------------------------------ lenses
    for li, L in enumerate(p.lenses):
        node = L.node
        if node is None:
            continue
        written = []
        if L.g_focal >= 0:
            f = float(st.G[L.g_focal])
            cmds.append(SetAttr(node.id, "focal_mm", f))
            rep.focal_mm[node.name] = f
            written.append("focal_mm")
            for ci, c in enumerate(p.cams):
                cam = b.cam_nodes[ci]
                if c.lens == li and "focal" in cam.curves and "focal" not in cam.locked:
                    cmds.append(SetCurve(cam.id, "focal", None))
        if L.g_center >= 0:
            cmds.append(SetAttr(node.id, "center_offset", tuple(float(v) for v in st.G[L.g_center:L.g_center + 2])))
            written.append("center_offset")
        if L.g_dist:
            dist = dict(node.distortion)
            for name, g in L.g_dist.items():
                dist[name] = float(st.G[g])
            cmds.append(SetData(node.id, "distortion", dist, label="Solve distortion"))
            written += [f"dist:{n}" for n in L.g_dist]
        if L.dyn:
            from rexjaw.core.solve.problem import _with_values

            dyn = {k: dict(v) for k, v in node.dynamic.items()}
            for name, (table, gi) in L.dyn.items():
                dyn[name] = _with_values(table, st.G[gi])
            cmds.append(SetData(node.id, "dynamic", dyn, label="Solve dynamic distortion"))
            written += [f"dynamic:{n}" for n in L.dyn]
        if written:
            params.append(f"{node.name}: {' '.join(written)}")
    # ------------------------------------------------------------ objects
    for oi, o in enumerate(p.objs):
        g = b.obj_groups[oi]
        rows = np.arange(o.row0, o.row0 + len(o.shot))
        good = out.obj_ok[rows]
        if not good.any():
            continue
        free = b.final_fOCH[rows]
        written = []
        for k, ch in enumerate(OBJ_CH):
            if not free[:, k].any() or ch in g.locked:
                continue
            v = st.OCH[rows[good], k]
            v = v if k < 3 else _unwrap(v)
            cmds.append(SetCurve(g.id, ch, _merge_curve(g, ch, o.shot[good], v)))
            written.append(ch)
        if written:
            params.append(f"{g.name}: {' '.join(written)}")
    # ------------------------------------------------------------- points
    for i, pt in enumerate(b.point_nodes):
        grp = b.point_groups[i]
        held = (b.opts.groups and grp.id not in b.opts.groups) or (
            not b.opts.solve_points and (pt.solved or pt.survey == "exact"))
        m = sel[p.o_pt[sel] == i] if len(sel) else sel
        if not out.pt_ok[i] or not len(m):
            if not held and pt.solved:
                cmds.append(SetResult(pt.id, "solved", False))
            continue
        e = err[m]
        rep.per_point[pt.id] = float(e.mean())
        if held:
            continue
        cmds += [SetResult(pt.id, "pos", tuple(float(v) for v in st.PX[i])),
                 SetResult(pt.id, "solved", True),
                 SetResult(pt.id, "error_px", float(e.mean()))]
        errors = {k: v for k, v in pt.errors.items() if k not in cam_ids}
        for ci, cid in enumerate(cam_ids):
            mm = m[p.o_cam[m] == ci]
            if len(mm):
                errors[cid] = Curve(frames_of[mm], err[mm])
        cmds.append(SetData(pt.id, "errors", errors, label="Solve errors"))
    if any(not out.pt_ok[i] for i in range(len(b.point_nodes))):
        n = sum(1 for i in range(len(b.point_nodes)) if not out.pt_ok[i])
        rep.lost_points = [b.point_nodes[i].id for i in range(len(b.point_nodes)) if not out.pt_ok[i]]
        rep.messages.append(f"{n} point{'s' if n != 1 else ''} could not be calculated: "
                            + _names(project, rep.lost_points))
    weak = {b.point_nodes[i].id: v for i, v in getattr(out, "weak", {}).items() if out.pt_ok[i]}
    if weak:
        rep.weak_points = weak
        n = len(weak)
        rep.messages.append(f"{n} point{'s have' if n != 1 else ' has'} a weak depth (seen from less than "
                            f"{WEAK_DEG:g} degree apart), the direction is good: " + _names(project, weak))
    if b.point_nodes:
        params.append(f"{int(out.pt_ok.sum())} points")
    # ---------------------------------------------------- passive / mocap
    views = None
    for pt, grp, X, _ in out.passive:
        if X is None:
            if pt.solved:
                cmds.append(SetResult(pt.id, "solved", False))
            continue
        errs = _point_errors(b, out, pt, lambda s: X)
        e = np.concatenate([v[1] for v in errs.values()]) if errs else np.zeros(0)
        cmds += [SetResult(pt.id, "pos", tuple(float(v) for v in X)), SetResult(pt.id, "solved", True),
                 SetResult(pt.id, "error_px", float(e.mean()) if len(e) else 0.0)]
        cmds.append(SetData(pt.id, "errors", {k: Curve(f, v) for k, (f, v) in errs.items()}, label="Solve errors"))
        rep.per_point[pt.id] = float(e.mean()) if len(e) else 0.0
    for pt, grp, frames, Xs in out.mocap:
        if not len(frames):
            continue
        for k, ch in enumerate(("pos_x", "pos_y", "pos_z")):
            cmds.append(SetCurve(pt.id, ch, Curve(frames, Xs[:, k])))
        lookup = {int(f): X for f, X in zip(frames, Xs)}
        errs = _point_errors(b, out, pt, lambda s: lookup.get(int(round(s))))
        e = np.concatenate([v[1] for v in errs.values()]) if errs else np.zeros(0)
        cmds += [SetResult(pt.id, "pos", tuple(float(v) for v in Xs[0])), SetResult(pt.id, "solved", True),
                 SetResult(pt.id, "error_px", float(e.mean()) if len(e) else 0.0)]
        cmds.append(SetData(pt.id, "errors", {k: Curve(f, v) for k, (f, v) in errs.items()}, label="Solve errors"))
        rep.per_point[pt.id] = float(e.mean()) if len(e) else 0.0
        all_err += list(e)
    if any(len(f) for _, _, f, _ in out.mocap):
        params.append(f"{sum(1 for m in out.mocap if len(m[2]))} mocap points")
    _ = views
    rep.params_solved = params
    if all_err:
        rep.average_px = float(np.mean(all_err))
        rep.worst_px = float(np.max(all_err))
    rep.warnings += quality_warnings(rep, project)
    return rep, cmds


# Quality thresholds (m2). Good solves of tracked plates average 0.05-0.5 px
# (QA's passing shots 0.055-0.11 px; 0.3 px tracking noise gives ~0.35 px), so
# an average above BAD_AVERAGE_PX means a wrong camera, not noisy tracks (QA's
# failed solves: 2.31 and 163.8 px). Single points or frames are judged
# against the solve's own median, so a few broken ones show up even when the
# average still looks fine.
WEAK_DEG = 1.0                  # rays opening up less than this give a weak depth (pipeline.WEAK_DEG)
BAD_AVERAGE_PX = 1.0
OUTLIER_FACTOR = 10.0           # x the median point / frame error ...
OUTLIER_POINT_PX = 5.0          # ... and at least this many px for a point
OUTLIER_FRAME_PX = 3.0          # ... or for a frame


def _names(project, ids, most: int = 12) -> str:
    names = [getattr(project.try_find(i), "name", i) if project is not None else i for i in ids]
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def quality_warnings(rep: SolveReport, project=None) -> list[str]:
    """Warnings for a solve that is far worse than a good one (absolute and
    relative thresholds above)."""
    out = []
    if rep.average_px > BAD_AVERAGE_PX:
        out.append(f"average error {rep.average_px:.2f} px is far above a good solve (< {BAD_AVERAGE_PX:g} px, "
                   f"usually 0.05-0.5 px): the cameras are probably wrong. Check the solve settings "
                   f"(focal, zoom, camera mode), the start focal and the tracks")
    pe = np.array(list(rep.per_point.values()), float)
    pe = pe[np.isfinite(pe)]
    if len(pe) >= 4:
        thr = max(OUTLIER_POINT_PX, OUTLIER_FACTOR * float(np.median(pe)))
        bad = [k for k, v in rep.per_point.items() if np.isfinite(v) and v > thr]
        if bad:
            names = [getattr(project.try_find(k), "name", k) if project is not None else k for k in bad]
            out.append(f"{len(bad)} point(s) fit far worse than the rest (> {thr:.1f} px, worst "
                       f"{max(rep.per_point[k] for k in bad):.1f} px): " + ", ".join(names[:8])
                       + (" ..." if len(names) > 8 else "") + ". Bad tracks or a wrong group: use Find outliers")
    for cid, d in rep.per_frame.items():
        fe = np.array(list(d.values()), float)
        if len(fe) < 4:
            continue
        thr = max(OUTLIER_FRAME_PX, OUTLIER_FACTOR * float(np.median(fe)))
        bad = sorted(f for f, v in d.items() if v > thr)
        if bad:
            name = getattr(project.try_find(cid), "name", cid) if project is not None else cid
            out.append(f"{name}: {len(bad)} frame(s) fit far worse than the rest (> {thr:.1f} px), "
                       f"frames {bad[0]}-{bad[-1]}")
    for k, v in rep.extra.items():
        if k.endswith(".rs_readout") and (v <= 1e-6 or v >= 1 - 1e-6):
            out.append(f"{k} = {v:g} sits on its bound: the readout is not observable in this shot "
                       f"(a constant pan is absorbed by the structure); set it from camera data")
    return out


def _row_world_pose(p, st, ci, r):
    from rexjaw.core.solve.initialize import row_pose
    c = p.cams[ci]
    if c.master < 0:
        return row_pose(p, st, r)
    m = p.cams[c.master]
    s = c.shot[r - c.row0]
    k = int(np.nonzero(np.abs(m.shot - s) < 1e-6)[0][0])
    R, C = row_pose(p, st, m.row0 + k)
    io = st.G[m.g_io] if m.g_io >= 0 else m.io
    conv = st.G[m.g_conv] if m.g_conv >= 0 else m.conv
    return R @ axis_matrix(1, np.radians(conv)), C + R[:, 0] * io + R[:, 1] * c.vshift - R[:, 2] * c.dshift


def _point_errors(b, out, pt, X_at):
    """Plate-pixel errors of a passive or mocap point: {camera id: (frames, err)}."""
    from rexjaw.core import lens as lensmod
    from rexjaw.core.solve import geometry as geo
    from rexjaw.core.solve.initialize import row_intr
    p, st = b.problem, out.st
    res = {}
    for ci, c in enumerate(p.cams):
        tr = pt.tracks.get(c.id)
        if tr is None:
            continue
        cam = b.cam_nodes[ci]
        fs, es = [], []
        for f, xy, v in zip(tr.frames, tr.xy, tr.valid):
            if not v:
                continue
            k = np.searchsorted(c.frames, f)
            if k >= len(c.frames) or c.frames[k] != f or not out.row_ok[c.row0 + k]:
                continue
            X = X_at(float(f) * float(getattr(cam, "sync_rate", 1.0)) + cam.frame_offset)
            if X is None:
                continue
            R, C = _row_world_pose(p, st, ci, c.row0 + k)
            uv, z = geo.project(R, C, row_intr(p, st, c.row0 + k), np.asarray(X)[None])
            L = p.lenses[c.lens]
            if not L.identity:
                uv = lensmod.distort(cam, L.node, float(f), uv, c.W, c.H)
            fs.append(int(f))
            es.append(float(np.linalg.norm(uv[0] - xy)) if z[0] > 0 else 1e3)
        if fs:
            res[c.id] = (np.array(fs, np.int64), np.array(es))
    return res


__all__ = ["SolveOptions", "SolveReport", "SolveResult", "SolveCancelled", "solve", "evaluate_error",
           "convert_pivot", "euler_to_matrix"]
