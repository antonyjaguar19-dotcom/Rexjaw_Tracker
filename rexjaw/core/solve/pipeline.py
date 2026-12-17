"""The solve sequence: build, start values, world alignment, bundle
adjustment (with rolling-shutter and lens outer loop), moving objects,
passive points and mocap. Pure: reads the project, returns arrays."""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from rexjaw.core.solve import geometry as geo
from rexjaw.core.solve import terms as T
from rexjaw.core.solve import focal_tries
from rexjaw.core.solve.build import OBJ_CH, Build, build_problem, undistort_observations
from rexjaw.core.solve.bundle import Bundle
from rexjaw.core.solve.initialize import (COVER_ENOUGH, FREE_MIN_POINTS, FREE_WEAK_ANGLE, Grower, init_free, init_rotation,
                                          most_common_points, obs_errors, place_infinite, infinite_as_positions, radial_prior,
                                          row_intr, row_pose, set_row_pose)
from rexjaw.core.solve.problem import CamSpec, Problem, State
from rexjaw.core.solve.transforms import (channels_from_transform, compose, euler_to_matrix, invert,
                                          matrix_to_euler, rotvec_to_matrix, transform_from_channels)

ROT_MODES = ("nodal", "fixed_position")
OBJ_BAD_PX = 5.0           # median object error (px) above which an object solve is rejected
OBJ_MIN_POINTS = 6         # an object group needs this many points tracked together to start
ZOOM_SPLIT_TOL = 0.01      # half-difference of the split-half focal levels that triggers a warning


class Outcome:
    def __init__(self, b: Build, st: State):
        self.b, self.st = b, st
        self.warnings: list[str] = []
        self.row_ok = np.zeros(len(st.CH), bool)
        self.pt_ok = np.zeros(len(st.PX), bool)
        self.weak: dict[int, float] = {}   # point index -> degrees its rays open up (weak depth)
        self.obj_ok = np.zeros(len(st.OCH), bool)
        self.passive: list = []        # (point, group, X or None, {cam: (frames, err)})
        self.mocap: list = []          # (point, frames, X (n,3), {cam: (frames, err)})


def _prog(progress, a, b, text):
    def f(frac, t=""):
        if progress is not None:
            progress(a + (b - a) * frac, text if not t else f"{text}: {t}")
    return f


def run(project, opts, progress=None, cancel=None) -> Outcome:
    b = build_problem(project, opts)
    p, st = b.problem, b.state
    if p.n_obs == 0:
        raise ValueError("nothing to solve: no tracked points in the selected cameras")
    CH0 = st.CH.copy()
    world = p.o_orow < 0
    partner = np.array([p.cams[c].master >= 0 for c in p.o_cam], bool)
    _prog(progress, 0, 0.05, "Preparing")(1)
    focal_g = [L.g_focal for L in p.lenses if L.g_focal >= 0]
    animated = bool(opts.solve_focal and getattr(opts, "animated_focal", False))
    if animated and not opts.refine:
        _zoom_profile_start(b, st, world & ~partner)
        CH0 = st.CH.copy()
    st, g = _solve_world(b, st, CH0, world, partner, opts, cancel, _prog(progress, 0.05, 0.6, "Cameras"))
    if ((focal_g or animated) and not opts.refine and getattr(opts, "focal_search", True) and g is not None
            and _avg_err(p, st) > 1.0):
        best = (_avg_err(p, st), st, g, _keep(p))
        f0 = st.G[focal_g[0]] if focal_g else float(np.median(CH0[:, 6]))
        found = None
        if focal_tries.usable(p):
            found = focal_tries.run(project, opts, p, FOCAL_TRIES, getattr(b, "start_stage", 0), cancel,
                                    _prog(progress, 0.3, 0.6, "Focal search"))
        for t in found if found is not None else _focal_tries_here(b, CH0, opts, cancel, progress):
            if _miss(t) < _miss(best):
                best = t
        _, st, g, kept = best
        for k, v in kept.items():     # the problem as it was for the winner, not for the last try
            setattr(p, k, v)
        f1 = st.G[focal_g[0]] if focal_g else float(np.median(st.CH[:, 6]))
        b.messages.append(f"focal search: started at {f0:.2f} mm, finished at {f1:.2f} mm"
                          + (" (median of the zoom)" if not focal_g else ""))
    out = Outcome(b, st)
    if animated and g is not None:
        out.st = st = g.st = _zoom_level(b, st, out, opts, cancel)
    if g is not None:
        out.row_ok[:] = g.reg
        out.pt_ok[:] = g.tri
        out.weak = dict(getattr(g, "weak", {}))
    else:
        out.row_ok[:] = True
        out.pt_ok[:] = True
    out.row_ok |= b.held_row
    _partner_rows(p, out)
    if p.objs:
        _solve_objects(b, out, opts, cancel, _prog(progress, 0.6, 0.9, "Objects"))
    _prog(progress, 0.9, 1.0, "Passive points")(0)
    _passive_and_mocap(project, b, out)
    return out


def _zoom_profile_start(b: Build, st: State, obs_mask):
    """Start values for an animated focal: the relative zoom between
    consecutive frames from the spread of the tracks (median ratio of point
    distances, which a pan or a roll does not change), chained from the first
    frame, which keeps the start focal. Without it the two-view start reads
    the zoom as a dolly and lands in a wrong minimum."""
    p = b.problem
    obs = np.nonzero(obs_mask)[0]
    for ci, c in enumerate(p.cams):
        if c.role != "solve" or c.master >= 0 or len(c.frames) < 2:
            continue
        rows = np.arange(c.row0, c.row0 + len(c.frames))
        free = b.final_fCH[rows, 6]
        if not free.any():
            continue
        mine = obs[p.o_cam[obs] == ci]
        by = {}
        for o in mine:
            by.setdefault(int(p.o_prow[o]), {})[int(p.o_pt[o])] = p.o_ideal[o]
        z = np.ones(len(rows))
        for k in range(1, len(rows)):
            A, B = by.get(int(rows[k - 1]), {}), by.get(int(rows[k]), {})
            com = sorted(A.keys() & B.keys())
            ratio = 1.0
            if len(com) >= 4:
                a = np.array([A[i] for i in com])
                bb = np.array([B[i] for i in com])
                i, j = np.triu_indices(len(com), 1)
                da = np.linalg.norm(a[i] - a[j], axis=1)
                db = np.linalg.norm(bb[i] - bb[j], axis=1)
                m = da > 0.02 * c.W
                if m.sum() >= 3:
                    ratio = float(np.clip(np.median(db[m] / da[m]), 0.8, 1.25))
            z[k] = z[k - 1] * ratio
        if np.ptp(np.log(z)) < 0.02:
            continue   # no real zoom: keep the start focal
        st.CH[rows[free], 6] = st.CH[rows[0], 6] * z[free]
    b.messages.append("zoom start: relative focal per frame from the track spread")


def _passes(p: Problem, st: State, opts, cancel, n=6) -> State:
    """Restarted LM passes (fresh damping and robust weights) until the cost
    stops moving: a zoom's focal level lies in a long flat valley where one
    LM run stops early and the result depends on the start."""
    base = _cost(p, st, cancel)
    for _ in range(n):
        st, info = Bundle(p, int(opts.max_iterations), cancel).run(st)
        done = base - info.cost <= 1e-5 * base
        base = float(info.cost)
        if done:
            break
    return st


def _zoom_level(b: Build, st: State, out: Outcome, opts, cancel) -> State:
    """Converge the zoom fully, then check it: the shot is solved again from
    this result with each half of the points (alternate points); if the two
    halves put the focal curve more than ZOOM_SPLIT_TOL apart, the tracks do
    not pin the focal down and the report warns."""
    p = b.problem
    if not p.o_active.any() or not p.fCH[:, 6].any():
        return st
    st = _passes(p, st, opts, cancel)
    rows = np.nonzero(p.fCH[:, 6])[0]
    pts = np.unique(p.o_pt[p.o_active & (p.o_orow < 0)])
    if len(pts) < 16:
        return st
    act = p.o_active.copy()
    levels = []
    try:
        for half in (pts[0::2], pts[1::2]):
            p.o_active = act & np.isin(p.o_pt, half)
            sh = _passes(p, st.copy(), opts, cancel, n=3)
            levels.append(float(np.exp(np.mean(np.log(sh.CH[rows, 6] / st.CH[rows, 6])))))
    finally:
        p.o_active = act
    spread = abs(levels[0] - levels[1]) / 2
    b.messages.append(f"zoom check: halves of the points give focal x{levels[0]:.4f} / x{levels[1]:.4f}")
    if spread > ZOOM_SPLIT_TOL:
        out.warnings.append(
            f"zoom focal is poorly determined and cannot be trusted: two halves of the points put "
            f"the focal curve {100 * 2 * spread:.1f} % apart, and the real error can be tens of "
            f"percent, with the camera position off to match. Do not deliver this camera. Solve "
            f"with lens metadata (set the focal curve and lock it), add survey points or "
            f"constraints, or track more points spread across the frame and in depth")
    return st


def _cost(p: Problem, st: State, cancel) -> float:
    _, info = Bundle(p, 0, cancel).run(st)
    return float(info.cost)


def _avg_err(p: Problem, st: State) -> float:
    sel = np.nonzero(p.o_active)[0]
    if not len(sel):
        return 1e9
    r, ok = p.residuals(st, sel)
    e = np.sqrt((r * r).sum(1))
    return float(e[ok].mean()) if ok.any() else 1e9


def _partner_rows(p: Problem, out: Outcome):
    for c in p.cams:
        if c.master >= 0:
            m = p.cams[c.master]
            rows = np.arange(c.row0, c.row0 + len(c.frames))
            for r, s in zip(rows, c.shot):
                k = np.nonzero(np.abs(m.shot - s) < 1e-6)[0]
                out.row_ok[r] = bool(len(k)) and out.row_ok[m.row0 + k[0]]


# --------------------------------------------------------------------- world

def _solve_world(b: Build, st: State, CH0, world, partner, opts, cancel, prog):
    p = b.problem
    p.o_active = np.ones(p.n_obs, bool)
    p.extra_terms = []
    p.inf_on = False
    p.fPX = ~b.pt_fixed        # an earlier try frees only the points it placed
    # Infinitely Distant points do not say where the camera is, so the start is
    # made without them; they join the bundle below, as directions.
    far = p.pt_inf[p.o_pt]
    gobs_all = np.nonzero(world & ~partner)[0]
    gobs = np.nonzero(world & ~partner & ~far)[0]
    only_far = bool(len(gobs_all)) and not len(gobs)
    known_rows = b.held_row | (b.has_value & bool(opts.refine))
    for c in p.cams:   # stereo partners take their pose from the master
        if c.master >= 0:
            known_rows[c.row0:c.row0 + len(c.frames)] = False
    known_pts = b.pt_known & (p.point_obj < 0) & ~p.pt_inf
    solve_cams = [i for i, c in enumerate(p.cams) if c.role == "solve" and c.master < 0]
    counts = {i: int(np.sum(p.o_cam[gobs] == i)) for i in solve_cams}
    primary = max(solve_cams, key=lambda i: counts[i]) if solve_cams else None
    final_fCH = b.final_fCH.copy()
    rot = primary is not None and p.cams[primary].pose_mode in ROT_MODES + ("nodal_offset",)
    if rot or only_far:
        gobs = gobs_all                 # a turning camera sees every point as a direction
        counts = {i: int(np.sum(p.o_cam[gobs] == i)) for i in solve_cams}
        primary = max(solve_cams, key=lambda i: counts[i]) if solve_cams else None
    if only_far and not rot:
        rot = primary is not None
        final_fCH[:, :3] = False
        note = ("every point is Infinitely Distant: only the camera's rotation can be calculated, its position "
                "stays as it is")
        if note not in b.warnings:
            b.warnings.append(note)
    fCH = final_fCH.copy()
    all_rows = np.unique(p.o_prow[gobs])
    p.scale = _scale_guess(p, st, known_pts)
    anchored = known_rows.any() or known_pts.sum() >= 6
    g = None
    need = (~known_rows[all_rows]).any() or (~known_pts[np.unique(p.o_pt[gobs])]).any()
    animated = bool(opts.solve_focal and getattr(opts, "animated_focal", False))
    fG_grow = b.final_fG & np.array([n.startswith("focal:") for n in p.gnames], bool)
    prog(0.05, "start values")
    if need:
        if rot:
            if anchored and known_rows.any():
                g = Grower(p, st, gobs, fCH, rotation_only=True, cancel=cancel, depth=p.scale)
                g.reg[:] = known_rows
                g.tri[:] = known_pts
                g.triangulate()
                g.grow(all_rows)
            else:
                g = init_rotation(p, st, primary, gobs, fCH, depth=p.scale, cancel=cancel)
        else:
            if anchored:
                g = Grower(p, st.copy(), gobs, fCH, cancel=cancel, animated_focal=animated)
                g.fG = fG_grow
                g.reg[:] = known_rows
                g.tri[:] = known_pts
                g.triangulate()
                g.grow(all_rows)
                if not known_rows.any() and (g.reg.sum() < max(2, 0.5 * len(all_rows))):
                    # too few known points in view: start from scratch and align
                    g, anchored = None, False
        if g is None and not rot:
            try:
                g = _start_free(b, st, primary, gobs, fCH, animated, cancel, fG_grow)
            except ValueError:
                if len(gobs) == len(gobs_all):
                    raise
                # too few near points to start from: the far ones help with the first frames
                gobs = gobs_all
                all_rows = np.unique(p.o_prow[gobs])
                g = _start_free(b, st, primary, gobs, fCH, animated, cancel, fG_grow)
            g.grow(all_rows)
        if g is None:
            raise ValueError("could not start the solve")
        st = g.st
        if not anchored:
            st = _align(b, st, CH0, g)
        g.st = st
    # final bundle: everything that is registered
    prog(0.4, "bundle adjustment")
    if g is not None:
        reg = g.reg | b.held_row
        g.tri[p.pt_inf] = False
        tri = g.tri | b.pt_fixed & (p.point_obj < 0) | place_infinite(p, st, reg)
        g.tri[:] = tri
        g.reg[:] = reg
    else:
        reg = np.ones(len(st.CH), bool)
        tri = np.ones(len(st.PX), bool)
        tri[p.pt_inf] = place_infinite(p, st)[p.pt_inf]
    _restore_locked(b, st, CH0)
    act = world & reg[p.o_prow] & tri[p.o_pt]
    act &= _partner_ok(p, reg)
    p.o_active = act
    p.fCH = final_fCH & (reg[:, None])
    p.fPX = ~b.pt_fixed & tri
    p.fG = b.final_fG.copy()
    p.fOCH = np.zeros_like(b.final_fOCH)
    ref = g.ref if g is not None and g.ref[0] is not None else (_first_solve_row(p, b), None)
    p.extra_terms = _terms(b, st, ref, rot, world_only=True)
    st = _bundle_outer(b, st, opts, cancel, prog)
    if g is not None:
        # completion pass: frames and points the start could not place
        missing_rows = (~g.reg[all_rows]).any()
        p.fPX = ~b.pt_fixed
        missing_pts = (~g.tri[np.unique(p.o_pt[gobs])] & p.fPX[np.unique(p.o_pt[gobs])]).any()
        if missing_rows or missing_pts:
            g.st = st
            g.bad[:] = False
            terms_saved = g.extra
            g.extra = [t for t in p.extra_terms if not isinstance(t, T.DirectionLength)]
            infinite_as_positions(p, st, g.reg, p.scale * (1.0 if rot else 1e3))
            n0 = int(g.reg.sum()) + int(g.tri.sum())
            g.grow(all_rows)
            g.extra = terms_saved
            st = g.st
            g.tri[p.pt_inf] = False
            g.tri |= place_infinite(p, st, g.reg | b.held_row)
            p.fPX = ~b.pt_fixed & g.tri
            if int(g.reg.sum()) + int(g.tri.sum()) > n0:
                reg, tri = g.reg | b.held_row, g.tri
                p.o_active = world & reg[p.o_prow] & tri[p.o_pt]
                p.fCH = final_fCH & (reg[:, None])
                p.fPX = ~b.pt_fixed & tri
                p.fG = b.final_fG.copy()
                p.fOCH = np.zeros_like(b.final_fOCH)
                p.extra_terms = _terms(b, st, ref, rot, world_only=True)
                st = _bundle_outer(b, st, opts, cancel, prog)
        if not rot:
            st = _keep_weak_points(b, st, g, gobs, opts, cancel)
            g.st = st
            g.weak = _weak_depths(b, st, g, gobs)
    return st, g


WEAK_DEG = 1.0             # a point seen from less than this much apart has a weak depth
FAR_PX = 0.05              # parallax nobody can see: the point sits as far out as this allows


def _keep_weak_points(b: Build, st: State, g: Grower, gobs, opts, cancel) -> State:
    """Points the start left out because their rays hardly open up (distant ones).

    Their direction is as good as any other point's, only the depth is weak. They are
    placed with the cameras held, then join one more bundle: a distant point steadies the
    camera's rotation. A point whose depth cannot be seen at all goes as far out as its
    tracks allow. The result is used only when it fits the points found before as well."""
    p = b.problem
    reg = g.reg | b.held_row
    left = [int(i) for i in np.unique(p.o_pt[gobs]) if not g.tri[i] and not b.pt_fixed[i] and not p.pt_inf[i]]
    if not left:
        return st
    trial, placed = st.copy(), []
    for i in left:
        if i < len(getattr(p, "point_tri", ())) and p.point_tri[i] == "strict":
            continue                       # the artist asked for wide rays only
        os_ = np.array([o for o in g.by_pt.get(i, []) if reg[p.o_prow[o]]], np.int64)
        if len(os_) < 2:
            continue
        X = _far_point(p, st, os_)
        if X is not None:
            trial.PX[i] = X
            placed.append(i)
    if not placed:
        return st
    old_obs = np.nonzero(p.o_active)[0]
    before = float(np.mean(obs_errors(p, st, old_obs))) if len(old_obs) else np.inf
    saved = p.o_active, p.fPX
    new = np.zeros(len(st.PX), bool)
    new[placed] = True
    p.o_active = saved[0] | (new[p.o_pt] & (p.o_orow < 0) & reg[p.o_prow] & _partner_ok(p, reg))
    p.fPX = ~b.pt_fixed & (g.tri | new)
    joint, _ = Bundle(p, int(opts.max_iterations), cancel).run(trial.copy())
    after = float(np.mean(obs_errors(p, joint, old_obs))) if len(old_obs) else 0.0
    if after <= before * 1.02 + 1e-3:
        trial = joint
    else:
        p.o_active = saved[0]              # the cameras stay as they were; the points keep their place
    p.fPX = saved[1] | new
    for i in placed:
        os_ = np.array([o for o in g.by_pt[i] if reg[p.o_prow[o]]], np.int64)
        e = obs_errors(p, trial, os_)
        if not np.all(np.isfinite(e)) or np.median(e) > 8.0:
            continue                       # not a distant point: its track does not fit
        g.tri[i] = True
    ok = new & ~g.tri
    if ok.any():
        p.o_active = p.o_active & ~ok[p.o_pt]
        p.fPX = p.fPX & ~ok
    return trial


def _weak_depths(b: Build, st: State, g: Grower, gobs) -> dict[int, float]:
    """Calculated points whose rays open up less than WEAK_DEG: {point: degrees}."""
    p = b.problem
    out = {}
    # every placed frame, not only the observations the cameras were solved from: a distant point
    # that was placed with the cameras held is the weakest of all
    obs = gobs[(g.reg | b.held_row)[p.o_prow[gobs]] & (p.o_orow[gobs] < 0)]
    if not len(obs):
        return out
    _R, C, _i = p.poses(st, obs)
    pt = p.o_pt[obs]
    for i in np.unique(pt):
        if g.tri[i] and not b.pt_fixed[i] and not p.pt_inf[i]:
            a = geo.ray_angle_deg(st.PX[i], C[pt == i])
            if a < WEAK_DEG:
                out[int(i)] = a
    return out


def _far_point(p: Problem, st: State, os_) -> np.ndarray | None:
    """Position of a point with nearly parallel rays, cameras held: the direction from the
    mean of the rays, the inverse of the depth from what little they open up."""
    R, C, intr = p.poses(st, os_)
    uv = p.o_ideal[os_]
    if not np.all(np.isfinite(uv)):
        m = np.all(np.isfinite(uv), 1)
        R, C, intr, uv = R[m], C[m], intr[m], uv[m]
        if len(uv) < 2:
            return None
    ray = np.stack([(uv[:, 0] - intr[:, 2]) / intr[:, 0], -(uv[:, 1] - intr[:, 3]) / intr[:, 1],
                    -np.ones(len(uv))], 1)
    d = np.einsum("nij,nj->ni", R, ray)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    C0 = C.mean(0)
    u = d.mean(0)
    u /= np.linalg.norm(u)
    e1 = np.cross(u, [0.0, 1.0, 0.0] if abs(u[1]) < 0.9 else [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    # seen from C the point C0 + (u + a e1 + b e2) / q lies along u + a e1 + b e2 - q (C - C0)
    f = float(np.median(intr[:, 0]))
    off = C - C0
    reach = max(float(np.linalg.norm(off, axis=1).max()), 1e-9)
    q_min = FAR_PX / f / reach
    A, y = [], []
    for e in (e1, e2):
        s = (d @ e) / (d @ u)
        A.append(np.stack([np.full(len(d), float(e is e1)), np.full(len(d), float(e is e2)), -(off @ e) + s * (off @ u)], 1))
        y.append(s)
    sol = np.linalg.lstsq(np.vstack(A), np.concatenate(y), rcond=None)[0]
    q = max(float(sol[2]), q_min)
    X = C0 + (u + sol[0] * e1 + sol[1] * e2) / q
    return X if np.all(np.isfinite(X)) else None


def _root_rows(b: Build, cam: int):
    """Rows of the camera's rootframes A and B (3DE's Special Frames), or None."""
    from rexjaw.core.scene import NO_FRAME

    node = b.cam_nodes[cam] if cam < len(b.cam_nodes) else None
    fa, fb = getattr(node, "rootframe_a", NO_FRAME), getattr(node, "rootframe_b", NO_FRAME)
    c = b.problem.cams[cam]
    if NO_FRAME in (fa, fb) or fa == fb:
        # Point Group: Autom. Determine Rootframes off - start from the first and
        # last frame of the camera instead of searching for the best pair
        auto = all(getattr(g, "auto_rootframes", True) for g in b.project.groups if g.kind == "camera") \
            if getattr(b, "project", None) is not None else True
        if auto or len(c.frames) < 2:
            return None
        return (c.row0, c.row0 + len(c.frames) - 1)
    rows = []
    for f in (fa, fb):
        hit = np.nonzero(np.asarray(c.frames) == f)[0]
        if not len(hit):
            return None
        rows.append(c.row0 + int(hit[0]))
    return tuple(rows)


def _start_free(b: Build, st: State, cam: int, gobs, fCH, animated, cancel, fG):
    """Two-view start of a free-move solve. The normal start wants 12 points and
    1.5 degrees of parallax. A short push-in or a shot with few points has less,
    so weaker starts follow; those need proof that the camera moved, because
    noise on a tripod shot would otherwise pass for a tiny move."""
    p = b.problem
    n_rows = len(np.unique(p.o_prow[gobs][p.o_cam[gobs] == cam]))
    roots = _root_rows(b, cam)
    best = None
    for k, (pts, angle) in enumerate(((12, 1.0), (FREE_MIN_POINTS, 1.0), (FREE_MIN_POINTS, FREE_WEAK_ANGLE))):
        if k < getattr(b, "start_stage", 0):
            continue                # the focal search: an earlier try needed this stage
        g = init_free(p, st, cam, gobs, fCH, animated_focal=animated, cancel=cancel, depth_target=p.scale,
                      fG=fG, min_common=pts, min_angle=angle, need_depth=k > 0, roots=roots)
        # a weaker start replaces a stronger one only where that one got stuck
        # in a small part of the shot
        if g is not None and (best is None or g.reg.sum() > 1.5 * best[1].reg.sum()):
            best = (k, g)
        if best is not None and best[1].reg.sum() >= COVER_ENOUGH * n_rows:
            break
    if best is not None:
        k, g = best
        b.start_stage = k
        note = ("few points or little camera movement, so a small error does not prove the camera is right: "
                "the focal and the direction of the move can be well off. Track 12 or more points at different "
                "depths, or enter the real focal, then solve again")
        if k and note not in b.warnings:
            b.warnings.append(note)
        return g
    n = most_common_points(p, cam, gobs)
    if n < FREE_MIN_POINTS:
        raise ValueError(f"not enough points: at most {n} are tracked together in two frames, and a free-move "
                         f"solve needs {FREE_MIN_POINTS} (8 to 12 is better). Track more points, "
                         f"or make the tracks longer so they overlap")
    raise ValueError("could not start the solve: between any two frames the points move as if the camera only "
                     "turned (a tripod shot), or they all lie on one flat surface. If the camera stood on a tripod, "
                     "set Camera motion to Nodal. If it moved, track points at different depths")


def _first_solve_row(p, b):
    rows = np.nonzero(~b.held_row)[0]
    return int(rows[0]) if len(rows) else None


def _partner_ok(p: Problem, reg):
    """Partner observations need their master's row registered."""
    return reg[p.o_prow]


def _scale_guess(p: Problem, st: State, known_pts) -> float:
    if known_pts.sum() >= 2:
        X = st.PX[known_pts]
        d = np.linalg.norm(X - X.mean(0), axis=1)
        return float(max(np.median(d) * 3, 1e-6))
    return 100.0


FOCAL_TRIES = (0.5, 0.7, 1.4, 2.0)     # start focals of the search, times the entered one


def _miss(t) -> float:
    """How bad a try is: its error, raised by the share of the shot it left out
    (a low error over part of the shot is not a better solve)."""
    return t[0] / max(float(t[2].reg.mean()), 1e-9)


def solve_from_focal(b: Build, CH0, k: float, opts, cancel, prog):
    """Solve the cameras from ``k`` times the start focal."""
    p = b.problem
    g_focal = [L.g_focal for L in p.lenses if L.g_focal >= 0]
    st = b.state.copy()
    st.G[g_focal] = b.state.G[g_focal] * k
    st.CH[:, 6] = CH0[:, 6] * k
    world = p.o_orow < 0
    partner = np.array([p.cams[c].master >= 0 for c in p.o_cam], bool)
    return _solve_world(copy.copy(b), st, CH0, world, partner, opts, cancel, prog)


def _focal_tries_here(b: Build, CH0, opts, cancel, progress):
    from rexjaw.core.solve.bundle import SolveCancelled

    for k in FOCAL_TRIES:
        try:
            st, g = solve_from_focal(b, CH0, k, opts, cancel, _prog(progress, 0.05, 0.6, f"Focal search {k:g}x"))
        except SolveCancelled:
            raise
        except Exception:
            continue
        if g is not None:
            yield _avg_err(b.problem, st), st, g, _keep(b.problem)


def _keep(p: Problem) -> dict:
    """What one solve leaves in the problem."""
    return {k: copy.copy(getattr(p, k)) for k in ("o_active", "o_ideal", "fCH", "fPX", "fG", "fOCH",
                                                  "extra_terms", "scale", "inf_on")}


def _restore_locked(b: Build, st: State, CH0):
    p = b.problem
    for i, c in enumerate(p.cams):
        cam = b.cam_nodes[i]
        r = slice(c.row0, c.row0 + len(c.frames))
        for k, ch in enumerate(("tx", "ty", "tz", "rx", "ry", "rz", "focal")):
            if ch in cam.locked:
                st.CH[r, k] = CH0[r, k]
        held = b.held_row[r]
        st.CH[r][held] = CH0[r][held]
    # locked frame ranges keep the project's keys
    if b.lock_CH is not None and b.lock_CH.any():
        st.CH[b.lock_CH] = CH0[b.lock_CH]
    if b.lock_OCH is not None and len(b.lock_OCH) and b.lock_OCH.any():
        st.OCH[b.lock_OCH] = b.OCH0[b.lock_OCH]
        if c.pose_mode == "fixed_position":
            st.CH[r, :3] = CH0[r, :3]


def _bundle_outer(b: Build, st: State, opts, cancel, prog):
    p = b.problem
    rs = False  # rolling shutter is exact in the model (no outer pass needed)
    lens_dyn = any(not L.identity for L in p.lenses)
    n_outer = int(getattr(opts, "outer_iterations", 4)) if lens_dyn else 1
    prev = None
    for k in range(n_outer):
        if rs:
            p.update_velocity(st)
        if lens_dyn and k:
            p.o_ideal = undistort_observations(p, b)
        st, info = Bundle(p, int(opts.max_iterations), cancel,
                          lambda f, t: prog(0.4 + 0.6 * (k + f) / n_outer, t)).run(st)
        if prev is not None and abs(prev - info.cost) <= 1e-7 * max(prev, 1e-300):
            break
        prev = info.cost
    return st


# ----------------------------------------------------------------- alignment

def _align(b: Build, st: State, CH0, g: Grower) -> State:
    """Place an arbitrary-frame reconstruction in the world: survey points,
    locked channels, distance constraints, else the default frame."""
    p = b.problem
    st = st.copy()
    tri = g.tri & (p.point_obj < 0)
    # Exact survey points are held, so the free start never triangulated them:
    # triangulate them here, in the start's own frame, only to place it.
    held = [i for i, pt in enumerate(b.point_nodes)
            if p.point_obj[i] < 0 and pt.survey == "exact" and not tri[i] and not p.fPX[i]]
    start_pos = {}
    if held:
        keep_px, keep_f = g.st.PX[held].copy(), p.fPX[held].copy()
        p.fPX[held] = True
        try:
            g.triangulate(held)
            start_pos = {i: g.st.PX[i].copy() for i in held if g.tri[i]}
        finally:
            g.tri[held] = False
            g.st.PX[held] = keep_px
            p.fPX[held] = keep_f
    sv, tg, w = [], [], []
    for i, pt in enumerate(b.point_nodes):
        if p.point_obj[i] >= 0 or pt.survey not in ("exact", "approximate"):
            continue
        if tri[i] or i in start_pos:
            sv.append(start_pos[i] if i in start_pos else st.PX[i])
            tg.append(pt.survey_pos)
            w.append(1e3 if pt.survey == "exact" else max(pt.survey_weight, 1e-6))
    regs = np.nonzero(g.reg & ~b.held_row)[0]
    locked = []
    for i, c in enumerate(p.cams):
        cam = b.cam_nodes[i]
        for k, ch in enumerate(OBJ_CH):
            if ch in cam.locked and c.role == "solve":
                rr = regs[(regs >= c.row0) & (regs < c.row0 + len(c.frames))]
                if c.pose_mode in ("nodal", "nodal_offset") and k < 3:
                    continue
                locked += [(r, k) for r in rr]
    S = None
    if len(sv) >= 3:
        S = geo.umeyama(np.array(sv), np.array(tg), True, np.array(w))
    elif len(sv) == 2:
        # Two survey points fix position and scale (3DE solves with fewer than
        # three): map the solved pair onto the surveyed pair with the smallest
        # rotation; the roll about their axis is left to the bundle and to locks.
        S = _two_point_similarity(np.array(sv), np.array(tg))
    elif locked:
        S = _fit_locks(p, st, CH0, locked)
    if S is None and len(sv) == 1:
        S = (1.0, np.eye(3), np.asarray(tg[0], float) - np.asarray(sv[0], float))
    if S is not None:
        _apply_similarity(p, st, g, *S)
    if len(sv) < 2:
        for con in b.point_terms:
            if con[0] == "distance":
                i, j = con[1]
                d = np.linalg.norm(st.PX[i] - st.PX[j])
                if d > 0 and tri[i] and tri[j]:
                    s = con[2].value / d
                    # scale about the survey point, else the reference camera
                    C0 = (np.asarray(tg[0], float) if sv else
                          row_pose(p, st, g.ref[0])[1] if g.ref[0] is not None else np.zeros(3))
                    _apply_similarity(p, st, g, s, np.eye(3), C0 * (1 - s))
                    p.scale *= s
                break
    return st


def _two_point_similarity(src: np.ndarray, dst: np.ndarray):
    """(s, R, t) taking src[0], src[1] onto dst[0], dst[1]: scale from the
    lengths, the smallest rotation between the two directions."""
    a, b = src[1] - src[0], dst[1] - dst[0]
    la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if la < 1e-12 or lb < 1e-12:
        return None
    a, b = a / la, b / lb
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        if c > 0:
            R = np.eye(3)
        else:   # opposite: half turn about any axis normal to a
            n = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
            n /= np.linalg.norm(n)
            R = 2.0 * np.outer(n, n) - np.eye(3)
    else:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K * (1.0 / (1.0 + c))
    s = lb / la
    return s, R, dst[0] - s * R @ src[0]


def _apply_similarity(p: Problem, st: State, g: Grower, s, R, t):
    for r in np.nonzero(g.reg)[0]:
        Rr, C = row_pose(p, st, r)
        set_row_pose(p, st, r, R @ Rr, s * R @ C + t)
    m = g.tri & (p.point_obj < 0) & p.fPX
    st.PX[m] = s * st.PX[m] @ R.T + t
    for c in p.cams:
        if c.g_piv >= 0:
            st.G[c.g_piv:c.g_piv + 3] = s * R @ st.G[c.g_piv:c.g_piv + 3] + t


def _fit_locks(p: Problem, st: State, CH0, locked):
    rows = sorted({r for r, _ in locked})
    poses = {r: row_pose(p, st, r) for r in rows}
    order = {r: p.cams[_row_cam(p, r)].order for r in rows}
    sc = max(p.scale, 1e-9)

    def res(x):
        R = rotvec_to_matrix(x[:3])
        s = np.exp(x[6])
        out = []
        for r, k in locked:
            Rr, C = poses[r]
            if k < 3:
                out.append(((s * R @ C + x[3:6])[k] - CH0[r, k]) / sc)
            else:
                e = matrix_to_euler(R @ Rr, order[r], near=CH0[r, 3:6])
                out.append(np.radians(e[k - 3] - CH0[r, k]))
        return np.array(out)

    best = None
    for start in _start_rotations():
        x0 = np.r_[start, np.zeros(3), 0.0]
        try:
            sol = least_squares(res, x0, method="lm" if len(locked) >= 7 else "trf", max_nfev=400)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return None
    return float(np.exp(best.x[6])), rotvec_to_matrix(best.x[:3]), best.x[3:6]


def _start_rotations():
    out = [np.zeros(3)]
    for ax in range(3):
        for ang in (np.pi / 2, np.pi, -np.pi / 2):
            v = np.zeros(3)
            v[ax] = ang
            out.append(v)
    return out


def _row_cam(p, r):
    for i, c in enumerate(p.cams):
        if c.row0 <= r < c.row0 + len(c.frames):
            return i
    raise IndexError(r)


# --------------------------------------------------------------------- terms

LOCK_JOIN_WEIGHT = 3.0     # pull of a free frame next to a locked range (x one track's px)


def _lock_join_terms(b: Build, st: State, k_pos, k_ang):
    """Soft pulls on free frames next to locked frame ranges, so the solved
    path carries on from the locked keys without a pop (curves/frame_locks.py)."""
    from rexjaw.core.curves.frame_locks import join_targets

    p = b.problem
    out = []
    if b.lock_CH is not None and b.lock_CH.any():
        for c in p.cams:
            if c.role != "solve":
                continue
            rows = np.arange(c.row0, c.row0 + len(c.frames))
            for k in range(7):
                lk = b.lock_CH[rows, k]
                if not lk.any():
                    continue
                idx, tv, tw = join_targets(c.frames, st.CH[rows, k], lk)
                if not len(idx):
                    continue
                if k == 6:
                    kk = p.fpx / max(float(np.median(st.CH[rows, 6])), 1e-9)   # px per focal unit
                else:
                    kk = k_pos if k < 3 else k_ang
                out.append(T.ChannelValue(rows[idx], k, tv, LOCK_JOIN_WEIGHT * kk * tw))
    if b.lock_OCH is not None and len(b.lock_OCH) and b.lock_OCH.any():
        for o in p.objs:
            rows = np.arange(o.row0, o.row0 + len(o.shot))
            for k in range(6):
                lk = b.lock_OCH[rows, k]
                if not lk.any():
                    continue
                idx, tv, tw = join_targets(np.round(o.shot).astype(np.int64), st.OCH[rows, k], lk)
                if len(idx):
                    out.append(T.ChannelValue(rows[idx], k, tv, LOCK_JOIN_WEIGHT * (k_pos if k < 3 else k_ang) * tw,
                                              obj=True))
    return out

def _terms(b: Build, st: State, ref, rot, world_only=False):
    p = b.problem
    sc = max(p.scale, 1e-9)
    fpx = p.fpx
    k_pos = fpx / sc
    k_ang = fpx * np.pi / 180
    out = []
    ra, rb = ref
    if ra is not None:
        s = sc
        w = [1.0 / s] * 3 + [np.pi / 180] * 3
        out.append(T.ChannelValue([ra] * 6, range(6), st.CH[ra, :6].copy(), w))
        if rb is not None:
            d0 = float(np.linalg.norm(st.CH[ra, :3] - st.CH[rb, :3]))
            if d0 > 0:
                out.append(T.CentreDistance(ra, rb, d0, 1.0 / s))
    for c in p.cams:
        if c.g_piv >= 0:
            gi = np.arange(c.g_piv, c.g_piv + 3)
            out.append(T.GlobalValue(gi, st.G[gi].copy(), 1.0 / sc))
    if p.inf_on:
        fp = np.nonzero(p.pt_inf & p.fPX)[0]
        if len(fp):
            out.append(T.DirectionLength(fp, sc, k_pos))
    for term in b.point_terms:
        if term[0] == "approx":
            _, i, X, w = term
            if world_only and p.point_obj[i] >= 0:
                continue
            out.append(T.PointPrior([i], [X], w * k_pos))
        else:
            kind, idx, con = term
            if world_only and p.point_obj[idx[0]] >= 0:
                continue
            w = con.weight * 10 * k_pos
            if kind == "distance":
                fn = T.distance_fn(con.value)
            elif kind == "plane":
                ex = con.extra or {}
                fn = T.plane_fn(ex.get("normal"), ex.get("offset", con.value) if "normal" in ex else None)
            else:
                fn = T.line_fn()
            out.append(T.PointFunction(idx, fn, w, 1e-6 * sc))
    for con in b.channel_terms:
        cams = [i for i, c in enumerate(p.cams) if c.role == "solve"
                and (not con.camera_id or c.id == con.camera_id)]
        for i in cams:
            c = p.cams[i]
            rows = np.arange(c.row0, c.row0 + len(c.frames))
            if con.kind == "camera_height":
                out.append(T.ChannelValue(rows, 1, con.value, con.weight * 10 * k_pos))
            elif con.kind == "camera_axis":
                ch = str((con.extra or {}).get("channel", "ty"))
                if ch in OBJ_CH:
                    k = OBJ_CH.index(ch)
                    out.append(T.ChannelValue(rows, k, con.value, con.weight * 10 * (k_pos if k < 3 else k_ang)))
            elif con.kind == "camera_plane":
                ex = con.extra or {}
                out.append(T.CameraPlane(rows, ex.get("normal", (0, 1, 0)), ex.get("offset", con.value),
                                         con.weight * 10 * k_pos))
            elif con.kind == "smooth":
                out.append(T.SecondDifference(rows, range(6), [con.weight * k_pos] * 3 + [con.weight * k_ang] * 3))
    out += _lock_join_terms(b, st, k_pos, k_ang)
    out += _sync_terms(b, k_pos, k_ang)
    if b.opts.solve_focal and getattr(b.opts, "animated_focal", False):
        for i, c in enumerate(p.cams):
            if c.role == "solve" and len(c.frames) >= 3:
                rows = np.arange(c.row0, c.row0 + len(c.frames))
                # pixels per unit of log focal: a relative focal change e moves an
                # image point at radius ~fpx by e * fpx
                w = float(getattr(b.opts, "focal_smoothness", 1.0)) * fpx
                if w > 0:
                    out.append(T.LogDifference(rows, 6, w, order=3))
    if rot:
        wp = np.nonzero(p.fPX & (p.point_obj < 0) & ~p.pt_inf)[0]
        prim = [i for i, c in enumerate(p.cams) if c.pose_mode in ROT_MODES + ("nodal_offset",)]
        if len(wp) and prim:
            w = (1e-2 if p.cams[prim[0]].pose_mode in ROT_MODES else 1e-4) * k_pos
            out.append(radial_prior(p, st, wp, prim[0], w))
    return out


def _sync_terms(b, k_pos, k_ang) -> list:
    """Synchronization: a secondary camera's position and / or rotation follow
    the primary camera's at the same shot time (Attribute Editor > Camera >
    Synchronization: Camera is Secondary, Constraints)."""
    p = b.problem
    prim = [i for i, n in enumerate(b.cam_nodes) if getattr(n, "sync_mode", "") == "primary"]
    if not prim:
        return []
    m, mnode = p.cams[prim[0]], b.cam_nodes[prim[0]]
    out = []
    for i, n in enumerate(b.cam_nodes):
        c = p.cams[i]
        con = getattr(n, "sync_constraints", "none")
        if i == prim[0] or getattr(n, "sync_mode", "") != "secondary" or con == "none" or c.role != "solve" \
                or c.master >= 0 or not len(m.shot):
            continue
        mp = np.minimum(np.searchsorted(m.shot, c.shot), len(m.shot) - 1)
        ok = np.abs(m.shot[mp] - c.shot) < 1e-6
        ra, rb = c.row0 + np.nonzero(ok)[0], m.row0 + mp[ok]
        ks, ws = [], []
        if con in ("position", "position_rotation"):
            ks += [0, 1, 2]
            ws += [100.0 * k_pos] * 3
        if con in ("rotation", "position_rotation"):
            if n.rotation_order == mnode.rotation_order:
                ks += [3, 4, 5]
                ws += [100.0 * k_ang] * 3
            else:
                b.messages.append(f"{n.name}: rotation order differs from {mnode.name}; rotation not synchronized")
        if len(ra) and ks:
            out.append(T.ChannelTie(ra, rb, ks, ws))
    return out


# ------------------------------------------------------------------- objects

def _solve_objects(b: Build, out: Outcome, opts, cancel, prog):
    p, st = b.problem, out.st
    for oi, o in enumerate(p.objs):
        prog(oi / max(1, len(p.objs)), b.obj_groups[oi].name)
        rows = np.arange(o.row0, o.row0 + len(o.shot))
        mine = p.point_obj == oi
        rows_known = bool(b.obj_known[rows].all())
        pts_known = bool(b.pt_known[mine].all())
        if opts.refine:
            need = not (rows_known and pts_known)
        else:
            need = not (rows_known and b.pt_fixed[mine].all())
        if need:
            ok = False
            if pts_known and (b.pt_fixed[mine].all() or opts.refine):
                ok = _init_object_pnp(b, out, oi)
            if not ok:
                ok = _init_object(b, out, oi, cancel)
            if not ok:
                ok = _init_object_in_rest(b, out, oi)
            if not ok:
                out.warnings.append(_object_hint(b, oi, "could not start the object solve"))
                continue
        else:
            out.obj_ok[rows] = True
            out.pt_ok[p.point_obj == oi] = True
    # joint bundle of everything that is known
    reg, tri, ook = out.row_ok, out.pt_ok, out.obj_ok
    act = reg[p.o_prow] & tri[p.o_pt] & np.where(p.o_orow >= 0, ook[np.maximum(p.o_orow, 0)], True)
    p.o_active = act
    p.fCH = b.final_fCH & reg[:, None]
    p.fOCH = b.final_fOCH & ook[:, None]
    p.fPX = ~b.pt_fixed & tri
    p.fG = b.final_fG.copy()
    for oi, o in enumerate(p.objs):
        gauge = b.obj_gauge_fixed.get(oi)
        if gauge is not None:
            p.fOCH[gauge] = False
    rot = any(c.pose_mode in ROT_MODES + ("nodal_offset",) for c in p.cams if c.role == "solve")
    ref = (_first_solve_row(p, b), None)
    terms = _terms(b, out.st, ref, rot)
    for oi, o in enumerate(p.objs):
        terms += _object_scale_prior(b, out, oi)
    p.extra_terms = terms
    out.st = _bundle_outer(b, out.st, opts, cancel, lambda f, t: prog(0.5 + 0.5 * f, t))
    # never hand back a garbage object silently: an object whose points do not
    # fit is reported and left unsolved (its curves and points are not written)
    world_sel = np.nonzero(act & (p.o_orow < 0))[0]
    e_world = float(np.median(_obs_err(p, out.st, world_sel))) if len(world_sel) else 1.0
    for oi, o in enumerate(p.objs):
        sel = np.nonzero(act & (p.o_orow >= o.row0) & (p.o_orow < o.row0 + len(o.shot)))[0]
        if not len(sel):
            continue
        e = float(np.median(_obs_err(p, out.st, sel)))
        if e > max(OBJ_BAD_PX, 10 * e_world):
            rows = np.arange(o.row0, o.row0 + len(o.shot))
            out.obj_ok[rows] = False
            out.pt_ok[p.point_obj == oi] = False
            out.warnings.append(_object_hint(b, oi, f"object solve failed (median error {e:.1f} px), "
                                                    f"not written"))


def _obs_err(p: Problem, st: State, sel):
    r, ok = p.residuals(st, sel)
    e = np.sqrt((r * r).sum(1))
    e[~ok] = 1e6
    return e


def _object_hint(b: Build, oi: int, what: str) -> str:
    p = b.problem
    o = p.objs[oi]
    mine = np.nonzero(p.point_obj == oi)[0]
    m = (p.o_orow >= o.row0) & (p.o_orow < o.row0 + len(o.shot))
    per_row = np.bincount(p.o_orow[m] - o.row0, minlength=max(len(o.shot), 1))
    return (f"{b.obj_groups[oi].name}: {what}. An object group needs at least {OBJ_MIN_POINTS} points "
            f"tracked together (not all on one line) over frames where the object turns or moves relative "
            f"to the camera; it has {len(mine)} points, at most {int(np.max(per_row))} in one frame. "
            f"Add points, or survey / lock its channels")


def _object_has_scale(b: Build, oi: int) -> bool:
    p = b.problem
    n_s = sum(1 for i, pt in enumerate(b.point_nodes) if p.point_obj[i] == oi and pt.survey in ("exact", "approximate"))
    if n_s >= 2:
        return True
    for term in b.point_terms:
        if term[0] == "distance" and p.point_obj[term[1][0]] == oi:
            return True
    return False


def _object_scale_prior(b: Build, out: Outcome, oi: int):
    p, st = b.problem, out.st
    if _object_has_scale(b, oi):
        return []
    idx = np.nonzero((p.point_obj == oi) & out.pt_ok & p.fPX)[0]
    if len(idx) < 2:
        return []
    X = st.PX[idx]
    c = X.mean(0)
    i = idx[np.argmax(np.linalg.norm(X - c, axis=1))]
    j = idx[np.argmax(np.linalg.norm(X - st.PX[i], axis=1))]
    d0 = float(np.linalg.norm(st.PX[i] - st.PX[j]))
    p.border[[i, j]] = True
    return [T.PointFunction([i, j], T.distance_fn(d0), 1e-2 * p.fpx / max(d0, 1e-9), 1e-6 * max(d0, 1e-9))]


def _init_object_pnp(b: Build, out: Outcome, oi: int) -> bool:
    """Object with known rest-space points: resect its pose frame by frame."""
    p, st = b.problem, out.st
    o = p.objs[oi]
    locked_k = [k for k in range(6) if not b.final_fOCH[o.row0:o.row0 + len(o.shot), k].any()]
    P0, P0i = o.P0, invert(o.P0)
    prev = None
    found = False
    for k, s in enumerate(o.shot):
        r = o.row0 + k
        obs = np.nonzero((p.o_orow == r) & out.row_ok[p.o_prow] & b.pt_known[p.o_pt])[0]
        obs = [q for q in obs if p.cams[p.o_cam[q]].master < 0]
        if len(obs) < 6:
            continue
        cams = np.array([p.o_cam[q] for q in obs])
        ci = np.bincount(cams).argmax()
        sel = [q for q in obs if p.o_cam[q] == ci]
        if len(sel) < 6:
            continue
        row = int(p.o_prow[sel[0]])
        R, C = row_pose(p, st, row)
        intr = row_intr(p, st, int(p.o_row[sel[0]]))
        # the camera seen from rest space, starting from the current motion
        T = np.eye(4)
        T[:3, :] = p.object_transforms(st)[r]
        Ti = invert(T)
        guess = (Ti[:3, :3] @ R, Ti[:3, :3] @ C + Ti[:3, 3])
        pose = geo.pnp(st.PX[p.o_pt[sel]], p.o_ideal[sel], intr, guess)
        if pose is None:
            continue
        WR = compose(R, C) @ invert(compose(*pose))
        M = P0i @ invert(o.parent[k]) @ WR @ P0
        ch = channels_from_transform(M, o.order, near=st.OCH[r] if prev is None else prev)
        ch[locked_k] = st.OCH[r][locked_k]
        st.OCH[r] = ch
        prev = ch
        out.obj_ok[r] = True
        found = True
    if found:
        out.pt_ok[p.point_obj == oi] = True
    return found


def _init_object_in_rest(b: Build, out: Outcome, oi: int) -> bool:
    """Fallback start for small objects: assume the current motion (curves,
    or none) and triangulate the points in rest space through the camera and
    the pivot chain. The bundle then solves the motion."""
    p, st = b.problem, out.st
    o = p.objs[oi]
    rows = np.arange(o.row0, o.row0 + len(o.shot))
    T = np.zeros((len(st.OCH), 4, 4))
    T[:, :3, :] = p.object_transforms(st)
    T[:, 3, 3] = 1
    found = False
    for i in np.nonzero(p.point_obj == oi)[0]:
        obs = np.nonzero((p.o_pt == i) & out.row_ok[p.o_prow])[0]
        obs = [k for k in obs if p.cams[p.o_cam[k]].master < 0]
        if b.pt_fixed[i]:
            out.pt_ok[i] = True
            found = True
            continue
        if len(obs) < 2:
            continue
        poses, intrs, uvs = [], [], []
        for k in obs:
            R, C = row_pose(p, st, int(p.o_prow[k]))
            Ti = invert(T[p.o_orow[k]])
            poses.append((Ti[:3, :3] @ R, Ti[:3, :3] @ C + Ti[:3, 3]))
            intrs.append(row_intr(p, st, int(p.o_row[k])))
            uvs.append(p.o_ideal[k])
        X = geo.triangulate(poses, intrs, uvs)
        if X is None:
            continue
        st.PX[i] = geo.refine_point(X, poses, intrs, uvs, 5)
        out.pt_ok[i] = True
        found = True
    if found:
        out.obj_ok[rows] = True
        if not _object_has_scale(b, oi) and len(o.shot):
            b.obj_gauge_fixed.setdefault(oi, o.row0)
    return found


def _init_object(b: Build, out: Outcome, oi: int, cancel) -> bool:
    p, st = b.problem, out.st
    o = p.objs[oi]
    g = b.obj_groups[oi]
    obs = np.nonzero((p.o_orow >= o.row0) & (p.o_orow < o.row0 + len(o.shot))
                     & out.row_ok[p.o_prow])[0]
    obs = obs[[p.cams[p.o_cam[k]].master < 0 for k in obs]] if len(obs) else obs
    if len(obs) < 12:
        return False
    cams, counts = np.unique(p.o_cam[obs], return_counts=True)
    ci = int(cams[np.argmax(counts)])
    c = p.cams[ci]
    sub = obs[p.o_cam[obs] == ci]
    pts = np.unique(p.o_pt[sub])
    # scratch problem: this camera's rows, the object's points as static points
    rows = np.unique(p.o_row[sub])
    q = Problem()
    q.cams = [replace(c, row0=0, frames=c.frames[rows - c.row0], shot=c.shot[rows - c.row0],
                      pose_mode="free", master=-1, g_rs=-1, rs=0.0, g_piv=-1, g_off=-1)]
    q.lenses = p.lenses
    q.gnames, q.gcams = list(p.gnames), [set() for _ in p.gnames]
    rmap = {int(r): k for k, r in enumerate(rows)}
    pmap = {int(i): k for k, i in enumerate(pts)}
    q.o_cam = np.zeros(len(sub), np.int64)
    q.o_row = np.array([rmap[int(r)] for r in p.o_row[sub]], np.int64)
    q.o_prow = q.o_row.copy()
    q.o_orow = np.full(len(sub), -1, np.int64)
    q.o_pt = np.array([pmap[int(i)] for i in p.o_pt[sub]], np.int64)
    q.o_raw, q.o_ideal = p.o_raw[sub], p.o_ideal[sub]
    q.o_w, q.o_rowfac = p.o_w[sub], p.o_rowfac[sub]
    q.o_dist = np.zeros(len(sub), bool)
    q.o_active = np.ones(len(sub), bool)
    q.point_obj = np.full(len(pts), -1, np.int64)
    q.point_ids = [p.point_ids[i] for i in pts]
    fixed = b.pt_fixed[pts]
    q.fPX = np.ones(len(pts), bool)
    q.fCH = np.zeros((len(rows), 7), bool)
    q.fCH[:, :6] = True
    q.fOCH = np.zeros((0, 6), bool)
    q.fG = np.zeros(len(p.gnames), bool)
    q.border = np.zeros(len(pts), bool)
    q.VEL = np.zeros((len(rows), 6))
    q.fpx = p.fpx
    q.robust, q.robust_px = p.robust, p.robust_px
    qs = State(st.CH[rows].copy(), np.zeros((0, 6)), np.zeros((len(pts), 3)), st.G.copy())
    # small objects (6-11 points): accept a start pair that sees all of them
    gr = init_free(q, qs, 0, np.arange(len(sub)), q.fCH, cancel=cancel, depth_target=p.scale,
                   min_common=int(np.clip(len(pts), OBJ_MIN_POINTS, 12)))
    if gr is None or gr.reg.sum() < 2:
        return False
    qs = gr.st
    # camera-in-object poses -> world-from-object per shot frame
    WC, OC = {}, {}
    for k, r in enumerate(rows):
        if not gr.reg[k]:
            continue
        s = int(round(q.cams[0].shot[k]))
        R, C = row_pose(p, st, int(r))
        WC[s] = compose(R, C)
        Rq, Cq = row_pose(q, qs, k)
        OC[s] = (Rq, Cq)
    shots = sorted(WC)
    Xo = qs.PX[gr.tri]
    pts_ok = pts[gr.tri]
    locked_k = [k for k, ch in enumerate(OBJ_CH) if not b.final_fOCH[o.row0:o.row0 + len(o.shot), k].any()]
    srow = {int(s): o.row0 + k for k, s in enumerate(o.shot)}
    held = {s: st.OCH[srow[s]].copy() for s in shots}
    s0 = shots[0]
    P0, P0i = o.P0, invert(o.P0)

    def solution(kk):
        Ns = {}
        for s in shots:
            Rq, Cq = OC[s]
            WO = WC[s] @ invert(compose(Rq, kk * Cq))
            Ns[s] = P0i @ invert(o.parent[srow[s] - o.row0]) @ WO
        M0 = transform_from_channels(held[s0], o.order)
        Gm = invert(M0) @ Ns[s0]
        ch, prev = {}, held[s0]
        for s in shots:
            M = Ns[s] @ invert(Gm)
            prev = channels_from_transform(M, o.order, near=prev)
            ch[s] = prev
        return Ns, Gm, ch

    def lock_cost(kk):
        _, _, ch = solution(kk)
        e = 0.0
        for s in shots:
            for k in locked_k:
                d = ch[s][k] - held[s][k]
                e += (d / p.scale) ** 2 if k < 3 else np.radians(d) ** 2
        return e

    # scale: survey, distance constraint, locked channels, else typical depth
    survey = [(k, b.point_nodes[i].survey_pos) for k, i in enumerate(pts_ok)
              if b.point_nodes[i].survey in ("exact", "approximate")]
    kk = None
    if len(survey) >= 3:
        s_, R_, t_ = geo.umeyama(Xo[[k for k, _ in survey]], np.array([x for _, x in survey]))
        kk = s_
    else:
        for term in b.point_terms:
            if term[0] == "distance" and p.point_obj[term[1][0]] == oi:
                i, j = term[1]
                if i in pts_ok and j in pts_ok:
                    a, c2 = list(pts_ok).index(i), list(pts_ok).index(j)
                    kk = term[2].value / max(np.linalg.norm(Xo[a] - Xo[c2]), 1e-12)
                break
    if kk is None and locked_k:
        grid = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 61))
        costs = [lock_cost(k) for k in grid]
        k0 = int(np.argmin(costs))
        lo, hi = np.log(grid[max(k0 - 1, 0)]), np.log(grid[min(k0 + 1, len(grid) - 1)])
        for _ in range(40):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if lock_cost(np.exp(m1)) < lock_cost(np.exp(m2)):
                hi = m2
            else:
                lo = m1
        kk = float(np.exp((lo + hi) / 2))
    if kk is None:
        depth = np.median([np.linalg.norm(Xo - OC[s][1], axis=1).mean() for s in shots])
        kk = p.scale / max(depth, 1e-12) if depth > 0 else 1.0
    Ns, Gm, ch = solution(kk)
    for s in shots:
        v = ch[s].copy()
        v[locked_k] = held[s][locked_k]
        st.OCH[srow[s]] = v
        out.obj_ok[srow[s]] = True
    Xr = (P0 @ Gm @ np.c_[kk * Xo, np.ones(len(Xo))].T).T[:, :3]
    for k, i in enumerate(pts_ok):
        if not b.pt_fixed[i]:
            st.PX[i] = Xr[k]
        out.pt_ok[i] = True
    for i in pts[fixed]:
        out.pt_ok[i] = True
    if len(survey) < 3:
        b.obj_gauge_fixed[oi] = srow[s0]
    return True


# ------------------------------------------------------- passive and mocap

def _views(p: Problem, st: State, out: Outcome):
    """Per camera: row lookup frame -> (R, C, intr) for registered rows."""
    res = {}
    for ci, c in enumerate(p.cams):
        d = {}
        for k, f in enumerate(c.frames):
            r = c.row0 + k
            if not out.row_ok[r]:
                continue
            if c.master >= 0:
                d[int(f)] = _partner_pose(p, st, ci, r)
            else:
                R, C = row_pose(p, st, r)
                d[int(f)] = (R, C, row_intr(p, st, r))
        res[c.id] = d
    return res


def _partner_pose(p, st, ci, r):
    c = p.cams[ci]
    m = p.cams[c.master]
    s = c.shot[r - c.row0]
    k = int(np.nonzero(np.abs(m.shot - s) < 1e-6)[0][0])
    R, C = row_pose(p, st, m.row0 + k)
    io = st.G[m.g_io] if m.g_io >= 0 else m.io
    conv = st.G[m.g_conv] if m.g_conv >= 0 else m.conv
    from rexjaw.core.solve.transforms import axis_matrix
    C = C + R[:, 0] * io + R[:, 1] * c.vshift - R[:, 2] * c.dshift
    return R @ axis_matrix(1, np.radians(conv)), C, row_intr(p, st, r)


def _ideal(b: Build, ci, frames, xy):
    from rexjaw.core import lens as lensmod
    p = b.problem
    c = p.cams[ci]
    L = p.lenses[c.lens]
    if L.identity:
        return xy
    return lensmod.undistort(b.cam_nodes[ci], L.node, float(frames[0]), xy, c.W, c.H)


def _passive_and_mocap(project, b: Build, out: Outcome):
    p, st = b.problem, out.st
    views = _views(p, st, out)
    cidx = {c.id: i for i, c in enumerate(p.cams)}
    for pt, g in b.passive:
        if g.kind != "camera":
            out.passive.append((pt, g, None, {}))
            continue
        if pt.survey == "exact":
            out.passive.append((pt, g, np.asarray(pt.survey_pos, np.float64), {}))
            continue
        poses, intrs, uvs = [], [], []
        for cid, tr in pt.tracks.items():
            if cid not in views:
                continue
            for f, xy, v in zip(tr.frames, tr.xy, tr.valid):
                if v and int(f) in views[cid]:
                    R, C, intr = views[cid][int(f)]
                    poses.append((R, C))
                    intrs.append(intr)
                    uvs.append(_ideal(b, cidx[cid], [f], xy[None])[0])
        X = None
        if len(poses) >= 2:
            X = geo.triangulate(poses, intrs, uvs)
            if X is not None:
                X = geo.refine_point(X, poses, intrs, uvs, 6)
        out.passive.append((pt, g, X, {}))
    for g in b.mocap:
        for pt in g.points:
            by_shot: dict[int, list] = {}
            for cid, tr in pt.tracks.items():
                if cid not in views:
                    continue
                cam = b.cam_nodes[cidx[cid]]
                for f, xy, v in zip(tr.frames, tr.xy, tr.valid):
                    if not v or int(f) not in views[cid]:
                        continue
                    s = float(f) * float(getattr(cam, "sync_rate", 1.0)) + cam.frame_offset
                    if abs(s - round(s)) > 1e-6:
                        continue
                    R, C, intr = views[cid][int(f)]
                    by_shot.setdefault(int(round(s)), []).append(
                        ((R, C), intr, _ideal(b, cidx[cid], [f], xy[None])[0], cid))
            frames, Xs, cents = [], [], []
            for s in sorted(by_shot):
                v = by_shot[s]
                if len(v) < 2:
                    continue
                poses, intrs, uvs, cids = zip(*v)
                X = geo.triangulate(list(poses), list(intrs), list(uvs))
                if X is None:
                    continue
                X = geo.refine_point(X, list(poses), list(intrs), list(uvs), 6)
                frames.append(s)
                Xs.append(X)
                cents.append({c: p[1] for c, p in zip(cids, poses)})
            Xs = np.array(Xs).reshape(-1, 3)
            n = float(getattr(pt, "mocap_zfilter", 0.0))
            if n > 0.0 and len(Xs) > 2:
                # depth is measured from one camera (the one that sees the point on most
                # frames); frames that camera does not see keep their triangulated position
                count: dict = {}
                for c in cents:
                    for k in c:
                        count[k] = count.get(k, 0) + 1
                ref = max(count, key=count.get)
                have = np.array([ref in c for c in cents])
                if have.sum() > 2:
                    C = np.array([c[ref] for c, h in zip(cents, have) if h]).reshape(-1, 3)
                    Xs[have] = _zfilter(Xs[have], C, n)
            out.mocap.append((pt, g, np.array(frames, np.int64), Xs))


def _zfilter(Xs: np.ndarray, cents: np.ndarray, n: float) -> np.ndarray:
    """Point: Mocap Z-Depth Filter - smooth the distance from the camera with a
    centred Gaussian (sigma = n / 2 frames), keeping each frame's viewing
    direction; depth is where triangulated mocap points jitter most. The
    filter is centred and the ends are padded by odd reflection, so a steady
    move towards or away from the camera is kept as it is (no lag)."""
    d = Xs - cents
    depth = np.linalg.norm(d, axis=1)
    u = d / np.maximum(depth, 1e-12)[:, None]
    sigma = max(1e-3, float(n) / 2.0)
    r = int(min(len(depth) - 1, max(1, round(3 * sigma))))
    if r < 1:
        return Xs
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    w /= w.sum()
    pad = np.pad(depth, r, mode="reflect", reflect_type="odd")
    smooth = np.convolve(pad, w, mode="valid")
    return cents + u * smooth[:, None]


_ = (euler_to_matrix, CamSpec)
