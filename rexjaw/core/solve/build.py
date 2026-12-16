"""Turn a Project and SolveOptions into a Problem (read only: the project is
never modified)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rexjaw.core.curves import frame_locks as FL
from rexjaw.core.track import weights as W_

from rexjaw.core import lens as lensmod
from rexjaw.core.solve.problem import CamSpec, LensSpec, ObjSpec, Problem, State, table_values
from rexjaw.core.solve.transforms import group_to_world, pivot_frame

CAM_CH = ("tx", "ty", "tz", "rx", "ry", "rz", "focal")
OBJ_CH = ("tx", "ty", "tz", "rx", "ry", "rz")
DEFAULT_PLATE = (1920, 1080)


def plate_size(project, cam, options=None) -> tuple[tuple[int, int], bool]:
    """(width, height) of a camera's plate in pixels and whether it is known.

    Looked up in order: ``options.plate_sizes[camera_id]``,
    ``project.extra["plate_size"][camera_id]``, camera attributes
    ``width``/``height`` if a later schema adds them, the footage's first
    frame on disk; otherwise 1920x1080."""
    ps = getattr(options, "plate_sizes", None) or {}
    if cam.id in ps:
        w, h = ps[cam.id]
        return (int(w), int(h)), True
    ex = (project.extra or {}).get("plate_size", {})
    if cam.id in ex:
        w, h = ex[cam.id]
        return (int(w), int(h)), True
    w, h = getattr(cam, "width", 0), getattr(cam, "height", 0)
    if w and h:
        return (int(w), int(h)), True
    if cam.footage:
        try:
            from rexjaw.core import image_io
            from rexjaw.core.footage import detect

            seq = detect(cam.footage)
            info = image_io.probe(seq.path(seq.first))
            if getattr(cam, "exr_import", "") == "data_window":     # the data window is the image
                return (int(info.data_window[2]), int(info.data_window[3])), True
            return (int(info.width), int(info.height)), True
        except Exception:
            pass
    return DEFAULT_PLATE, False


def shot_time(cam, frame):
    return np.asarray(frame, np.float64) * float(getattr(cam, "sync_rate", 1.0)) + cam.frame_offset


def camera_has_pose(cam) -> bool:
    return all(len(cam.curves.get(c, ())) for c in OBJ_CH)


def _lens_of(project, cam):
    return project.try_find(cam.lens_id) if cam.lens_id else None


def camera_focal(cam, lens, frames):
    c = cam.curves.get("focal")
    if c is not None and len(c):
        return np.atleast_1d(c.evaluate(np.asarray(frames, np.float64)))
    if lens is None:
        return np.full(len(frames), 35.0)
    return np.atleast_1d(np.asarray([lens.value("focal_mm", f) for f in frames], np.float64))


@dataclass
class Build:
    problem: Problem
    state: State
    opts: object
    cam_nodes: list = field(default_factory=list)
    lens_nodes: list = field(default_factory=list)
    obj_groups: list = field(default_factory=list)
    point_nodes: list = field(default_factory=list)
    point_groups: list = field(default_factory=list)
    has_value: np.ndarray = None        # CH rows that hold current values
    held_row: np.ndarray = None         # CH rows held fixed (not solved)
    pt_known: np.ndarray = None         # PX rows with a usable current position
    pt_fixed: np.ndarray = None         # PX rows never solved (exact survey, held)
    obj_known: np.ndarray = None
    final_fCH: np.ndarray = None
    final_fOCH: np.ndarray = None
    final_fG: np.ndarray = None
    lock_CH: np.ndarray = None          # CH cells on locked frame ranges (kept, curves/frame_locks.py)
    lock_OCH: np.ndarray = None         # OCH cells on locked frame ranges
    OCH0: np.ndarray = None             # object channels as the project holds them
    passive: list = field(default_factory=list)     # (point, group) triangulated after
    infinite: list = field(default_factory=list)    # (point, group) infinitely distant: direction only
    mocap: list = field(default_factory=list)
    unknown_size: list = field(default_factory=list)
    messages: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    point_terms: list = field(default_factory=list)
    channel_terms: list = field(default_factory=list)
    gauge_fixed: bool = False
    obj_gauge_fixed: dict = field(default_factory=dict)
    approx_pts: list = field(default_factory=list)
    project: object = None              # the project built from (attributes the calc reads later)


def _extra_weights(cam, pt, cid, frames, xy, W, H) -> np.ndarray:
    """Per-observation factor from the Attribute Editor: the camera's Weight
    and the point's Valid (inside the image only). The point's own weighting
    (static, quality, blending) is in W_.frame_weights."""
    n = len(frames)
    w = np.full(n, float(getattr(cam, "weight", 1.0)))
    if not n:
        return w
    xy = np.asarray(xy, float).reshape(-1, 2)
    mode = getattr(pt, "valid_mode", "inside_frame")
    if mode == "always":
        return w
    x0, x1, y0, y1 = 0.0, float(W), 0.0, float(H)
    if mode == "inside_fov":          # 3DE: inside the camera's dotted FOV rectangle
        from rexjaw.core.track.data import track_extra

        r = track_extra(_PROJECT[0]).get("fov", {}).get(getattr(cam, "id", "")) if _PROJECT else None
        if r:
            x0, x1, y0, y1 = r[0] * W, r[1] * W, r[2] * H, r[3] * H
    w[(xy[:, 0] < x0) | (xy[:, 0] > x1) | (xy[:, 1] < y0) | (xy[:, 1] > y1)] = 0.0
    return w


_PROJECT: list = []   # the project being built (FOV rectangles live in Project.extra)


def _selected(ids, node_id):
    return not ids or node_id in ids


def build_problem(project, opts) -> Build:
    _PROJECT[:] = [project]
    p = Problem()
    p.robust = opts.robust_loss
    p.robust_px = float(getattr(opts, "robust_scale_px", 2.0))
    b = Build(p, None, opts)
    b.project = project
    msgs = b.messages
    sel_cams = list(opts.cameras or [])
    # ------------------------------------------------------------- cameras
    cam_nodes = []
    for cam in project.cameras:
        if not getattr(cam, "enabled", True):         # Attribute Editor: Camera Enabled off
            continue
        if _selected(sel_cams, cam.id):
            cam_nodes.append((cam, "solve"))
        elif camera_has_pose(cam):
            cam_nodes.append((cam, "held"))
    tracked = {}  # camera id -> set of frames with any valid observation
    for pt in project.points():
        if pt.survey == "lineup":          # lineup points stay out of the calc (frames too)
            continue
        for cid, tr in pt.tracks.items():
            if len(tr.frames):
                tracked.setdefault(cid, set()).update(tr.frames[tr.valid].tolist())
    fr = opts.frame_range
    only = set(opts.frames) if getattr(opts, "frames", None) else None
    lens_index: dict[str, int] = {}
    CH_rows, f_rows, held_rows, hv_rows = [], [], [], []
    row0 = 0
    for cam, role in cam_nodes:
        frames = np.array(sorted(tracked.get(cam.id, ())), np.int64)
        if cam.kind == "reference" and len(frames) > 1:
            frames = frames[:1]
        if cam.kind != "reference":
            frames = frames[(frames >= cam.first_frame) & (frames <= cam.last_frame)]
            if getattr(cam, "calc_range_on", False) and tuple(cam.calc_range) != (0.0, 0.0):
                lo, hi = sorted(int(round(v)) for v in cam.calc_range)      # Frame Range Calculation
                frames = frames[(frames >= lo) & (frames <= hi)]
        st = shot_time(cam, frames)
        if fr is not None and cam.kind != "reference":
            keep = (st >= fr[0]) & (st <= fr[1])
            frames, st = frames[keep], st[keep]
        if len(frames) == 0:
            if role == "solve":
                msgs.append(f"{cam.name}: no tracked frames to solve")
            continue
        lens = _lens_of(project, cam)
        lkey = lens.id if lens is not None else f"__none_{cam.id}"
        if lkey not in lens_index:
            model = lensmod.get_model(lens.model if lens is not None else "none")
            params = dict(lensmod.lens_params(lens, frames[0])) if lens is not None else {}
            for ps_ in getattr(model, "params", ()):
                params.setdefault(ps_.name, ps_.default)
            p.lenses.append(LensSpec(lkey, lens, model, params,
                                     center=tuple(lens.center_offset) if lens is not None else (0.0, 0.0),
                                     identity=(model.name == "none")))
            b.lens_nodes.append(lens)
            lens_index[lkey] = len(p.lenses) - 1
        (W, H), known = plate_size(project, cam, opts)
        if not known:
            b.unknown_size.append(cam.name)
        has = camera_has_pose(cam)
        ch = np.zeros((len(frames), 7))
        for k, c in enumerate(OBJ_CH):
            cv = cam.curves.get(c)
            if cv is not None and len(cv):
                ch[:, k] = cv.evaluate(frames.astype(np.float64))
        ch[:, 6] = camera_focal(cam, lens, frames)
        held = np.full(len(frames), role == "held")
        if only is not None and role == "solve":
            held |= ~np.isin(np.round(st).astype(np.int64), list(only))
            if not has:
                keep = ~held
                frames, st, ch, held = frames[keep], st[keep], ch[keep], held[keep]
        mode = opts.mode if (role == "solve" and cam.kind == "sequence") else "free"
        pc = getattr(cam, "pos_constraint", "none")       # Positional Camera Constraint
        if role == "solve" and cam.kind == "sequence" and pc in ("fixed", "nodal") and mode == "free":
            mode = {"fixed": "fixed_position", "nodal": "nodal"}[pc]
        spec = CamSpec(cam.id, cam.name, W, H, float(cam.filmback[0]), float(cam.pixel_aspect),
                       cam.rotation_order, lens_index[lkey], row0, frames, st, pose_mode=mode,
                       role=role, kind=cam.kind,
                       rs=float(cam.rs_readout) if cam.rolling_shutter else 0.0,
                       io=float(getattr(cam, "interocular", 0.0)),
                       conv=float(getattr(cam, "convergence", 0.0)),
                       vshift=float(getattr(cam, "vertical_shift", 0.0)),
                       dshift=float(getattr(cam, "depth_shift", 0.0)))
        if lens is not None and (lens.dynamic or _distortion_varies(lens, cam)):
            spec.focus = np.array([lensmod.focus_at(cam, lens, float(f)) for f in frames], np.float64)
            if _distortion_varies(lens, cam) or (lens.dynamic and getattr(opts, "animated_focal", False)
                                                 and getattr(lens, "dynamic_mode", "") in ("focal", "focal_focus")):
                p.lenses[lens_index[lkey]].per_frame = True
        p.cams.append(spec)
        b.cam_nodes.append(cam)
        CH_rows.append(ch)
        held_rows.append(held)
        hv_rows.append(np.full(len(frames), has))
        row0 += len(frames)
    if not p.cams:
        raise ValueError("nothing to solve: no camera has tracked frames")
    CH = np.vstack(CH_rows)
    b.held_row = np.concatenate(held_rows)
    b.has_value = np.concatenate(hv_rows)
    ncam = len(p.cams)
    cam_idx = {c.id: i for i, c in enumerate(p.cams)}
    # ------------------------------------------------------------- stereo rig
    rig = bool(getattr(opts, "stereo_rig", True))
    for i, cam in enumerate(b.cam_nodes):
        pid = cam.stereo_partner_id
        if not rig or not pid or pid not in cam_idx:
            continue
        j = cam_idx[pid]
        partner = b.cam_nodes[j]
        if p.cams[i].master >= 0 or p.cams[j].master >= 0:
            continue
        # the camera listed first in the project is the rig master
        if partner.stereo_partner_id == cam.id and j < i:
            continue
        if getattr(cam, "stereo_policy", "converged") == "free":     # Rotation Policy: each eye solved on its own
            continue
        if getattr(cam, "stereo_policy", "converged") == "parallel":  # parallel eyes: no convergence
            p.cams[i].conv = 0.0
        p.cams[j].master = i
        p.cams[j].vshift = float(getattr(partner, "vertical_shift", 0.0)) or p.cams[i].vshift
        p.cams[j].dshift = float(getattr(partner, "depth_shift", 0.0)) or p.cams[i].dshift
        p.cams[j].pose_mode = "free"
    # ---------------------------------------------------------------- globals
    fCH = np.zeros(CH.shape, bool)
    lock_CH = np.zeros(CH.shape, bool)
    G, fG = [], []

    def add_g(name, value, free, cams):
        p.add_global(name, cams)
        G.append(float(value))
        fG.append(bool(free))
        return len(G) - 1

    solving_cam = [c.role == "solve" for c in p.cams]
    for li, L in enumerate(p.lenses):
        node = L.node
        cams_l = [i for i, c in enumerate(p.cams) if c.lens == li]
        any_solve = any(solving_cam[i] for i in cams_l)
        locked = node.locked if node is not None else set()
        if (opts.solve_focal and not getattr(opts, "animated_focal", False) and any_solve
                and node is not None and "focal_mm" not in locked
                and not any("focal" in b.cam_nodes[i].locked for i in cams_l)):
            L.g_focal = add_g(f"focal:{node.name}", float(np.median(CH[np.concatenate(
                [np.arange(p.cams[i].row0, p.cams[i].row0 + len(p.cams[i].frames)) for i in cams_l]), 6])),
                True, cams_l)
        if opts.solve_lens_center and any_solve and node is not None and "center_offset" not in locked:
            L.g_center = add_g(f"center_x:{node.name}", L.center[0], True, cams_l)
            add_g(f"center_y:{node.name}", L.center[1], True, cams_l)
        for name in opts.solve_distortion or []:
            if node is None or not any_solve or L.identity:
                continue
            if name not in L.params:
                msgs.append(f"{node.name}: lens model has no parameter {name!r}")
                continue
            if f"dist:{name}" in locked or name in locked:
                continue
            if f"dist:{name}" in node.curves and len(node.curves[f"dist:{name}"]):
                msgs.append(f"{node.name}: {name} is animated; held at its curve")
                continue
            table = node.dynamic.get(name) if getattr(node, "dynamic_mode", "focal_focus") != "off" else None
            if table:
                # Dynamic Lens Distortion: solve the table's values (one per focal /
                # focus stop) instead of one static value
                vals = table_values(table)
                gi = [add_g(f"dist:{name}@{k}:{node.name}", v, True, cams_l) for k, v in enumerate(vals)]
                L.dyn[name] = (dict(table), np.array(gi, np.int64))
                L.per_frame = True
                msgs.append(f"{node.name}: {name} solved as a dynamic table by {table.get('by')} "
                            f"({len(vals)} values)")
                continue
            L.g_dist[name] = add_g(f"dist:{name}:{node.name}", L.params[name], True, cams_l)
    for i, c in enumerate(p.cams):
        cam = b.cam_nodes[i]
        r = slice(c.row0, c.row0 + len(c.frames))
        solve_rows = ~b.held_row[r]
        if c.role != "solve":
            continue
        if (opts.solve_rolling_shutter or getattr(cam, "rs_adjust", False)) and cam.rolling_shutter \
                and "rs_readout" not in cam.locked and c.kind == "sequence":
            c.g_rs = add_g(f"rs:{cam.name}", c.rs, True, [i])
        elif opts.solve_rolling_shutter and not cam.rolling_shutter:
            msgs.append(f"{cam.name}: rolling shutter is off on this camera; readout not solved")
        free = np.array([ch not in cam.locked for ch in CAM_CH])
        ax = {"x": 0, "y": 1, "z": 2}.get(getattr(cam, "constraint_axis", "y"), 1)
        if getattr(cam, "force_path_y", False):         # Force Camera Path to Y: height held
            free[1] = False
        pc = getattr(cam, "pos_constraint", "none")
        if pc == "plane":                               # on the plane across the axis
            free[ax] = False
        elif pc == "line":                              # on the line along the axis
            free[[k for k in range(3) if k != ax]] = False
        if c.master >= 0:
            free[:6] = False
        if c.pose_mode in ("nodal", "nodal_offset", "fixed_position"):
            free[:3] = False
        free[6] = bool(opts.solve_focal and getattr(opts, "animated_focal", False) and "focal" not in cam.locked)
        fCH[r] = free[None, :] & solve_rows[:, None]
        for k, ch in enumerate(CAM_CH):
            cv = cam.curves.get(ch)
            if ch == "focal" or (cv is not None and len(cv)):
                lk = FL.mask(cam, ch, c.frames)
                if lk.any():
                    lock_CH[r, k] = lk
                    fCH[r, k] &= ~lk
        if c.pose_mode in ("nodal", "nodal_offset"):
            piv = CH[r, :3].mean(0)
            c.piv = tuple(piv)
            c.g_piv = add_g(f"piv_x:{cam.name}", piv[0], "tx" not in cam.locked, [i])
            add_g(f"piv_y:{cam.name}", piv[1], "ty" not in cam.locked, [i])
            add_g(f"piv_z:{cam.name}", piv[2], "tz" not in cam.locked, [i])
            if c.pose_mode == "nodal_offset":
                prev = ((project.extra or {}).get("solve", {}).get("nodal", {}).get(cam.id, {})
                        .get("offset", [0.0, 0.0, 0.0]))
                c.g_off = add_g(f"off_x:{cam.name}", prev[0], True, [i])
                add_g(f"off_y:{cam.name}", prev[1], True, [i])
                add_g(f"off_z:{cam.name}", prev[2], True, [i])
    for i, c in enumerate(p.cams):
        if c.master >= 0 and p.cams[c.master].role == "solve" and getattr(opts, "solve_stereo", False):
            m = p.cams[c.master]
            mnode = b.cam_nodes[c.master]
            pair = [i, c.master]
            if "interocular" not in mnode.locked:
                m.g_io = add_g(f"io:{mnode.name}", m.io, True, pair)
            if "convergence" not in mnode.locked and getattr(mnode, "stereo_policy", "converged") != "parallel":
                m.g_conv = add_g(f"conv:{mnode.name}", m.conv, True, pair)
    # --------------------------------------------------------------- groups
    sel_groups = list(opts.groups or [])
    pts, pt_obj, pt_known, pt_fixed, pt_far, PX = [], [], [], [], [], []
    approx = []
    objs = []
    OCH_rows, fOCH_rows, ok_rows, lOCH_rows = [], [], [], []
    orow0 = 0
    group_obj = {}
    for g in project.groups:
        if not getattr(g, "enabled", True):             # Point Group Enabled off
            continue
        selected = _selected(sel_groups, g.id)
        if g.kind == "mocap":
            if selected:
                b.mocap.append(g)
            continue
        oi = -1
        if g.kind == "object":
            if not selected:
                continue
            shots = set()
            for pt in g.points:
                if W_.excluded(pt) or pt.survey == "lineup":
                    continue
                for cid, tr in pt.tracks.items():
                    if cid not in cam_idx:
                        continue
                    c = p.cams[cam_idx[cid]]
                    fv = tr.frames[tr.valid]
                    fv = fv[np.isin(fv, c.frames)]
                    s = shot_time(b.cam_nodes[cam_idx[cid]], fv)
                    s = s[np.abs(s - np.round(s)) < 1e-6]
                    shots.update(np.round(s).astype(np.int64).tolist())
            if not shots:
                msgs.append(f"{g.name}: no tracked frames")
                continue
            shot = np.array(sorted(shots), np.int64)
            try:
                parent = np.stack([_parent_world(project, g, s) for s in shot])
            except ValueError as exc:
                msgs.append(f"{g.name}: {exc}")
                continue
            och = np.zeros((len(shot), 6))
            known = np.zeros(len(shot), bool)
            for k, cname in enumerate(OBJ_CH):
                cv = g.curves.get(cname)
                if cv is not None and len(cv):
                    och[:, k] = cv.evaluate(shot.astype(np.float64))
            known[:] = all(len(g.curves.get(c, ())) for c in OBJ_CH if c in g.solve_channels.split()) \
                or not g.solve_channels.split()
            wanted = set(g.solve_channels.split()) - set(g.locked)
            free = np.array([c in wanted for c in OBJ_CH])
            objs.append(ObjSpec(g.id, g.rotation_order, orow0, shot, pivot_frame(g), parent))
            OCH_rows.append(och)
            frow = np.repeat(free[None], len(shot), 0)
            lrow = np.zeros_like(frow)
            for k, cname in enumerate(OBJ_CH):
                cv = g.curves.get(cname)
                if cv is not None and len(cv):
                    lrow[:, k] = FL.mask(g, cname, shot)
            fOCH_rows.append(frow & ~lrow)
            lOCH_rows.append(lrow)
            ok_rows.append(known)
            oi = len(objs) - 1
            group_obj[g.id] = oi
            b.obj_groups.append(g)
            orow0 += len(shot)
        for pt in g.points:
            if pt.survey == "lineup":
                # 3DE's "Lineup Only Surveyed": used by the lineup tools only, never
                # by the calc (not solved, not passive; its solved position is kept)
                continue
            if not pt.passive and W_.excluded(pt):
                continue
            far = bool(getattr(pt, "infinite", False)) and not pt.passive
            if far and g.kind != "camera":              # 3DE: only in camera point groups
                b.infinite.append((pt, g))              # placed by direction after the calc
                continue
            if pt.passive:
                b.passive.append((pt, g))
                continue
            if not any(cid in cam_idx for cid in pt.tracks):
                if selected:
                    b.passive.append((pt, g))
                continue
            exact = pt.survey == "exact" and not far    # a direction has no survey position
            held = (not selected) or (not getattr(opts, "solve_points", True))
            if held and not (pt.solved or exact):
                continue
            if exact:
                X0, known = pt.survey_pos, True
            elif pt.solved and (opts.refine or held):
                X0, known = pt.pos, True
            elif pt.survey == "approximate" and not far:
                X0, known = pt.survey_pos, True
            else:
                X0, known = (0.0, 0.0, 0.0), False
            pts.append(pt)
            b.point_groups.append(g)
            pt_obj.append(oi)
            PX.append(X0)
            pt_known.append(known)
            pt_fixed.append(exact or held)
            pt_far.append(far)
            if pt.survey == "approximate" and not held and not far:
                # Approx. Survey Radius: the further the point may be off, the weaker the pull
                rad = float(getattr(pt, "survey_radius", 0.0))
                approx.append((len(pts) - 1, pt.survey_pos, pt.survey_weight / (1.0 + rad)))
    b.point_nodes = pts
    p.point_ids = [pt.id for pt in pts]
    p.point_tri = [getattr(pt, "triangulation", "default") for pt in pts]   # Triangulation Behaviour
    p.point_obj = np.array(pt_obj, np.int64)
    p.pt_inf = np.array(pt_far, bool)
    p.objs = objs
    PX = np.array(PX, np.float64).reshape(-1, 3)
    b.pt_known = np.array(pt_known, bool)
    b.pt_fixed = np.array(pt_fixed, bool)
    OCH = np.vstack(OCH_rows) if OCH_rows else np.zeros((0, 6))
    fOCH = np.vstack(fOCH_rows) if fOCH_rows else np.zeros((0, 6), bool)
    b.obj_known = np.concatenate(ok_rows) if ok_rows else np.zeros(0, bool)
    b.approx_pts = approx
    # ---------------------------------------------------------- observations
    o_cam, o_row, o_prow, o_orow, o_pt, o_raw, o_w = [], [], [], [], [], [], []
    # Point Group: Affect Calculation of Synced Cameras off - its points do not
    # steer secondary (synchronized) cameras
    no_sync = {pt.id for g in project.groups if not getattr(g, "affect_synced", True) for pt in g.points}
    synced = {i for i, n in enumerate(b.cam_nodes) if getattr(n, "sync_mode", "") == "secondary"}
    for ii, pt in enumerate(pts):
        oi = pt_obj[ii]
        for cid, tr in pt.tracks.items():
            ci = cam_idx.get(cid)
            if ci is None:
                continue
            if ci in synced and pt.id in no_sync:
                continue
            c = p.cams[ci]
            m = tr.valid.copy()
            fv = tr.frames[m]
            xy = tr.xy[m]
            if getattr(b.cam_nodes[ci], "mirror_points", False):     # mirrored plate (beam splitter)
                xy = xy.copy()
                xy[:, 0] = c.W - xy[:, 0]
            pos = np.searchsorted(c.frames, fv)
            pos = np.minimum(pos, len(c.frames) - 1)
            hit = c.frames[pos] == fv
            fv, xy, pos = fv[hit], xy[hit], pos[hit]
            rows = c.row0 + pos
            if c.master >= 0:
                mc = p.cams[c.master]
                s = c.shot[pos]
                mp = np.searchsorted(mc.shot, s)
                mp = np.minimum(mp, len(mc.shot) - 1)
                ok = np.abs(mc.shot[mp] - s) < 1e-6
                rows, xy, mp, pos = rows[ok], xy[ok], mp[ok], pos[ok]
                prows = mc.row0 + mp
            else:
                prows = rows
            if oi >= 0:
                o = objs[oi]
                s = c.shot[pos]
                si = np.searchsorted(o.shot, np.round(s))
                si = np.minimum(si, len(o.shot) - 1)
                ok = (np.abs(s - np.round(s)) < 1e-6) & (o.shot[si] == np.round(s))
                rows, prows, xy, si = rows[ok], prows[ok], xy[ok], si[ok]
                orows = o.row0 + si
            else:
                orows = np.full(len(rows), -1)
            # per-frame weight of this point on this camera (static or animated, 0..100);
            # frames weighted 0 are left out of the solve
            wf = W_.frame_weights(pt, cid, c.frames[rows - c.row0], xy, (c.W, c.H))
            wf = wf * _extra_weights(b.cam_nodes[ci], pt, cid, c.frames[rows - c.row0], xy, c.W, c.H)
            keepw = wf > 0
            rows, prows, orows, xy, wf = rows[keepw], prows[keepw], orows[keepw], xy[keepw], wf[keepw]
            n = len(rows)
            o_w.append(wf)
            o_cam.append(np.full(n, ci))
            o_row.append(rows)
            o_prow.append(prows)
            o_orow.append(orows)
            o_pt.append(np.full(n, ii))
            o_raw.append(xy)
    cat = (lambda a, dt: np.concatenate(a).astype(dt) if a else np.zeros(0, dt))
    p.o_cam, p.o_row, p.o_prow = cat(o_cam, np.int64), cat(o_row, np.int64), cat(o_prow, np.int64)
    p.o_orow, p.o_pt = cat(o_orow, np.int64), cat(o_pt, np.int64)
    p.o_raw = np.concatenate(o_raw).reshape(-1, 2) if o_raw else np.zeros((0, 2))
    p.o_w = cat(o_w, np.float64)
    Hs = np.array([c.H for c in p.cams], np.float64)
    p.o_rowfac = p.o_raw[:, 1] / Hs[p.o_cam] - 0.5 if len(p.o_cam) else np.zeros(0)
    p.o_dist = np.array([bool(p.lenses[p.cams[ci].lens].g_dist or p.lenses[p.cams[ci].lens].dyn)
                         for ci in p.o_cam], bool)
    p.o_active = np.ones(len(p.o_cam), bool)
    p.o_ideal = undistort_observations(p, b)
    # ------------------------------------------------------------ free masks
    p.fCH = fCH
    p.fOCH = fOCH
    b.lock_CH = lock_CH
    b.lock_OCH = np.vstack(lOCH_rows) if lOCH_rows else np.zeros((0, 6), bool)
    b.OCH0 = OCH.copy()
    p.fPX = ~b.pt_fixed
    p.fG = np.array(fG, bool)
    p.border = np.zeros(len(pts), bool)
    b.final_fCH, b.final_fOCH, b.final_fG = fCH.copy(), fOCH.copy(), p.fG.copy()
    b.state = State(CH, OCH, PX, np.array(G, np.float64))
    p.VEL = np.zeros((len(CH), 6))
    # typical depth and focal for weighting
    fx = CH[:, 6] * np.array([c.W / c.fbw for c in p.cams for _ in c.frames])
    p.fpx = float(np.median(fx)) if len(fx) else 1000.0
    _build_constraints(project, b)
    return b


def _parent_world(project, g, s):
    if not g.pivot_parent_id:
        return np.eye(4)
    parent = project.try_find(g.pivot_parent_id)
    if parent is None:
        return np.eye(4)
    from rexjaw.core.solve.transforms import pivot_chain
    pivot_chain(project, g.id)  # raises on loops
    return group_to_world(project, parent, float(s))


def undistort_observations(p: Problem, b: Build) -> np.ndarray:
    out = p.o_raw.copy()
    for ci, c in enumerate(p.cams):
        L = p.lenses[c.lens]
        if L.identity:
            continue
        cam = b.cam_nodes[ci]
        m = p.o_cam == ci
        if not np.any(m):
            continue
        frames = c.frames[p.o_row[m] - c.row0]
        idx = np.nonzero(m)[0]
        animated = L.node is not None and (L.node.curves or cam.curves.get("focal") or L.per_frame)
        groups = np.unique(frames) if animated else [frames[0]]
        for f in groups:
            sub = idx[frames == f] if animated else idx
            out[sub] = lensmod.undistort(cam, L.node, float(f), p.o_raw[sub], c.W, c.H)
    return out


def _build_constraints(project, b: Build) -> None:
    """Constraint and survey terms (weights in pixel equivalents)."""
    p = b.problem
    pidx = {pid: i for i, pid in enumerate(p.point_ids) if not p.pt_inf[i]}
    for i, X, w in b.approx_pts:
        b.point_terms.append(("approx", i, X, w))
    for con in project.constraints:
        if not con.enabled or con.weight <= 0:
            continue
        kind = con.kind
        if kind in ("distance", "plane", "line"):
            idx = [pidx[q] for q in con.point_ids if q in pidx]
            need = {"distance": 2, "plane": 3, "line": 2}[kind]
            if len(idx) < need or (kind == "distance" and len(idx) != 2):
                b.messages.append(f"{con.name}: needs {need} solved points")
                continue
            if len({int(p.point_obj[i]) for i in idx}) > 1:
                b.messages.append(f"{con.name}: points are in different groups; ignored")
                continue
            b.point_terms.append((kind, idx, con))
            p.border[idx] = True
        else:
            b.channel_terms.append(con)


def _distortion_varies(lens, cam) -> bool:
    """True when the lens distortion is not the same on every frame: a "dist:"
    curve, or a dynamic table that follows an animated focal or focus."""
    if any(ch.startswith("dist:") and len(cv) for ch, cv in lens.curves.items()):
        return True
    mode = getattr(lens, "dynamic_mode", "focal_focus")
    if not lens.dynamic or mode == "off":
        return False
    focal_moves = bool((cam.curves.get("focal") is not None and len(cam.curves["focal"]))
                       or getattr(cam, "focal_mode", "fixed") == "animated"
                       or (lens.curves.get("focal_mm") is not None and len(lens.curves["focal_mm"])))
    focus_moves = bool((cam.curves.get("focus_m") is not None and len(cam.curves["focus_m"]))
                       or (lens.curves.get("focus_m") is not None and len(lens.curves["focus_m"])))
    return (mode in ("focal", "focal_focus") and focal_moves) or (mode in ("focus", "focal_focus") and focus_moves)
