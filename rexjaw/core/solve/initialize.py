"""Starting values for a solve.

* ``init_free``: two well-separated keyframes (essential matrix or homography),
  triangulation, then frames added by resection (PnP) and points by
  intersection, with bundle adjustment as the reconstruction grows.
* ``init_from_known``: resection of every frame against points that already
  have positions (survey, earlier solve, other cameras).
* ``init_rotation``: tripod / fixed-position shots, rotation only, points on
  rays at a nominal depth.
All of them work on a Problem and return a new State; a frame that cannot be
registered keeps ``registered[row] == False``.
"""
from __future__ import annotations

import numpy as np

from rexjaw.core.solve import geometry as geo
from rexjaw.core.solve import terms as T
from rexjaw.core.solve.bundle import Bundle
from rexjaw.core.solve.problem import Problem, State
from rexjaw.core.solve.transforms import euler_to_matrix, matrix_to_euler


# ----------------------------------------------------------------- row access

def row_cam(p: Problem, row: int) -> int:
    for i, c in enumerate(p.cams):
        if c.row0 <= row < c.row0 + len(c.frames):
            return i
    raise IndexError(row)


def row_intr(p: Problem, st: State, row: int):
    ci = row_cam(p, row)
    c = p.cams[ci]
    L = p.lenses[c.lens]
    focal = st.G[L.g_focal] if L.g_focal >= 0 else st.CH[row, 6]
    ce = st.G[L.g_center:L.g_center + 2] if L.g_center >= 0 else L.center
    fx = focal * c.W / c.fbw
    return (fx, fx * c.pa, c.W / 2 + ce[0] * c.W / c.fbw, c.H / 2 - ce[1] * c.W * c.pa / c.fbw)


def row_pose(p: Problem, st: State, row: int):
    c = p.cams[row_cam(p, row)]
    R = euler_to_matrix(st.CH[row, 3:6], c.order)
    if c.pose_mode in ("nodal", "nodal_offset"):
        piv = st.G[c.g_piv:c.g_piv + 3] if c.g_piv >= 0 else np.asarray(c.piv)
        off = st.G[c.g_off:c.g_off + 3] if c.g_off >= 0 else np.asarray(c.off)
        return R, piv + R @ off
    return R, st.CH[row, :3].copy()


def set_row_pose(p: Problem, st: State, row: int, R, C, near=None):
    c = p.cams[row_cam(p, row)]
    st.CH[row, 3:6] = matrix_to_euler(R, c.order, near=st.CH[row, 3:6] if near is None else near)
    if c.pose_mode not in ("nodal", "nodal_offset", "fixed_position"):
        st.CH[row, :3] = C


# ------------------------------------------------------------- bundle helpers

class Scope:
    """Temporarily restrict a Problem to some observations and free entries."""

    def __init__(self, p: Problem, active, fCH=None, fOCH=None, fPX=None, fG=None, terms=None):
        self.p = p
        self.new = dict(o_active=active, fCH=fCH, fOCH=fOCH, fPX=fPX, fG=fG, extra_terms=terms)

    def __enter__(self):
        self.old = {k: getattr(self.p, k) for k in self.new}
        for k, v in self.new.items():
            if v is not None:
                setattr(self.p, k, v)
        return self.p

    def __exit__(self, *exc):
        for k, v in self.old.items():
            setattr(self.p, k, v)


def obs_errors(p: Problem, st: State, sel):
    r, ok = p.residuals(st, sel)
    e = np.sqrt((r * r).sum(1))
    e[~ok] = 1e9
    return e


def _gauge_terms(p: Problem, st: State, ra: int, rb: int | None):
    s = max(p.scale, 1e-9)
    w = [1.0 / s] * 3 + [np.pi / 180] * 3
    out = [T.ChannelValue([ra] * 6, range(6), st.CH[ra, :6].copy(), w)]
    if rb is not None:
        d0 = float(np.linalg.norm(st.CH[ra, :3] - st.CH[rb, :3]))
        if d0 > 0:
            out.append(T.CentreDistance(ra, rb, d0, 1.0 / s))
    return out


def place_infinite(p: Problem, st: State, rows_ok=None) -> np.ndarray:
    """Turn the PX of every infinitely distant point into the direction its
    tracks point in (the mean over the frames in `rows_ok`), p.scale long, and
    switch the problem to directions. Returns which points got one."""
    got = np.zeros(len(st.PX), bool)
    p.inf_on = True
    if not p.pt_inf.any():
        return got
    obs = np.nonzero(p.pt_inf[p.o_pt])[0]
    if rows_ok is not None:
        obs = obs[np.asarray(rows_ok, bool)[p.o_prow[obs]]]
    if not len(obs):
        return got
    R, _C, intr = p.poses(st, obs)
    uv = p.o_ideal[obs]
    ray = np.stack([(uv[:, 0] - intr[:, 2]) / intr[:, 0], -(uv[:, 1] - intr[:, 3]) / intr[:, 1],
                    -np.ones(len(obs))], 1)
    d = np.einsum("nij,nj->ni", R, ray / np.linalg.norm(ray, axis=1, keepdims=True))
    acc = np.zeros_like(st.PX)
    np.add.at(acc, p.o_pt[obs], np.where(np.isfinite(d), d, 0.0))
    n = np.linalg.norm(acc, axis=1)
    got = n > 1e-9
    st.PX[got] = acc[got] / n[got, None] * p.scale
    return got


def infinite_as_positions(p: Problem, st: State, rows_ok, depth: float) -> None:
    """Back from directions to positions `depth` away from the cameras: the
    frame by frame start works with positions only."""
    p.inf_on = False
    if p.pt_inf.any():
        rows = np.nonzero(rows_ok)[0]
        C = np.mean([row_pose(p, st, int(r))[1] for r in rows], 0) if len(rows) else np.zeros(3)
        X = st.PX[p.pt_inf]
        st.PX[p.pt_inf] = C + X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-300) * depth


class Grower:
    """Incremental reconstruction of one camera group as seen by some cameras."""

    def __init__(self, p: Problem, st: State, obs, fCH, rotation_only=False, cancel=None,
                 min_angle=1.0, animated_focal=False, depth=100.0, terms=None):
        self.p, self.st = p, st
        self.obs = np.asarray(obs, np.int64)
        self.fCH = fCH
        self.rot = rotation_only
        self.cancel = cancel
        self.min_angle = min_angle
        self.animated_focal = animated_focal
        self.depth = depth
        self.base_terms = list(terms or [])
        nrow = len(st.CH)
        self.reg = np.zeros(nrow, bool)
        self.tri = np.zeros(len(st.PX), bool)
        self.bad = np.zeros(p.n_obs, bool)
        self.by_row: dict[int, np.ndarray] = {}
        rows = p.o_prow[self.obs]
        order = np.argsort(rows, kind="stable")
        rs = rows[order]
        cut = np.nonzero(np.diff(rs))[0] + 1
        for grp in np.split(order, cut):
            if len(grp):
                self.by_row[int(rows[grp[0]])] = self.obs[grp]
        self.by_pt: dict[int, list] = {}
        for o in self.obs:
            self.by_pt.setdefault(int(p.o_pt[o]), []).append(int(o))
        self.ref = (None, None)
        self.extra = []
        self.fG = None            # globals freed once enough frames are registered

    # ------------------------------------------------------------- helpers
    def uv(self, o):
        return self.p.o_ideal[o]

    def active(self):
        p = self.p
        a = np.zeros(p.n_obs, bool)
        a[self.obs] = True
        a &= self.reg[p.o_prow] & self.tri[p.o_pt] & ~self.bad
        return a

    def bundle(self, iters=10, reject=True):
        p = self.p
        a = self.active()
        fCH = self.fCH & self.reg[:, None]
        fCH[:, 6] &= self.animated_focal
        fPX = p.fPX & self.tri
        terms = self.base_terms + self.extra
        fG = np.zeros_like(p.fG)
        if self.fG is not None and self.reg.sum() >= 8:
            fG = self.fG.copy()
        with Scope(p, a, fCH=fCH, fOCH=np.zeros_like(p.fOCH), fPX=fPX, fG=fG, terms=terms):
            self.st, _ = Bundle(p, iters, self.cancel).run(self.st)
        if reject:
            sel = np.nonzero(a)[0]
            e = obs_errors(p, self.st, sel)
            thr = max(8.0, 6 * np.median(e)) if len(e) else 8.0
            self.bad[sel[e > thr]] = True

    def triangulate(self, pts=None):
        p, st = self.p, self.st
        cand = self.by_pt.keys() if pts is None else pts
        new = 0
        for i in cand:
            if self.tri[i] or not p.fPX[i]:
                continue
            os_ = [o for o in self.by_pt.get(i, []) if self.reg[p.o_prow[o]] and not self.bad[o]]
            # Point: Triangulation Behaviour - strict wants three views, wide apart and
            # in close agreement; loose takes any two
            beh = p.point_tri[i] if i < len(getattr(p, "point_tri", ())) else "default"
            need, ang, max_err = {"strict": (3, 2.0, 2.0), "loose": (2, 0.5, 8.0)}.get(beh, (2, 1.0, 4.0))
            if len(os_) < (1 if self.rot else need):
                continue
            poses = [row_pose(p, st, int(p.o_prow[o])) for o in os_]
            intrs = [row_intr(p, st, int(p.o_row[o])) for o in os_]
            uvs = [self.uv(o) for o in os_]
            if self.rot:
                R, C = poses[0]
                d = R @ geo.rays(uvs[0][None], intrs[0])[0]
                st.PX[i] = C + self.depth * d
                self.tri[i] = True
                new += 1
                continue
            cents = np.array([c for _, c in poses])
            if len(os_) > 12:  # keep the most separated views
                pick = np.unique(np.linspace(0, len(os_) - 1, 12).round().astype(int))
                poses = [poses[k] for k in pick]
                intrs = [intrs[k] for k in pick]
                uvs = [uvs[k] for k in pick]
                cents = cents[pick]
            X = geo.triangulate(poses, intrs, uvs)
            if X is None or geo.ray_angle_deg(X, cents) < self.min_angle * ang:
                continue
            X = geo.refine_point(X, poses, intrs, uvs, 3)
            errs = []
            okz = True
            for (R, C), intr, uv in zip(poses, intrs, uvs):
                q, z = geo.project(R, C, intr, X[None])
                okz &= bool(z[0] > 0)
                errs.append(np.linalg.norm(q[0] - uv))
            if not okz or np.median(errs) > max_err:
                continue
            st.PX[i] = X
            self.tri[i] = True
            new += 1
        return new

    def visible_tri(self, row):
        os_ = self.by_row.get(row, np.zeros(0, np.int64))
        p = self.p
        m = self.tri[p.o_pt[os_]] & ~self.bad[os_]
        return os_[m]

    def nearest_reg(self, row):
        regs = np.nonzero(self.reg)[0]
        ci = row_cam(self.p, row)
        c = self.p.cams[ci]
        same = regs[(regs >= c.row0) & (regs < c.row0 + len(c.frames))]
        pool = same if len(same) else regs
        return int(pool[np.argmin(np.abs(pool - row))])

    def register(self, row) -> bool:
        p, st = self.p, self.st
        os_ = self.visible_tri(row)
        nb = self.nearest_reg(row) if self.reg.any() else None
        if self.rot:
            if len(os_) < 3:
                return False
            _, C = row_pose(p, st, row)
            intr = row_intr(p, st, row)
            ray = geo.rays(self.uv(os_), intr)
            d = st.PX[p.o_pt[os_]] - C
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            R = geo.rotation_from_rays(ray, d)
            set_row_pose(p, st, row, R, C, near=None if nb is None else st.CH[nb, 3:6])
            self.reg[row] = True
            return True
        # far points say nothing about the position: a frame needs near ones too
        if len(os_) < 6 or np.count_nonzero(~p.is_far(p.o_pt[os_])) < 3:
            return False
        X = st.PX[p.o_pt[os_]]
        uv = self.uv(os_)
        guess = row_pose(p, st, nb) if nb is not None else None
        g_static = self._first_static_focal(row)
        if self.animated_focal and nb is not None and row_cam(p, nb) == row_cam(p, row):
            res = self._pnp_focal(row, X, uv, guess, st.CH[nb, 6])
        else:
            pose = geo.pnp(X, uv, row_intr(p, st, row), guess)
            res = None if pose is None else (pose, st.CH[row, 6])
        if res is None and (g_static is not None or self.animated_focal):
            # first frame of this camera and its focal is solved: the start focal
            # may be far off (a witness with a rough lens), so scan it
            res = self._pnp_focal_scan(row, X, uv, guess, g_static)
        if res is None:
            return False
        (R, C), focal = res
        st.CH[row, 6] = focal
        set_row_pose(p, st, row, R, C, near=None if nb is None else st.CH[nb, 3:6])
        self.reg[row] = True
        return True

    def _first_static_focal(self, row):
        """Global index of the row camera's solved static focal when no frame
        of a camera on that lens is registered yet, else None."""
        p = self.p
        L = p.lenses[p.cams[row_cam(p, row)].lens]
        if L.g_focal < 0 or self.fG is None or not self.fG[L.g_focal]:
            return None
        for ci, c in enumerate(p.cams):
            if p.lenses[c.lens] is L and self.reg[c.row0:c.row0 + len(c.frames)].any():
                return None
        return L.g_focal

    def _pnp_focal_scan(self, row, X, uv, guess, g):
        """PnP over start focals 0.5x..2x (then a fine pass); the best median
        error wins if it is small. Sets the lens focal (static) or the row's."""
        p, st = self.p, self.st
        get = (lambda: st.G[g]) if g is not None else (lambda: st.CH[row, 6])

        def put(v):
            if g is not None:
                st.G[g] = v
            else:
                st.CH[row, 6] = v

        f0 = float(get())
        best = None
        for grid in (f0 * np.exp(np.linspace(np.log(0.5), np.log(2.0), 15)), None):
            if grid is None:
                if best is None:
                    break
                grid = best[1] * np.exp(np.linspace(-0.05, 0.05, 11))
            for f in grid:
                put(f)
                intr = row_intr(p, st, row)
                pose = geo.pnp(X, uv, intr, None, thresh=6.0)
                if pose is None:
                    continue
                e = geo.pnp_error(*pose, intr, X, uv)
                if best is None or e < best[0]:
                    best = (e, float(f), pose)
        if best is None or best[0] > 3.0:
            put(f0)
            return None
        put(best[1])
        return best[2], st.CH[row, 6] if g is not None else best[1]

    def _pnp_focal(self, row, X, uv, guess, f0):
        p, st = self.p, self.st
        best = None
        for f in f0 * np.exp(np.linspace(-0.12, 0.12, 7)):
            st.CH[row, 6] = f
            intr = row_intr(p, st, row)
            pose = geo.pnp(X, uv, intr, guess)
            if pose is None:
                continue
            e = geo.pnp_error(*pose, intr, X, uv)
            if best is None or e < best[0]:
                best = (e, f, pose)
        if best is None:
            st.CH[row, 6] = f0
            return None
        return best[2], best[1]

    # ------------------------------------------------------------------ grow
    def grow(self, rows):
        rows = [int(r) for r in rows if int(r) in self.by_row]
        failed: dict[int, int] = {}
        last_ba = max(2, int(self.reg.sum()))
        while True:
            if self.cancel is not None and self.cancel():
                from rexjaw.core.solve.bundle import SolveCancelled
                raise SolveCancelled()
            best, best_n = None, 0
            for r in rows:
                if self.reg[r]:
                    continue
                n = len(self.visible_tri(r))
                if n <= failed.get(r, -1) * 1.3:
                    continue
                if n > best_n or (n == best_n and best is not None and r < best):
                    best, best_n = r, n
            if best is None or best_n < (3 if self.rot else 6):
                break
            if not self.register(best):
                failed[best] = best_n
                continue
            self.triangulate([int(self.p.o_pt[o]) for o in self.by_row[best]])
            if self.reg.sum() >= last_ba * 1.25 + 2:
                self.bundle(8)
                last_ba = int(self.reg.sum())
        self.triangulate()
        self.bundle(15)


# ------------------------------------------------------------- entry points

def init_free(p: Problem, st: State, cam: int, obs, fCH, animated_focal=False, cancel=None,
              depth_target=100.0, fG=None, max_candidates=3, min_common=12, min_angle=1.0,
              need_depth=False, roots=None):
    """Two-view start on camera ``cam`` then incremental growth.

    ``roots``: two rows the artist chose to start from (3DE's rootframes); the
    start is tried from them first, and picked automatically when they fail.

    Flat scenes give several valid two-view solutions; each is grown and the
    one with the lowest final error wins. Returns the Grower (state,
    registered rows, triangulated points) or None."""
    c = p.cams[cam]
    probe = Grower(p, st, obs, fCH, cancel=cancel, animated_focal=animated_focal, min_angle=min_angle)
    rows = [r for r in range(c.row0, c.row0 + len(c.frames)) if r in probe.by_row]
    if len(rows) < 2:
        return None
    # The best two frames can sit on one side of a stretch with few points, and
    # growing from there covers a small part of the shot. Then start again among
    # the frames left out, and keep the start that covers the most frames.
    best, left = None, rows
    if roots is not None and all(r in probe.by_row for r in roots):
        got = _grow_from_best_pair(p, st, probe, rows, list(roots), obs, fCH, animated_focal, cancel, depth_target,
                                   fG, max_candidates, min(min_common, FREE_MIN_POINTS), min_angle * 0.25,
                                   need_depth)
        if got is not None:
            return got[1]
    for _ in range(MAX_STARTS):
        got = _grow_from_best_pair(p, st, probe, rows, left, obs, fCH, animated_focal, cancel, depth_target, fG,
                                   max_candidates, min_common, min_angle, need_depth)
        if got is None:
            break
        if best is None or got[0] > best[0]:
            best = got
        if int(best[1].reg.sum()) >= COVER_ENOUGH * len(rows):
            break
        left = [r for r in left if not got[1].reg[r]]
        if len(left) <= int(best[1].reg.sum()):
            break                          # what is left cannot beat it by itself
    return None if best is None else best[1]


MAX_STARTS = 4             # starts tried while the growth covers too little of the shot
COVER_ENOUGH = 0.6


def _grow_from_best_pair(p, st, probe, rows, pick_rows, obs, fCH, animated_focal, cancel, depth_target, fG,
                         max_candidates, min_common, min_angle, need_depth):
    """((frames, -error), Grower) grown over ``rows`` from the best pair in ``pick_rows``, or None."""
    pair = _pick_pair(probe, pick_rows, min_common, need_depth)
    if pair is None:
        return None
    ra, rb, cands, pts = pair
    best = None
    for Rcv, tcv, Xcv, good, _ in cands[:max_candidates]:
        g = Grower(p, st.copy(), obs, fCH, cancel=cancel, animated_focal=animated_focal, min_angle=min_angle)
        g.fG = fG
        _start_pair(p, g, ra, rb, Rcv, tcv, Xcv, good, pts, depth_target)
        g.bundle(20)
        g.grow(rows)
        sel = np.nonzero(g.active())[0]
        e = float(np.mean(obs_errors(p, g.st, sel))) if len(sel) else 1e9
        score = (int(g.reg.sum()), -e)
        if best is None or score > best[0]:
            best = (score, g)
    return best


def _start_pair(p, g, ra, rb, Rcv, tcv, Xcv, good, pts, depth_target):
    st = g.st
    # camera a at the origin looking down -Z, scale 1 between a and b
    set_row_pose(p, st, ra, np.eye(3), np.zeros(3), near=np.zeros(3))
    R, C = geo.from_cv(Rcv @ geo.D, tcv)  # world = camera a (ours); X_cv1 = D X
    set_row_pose(p, st, rb, R, C, near=st.CH[ra, 3:6])
    g.reg[ra] = g.reg[rb] = True
    Xw = Xcv @ geo.D.T
    for k, i in enumerate(pts):
        if good[k] and p.fPX[i]:
            st.PX[i] = Xw[k]
            g.tri[i] = True
    # scale so the median depth from camera a is depth_target
    dep = np.median(np.abs(Xw[good][:, 2])) if good.any() else 1.0
    s = depth_target / max(dep, 1e-12)
    st.PX[g.tri] *= s
    st.CH[rb, :3] *= s
    p.scale = depth_target
    g.extra = _gauge_terms(p, st, ra, rb)
    g.ref = (ra, rb)


FREE_MIN_POINTS = 6        # fewest points tracked together that can start a free-move solve
FREE_WEAK_ANGLE = 0.25     # smallest parallax (degrees) the fallback start accepts
DEPTH_PROOF_PX = 2.0       # misfit to a homography that proves the camera really moved


def most_common_points(p: Problem, cam: int, obs) -> int:
    """Largest number of points tracked together in two frames of a camera."""
    c = p.cams[cam]
    by: dict[int, set] = {}
    for o in obs:
        if p.o_cam[o] == cam:
            by.setdefault(int(p.o_prow[o]), set()).add(int(p.o_pt[o]))
    rows = [r for r in range(c.row0, c.row0 + len(c.frames)) if r in by]
    if len(rows) > 30:
        rows = [rows[int(i)] for i in np.linspace(0, len(rows) - 1, 30).round()]
    return max((len(by[a] & by[b]) for i, a in enumerate(rows) for b in rows[i + 1:]), default=0)


def _moved_in_depth(uv1, uv2) -> bool:
    """True when no homography maps one view onto the other. A tripod shot obeys
    one exactly (whatever the focal), so this is proof that the camera moved."""
    import cv2

    H, _ = cv2.findHomography(uv1, uv2, 0)
    if H is None:
        return False
    q = cv2.perspectiveTransform(np.asarray(uv1, np.float64)[None], H)[0]
    return bool(np.sqrt(np.mean(np.sum((q - uv2) ** 2, 1))) > DEPTH_PROOF_PX)


def _pick_pair(g: Grower, rows, min_common=12, need_depth=False):
    p = g.p
    sample = rows if len(rows) <= 30 else [rows[int(i)] for i in np.linspace(0, len(rows) - 1, 30).round()]
    sets = {r: {int(p.o_pt[o]): o for o in g.by_row[r]} for r in sample}
    pairs = []
    for i, a in enumerate(sample):
        for b in sample[i + 1:]:
            common = sets[a].keys() & sets[b].keys()
            if len(common) >= min_common:
                pairs.append((len(common), a, b, sorted(common)))
    if not pairs:
        return None
    maxc = max(x[0] for x in pairs)
    pairs = [x for x in pairs if x[0] >= 0.4 * maxc]
    # prefer wide frame separation: evaluate at most 60 pairs, widest first
    pairs.sort(key=lambda x: -(x[2] - x[1]))
    pairs = pairs[:60]
    best = None
    st = g.st
    for n, a, b, common in pairs:
        oa = np.array([sets[a][i] for i in common])
        ob = np.array([sets[b][i] for i in common])
        if need_depth and not _moved_in_depth(p.o_ideal[oa], p.o_ideal[ob]):
            continue
        res = geo.two_view(p.o_ideal[oa], p.o_ideal[ob], row_intr(p, st, int(p.o_row[oa[0]])),
                           row_intr(p, st, int(p.o_row[ob[0]])), with_h=False)
        if res is None:
            continue
        R, t, X, good, med = res
        if med < g.min_angle * 1.5 or good.sum() < min(10, min_common):
            continue
        score = good.sum() * min(med, 8.0)
        if best is None or score > best[0]:
            best = (score, a, b, R, t, X, good, common, oa, ob)
    if best is None:
        return None
    _, a, b, R, t, X, good, common, oa, ob = best
    # the chosen pair again, now with every plausible candidate (flat scenes
    # have two valid solutions; homography decompositions included)
    cands = geo.two_view(p.o_ideal[oa], p.o_ideal[ob], row_intr(p, st, int(p.o_row[oa[0]])),
                         row_intr(p, st, int(p.o_row[ob[0]])), with_h=True, all_candidates=True)
    if not cands:
        cands = [(R, t, X, good, None)]
    return a, b, cands, common


def init_from_known(p: Problem, st: State, rows, obs, fCH, known_pts, animated_focal=False,
                    cancel=None, rotation_only=False, depth=100.0):
    """Resect rows against points that already have positions, then grow."""
    g = Grower(p, st, obs, fCH, cancel=cancel, animated_focal=animated_focal,
               rotation_only=rotation_only, depth=depth)
    g.tri[:] = known_pts
    g.grow(rows)
    return g


def init_rotation(p: Problem, st: State, cam: int, obs, fCH, depth=100.0, cancel=None):
    """Rotation-only start (nodal / fixed position): reference frame keeps its
    current orientation, points sit on rays at ``depth``."""
    c = p.cams[cam]
    g = Grower(p, st, obs, fCH, rotation_only=True, cancel=cancel, depth=depth)
    rows = [r for r in range(c.row0, c.row0 + len(c.frames)) if r in g.by_row]
    if not rows:
        return None
    ra = max(rows, key=lambda r: len(g.by_row[r]))
    g.reg[ra] = True
    g.triangulate([int(p.o_pt[o]) for o in g.by_row[ra]])
    p.scale = depth
    g.extra = [T.ChannelValue([ra] * 3, [3, 4, 5], g.st.CH[ra, 3:6].copy(), np.pi / 180)]
    g.base_terms = g.base_terms + [radial_prior(p, g.st, np.nonzero(g.tri)[0], cam)]
    g.ref = (ra, None)
    _grow_rotation(g, rows, cam)
    return g


def _grow_rotation(g: Grower, rows, cam):
    p = g.p
    last = 1
    while True:
        best, best_n = None, 0
        for r in rows:
            if not g.reg[r]:
                n = len(g.visible_tri(r))
                if n > best_n:
                    best, best_n = r, n
        if best is None or best_n < 3:
            break
        if not g.register(best):
            break
        g.triangulate([int(p.o_pt[o]) for o in g.by_row[best]])
        if g.reg.sum() >= last * 1.3 + 2:
            g.base_terms = [t for t in g.base_terms if not isinstance(t, T.RadialPrior)] + \
                [radial_prior(p, g.st, np.nonzero(g.tri)[0], cam)]
            g.bundle(8)
            last = int(g.reg.sum())
    g.base_terms = [t for t in g.base_terms if not isinstance(t, T.RadialPrior)] + \
        [radial_prior(p, g.st, np.nonzero(g.tri)[0], cam)]
    g.bundle(15)


def radial_prior(p: Problem, st: State, pts, cam, w=None):
    """Hold point depths along the ray from the camera centre (weakly)."""
    c = p.cams[cam]
    R, C = row_pose(p, st, c.row0)
    X0 = st.PX[pts].copy()
    n = X0 - C
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    w = (1e-2 * p.fpx / max(p.scale, 1e-9)) if w is None else w
    return T.RadialPrior(pts, X0, n, w)
