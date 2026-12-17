"""The bundle-adjustment problem as plain arrays.

A Problem holds every observation (one tracked 2D position of one point in one
camera frame), the parameter arrays and which entries are free. It knows how
to predict pixel positions from a State and how to linearise that prediction.
The project is not touched here: ``build.py`` turns a Project into a Problem,
``bundle.py`` minimises it, ``api.py`` turns the result into commands.

Parameter arrays (a State):

* ``CH``  (rows, 7) camera channels per camera frame: tx ty tz rx ry rz focal_mm.
  Rows of all cameras are stacked; ``CamSpec.row0`` finds a camera's rows.
* ``OCH`` (orows, 6) object-group motion channels per shot frame (tx..rz in the
  pivot's axes, see transforms.py).
* ``PX``  (points, 3) point positions in their group's rest space.
* ``G``   (globals,) shared scalars: static focal per lens, lens centre,
  distortion parameters, rolling-shutter readout, stereo rig, nodal pivot/offset.

Jacobians of plain pinhole cameras are computed exactly (``_pinhole_columns``);
everything else (distortion, rolling shutter, nodal, stereo, globals) by central differences, vectorised over the block
structure: every observation depends on one camera row, at most one object row,
one point and a few globals, so perturbing a channel in all rows at once gives
that channel's Jacobian column for every observation in one prediction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from rexjaw.core.solve import native
from rexjaw.core.solve.transforms import axis_matrix, euler_to_matrix, matrix_to_rotvec


@dataclass
class State:
    CH: np.ndarray
    OCH: np.ndarray
    PX: np.ndarray
    G: np.ndarray

    def copy(self) -> "State":
        return State(self.CH.copy(), self.OCH.copy(), self.PX.copy(), self.G.copy())


@dataclass
class CamSpec:
    id: str
    name: str
    W: int
    H: int
    fbw: float
    pa: float
    order: str
    lens: int                    # index into Problem.lenses
    row0: int
    frames: np.ndarray           # camera frame per row
    shot: np.ndarray             # shot time per row
    pose_mode: str = "free"      # free | fixed_position | nodal | nodal_offset
    master: int = -1             # stereo: camera index whose rows give the pose
    rs: float = 0.0
    g_rs: int = -1
    io: float = 0.0
    conv: float = 0.0
    vshift: float = 0.0          # stereo secondary: Vertical Shift (camera +Y, scene units)
    dshift: float = 0.0          # stereo secondary: Depth Shift (camera -Z, scene units)
    g_io: int = -1
    g_conv: int = -1
    g_piv: int = -1              # 3 consecutive globals (nodal pivot)
    g_off: int = -1              # 3 consecutive globals (nodal offset, camera space)
    piv: tuple = (0.0, 0.0, 0.0)
    off: tuple = (0.0, 0.0, 0.0)
    role: str = "solve"          # solve | held
    kind: str = "sequence"
    focus: np.ndarray | None = None   # focus distance (m) per row, for focus-driven distortion

    @property
    def rows(self) -> slice:
        return slice(self.row0, self.row0 + len(self.frames))


@dataclass
class LensSpec:
    id: str
    node: object                 # the scene Lens (read only) or None
    model: object                # LensModel
    params: dict                 # static distortion parameters
    g_focal: int = -1
    g_dist: dict = field(default_factory=dict)   # param name -> global index
    center: tuple = (0.0, 0.0)
    g_center: int = -1           # 2 consecutive globals
    identity: bool = True
    # Distortion that changes per frame: the lens's dynamic tables (a function
    # of focal and/or focus) and "dist:" curves are evaluated per camera row.
    per_frame: bool = False
    dyn: dict = field(default_factory=dict)      # param name -> (table, [global index per value])


@dataclass
class ObjSpec:
    id: str
    order: str
    row0: int
    shot: np.ndarray             # integer shot frames per row
    P0: np.ndarray               # 4x4 static pivot frame
    parent: np.ndarray           # (rows, 4, 4) fixed parent-to-world per row

    @property
    def rows(self) -> slice:
        return slice(self.row0, self.row0 + len(self.shot))


class Problem:
    """Observations, parameter layout and prediction."""

    def __init__(self):
        self.cams: list[CamSpec] = []
        self.lenses: list[LensSpec] = []
        self.objs: list[ObjSpec] = []
        self.point_ids: list[str] = []
        self.point_tri: list[str] = []         # per point: default | strict | loose
        self.point_obj = np.zeros(0, np.int64)       # -1 = world point
        # Infinitely Distant points (stars, horizon, far mountains). While inf_on is
        # set their PX is a direction, not a position: where the camera stands does
        # not move them in the image, so they steer its rotation and never its position.
        self.pt_inf = np.zeros(0, bool)
        self.inf_on = False
        self.gnames: list[str] = []
        self.gcams: list[set] = []                   # cameras a global affects
        # observations
        self.o_cam = np.zeros(0, np.int64)
        self.o_row = np.zeros(0, np.int64)           # own camera row
        self.o_prow = np.zeros(0, np.int64)          # row giving the pose (stereo master)
        self.o_orow = np.zeros(0, np.int64)          # object row or -1
        self.o_pt = np.zeros(0, np.int64)
        self.o_raw = np.zeros((0, 2))
        self.o_ideal = np.zeros((0, 2))
        self.o_w = np.zeros(0)
        self.o_rowfac = np.zeros(0)
        self.o_dist = np.zeros(0, bool)              # compare in plate (distorted) pixels
        self.o_active = np.zeros(0, bool)
        # free masks
        self.fCH = np.zeros((0, 7), bool)
        self.fOCH = np.zeros((0, 6), bool)
        self.fPX = np.zeros(0, bool)
        self.fG = np.zeros(0, bool)
        self.border = np.zeros(0, bool)              # points kept in the reduced system
        self.VEL = np.zeros((0, 6))                  # frozen channel velocity per row (RS)
        self.OVEL = np.zeros((0, 6))
        self.extra_terms: list = []                  # callables (state, cols) -> (r, rows, cols, vals)
        self.scale = 100.0                           # typical point depth (scene units)
        self.fpx = 1000.0                            # typical pixel focal
        self.robust = "huber"
        self.robust_px = 2.0

    # ------------------------------------------------------------ globals
    def add_global(self, name: str, cams=()) -> int:
        self.gnames.append(name)
        self.gcams.append(set(cams))
        return len(self.gnames) - 1

    @property
    def n_obs(self) -> int:
        return len(self.o_cam)

    # ------------------------------------------------------- RS velocities
    def update_velocity(self, st: State) -> None:
        self.VEL = self.velocity(st.CH)

    def velocity(self, CH) -> np.ndarray:
        """Per row: centre velocity (units/frame) and body angular rate
        (rad/frame), from the neighbouring rows of the same camera."""
        return self.motion(CH)[0]

    def motion(self, CH) -> tuple[np.ndarray, np.ndarray]:
        """Per row, speed and acceleration of the camera in the middle of the frame: centre
        (units) and body rotation (radians, camera axes), from the path through the frame and
        its two neighbours. A whip pan speeds up and slows down within one frame's readout,
        so speed alone puts the first and last rows in the wrong place."""
        VEL, ACC = np.zeros((len(CH), 6)), np.zeros((len(CH), 6))
        for c in self.cams:
            r = c.rows
            n = len(c.frames)
            if n < 2:
                continue
            P = CH[r, :6]
            h = np.diff(c.frames.astype(np.float64))[:, None]
            R = euler_to_matrix(P[:, 3:6], c.order)
            step = np.empty((n - 1, 6))                # mean speed between neighbours
            step[:, :3] = np.diff(P[:, :3], axis=0) / h
            step[:, 3:] = matrix_to_rotvec(np.einsum("nji,njk->nik", R[:-1], R[1:])) / h
            v, a = np.zeros((n, 6)), np.zeros((n, 6))
            v[0], v[-1] = step[0], step[-1]
            if n > 2:
                h0, h1 = h[:-1], h[1:]
                v[1:-1] = (step[:-1] * h1 + step[1:] * h0) / (h0 + h1)
                a[1:-1] = 2 * (step[1:] - step[:-1]) / (h0 + h1)
                near = ((h0 <= 1.5) & (h1 <= 1.5)).astype(float)      # across a gap it says nothing
                a[1:-1] *= near
            VEL[r], ACC[r] = v, a
        return VEL, ACC

    def has_rs(self) -> bool:
        return any(c.g_rs >= 0 or c.rs != 0 for c in self.cams)

    # --------------------------------------------------------- prediction
    def _effective_ch(self, st: State) -> np.ndarray:
        CH = st.CH
        if any(L.g_focal >= 0 for L in self.lenses):
            CH = CH.copy()
            for c in self.cams:
                g = self.lenses[c.lens].g_focal
                if g >= 0:
                    CH[c.rows, 6] = st.G[g]
        return CH

    def cam_arrays(self, st: State):
        """Per camera: W, H, fbw, pa, cx_mm, cy_mm, rs, io, conv, piv(3), off(3), vshift, dshift."""
        nc = len(self.cams)
        a = np.zeros((nc, 17))
        for i, c in enumerate(self.cams):
            L = self.lenses[c.lens]
            ce = st.G[L.g_center:L.g_center + 2] if L.g_center >= 0 else L.center
            m = self.cams[c.master] if c.master >= 0 else c
            a[i, :4] = (c.W, c.H, c.fbw, c.pa)
            a[i, 4:6] = ce
            a[i, 6] = st.G[c.g_rs] if c.g_rs >= 0 else c.rs
            a[i, 7] = st.G[m.g_io] if m.g_io >= 0 else m.io
            a[i, 8] = st.G[m.g_conv] if m.g_conv >= 0 else m.conv
            a[i, 9:12] = st.G[c.g_piv:c.g_piv + 3] if c.g_piv >= 0 else c.piv
            a[i, 12:15] = st.G[c.g_off:c.g_off + 3] if c.g_off >= 0 else c.off
            a[i, 15:17] = (c.vshift, c.dshift)
        return a

    def object_transforms(self, st: State) -> np.ndarray:
        """(orows, 3, 4) rest-space-to-world transform per object row."""
        out = np.zeros((len(st.OCH), 3, 4))
        for o in self.objs:
            r = o.rows
            ch = st.OCH[r]
            M = np.zeros((len(ch), 4, 4))
            M[:, :3, :3] = euler_to_matrix(ch[:, 3:6], o.order)
            M[:, :3, 3] = ch[:, :3]
            M[:, 3, 3] = 1
            P0i = np.linalg.inv(o.P0)
            T = o.parent @ (o.P0 @ M @ P0i)
            out[r] = T[:, :3, :]
        return out

    def poses(self, st: State, sel=None):
        """Per-observation camera-to-world rotation R (n,3,3), centre C (n,3)
        and intrinsics (fx, fy, cx, cy) (n, 4)."""
        sel = np.arange(self.n_obs) if sel is None else sel
        CH = self._effective_ch(st)
        ca = self.cam_arrays(st)
        oc = self.o_cam[sel]
        pr = self.o_prow[sel]
        own = self.o_row[sel]
        pcam = np.array([c.master if c.master >= 0 else i for i, c in enumerate(self.cams)],
                        np.int64)[oc] if len(self.cams) else oc
        rs = ca[oc, 6]
        dt = rs * self.o_rowfac[sel]
        Rrows = np.empty((len(CH), 3, 3))
        for c in self.cams:
            r = c.rows
            Rrows[r] = euler_to_matrix(CH[r, 3:6], c.order)
        R = Rrows[pr]
        chs = CH[pr, :6]
        if np.any(dt != 0):
            # rolling shutter: each row's own time, along the path through the frame
            vel, acc = self.motion(st.CH)
            way = vel[pr] * dt[:, None] + 0.5 * acc[pr] * (dt * dt)[:, None]
            chs = chs.copy()
            chs[:, :3] += way[:, :3]
            R = np.einsum("nij,njk->nik", R, small_rotation(way[:, 3:]))
        C = chs[:, :3].copy()
        modes = np.array([c.pose_mode in ("nodal", "nodal_offset") for c in self.cams])
        if len(sel) and np.any(modes):
            m = modes[pcam]
            C[m] = ca[pcam[m], 9:12] + np.einsum("nij,nj->ni", R[m], ca[pcam[m], 12:15])
        stereo = np.array([c.master >= 0 for c in self.cams])
        if len(sel) and np.any(stereo):
            m = stereo[oc]
            io = ca[oc[m], 7]
            conv = ca[oc[m], 8]
            Rm = R[m]
            C[m] = C[m] + Rm[:, :, 0] * io[:, None] + Rm[:, :, 1] * ca[oc[m], 15][:, None] \
                - Rm[:, :, 2] * ca[oc[m], 16][:, None]
            R[m] = Rm @ axis_matrix(1, np.radians(conv))
        focal = CH[own, 6]
        W, H, fbw, pa = ca[oc, 0], ca[oc, 1], ca[oc, 2], ca[oc, 3]
        fx = focal * W / fbw
        intr = np.stack([fx, fx * pa, W / 2 + ca[oc, 4] * W / fbw, H / 2 - ca[oc, 5] * W * pa / fbw], 1)
        return R, C, intr

    def predict(self, st: State, sel=None, distort=None, otr=None):
        """Predicted pixel positions (n, 2) and depths (n,) for observations
        ``sel``. ``distort``: bool array per selected obs (default o_dist)."""
        sel = np.arange(self.n_obs) if sel is None else sel
        R, C, intr = self.poses(st, sel)
        X = st.PX[self.o_pt[sel]]
        far = self.far_obs(sel)
        if far is not None:
            C = np.where(far[:, None], 0.0, C)
        orow = self.o_orow[sel]
        if len(self.objs):
            if otr is None:
                otr = self.object_transforms(st)
            m = orow >= 0
            if np.any(m):
                T = otr[orow[m]]
                X = X.copy()
                X[m] = np.einsum("nij,nj->ni", T[:, :, :3], X[m]) + T[:, :, 3]
        uv, depth = native.project(R, C, intr, X)
        dmask = self.o_dist[sel] if distort is None else distort
        if np.any(dmask):
            uv = self.apply_distortion(st, sel, uv, dmask)
        return uv, depth

    def is_far(self, pts):
        """Which of the points are infinitely distant ones."""
        return self.pt_inf[pts] if len(self.pt_inf) else np.zeros(len(pts), bool)

    def far_obs(self, sel):
        """Which of the observations are of infinitely distant points, or None (none)."""
        if not self.inf_on or not self.pt_inf.any():
            return None
        far = self.pt_inf[self.o_pt[sel]]
        return far if far.any() else None

    def apply_distortion(self, st: State, sel, uv, mask):
        from rexjaw.core.lens import LensContext  # noqa: F401  (interface only)
        out = uv.copy()
        oc = self.o_cam[sel]
        ca = None
        CH = None
        for ci, c in enumerate(self.cams):
            m = mask & (oc == ci)
            if not np.any(m):
                continue
            L = self.lenses[c.lens]
            if L.identity:
                continue
            p = dict(L.params)
            for name, g in L.g_dist.items():
                p[name] = st.G[g]
            if ca is None:
                ca = self.cam_arrays(st)
            ctx = self.lens_ctx(st, ci, ca)
            if not L.per_frame:
                out[m] = L.model.distort(uv[m], p, ctx)
                continue
            if CH is None:
                CH = self._effective_ch(st)
            idx = np.nonzero(m)[0]
            rows = self.o_row[sel][idx]
            for r in np.unique(rows):
                k = idx[rows == r]
                out[k] = L.model.distort(uv[k], self.row_params(st, ci, int(r), p, CH), ctx)
        return out

    def row_params(self, st: State, ci: int, row: int, base: dict, CH) -> dict:
        """Distortion parameters of camera ci at one of its rows: the static
        values, then the lens's dynamic tables (solved values from the state),
        then its "dist:" curves."""
        from rexjaw.core.lens.dynamic import evaluate_table

        c = self.cams[ci]
        L = self.lenses[c.lens]
        node = L.node
        p = dict(base)
        mode = getattr(node, "dynamic_mode", "focal_focus")
        frame = float(c.frames[row - c.row0])
        if node is not None and node.dynamic and mode != "off":
            focal = float(CH[row, 6]) if mode in ("focal", "focal_focus") else float(node.focal_mm)
            focus = (float(c.focus[row - c.row0]) if c.focus is not None and mode in ("focus", "focal_focus")
                     else float(node.focus_m))
            for name, table in node.dynamic.items():
                if name in L.dyn:
                    table = _with_values(L.dyn[name][0], st.G[L.dyn[name][1]])
                try:
                    p[name] = evaluate_table(table, focal, focus)
                except (KeyError, ValueError, TypeError):
                    pass
        if node is not None:
            for ch, cv in node.curves.items():
                if ch.startswith("dist:") and len(cv) and ch[5:] not in L.g_dist:
                    p[ch[5:]] = cv.evaluate(frame)
        return p

    def lens_ctx(self, st: State, ci: int, ca=None):
        import dataclasses

        from rexjaw.core.lens import LensContext
        c = self.cams[ci]
        L = self.lenses[c.lens]
        ca = self.cam_arrays(st) if ca is None else ca
        CH = self._effective_ch(st)
        focal = float(np.median(CH[c.rows, 6])) if len(c.frames) else 35.0
        node = L.node
        ctx = LensContext(c.W, c.H, (c.fbw, c.fbw * c.H / (c.W * c.pa)), c.pa, focal_mm=focal,
                          focus_m=getattr(node, "focus_m", 10.0),
                          center_offset_mm=tuple(ca[ci, 4:6]),
                          squeeze=getattr(node, "squeeze", 1.0))
        return dataclasses.replace(ctx)

    def residuals(self, st: State, sel=None):
        """(n, 2) weighted-by-nothing pixel residuals and a validity mask."""
        sel = np.arange(self.n_obs) if sel is None else sel
        uv, depth = self.predict(st, sel)
        tgt = np.where(self.o_dist[sel, None], self.o_raw[sel], self.o_ideal[sel])
        r = uv - tgt
        ok = (depth > 1e-9 * self.scale) & np.isfinite(r).all(1)
        r[~ok] = 0.0
        return r, ok

    # ------------------------------------------------------ parameter layout
    def layout(self):
        """Assign columns to free, active entries. Reduced-system (R) columns
        first, then 3 columns per eliminated point (E)."""
        act = self.o_active
        rows_used = np.zeros(len(self.fCH), bool)
        rows_used[self.o_row[act]] = True
        prow_used = np.zeros(len(self.fCH), bool)
        prow_used[self.o_prow[act]] = True
        orow_used = np.zeros(len(self.fOCH), bool)
        o = self.o_orow[act]
        orow_used[o[o >= 0]] = True
        pt_n = np.bincount(self.o_pt[act], minlength=len(self.fPX))
        fCH = self.fCH.copy()
        fCH[:, :6] &= prow_used[:, None]
        fCH[:, 6] &= rows_used
        fOCH = self.fOCH & orow_used[:, None]
        fPX = self.fPX & ((pt_n >= 2) | self.border)
        n = 0
        colCH = np.full(fCH.shape, -1, np.int64)
        k = int(fCH.sum())
        colCH[fCH] = np.arange(k)
        n += k
        colOCH = np.full(fOCH.shape, -1, np.int64)
        k = int(fOCH.sum())
        colOCH[fOCH] = n + np.arange(k)
        n += k
        colPX = np.full((len(fPX), 3), -1, np.int64)
        b = fPX & self.border
        k = int(b.sum())
        colPX[b] = n + np.arange(3 * k).reshape(k, 3)
        n += 3 * k
        colG = np.full(len(self.fG), -1, np.int64)
        k = int(self.fG.sum())
        colG[self.fG] = n + np.arange(k)
        n += k
        nR = n
        e = fPX & ~self.border
        k = int(e.sum())
        colPX[e] = n + np.arange(3 * k).reshape(k, 3)
        n += 3 * k
        return Layout(colCH, colOCH, colPX, colG, nR, n)

    def pack(self, st: State, L: "Layout") -> np.ndarray:
        x = np.zeros(L.n)
        m = L.colCH >= 0
        x[L.colCH[m]] = st.CH[m]
        m = L.colOCH >= 0
        x[L.colOCH[m]] = st.OCH[m]
        m = L.colPX >= 0
        x[L.colPX[m]] = st.PX[m]
        m = L.colG >= 0
        x[L.colG[m]] = st.G[m]
        return x

    def unpack(self, st: State, L: "Layout", x: np.ndarray) -> State:
        s = st.copy()
        m = L.colCH >= 0
        s.CH[m] = x[L.colCH[m]]
        m = L.colOCH >= 0
        s.OCH[m] = x[L.colOCH[m]]
        m = L.colPX >= 0
        s.PX[m] = x[L.colPX[m]]
        m = L.colG >= 0
        s.G[m] = x[L.colG[m]]
        return s

    def steps(self, L: "Layout") -> np.ndarray:
        """Finite-difference step per column."""
        h = np.zeros(L.n)
        sc = self.scale
        for k in range(7):
            c = L.colCH[:, k]
            h[c[c >= 0]] = 1e-6 * sc if k < 3 else (1e-4 if k < 6 else 1e-4)
        for k in range(6):
            c = L.colOCH[:, k]
            h[c[c >= 0]] = 1e-6 * sc if k < 3 else 1e-4
        c = L.colPX[L.colPX >= 0]
        h[c] = 1e-6 * sc
        for g, name in enumerate(self.gnames):
            if L.colG[g] >= 0:
                h[L.colG[g]] = _gstep(name, sc)
        return h

    # --------------------------------------------------------------- Jacobian
    def jacobian(self, st: State, L: "Layout", sel):
        """Sparse Jacobian (2*len(sel), L.n) of the pixel residuals of ``sel``."""
        n = len(sel)
        rows_l, cols_l, vals_l = [], [], []
        hstep = self.steps(L)
        base_rows = 2 * np.arange(n)

        def add(colidx, d):
            m = colidx >= 0
            if not np.any(m):
                return
            for a in (0, 1):
                rows_l.append(base_rows[m] + a)
                cols_l.append(colidx[m])
                vals_l.append(d[m, a])

        def central(mod_plus, mod_minus, h):
            up, _ = self.predict(mod_plus, sel)
            um, _ = self.predict(mod_minus, sel)
            return (up - um) / (2 * h)

        otr = None
        prow, own, orow, pt = self.o_prow[sel], self.o_row[sel], self.o_orow[sel], self.o_pt[sel]
        rs = self.has_rs()
        nrow = len(st.CH)
        rowcam = np.zeros(nrow, np.int64)
        for i, c in enumerate(self.cams):
            rowcam[c.rows] = i
        exact = not rs and self._pinhole_only(sel)
        if exact:
            self._pinhole_columns(st, L, sel, add)
        for k in range(0 if not exact else 7, 7):
            cc = L.colCH[:, k]
            if not np.any(cc >= 0):
                continue
            h = hstep[cc[cc >= 0][0]]
            if k == 6 or not rs:
                sp_, sm = st.copy(), st.copy()
                sp_.CH[:, k] += h
                sm.CH[:, k] -= h
                d = central(sp_, sm, h)
                add(cc[own] if k == 6 else cc[prow], d)
                continue
            # rolling shutter: an observation also depends on the neighbouring
            # rows (velocity); colour rows mod 3 so each colour hits one of them
            for color in range(3):
                m = (np.arange(nrow) % 3) == color
                sp_, sm = st.copy(), st.copy()
                sp_.CH[m, k] += h
                sm.CH[m, k] -= h
                d = central(sp_, sm, h)
                col = np.full(n, -1, np.int64)
                for off in (-1, 0, 1):
                    rr = prow + off
                    ok = (rr >= 0) & (rr < nrow)
                    rr_c = np.clip(rr, 0, nrow - 1)
                    ok &= (rr_c % 3 == color) & (rowcam[rr_c] == rowcam[prow])
                    col[ok] = cc[rr_c[ok]]
                add(col, d)
        if len(self.objs):
            otr = self.object_transforms(st)
            for k in range(6):
                cc = L.colOCH[:, k]
                if not np.any(cc >= 0):
                    continue
                h = hstep[cc[cc >= 0][0]]
                sp_, sm = st.copy(), st.copy()
                sp_.OCH[:, k] += h
                sm.OCH[:, k] -= h
                d = central(sp_, sm, h)
                col = np.where(orow >= 0, cc[np.maximum(orow, 0)], -1)
                add(col, d)
        for k in range(3 if not exact else 0):
            cc = L.colPX[:, k]
            if not np.any(cc >= 0):
                continue
            h = 1e-6 * self.scale
            sp_, sm = st.copy(), st.copy()
            sp_.PX[:, k] += h
            sm.PX[:, k] -= h
            up, _ = self.predict(sp_, sel, otr=otr)
            um, _ = self.predict(sm, sel, otr=otr)
            add(cc[pt], (up - um) / (2 * h))
        oc = self.o_cam[sel]
        for g in range(len(self.gnames)):
            col = L.colG[g]
            if col < 0:
                continue
            m = np.isin(oc, list(self.gcams[g])) if self.gcams[g] else np.ones(n, bool)
            if not np.any(m):
                continue
            sub = sel[m]
            h = hstep[col]
            sp_, sm = st.copy(), st.copy()
            sp_.G[g] += h
            sm.G[g] -= h
            up, _ = self.predict(sp_, sub)
            um, _ = self.predict(sm, sub)
            d = np.zeros((n, 2))
            d[m] = (up - um) / (2 * h)
            add(np.where(m, col, -1), d)
        if rows_l:
            r = np.concatenate(rows_l)
            c = np.concatenate(cols_l)
            v = np.concatenate(vals_l)
        else:
            r = c = np.zeros(0, np.int64)
            v = np.zeros(0)
        return sp.csr_matrix((v, (r, c)), shape=(2 * n, L.n))


    def _pinhole_only(self, sel) -> bool:
        """No distortion in the residuals and every camera has its own plain pose."""
        return (not np.any(self.o_dist[sel])
                and all(c.master < 0 and c.pose_mode not in ("nodal", "nodal_offset") for c in self.cams))

    def _pinhole_columns(self, st: State, L: "Layout", sel, add) -> None:
        """Exact Jacobian columns of the camera channels and the points."""
        own, orow, pt = self.o_row[sel], self.o_orow[sel], self.o_pt[sel]
        prow = self.o_prow[sel]
        R, C, intr = self.poses(st, sel)
        X = st.PX[pt]
        Q = None                                   # d(world point) / d(stored point) for object points
        if len(self.objs) and np.any(orow >= 0):
            m = orow >= 0
            T = self.object_transforms(st)[orow[m]]
            X = X.copy()
            X[m] = np.einsum("nij,nj->ni", T[:, :, :3], X[m]) + T[:, :, 3]
            Q = np.broadcast_to(np.eye(3), (len(sel), 3, 3)).copy()
            Q[m] = T[:, :, :3]
        far = self.far_obs(sel)
        D = X - C if far is None else X - np.where(far[:, None], 0.0, C)
        xc = np.einsum("nji,nj->ni", R, D)
        depth = -xc[:, 2]
        depth = np.where(np.abs(depth) < 1e-300, 1e-300, depth)
        fx, fy = intr[:, 0] / depth, intr[:, 1] / depth
        a, b = xc[:, 0] / depth, xc[:, 1] / depth

        def image(dx):                             # change of (u, v) for a change dx of the camera-space point
            return np.stack([fx * (dx[:, 0] + a * dx[:, 2]), -fy * (dx[:, 1] + b * dx[:, 2])], 1)

        dX = [image(R[:, k, :]) for k in range(3)]  # along the world axes
        for k in range(3):
            if np.any(L.colCH[:, k] >= 0):
                cols = L.colCH[prow, k]
                add(cols if far is None else np.where(far, -1, cols), -dX[k])
        for k in range(3):
            cols = L.colCH[:, 3 + k]
            if not np.any(cols >= 0):
                continue
            h = 1e-4
            dR = np.empty((len(st.CH), 3, 3))
            for c in self.cams:
                r = c.rows
                up, um = st.CH[r, 3:6].copy(), st.CH[r, 3:6].copy()
                up[:, k] += h
                um[:, k] -= h
                # a rotation is a sine in each angle, so this scaled difference is exact
                dR[r] = (euler_to_matrix(up, c.order) - euler_to_matrix(um, c.order)) * (
                    np.radians(1.0) / (2 * np.sin(np.radians(h))))
            add(cols[prow], image(np.einsum("nji,nj->ni", dR[prow], D)))
        if np.any(L.colCH[:, 6] >= 0):
            focal = self._effective_ch(st)[own, 6]
            add(L.colCH[own, 6], np.stack([fx * xc[:, 0], -fy * xc[:, 1]], 1) / focal[:, None])
        for k in range(3):
            cols = L.colPX[:, k]
            if not np.any(cols >= 0):
                continue
            d = dX[k] if Q is None else sum(Q[:, j, k:k + 1] * dX[j] for j in range(3))
            add(cols[pt], d)


@dataclass
class Layout:
    colCH: np.ndarray
    colOCH: np.ndarray
    colPX: np.ndarray
    colG: np.ndarray
    nR: int
    n: int


def _gstep(name: str, scale: float) -> float:
    if name.startswith("focal"):
        return 1e-4
    if name.startswith(("piv", "off", "io")):
        return 1e-6 * scale
    if name.startswith("center"):
        return 1e-5
    if name.startswith("conv"):
        return 1e-4
    if name.startswith("rs"):
        return 1e-5
    return 1e-6  # distortion parameters


def small_rotation(w):
    """Rodrigues for many rotation vectors (radians), without batched matmul."""
    th = np.sqrt((w * w).sum(1))
    safe = np.where(th < 1e-15, 1.0, th)
    k = w / safe[:, None]
    c, s = np.cos(th), np.sin(th)
    R = (1 - c)[:, None, None] * k[:, :, None] * k[:, None, :]
    R[:, 0, 0] += c
    R[:, 1, 1] += c
    R[:, 2, 2] += c
    R[:, 0, 1] -= s * k[:, 2]
    R[:, 0, 2] += s * k[:, 1]
    R[:, 1, 0] += s * k[:, 2]
    R[:, 1, 2] -= s * k[:, 0]
    R[:, 2, 0] -= s * k[:, 1]
    R[:, 2, 1] += s * k[:, 0]
    return R


def _with_values(table: dict, values) -> dict:
    """A copy of a dynamic distortion table with its values replaced (flat
    order: 1D tables as listed, 2D tables row by row)."""
    t = dict(table)
    v = [float(x) for x in values]
    if t.get("by") == "focal_focus":
        n = len(t["focus"])
        t["values"] = [v[i * n:(i + 1) * n] for i in range(len(t["focal"]))]
    else:
        t["values"] = v
    return t


def table_values(table: dict) -> list[float]:
    vals = table["values"]
    if table.get("by") == "focal_focus":
        return [float(x) for row in vals for x in row]
    return [float(x) for x in vals]
