"""How far a solved camera can be trusted, frame by frame.

The average error says how well the solve fits the tracks, not whether the camera is right:
five points in one corner can fit perfectly and still leave the camera loose. Here the
solve's own equations are asked how far every camera position and point could move before
the fit got noticeably worse, given how noisy the tracks are. Frames that are much looser
than the rest of the shot are named, with the reason and what would help.

    c = check(project)                    # a solved project, nothing is changed
    for w in c.cameras[cam.id].weak: print(w.first, w.last, w.why, w.help)

No Qt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla

from rexjaw.core.solve.api import SolveOptions, _from_attributes
from rexjaw.core.solve.build import build_problem
from rexjaw.core.solve.bundle import Bundle

DRAWS = 96                 # possible cameras drawn from the solve's equations
LOOSE = 2.5                # a frame this many times looser than the shot's usual is weak
FEW = 6                    # fewer points than this on a frame
SMALL_AREA = 0.10          # the points cover less than this share of the picture
TINY_AREA = 0.05           # below this the camera is loose whatever the equations say
HIGH_ERROR = 3.0           # times the shot's usual error
FOCAL_LOOSE = 0.02         # a solved focal length that may be this much off is not held by the shot
SHOT_LOOSE_PX = 5.0        # usual slide above which the whole camera is doubtful
LOOSE_PX = 0.5             # a frame looser than the others but below this slide is still fine


@dataclass
class WeakFrames:
    first: int
    last: int
    why: str
    help: str
    slide_px: float


@dataclass
class CameraConfidence:
    frames: np.ndarray
    position: np.ndarray       # likely position error per frame, scene units
    slide_px: np.ndarray       # the same as picture pixels, for a thing at the points' usual distance
    points: np.ndarray         # points on each frame
    area: np.ndarray           # share of the picture they cover
    error_px: np.ndarray       # usual error of the frame
    weak: list[WeakFrames] = field(default_factory=list)


@dataclass
class Confidence:
    noise_px: float
    cameras: dict[str, CameraConfidence] = field(default_factory=dict)
    focal: dict[str, float] = field(default_factory=dict)       # lens / camera name -> likely error of the solved focal, share
    points: dict[str, float] = field(default_factory=dict)      # point id -> likely error, share of its distance

    def warnings(self, project) -> list[str]:
        """What makes the whole camera doubtful, not only a few frames."""
        out = []
        for name, v in self.focal.items():
            if v > FOCAL_LOOSE:
                out.append(f"this shot does not hold the focal length ({name}: +-{100 * v:.0f} % or worse): the camera "
                           f"hardly moves past anything near. Type in the focal length from the set and do not solve it")
        if not out:
            for cid, c in self.cameras.items():
                if float(np.median(c.slide_px)) > SHOT_LOOSE_PX:
                    out.append(f"{getattr(project.try_find(cid), 'name', cid)} is loosely held on the whole shot (things "
                               f"may slide by {np.median(c.slide_px):.0f} px): add points at other distances, or use the "
                               f"known focal length")
        return out

    def lines(self, project) -> list[str]:
        out = []
        for cid, c in self.cameras.items():
            name = getattr(project.try_find(cid), "name", cid)
            out.append(f"{name}: likely position error {np.median(c.position):.3g} {project.units} "
                       f"({np.median(c.slide_px):.2f} px slide), {len(c.weak)} weak range{'s' if len(c.weak) != 1 else ''}")
            for w in c.weak:
                span = f"frame {w.first}" if w.first == w.last else f"frames {w.first}-{w.last}"
                out.append(f"  {span}: {w.why}. {w.help}")
        return out


def _hull_share(xy: np.ndarray, W: float, H: float) -> float:
    import cv2

    if len(xy) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(xy.astype(np.float32))) / (W * H))


def _draws(P, nR: int, nE: int, n: int, rng) -> np.ndarray | None:
    """(n, columns) changes of the solve that the equations allow, for noise of 1 px."""
    lam = 1e-9
    V = P["V"].copy()
    k = np.arange(3)
    if nE:
        V[:, k, k] += lam * P["dE"]
    try:
        LV = np.linalg.cholesky(V) if nE else np.zeros((0, 3, 3))
        S = np.asarray(P["ARR"].todense() if hasattr(P["ARR"], "todense") else P["ARR"]).copy()
        S[np.diag_indices(nR)] += lam * P["dR"]
        if nE:
            ARE = np.asarray(P["ARE"].todense() if hasattr(P["ARE"], "todense") else P["ARE"])
            Y = np.einsum("rnj,nij->rni", ARE.reshape(nR, nE, 3), np.linalg.inv(V)).reshape(nR, 3 * nE)
            S -= Y @ ARE.T
        C = sla.cholesky(0.5 * (S + S.T), lower=True, check_finite=False)
    except (np.linalg.LinAlgError, sla.LinAlgError):
        return None
    xR = sla.solve_triangular(C, rng.standard_normal((nR, n)), lower=True, trans=1, check_finite=False)
    if not nE:
        return xR.T
    z = rng.standard_normal((nE, 3, n))
    free = np.linalg.solve(np.transpose(LV, (0, 2, 1)), z).reshape(3 * nE, n)
    return np.concatenate([xR, free - Y.T @ xR]).T


def _free_move(X: np.ndarray) -> np.ndarray:
    """(n, 3, 7) how points move when the whole scene is shifted, turned or scaled."""
    G = np.zeros((len(X), 3, 7))
    G[:, :, :3] = np.eye(3)
    G[:, 0, 4], G[:, 0, 5] = X[:, 2], -X[:, 1]
    G[:, 1, 3], G[:, 1, 5] = -X[:, 2], X[:, 0]
    G[:, 2, 3], G[:, 2, 4] = X[:, 1], -X[:, 0]
    G[:, :, 6] = X
    return G


def check(project, options: SolveOptions | None = None) -> Confidence | None:
    """Confidence of the solve the project holds; None when there is nothing solved."""
    import copy

    opts = copy.copy(options or SolveOptions())
    opts, _ = _from_attributes(project, opts)
    opts.refine = True
    try:
        b = build_problem(project, opts)
    except ValueError:
        return None
    p, st = b.problem, b.state
    from rexjaw.core.solve.initialize import place_infinite

    place_infinite(p, st, b.has_value)
    p.o_active = b.has_value[p.o_prow] & b.pt_known[p.o_pt] & (p.o_orow < 0)
    p.fCH, p.fG = b.final_fCH.copy(), b.final_fG.copy()
    p.fOCH = np.zeros_like(b.final_fOCH)
    p.fPX = ~b.pt_fixed & b.pt_known
    sel = np.nonzero(p.o_active)[0]
    if len(sel) < 12:
        return None
    r, ok = p.residuals(st, sel)
    e = np.hypot(*r.T)
    noise = max(float(np.median(e[ok])) / 1.1774, 0.02)        # one axis, from the usual length
    L = p.layout()
    w = np.sqrt(p.o_w[sel] * ok / (1.0 + (e / (3.0 * noise)) ** 2))
    import scipy.sparse as sp

    J = sp.diags(np.repeat(w, 2)) @ p.jacobian(st, L, sel)
    B = Bundle(p)
    rx, Jx = B._extra(st, L, True)
    if len(rx):
        J = sp.vstack([J, Jx * noise]).tocsr()
    row_first, B._row_first = B._row_first, lambda _L: False
    P = B._normal(J, np.zeros(J.shape[0]), L)
    B._row_first = row_first
    nE = P["nE"]
    D = _draws(P, L.nR, nE, DRAWS, np.random.default_rng(1))
    if D is None:
        return None
    D = D * noise

    def part(cols):                                   # (draws, rows, k) changes, 0 where held
        return np.where(cols[None] >= 0, D[:, np.maximum(cols, 0)], 0.0)

    dC, dX = part(L.colCH[:, :3]), part(L.colPX)
    moving = L.colPX[:, 0] >= 0
    if not b.pt_fixed.any() and moving.sum() >= 3:
        # where the scene sits, how it is turned and how big it is, is free: not an error
        G = _free_move(st.PX[moving]).reshape(-1, 7)
        s = np.linalg.norm(G, axis=0)
        k = np.linalg.lstsq(G / s, dX[:, moving].reshape(len(D), -1).T, rcond=None)[0] / s[:, None]
        dC = dC - np.einsum("nij,jd->dni", _free_move(st.CH[:, :3]), k)
        dX = dX - np.einsum("nij,jd->dni", _free_move(st.PX), k)
    sdC = np.sqrt((dC ** 2).sum(2).mean(0))
    sdX = np.sqrt((dX ** 2).sum(2).mean(0))
    _, depth = p.predict(st, sel)
    out = Confidence(noise)
    for g, name in enumerate(p.gnames):
        if name.startswith("focal:") and L.colG[g] >= 0:
            lens = next((s for s in p.lenses if s.g_focal == g), None)
            label = getattr(getattr(lens, "node", None), "name", "") or "lens"
            out.focal[label] = float(np.sqrt((D[:, L.colG[g]] ** 2).mean()) / max(st.G[g], 1e-9))
    for c in p.cams:
        cols = L.colCH[c.rows, 6]
        if (cols >= 0).any():
            ds = D[:, cols[cols >= 0]] / st.CH[c.rows, 6][cols >= 0]
            out.focal[f"{c.name} zoom"] = float(np.sqrt((ds.mean(1) ** 2).mean()))
    tgt = np.where(p.o_dist[sel, None], p.o_raw[sel], p.o_ideal[sel])
    for ci, c in enumerate(p.cams):
        if c.master >= 0 or c.role != "solve":
            continue
        cols = {k: [] for k in ("f", "sd", "px", "n", "a", "e")}
        for k, f in enumerate(c.frames):
            row = c.row0 + k
            m = (p.o_prow[sel] == row) & ok
            if not m.any():
                continue
            fx = st.CH[row, 6] * c.W / c.fbw
            cols["f"].append(int(f))
            cols["sd"].append(sdC[row])
            cols["px"].append(sdC[row] / max(float(np.median(depth[m])), 1e-9) * fx)
            cols["n"].append(int(m.sum()))
            cols["a"].append(_hull_share(tgt[m], c.W, c.H))
            cols["e"].append(float(np.median(e[m])))
        if not cols["f"]:
            continue
        v = {k: np.array(x) for k, x in cols.items()}
        cc = CameraConfidence(v["f"], v["sd"], v["px"], v["n"], v["a"], v["e"])
        cc.weak = _weak(cc, c.pose_mode)
        out.cameras[c.id] = cc
    seen: dict[int, float] = {}
    for q in np.unique(p.o_pt[sel]):
        if moving[q]:
            seen[q] = float(np.median(depth[p.o_pt[sel] == q]))
    out.points = {b.point_nodes[q].id: float(sdX[q] / max(d, 1e-9))
                  for q, d in seen.items()}
    return out


def _weak(c: CameraConfidence, pose_mode: str) -> list[WeakFrames]:
    usual, err = float(np.median(c.slide_px)), float(np.median(c.error_px))
    reasons = []
    for k in range(len(c.frames)):
        loose = c.slide_px[k] > max(LOOSE * usual, LOOSE_PX)
        why = None
        if c.points[k] < FEW:
            why = (f"only {c.points[k]} points", "Add points that are seen on these frames")
        elif c.error_px[k] > max(HIGH_ERROR * err, 0.3):
            why = ("the points do not agree here", "Check the tracks for slips or blur on these frames")
        elif c.area[k] < TINY_AREA or (loose and c.area[k] < SMALL_AREA):
            why = ("the points sit in one small part of the picture", "Add points in the empty parts of the picture")
        elif loose:
            why = ("the camera is loosely held here", "Add points, near and far ones, that are seen on these frames")
        reasons.append(why)
    out: list[WeakFrames] = []
    for k, w in enumerate(reasons):
        if w is None:
            continue
        f = int(c.frames[k])
        if out and out[-1].last == f - 1 and out[-1].help == w[1]:
            out[-1].last = f
            if c.slide_px[k] > out[-1].slide_px:
                out[-1].why, out[-1].slide_px = w[0], float(c.slide_px[k])
        else:
            out.append(WeakFrames(f, f, w[0], w[1], float(c.slide_px[k])))
    return out


__all__ = ["check", "Confidence", "CameraConfidence", "WeakFrames"]
