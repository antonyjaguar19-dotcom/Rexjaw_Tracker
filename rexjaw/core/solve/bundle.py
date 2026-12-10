"""Sparse Levenberg-Marquardt bundle adjustment with a Schur complement.

Points that are not tied to other points by constraints are eliminated: each
contributes a 3x3 block, so the reduced system only holds camera, object,
constrained-point and global parameters. The reduced system is solved densely
(Cholesky) when small and with a sparse LU otherwise. A shot with many frames
and few points is solved the other way round: the camera rows are eliminated
and the (much smaller) point system is solved. Both give the same step. The robust loss is
applied by iteratively reweighting each observation's 2D residual.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from rexjaw.core.solve import native
from rexjaw.core.solve.problem import Layout, Problem, State


class SolveCancelled(Exception):
    pass


def robust(e: np.ndarray, kind: str, delta: float):
    """(cost, weight) per observation from its 2D error norm e (px)."""
    e2 = e * e
    if kind == "huber":
        big = e > delta
        cost = np.where(big, 2 * delta * e - delta * delta, e2)
        w = np.where(big, delta / np.maximum(e, 1e-300), 1.0)
    elif kind == "cauchy":
        d2 = delta * delta
        cost = d2 * np.log1p(e2 / d2)
        w = 1.0 / (1.0 + e2 / d2)
    else:
        cost, w = e2, np.ones_like(e)
    return cost, w


@dataclass
class BundleInfo:
    iterations: int = 0
    cost0: float = 0.0
    cost: float = 0.0
    seconds: float = 0.0
    converged: bool = False


class Bundle:
    def __init__(self, problem: Problem, max_iterations: int = 50, cancel=None, progress=None,
                 tol: float = 1e-8):
        self.p = problem
        self.max_iterations = max_iterations
        self.cancel = cancel
        self.progress = progress
        self.tol = tol

    # ------------------------------------------------------------- evaluation
    def _extra(self, st: State, L: Layout, want_j: bool):
        rs, js = [], []
        for term in self.p.extra_terms:
            out = term(st, L, want_j)
            if out is None:
                continue
            r, J = out
            if len(r) == 0:
                continue
            rs.append(np.asarray(r, np.float64))
            if want_j:
                js.append(J)
        if not rs:
            return np.zeros(0), (sp.csr_matrix((0, L.n)) if want_j else None)
        r = np.concatenate(rs)
        return r, (sp.vstack(js).tocsr() if want_j else None)

    def cost(self, st: State, L: Layout, sel):
        p = self.p
        r, ok = p.residuals(st, sel)
        e = np.sqrt((r * r).sum(1))
        c, _ = robust(e, p.robust, p.robust_px)
        rx, _ = self._extra(st, L, False)
        bad = np.count_nonzero(~ok)
        return float(np.sum(c * p.o_w[sel]) + rx @ rx + bad * 1e6)

    # ------------------------------------------------------------------ solve
    def run(self, st: State, sel=None) -> tuple[State, BundleInfo]:
        p = self.p
        t0 = time.perf_counter()
        sel = np.nonzero(p.o_active)[0] if sel is None else sel
        L = p.layout()
        info = BundleInfo()
        if L.n == 0:
            info.cost0 = info.cost = self.cost(st, L, sel)
            return st, info
        x = p.pack(st, L)
        lam = 1e-4
        cost = self.cost(st, L, sel)
        info.cost0 = cost
        small_steps = 0
        for it in range(self.max_iterations):
            if self.cancel is not None and self.cancel():
                raise SolveCancelled()
            if self.progress is not None:
                self.progress(it / max(1, self.max_iterations), f"Bundle iteration {it + 1}")
            r, ok = p.residuals(st, sel)
            e = np.sqrt((r * r).sum(1))
            _, w = robust(e, p.robust, p.robust_px)
            sw = np.sqrt(w * p.o_w[sel] * ok)
            J = p.jacobian(st, L, sel)
            J = sp.diags(np.repeat(sw, 2)) @ J
            rv = (r * sw[:, None]).reshape(-1)
            rx, Jx = self._extra(st, L, True)
            if len(rx):
                J = sp.vstack([J, Jx]).tocsr()
                rv = np.concatenate([rv, rx])
            parts = self._normal(J, rv, L)
            accepted = False
            for _ in range(12):
                dx = self._solve(parts, L, lam)
                if dx is None:
                    lam *= 10
                    continue
                st_new = p.unpack(st, L, x + dx)
                new_cost = self.cost(st_new, L, sel)
                if np.isfinite(new_cost) and new_cost < cost:
                    rel = (cost - new_cost) / max(cost, 1e-300)
                    x = x + dx
                    st = st_new
                    cost = new_cost
                    lam = max(lam / 4, 1e-12)
                    accepted = True
                    small_steps = small_steps + 1 if rel < self.tol else 0
                    break
                lam *= 6
            info.iterations = it + 1
            if not accepted or small_steps >= 2:
                info.converged = True
                break
        info.cost = cost
        info.seconds = time.perf_counter() - t0
        return st, info

    # --------------------------------------------------------- linear algebra
    def _normal(self, J, r, L: Layout):
        nR, nE = L.nR, (L.n - L.nR) // 3
        Jc = J.tocsc()
        JR = Jc[:, :nR]
        JE = Jc[:, nR:]
        g = J.T @ r
        ARR = (JR.T @ JR).tocsr()
        if self._row_first(L):
            parts = self._normal_rows(ARR, JR, JE, g, L)
            if parts is not None:
                return parts
        if nE:
            ARE = (JR.T @ JE).tocsr()
            AEE = (JE.T @ JE).tocoo()
            V = np.zeros((nE, 3, 3))
            i, j = AEE.row, AEE.col
            m = (i // 3) == (j // 3)
            np.add.at(V, (i[m] // 3, i[m] % 3, j[m] % 3), AEE.data[m])
        else:
            ARE, V = None, np.zeros((0, 3, 3))
        dR = ARR.diagonal()
        dE = np.einsum("nii->ni", V).reshape(-1)
        diag = np.concatenate([dR, dE])
        floor = 1e-12 * max(float(diag.max()) if len(diag) else 1.0, 1e-300)
        dense = nR <= 4000 and nR * 3 * nE <= 3e7
        if dense:
            ARR = ARR.toarray()
            if nE:
                ARE = ARE.toarray()
        return dict(ARR=ARR, ARE=ARE, V=V, g=g, dR=np.maximum(dR, floor), dense=dense,
                    dE=np.maximum(dE, floor).reshape(-1, 3) if nE else np.zeros((0, 3)), nR=nR, nE=nE)

    # The other elimination order. Every camera row is an independent block of
    # at most 7 channels unless a term ties two rows together (rolling shutter,
    # zoom smoothness, the scale gauge); tied rows stay in the reduced system.
    def _row_first(self, L: Layout) -> bool:
        """Worth trying: the point system is clearly smaller than the camera system."""
        n_cam = int((L.colCH >= 0).sum())
        rest = L.n - n_cam
        return n_cam > 120 and 1.5 * rest < L.nR

    def _normal_rows(self, ARR, JR, JE, g, L: Layout):
        nR, n = L.nR, L.n
        rows, ks = np.nonzero(L.colCH >= 0)
        cols = L.colCH[rows, ks]
        block = np.full(nR, -1, np.int64)     # camera row of each reduced column
        block[cols] = rows
        C = ARR.tocoo()
        m = (block[C.row] >= 0) & (block[C.col] >= 0) & (block[C.row] != block[C.col]) & (C.data != 0)
        tied = np.zeros(len(L.colCH), bool)
        tied[block[C.row[m]]] = True
        free = (L.colCH >= 0).any(1) & ~tied
        nF = int(free.sum())
        if nF == 0:
            return None
        inF = np.zeros(n, bool)
        sel = free[rows]
        inF[cols[sel]] = True
        B = np.nonzero(~inF)[0]
        if len(B) * 1.5 > nR:
            return None
        idx = np.full(len(L.colCH), -1, np.int64)
        idx[free] = np.arange(nF)
        slot = np.full(nR, -1, np.int64)      # position in the padded (nF, 7) layout
        slot[cols[sel]] = 7 * idx[rows[sel]] + ks[sel]
        V = np.zeros((nF, 7, 7))
        m = (slot[C.row] >= 0) & (slot[C.col] >= 0)
        a, c = slot[C.row[m]], slot[C.col[m]]
        V[a // 7, a % 7, c % 7] = C.data[m]   # ARR has no duplicate entries
        used = np.zeros(7 * nF, bool)
        used[slot[cols[sel]]] = True
        dF = np.einsum("nii->ni", V).copy()
        JB = sp.hstack([JR, JE], format="csc")[:, B]
        order = np.full(7 * nF, -1, np.int64)
        order[slot[cols[sel]]] = cols[sel]
        JF = JR[:, order[used]]
        W = np.zeros((len(B), 7 * nF))
        W[:, used] = (JB.T @ JF).toarray()
        ABB = (JB.T @ JB).toarray()
        dB = np.diagonal(ABB).copy()
        top = max(float(dF.max()) if dF.size else 0.0, float(dB.max()) if dB.size else 0.0, 1e-300)
        floor = 1e-12 * top
        return dict(rows=True, V=V, W=W, ABB=ABB, B=B, order=order, used=used.reshape(nF, 7), nF=nF, n=n,
                    gF=np.where(used, g[np.maximum(order, 0)], 0.0), gB=g[B],
                    dF=np.maximum(dF, floor), dB=np.maximum(dB, floor))

    def _solve_rows(self, P, lam: float):
        try:
            nF, nB = P["nF"], len(P["B"])
            V = P["V"].copy()
            k = np.arange(7)
            V[:, k, k] += lam * P["dF"] + 1e-12 * P["dF"]
            f, i = np.nonzero(~P["used"])
            V[f, i, i] = 1.0                  # padding for locked channels
            Vi = np.linalg.inv(V)
            W3 = P["W"].reshape(nB, nF, 7)
            Y = np.matmul(W3.transpose(1, 0, 2), Vi)                      # (nF, nB, 7)
            Y2 = Y.transpose(1, 0, 2).reshape(nB, 7 * nF)
            S = P["ABB"] - Y2 @ P["W"].T
            S[np.diag_indices(nB)] += lam * P["dB"] + 1e-12 * P["dB"]
            S = 0.5 * (S + S.T)
            if nB:
                c = sla.cho_factor(S, check_finite=False)
                xB = sla.cho_solve(c, -P["gB"] + Y2 @ P["gF"], check_finite=False)
            else:
                xB = np.zeros(0)
            rhs = -P["gF"] - P["W"].T @ xB
            xF = np.einsum("nij,nj->ni", Vi, rhs.reshape(nF, 7)).reshape(-1)
        except (np.linalg.LinAlgError, sla.LinAlgError, ValueError):
            return None
        x = np.zeros(P["n"])
        x[P["B"]] = xB
        u = P["used"].reshape(-1)
        x[P["order"][u]] = xF[u]
        return x if np.all(np.isfinite(x)) else None

    def _solve(self, P, L: Layout, lam: float):
        if P.get("rows"):
            return self._solve_rows(P, lam)
        nR, nE = P["nR"], P["nE"]
        g = P["g"]
        gR, gE = g[:nR], g[nR:]
        try:
            if nE:
                V = P["V"].copy()
                idx = np.arange(3)
                V[:, idx, idx] += lam * P["dE"] + 1e-9 * P["dE"]
                Vi = np.linalg.inv(V)
                if not P["dense"]:
                    Vi_sp = sp.bsr_matrix((Vi, np.arange(nE), np.arange(nE + 1)), shape=(3 * nE, 3 * nE))
            if nR and P["dense"]:
                S = P["ARR"].copy()
                S[np.diag_indices(nR)] += lam * P["dR"] + 1e-12 * P["dR"]
                bR = -gR
                if nE:
                    ARE = P["ARE"]
                    Y = np.einsum("rnj,nij->rni", ARE.reshape(nR, nE, 3), Vi).reshape(nR, 3 * nE)
                    S -= Y @ ARE.T
                    bR = bR + Y @ gE
                S = 0.5 * (S + S.T)
                c = sla.cho_factor(S, check_finite=False)
                xR = sla.cho_solve(c, bR, check_finite=False)
                if not np.all(np.isfinite(xR)):
                    return None
            elif nR:
                ARR = P["ARR"] + sp.diags(lam * P["dR"] + 1e-12 * P["dR"])
                bR = -gR
                if nE:
                    Y = (P["ARE"] @ Vi_sp).tocsr()
                    S = ARR - Y @ P["ARE"].T
                    bR = bR + Y @ gE
                else:
                    S = ARR
                if nR <= 4000:
                    Sd = S.toarray()
                    Sd = 0.5 * (Sd + Sd.T)
                    c = sla.cho_factor(Sd, check_finite=False)
                    xR = sla.cho_solve(c, bR, check_finite=False)
                else:
                    xR = spla.spsolve(S.tocsc(), bR)
                if not np.all(np.isfinite(xR)):
                    return None
            else:
                xR = np.zeros(0)
            if nE:
                rhs = -gE - (P["ARE"].T @ xR if nR else 0.0)
                xE = np.einsum("nij,nj->ni", Vi, rhs.reshape(-1, 3)).reshape(-1)
            else:
                xE = np.zeros(0)
        except (np.linalg.LinAlgError, sla.LinAlgError, ValueError):
            return None
        return np.concatenate([xR, xE])


def run_bundle(problem: Problem, state: State, max_iterations: int = 50, cancel=None,
               progress=None, sel=None):
    return Bundle(problem, max_iterations, cancel, progress).run(state, sel)


_ = native  # imported for side effects in tests (native.available)
