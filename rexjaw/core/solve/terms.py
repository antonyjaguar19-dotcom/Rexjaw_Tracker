"""Extra residual terms added to the bundle: constraints, survey priors,
smoothness, and weak gauge priors.

Each term is called as ``term(state, layout, want_jacobian)`` and returns
``(r, J)`` with r (m,) and J a sparse (m, layout.n) matrix (or None when
``want_jacobian`` is False). Residuals are in "pixel equivalents" so they mix
with reprojection errors: a world distance d at the typical depth costs about
``d * fpx / scale`` pixels (see Problem.fpx / Problem.scale).
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp


def _J(rows, cols, vals, m, n):
    rows, cols, vals = (np.asarray(a) for a in (rows, cols, vals))
    keep = cols >= 0
    return sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(m, n))


class ChannelValue:
    """w * (CH[row, k] - value) for each (row, k): locks a channel softly
    (camera height, locked axis, gauge priors)."""

    def __init__(self, rows, ks, values, w, obj=False):
        self.rows = np.asarray(rows, np.int64)
        self.ks = np.broadcast_to(np.asarray(ks, np.int64), self.rows.shape).copy()
        self.values = np.broadcast_to(np.asarray(values, np.float64), self.rows.shape).copy()
        self.w = np.broadcast_to(np.asarray(w, np.float64), self.rows.shape).copy()
        self.obj = obj          # object channels (OCH) instead of camera channels

    def __call__(self, st, L, want_j):
        A = st.OCH if self.obj else st.CH
        r = self.w * (A[self.rows, self.ks] - self.values)
        if not want_j:
            return r, None
        m = len(r)
        cols = L.colOCH if self.obj else L.colCH
        return r, _J(np.arange(m), cols[self.rows, self.ks], self.w, m, L.n)


class ChannelTie:
    """w * (CH[a, k] - CH[b, k]) for row pairs (a, b): one camera's channels
    follow another's (synchronized cameras sharing position and / or rotation)."""

    def __init__(self, rows_a, rows_b, ks, w):
        self.a = np.asarray(rows_a, np.int64)
        self.b = np.asarray(rows_b, np.int64)
        self.ks = list(ks)
        self.w = list(np.broadcast_to(np.asarray(w, np.float64), (len(self.ks),)))

    def __call__(self, st, L, want_j):
        A = st.CH
        rs, R, C, V = [], [], [], []
        off, n = 0, len(self.a)
        for k, w in zip(self.ks, self.w):
            d = A[self.a, k] - A[self.b, k]
            if k >= 3:                                   # angles: the short way round
                d = (d + 180.0) % 360.0 - 180.0
            rs.append(w * d)
            idx = off + np.arange(n)
            R += [idx, idx]
            C += [L.colCH[self.a, k], L.colCH[self.b, k]]
            V += [np.full(n, w), np.full(n, -w)]
            off += n
        r = np.concatenate(rs) if rs else np.zeros(0)
        if not want_j:
            return r, None
        return r, _J(np.concatenate(R), np.concatenate(C), np.concatenate(V), len(r), L.n)


class SecondDifference:
    """w * (v[i-1] - 2 v[i] + v[i+1]) along consecutive rows, per channel k."""

    def __init__(self, rows, ks, w, obj=False):
        self.rows = np.asarray(rows, np.int64)
        self.ks = list(ks)
        self.w = np.broadcast_to(np.asarray(w, np.float64), (len(self.ks),))
        self.obj = obj

    def __call__(self, st, L, want_j):
        if len(self.rows) < 3:
            return np.zeros(0), None
        A = st.OCH if self.obj else st.CH
        cols = L.colOCH if self.obj else L.colCH
        a, b, c = self.rows[:-2], self.rows[1:-1], self.rows[2:]
        rs, R, C, V = [], [], [], []
        off = 0
        for k, w in zip(self.ks, self.w):
            rs.append(w * (A[a, k] - 2 * A[b, k] + A[c, k]))
            n = len(a)
            idx = off + np.arange(n)
            for rr, coef in ((a, 1.0), (b, -2.0), (c, 1.0)):
                R.append(idx)
                C.append(cols[rr, k])
                V.append(np.full(n, w * coef))
            off += n
        r = np.concatenate(rs)
        if not want_j:
            return r, None
        return r, _J(np.concatenate(R), np.concatenate(C), np.concatenate(V), len(r), L.n)


class LogDifference:
    """w * (order-th difference of log v) along consecutive rows of channel k.

    Used for the zoom curve: in log space a uniform focal scale costs nothing
    (no pull towards a shorter lens), and a third difference leaves any
    quadratic in log focal free, so a smooth zoom is barely penalised."""

    def __init__(self, rows, k, w, order=3):
        self.rows = np.asarray(rows, np.int64)
        self.k, self.w, self.order = int(k), float(w), int(order)
        self.coef = np.array([(-1.0) ** (order - j) * math.comb(order, j) for j in range(order + 1)])

    def __call__(self, st, L, want_j):
        n = len(self.rows) - self.order
        if n < 1:
            return np.zeros(0), None
        v = np.maximum(st.CH[:, self.k], 1e-9)
        lv = np.log(v)
        r = np.zeros(n)
        R, C, V = [], [], []
        for j, cf in enumerate(self.coef):
            rr = self.rows[j:j + n]
            r += self.w * cf * lv[rr]
            if want_j:
                R.append(np.arange(n))
                C.append(L.colCH[rr, self.k])
                V.append(self.w * cf / v[rr])
        if not want_j:
            return r, None
        return r, _J(np.concatenate(R), np.concatenate(C), np.concatenate(V), n, L.n)


class CameraPlane:
    """w * (n . C - offset): camera centre on a plane."""

    def __init__(self, rows, normal, offset, w):
        self.rows = np.asarray(rows, np.int64)
        n = np.asarray(normal, np.float64)
        self.n = n / np.linalg.norm(n)
        self.offset, self.w = float(offset), float(w)

    def __call__(self, st, L, want_j):
        r = self.w * (st.CH[self.rows, :3] @ self.n - self.offset)
        if not want_j:
            return r, None
        m = len(r)
        R = np.repeat(np.arange(m), 3)
        C = L.colCH[self.rows, :3].reshape(-1)
        V = np.tile(self.w * self.n, m)
        return r, _J(R, C, V, m, L.n)


class CentreDistance:
    """w * (|C_a - C_b| - d0): weak scale gauge between two camera rows."""

    def __init__(self, ra, rb, d0, w):
        self.ra, self.rb, self.d0, self.w = int(ra), int(rb), float(d0), float(w)

    def __call__(self, st, L, want_j):
        d = st.CH[self.ra, :3] - st.CH[self.rb, :3]
        nd = float(np.linalg.norm(d))
        r = np.array([self.w * (nd - self.d0)])
        if not want_j:
            return r, None
        u = d / max(nd, 1e-300)
        cols = np.r_[L.colCH[self.ra, :3], L.colCH[self.rb, :3]]
        vals = np.r_[self.w * u, -self.w * u]
        return r, _J(np.zeros(6, np.int64), cols, vals, 1, L.n)


class PointPrior:
    """w * (X - target) per coordinate (approximate survey, held points)."""

    def __init__(self, pidx, targets, w):
        self.p = np.asarray(pidx, np.int64)
        self.t = np.asarray(targets, np.float64).reshape(-1, 3)
        self.w = np.broadcast_to(np.asarray(w, np.float64), (len(self.p),)).copy()

    def __call__(self, st, L, want_j):
        r = ((st.PX[self.p] - self.t) * self.w[:, None]).reshape(-1)
        if not want_j:
            return r, None
        m = len(r)
        return r, _J(np.arange(m), L.colPX[self.p].reshape(-1), np.repeat(self.w, 3), m, L.n)


class DirectionLength:
    """w * (|X| - length): the PX of an infinitely distant point is a direction,
    so its length shows nowhere in the image and is held here."""

    def __init__(self, pidx, length, w):
        self.p = np.asarray(pidx, np.int64)
        self.length, self.w = float(length), float(w)

    def __call__(self, st, L, want_j):
        X = st.PX[self.p]
        n = np.maximum(np.linalg.norm(X, axis=1), 1e-300)
        r = self.w * (n - self.length)
        if not want_j:
            return r, None
        m = len(r)
        return r, _J(np.repeat(np.arange(m), 3), L.colPX[self.p].reshape(-1),
                     (self.w * X / n[:, None]).reshape(-1), m, L.n)


class RadialPrior:
    """w * n . (X - X0): holds point depth along its viewing ray (rotation-only
    shots, where depth is unobservable)."""

    def __init__(self, pidx, X0, normals, w):
        self.p = np.asarray(pidx, np.int64)
        self.X0 = np.asarray(X0, np.float64).reshape(-1, 3)
        self.n = np.asarray(normals, np.float64).reshape(-1, 3)
        self.w = float(w)

    def __call__(self, st, L, want_j):
        r = self.w * ((st.PX[self.p] - self.X0) * self.n).sum(1)
        if not want_j:
            return r, None
        m = len(r)
        return r, _J(np.repeat(np.arange(m), 3), L.colPX[self.p].reshape(-1),
                     (self.w * self.n).reshape(-1), m, L.n)


class PointFunction:
    """Generic residual f(P) of a few points' positions (distance, plane,
    line), differentiated numerically. P is (k, 3)."""

    def __init__(self, pidx, fn, w, h):
        self.p = np.asarray(pidx, np.int64)
        self.fn, self.w, self.h = fn, float(w), float(h)

    def __call__(self, st, L, want_j):
        P = st.PX[self.p]
        r = self.w * np.atleast_1d(self.fn(P))
        if not want_j:
            return r, None
        m = len(r)
        R, C, V = [], [], []
        for i in range(len(self.p)):
            for k in range(3):
                col = L.colPX[self.p[i], k]
                if col < 0:
                    continue
                Pp, Pm = P.copy(), P.copy()
                Pp[i, k] += self.h
                Pm[i, k] -= self.h
                d = self.w * (np.atleast_1d(self.fn(Pp)) - np.atleast_1d(self.fn(Pm))) / (2 * self.h)
                R.append(np.arange(m))
                C.append(np.full(m, col))
                V.append(d)
        if not R:
            return r, sp.csr_matrix((m, L.n))
        return r, _J(np.concatenate(R), np.concatenate(C), np.concatenate(V), m, L.n)


def distance_fn(value):
    return lambda P: np.array([np.linalg.norm(P[0] - P[1]) - value])


def plane_fn(normal=None, offset=None):
    if normal is not None:
        n = np.asarray(normal, np.float64)
        n = n / np.linalg.norm(n)
        return lambda P: P @ n - float(offset or 0.0)

    def f(P):
        c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c)
        n = vt[-1] * np.sign(vt[-1][np.argmax(np.abs(vt[-1]))])
        return (P - c) @ n
    return f


def line_fn():
    def f(P):
        c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c)
        d = P - c
        u = vt[0]
        return (d - np.outer(d @ u, u)).reshape(-1)
    return f


class GlobalValue:
    """w * (G[i] - value): weak prior on shared parameters (nodal pivot)."""

    def __init__(self, gidx, values, w):
        self.g = np.asarray(gidx, np.int64)
        self.v = np.asarray(values, np.float64)
        self.w = float(w)

    def __call__(self, st, L, want_j):
        r = self.w * (st.G[self.g] - self.v)
        if not want_j:
            return r, None
        m = len(r)
        return r, _J(np.arange(m), L.colG[self.g], np.full(m, self.w), m, L.n)
