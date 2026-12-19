"""Pixel refinement: let the picture itself correct the last hundredths of a pixel.

A track compares every frame with one picture of the feature, the one the artist clicked,
and so every position carries that one picture's noise and blur. Here the solved camera
says where each point is on every frame, so a point can be compared with several clear
frames at once, each blurred the way the solved camera really moved during the exposure.
The positions measured against all of them are averaged, and the camera is solved again.

No trained models. No Qt.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rexjaw.core.commands import Command
from rexjaw.core.geometry import xform
from rexjaw.core.track import data as D

VIEWS = 5                  # clear frames every position is compared with
MIN_Q = 0.80               # how alike the two pictures must look
NEAR_PX = 1.5              # a measured position farther than this from the solved one is left alone


def camera_streaks(project, cam, frames, X, shutter: float, predict) -> np.ndarray:
    """(frames, points, 2, 2) motion blur of each point from the solved camera's path: the
    streak and its bend, as PictureMotion.blur gives them from the picture."""
    n = len(frames)
    P = predict(project, cam, frames, X)
    out = np.zeros((n, len(X), 2, 2))
    if shutter <= 0 or n < 3:
        return out
    a, b, c = P[:-2], P[1:-1], P[2:]
    out[1:-1, :, 0] = shutter * 0.5 * (c - a)
    out[1:-1, :, 1] = shutter ** 2 * 0.5 * (c - 2 * b + a)
    out[0], out[-1] = np.nan, np.nan
    return out


def _warp(cam_rows, X, i, a: int, b: int, where, normal) -> np.ndarray | None:
    """How a small patch around point ``i`` is turned and scaled from frame a to frame b, for
    a surface that faces ``normal``."""
    Ma, Mb = cam_rows[a], cam_rows[b]
    if Ma is None or Mb is None:
        return None
    R = Ma.cam2world[:3, :3]
    z = normal / np.linalg.norm(normal)
    u = np.cross(z, R[:, 1])
    if np.linalg.norm(u) < 1e-6:
        return None
    u /= np.linalg.norm(u)
    v = np.cross(z, u)
    d = np.linalg.norm(X[i] - Ma.center) * 8.0 / Ma.fx
    pts = np.array([X[i] + d * u, X[i] - d * u, X[i] + d * v, X[i] - d * v])
    pa, oka = Ma.project(pts)
    pb, okb = Mb.project(pts)
    if not (oka.all() and okb.all()):
        return None
    Ja = np.stack([pa[0] - pa[1], pa[2] - pa[3]], 1)
    Jb = np.stack([pb[0] - pb[1], pb[2] - pb[3]], 1)
    if abs(np.linalg.det(Ja)) < 1e-6:
        return None
    return Jb @ np.linalg.inv(Ja)


def _agree(pairs, refs) -> list[tuple[int, np.ndarray, float]]:
    """(frame, offset, likeness) that fit all comparisons of one point best.

    A pattern taken e_r beside the feature is found J e_r beside it on the other frame, so
    each comparison measures e_k - J e_r. All of them together give every offset, apart from
    one free choice: which spot of the surface is the point. The reference with the most
    comparisons decides that."""
    if not pairs:
        return []
    count = {r: sum(1 for p in pairs if p[1] == r) for r in refs}
    base = max(count, key=count.get)
    # only frames that hang together with the base
    joined, grew = {base}, True
    while grew:
        grew = False
        for k, r, *_ in pairs:
            if (r in joined) != (k in joined) and (r in joined or k in refs):
                joined |= {r, k}
                grew = True
    pairs = [p for p in pairs if p[0] in joined and p[1] in joined]
    ks = sorted({p[0] for p in pairs} | {p[1] for p in pairs})
    if len(pairs) < len(ks):
        return []
    col = {k: c for c, k in enumerate(ks)}
    n = len(pairs)
    M, b = np.zeros((2 * n, 2 * len(ks))), np.zeros(2 * n)
    w0 = np.empty(n)
    for a, (k, r, d, J, q) in enumerate(pairs):
        M[2 * a:2 * a + 2, 2 * col[k]:2 * col[k] + 2] = np.eye(2)
        M[2 * a:2 * a + 2, 2 * col[r]:2 * col[r] + 2] = -J
        b[2 * a:2 * a + 2] = d
        w0[a] = 1.0 / (1.02 - q)
    free = np.r_[0:2 * col[base], 2 * col[base] + 2:2 * len(ks)]
    w = w0.copy()
    x = np.zeros(2 * len(ks))
    for _ in range(6):
        W = np.repeat(np.sqrt(w), 2)
        x[free] = np.linalg.lstsq(M[:, free] * W[:, None], b * W, rcond=None)[0]
        e = np.hypot(*(M @ x - b).reshape(-1, 2).T)
        s = max(1.5 * float(np.median(e)), 0.01)
        w = w0 / (1.0 + (e / s) ** 2)
    out = []
    for k in ks:
        mine = [a for a, p in enumerate(pairs) if p[0] == k or (p[1] == k and k in refs)]
        if len(mine) >= 2:
            out.append((k, x[2 * col[k]:2 * col[k] + 2], max(pairs[a][4] for a in mine)))
    return out


def refine_cmds(project, tracker, camera_id: str, first: int, last: int, progress=None, cancel=None,
                threads: int = 12, views: int = VIEWS) -> tuple[list[Command], int]:
    """(commands with the refined tracks, positions refined). ``project`` is solved."""
    from rexjaw.core.solve.team import predict

    cam = project.find(camera_id)
    pts = [p for g in project.groups if g.kind == "camera" for p in g.points
           if p.solved and not D.is_locked(p) and not getattr(p, "infinite", False)]
    if not pts:
        return [], 0
    frames = list(range(first, last + 1))
    X = np.array([p.pos for p in pts], float)
    where = predict(project, cam, frames, X)
    streaks = camera_streaks(project, cam, frames, X, tracker.mo.shutter, predict)
    rows = [xform.camera_view(project, cam, float(f)) for f in frames]
    done = [0]

    def one(i):
        if cancel is not None and cancel():
            return None
        t = D.track_of(pts[i], camera_id)
        good = [k for k, f in enumerate(frames) if np.all(np.isfinite(where[k, i])) and tracker.inside(where[k, i])]
        have = {int(f) for f, ok in zip(t.frames, t.valid) if ok}
        good = [k for k in good if frames[k] in have]
        if len(good) < 3:
            return None

        def streak(k):
            s = streaks[k, i]
            return s if np.all(np.isfinite(s)) else tracker.mo.blur(frames[k], where[k, i])

        # the clearest frames, spread over the point's life
        length = np.array([np.hypot(*streak(k)[0]) for k in good])
        refs = []
        for part in np.array_split(np.arange(len(good)), min(views, len(good))):
            refs.append(good[part[int(np.argmin(length[part]))]])
        patterns = {k: tracker._take(frames[k], where[k, i], streak=streak(k)) for k in refs}
        centre = rows[good[len(good) // 2]].center
        normal = centre - X[i]
        pairs = []                                  # (frame, reference, offset, stretch, likeness)
        for k in good:
            for r in refs:
                if r == k or patterns[r] is None:
                    continue
                A = _warp(rows, X, i, r, k, where, normal)
                if A is None or not 0.25 < abs(np.linalg.det(A)) < 4.0:
                    continue
                hit = tracker.look(frames[k], patterns[r], where[k, i], A, reach=0, want=1, streak=streak(k))
                if hit and hit[0].q >= MIN_Q:
                    d = hit[0].c - where[k, i]
                    if np.hypot(*d) <= NEAR_PX:
                        pairs.append((k, r, d, hit[0].A, hit[0].q))
        res = [(frames[k], where[k, i] + e, q) for k, e, q in _agree(pairs, refs)]
        done[0] += 1
        if progress is not None:
            progress(done[0], len(pts))
        return res

    with ThreadPoolExecutor(threads) as ex:
        every = list(ex.map(one, range(len(pts))))
    cmds: list[Command] = []
    n = 0
    for p, res in zip(pts, every):
        if not res:
            continue
        t = D.track_of(p, camera_id)
        keyed = {int(f) for f in t.frames[t.keyed]}
        res = [r for r in res if r[0] not in keyed]
        if not res:
            continue
        fr = [r[0] for r in res]
        n += len(fr)
        nt = D.merge_frames(t, fr, [r[1] for r in res], [True] * len(fr), [False] * len(fr))
        q = D.merge_curve(D.quality_curve(p, camera_id), fr, [r[2] for r in res])
        cmds += D.track_edit_cmds(project, p, camera_id, nt, q, "Pixel Refinement")
    return cmds, n


__all__ = ["refine_cmds", "camera_streaks"]
