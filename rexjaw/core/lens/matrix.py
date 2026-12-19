"""The distortion matrix of the Distortion Grid window (F3): a grid of points
snapped onto the corners of a calibration chart on a frame, from which the
lens is calibrated.

Stored in ``Project.extra["dgrid"][camera_id]``::

    {"frames": {"<frame>": {"cols": C, "rows": R,
                            "pts": [[x, y], ...],          # plate px, row by row (R * C)
                            "status": ["released" | "manual" | "auto", ...],
                            "enabled": [true, ...],
                            "fit": true}}}                 # still the small start grid

Point (i, j) (column i, row j) sits on chart corner (i, j): its chart
coordinates are (i, j) in squares. "released" points have not been placed
yet, "manual" were dragged by the artist, "auto" were snapped onto the
chart's corner. Only enabled, placed (manual / auto) points go into the
calibration. No Qt.
"""
from __future__ import annotations

import copy
from typing import Any

import numpy as np

from rexjaw.core.commands import Command, SetData

KEY = "dgrid"
STATUSES = ("released", "manual", "auto")


def all_matrices(project) -> dict:
    return (project.extra or {}).get(KEY, {})


def matrix(project, cam_id: str, frame: int) -> dict | None:
    m = all_matrices(project).get(cam_id, {}).get("frames", {}).get(str(int(frame)))
    return copy.deepcopy(m) if m is not None else None


def set_cmd(project, cam_id: str, frame: int, m: dict | None, label: str = "Edit distortion matrix") -> Command:
    extra = copy.deepcopy(project.extra or {})
    cams = extra.setdefault(KEY, {})
    frames = cams.setdefault(cam_id, {}).setdefault("frames", {})
    if m is None:
        frames.pop(str(int(frame)), None)
    else:
        frames[str(int(frame))] = _clean(m)
    return SetData(project.id, "extra", extra, label)


def _clean(m: dict) -> dict:
    n = m["cols"] * m["rows"]
    return {"cols": int(m["cols"]), "rows": int(m["rows"]),
            "pts": np.asarray(m["pts"], float).reshape(n, 2).tolist(),
            "status": list(m["status"])[:n], "enabled": [bool(e) for e in m["enabled"]][:n],
            **({"fit": True} if m.get("fit") else {})}


def regular(cols: int, rows: int, w: float, h: float, margin: float = 0.1) -> dict:
    """Reset Distortion Grid: a regular matrix over the image."""
    xs = np.linspace(w * margin, w * (1 - margin), cols)
    ys = np.linspace(h * margin, h * (1 - margin), rows)
    gx, gy = np.meshgrid(xs, ys)
    n = cols * rows
    return {"cols": cols, "rows": rows, "pts": np.stack([gx.ravel(), gy.ravel()], 1).tolist(),
            "status": ["released"] * n, "enabled": [True] * n}


SMALL = 4          # points a side of the start grid: three squares


def small(w: float, h: float) -> dict:
    """The start grid: three by three squares in the middle of the image. It is
    moved and its corners are pulled onto a few squares of the chart (`fit`),
    then rows and columns are added outwards."""
    step = 0.06 * min(w, h)
    k = (np.arange(SMALL) - (SMALL - 1) / 2) * step
    gx, gy = np.meshgrid(w / 2 + k, h / 2 + k)
    n = SMALL * SMALL
    return {"cols": SMALL, "rows": SMALL, "pts": np.stack([gx.ravel(), gy.ravel()], 1).tolist(),
            "status": ["released"] * n, "enabled": [True] * n, "fit": True}


def corners(m: dict) -> list[int]:
    """Indices of the outer corners: top left, top right, bottom right, bottom left."""
    c, r = int(m["cols"]), int(m["rows"])
    return [0, c - 1, c * r - 1, c * (r - 1)]


def outline(m: dict) -> np.ndarray:
    return np.asarray(m["pts"], float)[corners(m)]


def inside(m: dict, xy) -> bool:
    import cv2

    return cv2.pointPolygonTest(outline(m).astype(np.float32).reshape(-1, 1, 2),
                                (float(xy[0]), float(xy[1])), False) >= 0


def set_corner(m: dict, k: int, xy) -> dict:
    """Pull outer corner `k` (of corners()) to `xy`; the others stay and the grid
    between them follows in perspective. On the start grid the points in between
    are laid out evenly again. Every point that moved counts as not placed."""
    import cv2

    src = outline(m)
    dst = src.copy()
    dst[k] = xy
    P = np.asarray(m["pts"], float)
    if m.get("fit"):
        c, r = m["cols"] - 1, m["rows"] - 1
        src = np.array([[0, 0], [c, 0], [c, r], [0, r]], float)
        gx, gy = np.meshgrid(np.arange(c + 1), np.arange(r + 1))
        P = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    side = np.roll(dst, -1, 0) - dst
    nxt = np.roll(side, -1, 0)
    turn = (side[:, 0] * nxt[:, 1] - side[:, 1] * nxt[:, 0]).tolist()
    if min(turn) <= 1e-6 < max(turn) or max(abs(t) for t in turn) < 1e-6:
        if not m.get("fit"):
            return m                                    # folded over itself: no such view of a chart
        # the start grid on its way: the next corner is not on the chart yet
        u, v = (P / (c, r)).T[:, :, None]
        out = copy.deepcopy(m)
        out["pts"] = ((1 - u) * (1 - v) * dst[0] + u * (1 - v) * dst[1] + u * v * dst[2] + (1 - u) * v * dst[3]).tolist()
        out["status"] = ["released"] * len(P)
        return out
    H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    Q = cv2.perspectiveTransform(P.reshape(-1, 1, 2), H).reshape(-1, 2)
    out = copy.deepcopy(m)
    out["pts"] = Q.tolist()
    out["status"] = ["released"] * len(Q)
    return out


def shift(m: dict, dx: float, dy: float) -> dict:
    """The whole grid moved; its points are no longer on their corners."""
    out = copy.deepcopy(m)
    out["pts"] = (np.asarray(m["pts"], float) + (dx, dy)).tolist()
    out["status"] = ["released"] * len(out["pts"])
    return out


def grid(m: dict) -> np.ndarray:
    return np.asarray(m["pts"], float).reshape(m["rows"], m["cols"], 2)


def _arr(m: dict, key: str) -> np.ndarray:
    return np.asarray(m[key], dtype=object if key == "status" else bool).reshape(m["rows"], m["cols"])


def _pack(P: np.ndarray, S: np.ndarray, E: np.ndarray) -> dict:
    r, c = P.shape[:2]
    return {"cols": c, "rows": r, "pts": P.reshape(-1, 2).tolist(), "status": [str(s) for s in S.ravel()],
            "enabled": [bool(e) for e in E.ravel()]}


def add_side(m: dict, side: str) -> dict:
    """Add Points: one more column (left / right) or row (top / bottom),
    continued from the nearest ones."""
    P, S, E = grid(m), _arr(m, "status"), _arr(m, "enabled")

    def after(a, b, c, placed) -> np.ndarray:
        """The line after a, b, c (a outermost): where all three sit on the chart it
        follows how the spacing changes (perspective, lens bend)."""
        line = 2 * a - b
        if c is not None:
            line[placed] = (3 * a - 3 * b + c)[placed]
        return line

    on = S != "released"
    if side in ("left", "right"):
        if P.shape[1] < 2:
            return m
        i = (0, 1, 2) if side == "left" else (-1, -2, -3)
        three = P.shape[1] > 2
        new = after(P[:, i[0]], P[:, i[1]], P[:, i[2]] if three else None,
                    on[:, list(i)].all(1) if three else None)[:, None]
        nS, nE = np.full((P.shape[0], 1), "released", object), np.ones((P.shape[0], 1), bool)
        P = np.concatenate([new, P] if side == "left" else [P, new], 1)
        S = np.concatenate([nS, S] if side == "left" else [S, nS], 1)
        E = np.concatenate([nE, E] if side == "left" else [E, nE], 1)
    else:
        if P.shape[0] < 2:
            return m
        i = (0, 1, 2) if side == "top" else (-1, -2, -3)
        three = P.shape[0] > 2
        new = after(P[i[0]], P[i[1]], P[i[2]] if three else None, on[list(i)].all(0) if three else None)[None]
        nS, nE = np.full((1, P.shape[1]), "released", object), np.ones((1, P.shape[1]), bool)
        P = np.concatenate([new, P] if side == "top" else [P, new], 0)
        S = np.concatenate([nS, S] if side == "top" else [S, nS], 0)
        E = np.concatenate([nE, E] if side == "top" else [E, nE], 0)
    return _pack(P, S, E)


def delete_side(m: dict, side: str) -> dict:
    """Delete Points: the outer column or row."""
    P, S, E = grid(m), _arr(m, "status"), _arr(m, "enabled")
    sl = {"left": (slice(None), slice(1, None)), "right": (slice(None), slice(None, -1)),
          "top": (slice(1, None), slice(None)), "bottom": (slice(None, -1), slice(None))}[side]
    if (side in ("left", "right") and P.shape[1] <= 2) or (side in ("top", "bottom") and P.shape[0] <= 2):
        return m
    return _pack(P[sl], S[sl], E[sl])


def set_status(m: dict, idx, status: str) -> dict:
    m = copy.deepcopy(m)
    for i in idx:
        m["status"][i] = status
    return m


def set_enabled(m: dict, idx, on: bool) -> dict:
    m = copy.deepcopy(m)
    for i in idx:
        m["enabled"][i] = bool(on)
    return m


def move(m: dict, i: int, xy) -> dict:
    m = copy.deepcopy(m)
    m["pts"][i] = [float(xy[0]), float(xy[1])]
    m["status"][i] = "manual"
    return m


def transform(m: dict, idx, dx=0.0, dy=0.0, s=1.0, r=0.0) -> dict:
    """Transform Matrix Points: move, scale and rotate points about their centre."""
    m = copy.deepcopy(m)
    idx = list(idx) or list(range(len(m["pts"])))
    P = np.asarray(m["pts"], float)
    c = P[idx].mean(0)
    a = np.radians(r)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * s
    P[idx] = (P[idx] - c) @ R.T + c + (dx, dy)
    m["pts"] = P.tolist()
    return m


def spacing(m: dict) -> float:
    P = grid(m)
    d = []
    if P.shape[1] > 1:
        d.append(np.linalg.norm(np.diff(P, axis=1), axis=2).ravel())
    if P.shape[0] > 1:
        d.append(np.linalg.norm(np.diff(P, axis=0), axis=2).ravel())
    return float(np.median(np.concatenate(d))) if d else 20.0


def _on_corner(g: np.ndarray, q, r: float) -> bool:
    """Is there a chart corner at `q`? Round a corner (squares meeting, lines
    crossing) the brightness is the same on opposite sides and changes on the
    way; round an edge it is not the same, on a flat spot nothing changes."""
    a = np.arange(32) * (2 * np.pi / 32)
    x = np.clip(np.round(q[0] - 0.5 + r * np.cos(a)).astype(int), 0, g.shape[1] - 1)
    y = np.clip(np.round(q[1] - 0.5 + r * np.sin(a)).astype(int), 0, g.shape[0] - 1)
    v = g[y, x].astype(float)
    if v.std() < 4.0:
        return False
    even, odd = (v[:16] + v[16:]) / 2, (v[:16] - v[16:]) / 2
    return bool(even.std() > 1.5 * np.sqrt(np.mean(odd ** 2)))


def local_spacing(m: dict) -> np.ndarray:
    """Distance of every matrix point to its neighbours: on a chart seen at an
    angle the far squares are much smaller than the near ones."""
    P = grid(m)
    D = np.full((4, *P.shape[:2]), np.nan)
    a, b = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=2), np.linalg.norm(P[1:] - P[:-1], axis=2)
    D[0, :, 1:], D[1, :, :-1], D[2, 1:], D[3, :-1] = a, a, b, b
    return np.nanmedian(D, 0).ravel()


def snap(m: dict, img: np.ndarray, idx=None, noise: float = 0.2) -> tuple[dict, int]:
    """Snap: move matrix points onto the chart corner nearest to them
    (sub-pixel corner refinement). A point that would move further than
    `noise` times the spacing of the matrix there, or lands where there is no corner, is
    left where it is. Returns the matrix and how many points snapped."""
    import cv2

    from rexjaw.core.lens.calib_grid import to_gray8

    m = copy.deepcopy(m)
    g = to_gray8(img)
    sp = local_spacing(m)
    win = np.clip(sp * 0.3, 3, 25).astype(int)
    idx = list(range(len(m["pts"]))) if idx is None else list(idx)
    h, w = g.shape[:2]
    idx = [i for i in idx if m["enabled"][i] and 1 <= m["pts"][i][0] < w - 1 and 1 <= m["pts"][i][1] < h - 1]
    if not idx:
        return m, 0
    P = np.asarray([m["pts"][i] for i in idx], np.float32).reshape(-1, 1, 2) - 0.5
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.01)
    try:
        Q = np.zeros((len(idx), 2))
        for n in set(win[idx].tolist()):
            at = win[idx] == n
            Q[at] = cv2.cornerSubPix(g, P[at].copy(), (n, n), (-1, -1), crit).reshape(-1, 2) + 0.5
    except cv2.error:
        return m, 0
    n = 0
    for i, q, p0 in zip(idx, Q, P.reshape(-1, 2) + 0.5):
        if not (0 <= q[0] < w and 0 <= q[1] < h) or np.linalg.norm(q - p0) > max(1.0, noise * sp[i] * 2.5):
            continue
        if not _on_corner(g, q, max(3.0, 0.2 * sp[i])):
            continue
        m["pts"][i] = [float(q[0]), float(q[1])]
        m["status"][i] = "auto"
        n += 1
    return m, n


GROW_LIMIT = 60        # rows or columns


def grow(m: dict, img: np.ndarray, noise: float = 0.2) -> dict:
    """Grow the grid over the whole chart: rows and columns are added on every
    side for as long as at least three of their points (and a quarter of them)
    land on corners. Where the chart runs out of the image the grid goes on past
    the border, up to the first line that lies outside altogether. Points where
    the chart is covered or outside the image stay unplaced and are not used by
    the calibration."""
    from rexjaw.core.lens.calib_grid import to_gray8

    img = to_gray8(img)                                      # (once, not for every row)
    h, w = img.shape[:2]
    sides = ["right", "bottom", "left", "top"]
    todo, before = list(sides), m
    while todo:
        for side in list(todo):
            m2, new, n = _next_line(m, side)
            seen = [i for i in new if 0 <= m2["pts"][i][0] < w and 0 <= m2["pts"][i][1] < h]
            hit = 0
            if len(seen) >= min(3, n) and max(m2["cols"], m2["rows"]) <= GROW_LIMIT:
                m2, hit = snap(m2, img, seen, noise)
            if hit < max(min(3, n), 0.25 * n):
                todo.remove(side)
            else:
                m = m2
        if not todo and m is not before:       # a side that stopped early may go on now
            todo, before = list(sides), m
    return _past_border(m, img, noise)


def _next_line(m: dict, side: str) -> tuple[dict, list[int], int]:
    """One more row or column: the matrix, the new points, and how many."""
    m2 = add_side(m, side)
    new = [i for i, s in enumerate(m2["status"]) if s == "released" and _outer(m2, i, side)]
    return m2, new, m2["rows"] if side in ("left", "right") else m2["cols"]


def _past_border(m: dict, img: np.ndarray, noise: float) -> dict:
    """Go on over the image border on the sides where the chart does: a line is
    added while the one before it still reaches into the image and no point of
    it well inside the image misses its corner (there the chart has ended)."""
    h, w = img.shape[:2]
    m = settle(m, w, h)
    todo = ["right", "bottom", "left", "top"]
    while todo and max(m["cols"], m["rows"]) < GROW_LIMIT:
        for side in list(todo):
            last = np.array([m["pts"][i] for i in range(len(m["pts"])) if _outer(m, i, side)])
            if not ((last >= 0) & (last < (w, h))).all(1).any():
                todo.remove(side)                            # the last line is outside already
                continue
            m2, new, _n = _next_line(m, side)
            m2 = settle(m2, w, h)
            m2, _hit = snap(m2, img, new, noise)
            P, edge = np.array(m2["pts"]), 0.4 * local_spacing(m2)
            missed = [i for i in new if m2["status"][i] == "released"
                      and edge[i] < P[i][0] < w - edge[i] and edge[i] < P[i][1] < h - edge[i]]
            if missed:
                todo.remove(side)
            else:
                m = m2
    return m


def settle(m: dict, w: int, h: int) -> dict:
    """Put the points that are not placed where the chart has them, also far
    outside the image: a flat chart seen through a radial lens is fitted to the
    placed points. Unchanged where that does not fit."""
    from scipy.optimize import least_squares

    P, on = grid(m), _arr(m, "status") != "released"
    if on.sum() < 12 or on.all() or min(on.any(0).sum(), on.any(1).sum()) < 3:
        return m
    jj, ii = np.indices(on.shape)
    G = np.stack([ii, jj], -1) - np.array([ii[on].mean(), jj[on].mean()])
    G = G / max(1.0, np.abs(G[on]).max())
    c, r = np.array([w, h]) / 2.0, np.hypot(w, h) / 2.0
    Q = (P - c) / r                                          # plate, 1 at the image corners

    def flat(q, k1, k2):
        r2 = (q ** 2).sum(-1, keepdims=True)
        return q * (1 + k1 * r2 + k2 * r2 * r2)

    def chart(x, g):
        d = 1 + g @ x[6:8]
        return np.stack([(g @ x[0:2] + x[2]) / d, (g @ x[3:5] + x[5]) / d], -1)

    g, q = G[on], Q[on]
    A = np.c_[g, np.ones(len(g))]
    sx, sy = (np.linalg.lstsq(A, q[:, k], rcond=None)[0] for k in (0, 1))
    sol = least_squares(lambda x: (flat(q, x[8], x[9]) - chart(x, g)).ravel(),
                        np.r_[sx, sy, 0, 0, 0, 0], loss="soft_l1", f_scale=1.0 / r, x_scale="jac", max_nfev=200)
    x = sol.x
    if np.median(np.linalg.norm(flat(q, x[8], x[9]) - chart(x, g), axis=1)) * r > 0.05 * spacing(m):
        return m
    g = G[~on]
    d = 1 + g @ x[6:8]
    ideal = np.full((len(g), 2), np.nan)
    ideal[d > 0.05] = chart(x, g[d > 0.05])                  # (behind the horizon there is no chart)
    R = np.linalg.norm(ideal, axis=1)
    s = np.linspace(0, 4, 4001)                              # radius on the plate for a radius on the flat chart
    f = s * (1 + x[8] * s ** 2 + x[9] * s ** 4)
    end = int(np.argmax(np.diff(f) <= 0)) if (np.diff(f) <= 0).any() else len(s) - 1
    ok = np.isfinite(R) & (R < f[end])
    new = P[~on].copy()
    new[ok] = c + r * ideal[ok] * (np.interp(R[ok], f[:end + 1], s[:end + 1]) / np.maximum(R[ok], 1e-9))[:, None]
    P = P.copy()
    P[~on] = new
    return {**m, "pts": P.reshape(-1, 2).tolist()}


def _outer(m: dict, i: int, side: str) -> bool:
    j, k = divmod(i, m["cols"])
    return {"left": k == 0, "right": k == m["cols"] - 1, "top": j == 0, "bottom": j == m["rows"] - 1}[side]


def find(img: np.ndarray, noise: float = 0.2) -> dict | None:
    """Find a checkerboard without knowing its size, also when it runs out of
    the image, and lay the grid over all of it. None when there is no chart.

    On a chart that is cut off OpenCV's detector may leave a whole row out, so
    only single squares of what it finds are taken, and grown from there."""
    import cv2

    from rexjaw.core.lens.calib_grid import detect_any, to_gray8

    g = to_gray8(img)
    even = cv2.createCLAHE(4.0, (8, 8)).apply(g)            # dim, flat or unevenly lit charts
    half = cv2.resize(even, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)      # soft or grainy ones
    best = None
    for pic, scale in ((g, 1.0), (even, 1.0), (half, 2.0)):
        det = detect_any(pic)
        for cell in _cells(grid(from_detection(det)), pic)[:4] if det is not None else ():
            m, n = snap(_pack(cell * scale, np.full((2, 2), "released", object), np.ones((2, 2), bool)), g, None, noise)
            if n < 4:
                continue
            m = grow(m, g, noise)
            if min(m["cols"], m["rows"]) >= 3 and m["status"].count("auto") >= 12 and alternating(m, g) > 0.9 \
                    and (best is None or m["status"].count("auto") > best["status"].count("auto")):
                best = m
        if best is not None:
            break
    return best


def _cells(P: np.ndarray, g: np.ndarray) -> list[np.ndarray]:
    """The single chart squares among the meshes of a detected grid, most regular
    first, each turned so that its columns run left to right and its rows down."""
    out = []
    for j in range(P.shape[0] - 1):
        for i in range(P.shape[1] - 1):
            Q = P[j:j + 2, i:i + 2]
            a, b = Q[0, 1] - Q[0, 0], Q[1, 0] - Q[0, 0]
            step = min(np.linalg.norm(a), np.linalg.norm(b))
            skew = float(np.linalg.norm(Q[1, 1] - Q[0, 1] - b)) / max(float(step), 1e-6)
            if step < 8 or skew > 0.35:
                continue
            mid = [(Q[0, 0] + Q[0, 1]) / 2, (Q[1, 0] + Q[1, 1]) / 2, (Q[0, 0] + Q[1, 0]) / 2, (Q[0, 1] + Q[1, 1]) / 2,
                   Q.mean((0, 1))]
            if any(_on_corner(g, q, max(3.0, 0.2 * step)) for q in mid):
                continue                                         # it spans more than one square
            if a[0] * b[1] - a[1] * b[0] < 0:
                Q = Q[:, ::-1]
            turn = max(range(4), key=lambda k: float((np.rot90(Q, k)[0, 1] - np.rot90(Q, k)[0, 0])[0]))
            out.append((skew, len(out), np.rot90(Q, turn).copy()))
    return [q for _s, _n, q in sorted(out, key=lambda c: c[:2])]


def alternating(m: dict, img: np.ndarray) -> float:
    """Share of neighbouring grid squares that change between dark and light
    (1 = the grid sits on every corner of a checkerboard, none left out)."""
    from rexjaw.core.lens.calib_grid import to_gray8

    g = to_gray8(img).astype(float)
    P, on = grid(m), _arr(m, "status") != "released"
    full = on[1:, 1:] & on[:-1, :-1] & on[1:, :-1] & on[:-1, 1:]
    c = (P[1:, 1:] + P[:-1, :-1] + P[1:, :-1] + P[:-1, 1:]) / 4
    x = np.clip(c[..., 0].astype(int), 0, g.shape[1] - 1)
    y = np.clip(c[..., 1].astype(int), 0, g.shape[0] - 1)
    v = g[y, x]
    sign = np.indices(v.shape).sum(0) % 2 * 2 - 1
    pairs = [((v[1:] - v[:-1]) * sign[1:])[full[1:] & full[:-1]], ((v[:, 1:] - v[:, :-1]) * sign[:, 1:])[full[:, 1:] & full[:, :-1]]]
    d = np.concatenate(pairs)
    return float(max((d > 8).mean(), (d < -8).mean())) if len(d) else 0.0


def from_detection(det) -> dict:
    """A matrix from a found chart (GridDetection): every corner placed (auto)."""
    c, r = det.pattern
    P = np.full((r, c, 2), np.nan)
    for (bx, by), xy in zip(np.asarray(det.board, float), np.asarray(det.corners, float)):
        P[int(round(by)), int(round(bx))] = xy
    S = np.where(np.isnan(P[..., 0]), "released", "auto").astype(object)
    P = np.nan_to_num(P)
    return _pack(P, S, np.ones((r, c), bool))


def to_detection(m: dict, frame: int):
    """The placed, enabled points as a GridDetection for the calibration."""
    from rexjaw.core.lens.calib_grid import GridDetection

    P = grid(m)
    S, E = _arr(m, "status"), _arr(m, "enabled")
    ok = (S != "released") & E
    jj, ii = np.nonzero(ok)
    if len(ii) < 6:
        return None
    return GridDetection(int(frame), (m["cols"], m["rows"]), P[jj, ii].astype(np.float64),
                         np.stack([ii, jj], 1).astype(np.float64))


def distorted_regular(m: dict, model, params, ctx) -> dict:
    """Smart Reset Matrix: the matrix's corner points placed through the
    current lens distortion (a straight chart seen through the lens)."""
    P = grid(m).reshape(-1, 2)
    c0, c1 = P[0], P[-1]
    r, c = m["rows"], m["cols"]
    xs = np.linspace(c0[0], c1[0], c)
    ys = np.linspace(c0[1], c1[1], r)
    gx, gy = np.meshgrid(xs, ys)
    flat = np.stack([gx.ravel(), gy.ravel()], 1)
    D = model.distort(flat, params, ctx)
    out = _pack(np.asarray(D, float).reshape(r, c, 2), np.full((r, c), "released", object),
                np.asarray(m["enabled"], bool).reshape(r, c))
    return out


def from_stmap(st: np.ndarray, cols: int, rows: int, margin: float = 0.05) -> dict:
    """Convert stMap Image File to Matrix: an ST map gives, for every pixel of
    the undistorted image, where to read the distorted plate. The matrix is a
    regular grid in the undistorted image, placed where the map sends it."""
    h, w = st.shape[:2]
    xs = np.linspace(w * margin, w * (1 - margin), cols)
    ys = np.linspace(h * margin, h * (1 - margin), rows)
    out = np.zeros((rows, cols, 2))
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            s, t = st[min(h - 1, int(y)), min(w - 1, int(x)), :2]
            out[j, i] = (float(s) * w, (1.0 - float(t)) * h)
    return _pack(out, np.full((rows, cols), "auto", object), np.ones((rows, cols), bool))


def nearest(m: dict, xy, radius: float) -> int | None:
    P = np.asarray(m["pts"], float)
    d = np.linalg.norm(P - np.asarray(xy, float), axis=1)
    i = int(np.argmin(d))
    return i if d[i] <= radius else None


def to_points_cmds(project, cam, group, m: dict, frame: int, prefix: str = "matrix") -> tuple[list[Command], list]:
    """Create Regular Points from Matrix: a 2D point (key at the frame) for
    every placed, enabled matrix point."""
    from rexjaw.core.commands import AddNode
    from rexjaw.core.scene import Point, Track2D

    taken = {p.name for p in project.points()}
    cmds, made = [], []
    for k, (xy, s, e) in enumerate(zip(m["pts"], m["status"], m["enabled"])):
        if s == "released" or not e:
            continue
        name = f"{prefix}_{k // m['cols']:02d}_{k % m['cols']:02d}"
        while name in taken:
            name += "_"
        taken.add(name)
        p = Point(name=name)
        p.tracks[cam.id] = Track2D(np.array([frame]), np.array([xy], float), np.array([True]), np.array([True]))
        cmds.append(AddNode(p, group.id))
        made.append(p)
    return cmds, made


def summary(m: dict | None) -> dict[str, Any]:
    if m is None:
        return {"points": 0}
    st = list(m["status"])
    return {"points": len(st), "auto": st.count("auto"), "manual": st.count("manual"),
            "released": st.count("released"), "disabled": sum(1 for e in m["enabled"] if not e)}
