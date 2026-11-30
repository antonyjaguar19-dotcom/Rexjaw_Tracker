"""Classic multi-view geometry used to start a solve: relative pose from an
essential matrix (or a homography for flat scenes), triangulation, resection
(PnP) and rotation-only registration for tripod shots.

Camera convention conversion: OpenCV cameras look down +Z with y down, ours
look down -Z with y up, so ``X_cv = D @ X_cam`` with ``D = diag(1, -1, -1)``.
A pose here is (R, C): camera-to-world rotation and camera centre.
"""
from __future__ import annotations

import cv2
import numpy as np

D = np.diag([1.0, -1.0, -1.0])


def to_cv(R, C):
    Rcv = D @ R.T
    return Rcv, -Rcv @ C


def from_cv(Rcv, tcv):
    R = Rcv.T @ D
    C = -Rcv.T @ np.asarray(tcv, np.float64).reshape(3)
    return R, C


def K_of(intr):
    fx, fy, cx, cy = intr
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def normalize(uv, intr):
    fx, fy, cx, cy = intr
    return np.stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy], 1)


def rays(uv, intr):
    """Unit view rays in our camera space (looking down -Z)."""
    n = normalize(uv, intr)
    d = np.stack([n[:, 0], -n[:, 1], -np.ones(len(n))], 1)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def project(R, C, intr, X):
    xc = (np.asarray(X) - C) @ R
    z = -xc[:, 2]
    fx, fy, cx, cy = intr
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.stack([cx + fx * xc[:, 0] / z, cy - fy * xc[:, 1] / z], 1), z


def triangulate(poses, intrs, uvs):
    """Linear (DLT) triangulation of one point seen in several views.
    Returns X (3,) or None."""
    A = []
    for (R, C), intr, uv in zip(poses, intrs, uvs):
        Rcv, t = to_cv(R, C)
        P = K_of(intr) @ np.hstack([Rcv, t[:, None]])
        A.append(uv[0] * P[2] - P[0])
        A.append(uv[1] * P[2] - P[1])
    A = np.asarray(A)
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-300)
    _, _, vt = np.linalg.svd(A)
    Xh = vt[-1]
    if abs(Xh[3]) < 1e-12:
        return None
    return Xh[:3] / Xh[3]


def refine_point(X, poses, intrs, uvs, iterations=5):
    """Gauss-Newton refinement of one point with the cameras held."""
    X = np.array(X, np.float64)
    for _ in range(iterations):
        Js, rs = [], []
        for (R, C), intr, uv in zip(poses, intrs, uvs):
            p, z = project(R, C, intr, X[None])
            if z[0] <= 0:
                return X
            rs.append(p[0] - uv)
            h = 1e-6 * max(1.0, np.linalg.norm(X - C))
            J = np.zeros((2, 3))
            for k in range(3):
                Xp = X.copy()
                Xp[k] += h
                J[:, k] = (project(R, C, intr, Xp[None])[0][0] - p[0]) / h
            Js.append(J)
        J = np.vstack(Js)
        r = np.concatenate(rs)
        try:
            dx = np.linalg.lstsq(J, -r, rcond=None)[0]
        except np.linalg.LinAlgError:
            break
        X = X + dx
        if np.linalg.norm(dx) < 1e-10 * max(1.0, np.linalg.norm(X)):
            break
    return X


def ray_angle_deg(X, centres):
    """Largest angle (degrees) between the rays from the centres to X."""
    d = np.asarray(centres) - X
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)
    c = np.clip(d @ d.T, -1, 1)
    return float(np.degrees(np.arccos(c.min())))


def relative_pose_candidates(n1, n2, thresh, with_h=True):
    """Candidate relative poses (R, t) (OpenCV, camera 2 from camera 1) for
    normalized coordinates n1, n2. Includes homography decompositions."""
    out = []
    if len(n1) < 5:
        return out, None
    E, mask = cv2.findEssentialMat(n1, n2, np.eye(3), method=cv2.RANSAC, prob=0.999,
                                   threshold=thresh)
    if E is not None and E.shape == (3, 3) and mask is not None:
        _, R, t, m2 = cv2.recoverPose(E, n1, n2, np.eye(3), mask=mask.copy())
        out.append((R, t.reshape(3)))
        inl = mask.reshape(-1).astype(bool)
    else:
        inl = np.ones(len(n1), bool)
    if not with_h:
        return out, inl
    H, hm = cv2.findHomography(n1, n2, cv2.RANSAC, thresh, maxIters=500, confidence=0.995)
    if H is not None and hm is not None and hm.sum() >= 0.8 * max(1, inl.sum()):
        n_sol, Rs, ts, _ = cv2.decomposeHomographyMat(H, np.eye(3))
        for R, t in zip(Rs, ts):
            if np.linalg.norm(t) > 1e-9:
                out.append((R, t.reshape(3) / np.linalg.norm(t)))
    return out, inl


def two_view(uv1, uv2, intr1, intr2, px_thresh=1.5, with_h=True, all_candidates=False):
    """Best two-view reconstruction. Returns (Rcv, tcv, X (n,3) in camera-1
    OpenCV space, good mask, median angle deg) or None."""
    n1, n2 = normalize(uv1, intr1), normalize(uv2, intr2)
    f = 0.5 * (intr1[0] + intr2[0])
    cands, _ = relative_pose_candidates(n1, n2, px_thresh / f, with_h)
    best = None
    found = []
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    for R, t in cands:
        P2 = np.hstack([R, t[:, None]])
        Xh = cv2.triangulatePoints(P1, P2, n1.T.astype(np.float64), n2.T.astype(np.float64))
        X = (Xh[:3] / Xh[3]).T
        z1 = X[:, 2]
        X2 = X @ R.T + t
        z2 = X2[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            e1 = np.linalg.norm(X[:, :2] / z1[:, None] - n1, axis=1) * f
            e2 = np.linalg.norm(X2[:, :2] / z2[:, None] - n2, axis=1) * f
        c2 = -R.T @ t
        d1 = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-300)
        d2 = X - c2
        d2 = d2 / np.maximum(np.linalg.norm(d2, axis=1, keepdims=True), 1e-300)
        ang = np.degrees(np.arccos(np.clip((d1 * d2).sum(1), -1, 1)))
        good = (z1 > 0) & (z2 > 0) & (e1 < 4 * px_thresh) & (e2 < 4 * px_thresh) & np.isfinite(e1)
        score = good.sum()
        if score < 6:
            continue
        med = float(np.median(ang[good]))
        err = float(np.median(np.r_[e1[good], e2[good]]))
        key = (score, -err)
        found.append((key, R, t, X, good & (ang > 0.25), med))
        if best is None or key > best[0]:
            best = found[-1]
    if best is None:
        return [] if all_candidates else None
    if all_candidates:
        found.sort(key=lambda x: x[0], reverse=True)
        keep = [f for f in found if f[0][0] >= 0.8 * best[0][0]]
        # drop near-duplicates (same rotation)
        out = []
        for f in keep:
            if all(np.linalg.norm(f[1] - o[0]) > 1e-3 for o in out):
                out.append(f[1:])
        return out
    return best[1], best[2], best[3], best[4], best[5]


def pnp(X, uv, intr, guess=None, thresh=4.0):
    """Camera pose (R, C) from 3D-2D matches, or None."""
    if len(X) < 6:
        return None
    K = K_of(intr)
    X = np.ascontiguousarray(X, np.float64)
    uv = np.ascontiguousarray(uv, np.float64)
    ok, rvec, tvec, inl = False, None, None, None
    if guess is not None:
        Rcv, t = to_cv(*guess)
        rvec0, _ = cv2.Rodrigues(Rcv)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, K, None, rvec0.copy(), t.reshape(3, 1).copy(),
                                                 useExtrinsicGuess=True, iterationsCount=200,
                                                 reprojectionError=thresh, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or inl is None or len(inl) < 6:
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X, uv, K, None, iterationsCount=300,
                                                 reprojectionError=thresh, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 6:
        return None
    idx = inl.reshape(-1)
    try:
        rvec, tvec = cv2.solvePnPRefineLM(X[idx], uv[idx], K, None, rvec, tvec)
    except cv2.error:
        pass
    Rcv, _ = cv2.Rodrigues(rvec)
    R, C = from_cv(Rcv, tvec.reshape(3))
    p, z = project(R, C, intr, X)
    if np.median(z) <= 0:
        return None
    e = np.linalg.norm(p - uv, axis=1)
    e[~(z > 0)] = 1e9
    if np.mean(e < 2 * thresh) < 0.5:
        return None
    return R, C


def pnp_error(R, C, intr, X, uv):
    p, z = project(R, C, intr, X)
    e = np.linalg.norm(p - uv, axis=1)
    e[~(z > 0)] = 1e6
    return float(np.median(e))


def kabsch(a, b, w=None):
    """Rotation R minimising sum w |R a_i - b_i|^2 (rows are vectors)."""
    w = np.ones(len(a)) if w is None else w
    Hm = (a * w[:, None]).T @ b
    U, _, Vt = np.linalg.svd(Hm)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1, 1, d]) @ U.T


def rotation_from_rays(cam_rays, world_dirs, iterations=4, thresh_rad=0.004):
    """Camera-to-world rotation with R @ cam_ray ~ world_dir (robust)."""
    w = np.ones(len(cam_rays))
    R = kabsch(cam_rays, world_dirs, w)
    for _ in range(iterations):
        err = np.linalg.norm(cam_rays @ R.T - world_dirs, axis=1)
        s = max(thresh_rad, 3 * np.median(err))
        w = (err < s).astype(float)
        if w.sum() < 3:
            break
        R = kabsch(cam_rays, world_dirs, w)
    return R


def umeyama(src, dst, with_scale=True, w=None):
    """Similarity (s, R, t) with dst ~ s R src + t."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    w = np.ones(len(src)) if w is None else np.asarray(w, np.float64)
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    a, b = src - ms, dst - md
    S = (b * w[:, None]).T @ a
    U, d, Vt = np.linalg.svd(S)
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    var = (w * (a * a).sum(1)).sum()
    s = float(np.trace(np.diag(d) @ E) / var) if with_scale and var > 0 else 1.0
    t = md - s * R @ ms
    return s, R, t
