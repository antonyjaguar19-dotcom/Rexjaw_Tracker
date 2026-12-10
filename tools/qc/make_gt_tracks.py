"""Ground-truth 2D tracks for a QC shot: scene vertices (box corners) and points
on the scene's surfaces projected into every frame with the true camera, lens
distortion and rolling shutter, kept where visible (inside the plate, in front
of the camera and not hidden behind other geometry). Both tools solve these
same tracks, so the comparison measures the solvers, not the trackers.

    python tools/qc/make_gt_tracks.py SHOT_DIR [--noise 0.1] [--points 150]

gt_tracks.json  id -> [[frame, x, y], ...]   (pixels, top-left origin, y down)
gt_points.json  id -> true world position (Blender metres)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from gtlib import GT  # noqa: E402
from shots import H, W  # noqa: E402

MARGIN = 20
MIN_FRAMES = 12


def box_corners(b):
    c, half, a = np.array(b["center"]), np.array(b["size"]) / 2, math.radians(b["rot_z"])
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                out.append(c + R @ (half * [sx, sy, sz]))
    return out


def surface_samples(gt: GT, rng, n_per_box=10, n_ground=140, n_wall=70):
    pts = []
    for b in gt.j["boxes"]:
        c, half, a = np.array(b["center"]), np.array(b["size"]) / 2, math.radians(b["rot_z"])
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        for _ in range(n_per_box):
            ax = rng.integers(0, 3)
            q = rng.uniform(-0.9, 0.9, 3) * half
            q[ax] = half[ax] * rng.choice([-1, 1])
            if ax == 2 and q[2] < 0:          # bottom face sits on the ground
                q[2] = half[2]
            pts.append(c + R @ q)
    for _ in range(n_ground):
        pts.append(np.array([rng.uniform(-9, 9), rng.uniform(-8, 6.9), 0.0]))
    for _ in range(n_wall):
        pts.append(np.array([rng.uniform(-11, 11), 7.0, rng.uniform(0.2, 4.8)]))
    for _ in range(n_wall // 2):
        pts.append(np.array([-9.0, rng.uniform(-6.5, 6.5), rng.uniform(0.2, 4.8)]))
    return pts


def visible_track(gt: GT, X):
    rows = []
    for f in gt.frames:
        q = gt.project(f, X)[0]
        if not np.isfinite(q[0]) or not (MARGIN < q[0] < W - MARGIN and MARGIN < q[1] < H - MARGIN):
            rows.append(None)
            continue
        cam = gt.matrix(f)[:3, 3]
        d = X - cam
        dist = np.linalg.norm(d)
        hit = gt.raycast(cam, d / dist)
        if hit is None or np.linalg.norm(hit - cam) < dist - max(0.003, 2e-4 * dist):
            rows.append(None)
            continue
        rows.append((f, float(q[0]), float(q[1])))
    # longest contiguous visible run
    best, cur = [], []
    for r in rows + [None]:
        if r is None:
            if len(cur) > len(best):
                best = cur
            cur = []
        else:
            cur.append(r)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shot_dir")
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--points", type=int, default=150)
    a = ap.parse_args()
    d = Path(a.shot_dir)
    gt = GT(d)
    rng = np.random.default_rng(11)
    cands = []
    for i, b in enumerate(gt.j["boxes"]):
        for k, X in enumerate(box_corners(b)):
            cands.append((f"v{i}_{k}", X))
    for k, X in enumerate(surface_samples(gt, rng)):
        cands.append((f"s{k:03d}", X))
    tracks = []
    for pid, X in cands:
        tr = visible_track(gt, X)
        if len(tr) >= MIN_FRAMES:
            tracks.append((pid, X, tr))
    # keep every vertex track, then the longest surface tracks, spread in 3D
    verts = [t for t in tracks if t[0].startswith("v")]
    rest = sorted((t for t in tracks if not t[0].startswith("v")), key=lambda t: -len(t[2]))
    chosen = list(verts)
    for t in rest:
        if len(chosen) >= a.points:
            break
        if all(np.linalg.norm(t[1] - c[1]) > 0.6 for c in chosen):
            chosen.append(t)
    noise = np.random.default_rng(5)
    out_t, out_p = {}, {}
    for pid, X, tr in chosen:
        e = noise.normal(0, a.noise, (len(tr), 2)) if a.noise > 0 else np.zeros((len(tr), 2))
        out_t[pid] = [[f, round(x + ex, 4), round(y + ey, 4)] for (f, x, y), (ex, ey) in zip(tr, e)]
        out_p[pid] = [float(v) for v in X]
    (d / "gt_tracks.json").write_text(json.dumps(out_t))
    (d / "gt_points.json").write_text(json.dumps(out_p, indent=1))
    lens = [len(v) for v in out_t.values()]
    print(f"{d.name}: {len(out_t)} tracks ({len(verts)} box corners), frames per track median "
          f"{int(np.median(lens))}, noise {a.noise} px")


if __name__ == "__main__":
    main()
