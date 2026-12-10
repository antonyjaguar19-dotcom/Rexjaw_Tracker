"""Score each tool's result of a QC shot against Blender's ground truth.

    python tools/qc/compare.py SHOTS_ROOT [--tags rexjaw 3de ...]

Per shot and tool: 2D tracking error (against the true projection of each
seed's 3D point), solved camera position / rotation / focal per frame, lens
distortion (as a pixel map error, so focal and distortion trade-offs show),
rolling shutter and the 3D points, after a similarity alignment of the solved
points to the true ones. Writes SHOTS_ROOT/qc_report.json and qc_report.md and
plots per shot.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ldmodel as L  # noqa: E402
from gtlib import GT  # noqa: E402
from shots import FIRST, H, LAST, W  # noqa: E402

FLIPS = {"same axes": np.eye(3), "flip YZ": np.diag([1.0, -1.0, -1.0])}


def stats(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    return dict(n=int(len(v)), median=round(float(np.median(v)), 4), mean=round(float(v.mean()), 4),
                p95=round(float(np.percentile(v, 95)), 4), max=round(float(v.max()), 4))


def umeyama(A, B):
    """s, R, t with B ~ s R A + t."""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    U, S, Vt = np.linalg.svd(b.T @ a / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean()
    return s, R, mb - s * R @ ma


def rot_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def score(gt: GT, seeds: dict, res: dict) -> dict:
    out = {}
    # --- 2D tracking
    errs, lengths, per_pt = [], [], {}
    for pid, rows in res.get("tracks", {}).items():
        sd = seeds.get(pid)
        if sd is None or not rows:
            continue
        X = np.array(sd["world"])
        fr = [int(r[0]) for r in rows]
        xy = np.array([[r[1], r[2]] for r in rows])
        e = []
        for f, p in zip(fr, xy):
            q = gt.project(f, X)[0]
            if np.isfinite(q[0]):
                e.append(float(np.hypot(*(p - q))))
        per_pt[pid] = float(np.median(e)) if e else None
        errs += e
        lengths.append(len(fr))
    good = [v for v in per_pt.values() if v is not None and v < 2.0]
    out["tracking"] = dict(points=len(per_pt), frames_per_point=stats(lengths), error_px=stats(errs),
                           points_median_under_2px=len(good),
                           points_off_feature=sum(1 for v in per_pt.values() if v is not None and v >= 2.0))
    # --- 3D alignment on the solved points
    names = [n for n in res.get("points", {}) if n in seeds]
    if len(names) < 6:
        out["solve"] = dict(ok=False, note=f"only {len(names)} solved points")
        return out
    A = np.array([res["points"][n] for n in names], float)
    B = np.array([seeds[n]["world"] for n in names], float)
    keep = np.ones(len(A), bool)
    for _ in range(4):
        s, R, t = umeyama(A[keep], B[keep])
        perr = np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1)
        keep = perr <= max(3 * np.median(perr), 0.01)
    out["points_3d_cm"] = stats(100 * perr[keep])
    out["points_3d_outliers"] = int((~keep).sum())
    # --- camera per frame
    best = None
    for inv in (False, True):
        for fname, F in FLIPS.items():
            pos, ang = [], []
            for f in range(FIRST, LAST + 1):
                fr = res["frames"].get(str(f))
                if fr is None:
                    continue
                Rc, Cc = np.array(fr["rot"]), np.array(fr["pos"])
                if inv:                      # stored as world-to-camera
                    Rc, Cc = Rc.T, -Rc.T @ Cc
                C = s * R @ Cc + t
                M = gt.matrix(f)
                pos.append(100 * float(np.linalg.norm(C - M[:3, 3])))
                ang.append(rot_deg((R @ Rc @ F).T @ M[:3, :3]))
            if best is None or np.median(pos) + np.median(ang) < np.median(best[1]) + np.median(best[2]):
                best = (fname + (", inverted" if inv else ""), pos, ang)
    out["camera"] = dict(axes=best[0], position_cm=stats(best[1]), rotation_deg=stats(best[2]),
                         per_frame_position_cm=[round(v, 3) for v in best[1]],
                         per_frame_rotation_deg=[round(v, 4) for v in best[2]])
    # --- focal
    fe, fsolved = [], []
    for f in range(FIRST, LAST + 1):
        fr = res["frames"].get(str(f))
        if fr is None:
            continue
        fsolved.append(fr["focal_mm"])
        fe.append(fr["focal_mm"] - gt.lens(f)["focal"])
    out["focal"] = dict(abs_err_mm=stats(np.abs(fe)), rel_err_pct=stats([100 * abs(e) / gt.lens(f)["focal"]
                                                                       for e, f in zip(fe, range(FIRST, LAST + 1))]),
                        per_frame_mm=[round(v, 4) for v in fsolved])
    # --- distortion as a pixel map (undistort a grid with each lens; compare in focal-normalised pixels)
    gx, gy = np.meshgrid(np.linspace(1, W - 1, 33), np.linspace(1, H - 1, 19))
    me = []
    for f in range(FIRST, LAST + 1, 7):
        tl = gt.lens(f)
        c2, c4 = _tool_params(res, f)
        ux, uy = L.undistort_px(gx, gy, c2, c4)
        tx, ty = L.undistort_px(gx, gy, tl["c2"], tl["c4"])
        me.append(float(np.percentile(np.hypot(ux - tx, uy - ty), 95)))
    out["distortion"] = dict(map_err_px_p95_over_frames=stats(me),
                             first_frame=dict(zip(("c2", "c4"), _tool_params(res, FIRST))),
                             truth_first=dict(c2=gt.lens(FIRST)["c2"], c4=gt.lens(FIRST)["c4"]),
                             last_frame=dict(zip(("c2", "c4"), _tool_params(res, LAST))),
                             truth_last=dict(c2=gt.lens(LAST)["c2"], c4=gt.lens(LAST)["c4"]))
    rs = dict(res.get("rolling_shutter") or {})
    if "time_shift" in rs:                # 3DE: seconds, 24 fps plates
        rs["readout_frames"] = round(float(rs["time_shift"]) * 24.0, 4)
    elif "readout" in rs:
        rs["readout_frames"] = round(float(rs["readout"]), 4)
    out["rolling_shutter"] = dict(tool=rs or None, truth_readout_frames=gt.rs)
    out["tool_reported_error_px"] = res.get("average_deviation", (res.get("solve") or {}).get("average_px"))
    return out


def _tool_params(res, f):
    lens = res.get("lens", {})
    p = lens.get("params", {})
    if str(f) in p:                       # per frame (3DE export)
        p = p[str(f)]
    return float(p.get("Distortion - Degree 2", 0.0)), float(p.get("Quartic Distortion - Degree 4", 0.0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--tags", nargs="+", default=["rexjaw", "3de"])
    a = ap.parse_args()
    root = Path(a.root)
    report = {}
    for d in sorted(p for p in root.iterdir() if (p / "seeds.json").exists() or (p / "gt_points.json").exists()):
        gt = GT(d)
        seeds = {s["id"]: s for s in json.loads((d / "seeds.json").read_text())} if (d / "seeds.json").exists() else {}
        if (d / "gt_points.json").exists():
            seeds.update({k: {"id": k, "world": v} for k, v in json.loads((d / "gt_points.json").read_text()).items()})
        report[d.name] = {"title": gt.j["title"]}
        for tag in a.tags:
            f = d / tag / "results.json"
            if f.exists():
                report[d.name][tag] = score(gt, seeds, json.loads(f.read_text()))
    (root / "qc_report.json").write_text(json.dumps(report, indent=1))
    (root / "qc_report.md").write_text(markdown(report, a.tags))
    print((root / "qc_report.md").read_text())


def _g(d, *keys):
    for k in keys:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def markdown(report, tags):
    rows = [("Tracking error median px", ("tracking", "error_px", "median")),
            ("Tracking error p95 px", ("tracking", "error_px", "p95")),
            ("Frames per track (median)", ("tracking", "frames_per_point", "median")),
            ("Tracks off their feature", ("tracking", "points_off_feature")),
            ("Camera position error median cm", ("camera", "position_cm", "median")),
            ("Camera position error max cm", ("camera", "position_cm", "max")),
            ("Camera rotation error median deg", ("camera", "rotation_deg", "median")),
            ("Focal error median mm", ("focal", "abs_err_mm", "median")),
            ("Focal error max mm", ("focal", "abs_err_mm", "max")),
            ("Distortion map error p95 px (median over frames)", ("distortion", "map_err_px_p95_over_frames", "median")),
            ("3D point error median cm", ("points_3d_cm", "median")),
            ("Reported reprojection error px", ("tool_reported_error_px",))]
    out = ["# 3DEqualizer vs RexJaw: QC against Blender ground truth", ""]
    for shot, r in report.items():
        out += [f"## {shot}: {r['title']}", "", "| | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
        for label, keys in rows:
            vals = []
            for t in tags:
                v = _g(r.get(t), *keys)
                vals.append("-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
            out.append(f"| {label} | " + " | ".join(vals) + " |")
        rs = [(t, _g(r.get(t), "rolling_shutter", "tool")) for t in tags]
        if any(_g(r.get(t), "rolling_shutter", "truth_readout_frames") for t in tags):
            out.append("| Rolling shutter (truth "
                       f"{_g(r.get(tags[0]), 'rolling_shutter', 'truth_readout_frames')} frame) | "
                       + " | ".join("-" if not v else f"{v.get('readout_frames')} frame" for _t, v in rs) + " |")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    main()
