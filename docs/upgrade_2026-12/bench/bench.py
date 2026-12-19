"""The benchmark: track a shot from its plate alone, solve it, compare with the truth.

    ..\.venv\Scripts\python.exe bench\bench.py [--app working|exp] [--tracks plate|perfect]
        [--tracker classic|new] [--shots s1_easy ...] [--label text] [--publish]

--app working   imports the working build (read only; nothing is written into it)
--publish       send the numbers and pictures to the dashboard
Results go to bench/out/<app>_<tracks>_<tracker>/<shot>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SHOTS = Path("E:/QC_3DE_vs_RexJaw/shots")
ALL = ["s1_easy", "s2_motion_blur", "s3_rolling_shutter", "s4_anim_distortion", "s5_anim_focal",
       "s6_anim_focal_distortion"]
SETUP = {
    "s1_easy": dict(focal=True, dist=["Distortion - Degree 2", "Quartic Distortion - Degree 4"], start=40.0),
    "s2_motion_blur": dict(focal=True, dist=["Distortion - Degree 2"], start=32.0),
    "s3_rolling_shutter": dict(focal=True, rs=True, start=40.0),
    "s4_anim_distortion": dict(focal=True, dist=["Distortion - Degree 2"], dyn="focus", start=35.0),
    "s5_anim_focal": dict(zoom=True, focal=True, dist=["Distortion - Degree 2"], start=40.0),
    "s6_anim_focal_distortion": dict(zoom=True, focal=True, dist=["Distortion - Degree 2"], dyn="focal", start=35.0),
}

ap = argparse.ArgumentParser()
ap.add_argument("--app", default="exp", choices=("working", "exp"))
ap.add_argument("--tracks", default="plate", choices=("plate", "perfect"))
ap.add_argument("--tracker", default="new", choices=("classic", "new"))
ap.add_argument("--shots", nargs="+", default=ALL)
ap.add_argument("--label", default="")
ap.add_argument("--publish", action="store_true")
ap.add_argument("--no-solve", action="store_true")
ap.add_argument("--no-team", action="store_true", help="track and solve once, without the rounds")
ap.add_argument("--out", default="")
ARGS = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
APP = ROOT          # merged on 19 December 2026: both names now mean this repository
sys.path[:0] = [str(APP), str(HERE.parent), str(ROOT / "tools" / "qc")]
os.environ.setdefault("REXJAW_CONFIG_DIR", tempfile.mkdtemp(prefix="rexjaw_bench_"))

import numpy as np  # noqa: E402

import compare  # noqa: E402
import lab  # noqa: E402
from gtlib import GT  # noqa: E402
from shots import FB_H, FB_W, FIRST, LAST  # noqa: E402


def make_session(shot: str):
    """The shot set up the way an artist does it: footage, filmback, lens, solve switches."""
    from rexjaw.api import Session, SetData
    from rexjaw.core.scene import Curve

    st = SETUP[shot]
    s = Session()
    lens = s.add_lens(focal_mm=st["start"])
    cam = s.add_camera(lens_id=lens.id)
    s.set_attr(cam.id, "footage", str(SHOTS / shot / "plates" / "####.png"))
    for k, v in (("first_frame", FIRST), ("last_frame", LAST), ("filmback", (FB_W, FB_H))):
        s.set_attr(cam.id, k, v)
    for k, v in (("width", 1920), ("height", 1080)):
        try:
            s.set_attr(cam.id, k, v)
        except Exception:
            pass
    s.set_attr(lens.id, "model", "radial_standard_deg4")
    if st.get("rs"):
        s.set_attr(cam.id, "rolling_shutter", True)
    if st.get("dyn"):
        gt = json.loads((SHOTS / shot / "gt.json").read_text())
        stops = [24.0, 42.0, 60.0]
        if st["dyn"] == "focus":
            stops = [1.5, 4.0, 8.0]
            fr = sorted(int(k) for k in gt["frames"])
            s.set_curve(cam.id, "focus_m", Curve(fr, [gt["frames"][str(f)]["focus"] for f in fr]))
            s.set_attr(cam.id, "focus_mode", "animated")
        s.set_attr(lens.id, "dynamic_mode", st["dyn"])
        s.run(SetData(lens.id, "dynamic", {st["dist"][0]: {"by": st["dyn"], st["dyn"]: stops,
                                                           "values": [0.0] * len(stops)}}))
    grp = s.add_group("camera", camera_id=cam.id)
    return s, cam.id, lens.id, grp.id


def options(shot: str):
    from rexjaw.core.solve import SolveOptions

    st = SETUP[shot]
    return SolveOptions(solve_focal=bool(st.get("focal")), animated_focal=bool(st.get("zoom")),
                        solve_rolling_shutter=bool(st.get("rs")), solve_distortion=list(st.get("dist", [])))


_FRAMES: dict = {}


def plate_frames(shot: str) -> dict:
    """Every plate as the app decodes it, (h, w, 4) arrays."""
    if shot not in _FRAMES:
        from concurrent.futures import ThreadPoolExecutor

        from rexjaw.core import image_io
        files = {f: SHOTS / shot / "plates" / f"{f:04d}.png" for f in range(FIRST, LAST + 1)}
        read = image_io.read
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(lambda p: read(str(p)), files.values()))
        _FRAMES.clear()
        _FRAMES[shot] = {f: np.asarray(g) for f, g in zip(files, got)}
    return _FRAMES[shot]


def progress_for(title):
    last = [0.0]

    def fn(done, total, detail=""):
        t = time.time()
        if ARGS.publish and (t - last[0] > 0.5 or done >= total):
            last[0] = t
            lab.job(title, done, total, detail)
    return fn


def add_point(s, gid, cid, name, frames, xy, valid=None, keyed=None):
    from rexjaw.core.scene import Track2D

    p = s.add_point(gid)
    s.set_attr(p.id, "name", name)
    n = len(frames)
    s.set_track(p.id, cid, Track2D(list(frames), np.asarray(xy, float).reshape(-1, 2),
                                   [True] * n if valid is None else list(valid),
                                   keyed=[False] * n if keyed is None else list(keyed)))
    return p.id


def track_classic(s, cid, gid, shot, title):
    """The present tracker, with the boxes the 3DE comparison used."""
    from rexjaw.core.track import data as D
    from rexjaw.core.track.engine import ArraySource, run_tracking

    seeds = json.loads((SHOTS / shot / "seeds.json").read_text())
    src = ArraySource(plate_frames(shot))
    prog = progress_for(title)
    by: dict[int, list] = {}
    for sd in seeds:
        by.setdefault(sd["frame"], []).append(sd)
    for k, (f, group) in enumerate(sorted(by.items())):
        ids = [add_point(s, gid, cid, sd["id"], [f], [(sd["x"], sd["y"])], keyed=[True]) for sd in group]
        s.batch("boxes", D.set_point_settings_cmds(s.project, ids, pattern_w=31.0, pattern_h=31.0, search_w=121.0,
                                                   search_h=121.0))
        run_tracking(s, src, cid, ids, "both", f, FIRST, LAST,
                     progress=lambda d, k=k: prog(k + d["done"] / max(d["total"], 1), len(by), shot))


def collect(s, cid, lid, report, seconds) -> dict:
    from rexjaw.core.geometry import xform
    from rexjaw.core.lens import lens_params
    from rexjaw.core.solve import transforms as T

    p = s.project
    cam, lens = p.find(cid), p.find(lid)
    res = dict(tool="RexJaw", frames={}, points={}, tracks={}, seconds=round(seconds, 1),
               solve=dict(average_px=getattr(report, "average_px", None),
                          messages=list(getattr(report, "messages", [])),
                          warnings=list(getattr(report, "warnings", []))))
    for f in range(FIRST, LAST + 1):
        M = np.asarray(T.camera_to_world(cam, f), float)
        res["frames"][str(f)] = dict(pos=M[:3, 3].tolist(), rot=M[:3, :3].tolist(),
                                     focal_mm=float(xform.focal_mm(cam, lens, f)))
    for g in p.groups:
        for pt in g.points:
            if pt.solved:
                res["points"][pt.name] = [float(v) for v in pt.pos]
            t = pt.tracks.get(cid)
            if t is not None:
                res["tracks"][pt.name] = [[int(f), float(a[0]), float(a[1])]
                                          for f, a, v in zip(t.frames, t.xy, t.valid) if v]
    res["lens"] = dict(params={str(f): {k: float(v) for k, v in lens_params(lens, f, cam).items()}
                               for f in range(FIRST, LAST + 1)})
    res["rolling_shutter"] = dict(readout=float(getattr(cam, "rs_readout", 0.0) or 0.0))
    return res


def picture(shot, gt, seeds, res, frame=None) -> None:
    """The plate with every track: green on its feature, red off it."""
    import cv2

    f = frame or 1036
    img = cv2.imread(str(SHOTS / shot / "plates" / f"{f:04d}.png"))
    img = (img * 0.55).astype(np.uint8)
    for pid, rows in res["tracks"].items():
        if pid not in seeds:
            continue
        q = gt.project(f, np.array(seeds[pid]["world"]))[0]
        near = [r for r in rows if abs(r[0] - f) <= 6]
        here = [r for r in rows if r[0] == f]
        if not here:
            continue
        ok = np.isfinite(q[0]) and np.hypot(here[0][1] - q[0], here[0][2] - q[1]) < 2.0
        col = (136, 168, 0) if ok else (61, 60, 220)
        pts = np.array([[r[1], r[2]] for r in near]).round().astype(np.int32)
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
        cv2.circle(img, (int(here[0][1]), int(here[0][2])), 7, col, -1, cv2.LINE_AA)
    lab.PREVIEW.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(lab.PREVIEW / f"{shot[3:]}.jpg"), cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


PLATE_READOUT = 0.45 * 1080 / 1350       # s3: the 0.45 frame went over the 25 % larger render


def plate_truth(shot):
    """Truth as the plates show it: the rolling shutter was rendered over the overscan height."""
    gt = GT(SHOTS / shot)
    seeds = {a["id"]: a for a in json.loads((SHOTS / shot / "seeds.json").read_text())}
    if gt.rs > 0:
        gt.rs = PLATE_READOUT
        for a in seeds.values():
            o, d = gt.ray(a["frame"], a["x"], a["y"])
            X = gt.raycast(o, d)
            if X is not None:
                a["world"] = [float(v) for v in X]
    return gt, seeds


def score(shot, res):
    d = SHOTS / shot
    gt, seeds = plate_truth(shot)
    if ARGS.tracks == "perfect":
        gt = GT(d)
    if (d / "gt_points.json").exists():
        seeds.update({k: {"id": k, "world": v} for k, v in json.loads((d / "gt_points.json").read_text()).items()})
    return gt, seeds, compare.score(gt, seeds, res)


def main() -> None:
    import rexjaw
    from rexjaw.core.solve import solve

    assert Path(rexjaw.__file__).resolve().is_relative_to(APP.resolve()), rexjaw.__file__
    out = HERE / "out" / (ARGS.out or f"{ARGS.app}_{ARGS.tracks}_{ARGS.tracker}")
    out.mkdir(parents=True, exist_ok=True)
    print(f"{'shot':26s}{'tracks':>7s}{'off':>5s}{'frames':>8s}{'med px':>8s}{'p95 px':>8s}"
          f"{'cam cm':>10s}{'max cm':>10s}{'rot deg':>9s}{'3D cm':>8s}{'avg px':>8s}{'sec':>7s}")
    for k, shot in enumerate(ARGS.shots):
        t0 = time.perf_counter()
        title = ARGS.label or f"Benchmark, {ARGS.tracks} tracks"
        s, cid, lid, gid = make_session(shot)
        team = None
        prog = progress_for(f"{title}: {compare_name(shot)}")
        if ARGS.tracks == "perfect":
            for pid, rows in json.loads((SHOTS / shot / "gt_tracks.json").read_text()).items():
                add_point(s, gid, cid, pid, [int(r[0]) for r in rows], [(r[1], r[2]) for r in rows])
        elif ARGS.tracker == "classic":
            track_classic(s, cid, gid, shot, f"{title}: {compare_name(shot)}")
        else:
            from new_tracker_run import track_new

            team = track_new(s, cid, lid, gid, shot, SHOTS / shot, plate_frames(shot), options(shot), prog)
        t1 = time.perf_counter()
        rep = team.report if team is not None else None
        if not ARGS.no_solve and team is None:
            try:
                r = solve(s.project, options(shot), progress=lambda a, t: prog(a, 1.0, "Solving"))
                s.batch("Solve", r.commands())
                rep = r.report
            except Exception as exc:  # a failed solve is a result too
                print("   solve failed:", exc)
        res = collect(s, cid, lid, rep, time.perf_counter() - t0)
        res["seconds_track"] = round(t1 - t0, 1)
        gt, seeds, sc = score(shot, res)
        (out / f"{shot}.json").write_text(json.dumps(dict(result=res, score=sc)))
        tr, cam = sc["tracking"], sc.get("camera") or {}
        pos, rot = cam.get("position_cm") or {}, cam.get("rotation_deg") or {}
        print(f"{shot:26s}{tr['points']:7d}{tr['points_off_feature']:5d}"
              f"{sum(len(v) for v in res['tracks'].values()):8d}{(tr['error_px'] or {}).get('median', 0):8.3f}"
              f"{(tr['error_px'] or {}).get('p95', 0):8.2f}{pos.get('median', float('nan')):10.3f}"
              f"{pos.get('max', float('nan')):10.2f}{rot.get('median', float('nan')):9.4f}"
              f"{(sc.get('points_3d_cm') or {}).get('median', float('nan')):8.3f}"
              f"{(res['solve']['average_px'] or 0):8.3f}{res['seconds']:7.1f}", flush=True)
        if ARGS.publish:
            if ARGS.app == "exp" and ARGS.tracks == "plate":
                lab.result(shot, "exp", ARGS.label, off=tr["points_off_feature"], total=tr["points"],
                           cam_cm=pos.get("median"))
            if ARGS.tracks == "plate":
                picture(shot, gt, seeds, res)
        prog(1, 1, "")


def compare_name(shot: str) -> str:
    return {"s1_easy": "easy dolly", "s2_motion_blur": "motion blur", "s3_rolling_shutter": "rolling shutter",
            "s4_anim_distortion": "focus pull", "s5_anim_focal": "zoom",
            "s6_anim_focal_distortion": "zoom + lens change"}[shot]


if __name__ == "__main__":
    main()
