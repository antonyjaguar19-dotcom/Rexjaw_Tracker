"""Run one QC shot end to end in 3DEqualizer, through the bridge script.

    python tools/qc/run_3de.py SHOT_DIR [--tracks FILE]

Steps, each a 3DE Python script run inside the open 3DE session:
  1. new project, camera on the plates, lens (filmback, start focal, LD model),
     focal / focus / rolling shutter / dynamic distortion modes as the shot needs
  2. the seed points (same as RexJaw's), each keyed at its seed frame and
     tracked both ways with 3DE's GPU track engine; the reference pattern is
     re-keyed every KEY_EVERY frames, as an artist would key a long track.
     With --tracks the 2D tracks of another tool are loaded instead (solver
     comparison on identical input).
  3. Calc All From Scratch, then the Parameter Adjustment step: the lens and
     camera values the shot needs are searched adaptively, every trial a full
     Calc All From Scratch scored by the point group's average deviation (what
     3DE's Parameter Adjustment Window does; its own run is not in the API).
  4. results.json (camera per frame, focal, lens, rolling shutter, 3D points,
     2D tracks, deviation) and the .3de project.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import tde_bridge  # noqa: E402
from shots import FB_H, FB_W, FIRST, H, LAST, W  # noqa: E402

PATTERN_PX, SEARCH_PX = 31, 121
KEY_EVERY = 10

# what each shot asks the artist to solve (same choices as run_rexjaw.SETUP)
SETUP = {
    "s1_easy": dict(focal=True, dist=["Distortion - Degree 2", "Quartic Distortion - Degree 4"]),
    "s2_motion_blur": dict(focal=True, dist=["Distortion - Degree 2"]),
    "s3_rolling_shutter": dict(focal=True, rs=True),
    "s4_anim_distortion": dict(focal=True, dyn="focus", dist=["Distortion - Degree 2"]),
    "s5_anim_focal": dict(zoom=True, dist=["Distortion - Degree 2"]),
    "s6_anim_focal_distortion": dict(zoom=True, dyn="focal", dist=["Distortion - Degree 2"]),
}
START_FOCAL = {"s1_easy": 40.0, "s2_motion_blur": 32.0, "s3_rolling_shutter": 40.0, "s4_anim_distortion": 35.0,
               "s5_anim_focal": 40.0, "s6_anim_focal_distortion": 35.0}

COMMON = r'''
import json, math, time
CFG = json.load(open(r"%(cfg)s"))
W, H = CFG["W"], CFG["H"]
def u(x, y):
    return [x / float(W), 1.0 - y / float(H)]
def px(v):
    return [v[0] * W, (1.0 - v[1]) * H]
def idx(frame):
    return frame - CFG["first"] + 1
def cam():
    return tde4.getCurrentCamera()
def pg():
    return tde4.getCurrentPGroup()
def lens():
    return tde4.getCameraLens(cam())
def calc():
    try:
        tde4.calcAllFromScratch()
    except TypeError:
        tde4.calcAllFromScratch(0)
    return tde4.getPGroupAverageDeviation(pg(), cam())
def log(*a):
    fh = open(CFG["log"], "a")
    fh.write(" ".join(str(x) for x in a) + "\n")
    fh.close()
'''

SETUP_SCRIPT = COMMON + r'''
tde4.newProject()
c = tde4.getCameraList()[0] if tde4.getCameraList() else tde4.createCamera("SEQUENCE")
tde4.setCurrentCamera(c)
tde4.setCameraName(c, CFG["shot"])
tde4.setCameraPath(c, CFG["plates"])
tde4.setCameraSequenceAttr(c, CFG["first"], CFG["last"], 1)
tde4.setCameraFrameOffset(c, CFG["first"])
tde4.setCameraFPS(c, 24.0)
l = tde4.getCameraLens(c)
tde4.setLensFBackWidth(l, CFG["fb_w"] / 10.0)
tde4.setLensFBackHeight(l, CFG["fb_h"] / 10.0)
tde4.setLensFilmAspect(l, CFG["fb_w"] / CFG["fb_h"])
tde4.setLensPixelAspect(l, 1.0)
tde4.setLensFocalLength(l, CFG["start_focal"] / 10.0)
tde4.setLensLDModel(l, "3DE4 Radial - Standard, Degree 4")
st = CFG["setup"]
if st.get("zoom"):
    tde4.setCameraFocalLengthMode(c, "FOCAL_DYNAMIC")
    for f in range(CFG["first"], CFG["last"] + 1):
        tde4.setCameraFocalLength(c, idx(f), CFG["start_focal"] / 10.0)
if st.get("dyn") == "focus":
    tde4.setLensDynamicDistortionMode(l, "DISTORTION_DYNAMIC_FOCUS_DISTANCE")
    tde4.setCameraFocusMode(c, "FOCUS_DYNAMIC")
    for f, d in CFG["focus_m"].items():
        tde4.setCameraFocus(c, idx(int(f)), d * 100.0)
elif st.get("dyn") == "focal":
    tde4.setLensDynamicDistortionMode(l, "DISTORTION_DYNAMIC_FOCAL_LENGTH")
if st.get("rs"):
    tde4.setCameraRollingShutterEnabledFlag(c, 1)
    tde4.setCameraRollingShutterTimeShift(c, 0.0)
g = tde4.getCurrentPGroup()
if g is None:
    g = tde4.createPGroup("CAMERA")
    tde4.setCurrentPGroup(g)
log("setup", tde4.getCameraImageWidth(c), tde4.getCameraImageHeight(c), tde4.getCameraNoFrames(c))
'''

TRACK_SCRIPT = COMMON + r'''
c, g = cam(), pg()
N = tde4.getCameraNoFrames(c)
pw, ph = CFG["pattern"] / float(W), CFG["pattern"] / float(H)
sw, sh = CFG["search"] / float(W), CFG["search"] / float(H)
mx, my = 0.5 * pw + 2.0 / W, 0.5 * ph + 2.0 / H
try:
    tde4.setGPUTrackEngineFlags(1)
    tde4.setGPUTrackEngineBlurring("BLUR_NONE")
except Exception:
    pass
t0 = time.time()
stats = {}
for s in CFG["seeds"]:
    p = tde4.createPoint(g)
    tde4.setPointName(g, p, s["id"])
    k = idx(s["frame"])
    pos = u(s["x"], s["y"])
    tde4.setPointPosition2D(g, p, c, k, pos)
    tde4.setPointStatus2D(g, p, c, k, "POINT_KEYFRAME")
    tde4.setPointTrackingBoxes2D(g, p, c, k, [sw, sh], [pw, ph], [0.0, 0.0], 0.0)
    n = 1
    for step in (1, -1):
        ref_f, ref_p = k, pos
        tde4.setGPUTrackEngineRefPattern(c, ref_f, ref_p, [pw, ph], [0.0, 0.0], 0.0)
        prev, vel = pos, [0.0, 0.0]
        f = k + step
        while 1 <= f <= N:
            q = [prev[0] + vel[0], prev[1] + vel[1]]
            a, b = 0.5 * sw, 0.5 * sh
            tde4.setGPUTrackEngineSearchArea(c, f, [q[0] - a, q[1] - b], [q[0] + a, q[1] - b],
                                             [q[0] + a, q[1] + b], [q[0] - a, q[1] + b])
            r = tde4.runGPUTrackEngineProcedure()
            st = tde4.getGPUTrackEngineProcedureStatus()
            if st != "GT_GOOD" or r is None or not (mx < r[0] < 1 - mx and my < r[1] < 1 - my):
                break
            tde4.setPointPosition2D(g, p, c, f, r)
            tde4.setPointStatus2D(g, p, c, f, "POINT_TRACKED")
            n += 1
            vel = [r[0] - prev[0], r[1] - prev[1]]
            prev = r
            if abs(f - ref_f) >= CFG["key_every"]:
                ref_f, ref_p = f, r
                tde4.setGPUTrackEngineRefPattern(c, ref_f, ref_p, [pw, ph], [0.0, 0.0], 0.0)
            f += step
    stats[s["id"]] = n
    log("  point", s["id"], "frames", n, "%%.1fs" %% (time.time() - t0))
tde4.updateGUI(1) if "updateGUI" in dir(tde4) else None
log("tracked", len(CFG["seeds"]), "points", sum(stats.values()), "frames", "%%.1fs" %% (time.time() - t0))
'''

LOAD_TRACKS_SCRIPT = COMMON + r'''
c, g = cam(), pg()
tr = json.load(open(CFG["tracks"]))
for pid, rows in tr.items():
    p = tde4.createPoint(g)
    tde4.setPointName(g, p, pid)
    rows = sorted(rows)
    tde4.setPointPosition2DBlock(g, p, c, idx(int(rows[0][0])), [u(x, y) for _f, x, y in rows])
    for i, (f, x, y) in enumerate(rows):
        st = "POINT_KEYFRAME" if i == 0 else ("POINT_KEYFRAME_END" if i == len(rows) - 1 else "POINT_TRACKED")
        tde4.setPointStatus2D(g, p, c, idx(int(f)), st)
ok = sum(tde4.isPointPos2DValid(g, q, c, k) for q in tde4.getPointList(g) for k in range(1, tde4.getCameraNoFrames(c) + 1))
log("loaded tracks", len(tr), "valid 2D positions", ok)
'''

SOLVE_SCRIPT = COMMON + r'''
c, g, l = cam(), pg(), lens()
st = CFG["setup"]
t0 = time.time()
dev0 = calc()
log("calc 0", dev0)
P = []          # [name, get, set, step, lo, hi]
if st.get("focal"):
    P.append(["focal_cm", lambda: tde4.getLensFocalLength(l), lambda v: tde4.setLensFocalLength(l, v), 0.3, 0.8, 12.0])
FOC = 3.5
def dist_keys():
    if st.get("dyn") == "focus":
        return [(None, d * 100.0) for d in CFG["dyn_samples"]]
    if st.get("dyn") == "focal":
        return [(f / 10.0, 100.0) for f in CFG["dyn_samples"]]
    return [(None, 100.0)]
for name in st.get("dist", []):
    for (fl, fo) in dist_keys():
        def getter(name=name, fl=fl, fo=fo):
            return tde4.getLensLDAdjustableParameter(l, name, fl if fl is not None else tde4.getLensFocalLength(l), fo)
        def setter(v, name=name, fl=fl, fo=fo):
            tde4.setLensLDAdjustableParameter(l, name, fl if fl is not None else tde4.getLensFocalLength(l), fo, v)
        P.append(["%%s@%%s/%%s" %% (name, fl, fo), getter, setter, 0.02 if "Degree 2" in name else 0.01, -0.3, 0.3])
if st.get("zoom"):
    # 3DE's Calculate Zoom Curve requester is not in the Python API: search the
    # zoom curve as KNOTS focal keys (linear between them), each trial a full calc
    N = tde4.getCameraNoFrames(c)
    knots = [1 + round(i * (N - 1) / (CFG["zoom_knots"] - 1)) for i in range(CFG["zoom_knots"])]
    kv = {k: CFG["start_focal"] / 10.0 for k in knots}
    def apply_zoom():
        for f in range(1, N + 1):
            j = max(i for i in range(len(knots)) if knots[i] <= f) if f < knots[-1] else len(knots) - 2
            a, b = knots[j], knots[j + 1]
            t = (f - a) / float(b - a)
            tde4.setCameraFocalLength(c, f, kv[a] * (1 - t) + kv[b] * t)
    apply_zoom()
    for k in knots:
        def zg(k=k):
            return kv[k]
        def zs(v, k=k):
            kv[k] = v
            apply_zoom()
        P.append(["zoom_cm@%%d" %% k, zg, zs, 0.4, 0.8, 12.0])
if st.get("rs"):
    P.append(["rs_time_shift", lambda: tde4.getCameraRollingShutterTimeShift(c),
              lambda v: tde4.setCameraRollingShutterTimeShift(c, v), 0.1, -1.5, 1.5])
best = calc() if st.get("zoom") else dev0
trials = 1
for rnd in range(CFG["rounds"]):
    moved = False
    for p in P:
        v0 = p[1]()
        for sgn in (1, -1):
            v = min(p[5], max(p[4], v0 + sgn * p[3]))
            if v == v0:
                continue
            p[2](v)
            d = calc()
            trials += 1
            if d < best - 1e-6:
                best, v0, moved = d, v, True
                p[3] *= 1.6
                break
            p[2](v0)
        else:
            p[3] *= 0.5
    if not moved and all(p[3] < (0.0005 if "cm" in p[0] or "rs" in p[0] else 0.00005) for p in P):
        break
    if not P:
        break
if st.get("zoom"):
    # Frame by frame zoom finetuning (as 3DE's Curve Editor > Zoom Curve >
    # Finetuning does), with 3DE's own camera LSF: every frame's camera and
    # focal fitted to the calculated points, then all recalculated; the
    # distortion values are searched again between the passes.
    from vl_sdv import rot3d, mat3d, VL_APPLY_ZXY
    xa, xb, ya, yb = tde4.getCameraFOV(c)
    fovw, fovh = (xb - xa) * W, (yb - ya) * H
    DP = [p for p in P if not p[0].startswith("zoom")]
    zstep = 0.04
    for ft in range(CFG["zoom_finetune"]):
        tde4.copyPGroupEditCurvesToFilteredCurves(g, c)
        old = [tde4.getCameraFocalLength(c, f) for f in range(1, N + 1)]
        new = []
        for f in range(1, N + 1):
            pts = []
            for q in tde4.getPointList(g):
                if tde4.isPointCalculated3D(g, q) and tde4.isPointPos2DValid(g, q, c, f):
                    v = tde4.removeDistortion2D(c, f, tde4.getPointPosition2D(g, q, c, f))
                    pts.append([tde4.getPointCalcPosition3D(g, q), [(v[0] - xa) / (xb - xa), (v[1] - ya) / (yb - ya)], 1.0])
            if len(pts) < 6:
                new.append(old[f - 1])
                continue
            ang = [math.degrees(a) for a in rot3d(mat3d(tde4.getPGroupRotation3D(g, c, f))).angles(VL_APPLY_ZXY)]
            r = tde4.calcCameraLSF(tde4.getPGroupPosition3D(g, c, f), ang, tde4.getLensFBackWidth(l),
                                   tde4.getLensFBackHeight(l), fovw, fovh, tde4.getLensLensCenterX(l),
                                   tde4.getLensLensCenterY(l), old[f - 1], pts, 0, 0, 0, 0, 0, 0, 0, 0)
            new.append(min(12.0, max(0.8, r[2])))
        sm = [sorted(new[max(0, i - 1):i + 2])[len(new[max(0, i - 1):i + 2]) // 2] for i in range(N)]
        for f in range(1, N + 1):
            tde4.setCameraFocalLength(c, f, sm[f - 1])
        d = calc()
        trials += 1
        if d < best - 1e-6:
            best = d
        else:
            for f in range(1, N + 1):
                tde4.setCameraFocalLength(c, f, old[f - 1])
            calc()
        # the whole zoom curve scaled (zoom against dolly is the weak direction)
        for _ in range(4):
            cur = [tde4.getCameraFocalLength(c, f) for f in range(1, N + 1)]
            for fac in (1.0 + zstep, 1.0 - zstep):
                for f in range(1, N + 1):
                    tde4.setCameraFocalLength(c, f, cur[f - 1] * fac)
                d = calc()
                trials += 1
                if d < best - 1e-6:
                    best = d
                    zstep *= 1.6
                    break
            else:
                for f in range(1, N + 1):
                    tde4.setCameraFocalLength(c, f, cur[f - 1])
                zstep *= 0.5
                calc()
        for p in DP:
            p[3] = max(p[3], 0.005)
            for sgn in (1, -1):
                v0 = p[1]()
                v = min(p[5], max(p[4], v0 + sgn * p[3]))
                p[2](v)
                d = calc()
                trials += 1
                if d < best - 1e-6:
                    best = d
                    break
                p[2](v0)
            else:
                p[3] *= 0.5
        log("zoom finetune", ft, best)
final = calc()
log("adjust", "params", [p[0] for p in P], "trials", trials, "deviation", dev0, "->", final,
    "%%.1fs" %% (time.time() - t0))
'''

EXPORT_SCRIPT = COMMON + r'''
c, g, l = cam(), pg(), lens()
N = tde4.getCameraNoFrames(c)
tde4.copyPGroupEditCurvesToFilteredCurves(g, c)     # the calc result unfiltered
out = dict(tool="3DEqualizer4 R8", frames={}, points={}, tracks={})
for k in range(1, N + 1):
    f = k + CFG["first"] - 1
    pos = tde4.getPGroupPosition3D(g, c, k)
    rot = tde4.getPGroupRotation3D(g, c, k)
    out["frames"][str(f)] = dict(pos=list(pos), rot=[list(r) for r in rot],
                                 focal_mm=tde4.getCameraFocalLength(c, k) * 10.0,
                                 deviation=tde4.getPGroupDeviation(g, c, k))
for p in tde4.getPointList(g):
    name = tde4.getPointName(g, p)
    if tde4.isPointCalculated3D(g, p):
        out["points"][name] = list(tde4.getPointCalcPosition3D(g, p))
    rows = []
    for k in range(1, N + 1):
        if tde4.isPointPos2DValid(g, p, c, k):
            x, y = px(tde4.getPointPosition2D(g, p, c, k))
            rows.append([k + CFG["first"] - 1, x, y])
    out["tracks"][name] = rows
names = [tde4.getLDModelParameterName("3DE4 Radial - Standard, Degree 4", i) for i in range(8)]
lensd = dict(focal_mm=tde4.getLensFocalLength(l) * 10.0, model=tde4.getLensLDModel(l),
             dynamic=tde4.getLensDynamicDistortionMode(l), params={})
for k in range(1, N + 1):
    f = k + CFG["first"] - 1
    fl = tde4.getCameraFocalLength(c, k)
    fo = tde4.getCameraFocus(c, k)
    lensd["params"][str(f)] = {n: tde4.getLensLDAdjustableParameter(l, n, fl, fo) for n in names[:4:3]}
out["lens"] = lensd
out["rolling_shutter"] = dict(enabled=tde4.getCameraRollingShutterEnabledFlag(c),
                              time_shift=tde4.getCameraRollingShutterTimeShift(c))
out["average_deviation"] = tde4.getPGroupAverageDeviation(g, c)
json.dump(out, open(CFG["results"], "w"), indent=1)
tde4.saveProject(CFG["project"], 0)
log("exported", len(out["points"]), "points", "deviation", out["average_deviation"])
'''


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shot_dir")
    ap.add_argument("--tracks", help="load these 2D tracks (json: id -> [[frame, x, y], ...]) instead of tracking")
    ap.add_argument("--tag", default="3de")
    ap.add_argument("--zoom-finetune", type=int, default=30, help="frame by frame zoom finetuning passes")
    a = ap.parse_args()
    d = Path(a.shot_dir)
    shot = d.name
    gt = json.loads((d / "gt.json").read_text())
    out = d / a.tag
    out.mkdir(exist_ok=True)
    log = out / "run.log"
    log.write_text("")
    setup = SETUP[shot]
    dyn_samples = []
    if setup.get("dyn") == "focus":
        dyn_samples = [1.5, 4.0, 8.0]
    elif setup.get("dyn") == "focal":
        dyn_samples = [24.0, 42.0, 60.0]
    cfg = dict(shot=shot, W=W, H=H, first=FIRST, last=LAST, fb_w=FB_W, fb_h=FB_H,
               plates=str(d / "plates" / "####.png").replace("/", "\\"), start_focal=START_FOCAL[shot],
               setup=setup, focus_m={f: v["focus"] for f, v in gt["frames"].items()}, dyn_samples=dyn_samples,
               seeds=json.loads((d / "seeds.json").read_text()), pattern=PATTERN_PX, search=SEARCH_PX,
               key_every=KEY_EVERY, zoom_knots=8, zoom_finetune=a.zoom_finetune, rounds=120 if setup.get("zoom") else 40, log=str(log), results=str(out / "results.json"),
               project=str(out / f"{shot}.3de"), tracks=a.tracks or "")
    cfg_path = out / "cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=1))
    sub = dict(cfg=str(cfg_path))
    t0 = time.time()
    steps = [("setup", SETUP_SCRIPT), ("load_tracks" if a.tracks else "track", LOAD_TRACKS_SCRIPT if a.tracks
                                                                              else TRACK_SCRIPT),
             ("solve", SOLVE_SCRIPT), ("export", EXPORT_SCRIPT)]
    for name, script in steps:
        print(f"[3DE {shot}] {name} ...", flush=True)
        tde_bridge.run(script % sub, f"{shot}_{name}", timeout=4 * 3600)
        print("   ", log.read_text().strip().splitlines()[-1], flush=True)
    print(f"[3DE {shot}] done in {time.time() - t0:.0f} s -> {out / 'results.json'}")


if __name__ == "__main__":
    main()
