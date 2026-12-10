"""Run one QC shot end to end in RexJaw through the real main window (the same
code paths an artist uses: Footage panel, Attribute values, track controller,
Solver panel), then write results.json and the .rjt project.

    python tools/qc/run_rexjaw.py SHOT_DIR [--show] [--tracks FILE] [--tag rexjaw]

--show   run on screen (default offscreen)
--tracks load these 2D tracks instead of tracking (solver comparison)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "qa"))
sys.path.insert(0, str(Path(__file__).parent))
from shots import FB_H, FB_W, FIRST, LAST  # noqa: E402

PATTERN_PX, SEARCH_PX = 31, 121          # same boxes as run_3de
SETUP = {
    "s1_easy": dict(mode="free", focal=True, dist=["Distortion - Degree 2", "Quartic Distortion - Degree 4"]),
    "s2_motion_blur": dict(mode="free", focal=True, dist=["Distortion - Degree 2"]),
    "s3_rolling_shutter": dict(mode="free", focal=True, rs=True),
    "s4_anim_distortion": dict(mode="free", focal=True, dist=["Distortion - Degree 2"], dyn="focus"),
    "s5_anim_focal": dict(mode="free", zoom=True, focal=True, dist=["Distortion - Degree 2"]),
    "s6_anim_focal_distortion": dict(mode="free", zoom=True, focal=True, dist=["Distortion - Degree 2"], dyn="focal"),
}
START_FOCAL = {"s1_easy": 40.0, "s2_motion_blur": 32.0, "s3_rolling_shutter": 40.0, "s4_anim_distortion": 35.0,
               "s5_anim_focal": 40.0, "s6_anim_focal_distortion": 35.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("shot_dir")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--tracks")
    ap.add_argument("--tag", default="rexjaw")
    ap.add_argument("--no-dynamic", action="store_true", help="solve animated distortion as one static value")
    a = ap.parse_args()
    if not a.show:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["REXJAW_CONFIG_DIR"] = tempfile.mkdtemp(prefix="rexjaw_qc_")
    d = Path(a.shot_dir)
    shot = d.name
    out = d / a.tag
    out.mkdir(exist_ok=True)
    st = SETUP[shot]
    log = []

    def note(*x):
        s = " ".join(str(v) for v in x)
        log.append(s)
        print(f"[RexJaw {shot}] {s}", flush=True)

    from PySide6.QtWidgets import QApplication

    import qa_harness as Hh
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.core.geometry import xform
    from rexjaw.core.solve import transforms as T
    from rexjaw.ui.main_window import MainWindow
    from rexjaw.ui.viewport import set_default_gl_format

    set_default_gl_format()
    app = QApplication.instance() or QApplication([])
    from rexjaw.ui import theme

    theme.apply(app)
    dialogs = Hh.Dialogs(out / "dialogs").install()
    dialogs.exercise = False
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.resize(1800, 1050)
    win.show()
    Hh.settle(50)
    s = win.session
    t_all = time.perf_counter()

    # 1 footage, filmback, lens
    win.footage._set_footage(str(d / "plates" / f"{FIRST:04d}.png"))
    Hh.settle(40)
    cam = s.project.cameras[0]
    lens = xform.lens_of(s.project, cam)
    s.set_attr(cam.id, "filmback", (FB_W, FB_H))
    s.set_attr(lens.id, "focal_mm", START_FOCAL[shot])
    s.set_attr(lens.id, "model", "radial_standard_deg4")
    if st.get("rs"):
        s.set_attr(cam.id, "rolling_shutter", True)
    if st.get("dyn") and not a.no_dynamic:
        # Dynamic Lens Distortion, as in 3DE: the distortion follows the focus
        # distance (known from the lens metadata) or the focal length (solved zoom)
        from rexjaw.api import SetData
        from rexjaw.core.scene import Curve
        gt = json.loads((d / "gt.json").read_text())
        name = st["dist"][0]
        if st["dyn"] == "focus":
            stops = [1.5, 4.0, 8.0]
            fr = sorted(int(k) for k in gt["frames"])
            s.set_curve(cam.id, "focus_m", Curve(fr, [gt["frames"][str(f)]["focus"] for f in fr]))
            s.set_attr(cam.id, "focus_mode", "animated")
        else:
            stops = [24.0, 42.0, 60.0]
        s.set_attr(lens.id, "dynamic_mode", st["dyn"])
        s.run(SetData(lens.id, "dynamic", {name: {"by": st["dyn"], st["dyn"]: stops, "values": [0.0] * len(stops)}}))
        note("dynamic distortion by", st["dyn"], stops)
    cam = s.project.find(cam.id)
    note("footage", cam.first_frame, cam.last_frame, cam.width, cam.height)
    win.set_active_camera(cam.id)
    Hh.settle(20)

    # 2 tracks
    tr = win.track
    win.reg["create.group_camera"].trigger()
    Hh.settle()
    grp = next(g for g in s.project.groups if g.kind == "camera")
    seeds = json.loads((d / "seeds.json").read_text())
    names = {}
    t0 = time.perf_counter()
    if a.tracks:
        from rexjaw.api import SetResult  # noqa: F401  (kept for parity with the demo builder)
        from rexjaw.core.scene import Track2D
        rows = json.loads(Path(a.tracks).read_text())
        for pid, rr in rows.items():
            grp = s.project.find(grp.id)
            win.browser.select([grp.points[-1].id] if grp.points else [grp.id])
            win.set_active_camera(cam.id)
            win.playback.seek(int(rr[0][0]))
            Hh.settle()
            p = tr.place(float(rr[0][1]), float(rr[0][2]), new_point=True)
            fr = [int(r[0]) for r in rr]
            xy = np.array([[r[1], r[2]] for r in rr])
            s.set_track(p.id, cam.id, Track2D(fr, xy, [True] * len(fr)))
            s.set_attr(p.id, "name", pid)          # same point names as the 3DE project
            names[p.id] = pid
        note("loaded tracks", len(rows))
    else:
        by_frame: dict[int, list] = {}
        for sd in seeds:
            by_frame.setdefault(sd["frame"], []).append(sd)
        for f, group in sorted(by_frame.items()):
            win.playback.seek(f)
            Hh.settle(10)
            ids = []
            for sd in group:
                grp = s.project.find(grp.id)
                win.browser.select([grp.points[-1].id] if grp.points else [grp.id])
                if win.active_camera().id != cam.id:
                    win.set_active_camera(cam.id)
                Hh.settle()
                p = tr.place(sd["x"], sd["y"], new_point=True)
                names[p.id] = sd["id"]
                ids.append(p.id)
            pts = [s.project.find(i) for i in ids]
            tr.set_settings(pts, pattern_w=float(PATTERN_PX), pattern_h=float(PATTERN_PX),
                            search_w=float(SEARCH_PX), search_h=float(SEARCH_PX))
            win.browser.select(ids)
            Hh.settle()
            tr.track("both", ids)
            if not tr.wait(3600):
                note("tracking did not finish at frame", f)
        note("tracked", len(names), "points", f"{time.perf_counter() - t0:.1f}s")

    # 3 solve with the Solver panel
    panel = next(dk for dk in win.docks if dk.objectName() == "dock.solve")
    panel = getattr(panel, "panel", None) or panel.widget()
    panel.mode.setCurrentIndex(panel.mode.findData(st["mode"]))
    panel.c_focal.setChecked(bool(st.get("focal")))
    panel.c_zoom.setChecked(bool(st.get("zoom")))
    panel.c_rs.setChecked(bool(st.get("rs")))
    panel.dist.setText(", ".join(st.get("dist", [])))
    t0 = time.perf_counter()
    panel.start(refine=False, wait=True)
    Hh.settle(50)
    r = panel.last_result.report if panel.last_result is not None else None
    note("solve", f"{time.perf_counter() - t0:.1f}s", panel.status.text()[:200])

    # 4 results
    p = s.project
    cam = p.find(cam.id)
    lens = xform.lens_of(p, cam)
    res = dict(tool="RexJaw", frames={}, points={}, tracks={}, log=log,
               solve=dict(average_px=getattr(r, "average_px", None), worst_px=getattr(r, "worst_px", None),
                          messages=list(getattr(r, "messages", []))[:20]))
    for f in range(FIRST, LAST + 1):
        M = np.asarray(T.camera_to_world(cam, f), float)
        res["frames"][str(f)] = dict(pos=M[:3, 3].tolist(), rot=M[:3, :3].tolist(),
                                     focal_mm=float(xform.focal_mm(cam, lens, f)))
    for g in p.groups:
        for pt in g.points:
            nm = names.get(pt.id, pt.name)
            if pt.solved:
                res["points"][nm] = [float(v) for v in pt.pos]
            t = pt.tracks.get(cam.id)
            if t is not None:
                res["tracks"][nm] = [[int(f), float(xy[0]), float(xy[1])]
                                     for f, xy, v in zip(t.frames, t.xy, t.valid) if v]
    from rexjaw.core.lens import lens_params
    res["lens"] = dict(focal_mm=float(lens.focal_mm), model=lens.model, dynamic=dict(lens.dynamic),
                       params={str(f): {k: float(v) for k, v in lens_params(lens, f, cam).items()}
                               for f in range(FIRST, LAST + 1)})
    res["rolling_shutter"] = dict(enabled=bool(getattr(cam, "rolling_shutter", False)),
                                  readout=float(getattr(cam, "rs_readout", 0.0) or 0.0))
    res["seconds"] = round(time.perf_counter() - t_all, 1)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    s.save(str(out / f"{shot}.rjt")) if hasattr(s, "save") else None
    win.grab().save(str(out / "window.png"))
    note("done", res["seconds"], "s ->", out / "results.json")
    s.undo_stack.set_clean()
    win.close()
    dialogs.uninstall()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
