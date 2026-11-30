"""Solver fixes for QA defects M2-M5, m2 (docs/QA_REPORT.md), on QA's synthetic
shots with QA's ground truth (tests/solve_qa_shots.py)."""
import numpy as np
import pytest

import solve_qa_shots as Q
from rexjaw.core.solve import SolveOptions, solve
from rexjaw.core.solve.transforms import camera_to_world


def _solved_points(project, kind="camera"):
    return {p.name: p for g in project.groups if g.kind == kind for p in g.points if p.solved}


def camera_vs_truth(s, t, cname):
    """(position errors cm, rotation errors deg, focal relative errors) per truth
    frame, after a similarity fit of the solved static points to truth."""
    cam = next(c for c in s.project.cameras if c.name == cname)
    lens = s.project.find(cam.lens_id)
    tc = t["cameras"][cname]
    pts = _solved_points(s.project)
    tp = {q["id"]: np.array(q["pos"]) for q in t["points"] if not q["moving"]}
    k = [n for n in pts if n in tp]
    sc, R, tt = Q.kabsch_sim(np.array([pts[n].pos for n in k]), np.array([tp[n] for n in k]))
    zoom = "focal" in cam.curves and len(cam.curves["focal"])
    dp, dr, df = [], [], []
    for f, fr in tc["frames"].items():
        M = camera_to_world(cam, int(f))
        dp.append(np.linalg.norm(sc * R @ M[:3, 3] + tt - np.array(fr["t"])))
        dr.append(Q.rot_deg((R @ M[:3, :3]).T @ np.array(fr["R_cam2world"])))
        fs = cam.value("focal", int(f), lens.focal_mm) if zoom else lens.focal_mm
        df.append(fs / fr["focal_mm"] - 1)
    return np.array(dp), np.array(dr), np.abs(np.array(df))


# ------------------------------------------------------------------ M2

def test_M2_animated_focal_alone_solves_the_zoom():
    s, t, _ = Q.project("zoom", focal_factor=1.0)
    res = solve(s.project, SolveOptions(animated_focal=True))      # "Focal length" not ticked
    rep = res.report
    assert any("implies solving the focal" in m for m in rep.messages)
    Q.apply(s, res)
    cam = s.project.cameras[0]
    assert "focal" in cam.curves and len(cam.curves["focal"]) == 48
    assert np.ptp(cam.curves["focal"].values) > 1.0          # a zoom, not the held start focal


def test_M2_panel_zoom_tick_implies_focal():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        panel = win.extensions["solve_panel"]["panel"]
        panel.c_focal.setChecked(False)
        panel.c_zoom.setChecked(True)
        assert panel.c_focal.isChecked()
        panel.c_focal.setChecked(False)
        assert not panel.c_zoom.isChecked()
    finally:
        win.close()


# ------------------------------------------------------------------ M3

@pytest.mark.parametrize("factor", [0.8, 1.2])
def test_M3_zoom_from_wrong_start_focal(factor):
    """QA zoom shot (30 -> 60 mm, 1.2 m truck), start focal 20 % low / high.
    Before: 50.7 -> 108.7 mm, camera 160 deg off (0.8 start)."""
    s, t, _ = Q.project("zoom", focal_factor=factor)
    res = solve(s.project, SolveOptions(solve_focal=True, animated_focal=True))
    Q.apply(s, res)
    dp, dr, df = camera_vs_truth(s, t, "main")
    assert dr.max() < 1.0, dr.max()
    assert df.max() < 0.01, df.max()          # every frame within 1 %
    # with 0.3 px noise per sample the zoom level is weakly observable on this shot
    # (other noise draws land 5-11 % off): the report must say so
    assert any("zoom focal is poorly determined" in w for w in res.report.warnings)


def test_M3_zoom_low_noise_is_accurate_and_not_flagged():
    s, t, _ = Q.project("zoom", focal_factor=0.8, noise=0.05)
    res = solve(s.project, SolveOptions(solve_focal=True, animated_focal=True))
    Q.apply(s, res)
    _, dr, df = camera_vs_truth(s, t, "main")
    assert dr.max() < 0.2 and df.max() < 0.01, (dr.max(), df.max())
    assert not res.report.warnings


# ------------------------------------------------------------------ M4

@pytest.mark.parametrize("witness_factor", [0.8, 1.25])
def test_M4_witness_recovers_from_wrong_start_focal(witness_factor):
    """two_camera shot, 6 points shared with the main camera per witness frame,
    witness start focal 20 % low / 25 % high. Before: 'witness: no frame could
    be solved'."""
    s, t, _ = Q.project("two_camera", n_points=28, seed=1, focal_factor=(0.8, witness_factor))
    res = solve(s.project, SolveOptions(solve_focal=True))
    assert not any("no frame could be solved" in m for m in res.report.messages), res.report.messages
    Q.apply(s, res)
    for cname in ("main", "witness"):
        dp, dr, df = camera_vs_truth(s, t, cname)
        assert df.max() < 0.005, (cname, df.max())
        assert dr.max() < 0.5 and dp.mean() < 10.0, (cname, dr.max(), dp.mean())


# ------------------------------------------------------------------ M5

def _object_rotation_errors(s, t, min_points=6):
    """Object rotation relative to its first frame vs truth (deg), in the
    truth world (a single camera cannot see an object's scale, its rotation is
    fully observable)."""
    from rexjaw.core.solve.transforms import group_to_world

    pts = _solved_points(s.project)
    tp = {q["id"]: np.array(q["pos"]) for q in t["points"] if not q["moving"]}
    k = [n for n in pts if n in tp]
    _, Ral, _ = Q.kabsch_sim(np.array([pts[n].pos for n in k]), np.array([tp[n] for n in k]))
    g = next(g for g in s.project.groups if g.kind == "object")
    fr = t["objects"]["mover"]["frames"]
    count = {}
    for pt in g.points:          # frames where >= min_points object points are tracked
        for tr in pt.tracks.values():
            for x in tr.frames:
                count[int(x)] = count.get(int(x), 0) + 1
    seen = {f for f, n in count.items() if n >= min_points}
    f0 = min(seen)
    M0 = Ral @ group_to_world(s.project, g, f0)[:3, :3]
    T0 = np.array(fr[str(f0)]["R_obj2world"])
    out = []
    for f, v in fr.items():
        if int(f) not in seen:
            continue
        Ms = Ral @ group_to_world(s.project, g, int(f))[:3, :3] @ M0.T
        Mt = np.array(v["R_obj2world"]) @ T0.T
        out.append(Q.rot_deg(Ms.T @ Mt))
    return np.array(out)


def test_M5_object_with_six_points_solves():
    """moving_object shot: 6 tracked points on the box (QA: every object point
    1000 px, object static although it turns 70 deg)."""
    s, t, ids = Q.project("moving_object", obj="mover", n_obj=12)
    grp = next(g for g in s.project.groups if g.kind == "object")
    assert len(grp.points) == 6
    res = solve(s.project, SolveOptions(solve_focal=True))
    Q.apply(s, res)
    grp = s.project.find(grp.id)
    errs = [res.report.per_point[p.id] for p in grp.points]
    assert max(errs) < 1.0, errs
    assert res.report.average_px < 0.5 and not res.report.warnings
    rot = _object_rotation_errors(s, t)        # 6 coplanar points, 0.3 px noise: ~1 deg
    assert np.median(rot) < 1.5 and rot.max() < 3.0, (np.median(rot), rot.max())


def test_M5_object_too_few_points_is_reported_not_garbage():
    s, t, ids = Q.project("moving_object", obj="mover", n_obj=4)
    grp = next(g for g in s.project.groups if g.kind == "object")
    res = solve(s.project, SolveOptions(solve_focal=True))
    assert any("object group needs at least 6 points" in w for w in res.report.warnings), res.report.warnings
    assert res.report.average_px < 1.0          # no 1000 px object points in the average
    Q.apply(s, res)
    assert not any(p.solved for p in s.project.find(grp.id).points)


# ------------------------------------------------------------------ m2

def test_m2_bad_solve_is_flagged_in_report_and_panel_text():
    """Zoom shot solved as a fixed 24 mm lens: QA saw 2.31 px reported like a good solve."""
    from rexjaw.ui.extensions.solve_panel import format_report

    s, t, _ = Q.project("zoom", focal_factor=0.8)
    res = solve(s.project, SolveOptions())
    rep = res.report
    assert rep.average_px > 1.0
    assert any("far above a good solve" in w for w in rep.warnings), rep.warnings
    assert "warning" in rep.summary()
    text = format_report(rep, s.project)
    assert text.startswith("WARNING") and "far above a good solve" in text


def test_m2_outlier_point_flagged_good_solve_clean():
    from rexjaw.core.scene import Track2D

    s, t, ids = Q.project("two_camera", n_points=28, seed=1)
    res = solve(s.project, SolveOptions(solve_focal=True))
    assert res.report.average_px < 0.5 and not res.report.warnings, res.report.warnings
    cid = s.project.cameras[0].id
    pid = next(i for i in ids.values() if list(s.project.find(i).tracks) == [cid])   # main camera only
    pt = s.project.find(pid)
    tr = pt.tracks[cid]
    xy = np.array(tr.xy, float)
    xy[len(xy) // 2:] += 16.0                       # the track jumps to another feature
    s.set_track(pid, cid, Track2D(list(tr.frames), xy, np.ones(len(xy), bool)))
    res = solve(s.project, SolveOptions(solve_focal=True))
    w = [x for x in res.report.warnings if "fit far worse than the rest" in x]
    assert w and pt.name in w[0], res.report.warnings


# ------------------------------------------------------------------ m9

def test_m9_readout_on_its_bound_is_flagged():
    """A constant-rate pan makes the readout unobservable (the skew is absorbed by
    the structure, QA m9); a readout clamped at 0 or 1 frame is reported."""
    from rexjaw.core.solve.api import SolveReport, quality_warnings

    rep = SolveReport(average_px=0.08, extra={"Cam.rs_readout": 0.0})
    assert any("not observable" in w for w in quality_warnings(rep))
    rep.extra["Cam.rs_readout"] = 0.61
    assert not quality_warnings(rep)
