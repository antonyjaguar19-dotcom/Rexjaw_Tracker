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
