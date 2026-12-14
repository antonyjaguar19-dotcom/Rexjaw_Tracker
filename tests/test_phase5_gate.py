"""Phase 5 gate: synthetic shots with known cameras, noise 0.2 px per axis.

free move, nodal, zoom (animated focal) and rolling shutter each solve to
< 0.3 px average; recovered focal within 0.5 %; a solve with a locked focal and
a locked camera tilt curve leaves those exactly unchanged.
"""
import numpy as np
import pytest

from rexjaw.core.scene import Curve
from rexjaw.core.solve import SolveOptions, evaluate_error, solve
from rexjaw.core.solve import synthetic as sy

N = 60
NOISE = 0.2


def _free_shot(seed=1, focal=40.0, start_focal=34.0):
    rng = np.random.default_rng(seed)
    cam = sy.SynthCamera("Cam", np.arange(1, N + 1), sy.free_move(N), focal=lambda s: focal)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, 80))], noise=NOISE, seed=seed)
    s.set_attr(s.project.lenses[0].id, "focal_mm", start_focal)
    return s, truth


def _apply(s, res):
    s.batch("Solve", res.commands())
    return s.project


def _aligned_path_error(cam, truth):
    """Camera centre error after a similarity alignment (gauge), relative to the path length."""
    from rexjaw.core.solve.geometry import umeyama
    tr = truth["cameras"][cam.name]
    f = tr["frames"].astype(float)
    C = np.stack([cam.curves[c].evaluate(f) for c in ("tx", "ty", "tz")], 1)
    sc, R, t = umeyama(C, tr["C"])
    err = np.linalg.norm(sc * C @ R.T + t - tr["C"], axis=1)
    return err.max() / np.linalg.norm(tr["C"][-1] - tr["C"][0])


def test_gate_free_move_and_focal():
    s, truth = _free_shot()
    res = solve(s.project, SolveOptions(solve_focal=True))
    rep = res.report
    assert rep.average_px < 0.3, rep.summary()
    f = rep.focal_mm["lens#1"]
    assert abs(f / 40.0 - 1) < 0.005, f
    assert rep.frames_solved == N
    p = _apply(s, res)
    assert evaluate_error(p, SolveOptions()) == pytest.approx(rep.average_px, rel=1e-6)
    assert _aligned_path_error(p.cameras[0], truth) < 0.01
    # one undo reverts the whole solve
    s.undo()
    assert not s.project.cameras[0].curves and s.project.lenses[0].focal_mm == 34.0


def test_gate_nodal_pan_and_focal():
    rng = np.random.default_rng(2)
    centre = np.array([10.0, 150.0, -30.0])
    cam = sy.SynthCamera("Cam", np.arange(1, N + 1), sy.nodal_pan(N, centre), focal=lambda s: 30.0)
    d = rng.normal(size=(150, 3))
    pts = d / np.linalg.norm(d, axis=1, keepdims=True) * rng.uniform(300, 2000, (150, 1)) + centre
    s, truth = sy.build([cam], [sy.SynthGroup("camera", pts)], noise=NOISE, seed=2)
    s.set_attr(s.project.lenses[0].id, "focal_mm", 26.0)
    res = solve(s.project, SolveOptions(mode="nodal", solve_focal=True))
    rep = res.report
    assert rep.average_px < 0.3, rep.summary()
    assert abs(rep.focal_mm["lens#1"] / 30.0 - 1) < 0.005
    p = _apply(s, res)
    c = p.cameras[0]
    # a nodal solve keeps the camera centre fixed
    tx = c.curves["tx"].values
    assert np.ptp(tx) < 1e-9
    # relative rotations match the truth (the world orientation is a free choice)
    from rexjaw.core.solve.transforms import euler_to_matrix
    tr = truth["cameras"]["Cam"]
    f = tr["frames"].astype(float)
    ang = np.stack([c.curves[k].evaluate(f) for k in ("rx", "ry", "rz")], 1)
    R = euler_to_matrix(ang, c.rotation_order)
    Rt = euler_to_matrix(tr["angles"], c.rotation_order)
    rel = np.einsum("nji,njk->nik", R[:1], R) , np.einsum("nji,njk->nik", Rt[:1], Rt)
    dif = np.einsum("nji,njk->nik", rel[0], rel[1])
    angle = np.degrees(np.arccos(np.clip((np.trace(dif, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    assert angle.max() < 0.05


def test_gate_zoom_animated_focal():
    rng = np.random.default_rng(3)
    zoom = lambda s: 35.0 + 20 * max(0.0, (s - 1) / (N - 1)) ** 1.5  # noqa: E731
    cam = sy.SynthCamera("Cam", np.arange(1, N + 1), sy.free_move(N), focal=zoom)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, 100))], noise=NOISE, seed=3)
    res = solve(s.project, SolveOptions(solve_focal=True, animated_focal=True))
    rep = res.report
    assert rep.average_px < 0.3, rep.summary()
    p = _apply(s, res)
    c = p.cameras[0]
    tr = truth["cameras"]["Cam"]
    f = c.curves["focal"].evaluate(tr["frames"].astype(float))
    assert np.max(np.abs(f / tr["focal"] - 1)) < 0.005


def test_gate_rolling_shutter():
    rng = np.random.default_rng(4)

    def pose(s):
        t = (s - 1) / (N - 1)
        return (np.array([-150 + 300 * t, 10 * np.sin(6 * t), -20 + 30 * t]),
                np.array([-3 + 2 * np.sin(2 * t), 15 - 30 * t, 3 * np.sin(5 * t)]))

    cam = sy.SynthCamera("Cam", np.arange(1, N + 1), pose, focal=lambda s: 35.0, rs=0.6)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, 100))], noise=NOISE, seed=4)
    s.set_attr(s.project.lenses[0].id, "focal_mm", 33.0)
    # without the readout model the error is clearly above the noise
    plain = solve(s.project, SolveOptions(solve_focal=True)).report
    res = solve(s.project, SolveOptions(solve_focal=True, solve_rolling_shutter=True))
    rep = res.report
    assert rep.average_px < 0.3, rep.summary()
    assert plain.average_px > rep.average_px + 0.05
    assert abs(rep.extra["Cam.rs_readout"] - 0.6) < 0.03
    assert abs(rep.focal_mm["lens#1"] / 35.0 - 1) < 0.005


def test_gate_locked_focal_and_tilt_unchanged():
    s, truth = _free_shot(seed=5, start_focal=40.0)
    p = s.project
    cam, lens = p.cameras[0], p.lenses[0]
    tr = truth["cameras"]["Cam"]
    tilt = Curve(tr["frames"], tr["angles"][:, 0], "spline")
    s.set_curve(cam.id, "rx", tilt)
    s.set_locked(cam.id, ["rx"])
    s.set_locked(lens.id, ["focal_mm"])
    before = cam.curves["rx"].copy()
    res = solve(p, SolveOptions(solve_focal=True))
    assert res.report.average_px < 0.3, res.report.summary()
    _apply(s, res)
    assert cam.curves["rx"] == before          # bit-identical curve
    assert lens.focal_mm == 40.0
    assert all(getattr(c, "channel", "") != "rx" for c in res.commands())
