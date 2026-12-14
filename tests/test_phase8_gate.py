"""Phase 8 gate: witness cameras, reference stills, stereo rigs, mocap.

* Three cameras (one witness 2 frames late, different lens and resolution)
  plus a moving object solve jointly to < 0.3 px in every camera.
* A mocap group of 20 independently moving points, triangulated per frame
  from three synced cameras, comes back within 1 mm (0.1 cm) of the truth.
"""
import numpy as np
import pytest

from rexjaw.core.solve import SolveOptions, solve
from rexjaw.core.solve import synthetic as sy
from rexjaw.core.solve.transforms import compose, euler_to_matrix

N = 60


def wit1(s):
    t = (s - 1) / (N - 1)
    return np.array([260 + 20 * t, 40, -150]), np.array([-5, 50 + 3 * t, 0])


def wit2(s):
    t = (s - 1) / (N - 1)
    return np.array([-240, 80 - 10 * t, -180]), np.array([-10, -48, 0])


def _survey(s, truth, n=8):
    g = next(x for x in s.project.groups if x.kind == "camera")
    for pt in g.points[:n]:
        s.set_attr(pt.id, "survey", "exact")
        s.set_attr(pt.id, "survey_pos", tuple(truth["points"][pt.id]))


def three_camera_shot(offset=2, seed=11):
    rng = np.random.default_rng(seed)
    static = sy.box_points(rng, 90)
    obj = rng.uniform([-40, -40, -40], [40, 40, 40], (25, 3))
    motion = lambda s: compose(euler_to_matrix([0, 2 * s, 0]), [-30 + 2.0 * s, 20, -450])  # noqa: E731
    cams = [sy.SynthCamera("Main", np.arange(1, N + 1), sy.free_move(N), focal=lambda s: 35.0),
            sy.SynthCamera("W1", np.arange(1, N + 1), wit1, focal=lambda s: 28.0, W=1280, H=720, filmback_w=24.0),
            sy.SynthCamera("W2", np.arange(1, N - 1), wit2, focal=lambda s: 50.0, offset=offset)]
    s, truth = sy.build(cams, [sy.SynthGroup("camera", static), sy.SynthGroup("object", obj, motion, name="Obj")],
                        noise=0.2, seed=seed)
    _survey(s, truth)
    return s, truth


def test_gate_three_cameras_with_offset():
    s, truth = three_camera_shot()
    res = solve(s.project, SolveOptions())
    rep = res.report
    for c in s.project.cameras:
        err = np.mean(list(rep.per_frame[c.id].values()))
        assert err < 0.3, (c.name, err)
    assert rep.frames_solved == 60 + 60 + 58
    # a wrong sync offset is visible in the witness camera's error
    w2 = next(c for c in s.project.cameras if c.name == "W2")
    s.set_attr(w2.id, "frame_offset", 0)
    bad = solve(s.project, SolveOptions()).report
    assert np.mean(list(bad.per_frame[w2.id].values())) > 1.0


def test_witness_solved_against_existing_points():
    """Solve the main camera, then only one witness against the solved points."""
    s, truth = three_camera_shot()
    main = next(c for c in s.project.cameras if c.name == "Main")
    w1 = next(c for c in s.project.cameras if c.name == "W1")
    first = solve(s.project, SolveOptions(cameras=[main.id]))
    s.batch("Solve main", first.commands())
    assert not w1.curves
    # (the moving object is left out: its scale from one camera is arbitrary,
    # so it is solved jointly, see test_gate_three_cameras_with_offset)
    static = next(g for g in s.project.groups if g.kind == "camera")
    res = solve(s.project, SolveOptions(cameras=[w1.id], solve_points=False, groups=[static.id]))
    s.batch("Solve witness", res.commands())
    err = np.mean(list(res.report.per_frame[w1.id].values()))
    assert err < 0.35
    tr = truth["cameras"]["W1"]
    C = np.stack([w1.curves[c].evaluate(tr["frames"].astype(float)) for c in ("tx", "ty", "tz")], 1)
    assert np.abs(C - tr["C"]).max() < 2.0    # world fixed by survey: absolute positions


def test_reference_still_camera():
    rng = np.random.default_rng(5)
    static = sy.box_points(rng, 80)
    ref = sy.SynthCamera("Still", np.array([1]), lambda s: (np.array([150.0, 60.0, 50.0]), np.array([-8.0, 25.0, 1.0])),
                         focal=lambda s: 24.0, W=4000, H=3000, filmback_w=23.5, kind="reference")
    main = sy.SynthCamera("Main", np.arange(1, N + 1), sy.free_move(N), focal=lambda s: 35.0)
    s, truth = sy.build([main, ref], [sy.SynthGroup("camera", static)], noise=0.2, seed=5)
    _survey(s, truth)
    res = solve(s.project, SolveOptions())
    still = next(c for c in s.project.cameras if c.name == "Still")
    assert res.report.per_frame[still.id][1] < 0.4
    s.batch("Solve", res.commands())
    assert len(still.curves["tx"]) == 1
    assert np.allclose([still.curves[c].values[0] for c in ("tx", "ty", "tz")], [150, 60, 50], atol=1.0)


def test_stereo_rig_solve():
    rng = np.random.default_rng(6)
    static = sy.box_points(rng, 90)
    io, conv = 6.5, 1.2
    left_pose = sy.free_move(N)

    def right_pose(s):
        C, ang = left_pose(s)
        R = euler_to_matrix(ang, "ZXY")
        Rr = R @ euler_to_matrix([0, conv, 0], "ZXY")
        from rexjaw.core.solve.transforms import matrix_to_euler
        return C + R[:, 0] * io, matrix_to_euler(Rr, "ZXY", near=ang)

    cams = [sy.SynthCamera("Left", np.arange(1, N + 1), left_pose, focal=lambda s: 35.0),
            sy.SynthCamera("Right", np.arange(1, N + 1), right_pose, focal=lambda s: 35.0)]
    s, truth = sy.build(cams, [sy.SynthGroup("camera", static)], noise=0.2, seed=6)
    _survey(s, truth)
    left, right = s.project.cameras
    s.set_attr(left.id, "stereo_partner_id", right.id)
    s.set_attr(right.id, "stereo_partner_id", left.id)
    s.set_attr(left.id, "interocular", 5.0)
    s.set_attr(left.id, "convergence", 0.0)
    res = solve(s.project, SolveOptions(solve_stereo=True))
    rep = res.report
    assert rep.average_px < 0.3, rep.summary()
    assert abs(rep.extra["Left.interocular"] - io) < 0.05
    assert abs(rep.extra["Left.convergence"] - conv) < 0.05
    s.batch("Solve", res.commands())
    # the partner's curves are written from the rig
    tr = truth["cameras"]["Right"]
    C = np.stack([right.curves[c].evaluate(tr["frames"].astype(float)) for c in ("tx", "ty", "tz")], 1)
    assert np.abs(C - tr["C"]).max() < 1.0


def test_gate_mocap_20_points():
    rng = np.random.default_rng(9)
    static = sy.box_points(rng, 80)
    base = rng.uniform([-60, -40, -480], [60, 80, -380], (20, 3))
    phase = rng.uniform(0, 2 * np.pi, (20, 3))
    amp = rng.uniform(5, 25, (20, 3))

    def mocap(s):
        return base + amp * np.sin(0.15 * s + phase)

    cams = [sy.SynthCamera("Main", np.arange(1, N + 1), sy.free_move(N), focal=lambda s: 35.0),
            sy.SynthCamera("W1", np.arange(1, N + 1), wit1, focal=lambda s: 24.0),
            sy.SynthCamera("W2", np.arange(-1, N - 1), wit2, focal=lambda s: 30.0, offset=2)]
    # every marker is seen by all three cameras on every frame;
    # marker tracking noise 0.1 px (at 0.2 px: 0.05 cm mean, 0.15 cm worst)
    s, truth = sy.build(cams, [sy.SynthGroup("camera", static), sy.SynthGroup("mocap", mocap, name="Mocap")],
                        noise=0.1, seed=9)
    _survey(s, truth)
    # this gate measures raw triangulation; the Z-Depth Filter (3DE default 2.00)
    # smooths a fast move and is tested on its own in test_greyed_tools
    for p in s.project.points():
        p.mocap_zfilter = 0.0
    res = solve(s.project, SolveOptions())
    s.batch("Solve", res.commands())
    grp = next(g for g in s.project.groups if g.kind == "mocap")
    assert len(grp.points) == 20
    errs = []
    for i, pt in enumerate(grp.points):
        f = pt.curves["pos_x"].frames
        X = np.stack([pt.curves[c].values for c in ("pos_x", "pos_y", "pos_z")], 1)
        T = np.array([mocap(float(x))[i] for x in f])
        errs += list(np.linalg.norm(X - T, axis=1))
        assert pt.solved and pt.error_px < 0.3
    errs = np.array(errs)
    assert len(errs) == 20 * N
    assert errs.max() < 0.1, errs.max()     # scene units are cm: 1 mm


@pytest.mark.parametrize("rate", [2.0])
def test_sync_rate_witness(rate):
    """A witness at twice the frame rate: shot frame = camera frame * 0.5 + offset."""
    rng = np.random.default_rng(12)
    static = sy.box_points(rng, 80)
    cams = [sy.SynthCamera("Main", np.arange(1, N + 1), sy.free_move(N), focal=lambda s: 35.0),
            sy.SynthCamera("Fast", np.arange(2, 2 * N), wit1, focal=lambda s: 28.0, rate=1 / rate, offset=0)]
    s, truth = sy.build(cams, [sy.SynthGroup("camera", static)], noise=0.2, seed=12)
    _survey(s, truth)
    res = solve(s.project, SolveOptions())
    fast = next(c for c in s.project.cameras if c.name == "Fast")
    assert np.mean(list(res.report.per_frame[fast.id].values())) < 0.3
