"""Infinitely Distant points (3DE): they steer the camera's rotation and never
its position."""
from __future__ import annotations

import numpy as np
import pytest

from rexjaw.core.solve import SolveOptions, evaluate_error, solve
from rexjaw.core.solve import synthetic as sy
from rexjaw.core.solve import transforms as T

FRAMES = 30


def arc(s):
    """A move that keeps the near points in view."""
    t = (s - 1) / (FRAMES - 1)
    return (np.array([-90 + 180 * t, 15 * np.sin(2 * np.pi * t), 40 * t - 20]),
            np.array([-1 + 2 * np.sin(1.5 * t), -10 + 20 * t, 2 * np.sin(3 * t)]))


def far_points(n, seed=3, dist=3.0e7):
    """Mountains: directions in front of the camera, 300 km away."""
    rng = np.random.default_rng(seed)
    d = np.stack([rng.uniform(-0.25, 0.25, n), rng.uniform(-0.05, 0.22, n), -np.ones(n)], 1)
    return d / np.linalg.norm(d, axis=1, keepdims=True) * dist


def shot(near=14, far=8, noise=0.3, motion=None, seed=4):
    rng = np.random.default_rng(seed)
    cam = sy.SynthCamera("Cam", np.arange(1, FRAMES + 1), motion or arc, focal=lambda s: 35.0)
    X = np.concatenate([sy.box_points(rng, near, (-90, -60, -600), (90, 60, -250)), far_points(far)]) if near else far_points(far)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", X, name="Set")], noise=noise, seed=seed)
    pts = list(s.project.points())
    for p in pts[near:]:
        p.infinite = True
    tracked = lambda ps: [p for p in ps if p.tracks]
    return s, truth, tracked(pts[:near]), tracked(pts[near:])


def poses(project):
    cam = project.cameras[0]
    return [T.camera_to_world(cam, float(f)) for f in range(1, FRAMES + 1)]


def rotation_error(project, truth_motion):
    """Mean angle (deg) between solved and true camera turns since frame 1."""
    P = poses(project)
    Q = [T.compose(T.euler_to_matrix(a, "ZXY"), c) for c, a in (truth_motion(float(f)) for f in range(1, FRAMES + 1))]
    out = []
    for a, b in zip(P[1:], Q[1:]):
        d = (P[0][:3, :3].T @ a[:3, :3]).T @ (Q[0][:3, :3].T @ b[:3, :3])
        out.append(np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))))
    return float(np.mean(out))


def run(s, **kw):
    res = solve(s.project, SolveOptions(refine=False, **kw))
    s.batch("Solve", res.commands())
    return res


def test_far_points_join_the_solve():
    s, _t, near, far = shot()
    res = run(s)
    assert res.report.average_px < 0.6
    for p in far:
        assert p.solved and 0 < p.error_px < 1.0
        assert p.id in res.report.per_point               # measured, not a made-up 0
        assert len(p.errors)
    assert evaluate_error(s.project) == pytest.approx(res.report.average_px, abs=0.1)


def test_far_points_make_the_rotation_better():
    move = arc
    with_far, without = [], []
    for seed in range(4):
        s, *_ = shot(near=12, far=12, noise=0.8, motion=move, seed=seed)
        run(s)
        with_far.append(rotation_error(s.project, move))
        s, _t, _n, far = shot(near=12, far=12, noise=0.8, motion=move, seed=seed)
        s.remove([p.id for p in far])
        run(s)
        without.append(rotation_error(s.project, move))
    assert np.mean(with_far) < 0.8 * np.mean(without), (with_far, without)


def test_far_points_never_move_the_camera():
    """Their image does not depend on the camera position at all."""
    from rexjaw.core.solve.build import build_problem
    from rexjaw.core.solve.initialize import place_infinite

    s, _t, _near, _far = shot(noise=0.0)
    run(s)
    b = build_problem(s.project, SolveOptions(refine=True))
    p, st = b.problem, b.state
    place_infinite(p, st)
    sel = np.nonzero(p.pt_inf[p.o_pt])[0]
    a, _ = p.predict(st, sel)
    moved = st.copy()
    moved.CH[:, :3] += (500.0, -80.0, 900.0)
    c, _ = p.predict(moved, sel)
    assert len(sel) and np.abs(a - c).max() < 1e-9


def test_refining_a_solve_keeps_it():
    s, *_ = shot()
    first = run(s).report.average_px
    res = solve(s.project, SolveOptions(refine=True))
    assert res.report.average_px == pytest.approx(first, abs=0.02)


def test_few_near_points_start_with_the_help_of_far_ones():
    s, _t, near, far = shot(near=7, far=10, noise=0.1)
    res = run(s)
    assert all(p.solved for p in far)
    assert res.report.frames_solved == FRAMES


def test_only_far_points_give_a_rotation():
    move = arc
    s, _t, _n, far = shot(near=0, far=14, noise=0.1, motion=move)
    res = run(s)
    assert any("only the camera's rotation" in w for w in res.report.warnings)
    assert all(p.solved for p in far) and res.report.average_px < 0.5
    assert rotation_error(s.project, move) < 0.1


def test_nodal_shot_with_far_points():
    move = sy.nodal_pan(FRAMES)
    s, _t, near, far = shot(near=10, far=10, noise=0.1, motion=move)
    res = run(s, mode="nodal")
    assert res.report.average_px < 0.5
    assert len(far) and all(p.solved for p in near + far)


def test_solved_focal():
    s, _t, near, far = shot(noise=0.1)
    s.project.lenses[0].focal_mm = 33.0
    res = run(s, solve_focal=True)
    assert s.project.lenses[0].focal_mm == pytest.approx(35.0, abs=0.5)
    assert res.report.average_px < 0.3
