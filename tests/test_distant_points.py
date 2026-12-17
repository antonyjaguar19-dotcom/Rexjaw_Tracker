"""Distant points whose rays hardly open up stay in the solve with a weak depth, points that
cannot be placed are named, and Point Finetuning leaves rolling-shutter points right."""
from __future__ import annotations

import numpy as np

from rexjaw.core.geometry import xform
from rexjaw.core.scene import Track2D
from rexjaw.core.solve import SolveOptions, solve
from rexjaw.core.solve import synthetic as sy

FRAMES = 30


def arc(s):
    t = (s - 1) / (FRAMES - 1)
    return (np.array([-60 + 120 * t, 12 * np.sin(2 * np.pi * t), 40 * t - 20]),
            np.array([-1 + 2 * np.sin(1.5 * t), -6 + 12 * t, 2 * np.sin(3 * t)]))


def shot(depths, noise=0.1):
    rng = np.random.default_rng(2)
    near = sy.box_points(rng, 16, (-90, -60, -600), (90, 60, -250))
    far = np.array([[d * rng.uniform(-0.12, 0.12), d * rng.uniform(-0.05, 0.1), -d] for d in depths])
    cam = sy.SynthCamera("Cam", np.arange(1, FRAMES + 1), arc, focal=lambda s: 35.0)
    s, truth = sy.build([cam], [sy.SynthGroup("camera", np.concatenate([near, far]), name="Set")], noise=noise)
    return s, list(s.project.points())[16:], far


def test_distant_points_are_kept_and_named():
    depths = [9.0e3, 1.2e4, 2.0e4, 4.0e4, 9.0e4]
    s, pts, far = shot(depths)
    r = solve(s.project, SolveOptions())
    s.batch("Solve", r.commands())
    assert all(p.solved for p in pts)
    assert not r.report.lost_points
    weak = set(r.report.weak_points)
    assert {p.id for p in pts} <= weak
    assert all(0 < v < 1.0 for v in r.report.weak_points.values())
    note = next(m for m in r.report.messages if "weak depth" in m)
    assert all(p.name in note for p in pts)
    assert r.report.average_px < 0.2
    assert all(p.error_px < 0.3 for p in pts)
    near = [p for p in s.project.points() if p.id not in weak]
    assert len(near) >= 14                          # the others are not called weak


def test_distant_points_are_named_when_the_cameras_are_left_alone(monkeypatch):
    """Points placed with the cameras held take no part in the final bundle. They are the
    weakest of all, so they must be called weak too."""
    from rexjaw.core.solve import pipeline
    keep = pipeline._keep_weak_points

    def held(b, st, g, *rest):
        st = keep(b, st, g, *rest)
        far = [i for i, node in enumerate(b.point_nodes) if node.id in ids]
        b.problem.o_active = b.problem.o_active & ~np.isin(b.problem.o_pt, far)
        return st

    monkeypatch.setattr(pipeline, "_keep_weak_points", held)
    s, pts, _far = shot([9.0e3, 2.0e4, 9.0e4])
    ids = {p.id for p in pts}
    r = solve(s.project, SolveOptions())
    s.batch("Solve", r.commands())
    assert all(p.solved for p in pts)
    assert ids <= set(r.report.weak_points)


def test_a_point_seen_once_is_named_as_missing():
    s, pts, _far = shot([9.0e3])
    cam = s.project.cameras[0]
    p = list(s.project.points())[0]
    t = p.tracks[cam.id]
    s.set_track(p.id, cam.id, Track2D(t.frames[:1], t.xy[:1], [True]))
    r = solve(s.project, SolveOptions())
    assert r.report.lost_points == [p.id]
    assert any(p.name in m and "could not be calculated" in m for m in r.report.messages)


def test_point_finetuning_respects_rolling_shutter():
    def whip(s):
        return (np.array([-60 + 4.0 * s, 10 * np.sin(s / 5), 0.0]),
                np.array([2 * np.sin(s / 4), 14 * np.sin(s / 6), 0.0]))

    rng = np.random.default_rng(5)
    X = sy.box_points(rng, 60, (-300, -80, -700), (300, 80, -300))
    cam = sy.SynthCamera("Cam", np.arange(1, FRAMES + 1), whip, focal=lambda s: 35.0, rs=0.45)
    s, _truth = sy.build([cam], [sy.SynthGroup("camera", X, name="Set")], noise=0.05)
    opts = SolveOptions(solve_rolling_shutter=True)

    def positions(passes):
        s.project.point_finetune = passes
        r = solve(s.project, opts)
        s.batch("Solve", r.commands())
        got = np.array([p.pos for p in s.project.points() if p.solved])
        s.undo_stack.undo()
        return got

    size = 600.0
    assert np.abs(positions(2) - positions(0)).max() < 0.002 * size


def test_rolling_shutter_pose_is_the_frames_own_pose_in_the_middle_row():
    cam = sy.SynthCamera("Cam", np.arange(1, FRAMES + 1), arc, focal=lambda s: 35.0)
    s, _ = sy.build([cam], [sy.SynthGroup("camera", np.array([[0.0, 0.0, -400.0]]), name="Set")], noise=0.0)
    c = s.project.cameras[0]
    from rexjaw.core.solve import transforms as T
    s.batch("pose", [])
    assert xform.row_time(c, 500.0, 1080.0) == 0.0            # no rolling shutter
    assert np.allclose(xform.camera_pose_at(c, 5.0, 0.0), T.camera_to_world(c, 5.0))
