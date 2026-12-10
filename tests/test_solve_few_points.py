"""Free-move solves with few points and little parallax (artist report, 2 Dec 2026).

The artist's shot: a slow push-in, 7 points over 76 frames, about 1.2 degrees of
parallax. The solver wanted 12 points and 1.5 degrees and refused to start."""
import numpy as np
import pytest

from rexjaw.api import Session, Track2D
from rexjaw.core.solve import SolveOptions, solve

W, H, FB = 1920, 1080, 36.0
PTS = np.array([[-3.0, 1.2, -14], [-4.2, 0.6, -13], [-3.1, -1.6, -13.5], [0.8, 2.0, -15], [2.0, 0.9, -6.5],
                [2.9, -0.9, -9], [3.4, 0.4, -11], [-0.7, -0.6, -12]])


def make(n_points=7, n_frames=60, focal=38.0, tripod=False, start=35.0, noise=0.1):
    rng = np.random.default_rng(3)
    s = Session()
    lens = s.add_lens(focal_mm=start)
    cam = s.add_camera(lens_id=lens.id, first_frame=1, last_frame=n_frames, width=W, height=H,
                       filmback=(FB, FB * H / W))
    grp = s.add_group("camera", camera_id=cam.id)
    fx = focal * W / FB
    t = np.linspace(0, 1, n_frames)
    for X in PTS[:n_points]:
        yaw = np.radians(2.0 * t)
        C = np.zeros((n_frames, 3)) if tripod else np.stack([-0.05 * t, 0.02 * t, -0.9 * t], 1)
        d = X - C
        x = np.cos(yaw) * d[:, 0] - np.sin(yaw) * d[:, 2]
        z = np.sin(yaw) * d[:, 0] + np.cos(yaw) * d[:, 2]
        uv = np.stack([W / 2 - fx * x / z, H / 2 + fx * d[:, 1] / z], 1) + rng.normal(0, noise, (n_frames, 2))
        p = s.add_point(grp.id)
        s.set_track(p.id, cam.id, Track2D(np.arange(1, n_frames + 1), uv, np.ones(n_frames, bool)))
    return s, cam, lens


@pytest.mark.parametrize("n", [6, 7, 8])
def test_slow_push_in_with_few_points_solves_and_warns(n):
    s, cam, lens = make(n, start=38.0)
    rep = solve(s.project, SolveOptions()).report
    assert rep.frames_solved == 60 and rep.average_px < 0.5
    assert any("few points or little camera movement" in m for m in rep.warnings)


@pytest.mark.parametrize("n", [7, 8])
def test_direction_of_the_move_with_the_right_focal(n):
    # 6 points are not enough for this: the error is small but the direction is ~30 degrees off,
    # which is why every weak start warns.
    s, cam, lens = make(n, start=38.0)
    res = solve(s.project, SolveOptions())
    s.batch("Solve", res.commands())
    path = np.array([[cam.value(c, f) for c in ("tx", "ty", "tz")] for f in (1, 60)])
    d = path[1] - path[0]
    d /= np.linalg.norm(d)
    assert d[2] < -0.95, f"the camera moved forward, solved direction {d}"


def test_focal_from_seven_points_is_rough_and_warned_about():
    s, cam, lens = make(7, start=28.0)
    rep = solve(s.project, SolveOptions(solve_focal=True)).report
    assert rep.average_px < 0.5 and rep.warnings
    assert abs(rep.focal_mm[lens.name] - 38.0) < 0.2 * 38.0      # measured: 33.1 mm


def test_tripod_shot_is_not_solved_as_a_move():
    s, *_ = make(8, tripod=True)
    with pytest.raises(ValueError, match="Nodal"):
        solve(s.project, SolveOptions())


def test_too_few_points_says_how_many():
    s, *_ = make(5)
    with pytest.raises(ValueError, match="at most 5 are tracked together.*needs 6"):
        solve(s.project, SolveOptions())
