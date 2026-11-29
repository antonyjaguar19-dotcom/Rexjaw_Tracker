"""Phase 6 gate: pivot solver (static pivots, channel subsets, parenting).

A synthetic door swings on a hinge. With the pivot on the hinge and only ry
ticked the solve recovers the hinge angle within 0.05 degrees (tracking noise
0.1 px); the same shot solved with the default pivot (all six channels) gives
the same on-screen motion; convert_pivot keeps the motion identical.
"""
import numpy as np
import pytest

from rexjaw.core.solve import SolveOptions, convert_pivot, evaluate_error, solve
from rexjaw.core.solve import synthetic as sy
from rexjaw.core.solve.transforms import group_to_world, pivot_chain

N = 60


def _door(s):
    return next(g for g in s.project.groups if g.kind == "object")


def _screen_tracks(project, truth_rest=None):
    """Projected door points per frame from the project's current solve."""
    from rexjaw.core.solve.transforms import camera_to_world
    cam = project.cameras[0]
    door = next(g for g in project.groups if g.kind == "object")
    lens = project.lenses[0]
    W, H = project.extra["plate_size"][cam.id]
    fx = lens.focal_mm * W / cam.filmback[0]
    out = []
    for f in range(1, N + 1):
        M = camera_to_world(cam, f)
        T = group_to_world(project, door, f)
        X = np.array([p.pos for p in door.points])
        Xw = X @ T[:3, :3].T + T[:3, 3]
        xc = (Xw - M[:3, 3]) @ M[:3, :3]
        out.append(np.c_[W / 2 + fx * xc[:, 0] / -xc[:, 2], H / 2 - fx * xc[:, 1] / -xc[:, 2]])
    return np.array(out)


@pytest.fixture(scope="module")
def hinge_solve():
    s, truth, theta = sy.door_shot(N, noise=0.1)
    door = _door(s)
    s.set_attr(door.id, "pivot_pos", tuple(truth["hinge"]))
    s.set_attr(door.id, "solve_channels", "ry")
    res = solve(s.project, SolveOptions())
    s.batch("Solve", res.commands())
    return s, truth, theta, res


def test_gate_hinge_angle(hinge_solve):
    s, truth, theta, res = hinge_solve
    assert res.report.average_px < 0.2, res.report.summary()
    door = _door(s)
    f = np.arange(1, N + 1, dtype=float)
    err = door.curves["ry"].evaluate(f) - np.array([theta(x) for x in f])
    assert np.abs(err).max() < 0.05, np.abs(err).max()
    # unticked channels are never written
    assert set(door.curves) == {"ry"}


def test_gate_default_pivot_same_screen_motion(hinge_solve):
    s, truth, theta, res = hinge_solve
    hinge_screen = _screen_tracks(s.project)
    s2, _, _ = sy.door_shot(N, noise=0.1)
    res2 = solve(s2.project, SolveOptions())
    s2.batch("Solve", res2.commands())
    assert set(_door(s2).curves) == {"tx", "ty", "tz", "rx", "ry", "rz"}
    free_screen = _screen_tracks(s2.project)
    d = np.linalg.norm(hinge_screen - free_screen, axis=2)
    assert d.mean() < 0.15 and d.max() < 1.0, (d.mean(), d.max())


def test_convert_pivot_keeps_motion(hinge_solve):
    s, truth, theta, res = hinge_solve
    door = _door(s)
    before = [group_to_world(s.project, door, f) for f in range(1, N + 1)]
    e0 = evaluate_error(s.project, SolveOptions())
    s.batch("Convert pivot", convert_pivot(s.project, door.id, (12.0, -30.0, -350.0), (10.0, 25.0, -5.0)))
    after = [group_to_world(s.project, door, f) for f in range(1, N + 1)]
    assert np.abs(np.array(before) - np.array(after)).max() < 1e-9
    assert evaluate_error(s.project, SolveOptions()) == pytest.approx(e0, abs=1e-9)
    s.undo()
    assert door.pivot_pos == tuple(truth["hinge"]) and set(door.curves) == {"ry"}


def test_parenting_chain_and_loops():
    from rexjaw.api import Session
    from rexjaw.core.scene import Curve
    from rexjaw.core.solve.transforms import group_local_to_parent
    s = Session()
    a = s.add_group("object", pivot_pos=(10, 0, 0))
    b = s.add_group("object", pivot_pos=(0, 5, 0), pivot_parent_id=a.id, rotation_order="XYZ")
    s.set_curve(a.id, "ry", Curve([1, 10], [0, 90]))
    s.set_curve(b.id, "rx", Curve([1, 10], [0, 45]))
    M = group_to_world(s.project, b, 10)
    ref = group_local_to_parent(a, 10) @ group_local_to_parent(b, 10)
    assert np.allclose(M, ref)
    assert [g.id for g in pivot_chain(s.project, b.id)] == [a.id, b.id]
    with pytest.raises(ValueError):
        s.set_attr(a.id, "pivot_parent_id", b.id)   # would be a loop


def test_child_group_solved_through_parent_chain():
    """A group parented to the solved door: its motion is solved relative to
    the door's (held) motion."""
    s, truth, theta, = sy.door_shot(N, noise=0.1)[:3]
    door = _door(s)
    s.set_attr(door.id, "pivot_pos", tuple(truth["hinge"]))
    s.set_attr(door.id, "solve_channels", "ry")
    s.batch("Solve", solve(s.project, SolveOptions()).commands())
    # parent a new group (the door's points, re-tracked) to the door: with the
    # door motion in the chain the child needs no motion of its own
    handle = np.mean([p.pos for p in door.points[-3:]], axis=0)
    child = s.add_group("object", name="Handle", pivot_parent_id=door.id, pivot_pos=tuple(handle),
                        solve_channels="rx")
    for p in door.points[-3:]:
        q = s.add_point(child.id, name=p.name + " c")
        for cid, tr in p.tracks.items():
            s.set_track(q.id, cid, tr)
    res = solve(s.project, SolveOptions(groups=[child.id]))
    s.batch("Solve child", res.commands())
    f = np.arange(1, N + 1, dtype=float)
    assert set(child.curves) == {"rx"}
    rx = np.abs(child.curves["rx"].evaluate(f))
    assert rx.mean() < 0.5 and rx.max() < 2.0   # three points 8 cm apart: noise-limited
    assert res.report.average_px < 0.2
