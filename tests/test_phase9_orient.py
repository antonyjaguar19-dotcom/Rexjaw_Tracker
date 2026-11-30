"""Phase 9 gate: orientation tools leave reprojection unchanged (< 1e-6 px), one undo step."""
import numpy as np
import pytest

from rexjaw.core.geometry import orient, xform
from rexjaw.core.scene import Curve
from rexjaw.core.solve import transforms as T

from tests.phase9_util import solved_shot

N = 20


def _scene():
    s, truth, cam, pts = solved_shot(N, 15)
    p = s.project
    # an object group with an offset pivot, moving, and a child group parented to it
    g = s.add_group("object", pivot_pos=(30.0, 10.0, -400.0), pivot_rot=(5.0, 20.0, -3.0), camera_id=cam.id)
    child = s.add_group("object", pivot_pos=(50.0, 40.0, -380.0), pivot_parent_id=g.id, camera_id=cam.id)
    fr = list(range(1, N + 1))
    t = np.linspace(0, 1, N)
    for ch, v in zip(("tx", "ty", "tz", "rx", "ry", "rz"),
                     (20 * t, 5 * np.sin(3 * t), -10 * t, 4 * t, 30 * t, -6 * t)):
        g.curves[ch] = Curve(fr, v)
    child.curves["ry"] = Curve(fr, 50 * t)
    rng = np.random.default_rng(3)
    for grp in (g, child):
        for X in rng.uniform(-40, 40, (6, 3)) + np.array(grp.pivot_pos):
            pt = s.add_point(grp.id)
            pt.pos, pt.solved = tuple(X), True
    # a mocap-style animated point and a world mesh and a mesh on the object
    m1 = s.add_mesh("primitive:cube", translate=(10.0, 20.0, -300.0), rotate=(10.0, 20.0, 30.0), scale=(1, 2, 3))
    m2 = s.add_mesh("primitive:plane", group_id=g.id, translate=(30.0, 0.0, -400.0))
    s.add_constraint("distance", [], value=100.0)
    s.undo_stack.clear()
    return s, cam, (g, child), (m1, m2)


def _projections(s, cam):
    p = s.project
    out = []
    for f in range(1, N + 1):
        view = xform.camera_view(p, cam, f)
        _pts, xyz = xform.solved_points_world(p, f)
        uv, _ = view.project(xyz)
        out.append(uv)
        for m in p.meshes:
            from rexjaw.core.geometry.loader import mesh_data
            v = xform.apply(xform.mesh_to_world(p, m, f), mesh_data(p, m).vertices)
            out.append(view.project(v)[0])
    return np.concatenate(out)


@pytest.mark.parametrize("which", ["origin", "axis", "ground", "scale", "free"])
def test_orientation_tools_keep_reprojection(which):
    s, cam, (g, child), meshes = _scene()
    p = s.project
    before = _projections(s, cam)
    pts = [q for q in p.groups[0].points]
    W = lambda q: xform.point_world(p, q, 7)  # noqa: E731
    if which == "origin":
        S = orient.origin_at(W(pts[3]))
    elif which == "axis":
        S = orient.axis_through(W(pts[0]), W(pts[1]), "z")
    elif which == "ground":
        S = orient.ground_plane([W(q) for q in pts[:5]], [xform.camera_to_world(cam, 1)[:3, 3]])
    elif which == "scale":
        scale = 250.0 / np.linalg.norm(W(pts[1]) - W(pts[0]))
        S = orient.scale_from_distance(W(pts[0]), W(pts[1]), 250.0)
    else:
        R = T.euler_to_matrix([25.0, -40.0, 70.0], "XYZ")
        S = orient.about(orient.similarity(2.7, R, (100.0, -50.0, 30.0)), (5.0, 6.0, 7.0))
    depth = s.undo_stack.depth
    orient.apply_scene_transform(s, S)
    assert s.undo_stack.depth == depth + 1
    after = _projections(s, cam)
    err = np.nanmax(np.abs(after - before))
    print(f"{which}: max reprojection change {err:.2e} px")
    assert err < 1e-6
    # the tool did what it says
    if which == "origin":
        assert np.allclose(W(pts[3]), 0, atol=1e-9)
    elif which == "axis":
        d = W(pts[1]) - W(pts[0])
        assert np.allclose(d / np.linalg.norm(d), (0, 0, 1), atol=1e-9)
    elif which == "ground":
        assert abs(np.mean([W(q)[1] for q in pts[:5]])) < 1e-9  # best-fit plane through their centroid
        assert xform.camera_to_world(cam, 1)[1, 3] > 0
    elif which == "scale":
        assert np.linalg.norm(W(pts[1]) - W(pts[0])) == pytest.approx(250.0)
        assert p.constraints[0].value == pytest.approx(100.0 * scale)
    s.undo()
    assert np.nanmax(np.abs(_projections(s, cam) - before)) < 1e-9


def test_ground_plane_exact_for_coplanar_points():
    pts = np.array([[0, 5, 0], [100, 5, 0], [0, 5, 100], [50, 5, 70.0]])
    R = T.euler_to_matrix([20.0, 10.0, -15.0], "ZXY")
    tilted = pts @ R.T + (3, 4, 5)
    S = orient.ground_plane(tilted, up_hint=[(0, 500, 0) @ R.T + (3, 4, 5)])
    out = xform.apply(S, tilted)
    assert np.allclose(out[:, 1], 0, atol=1e-9)
