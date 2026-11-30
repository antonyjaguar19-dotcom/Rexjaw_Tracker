"""Fix round 2 regressions (docs/QA_REPORT.md, "Re-test after fix round 1")."""
import numpy as np
import pytest

from rexjaw.core.solve import transforms as T


@pytest.mark.parametrize("order", T.ROTATION_ORDERS)
def test_N1_euler_exact_gimbal_lock_rebuilds_matrix(order):
    # A rest pose of exactly +-90 deg on the middle axis (an object group's
    # identity pose after the Y-up -> Z-up turn) must decompose into angles
    # that rebuild the same matrix; before the fix it came back 180 deg off.
    j = T._AX[order[1]]
    for mid in (90.0, -90.0):
        ang = np.zeros(3)
        ang[j] = mid
        R = T.euler_to_matrix(ang, order)
        for near in (None, ang + 5.0):
            e = T.matrix_to_euler(R, order, near=near)
            assert np.abs(T.euler_to_matrix(e, order) - R).max() < 1e-9


def test_N1_qa_moving_object_rest_pose():
    # Object group at frame 1001 of QA's moving_object solve, Y-up -> Z-up.
    # Its -1 entry is 1 - 1e-16 off, which arcsin turned into cos(mid) = 1.5e-8:
    # past the lock threshold, so the other angles were read from 1e-17 noise.
    R = np.array([[1.0, 7.84623207e-17, -6.54506070e-17],
                  [3.89082253e-17, 3.26986513e-18, -0.9999999999999999],
                  [-3.01335941e-17, 1.0, 5.19874192e-18]])
    for near in (None, [88.5, 88.5, 88.8]):
        e = T.matrix_to_euler(R, "ZXY", near=near)
        assert np.abs(T.euler_to_matrix(e, "ZXY") - R).max() < 1e-9


@pytest.mark.parametrize("order", T.ROTATION_ORDERS)
def test_N1_unwrap_starts_continuous_from_a_locked_frame(order):
    # Frame 0 exactly gimbal-locked, then a turn about the first axis: every
    # frame must rebuild its matrix and the curve must not jump at frame 0.
    k, j = T._AX[order[0]], T._AX[order[1]]
    ang = np.zeros((20, 3))
    ang[:, j] = 90.0
    ang[:, k] = np.linspace(0.0, 60.0, 20)
    ang[1:, j] -= np.linspace(0.5, 10.0, 19)
    R = T.euler_to_matrix(ang, order)
    raw = T.matrix_to_euler(R, order)
    out = T.unwrap_euler(raw, order)
    assert np.abs(T.euler_to_matrix(out, order) - R).max() < 1e-9
    assert np.abs(np.diff(out, axis=0)).max() < 15.0


def test_N1_blender_object_group_round_trip(tmp_path):
    # Blender export of an object group that starts at its rest pose.
    from rexjaw.core.export.blender import build_data
    from rexjaw.core.export.transforms import Y_TO_Z_UP, compose

    class G:  # minimal stand-in for scene_eval's group snapshot
        pass

    n = 12
    mats = np.tile(np.eye(4), (n, 1, 1))
    mats[:, :3, :3] = T.euler_to_matrix(np.c_[np.zeros(n), np.linspace(0, 70, n), np.zeros(n)], "ZXY")
    mats[:, :3, 3] = np.c_[np.linspace(0, 2.6, n), np.zeros(n), np.zeros(n)]

    g = G()
    g.name, g.kind, g.animated, g.points, g.matrices = "Object Group 1", "object", True, [], mats
    g.node = G()
    g.node.rotation_order, g.node.id = "ZXY", "g1"

    class Snap:
        cameras, meshes, groups = [], [], [g]
        out_frames = np.arange(1001, 1001 + n)
        units, fps = "m", 24.0

        class options:
            shot_name = ""

    d = build_data(Snap)["groups"][0]
    back = compose(np.array(d["location"]), np.array(d["rotation_deg"]), d["rotation_order"])
    assert np.abs(back - Y_TO_Z_UP @ mats).max() < 1e-8


@pytest.mark.parametrize("fail_flag, code", [(False, 0), (True, 5)])
def test_N2_cli_solve_prints_warnings_and_can_fail_on_them(monkeypatch, capsys, fail_flag, code):
    # QA N2: `rexjaw solve` counted warnings ("1 warning(s), see the report") but
    # never printed them. They now go to stderr in full; --fail-on-warning exits 5.
    import types

    import rexjaw.core.solve as solve_pkg
    from rexjaw import cli

    text = "zoom focal is poorly determined and cannot be trusted"
    report = types.SimpleNamespace(summary=lambda: "average 0.1 px - 1 warning(s), see the report",
                                   messages=[], warnings=[text], average_px=0.1)
    res = types.SimpleNamespace(report=report, commands=lambda: [])

    class FakeSession:
        project = None

        def batch(self, *_a):
            pass

        def save(self, path):
            return path

    monkeypatch.setattr(cli, "_open", lambda path: FakeSession())
    monkeypatch.setattr(solve_pkg, "solve", lambda project, opts, progress=None: res)
    argv = ["solve", "shot.rjt", "-q"] + (["--fail-on-warning"] if fail_flag else [])
    assert cli.main(argv) == code
    assert "WARNING: " + text in capsys.readouterr().err
