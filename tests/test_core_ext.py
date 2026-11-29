"""The compiled C++ core loads and agrees with a NumPy reference."""
import numpy as np
import pytest

import rexjaw


def _core():
    try:
        return rexjaw.native()
    except ImportError:
        pytest.skip("C++ core not built (run tools/build_core.py)")


def test_version():
    assert _core().version() == "0.1.0"


def test_project_points_matches_numpy():
    core = _core()
    rng = np.random.default_rng(0)
    K = np.array([[1800.0, 0, 960], [0, 1800.0, 540], [0, 0, 1]])
    ang = 0.3
    R = np.array([[np.cos(ang), 0, np.sin(ang)], [0, 1, 0], [-np.sin(ang), 0, np.cos(ang)]])
    t = np.array([0.1, -0.2, 5.0])
    X = rng.normal(size=(500, 3))
    got = core.project_points(K, R, t, X)
    cam = X @ R.T + t
    ref = (cam @ K.T)[:, :2] / cam[:, 2:3]
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-9)


def test_behind_camera_is_nan_and_shapes_checked():
    core = _core()
    K, R = np.eye(3), np.eye(3)
    out = core.project_points(K, R, np.zeros(3), np.array([[0, 0, -1.0], [0, 0, 2.0]]))
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()
    with pytest.raises(ValueError):
        core.project_points(K, R, np.zeros(3), np.zeros((4, 2)))
