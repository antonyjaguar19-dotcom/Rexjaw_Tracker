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


def test_assemble_rgba_matches_numpy():
    core = _core()
    rng = np.random.default_rng(3)
    src = rng.uniform(-2, 70000, size=(12, 18, 5)).astype(np.float16)
    src[0, 0, 0] = np.float16(6e-6)   # subnormal half
    src[0, 1, 0] = np.float16("inf")
    # channel pick, no shrink: bit-exact copy
    out = core.assemble_rgba(src.view(np.uint16), [4, 2, 0, -1], 1).view(np.float16)
    assert np.array_equal(out[..., 0], src[..., 4]) and np.array_equal(out[..., 2], src[..., 0])
    assert np.all(out[..., 3] == 1.0)
    # 3x shrink: box mean, rounded to half
    small = rng.uniform(0, 4, size=(9, 12, 3)).astype(np.float16)
    got = core.assemble_rgba(small.view(np.uint16), [0, 1, 2, -1], 3).view(np.float16)
    ref = small.astype(np.float32).reshape(3, 3, 4, 3, 3).mean(axis=(1, 3)).astype(np.float16)
    assert got.shape == (3, 4, 4)
    np.testing.assert_array_equal(got[..., :3], ref)
    with pytest.raises(ValueError):
        core.assemble_rgba(small.view(np.uint16), [0, 1, 7, -1], 1)


def test_half_roundtrip_all_values():
    core = _core()
    allh = np.arange(65536, dtype=np.uint16).reshape(1, -1, 1)
    out = core.assemble_rgba(allh, [0, 0, 0, 0], 1)
    finite = np.isfinite(allh.view(np.float16)).reshape(-1)
    assert np.array_equal(out[0, finite, 0], allh[0, finite, 0])


def test_behind_camera_is_nan_and_shapes_checked():
    core = _core()
    K, R = np.eye(3), np.eye(3)
    out = core.project_points(K, R, np.zeros(3), np.array([[0, 0, -1.0], [0, 0, 2.0]]))
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()
    with pytest.raises(ValueError):
        core.project_points(K, R, np.zeros(3), np.zeros((4, 2)))
