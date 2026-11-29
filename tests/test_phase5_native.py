"""rexjaw._solve agrees with the NumPy fallback, and a solve gives the same
answer on both paths."""
import numpy as np
import pytest

from rexjaw.core.solve import native


def _mod():
    if not native.available():
        pytest.skip("rexjaw._solve not built (run tools/build_core.py)")
    return native._mod


def test_project_matches_numpy():
    mod = _mod()
    rng = np.random.default_rng(0)
    n = 5000
    from rexjaw.core.solve.transforms import euler_to_matrix
    R = euler_to_matrix(rng.uniform(-60, 60, (n, 3)))
    C = rng.normal(size=(n, 3))
    X = C + np.einsum("nij,nj->ni", R, np.c_[rng.normal(size=(n, 2)), -rng.uniform(2, 9, n)])
    intr = np.c_[rng.uniform(800, 3000, n), rng.uniform(800, 3000, n), rng.uniform(500, 1500, (n, 2))]
    got = mod.project(R, C, intr, X)
    uv, d = native.project_numpy(R, C, intr, X)
    np.testing.assert_allclose(got[:, :2], uv, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(got[:, 2], d, rtol=1e-12)
    with pytest.raises(ValueError):
        mod.project(R[:10], C, intr, X)


def test_point_blocks_match_numpy():
    mod = _mod()
    rng = np.random.default_rng(1)
    J = rng.normal(size=(3000, 2, 3))
    pt = rng.integers(0, 200, 3000)
    np.testing.assert_allclose(mod.point_blocks(J, pt, 200), native.point_blocks_numpy(J, pt, 200), rtol=1e-12)


def test_solve_same_on_both_paths(monkeypatch):
    _mod()
    from rexjaw.core.solve import SolveOptions, solve
    from rexjaw.core.solve import synthetic as sy
    rng = np.random.default_rng(3)
    cam = sy.SynthCamera("Cam", np.arange(1, 31), sy.free_move(30), focal=lambda s: 35.0)
    s, _ = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, 60))], noise=0.2, seed=3)
    a = solve(s.project, SolveOptions()).report.average_px
    monkeypatch.setattr(native, "_mod", None)
    b = solve(s.project, SolveOptions()).report.average_px
    assert a == pytest.approx(b, abs=1e-6)
