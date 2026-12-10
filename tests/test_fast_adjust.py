"""The faster solver paths give the same answers as the plain ones."""
import numpy as np
import pytest

from rexjaw.core.adjust import pool
from rexjaw.core.adjust.search import AdjustSettings, ParamRange, run_adjustment
from rexjaw.core.solve import SolveOptions, solve
from rexjaw.core.solve.build import build_problem
from rexjaw.core.solve.bundle import Bundle

from tests.phase9_util import solved_shot


def _problem(n_frames=60, n_points=15):
    s, _t, cam, _p = solved_shot(n_frames, n_points)
    b = build_problem(s.project, SolveOptions(refine=True))
    p = b.problem
    p.o_active[:] = True
    p.fCH = b.final_fCH.copy()
    p.fPX[:] = True
    p.fG = b.final_fG.copy()
    st = b.state.copy()
    st.PX += np.random.default_rng(0).normal(0, 1e-3 * p.scale, st.PX.shape)
    return s, p, st


def test_exact_jacobian_matches_the_numeric_one(monkeypatch):
    _s, p, st = _problem(20)
    p.fCH[:, 6] = True
    L, sel = p.layout(), np.arange(p.n_obs)
    assert p._pinhole_only(sel)
    exact = p.jacobian(st, L, sel).toarray()
    monkeypatch.setattr(p, "_pinhole_only", lambda _s: False)
    numeric = p.jacobian(st, L, sel).toarray()
    assert np.abs(exact - numeric).max() < 1e-6 * np.abs(numeric).max()


@pytest.mark.parametrize("lam", [1e-4, 1.0])
def test_both_elimination_orders_give_the_same_step(monkeypatch, lam):
    _s, p, st = _problem()
    L, sel = p.layout(), np.arange(p.n_obs)
    b = Bundle(p)
    r, _ok = p.residuals(st, sel)
    J = p.jacobian(st, L, sel)
    assert b._row_first(L)
    fast = b._normal(J, r.reshape(-1), L)
    assert fast.get("rows")
    dx = b._solve(fast, L, lam)
    monkeypatch.setattr(b, "_row_first", lambda _l: False)
    plain = b._normal(J, r.reshape(-1), L)
    assert not plain.get("rows")
    dy = b._solve(plain, L, lam)
    assert np.abs(J @ (dx - dy)).max() < 1e-4 * np.abs(J @ dy).max()


def test_same_solve_with_either_order(monkeypatch):
    s, _p, _st = _problem()
    a = solve(s.project, SolveOptions(refine=True)).report.average_px
    monkeypatch.setattr(Bundle, "_row_first", lambda *_a: False)
    assert a == pytest.approx(solve(s.project, SolveOptions(refine=True)).report.average_px, abs=1e-6)


def test_search_reuses_its_workers_and_a_cancelled_pool_is_dropped():
    pool.close_idle()
    s, _t, cam, _p = solved_shot(10, 12)
    key = f"{cam.lens_id}:focal_mm"
    f = s.project.find(cam.lens_id).focal_mm
    st = AdjustSettings([ParamRange(key, f, f * 0.9, f * 1.1, 4)], workers=2, polish=False)
    r1 = run_adjustment(s.project, st)
    first = pool._idle
    assert first is not None and all(t.ok for t in r1.trials)
    r2 = run_adjustment(s.project, st)
    assert pool._idle is first
    assert [t.error for t in r1.trials] == [t.error for t in r2.trials]
    run_adjustment(s.project, st, cancel=lambda: True)
    assert pool._idle is not first
    pool.close_idle()
    assert pool._idle is None


def test_refined_trials_start_from_the_best_one():
    s, _t, cam, _p = solved_shot(10, 12)
    key = f"{cam.lens_id}:focal_mm"
    f = s.project.find(cam.lens_id).focal_mm
    r = run_adjustment(s.project, AdjustSettings([ParamRange(key, f, f * 0.8, f * 1.3, 6)], workers=1))
    assert all(t.start_blob is None for t in r.trials if t.stage == "grid")
    refined = [t for t in r.trials if t.stage == "refined"]
    assert refined and all(t.start_blob is not None for t in refined)
    assert r.best.values[key] == pytest.approx(f, rel=1e-3)
    blob, r.best.commands_blob = r.best.commands_blob, None       # solved again on demand, from the same start
    assert r.commands(s.project, r.best) and r.best.commands_blob is not None and blob
