"""Faults found by the Shot013 end-to-end run."""
import copy

import numpy as np
import pytest

from rexjaw.core.scene import Point, PointGroup, Project
from rexjaw.core.solve import SolveOptions, focal_tries, pipeline, solve
from rexjaw.core.solve.build import build_problem

from tests.phase9_util import solved_shot


def test_find_follows_every_list_edit():
    p = Project()
    g = PointGroup(name="g")
    p.groups.append(g)
    g.points += [Point(name=str(i)) for i in range(5)]
    ids = [q.id for q in g.points]
    assert [p.find(i).name for i in ids] == list("01234")
    del g.points[1]
    with pytest.raises(KeyError):
        p.find(ids[1])
    assert p.find(ids[4]).name == "4"
    g.points.reverse()
    assert [p.find(ids[i]).name for i in (0, 2, 3, 4)] == list("0234")
    twin = copy.deepcopy(p)
    assert twin.find(ids[0]) is not p.find(ids[0])
    p.groups.clear()
    with pytest.raises(KeyError):
        p.find(ids[0])


def test_a_second_try_may_place_points_the_first_one_could_not():
    """An earlier try used to leave every point it had not placed marked as fixed."""
    s, _t, _cam, _p = solved_shot(20, 15)
    b = build_problem(s.project, SolveOptions(solve_focal=True))
    p = b.problem
    free = p.fPX.copy()
    p.fPX[:] = False
    world = p.o_orow < 0
    _st, g = pipeline._solve_world(b, b.state.copy(), b.state.CH.copy(), world, np.zeros(p.n_obs, bool),
                                   SolveOptions(solve_focal=True), None, lambda *_a: None)
    assert g.tri[free].sum() >= 0.9 * free.sum()


def test_a_low_error_over_part_of_the_shot_does_not_win():
    class G:
        def __init__(self, n):
            self.reg = np.arange(100) < n

    part, whole = (1.9, None, G(20), {}), (2.1, None, G(100), {})
    assert pipeline._miss(whole) < pipeline._miss(part)


def test_tries_in_workers_give_the_same_answer(monkeypatch):
    s, _t, cam, _p = solved_shot(20, 15)
    monkeypatch.setattr(pipeline, "_avg_err", lambda p, st, f=pipeline._avg_err: f(p, st) + 1.5)   # forces the search
    opts = SolveOptions(solve_focal=True)
    monkeypatch.setattr(focal_tries, "MIN_OBS", 10 ** 9)
    here = solve(s.project, opts).report
    monkeypatch.setattr(focal_tries, "MIN_OBS", 0)
    workers = solve(s.project, opts).report
    assert workers.average_px == pytest.approx(here.average_px, abs=1e-6)
    assert workers.frames_solved == here.frames_solved


def test_one_stray_point_does_not_zoom_the_view_out():
    pytest.importorskip("PySide6")
    from rexjaw.ui.view3d.widget3d import _without_strays

    pts = np.random.default_rng(0).normal(0, 20, (100, 3))
    pts[7] = (4.3e6, 0, 0)
    assert len(_without_strays(pts)) == 99
    assert len(_without_strays(pts[:5])) == 5
