"""Phase 7 engine: parameter list, value commands, parallel search, gate."""
import threading
import time

import numpy as np
import pytest

from rexjaw.core.adjust import params as P
from rexjaw.core.adjust.search import AdjustSettings, ParamRange, default_ranges, run_adjustment
from test_phase7_shot import DIST, TRUE_DIST, TRUE_FOCAL, make_shot


@pytest.fixture(scope="module")
def shot():
    return make_shot()


def test_parameter_list_and_value_commands():
    s, _ = make_shot(frames=4, points=10, presolve=False)
    p = s.project
    lens, cam = p.lenses[0], p.cameras[0]
    defs = {d.key: d for d in P.list_parameters(p)}
    for f in ("focal_mm", "center_x", "center_y", f"dist:{DIST}", "dist:Curvature X"):
        assert f"{lens.id}:{f}" in defs
    for f in ("filmback_w", "filmback_h", "rs_readout"):
        assert f"{cam.id}:{f}" in defs
    assert defs[f"{lens.id}:dist:Anamorphic Squeeze"].current == 1.0      # model default
    assert defs[f"{lens.id}:focal_mm"].solver_flag == "focal"
    before = p.to_dict()
    vals = {f"{lens.id}:focal_mm": 42.0, f"{lens.id}:dist:{DIST}": 0.1, f"{lens.id}:center_y": 0.2,
            f"{cam.id}:filmback_w": 30.0, f"{cam.id}:rs_readout": 0.5}
    s.batch("Apply", P.value_commands(p, vals))
    assert lens.focal_mm == 42.0 and lens.distortion[DIST] == 0.1 and lens.center_offset == (0.0, 0.2)
    assert cam.filmback[0] == 30.0 and cam.rs_readout == 0.5 and cam.rolling_shutter
    assert all(P.get_value(p, k) == pytest.approx(v) for k, v in vals.items())
    s.undo()                                     # one undo step
    assert p.to_dict() == before
    from rexjaw.core.scene import Curve
    s.set_curve(lens.id, "focal_mm", Curve([1, 4], [30, 40]))
    assert {d.key: d for d in P.list_parameters(p)}[f"{lens.id}:focal_mm"].animated
    assert len(default_ranges(p)) == len(P.list_parameters(p))


def test_gate_brute_force_focal_and_distortion(shot):
    """Gate: known 35 mm and distortion 0.04; brute force 20..60 mm finds the
    focal within 0.2 mm and the distortion within 5 %."""
    s, _ = shot
    lens = s.project.lenses[0]
    fk, dk = f"{lens.id}:focal_mm", f"{lens.id}:dist:{DIST}"
    st = AdjustSettings([ParamRange(fk, 30.0, 20.0, 60.0, 21),       # 2 mm grid: 35 is not on it
                         ParamRange(dk, 0.0, -0.1, 0.1, 9)], mode="brute")
    before = s.project.to_dict()
    seen = []
    res = run_adjustment(s.project, st, progress=lambda d, n, t, b: seen.append((d, n)))
    assert s.project.to_dict() == before          # the project is only read
    b = res.best
    print(f"\nGATE brute: {len(res.trials)} trials in {res.seconds:.1f} s, focal {b.values[fk]:.3f} mm, "
          f"distortion {b.values[dk]:.5f}, error {b.error:.4f} px, "
          f"5% range focal {res.uncertainty(fk)}, distortion {res.uncertainty(dk)}")
    assert abs(b.values[fk] - TRUE_FOCAL) < 0.2
    assert abs(b.values[dk] - TRUE_DIST) < 0.05 * TRUE_DIST
    assert sum(t.stage == "grid" for t in res.trials) == 21 * 9
    assert len(seen) == len(res.trials) and seen[-1][0] == len(res.trials)
    lo, hi = res.uncertainty(fk)
    assert lo <= b.values[fk] <= hi and hi - lo < 4.0
    xs, es = res.series(fk)
    assert len(xs) > 21 and es.min() == pytest.approx(b.error)

    # Apply the best: values + that trial's solve in ONE undo step.
    s.batch("Apply parameter adjustment", res.commands(s.project, b))
    assert lens.focal_mm == pytest.approx(b.values[fk])
    from rexjaw.core.solve import SolveOptions, evaluate_error
    assert evaluate_error(s.project, SolveOptions()) == pytest.approx(b.error, rel=1e-3)
    s.undo()
    assert s.project.to_dict() == before

    # A row whose commands were dropped is re-solved on demand.
    row = res.ranked()[5]
    row.commands_blob = None
    cmds = res.commands(s.project, row)
    assert cmds and row.commands_blob is not None


def test_adaptive_and_straight(shot):
    s, _ = shot
    lens = s.project.lenses[0]
    fk, dk = f"{lens.id}:focal_mm", f"{lens.id}:dist:{DIST}"
    st = AdjustSettings([ParamRange(fk, 30.0, 20.0, 60.0, 9), ParamRange(dk, 0.0, -0.1, 0.1, 5)],
                        mode="adaptive", rounds=2, refine=False)
    res = run_adjustment(s.project, st)
    b = res.best
    print(f"\nadaptive: {len(res.trials)} trials in {res.seconds:.1f} s, focal {b.values[fk]:.3f}, "
          f"distortion {b.values[dk]:.5f}")
    assert {t.stage for t in res.trials} >= {"grid", "fine 1", "fine 2"}
    assert abs(b.values[fk] - TRUE_FOCAL) < 0.3 and abs(b.values[dk] - TRUE_DIST) < 0.1 * TRUE_DIST

    st = AdjustSettings([ParamRange(fk, 30.0, 20.0, 60.0), ParamRange(dk, 0.0, -0.1, 0.1)], mode="straight",
                        workers=1)
    res = run_adjustment(s.project, st)
    assert len(res.trials) == 1
    b = res.best
    assert b.values == {fk: 30.0, dk: 0.0}                     # started there
    assert abs(b.shown_values[fk] - TRUE_FOCAL) < 0.2           # the solver moved them
    assert abs(b.shown_values[dk] - TRUE_DIST) < 0.05 * TRUE_DIST


def test_cancel_stops_quickly(shot):
    s, _ = shot
    lens = s.project.lenses[0]
    st = AdjustSettings([ParamRange(f"{lens.id}:focal_mm", 30.0, 20.0, 60.0, 400)], mode="brute")
    stop = threading.Event()
    t0 = time.perf_counter()
    res = run_adjustment(s.project, st, progress=lambda *a: stop.set(), cancel=stop.is_set)
    assert res.cancelled and len(res.trials) < 400
    assert time.perf_counter() - t0 < 60


def test_bad_settings():
    s, _ = make_shot(frames=4, points=10, presolve=False)
    lens = s.project.lenses[0]
    with pytest.raises(ValueError):
        run_adjustment(s.project, AdjustSettings([ParamRange(f"{lens.id}:focal_mm", 30, 20, 60, 11, False)]))


def test_a_huge_brute_force_starts_and_stop_keeps_the_best(shot):
    """3DE never refuses a run: it takes long, and Stop keeps what was found."""
    s, _ = shot
    lens = s.project.lenses[0]
    st = AdjustSettings([ParamRange(f"{lens.id}:focal_mm", 30, 20, 60, 300),
                         ParamRange(f"{lens.id}:center_x", 0, -1, 1, 300)], mode="brute")
    seen = []
    res = run_adjustment(s.project, st, progress=lambda done, total, *_a: seen.append((done, total)),
                         cancel=lambda: len(seen) >= 12)
    assert res.cancelled and res.best is not None and res.best.ok
    assert seen[-1][1] >= 90000 and res.tried >= 1
    assert res.best.error == min(t.error for t in res.trials if t.ok)


def test_brute_force_grid_is_complete_and_coarse_first():
    from rexjaw.core.adjust.search import grid_sets

    grids = [np.linspace(0, 1, 20), np.linspace(0, 1, 9), np.linspace(0, 1, 13)]
    sets = [tuple(v.values()) for v in grid_sets(["a", "b", "c"], grids)]
    assert len(sets) == len(set(sets)) == 20 * 9 * 13
    first = np.array(sets[:40])
    assert (first.max(0) - first.min(0)).min() > 0.5        # the early ones span the whole range
