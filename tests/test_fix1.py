"""Regression tests for the fix round 1 defects (docs/QA_REPORT.md, HANDOFF_fix1.md)."""
from __future__ import annotations

import itertools
import random

import numpy as np
import pytest


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


# ------------------------------------------------------------------ M11
def _grid_trials():
    """A 21 x 9 grid like the Phase 7 gate: many trials tied in distance to the best."""
    from rexjaw.core.adjust.search import Trial

    trials = []
    for i, (f, d) in enumerate(itertools.product(np.linspace(20, 60, 21), np.linspace(-0.1, 0.1, 9))):
        err = 0.1 + 0.002 * (f - 35.3) ** 2 + 30.0 * (d - 0.04) ** 2 + 0.0005 * (f - 35.3) * (d - 0.04) * 100
        trials.append(Trial(i, {"f": float(f), "d": float(d)}, "grid", float(err), True))
    return trials


def test_M11_local_quadratic_does_not_depend_on_trial_order():
    from rexjaw.core.adjust.search import AdjustResult, AdjustSettings, local_quadratic

    trials = _grid_trials()
    res = AdjustResult(AdjustSettings([]))
    res.trials = list(trials)
    best = res.best
    scale = np.array([2.0, 0.025])
    ref = local_quadratic(trials, ["f", "d"], best, scale)
    assert ref is not None
    rng = random.Random(1)
    for _ in range(10):
        t = list(trials)
        rng.shuffle(t)
        res.trials = t
        assert res.best is best
        got = local_quadratic(t, ["f", "d"], res.best, scale)
        for a, b in zip(ref, got):
            assert np.array_equal(a, b)


def test_M11_best_breaks_ties_by_trial_index():
    from rexjaw.core.adjust.search import AdjustResult, AdjustSettings, Trial

    res = AdjustResult(AdjustSettings([]))
    res.trials = [Trial(3, {"f": 1.0}, error=0.5, ok=True), Trial(1, {"f": 2.0}, error=0.5, ok=True)]
    assert res.best.index == 1
    assert [t.index for t in res.ranked()] == [1, 3]


# ------------------------------------------------------------- M1, m10
def test_M1_parse_distortion_names_with_spaces():
    from rexjaw.core.lens import get_model
    from rexjaw.ui.extensions.solve_panel import parse_distortion

    classic = [p.name for p in get_model("classic").params]
    deg4 = [p.name for p in get_model("radial_standard_deg4").params]
    assert parse_distortion("Distortion, Quartic Distortion", classic) == ["Distortion", "Quartic Distortion"]
    assert parse_distortion("distortion  quartic distortion", classic) == ["Distortion", "Quartic Distortion"]
    assert parse_distortion("Distortion - Degree 2; Quartic Distortion - Degree 4", deg4) == \
        ["Distortion - Degree 2", "Quartic Distortion - Degree 4"]
    assert parse_distortion("", classic) == []
    # unknown names are kept as typed, so the solver reports them
    assert parse_distortion("Distortion, k9 x", classic) == ["Distortion", "k9 x"]
    # without a lens model, commas separate
    assert parse_distortion("A b, C", ()) == ["A b", "C"]
    # every parameter of every model can be named
    from rexjaw.core.lens import MODELS
    for m in MODELS.values():
        names = [p.name for p in m.params]
        assert parse_distortion(", ".join(names), names) == names


def test_m10_parse_frames_rejects_text():
    from rexjaw.ui.extensions.solve_panel import parse_frames

    assert parse_frames("5-8, 12") == [5, 6, 7, 8, 12]
    assert parse_frames(" 3 1 ") == [1, 3]
    with pytest.raises(ValueError, match="'qa'"):
        parse_frames("qa")


def test_m10_solver_panel_reports_bad_solve_only(qapp):
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        panel = next(d for d in win.docks if d.objectName() == "dock.solve").panel
        panel.only.setText("qa")
        panel.start()                 # must not raise
        assert not panel.running
        assert "qa" in panel.status.text()
    finally:
        win.session.undo_stack.set_clean()
        win.close()


# ------------------------------------------------------------------ M6
def test_M6_rotation_angle_between_matrices():
    from rexjaw.core.export.readback import rotation_angle_deg
    from rexjaw.core.export.transforms import euler_to_matrix

    a = euler_to_matrix([20.0, 110.0, -30.0], "ZXY")
    b = euler_to_matrix([160.0, 290.0, 150.0], "ZXY")      # the other Euler triple
    assert rotation_angle_deg(a, b) < 1e-6
    c = euler_to_matrix([20.0, 110.0, -29.0], "ZXY")
    assert abs(rotation_angle_deg(a, c) - 1.0) < 1e-6

