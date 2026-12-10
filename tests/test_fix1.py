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



# ------------------------------------------------------------------ M7
def _two_camera_session():
    """Main camera 960x540 + witness 720x404 (frame offset -2), solved to truth."""
    from rexjaw.api import SetResult
    from rexjaw.core.scene import Curve
    from rexjaw.core.solve import synthetic as S

    rng = np.random.default_rng(3)
    pose = S.free_move(12)

    def pose2(t):
        C, a = pose(t)
        return C + np.array([60.0, 10.0, 30.0]), a + np.array([2.0, -8.0, 1.0])

    main = S.SynthCamera("Main", np.arange(1, 13), pose, focal=lambda t: 30.0, W=960, H=540)
    wit = S.SynthCamera("Witness", np.arange(3, 15), pose2, focal=lambda t: 26.0, W=720, H=404, offset=-2,
                        filmback_w=24.0)
    s, truth = S.build([main, wit], [S.SynthGroup("camera", S.box_points(rng, 24), name="Set")], noise=0.0)
    for cam in s.project.cameras:
        tr = truth["cameras"][cam.name]
        W, H = s.project.extra["plate_size"][cam.id]
        s.set_attrs([(cam.id, "width", W), (cam.id, "height", H)], "Plate")
        for i, ch in enumerate(("tx", "ty", "tz")):
            s.set_curve(cam.id, ch, Curve(tr["frames"], tr["C"][:, i]))
        for i, ch in enumerate(("rx", "ry", "rz")):
            s.set_curve(cam.id, ch, Curve(tr["frames"], tr["angles"][:, i]))
        s.set_curve(cam.id, "focal", Curve(tr["frames"], tr["focal"]))
    s.batch("truth", [r for g in s.project.groups for p in g.points
                      for r in (SetResult(p.id, "pos", tuple(truth["points"][p.id])), SetResult(p.id, "solved", True))])
    return s


@pytest.mark.parametrize("plates", [False, True])
def test_M7_verify_two_cameras_with_a_smaller_witness_plate(tmp_path, plates):
    from rexjaw.core.export import ExportOptions, export_scene
    from rexjaw.core.export.readback import read, verify

    s = _two_camera_session()
    opts = ExportOptions(plate_path=str(tmp_path / "plate.####.exr") if plates else "")
    for fmt, ext, lim in (("maya", ".ma", 1e-4), ("nuke", ".nk", 1e-4), ("blender", ".py", 1e-4),
                          ("fbx", ".fbx", 1e-3)):
        res = export_scene(s.project, fmt, tmp_path / f"x{ext}", opts)
        v = verify(s.project, fmt, res.files[0], opts)
        assert v["projection_error_px"] < lim, (fmt, v)
        assert v["points"] == 24
        if fmt == "nuke" or (fmt == "maya" and plates):
            # the file's own record of the witness plate size is used
            hc = read(fmt, res.files[0]).cameras["Witness"]
            assert (hc.width, hc.height) == (720, 404), fmt


# ------------------------------------------------------------------ M12
def test_M12_no_default_hotkey_is_alt_plus_a_menu_mnemonic(qapp):
    """Alt+<letter> is taken by the menu bar's mnemonics (&File, &Track, ...)."""
    import re

    from PySide6.QtGui import QKeySequence

    from rexjaw.core.config import DEFAULT_HOTKEYS, Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        mnemonics = set()
        for a in win.menuBar().actions():
            m = re.search(r"&(\w)", a.text())
            if m:
                mnemonics.add(m.group(1).upper())
        moved = {"curves.isolate": "Ctrl+Shift+I", "curves.reduce": "Ctrl+Shift+D", "track.stop": "Ctrl+.",
                 "view3d.flicker": "Shift+F", "view3d.project_plate": "Shift+P"}
        for aid, key in moved.items():
            assert DEFAULT_HOTKEYS[aid] == key
            assert win.reg[aid].shortcut() == QKeySequence(key)
        from rexjaw.core.config import hotkey_scope

        used: dict[tuple, str] = {}
        for aid, key in DEFAULT_HOTKEYS.items():
            if not key:
                continue
            norm = QKeySequence(key).toString()
            place = (norm, hotkey_scope(aid))     # the same keys may be used once per place
            assert place not in used, f"{aid} and {used[place]} share {key}"
            used[place] = aid
            m = re.fullmatch(r"Alt\+(\w)", norm)
            assert not (m and m.group(1).upper() in mnemonics), f"{aid}: {key} is a menu mnemonic"
    finally:
        win.session.undo_stack.set_clean()
        win.close()


# ------------------------------------------------------------------ m15
def test_m15_lens_reset_and_identical_load_record_no_undo_step(tmp_path):
    from rexjaw.api import Session
    from rexjaw.core.lens import editing
    from rexjaw.core.lens.library import apply_commands, read_lens_file, save_lens_file

    s = Session()
    lens = s.add_lens(focal_mm=35.0)
    cam = s.add_camera("Cam", lens_id=lens.id)
    s.set_attr(lens.id, "model", "classic")
    assert editing.reset_commands(s.project.find(lens.id)) == []          # already default
    path = save_lens_file(s.project.find(lens.id), tmp_path / "same.json", cam)
    assert apply_commands(s.project.find(lens.id), read_lens_file(path)) == []
    # a real difference still loads, and reset then has work to do
    s.set_data(lens.id, "distortion", {"Distortion": 0.05})
    assert len(apply_commands(s.project.find(lens.id), read_lens_file(path))) == 1
    assert len(editing.reset_commands(s.project.find(lens.id))) == 1


# ------------------------------------------------------------------- m1
def test_m1_cli_solve_options_reach_solve_options(tmp_path, monkeypatch):
    import rexjaw.core.solve as solve_mod
    from rexjaw import cli
    from rexjaw.core.export.demo import solved_shot

    solved_shot(tmp_path, n_frames=6, width=160, height=90, lens_model="radial_standard_deg4")
    seen = {}

    def fake_solve(project, opts, progress=None, cancel=None):
        seen["opts"] = opts
        raise solve_mod.SolveCancelled()

    monkeypatch.setattr(solve_mod, "solve", fake_solve)
    code = cli.main(["solve", str(tmp_path / "shot.rjt"), "-q", "--solve-focal", "--animated-focal",
                     "--rolling-shutter", "--lens-center", "--loss", "cauchy", "--max-iterations", "7",
                     "--zoom-smoothness", "3", "--no-points",
                     "--distortion", "Distortion - Degree 2, Quartic Distortion - Degree 4",
                     "--distortion", "U - Degree 2"])
    assert code == cli.EXIT_CANCEL
    o = seen["opts"]
    assert o.solve_focal and o.animated_focal and o.solve_rolling_shutter and o.solve_lens_center
    assert not o.solve_points and not o.solve_stereo
    assert o.robust_loss == "cauchy" and o.max_iterations == 7 and o.focal_smoothness == 3.0
    assert o.solve_distortion == ["Distortion - Degree 2", "Quartic Distortion - Degree 4", "U - Degree 2"]
    assert cli.main(["solve", str(tmp_path / "shot.rjt"), "--loss", "bogus"]) == cli.EXIT_USAGE


# ------------------------------------------------------------------- m3
def test_m3_fbx_verify_ignores_points_off_the_plate(tmp_path):
    """A solved point beside the camera, just in front of its plane, projects
    to ~1e5 px; the 32-bit FBX keys move it there by more than 0.5 px. Points
    on the plate stay far below the limit."""
    from rexjaw.api import SetResult
    from rexjaw.core.export import ExportOptions, export_scene
    from rexjaw.core.export.readback import verify
    from rexjaw.core.solve.transforms import camera_to_world

    s = _two_camera_session()
    cam = s.project.cameras[0]
    M = camera_to_world(cam, cam.first_frame + 5)
    X = M[:3, 3] + M[:3, :3] @ np.array([300.0, 40.0, -0.1])
    g = s.project.groups[0]
    p = s.add_point(g.id, name="beside the camera")
    s.batch("pt", [SetResult(p.id, "pos", tuple(X)), SetResult(p.id, "solved", True)])
    res = export_scene(s.project, "fbx", tmp_path / "x.fbx", ExportOptions())
    v = verify(s.project, "fbx", res.files[0], ExportOptions())
    assert v["projection_error_px"] < 0.01, v
