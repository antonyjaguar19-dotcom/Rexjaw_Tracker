"""Phase 2: Lens Editor, Lens Calibration and lens view extensions (offscreen, no GL)."""
import json

import numpy as np
import pytest

from rexjaw.core.commands import SetData
from rexjaw.core.config import Hotkeys, Prefs
from rexjaw.core.lens import editing, lens_params
from rexjaw.core.scene import Curve


@pytest.fixture
def win(qtbot=None):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from rexjaw.ui.main_window import MainWindow

    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    yield w
    w.session.undo_stack._clean = len(w.session.undo_stack._done)  # no "save changes?" prompt
    w.close()
    app.processEvents()


def _lens_cam(win, model="radial_standard_deg4"):
    s = win.session
    lens = s.add_lens(model=model, focal_mm=25)
    cam = s.add_camera(lens_id=lens.id)
    win.set_active_camera(cam.id)
    return lens, cam


def test_extensions_install_with_hotkeys(win):
    for ext in ("lens_calibrate", "lens_editor", "lens_view"):
        assert ext in win.extensions
    keys = {a: win.reg[a].shortcut().toString() for a in
            ("lens.editor", "view.lens_undistort", "view.lens_grid", "lens.line_tool")}
    assert keys == {"lens.editor": "F7", "view.lens_undistort": "Shift+F7", "view.lens_grid": "Ctrl+F7",
                    "lens.line_tool": "Alt+F7"}


def test_editor_static_animated_dynamic_and_undo(win):
    ed = win.extensions["lens_editor"]
    lens, cam = _lens_cam(win)
    k = "Distortion - Degree 2"
    assert set(ed._rows) == {s.name for s in __import__("rexjaw.core.lens", fromlist=["get_model"])
                             .get_model(lens.model).params}
    ed.set_param(k, -0.07)
    assert lens.distortion[k] == -0.07
    spin = ed._rows[k][0]
    assert spin.value() == pytest.approx(-0.07)
    assert spin.minimum() == -0.5 and spin.maximum() == 0.5

    ed.set_mode(k, "animated")
    assert editing.param_mode(lens, k) == "animated" and lens.curves[f"dist:{k}"].evaluate(1) == -0.07
    win.playback.frame = 10
    ed.set_param(k, -0.03)
    assert lens.curves[f"dist:{k}"].frames.tolist() == [1, 10]

    ed.set_mode(k, "dynamic", by="focal")
    assert editing.param_mode(lens, k) == "dynamic" and f"dist:{k}" not in lens.curves
    ed.set_table(k, {"by": "focal", "focal": [20, 30], "values": [-0.1, 0.0]})
    assert lens_params(lens, 1, cam)[k] == pytest.approx(-0.05)
    ed.set_param(k, -0.02)  # at focal 25: adds a stop
    assert lens.dynamic[k]["focal"] == [20.0, 25.0, 30.0]

    ed.set_model("classic")
    assert lens.model == "classic" and not lens.dynamic and set(ed._rows) >= {"Distortion"}
    for _ in range(6):
        win.session.undo()
    assert lens.model == "radial_standard_deg4" and lens.distortion[k] == -0.07


def test_editor_library_save_load(win, tmp_path):
    ed = win.extensions["lens_editor"]
    lens, cam = _lens_cam(win, "classic")
    win.session.set_data(lens.id, "distortion", {"Distortion": 0.04})
    path = ed.save_to_library("Test Lens 50")
    assert path.exists() and json.loads(path.read_text())["name"] == "Test Lens 50"
    ed.reset_params()
    assert lens.distortion == {}
    ed.load_from_library(path)
    assert lens.distortion == {"Distortion": 0.04}
    out = ed.export_file(tmp_path / "x.json")
    assert json.loads(out.read_text())["model"] == "classic"


def test_dynamic_table_dialog_round_trip(win):
    from rexjaw.ui.extensions.lens_editor import DynamicTableDialog

    t = {"by": "focal_focus", "focal": [20, 40], "focus": [1, 10], "values": [[0.0, 1.0], [2.0, 3.0]]}
    dlg = DynamicTableDialog(t, "Distortion", 30, 2, 0.5)
    assert dlg.result_table() == {"by": "focal_focus", "focal": [20.0, 40.0], "focus": [1.0, 10.0],
                                  "values": [[0.0, 1.0], [2.0, 3.0]]}
    dlg.add_current()
    assert dlg.result_table()["focal"] == [20.0, 30.0, 40.0]
    t1 = {"by": "focus", "focus": [2, 1], "values": [5, 4]}
    assert DynamicTableDialog(t1, "x", 30, 2, 0).result_table() == {"by": "focus", "focus": [1.0, 2.0],
                                                                    "values": [4.0, 5.0]}


class _Ev:
    def __init__(self, button=None, key=None):
        self._b, self._k = button, key

    def button(self):
        return self._b

    def key(self):
        return self._k


def test_line_tool_and_straighten(win):
    from PySide6.QtCore import Qt

    from rexjaw.core.lens import get_model

    panel = win.extensions["lens_calibrate"]
    lens, cam = _lens_cam(win, "classic")
    truth = {"Distortion": -0.05}
    m = get_model("classic")
    _c, _l, _m, _p, ctx = panel.state()
    panel.set_drawing(True)
    assert win.viewport.tool is panel.tool
    for k in range(6):
        a = np.pi * k / 6
        d = np.array([np.cos(a), np.sin(a)])
        c = np.array([960.0, 540.0]) + np.array([-d[1], d[0]]) * (150 + 50 * k)
        plate = m.distort(c + np.outer(np.linspace(-380, 380, 9), d), truth, ctx)
        for x, y in plate:
            assert panel.tool.press(_Ev(Qt.LeftButton), x, y)
        panel.tool.key(_Ev(key=Qt.Key_Return))
    assert len(panel.lines()) == 6
    panel.tool.press(_Ev(Qt.LeftButton), 10, 10)
    panel.tool.key(_Ev(key=Qt.Key_Escape))
    assert panel.tool.points == [] and len(panel.lines()) == 6
    panel.set_solve_names(["Distortion"])
    res = panel.straighten()
    assert res.rms_px < 0.01 and lens.distortion["Distortion"] == pytest.approx(-0.05, abs=1e-4)
    assert len(panel.line_rms) == 6
    win.viewport.grab()  # overlays draw without errors
    win.session.undo()  # undo the solve
    assert "Distortion" not in lens.distortion
    panel.set_drawing(False)
    assert win.viewport.tool is None
    # lines are saved with the project
    assert win.session.project.to_dict()["extra"]["lens_lines"][lens.id][0]["frame"] == win.playback.frame


def test_chart_calibration_from_panel(win):
    from rexjaw.core.lens.calib_grid import chart_homography, render_chart

    panel = win.extensions["lens_calibrate"]
    lens, cam = _lens_cam(win, "radial_standard_deg4")
    win.session.set_attr(cam.id, "filmback", (24.89, 14.0))
    _c, _l, _m, _p, ctx = panel.state()
    import dataclasses

    true_ctx = dataclasses.replace(ctx, focal_mm=20.0)
    truth = {"Distortion - Degree 2": -0.08, "Quartic Distortion - Degree 4": 0.02}
    imgs = {}
    for f, tilt in ((1, (20, -15, 5)), (2, (-18, 20, -4))):
        H = chart_homography(true_ctx, (14, 9), 0.8, tilt)
        imgs[f] = render_chart("radial_standard_deg4", truth, true_ctx, H, (14, 9), 3)
        panel.add_current_frame(f)
    panel.cols.setValue(13)
    panel.rows.setValue(8)
    assert panel.detect(imgs) == 2
    panel.set_solve_names(list(truth))
    res = panel.calibrate()
    assert res.rms_px < 0.2
    assert lens.focal_mm == pytest.approx(20.0, rel=0.01)
    assert lens.distortion["Distortion - Degree 2"] == pytest.approx(-0.08, abs=0.003)
    win.viewport.grab()
    win.session.undo()
    assert lens.focal_mm == 25 and lens.distortion == {}


def test_metadata_import_action(win, tmp_path):
    panel = win.extensions["lens_calibrate"]
    lens, cam = _lens_cam(win)
    f = tmp_path / "meta.csv"
    f.write_text("frame,focal_mm,focus_ft,iris\n1,30,3,2.8\n5,35,6,2.8\n")
    assert panel.import_metadata(f, "m") == 2
    assert lens.value("focal_mm", 3) == pytest.approx(32.5)
    assert lens.value("focus_m", 5) == pytest.approx(6 * 0.3048)
    win.session.undo()
    assert not lens.curves


def test_undistorted_view_and_grid_overlay(win):
    view = win.extensions["lens_view"]
    lens, cam = _lens_cam(win, "radial_standard_deg4")
    win.session.run(SetData(lens.id, "distortion", {"Distortion - Degree 2": 0.1}))
    win.reg["view.lens_undistort"].trigger()
    assert view.undistorted and win.viewport.warp is not None
    x0, y0, x1, y1 = view.box
    assert x0 < 0 and y0 < 0  # barrel (positive) -> the undistorted plate is bigger
    # point mapping round trip through the viewport
    q = win.viewport.view_to_plate(win.viewport.plate_to_view([[100.0, 80.0]]))
    assert np.allclose(q, [[100.0, 80.0]], atol=1e-6)
    win.reg["view.lens_grid"].trigger()
    assert view.show_grid
    win.viewport.grab()
    # parameter change rebuilds the warp
    old = win.viewport.warp
    win.session.run(SetData(lens.id, "distortion", {"Distortion - Degree 2": -0.05}))
    assert win.viewport.warp is not old
    # animated parameter follows the frame
    win.session.set_curve(lens.id, "dist:Distortion - Degree 2", Curve([1, 50], [-0.1, 0.0]))
    w1 = win.viewport.warp
    win.playback.seek(50)
    assert win.viewport.warp is not w1
    win.reg["view.lens_undistort"].trigger()
    assert win.viewport.warp is None


def test_stmap_export_from_window(win, tmp_path):
    from rexjaw.ui.extensions.lens_view import write_maps

    lens, cam = _lens_cam(win, "classic")
    win.session.set_data(lens.id, "distortion", {"Distortion": 0.03})
    paths, box = write_maps(win, [1], tmp_path, "plate")
    assert len(paths) == 2 and all(p.exists() for p in paths)
