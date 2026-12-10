"""Solver panels in the main window (offscreen)."""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.solve import synthetic as sy  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _window_with_shot():
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    rng = np.random.default_rng(1)
    cam = sy.SynthCamera("Cam", np.arange(1, 31), sy.free_move(30), focal=lambda s: 35.0)
    s, _ = sy.build([cam], [sy.SynthGroup("camera", sy.box_points(rng, 60), name="Set")], noise=0.2)
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(s.project.cameras[0].id)
    return win


def test_solver_panel_runs_in_background_and_undoes(app):
    win = _window_with_shot()
    ext = win.extensions["solve_panel"]
    panel = ext["panel"]
    for aid, key in (("solve.run", "Alt+C"), ("solve.refine", "Shift+F5"), ("solve.current_frame", "Ctrl+F5"),
                     ("solve.cancel", "Alt+F5"), ("solve.find_outliers", "F8"), ("solve.disable_outliers", "Shift+F8")):
        assert win.reg[aid].shortcut().toString() == key
    depth = win.session.undo_stack.depth
    panel.start(wait=True)
    assert panel.last_result is not None and panel.last_result.report.average_px < 0.3
    assert win.session.undo_stack.depth == depth + 1
    assert win.session.undo_stack.undo_label == "Solve"
    assert "Average error" in panel.report.toPlainText()
    cam = win.session.project.cameras[0]
    assert "tx" in cam.curves
    win.viewport.grab()        # overlay draws without errors
    win.session.undo()
    assert "tx" not in cam.curves
    # cancel: the project is unchanged
    panel.start()
    panel.cancel()
    while panel.running:
        panel.thread.wait(20)
        app.processEvents()
    assert win.session.undo_stack.depth == depth


def test_outlier_and_editors(app, tmp_path):
    win = _window_with_shot()
    ext = win.extensions["solve_panel"]
    ext["panel"].start(wait=True)
    out = ext["outliers"]
    out.threshold.setValue(0.0001)
    found = out.find()
    assert found and out.list.count() == len(found)
    out.list.item(0).setSelected(True)
    out.disable(selected_only=True)
    assert win.session.project.find(found[0][0]).passive
    ed = win.extensions["solve_editors"]
    cons, surv = ed["constraints"], ed["survey"]
    pts = [p.id for p in win.session.project.groups[0].points if p.solved][:2]
    win.browser.select(pts)
    c = cons.add_from_selection("distance")
    assert c is not None and c.value > 0 and cons.table.rowCount() == 1
    cons.table.item(0, 3).setText("123")
    assert win.session.project.constraints[0].value == 123.0
    f = tmp_path / "s.csv"
    name = win.session.project.groups[0].points[0].name
    f.write_text(f"{name},1,2,3\n")
    assert surv.import_file(str(f), "m", "exact") == 3
    pt = win.session.project.groups[0].points[0]
    assert pt.survey == "exact" and pt.survey_pos == (100.0, 200.0, 300.0)
