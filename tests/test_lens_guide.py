"""The Lens Calibration guide of the Distortion Grid window (F3), worked with the
mouse on plates with a known lens: a checkerboard and a building."""
from __future__ import annotations

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
cv2 = pytest.importorskip("cv2")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.lens import get_model  # noqa: E402
from rexjaw.core.lens import matrix as MX  # noqa: E402
from rexjaw.core.lens.calib_lines import line_residuals, trace_edge  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "make_lens_test_plates", Path(__file__).resolve().parents[1] / "tools" / "make_lens_test_plates.py")
plates_tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plates_tool)
MODEL, CTX, TRUTH = plates_tool.MODEL, plates_tool.CTX, plates_tool.TRUTH

# both ends of straight edges of the building, as an artist clicks them
EDGES = [((55, 226), (600, 5)), ((40, 395), (1270, 12)), ((20, 568), (1278, 358)), ((5, 750), (1293, 722)),
         ((1320, 1060), (1275, 40)), ((1683, 872), (1640, 240)), ((1285, 365), (1655, 605)), ((10, 945), (880, 1078))]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    d = tmp_path_factory.mktemp("lens_plates")
    plates_tool.main(d)
    return d


def read(folder, name):
    return cv2.imread(str(folder / name))[..., ::-1]


def lens_error(params, focal_mm=CTX.focal_mm) -> float:
    """Largest error (px) of the undistorted plate, apart from a zoom, shift or tilt."""
    m = get_model(MODEL)
    g = np.stack(np.meshgrid(np.linspace(0, 1920, 25), np.linspace(0, 1080, 15)), -1).reshape(-1, 2)
    a = m.undistort(g, {**m.defaults(), **TRUTH}, CTX)
    b = m.undistort(g, {**m.defaults(), **params}, dataclasses.replace(CTX, focal_mm=focal_mm))
    H, _ = cv2.findHomography(b, a)
    return float(np.abs(cv2.perspectiveTransform(b.reshape(-1, 1, 2), H).reshape(-1, 2) - a).max())


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1700, 1000)
    w.show()
    app.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()
    app.processEvents()


def start(win, folder, pattern, frame=1):
    cam = win.session.add_camera("A")
    win.session.set_footage(cam.id, str(folder / pattern))
    win.set_active_camera(cam.id)
    win.reg["env.lens"].trigger()
    win.playback.seek(frame)
    QApplication.processEvents()
    return win.extensions["lens_calibrate"], cam


def at(win, xy) -> QPoint:
    """Widget position of a plate pixel."""
    vp = win.viewport
    return QPoint(*(int(round(v)) for v in vp.xf.image_to_widget(*vp.plate_to_view([xy])[0])))


def click(win, xy) -> None:
    QTest.mouseClick(win.viewport, Qt.LeftButton, Qt.NoModifier, at(win, xy))


def drag(win, a, b) -> None:
    vp = win.viewport
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, at(win, a))
    QTest.mouseMove(vp, at(win, (np.asarray(a) + b) / 2))
    QTest.mouseMove(vp, at(win, b))
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, at(win, b))


# ------------------------------------------------------------------------- core


@pytest.mark.parametrize("frame, size", [(1, (14, 9)), (2, (14, 9)), (3, (15, 10))])
def test_a_chart_is_found_also_when_it_runs_out_of_the_image(folder, frame, size):
    """OpenCV alone leaves a whole row out on frame 2."""
    m = MX.find(read(folder, f"chart.{frame:04d}.png"))
    assert (m["cols"], m["rows"]) == size
    assert m["status"].count("auto") >= {1: 95, 2: 90, 3: 104}[frame]
    assert MX.alternating(m, read(folder, f"chart.{frame:04d}.png")) == 1.0


def test_a_side_that_stopped_early_goes_on(folder):
    """Whatever square the grid grows from, it ends up over the whole chart."""
    from rexjaw.core.lens.calib_grid import detect_any, to_gray8

    img = read(folder, "chart.0002.png")
    cells = MX._cells(MX.grid(MX.from_detection(detect_any(img))), to_gray8(img))
    for c in cells[:8]:
        m = MX.grow(MX._pack(c, np.full((2, 2), "auto", object), np.ones((2, 2), bool)), img)
        assert (m["cols"], m["rows"]) == (14, 9)


def test_the_grid_goes_on_outside_the_image(folder):
    """Frame 3: the chart fills the image, so the grid ends with one line outside
    on every side, where the chart is. Frame 1: at the right the chart ends inside
    the image, and so does the grid."""
    m = MX.find(read(folder, "chart.0003.png"))
    G, S = MX.grid(m), MX._arr(m, "status")
    inside = ((G >= 0) & (G < (1920, 1080))).all(-1)
    assert not (inside[0].any() or inside[-1].any() or inside[:, 0].any() or inside[:, -1].any())
    assert inside[1:-1, 1:-1].all() and (S[1:-1, 1:-1] == "auto").all()
    assert (S[~inside] == "released").all()                               # not used by the calibration
    model = get_model(MODEL)
    flat = model.undistort(G.reshape(-1, 2), {**model.defaults(), **TRUTH}, CTX)
    jj, ii = np.indices(S.shape)
    board = np.stack([ii, jj], -1).reshape(-1, 2).astype(float)
    on = (S == "auto").ravel()
    H_, _ = cv2.findHomography(board[on], flat[on])
    err = np.linalg.norm(cv2.perspectiveTransform(board.reshape(-1, 1, 2), H_).reshape(-1, 2) - flat, axis=1)
    assert err[~on].max() < 3.0

    m = MX.find(read(folder, "chart.0001.png"))
    last = MX.grid(m)[:, -1]
    assert (last[1:, 0] < 1920).all() and (MX._arr(m, "status")[1:, -1] == "auto").all()


def test_no_chart_no_grid(folder):
    assert MX.find(read(folder, "building.0001.png")) is None
    assert MX.find(np.full((300, 400, 3), 0.5, np.float32)) is None


def test_two_sloppy_clicks_give_the_exact_edge(folder):
    img = read(folder, "building.0001.png")
    rng = np.random.default_rng(1)
    for e in (EDGES[1], EDGES[2], EDGES[4]):
        pts = trace_edge(img, np.array(e, float) + rng.normal(0, 2, (2, 2)))
        assert pts is not None and len(pts) > 50
        assert np.sqrt(np.mean(line_residuals(MODEL, [pts], TRUTH, CTX)[0] ** 2)) < 0.2
    assert trace_edge(img, [(1750, 100), (1900, 500)]) is None            # sky: nothing to follow


# ----------------------------------------------------------------------- window


def test_find_chart_and_calculate(win, folder):
    pan, cam = start(win, folder, "chart.####.png")
    assert pan.dock.isVisible() and pan.method == "grid" and not cam.lens_id
    QTest.mouseClick(pan.find_btn, Qt.LeftButton)
    lens = win.session.project.find(cam.lens_id)                          # it made the lens
    assert lens.model == MODEL and pan.frames() == [1]
    win.playback.seek(2)
    QTest.mouseClick(pan.find_btn, Qt.LeftButton)
    assert pan.frames() == [1, 2] and pan.frame_list.count() == 2
    QTest.mouseClick(pan.calc_btn, Qt.LeftButton)
    assert "Good" in pan.grid_label.text()
    assert lens.focal_mm == pytest.approx(CTX.focal_mm, abs=0.1)
    assert lens_error(lens.distortion, lens.focal_mm) < 0.2
    win.viewport.grab()                                                  # the overlays draw
    win.session.undo()
    assert lens.distortion == {} and lens.focal_mm == 35.0


def test_a_square_on_chart_leaves_the_focal_length_alone(win, folder):
    pan, cam = start(win, folder, "chart.####.png", 3)
    pan.find_chart()
    lens = win.session.project.find(cam.lens_id)
    assert pan.calibrate() is not None
    assert lens.focal_mm == 35.0 and "square-on" in pan.grid_label.text()
    assert lens_error(lens.distortion) < 0.2


def test_placing_the_grid_by_hand(win, folder):
    pan, cam = start(win, folder, "chart.####.png")
    auto = MX.grid(MX.find(read(folder, "chart.0001.png")))[1:, 1:]        # (without the lines outside)
    QTest.mouseClick(pan.hand_btn, Qt.LeftButton)
    dw = win.distortion_window
    assert win.viewport.tool is dw.tool and "corners" in pan.grid_hint.text()
    win.reg["dg.auto_snap"].trigger()
    for k, q in enumerate((auto[2, 3], auto[2, 6], auto[5, 6], auto[5, 3])):
        drag(win, MX.outline(dw.matrix())[k], q)
    QTest.mouseClick(pan.grow_btn, Qt.LeftButton)
    m = dw.matrix()
    assert (m["cols"], m["rows"]) == (14, 9) and "fit" not in m
    assert np.abs(MX.grid(m)[4, 5] - auto[3, 4]).max() < 0.1
    assert pan.calibrate() is not None
    assert lens_error(win.session.project.find(cam.lens_id).distortion) < 0.2


def test_a_grid_that_fits_no_lens_changes_nothing(win, folder):
    pan, cam = start(win, folder, "chart.####.png")
    pan.find_chart()
    m = win.distortion_window.matrix()
    P = MX.grid(m)
    P[4:] += (0, 130)                                                     # as if a row was left out
    m["pts"] = P.reshape(-1, 2).tolist()
    win.distortion_window._store(m, "wrong")
    lens = win.session.project.find(cam.lens_id)
    assert pan.calibrate() is None
    assert lens.distortion == {} and "Nothing was changed" in pan.grid_label.text()


def test_points_are_dragged_where_they_are_seen_on_the_undistorted_plate(win, folder):
    pan, _cam = start(win, folder, "chart.####.png")
    pan.find_chart()
    pan.calibrate()
    QTest.mouseClick(pan.check_grid, Qt.LeftButton)
    assert win.viewport.warp is not None and pan.check_grid.text() == "Show Original Plate"
    QApplication.processEvents()
    dw = win.distortion_window
    win.reg["dg.auto_snap"].trigger()
    q = np.asarray(dw.matrix()["pts"][3 * 14 + 4])
    drag(win, q, q + (30, 10))
    got = np.asarray(dw.matrix()["pts"][3 * 14 + 4])
    assert np.abs(got - q - (30, 10)).max() < 2.0 / win.viewport.xf.sx      # (the mouse moves by whole pixels)


def test_straight_lines_with_two_clicks_each(win, folder):
    pan, cam = start(win, folder, "building.####.png")
    QTest.mouseClick(pan.tabs["lines"], Qt.LeftButton)
    assert win.viewport.tool is pan.tool and pan.draw_btn.isChecked()
    for a, b in EDGES:
        click(win, a)
        click(win, b)
        assert pan.tool.points == []                                      # done without Enter
    assert len(pan.lines()) == len(EDGES) and "Calculate" in pan.line_hint.text()
    QTest.mouseClick(pan.straighten_btn, Qt.LeftButton)
    lens = win.session.project.find(cam.lens_id)
    assert "Good" in pan.line_label.text()
    assert lens_error(lens.distortion) < 1.0
    assert lens.focal_mm == 35.0
    win.viewport.grab()
    pan.line_list.setCurrentRow(0)
    pan.delete_line()
    assert len(pan.lines()) == len(EDGES) - 1 and not pan.line_rms
    win.session.undo()
    assert len(pan.lines()) == len(EDGES)


def test_one_wrong_line_does_not_bend_the_lens(win, folder):
    pan, cam = start(win, folder, "building.####.png")
    img = read(folder, "building.0001.png")
    pan.ensure_lens()
    for e in EDGES:
        pan.add_line(trace_edge(img, e))
    s = np.linspace(0, 1, 20)
    pan.add_line(np.stack([100 + 900 * s, 300 + 200 * s + 25 * np.sin(np.pi * s)], 1))
    assert pan.straighten() is not None
    assert pan._bad_lines()[-1] == len(EDGES)
    assert "stay" in pan.line_label.text() and "check this one" in pan.line_list.item(len(EDGES)).text()
    assert lens_error(win.session.project.find(cam.lens_id).distortion) < 1.0


def test_where_there_is_no_edge_the_clicks_count(win, folder):
    pan, _cam = start(win, folder, "building.####.png")
    pan.set_method("lines", start=True)
    click(win, (1750, 100))
    click(win, (1800, 250))
    assert len(pan.tool.points) == 2 and not pan.lines()
    QTest.keyClick(win.viewport, Qt.Key_Return)                           # two points say nothing about a bend
    assert len(pan.tool.points) == 2 and not pan.lines()
    click(win, (1850, 400))
    QTest.keyClick(win.viewport, Qt.Key_Return)
    assert len(pan.lines()) == 1 and len(pan.lines()[0]["points"]) == 3


def test_leaving_the_window_gives_the_mouse_back(win, folder):
    pan, _cam = start(win, folder, "building.####.png")
    pan.set_method("lines", start=True)
    win.reg["env.tracking"].trigger()
    QApplication.processEvents()
    assert win.viewport.tool is not pan.tool and not pan.draw_btn.isChecked()
    win.reg["env.lens"].trigger()
    QApplication.processEvents()
    assert pan.dock.isVisible()


def test_enter_ends_a_mask_too(win, folder):
    """Enter is also Set Next Camera: while a shape is being drawn it is for the shape."""
    from rexjaw.core.track import masks as Mk
    from rexjaw.ui.extensions.track_tools import MaskTool

    _pan, cam = start(win, folder, "building.####.png")
    tool = MaskTool(win.track)
    win.viewport.set_tool(tool)
    for q in ((300, 300), (700, 300), (500, 700)):
        click(win, q)
    win.viewport.setFocus()
    QTest.keyClick(win.viewport, Qt.Key_Return)
    assert not tool.pending and len(Mk.masks_for(win.session.project, cam.id)) == 1
