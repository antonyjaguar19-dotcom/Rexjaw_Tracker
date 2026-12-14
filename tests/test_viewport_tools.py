"""Viewport tools: View button menu, lineup reference lines and axes, scene
manipulator on W / E / R in 3D Orientation, box selection of models with the
selection toggles, vectorised trails, RAM-safe frame cache, lineup Respect Locks."""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QMenu  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.solve import transforms as T  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from tests.phase9_util import solved_shot  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _keep_view_settings():
    """These tests change panes and view settings, which are saved: put the
    saved file back so later test modules start from the same state."""
    from rexjaw.core.config import config_dir

    f = config_dir() / "view3d.json"
    before = f.read_bytes() if f.exists() else None
    yield
    if before is None:
        f.unlink(missing_ok=True)
    else:
        f.write_bytes(before)


def _win():
    return MainWindow(Prefs(decode_processes=-1), Hotkeys())


def test_vectorised_transforms_match(app):
    s, _truth, cam, _pts = solved_shot()
    frames = np.arange(1, 20)
    many = T.cameras_to_world(cam, frames)
    for i, f in enumerate(frames):
        assert np.allclose(many[i], T.camera_to_world(cam, float(f)))
    g = s.project.add_group("object") if hasattr(s.project, "add_group") else None
    if g is not None:
        assert np.allclose(T.groups_to_world(s.project, g, frames)[3], T.group_to_world(s.project, g, 4.0))


def test_safe_cache_never_exceeds_the_machine():
    from rexjaw.core import resources as R

    total = R.total_ram_mb()
    got = R.safe_cache_mb(10 ** 9)
    if total:
        assert got <= max(R.MIN_CACHE_MB, total * R.CACHE_SHARE)
        assert R.safe_cache_mb(256) == 256


def test_view_menu_reference_lines_and_settings(app):
    s, _truth, cam, _pts = solved_shot()
    win = _win()
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    ext = win.extensions["viewport_view_menu"]
    assert any(a.text() == "Viewport" for a in win.view_menu.actions())
    assert ext["menu"] is not None
    ctx = win.view3d
    assert ctx.settings.plate_axes is False and ctx.settings.ref_lines is False   # 3DE: no axis lines over the plate by default
    m = QMenu()
    from rexjaw.ui.extensions.viewport_view_menu import build_menu

    build_menu(win, m)
    labels = [a.text() for a in m.actions()]
    assert "2D tracks" in labels and "Grid colour..." in labels
    a = next(a for a in m.actions() if a.text() == "2D tracks")
    a.trigger()
    assert ctx.settings.show_tracks is False
    ctx.set(show_tracks=True)
    # reference lines are drawn in Lineup (smoke: the overlay runs with every option on)
    win.reg["env.lineup"].trigger()
    app.processEvents()
    ctx.set(plate_axes=True, ref_lines=True, wire_opacity=0.5, grid_color="#00ff00")
    win.viewport.repaint()
    ctx.set(plate_axes=False, wire_opacity=1.0, grid_color="#cd3c3c")
    win.session.undo_stack.set_clean()
    win.close()


def test_wer_drive_the_scene_manipulator_in_orientation(app):
    from rexjaw.ui.view3d.manipulator import SceneManipulator
    from rexjaw.ui.view3d.mesh_manipulator import MeshManipulator

    s, _truth, cam, _pts = solved_shot()
    win = _win()
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    ctx = win.view3d
    win.view_area.set_pane_type(0, "perspective")
    v = win.view_area.content(0)
    win.environment = "Orientation"
    for key, mode in ((Qt.Key_W, "move"), (Qt.Key_E, "rotate"), (Qt.Key_R, "scale")):
        fn = v._key_action(QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier))
        fn()
        assert type(ctx.tool3d) is SceneManipulator and ctx.tool3d.mode == mode
        assert win.reg[f"view3d.scene_{mode}"].isChecked()
    v._key_action(QKeyEvent(QEvent.KeyPress, Qt.Key_Q, Qt.NoModifier))()
    assert ctx.tool3d is None
    # outside Orientation, W is the model tool
    win.environment = "Tracking"
    v._key_action(QKeyEvent(QEvent.KeyPress, Qt.Key_W, Qt.NoModifier))()
    assert isinstance(ctx.tool3d, MeshManipulator)
    # the toolbar actions toggle
    win.reg["view3d.scene_scale"].trigger()
    assert ctx.scene_tool_mode() == "scale"
    win.reg["view3d.scene_scale"].trigger()
    assert ctx.tool3d is None
    win.view_area.set_pane_type(0, "2d")       # the pane layout is saved: leave it as found
    win.session.undo_stack.set_clean()
    win.close()


def test_box_select_picks_models_and_respects_toggles(app):
    s, _truth, cam, _pts = solved_shot()
    win = _win()
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    ctx = win.view3d
    m = win.session.add_mesh("primitive:cube")
    win.view_area.set_pane_type(0, "perspective")
    v = win.view_area.content(0)
    v.resize(600, 400)
    v.sync_camera()
    v.frame_all()
    W, H = v.width(), v.height()
    v._last_dl = None
    v._band_select(0, 0, W, H, False)
    assert m.id in ctx.mesh_selection and ctx.selected_point_ids()
    ctx.set(select_geo=False)
    v._band_select(0, 0, W, H, False)
    assert m.id not in ctx.mesh_selection and ctx.selected_point_ids()
    ctx.set(select_geo=True, select_tracks=False)
    v._band_select(0, 0, W, H, False)
    assert m.id in ctx.mesh_selection and not ctx.selected_point_ids()
    ctx.set(select_tracks=True)
    assert win.reg["view3d.select_tracks"].isChecked()
    win.view_area.set_pane_type(0, "2d")
    win.session.undo_stack.set_clean()
    win.close()


def test_respect_locks_action(app):
    win = _win()
    a = win.reg["lineup.respect_locks"]
    assert a.isCheckable() and a.isChecked() and win.lineup_nav.respect_locks
    a.trigger()
    assert not win.lineup_nav.respect_locks
    win.close()


def test_near_ground_drops_pieces_close_to_the_horizon():
    from rexjaw.ui.extensions.view3d_lineup import near_ground

    cam = np.array([0.0, 10.0, 0.0])
    near = [[(0, 0, 10), (0, 0, 11)]]          # lines 2000 * 10 * 1 / 200 = 100 px apart
    far = [[(0, 0, 1000), (0, 0, 1001)]]       # about 0.02 px apart
    assert near_ground(np.array(near + far, float), cam, 1.0, 2000.0).tolist() == [True, False]
    assert near_ground(np.array(far, float), np.zeros(3), 1.0, 2000.0).all()   # camera on the ground keeps all


def test_horizon_markers():
    from rexjaw.ui.extensions.view3d_lineup import directions, sky_markers, sky_step

    d = directions([0, 90], [0, 0])
    assert np.allclose(d, [[0, 0, 1], [1, 0, 0]])
    sky, ground = sky_markers(30.0)
    assert len(sky) == len(ground) == 12 * 2       # 12 azimuths x elevations 30, 60
    assert (sky[:, 1] > 0).all() and (ground[:, 1] < 0).all()
    assert np.allclose(np.linalg.norm(sky, axis=1), 1.0)
    assert sky_step(100.0) == 1.0 and sky_step(7.0) == 10.0 and sky_step(0.01) == 45.0
