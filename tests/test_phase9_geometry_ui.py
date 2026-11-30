"""Phase 9 geometry UI: panel, primitives with editable size, import, mesh from points, snapping."""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.geometry import io_obj, snap, xform  # noqa: E402
from rexjaw.core.geometry.loader import mesh_data  # noqa: E402
from rexjaw.core.geometry.mesh import make_primitive  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402

from tests.phase9_util import solved_shot  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_geometry_panel_and_actions(app, tmp_path):
    s, truth, cam, pts = solved_shot()
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    p = win.session.project
    geo = win.view3d_geometry
    win.reg["view3d.add_cube"].trigger()
    assert len(p.meshes) == 1 and p.meshes[0].source == "primitive:cube"
    m = p.meshes[0]
    assert win.view3d.mesh_selection == [m.id]
    geo.panel._set_param(m.id, "size_x", 300.0)
    assert np.ptp(mesh_data(p, m).vertices[:, 0]) == pytest.approx(300.0)
    win.session.undo()
    assert np.ptp(mesh_data(p, m).vertices[:, 0]) == pytest.approx(100.0)
    assert geo.panel.list.count() == 1 and geo.panel.form.rowCount() > 5
    # import an OBJ in metres into a cm project: scaled by 100, one undo step
    io_obj.write_obj(tmp_path / "box.obj", make_primitive("cube", {"size_x": 1, "size_y": 1, "size_z": 1}))
    mi = geo.import_file(str(tmp_path / "box.obj"), unit="m")
    assert mi is not None and np.ptp(mesh_data(p, mi).vertices[:, 1]) == pytest.approx(100.0)
    win.session.undo()
    assert len(p.meshes) == 1
    # mesh from points, then snap along the camera ray keeps the track position
    ids = [q.id for q in p.groups[0].points]
    win.browser.select(ids[:8])
    mp = geo.from_points()
    assert mp is not None and len(mesh_data(p, mp).tris) >= 4
    win.session.remove([mp.id])
    plane = win.session.add_mesh("primitive:plane", translate=(0.0, 0.0, -450.0), rotate=(90.0, 0.0, 0.0))
    win.session.set_data(plane.id, "params", {"width": 5000.0, "depth": 5000.0})
    win.view3d.select_meshes([plane.id])
    pid = ids[0]
    win.browser.select([pid])
    win.playback.seek(5)
    geo.snap("ray")
    q = p.find(pid)
    assert abs(q.pos[2] - (-450.0)) < 1e-6
    view = xform.camera_view(p, cam, 5)
    uv, _ = view.project(np.array([q.pos]))
    assert np.abs(uv[0] - q.tracks[cam.id].at(5)).max() < 1e-6
    geo.snap("closest")
    assert abs(p.find(pid).pos[2] - (-450.0)) < 1e-6
    cmds, missed = snap.snap_commands(p, [pid], plane, 5, "closest")
    assert len(cmds) == 2 and not missed
    win.session.undo_stack.set_clean()
    win.close()


def test_plate_overlay_and_lineup_flow(app):
    from PySide6.QtGui import QImage, QPainter

    from rexjaw.core.geometry import lineup
    from rexjaw.ui.view_transform import ViewTransform

    s, truth, cam, pts = solved_shot(30, 20)
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    p = win.session.project
    ctx = win.view3d
    true_t, true_r = (40.0, -20.0, -420.0), (12.0, -35.0, 7.0)
    m = win.session.add_mesh("primitive:cube", translate=true_t, rotate=true_r)
    md = mesh_data(p, m)
    xf = ViewTransform(1920, 1080)
    xf.resize(960, 540)
    xf.fit()
    img = QImage(960, 540, QImage.Format_ARGB32)
    for mode in ("wireframe", "shaded", "transparent", "projected"):
        for cmp in ("off", "wipe", "flicker", "difference"):
            ctx.set(overlay_mode=mode, compare=cmp)
            painter = QPainter(img)
            ctx.plate_overlay(painter, xf, 5)
            painter.end()
    # lineup: move the cube off, then pick vertices on the plate and click true positions
    win.session.set_attr(m.id, "translate", (60.0, -10.0, -380.0))
    lu = ctx.lineup
    win.reg["view3d.lineup"].trigger()
    assert lu.active and win.viewport.tool is lu.plate_tool and ctx.tool3d is lu.pick3d
    ctx.select_meshes([m.id])
    for f in (1, 30):
        win.playback.seek(f)
        view = xform.camera_view(p, cam, f)
        true_px = view.project(xform.apply(xform.trs(true_t, true_r), md.vertices))[0]
        for v in (0, 1, 2, 4, 6):
            lu.start_pick(m, md.vertices[v], v)
            lu.place(true_px[v])
    assert len(m.lineup) == 10 and m.lineup[0]["camera_id"] == cam.id
    assert np.allclose(m.translate, true_t, atol=1e-4) and np.allclose(m.rotate, true_r, atol=1e-4)
    depth = win.session.undo_stack.depth
    win.session.undo()   # last point and its alignment go together
    assert len(m.lineup) == 9 and win.session.undo_stack.depth == depth - 1
    win.session.redo()
    win.reg["view3d.lineup_align"].trigger()
    assert np.abs(lineup.residuals(p, m)).max() < 1e-4
    # plate tool: pick near a projected vertex, then place
    win.playback.seek(10)
    view = xform.camera_view(p, cam, 10)
    px = view.project(xform.apply(xform.mesh_to_world(p, m, 10), md.vertices))[0]
    assert lu.plate_tool.press(None, *(px[3] + 1.0))
    assert ctx.lineup_pick is not None and ctx.lineup_pick["vertex"] == 3
    assert lu.plate_tool.press(None, *px[3])
    assert len(m.lineup) == 11
    win.reg["view3d.lineup"].trigger()
    assert not lu.active and ctx.tool3d is None
    for aid in ("view3d.overlay_cycle", "view3d.compare_cycle", "view3d.flicker", "view3d.project_plate",
                "view3d.ref_frame", "view3d.lineup_undo_point", "view3d.lineup_clear"):
        win.reg[aid].trigger()
    assert m.lineup == []
    win.session.undo_stack.set_clean()
    win.close()
