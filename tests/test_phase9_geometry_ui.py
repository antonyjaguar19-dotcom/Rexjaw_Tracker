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
