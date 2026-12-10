"""The 3DE menu entries that were greyed out, run in a real main window: no
entry is left greyed, and the new ones do their work."""
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from test_3de_windows import env, win  # noqa: E402,F401


@pytest.fixture(autouse=True)
def _no_modal(monkeypatch):
    """A message box would block the test: record its text instead."""
    from PySide6.QtWidgets import QMessageBox

    said = []
    for name in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **k: said.append(a[2] if len(a) > 2 else "")))
    return said


def _solved(w):
    from rexjaw.core.export.demo import solved_shot

    s = solved_shot()
    w.session.adopt(s.project, dirty=False)
    w.cam = s.project.cameras[0]
    w.set_active_camera(w.cam.id)
    QApplication.processEvents()
    return w


def _all_windows(w):
    out = []
    for name in ("manual_tracking", "lineup_window", "orientation_window", "overview_window",
                 "distortion_window", "autotracking_window", "main_menus"):
        o = getattr(w, name, None)
        if o is not None:
            out.append(o)
    pw = getattr(w, "panel_windows", None)
    for k in ("graph", "timeline", "browser"):
        o = getattr(pw, k, None) if pw is not None else None
        if o is not None:
            out.append(o)
    return out


def test_nothing_greyed(win):  # noqa: F811
    for o in _all_windows(win):
        pend = [a for a in getattr(o, "pending", []) if not win.reg[a].isEnabled()]
        assert not pend, (type(o).__name__, pend)


def test_distortion_matrix_entries(win):  # noqa: F811
    from rexjaw.core.lens import matrix as MX

    env(win, "lens")
    dw = win.distortion_window
    win.reg["dg.reset_grid"].trigger()
    m = MX.matrix(win.session.project, win.cam.id, int(win.playback.frame))
    assert m is not None and m["cols"] == win.cam.grid_columns
    win.reg["dg.add.right"].trigger()
    assert dw.matrix()["cols"] == win.cam.grid_columns + 1
    dw.selected = {0}
    win.reg["dg.disable"].trigger()
    assert dw.matrix()["enabled"][0] is False
    win.reg["dg.status.manual"].trigger()
    assert dw.matrix()["status"][0] == "manual"
    win.session.undo()
    assert dw.matrix()["status"][0] != "manual"


def test_calc_entries(win, tmp_path):  # noqa: F811
    _solved(win)
    mm = win.main_menus
    cam = win.cam
    assert mm.lsf_frame() == 1
    assert mm.convert_stereo()
    assert cam.stereo_partner_id
    assert mm.scale_interocular() == pytest.approx(1.0, rel=1e-6)
    assert mm.triangulate_mocap() == 0


def test_file_entries(win, tmp_path):  # noqa: F811
    _solved(win)
    mm = win.main_menus
    assert "Written" in mm.export_kuper(str(tmp_path / "k.txt"))
    assert "Imported" in mm.import_kuper(str(tmp_path / "k.txt"))
    mm.export_flame_tracks(str(tmp_path / "flame"))
    assert list((tmp_path / "flame").glob("*.ascii"))
    (tmp_path / "meta.csv").write_text("frame,focal length,interaxial\n1,35,6.5\n2,36,6.6\n", encoding="utf-8")
    assert "focal" in mm.import_metadata("3ality", str(tmp_path / "meta.csv"))
    assert mm.script_db([]) == 0


def test_overview_entries(win):  # noqa: F811
    env(win, "overview")
    ov = win.overview_window
    win.reg["ov.foreground"].trigger()
    assert ov.o.foreground
    win.reg["ov.cache"].trigger()
    win.reg["ov.cache_res.half"].trigger()
    assert win._proxy_for(win.cam) >= 2
    win.reg["ov.overscan"].trigger()
    QApplication.processEvents()
    win.viewport.grab()


def test_orientation_entries(win):  # noqa: F811
    _solved(win)
    env(win, "orientation")
    ow = win.orientation_window
    pts = [p for p in win.session.project.points() if p.solved][:6]
    win.browser.select([p.id for p in pts])
    QApplication.processEvents()
    assert ow.blocking("box")
    assert ow.skinning("plane", 0.0)
    assert any(m.name.startswith("Block") for m in win.session.project.meshes)
    m = next(m for m in win.session.project.meshes if m.name.startswith("Block"))
    ow.ctx.select_meshes([m.id])
    assert ow.setup_uv("planar_y")
    md = __import__("rexjaw.core.geometry.loader", fromlist=["mesh_data"]).mesh_data(win.session.project,
                                                                                     win.session.project.find(m.id))
    assert md.uv is not None and np.all(np.isfinite(md.uv))


def test_lineup_rotomation(win):  # noqa: F811
    from rexjaw.ui.extensions.windows_lineup import roto_delete_cmds, roto_key_cmds

    from rexjaw.core.commands import AddNode
    from rexjaw.core.scene import PointGroup

    g = PointGroup(name="Obj", kind="object")
    win.session.batch("g", [AddNode(g)])
    g = win.session.project.find(g.id)
    win.session.batch("k", roto_key_cmds(g, 5, [1, 2, 3, 0, 10, 0]))
    assert g.value("ty", 5, 0.0) == pytest.approx(2.0)
    win.session.batch("d", roto_delete_cmds(g, 5))
    assert "ty" not in g.curves or not len(g.curves["ty"])
    ed = win.lineup_window.rotomation()
    ed.d.close()


def test_preferences_nothing_greyed(win, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QWidget

    from rexjaw.ui.dialogs import PreferencesDialog
    from rexjaw.ui.start_dirs import DIRS, FLAGS

    d = PreferencesDialog(win.prefs, win)
    assert not [x for x in d.findChildren(QWidget) if x.property("pending")]
    assert not win.image_controls.pending
    d.paths["path_projects"].setText("C:/shots")
    d.look_checks["switch_attr_tab"].setChecked(False)
    d.legacy_gl.setChecked(True)
    d._changed()
    win._apply_prefs()
    assert DIRS["projects"] == "C:/shots" and FLAGS["switch_attr_tab"] is False
    assert win.viewport.legacy
    d.legacy_gl.setChecked(False)
    d.look_checks["switch_attr_tab"].setChecked(True)
    d._changed()
    win._apply_prefs()
    d.deleteLater()
