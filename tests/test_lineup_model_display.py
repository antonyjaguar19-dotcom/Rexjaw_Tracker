"""3D Model attributes (3DE): Show Polygons / Show Lines / Alpha decide how a
model looks; there is no separate display mode."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("PySide6")

from rexjaw.core.scene import Mesh, Project, mesh_look  # noqa: E402
from rexjaw.ui.extensions.view3d_lineup import _polygons_shown  # noqa: E402


def test_show_polygons_decides_whatever_colors_or_texture_the_model_has():
    m = Mesh(name="box", source="primitive:cube", show_polygons=False)
    m.vertex_colors = True
    m.texture_mapping = "uv"
    assert not _polygons_shown(m)
    m.show_polygons = True
    assert _polygons_shown(m)
    m.visible = False
    assert not _polygons_shown(m)


def test_new_models_take_3de_default_look():
    """3DE draws a new or imported model with Show Lines and Show Polygons on, in
    (0.22, 0.45, 0.65) at alpha 0.32: lines over a faint fill, not a solid mesh."""
    from rexjaw.api import Session

    s = Session()
    m = s.add_mesh("primitive:cube")
    assert (m.alpha, m.color) == (pytest.approx(0.32), "#3873a6")
    assert m.visible and m.show_lines and m.show_polygons and m.full_res
    solid = s.add_mesh("primitive:cube", display="shaded", alpha=1.0)      # an older script
    assert solid.show_polygons and solid.alpha == 1.0


@pytest.mark.parametrize("old, alpha, want", [
    ("wireframe", 0.32, (True, False, 0.32)),      # it drew lines only, though Show Polygons was ticked
    ("shaded", 1.0, (True, True, 1.0)),
    ("transparent", 1.0, (True, True, 0.35)),      # transparent at alpha 1 was drawn at 0.35
    ("transparent", 0.5, (True, True, 0.5)),
    ("hidden", 0.5, (False, True, 0.5)),
])
def test_old_projects_look_the_same(old, alpha, want):
    p = Project()
    p.meshes.append(Mesh(name="scan"))
    d = p.to_dict()
    md = d["meshes"][0]
    del md["visible"], md["full_res"]
    md |= {"display": old, "alpha": alpha, "show_polygons": True}
    m = Project.from_dict(json.loads(json.dumps(d))).meshes[0]
    assert (m.visible, m.show_polygons, m.alpha) == (want[0], want[1], pytest.approx(want[2]))
    again = Project.from_dict(json.loads(json.dumps(p.to_dict()))).meshes[0]
    assert again.show_polygons and again.visible         # a new file is taken as it is
    with pytest.raises(ValueError):
        mesh_look({"display": "nonsense"})


def test_a_model_that_keeps_full_resolution_is_never_thinned():
    import numpy as np

    from rexjaw.core.geometry.mesh import MeshData
    from rexjaw.ui.view3d.scene_draw import display_data

    n = 200
    x, z = np.meshgrid(np.linspace(0, 100, n), np.linspace(0, 100, n))
    i = np.arange(n * n).reshape(n, n)
    a, b, c = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel()
    md = MeshData(np.c_[x.ravel(), np.zeros(n * n), z.ravel()], np.c_[a, b, c], np.zeros((0, 2), np.int64), "scan")

    class Ctx:
        window = type("W", (), {"prefs": type("P", (), {"heavy_display_tris": 8000})(),
                                "playback": type("B", (), {"playing": True})()})()
        interacting = True

        def mesh_data(self, _m):
            return md

    assert display_data(Ctx(), Mesh(full_res=True)) is md
    assert len(display_data(Ctx(), Mesh(full_res=False)).tris) < len(md.tris)


@pytest.fixture
def win():
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1400, 900)
    w.show()
    m = w.session.add_mesh("primitive:cube")
    w.view3d.select_meshes([m.id])
    app.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def test_sliders_preview_while_dragged_and_are_one_undo_step(win):
    from rexjaw.ui.delta_slider import DeltaSlider

    ed, m = win.attrs, win.session.project.meshes[0]
    for name in ("~rgb_r", "~rgb_g", "~rgb_b", "alpha", "~quality"):
        sl = ed.fields[name].widget
        assert isinstance(sl, DeltaSlider) and sl.bounded and (sl.minimum, sl.maximum) == (0.0, 1.0), name
    assert "display" not in ed.fields
    depth = win.session.undo_stack.depth
    sl = ed.fields["alpha"].widget
    sl.moved.emit(0.6)
    sl.moved.emit(0.8)
    assert m.alpha == pytest.approx(0.8)                  # the views show it already
    assert win.session.undo_stack.depth == depth
    sl.committed.emit(0.8)
    assert m.alpha == pytest.approx(0.8) and win.session.undo_stack.depth == depth + 1
    win.session.undo()
    assert m.alpha == pytest.approx(0.32)                 # the value before the drag, not a step of it
    ed.fields["~rgb_r"].widget.moved.emit(1.0)
    assert m.color.startswith("#ff")
    ed.fields["~rgb_r"].widget.released.emit()            # let go where it began
    assert m.color == "#3873a6"
    ed.fields["~quality"].widget.committed.emit(0.5)
    assert m.quality == 50


def test_a_selected_model_keeps_its_color_over_the_plate(win):
    """3DE: selecting a model changes nothing in the Lineup window."""
    from tests.tde_fake import shot

    win.session.adopt(shot(object_group=False, mesh=False).project, None, dirty=True)
    m = win.session.add_mesh("primitive:cube", translate=(0.0, 0.0, -400.0), scale=(50.0, 50.0, 50.0))
    ov = win.view3d.plate_overlay
    ov.mesh_filter = None
    seen = []
    for a in ("_gl_usable", "_gpu_wire_ok", "_wire_gpu"):
        assert hasattr(ov, a), a
    ov._gl_usable = lambda: True
    ov._gpu_wire_ok = lambda _v: True
    ov._wire_gpu = lambda _p, _xf, _view, items: seen.append([(tuple(i[2]), i[3]) for i in items]) or True
    view = win.view3d.camera_view(win.session.project.cameras[0], 1)
    assert [x.id for x in ov.meshes()] == [m.id] and len(win.view3d.mesh_data(m).edges)
    for sel in ([], [m.id]):
        win.view3d.mesh_selection = sel
        ov._draw_wire(None, None, view)
    assert len(seen) == 2 and seen[0] == seen[1] and seen[0]
