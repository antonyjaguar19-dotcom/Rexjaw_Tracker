"""3DE's 3D Orientation window: model and constraint entries, written for RexJaw."""
import numpy as np
import pytest

from rexjaw.core.geometry import model_tools as MT
from rexjaw.core.geometry import xform
from tests.tde_fake import shot


def test_reset_and_export(tmp_path):
    s = shot(object_group=False, mesh=True)
    p = s.project
    m = p.meshes[0]
    path = tmp_path / "m.obj"
    assert MT.export_obj(p, [m], path) == 1
    lines = path.read_text().splitlines()
    vs = np.array([[float(x) for x in ln.split()[1:]] for ln in lines if ln.startswith("v ")])
    assert lines[1] == "o Box" and any(ln.startswith("f ") for ln in lines)
    assert np.allclose(vs.mean(0), m.translate, atol=1e-6)                 # world space
    s.batch("reset", MT.reset_transform_cmds([m]))
    assert (m.translate, m.rotate, m.scale) == ((0, 0, 0), (0, 0, 0), (1, 1, 1))
    assert MT.reset_transform_cmds([m]) == []
    s.undo()
    assert m.translate == (10.0, -5.0, -400.0)
    _ = xform


def test_plane_points_linked_and_survey_copies():
    s = shot(object_group=False, mesh=False)
    p = s.project
    pts = list(p.points())
    c = s.add_constraint("plane", [pts[0].id, pts[1].id, pts[2].id])
    s.batch("add", MT.plane_points_cmds(c, [pts[3].id, pts[0].id], True))
    assert c.point_ids == [q.id for q in pts[:4]]
    s.batch("remove", MT.plane_points_cmds(c, [pts[1].id], False))
    assert c.point_ids == [pts[0].id, pts[2].id, pts[3].id]
    assert MT.plane_points_cmds(c, [pts[0].id], True) == []
    d = s.add_constraint("distance", [pts[5].id, pts[0].id])
    assert MT.linked_points([c, d]) == [pts[0].id, pts[2].id, pts[3].id, pts[5].id]
    assert MT.plane_points_cmds(d, [pts[1].id], True) == []                 # only plane constraints
    a = pts[0]
    a.survey, a.survey_pos = "exact", (1.0, 2.0, 3.0)
    cmds, new = MT.duplicate_survey_points(p, [a.id, pts[1].id])            # pts[1] is not surveyed
    s.batch("dup", cmds)
    assert len(new) == 1 and new[0].survey == "exact" and new[0].survey_pos == (1.0, 2.0, 3.0)
    assert new[0].tracks == {} and not new[0].solved


def test_orientation_entries(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=True)
        w.session.adopt(s.project, None, dirty=True)
        ow = w.orientation_window
        for aid in ("or.reset_transforms", "or.export_obj", "or.dup_survey", "or.plane_add", "or.plane_remove",
                    "or.select_linked"):
            assert w.reg[aid].isEnabled(), aid
        assert ow.export_obj(str(tmp_path / "all.obj")) == 1
        pts = list(w.session.project.points())
        c = w.session.add_constraint("plane", [pts[0].id, pts[1].id, pts[2].id])
        w.browser.select([c.id, pts[4].id])
        ow.plane_points(True)
        assert pts[4].id in c.point_ids
        w.browser.select([c.id])
        ow.select_linked()
        assert set(w.browser.selected_ids()) == set(c.point_ids)
        assert not w.reg["or.plane_align"].isEnabled()          # still to do
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_show_point_groups_and_constraints_draw():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow
    from rexjaw.ui.view3d.scene_draw import CONSTRAINT_COL, build_scene

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=True, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        w.set_active_camera(p.cameras[0].id)
        pts = [q for q in p.points() if q.solved][:3]
        w.session.add_constraint("plane", [q.id for q in pts])
        ow = w.orientation_window
        ow.ctx.display_filter = lambda: (ow.o, None, None)

        def count():
            dl = build_scene(ow.ctx)
            return (sum(1 for L in dl.lines if L.rgba == CONSTRAINT_COL),
                    sum(1 for L in dl.lines if len(L.seg) == 2 and L.width == 1.5 and L.rgba != CONSTRAINT_COL))
        w.reg["or.pgroups.none"].trigger()
        c0, g0 = count()
        assert c0 == 0
        w.reg["or.constraints"].trigger()
        w.reg["or.pgroups.all"].trigger()
        c1, g1 = count()
        assert c1 == 1 and g1 == g0 + 3                          # one plane loop, one object group's axes
    finally:
        w.session.undo_stack.set_clean()
        w.close()
