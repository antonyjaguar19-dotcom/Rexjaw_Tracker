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
        assert not w.reg["or.lambertizer"].isEnabled()          # still to do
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


def _world(p, m):
    from rexjaw.core.geometry.loader import mesh_data

    return xform.apply(xform.mesh_to_world(p, m, 0.0), mesh_data(p, m).vertices)


def test_bake_pivots_keep_the_model_in_place_and_save():
    from rexjaw.core.scene import Project

    s = shot(object_group=False, mesh=True)
    p = s.project
    m = p.meshes[0]
    before = _world(p, m)
    s.batch("origin", MT.bake_cmds(p, m))
    assert m.source == "inline:" and (m.translate, m.rotate, m.scale) == ((0, 0, 0), (0, 0, 0), (1, 1, 1))
    assert np.allclose(_world(p, m), before)
    pt = next(q for q in p.points() if q.solved)
    s.batch("pivot", MT.pivot_to_point_cmds(p, m, pt))
    assert np.allclose(m.translate, pt.pos) and np.allclose(_world(p, m), before)
    q = Project.from_dict(p.to_dict())                                   # kept in the project file
    assert q.meshes[0].geometry == m.geometry
    s.undo()
    s.undo()
    assert m.source.startswith("primitive:") and np.allclose(_world(p, m), before)


def test_align_model_to_points_and_model_to_model():
    from rexjaw.core.commands import AddNode, SetResult
    from rexjaw.core.scene import Mesh

    s = shot(object_group=False, mesh=True)
    p = s.project
    m = p.meshes[0]
    V = _world(p, m)
    # points sitting on four of the box's corners
    pts = []
    for i in (0, 2, 5, 7):
        q = s.add_point(p.groups[0].id, name=f"c{i}")
        s.run(SetResult(q.id, "pos", tuple(V[i])))
        s.run(SetResult(q.id, "solved", True))
        pts.append(q)
    s.batch("off", [MT.SetAttr(m.id, "translate", (m.translate[0] + 4, m.translate[1] - 3, m.translate[2]))])
    s.batch("align", MT.align_model_to_points_cmds(p, m, pts))
    assert np.allclose(_world(p, m), V, atol=1e-6)
    # a copy turned and moved, aligned back onto the original
    c = Mesh(name="copy", source=m.source, params=dict(m.params), translate=(m.translate[0] + 10, m.translate[1],
             m.translate[2] + 6), rotate=(0.0, 40.0, 5.0), scale=m.scale)
    s.batch("add", [AddNode(c)])
    s.batch("icp", MT.align_model_to_model_cmds(p, c, m))
    assert np.allclose(_world(p, c), V, atol=1e-3)


def test_attach_merge_decimate_refine_cone():
    from rexjaw.core.geometry.loader import mesh_data
    from rexjaw.core.commands import AddNode
    from rexjaw.core.geometry.mesh import make_primitive
    from rexjaw.core.scene import Mesh

    s = shot(object_group=False, mesh=True)
    p = s.project
    m = p.meshes[0]
    V = _world(p, m)
    a, b = list(p.points())[:2]
    a.pos, b.pos = tuple(V[0] + 1.0), tuple(V[6] + 2.0)
    a.solved = b.solved = True
    s.batch("attach", MT.attach_to_point_pair_cmds(p, m, a, b))
    W = _world(p, m)
    assert np.allclose(W[0], a.pos, atol=1e-6) and np.allclose(W[6], b.pos, atol=1e-6)
    c = Mesh(name="cone", source="primitive:cone")
    s.batch("add", [AddNode(c)])
    cone = make_primitive("cone")
    assert len(cone.vertices) == 25 and len(cone.tris) > 0
    n0 = len(mesh_data(p, m).vertices) + len(cone.vertices)
    cmds, new = MT.merge_cmds(p, [m, c])
    s.batch("merge", cmds)
    assert p.meshes == [new] and len(mesh_data(p, new).vertices) == n0
    s.batch("refine", MT.geometry_edit_cmds(p, new, MT.refine, "refine"))
    nt = len(mesh_data(p, new).tris)
    assert nt == 4 * (len(mesh_data(p, m).tris) + len(cone.tris))
    s.batch("dec", MT.geometry_edit_cmds(p, new, lambda d: MT.decimate(d, 0.3), "dec"))
    assert len(mesh_data(p, new).vertices) < 0.6 * n0 * 3


def test_survey_transform_bake_scene_plane_subdivide():
    from rexjaw.core.commands import AddNode
    from rexjaw.core.geometry import build
    from rexjaw.core.scene import Mesh

    s = shot(object_group=False, mesh=False)
    p = s.project
    pts = [q for q in p.points() if q.solved][:4]
    pts[0].survey, pts[0].survey_pos = "exact", (1.0, 0.0, 0.0)
    s.batch("tr", MT.transform_survey_cmds(p, pts, scale=(2, 2, 2), rotate=(0, 90, 0), offset=(0, 5, 0)))
    assert np.allclose(pts[0].survey_pos, (0.0, 5.0, -2.0), atol=1e-9)
    s.batch("bake", MT.bake_scene_cmds(p))
    assert all(q.survey == "exact" and np.allclose(q.survey_pos, q.pos) for q in p.points() if q.solved)
    c = s.add_constraint("plane", [q.id for q in pts[:3]])
    s.batch("al", MT.align_plane_cmds(c, [pts[1].id, pts[2].id, pts[3].id]))
    assert c.point_ids == [pts[1].id, pts[2].id, pts[3].id]
    m = Mesh(name="pm", source=build.source_for([q.id for q in pts]))
    s.batch("add", [AddNode(m)])
    cmds, q = MT.subdivide_points_mesh_cmds(p, m, pts[0], pts[1])
    s.batch("sub", cmds)
    assert q.id in build.ids_from_source(m.source)
    assert np.allclose(q.pos, (np.array(pts[0].pos) + pts[1].pos) / 2)


def test_geo_objects():
    from rexjaw.core.commands import AddNode
    from rexjaw.core.geometry import geo
    from rexjaw.core.geometry.loader import mesh_data
    from rexjaw.core.scene import Mesh

    s = shot(object_group=False, mesh=False)
    p = s.project
    ids = [q.id for q in p.points() if q.solved][:4]
    for kind, nv, ne in (("locators", 24, 12), ("strip", 4, 3), ("loop", 4, 4)):
        m = Mesh(name=kind, source=geo.source_for(kind, ids), params={"size": 2.0})
        s.batch("add", [AddNode(m)])
        md = mesh_data(p, m)
        assert (len(md.vertices), len(md.edges), len(md.tris)) == (nv, ne, 0), kind


def test_orientation_model_and_geo_entries(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.core.geometry.geo import is_geo
    from rexjaw.ui.main_window import MainWindow
    from rexjaw.ui.view3d.scene_draw import build_scene

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=True)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        w.set_active_camera(p.cameras[0].id)
        ow = w.orientation_window
        for aid in ("or.bake_scene", "or.transform_survey", "or.cone", "or.refine", "or.align_model_model",
                    "or.align_model_points", "or.attach_pair", "or.decimate", "or.merge_models", "or.pivot_origin",
                    "or.pivot_point", "or.subdivide", "or.geo_strip", "or.geo_loop", "or.geo_locators",
                    "or.geo_delete", "or.geo_select_all", "or.geo_to_model", "or.geo_export", "or.geo_attrs",
                    "or.geo_down", "or.geo_up", "or.geo_cross", "or.plane_align", "or.constr_attrs",
                    "or.geo.none", "or.geo.current", "or.geo.all"):
            assert w.reg[aid].isEnabled(), aid
        m = p.meshes[0]
        ow.ctx.select_meshes([m.id])
        assert ow.pivot_origin() and m.source == "inline:"
        assert ow.refine(1)
        pts = [q for q in p.points() if q.solved][:3]
        w.browser.select([q.id for q in pts])
        g = ow.create_geo("strip")
        assert g is not None and is_geo(g)
        assert ow.scale_locators(2.0, True) is False                # no locators yet
        loc = ow.cross_locators(3.0)
        assert ow.scale_locators(2.0, True) and loc.params["size"] == 6.0
        ow.ctx.display_filter = lambda: (ow.o, None, None)
        n_all = len(build_scene(ow.ctx).meshes)
        w.reg["or.geo.none"].trigger()
        assert len(build_scene(ow.ctx).meshes) == n_all - 2
        ow.ctx.select_meshes([g.id])
        assert ow.geo_export(str(tmp_path / "g.obj")) == 1
        assert "\nl " in (tmp_path / "g.obj").read_text()
        assert ow.geo_to_model() and g.source == "inline:"
        c = w.session.add_constraint("distance", [pts[0].id, pts[1].id])
        w.browser.select([c.id])
        assert ow.constraint_attrs({"name": "d1", "enabled": False, "value": "12.5"})
        assert (c.name, c.enabled, c.value) == ("d1", False, 12.5)
        w.reg["or.bake_scene"].trigger()
        assert all(q.survey == "exact" for q in p.points() if q.solved)
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_image_planes_local_manipulator_and_parent_view():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow
    from rexjaw.ui.view3d.mesh_manipulator import MeshManipulator
    from rexjaw.ui.view3d.scene_draw import build_scene

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=True, mesh=True)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        cam = p.cameras[0]
        w.set_active_camera(cam.id)
        ow = w.orientation_window
        ow.ctx.display_filter = lambda: (ow.o, None, None)
        assert build_scene(ow.ctx).planes == []
        w.reg["or.iplanes.current"].trigger()
        planes = build_scene(ow.ctx).planes
        assert len(planes) == 1 and planes[0][2]
        view = ow.ctx.camera_view(cam, ow.ctx.frame)
        uv, front = view.project_ideal(planes[0][1])
        assert front.all() and np.allclose(uv, [(0, 0), (cam.width, 0), (cam.width, cam.height), (0, cam.height)],
                                           atol=1e-6)
        # Local: the move handles follow the model's axes
        m = p.meshes[0]
        ow.ctx.select_meshes([m.id])
        tool = MeshManipulator(ow.ctx, "move")
        tool._pivot()
        assert np.allclose(tool.axes, np.eye(3))
        w.reg["or.local"].trigger()
        tool._pivot()
        assert not np.allclose(tool.axes, np.eye(3))                  # the box is turned 30 degrees
        # Parent To Current Object Point Group
        g = next(x for x in p.groups if x.kind == "object")
        ctl = ow.mt.ctl
        ctl.target_group = lambda: g
        assert ow.center_parent()
        ctl.target_group = lambda: next(x for x in p.groups if x.kind == "camera")
        assert not ow.center_parent()                                 # only object groups
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_pick_geo_and_constraints_on_their_lines():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow
    from rexjaw.ui.view3d.scene_draw import build_scene

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        w.set_active_camera(p.cameras[0].id)
        ow = w.orientation_window
        pts = [q for q in p.points() if q.solved][:4]
        w.browser.select([pts[0].id, pts[1].id])
        g = ow.create_geo("strip")
        c = w.session.add_constraint("distance", [pts[2].id, pts[3].id])
        w.reg["or.constraints"].trigger()
        ow.ctx.display_filter = lambda: (ow.o, None, None)
        w.view_area.set_layout("single")
        w.view_area.set_pane_type(0, "perspective")
        view = w.view_area.content(0)
        view.resize(640, 480)
        view.frame_all()
        view.sync_camera()
        dl = build_scene(ow.ctx, view.vc)
        view._last_dl = dl

        def mid_screen(seg):
            scr, _ok = view.vc.to_screen(np.asarray(seg).reshape(-1, 3)[:2])
            return scr.mean(0)
        gm = next(m for m in dl.meshes if m.mesh_id == g.id)
        x, y = mid_screen(gm.verts[gm.edges[0]])
        assert view._pick_lines(dl, x, y) == ("geo", g.id)
        x, y = mid_screen(dl.constraint_segs[0][1])
        assert view._pick_lines(dl, x, y) == ("constraint", c.id)
        w.reg["or.allow_constr"].trigger()
        assert view._pick_lines(dl, x, y) is None
    finally:
        w.view_area.set_pane_type(0, "2d")       # the pane layout is saved: leave it as found
        w.session.undo_stack.set_clean()
        w.close()


def test_remove_poly_takes_faces_out_of_a_points_mesh():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.commands import AddNode
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.core.geometry import build
    from rexjaw.core.geometry.loader import mesh_data
    from rexjaw.core.scene import Mesh
    from rexjaw.ui.main_window import MainWindow
    from rexjaw.ui.view3d.remove_poly import RemovePolyTool

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        w.set_active_camera(p.cameras[0].id)
        ids = [q.id for q in p.points() if q.solved][:8]
        m = Mesh(name="pm", source=build.source_for(ids), display="shaded")
        w.session.batch("add", [AddNode(m)])
        n = len(mesh_data(p, m).tris)
        w.session.batch("rm", build.remove_face_cmds(p, m, 0))
        assert len(mesh_data(p, m).tris) == n - 1
        w.session.undo()
        assert len(mesh_data(p, m).tris) == n
        w.reg["or.remove_poly"].trigger()
        assert isinstance(w.orientation_window.ctx.tool3d, RemovePolyTool)
        w.reg["or.remove_poly"].trigger()
        assert w.orientation_window.ctx.tool3d is None
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_lineup_and_overview_show_geo_and_cameras():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=True)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        w.set_active_camera(p.cameras[0].id)
        pts = [q for q in p.points() if q.solved][:3]
        w.browser.select([q.id for q in pts])
        g = w.orientation_window.create_geo("loop")
        model = p.meshes[0]
        lu = w.lineup_window
        w.environment = "Lineup"
        for aid in ("lu.geo.none", "lu.geo.current", "lu.geo.all", "lu.geo_toggle", "lu.cameras",
                    "ov.geo.none", "ov.geo.current", "ov.geo.all"):
            assert w.reg[aid].isEnabled(), aid
        assert lu._mesh_shown(g) and lu._mesh_shown(model)
        w.reg["lu.geo.none"].trigger()
        assert not lu._mesh_shown(g) and lu._mesh_shown(model)
        assert not w.reg["lu.geo_toggle"].isChecked()
        w.reg["lu.geo_toggle"].trigger()
        assert lu.o.geo == "all" and lu._mesh_shown(g)
        w.reg["lu.cameras"].trigger()
        assert lu.o.cameras
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_object_z_distance_keeps_the_projection():
    from rexjaw.core.geometry import lineup_pose as LP

    sess = shot(object_group=True, mesh=False)
    p = sess.project
    cam = p.cameras[0]
    g = next(x for x in p.groups if x.kind == "object")
    pts = [q for q in g.points if q.solved]
    frames = [int(cam.first_frame), int((cam.first_frame + cam.last_frame) // 2), int(cam.last_frame)]

    def screen():
        out = []
        for f in frames:
            view = xform.camera_view(p, cam, f)
            out.append(view.project(np.array([xform.point_world(p, q, f) for q in pts]))[0])
        return np.array(out)
    before = screen()
    z0 = LP.object_z_distance(p, cam, g, frames[1])
    sess.batch("z", LP.object_z_scale_commands(p, cam, g, 2.0))
    assert np.isclose(LP.object_z_distance(p, cam, g, frames[1]), 2 * z0, rtol=1e-6)
    assert np.allclose(screen(), before, atol=1e-5)


def test_project_multi_and_survey_toggle():
    from rexjaw.core.geometry import point_project

    sess = shot(object_group=False, mesh=True)
    p = sess.project
    cam, m = p.cameras[0], p.meshes[0]
    ids = [q.id for q in p.points() if cam.id in q.tracks]
    cmds, missed = point_project.project_multi_commands(p, cam, [m], ids)
    single, _miss = point_project.project_commands(p, cam, cam.first_frame, [m], ids)
    assert len(missed) < len(ids) and cmds
    sess.batch("multi", cmds)
    assert all(p.find(i).survey == "exact" for i in ids if i not in missed)
    m.translate = (1.0, 2.0, 3.0)
    W = xform.mesh_to_world(p, m, 0)
    sess.batch("survey", MT.toggle_survey_cmds(p, [m]))
    assert m.survey and m.translate == (0.0, 0.0, 0.0)
    assert np.allclose(xform.mesh_to_world(p, m, 0)[:3, :3], np.eye(3))
    _ = W
    sess.batch("survey off", MT.toggle_survey_cmds(p, [m]))
    assert not m.survey


def test_rolling_shutter_projection_and_lineup_overlays():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    s = shot(object_group=False, mesh=True)
    p = s.project
    cam = p.cameras[0]
    _pts, X = xform.solved_points_world(p, cam.first_frame + 3)
    f = cam.first_frame + 3
    mid, _ = xform.camera_view(p, cam, f).project(X)
    same, _ = xform.rolling_shutter_project(p, cam, f, X)
    assert np.allclose(mid, same)                                  # rolling shutter off
    cam.rolling_shutter, cam.rs_readout = True, 0.5
    rs, _ = xform.rolling_shutter_project(p, cam, f, X)
    assert not np.allclose(mid, rs)
    # each point lands where the camera was when its row was exposed
    H = xform.camera_view(p, cam, f).height
    for k in range(min(5, len(X))):
        t = f + 0.5 * (rs[k, 1] / H - 0.5)
        px, _ = xform.camera_view(p, cam, t).project(X[k:k + 1])
        assert np.allclose(px[0], rs[k], atol=1e-2)

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        w.session.adopt(p, None, dirty=True)
        w.set_active_camera(cam.id)
        w.environment = "Lineup"
        lu = w.lineup_window
        for aid in ("lu.rshutter", "lu.mblur", "lu.mblur_toggle", "ov.mblur", "mt.rshutter",
                    "lu.project_multi", "lu.objectpg_z", "lu.toggle_survey", "lu.trans_poses"):
            assert w.reg[aid].isEnabled(), aid
        w.reg["lu.rshutter"].trigger()
        assert lu.overlay.rs_hook()
        a, b = lu.overlay.rs_shift(cam, f)
        assert len(a) and not np.allclose(a, b)
        w.reg["lu.mblur_toggle"].trigger()
        assert lu.o.mblur and lu.overlay.mblur_hook() and w.reg["lu.mblur"].isChecked()
        assert len(lu.overlay.blur_views(cam, f)) == lu.overlay.MBLUR_SAMPLES
        assert lu.move_to_poses() >= 1 and cam.id in lu.nav.poses
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_obj_sequence_follows_the_frame(tmp_path):
    from rexjaw.core.geometry import loader
    from rexjaw.core.geometry.io_obj import write_obj
    from rexjaw.core.geometry.mesh import MeshData
    from rexjaw.core.scene import Mesh

    for f in (10, 11, 12):
        v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float) + f
        write_obj(tmp_path / f"anim.{f:04d}.obj", MeshData(v, np.array([[0, 1, 2]]), np.zeros((0, 2), int), "a"))
    src = str(tmp_path / "anim.####.obj")
    assert loader.is_sequence(src) and not loader.is_sequence(str(tmp_path / "anim.obj"))
    assert loader.sequence_file(src, 11).endswith("anim.0011.obj")
    assert loader.sequence_file(src, 99).endswith("anim.0012.obj")            # nearest file there is
    assert loader.sequence_file(src, 1, {"seq_offset": 10}).endswith("anim.0011.obj")
    s = shot(object_group=False, mesh=False)
    m = Mesh(name="anim", source=src)
    assert np.allclose(loader.mesh_data(s.project, m, 10).vertices[0], 10)
    assert np.allclose(loader.mesh_data(s.project, m, 12).vertices[0], 12)
