"""Object Browser tree and right-click menus as 3DE lays them out (OB-TREE, RC-6, RC-7, RC-8)."""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture
def win(tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1500, 950)
    w.show()
    app.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def _scene(win):
    from rexjaw.core.commands import AddNode
    from rexjaw.core.geometry import geo
    from rexjaw.core.scene import Camera, Constraint, Lens, Mesh, Point, PointGroup

    win.reg["file.new"].trigger()
    proj = win.session.project
    lens = Lens(name="L1")
    cam = Camera(name="Cam1", lens_id=lens.id)
    a, b, c = Point(name="a"), Point(name="b"), Point(name="c")
    grp = PointGroup(name="CamGrp", kind="camera", camera_id=cam.id, points=[a, b, c])
    for n in (lens, cam, grp):
        win.session.run(AddNode(n, proj.id))
    box = Mesh(name="box", source="primitive:cube", group_id=grp.id)
    line = Mesh(name="line", source=geo.source_for("strip", [a.id, b.id]))
    dist = Constraint(name="d", kind="distance", value=10.0, point_ids=[a.id, b.id], enabled=False)
    plane = Constraint(name="pl", kind="plane", point_ids=[a.id, b.id, c.id])
    for n in (box, line, dist, plane):
        win.session.run(AddNode(n, proj.id))
    return grp, box, line, dist, plane


class _NoMenu:
    """Stands in for the menu: a real one would wait for a click."""

    def exec(self, *_a):
        return None


def _row(win, text):
    return next(it for it in win.browser._iter_items() if it.text(0).rstrip("​") == text)


def _labels(menu) -> list[str]:
    out = []
    for a in menu.actions():
        if a.isSeparator():
            out.append("---")
        else:
            out.append(a.text().split("\t", 1)[0])
    return out


def test_tree_groups_points_models_geo_constraints_under_the_point_group(win):
    grp, box, line, dist, plane = _scene(win)
    g = _row(win, "CamGrp")
    assert [g.child(i).text(0).rstrip("​") for i in range(g.childCount())] == [
        "Points", "3D Models", "Geo Objects", "Constraints"]
    pts, models, geos, cons = (g.child(i) for i in range(4))
    assert [pts.child(i).text(0) for i in range(pts.childCount())] == ["a", "b", "c"]
    assert [models.child(i).text(0) for i in range(models.childCount())] == ["box"]
    assert [geos.child(i).text(0) for i in range(geos.childCount())] == ["line"]
    assert geos.child(0).text(1) == "2 points"
    texts = [cons.child(i).text(1) for i in range(cons.childCount())]
    assert texts == ['Disabled - Distance "a" - "b": 10.0000', "Plane - 3 Points"]
    # no scene-wide 3D Models or Constraints rows any more
    scene = _row(win, "Scene")
    assert [scene.child(i).text(0).rstrip("​") for i in range(scene.childCount())] == [
        "Cameras", "Point Groups"]


def test_right_click_on_empty_space_opens_nothing(win):
    _scene(win)
    calls = []
    win.browser.context_menu_builder = lambda node, parent=None: calls.append(node) or _NoMenu()
    win.browser._context_menu(QPoint(5, win.browser.tree.viewport().height() - 2))
    assert calls == []


def test_header_rows_have_3de_menus(win):
    from rexjaw.ui import browser_menus as BM

    grp = _scene(win)[0]
    scene = BM.object_context_menu(win, win.session.project)
    assert _labels(scene) == ["Add New", "Delete...", "---", "Close"]
    assert _labels(scene.actions()[0].menu()) == [
        "Sequence Camera...", "Reference Camera...", "Point Group...", "Lens..."]
    cams = BM.object_context_menu(win, ("camera", ""))
    assert _labels(cams.actions()[0].menu()) == ["Sequence Camera...", "Reference Camera..."]
    groups = BM.object_context_menu(win, ("group", ""))
    assert _labels(groups.actions()[0].menu()) == ["Point Group..."]
    points = BM.object_context_menu(win, ("points", grp.id))
    assert _labels(points) == ["Add New", "Delete...", "---", "Select", "Sort", "---",
                               "Export 2D Tracks...", "Import 2D Tracks...", "---", "Close"]
    models = BM.object_context_menu(win, ("models", grp.id))
    assert _labels(models.actions()[0].menu()) == [
        "Import Obj File...", "Cube", "Cone", "Cylinder", "Sphere", "---", "Import Raw LIDAR Scan...", "Plane"]
    assert _labels(BM.object_context_menu(win, ("geo", grp.id))) == [
        "Delete...", "---", "Geo Line Attributes...", "---", "Close"]
    assert _labels(BM.object_context_menu(win, ("constraints", grp.id))) == [
        "Delete...", "---", "Constraint Attributes...", "Select Linked Points", "---", "Close"]


def test_model_geo_and_constraint_rows_have_3de_menus(win):
    from rexjaw.ui import browser_menus as BM

    _grp, box, line, dist, _plane = _scene(win)
    assert _labels(BM.object_context_menu(win, box)) == [
        "Add New", "Delete...", "---", "Reload 3D Models...", "---", "Close"]
    assert _labels(BM.object_context_menu(win, line))[2] == "Geo Line Attributes..."
    assert _labels(BM.object_context_menu(win, dist))[2:4] == ["Constraint Attributes...", "Select Linked Points"]
    # the header row's menu goes through the browser's builder
    seen = []
    win.browser.context_menu_builder = lambda node, parent=None: seen.append(node) or _NoMenu()
    tree = win.browser.tree
    g = _row(win, "CamGrp")
    g.setExpanded(True)
    QApplication.processEvents()
    win.browser._context_menu(tree.visualItemRect(g.child(1)).center())
    assert seen and seen[-1][0] == "models"


def test_a_listener_on_a_deleted_window_is_dropped():
    from rexjaw.api import Session

    s = Session()
    calls = []

    def dead():
        raise RuntimeError("Internal C++ object (DeformTrackPanel) already deleted.")

    s.subscribe(dead)
    s.undo_stack.subscribe(dead)
    s.subscribe(lambda: calls.append(1))
    s.add_mesh("primitive:cube")
    s.add_mesh("primitive:cube")
    assert dead not in s._listeners and dead not in s.undo_stack._listeners
    assert len(calls) >= 2
