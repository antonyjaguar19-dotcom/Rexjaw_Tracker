"""Projecting 2D points on 3D models, and extracting points from models."""
import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.geometry import extract, point_project, raycast, xform  # noqa: E402
from rexjaw.core.scene import LINEUP_COLOR  # noqa: E402
from rexjaw.core.geometry.loader import mesh_data  # noqa: E402
from rexjaw.core.geometry.mesh import make_primitive  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402

from tests.phase9_util import solved_shot  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def shot(app):
    """A solved shot with a cube right in front of the camera."""
    s, _truth, cam, _pts = solved_shot()
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    win.session.adopt(s.project, dirty=False)
    win.set_active_camera(cam.id)
    p = win.session.project
    v = xform.camera_view(p, p.cameras[0], 1, 1920, 1080)
    d = float(np.median([(xform.point_world(p, q, 1) - v.center) @ -v.cam2world[:3, 2] for q in p.points()]))
    m = win.session.add_mesh("primitive:cube", display="shaded",
                             translate=tuple(v.center - v.cam2world[:3, 2] * d * 0.5))
    win.session.set_data(m.id, "params", {"size_x": d * 0.4, "size_y": d * 0.4, "size_z": d * 0.05})
    win.playback.seek(1)
    yield win, p.cameras[0], p.find(m.id)
    win.apply_layout("Tracking")          # the view layout is remembered between windows
    win.session.undo_stack.set_clean()
    win.close()


def test_fast_hits_match_the_plain_ray_cast():
    s, _t, cam, _p = solved_shot()
    p = s.project
    view = xform.camera_view(p, cam, 5, 1920, 1080)
    rng = np.random.default_rng(0)
    tris = (view.center + rng.normal(0, 400, (3000, 1, 3)) + rng.normal(0, 60, (3000, 3, 3)))
    fast = point_project.CameraRays(view, tris)
    n = 0
    for xy in rng.uniform((0, 0), (1920, 1080), (200, 2)):
        o, d = view.ray(xy[None])
        a, b = raycast.ray_triangles(o[0], d[0], tris), fast.hit(xy)
        assert (a is None) == (b is None)
        if a is not None:
            n += 1
            assert b[1] == a.tri and np.allclose(a.point, b[0])
    assert n > 50
    # shared vertices + faces, with the triangles off the rays' box left out: same hits
    xys = rng.uniform((300, 200), (1500, 800), (60, 2))
    o, d = view.ray(xys)
    c = d @ view.world2cam[:3, :3].T
    u = c[:, :2] / -c[:, 2:3]
    shared = point_project.CameraRays(view, verts=tris.reshape(-1, 3), faces=np.arange(len(tris) * 3).reshape(-1, 3),
                                      near=(u.min(0), u.max(0)))
    assert len(shared.F) < len(tris)
    for k in range(len(xys)):
        a, b = raycast.ray_triangles(o[k], d[k], tris), shared.hit_ray(o[k:k + 1], d[k:k + 1])
        assert (a is None) == (b is None)
        if a is not None:
            assert b[1] == a.tri and np.allclose(a.point, b[0])


def test_projected_point_stays_on_its_track_and_undoes_in_one_step(shot):
    win, cam, mesh = shot
    p = win.session.project
    before = {q.id: tuple(q.pos) for q in p.points()}
    n = win.view3d.models.project_points(survey=False)
    assert n > 0
    view = xform.camera_view(p, cam, 1, 1920, 1080)
    moved = [q for q in p.points() if tuple(q.pos) != before[q.id]]
    assert len(moved) == n
    for q in (q for q in moved if q.tracks[cam.id].at(1) is not None):
        assert q.survey == "free"
        assert np.linalg.norm(view.project(xform.point_world(p, q, 1))[0][0] - q.tracks[cam.id].at(1)) < 1e-6
        tris = mesh_data(p, mesh).triangles(xform.mesh_to_world(p, mesh, 1))
        assert raycast.closest_point_triangles(xform.point_world(p, q, 1), tris)[3] < 1e-6 * np.ptp(tris)
    win.session.undo()
    assert {q.id: tuple(q.pos) for q in p.points()} == before


def test_project_uses_the_selection_and_can_fix_survey(shot):
    win, cam, mesh = shot
    p = win.session.project
    found, _ = point_project.hits(p, cam, 1, [mesh], None, False, 1920, 1080)
    pid = next(iter(found))
    win.browser.select([pid])
    assert win.view3d.models.project_points(survey=True) == 1
    q = p.find(pid)
    assert q.survey == "exact" and np.allclose(q.survey_pos, q.pos) and np.allclose(q.pos, found[pid][0])
    assert q.survey_source.startswith(f"projected on {mesh.name}")
    win.session.undo()
    assert q.survey == "free" and q.survey_source == ""
    win.reg["lineup.project"].trigger()             # the Lineup button: survey, as in 3DE
    assert q.survey == "exact" and "projected on" in q.survey_source


def test_point_without_a_track_here_uses_its_nearest_frame(shot):
    win, cam, mesh = shot
    p = win.session.project
    found, _ = point_project.hits(p, cam, 1, [mesh], None, False, 1920, 1080)
    q = p.find(next(iter(found)))
    t = q.tracks[cam.id]
    t.valid[: np.searchsorted(t.frames, 1) + 3] = False
    f = point_project.track_frame(t, 1)
    assert f is not None and f != 1
    again, missed = point_project.hits(p, cam, 1, [mesh], [q.id], True, 1920, 1080)
    assert (again and again[q.id][2] == f) or missed == [q.id]
    assert point_project.hits(p, cam, 1, [mesh], [q.id], False, 1920, 1080)[1] == [q.id]


def test_live_markers_follow_the_model(shot):
    win, cam, mesh = shot
    live = win.view3d.models.projected
    a = live.get()
    assert a and live.get() is a                # cached while nothing changes
    win.session.set_attr(mesh.id, "translate", (1e6, 0.0, 0.0))
    assert live.get() == {}


def test_faces_of_primitives():
    cube = make_primitive("cube")
    for k in range(len(cube.tris)):
        ring = extract.face_vertices(cube, k)
        assert len(ring) == 4 and len(set(ring)) == 4
        assert np.ptp(cube.vertices[ring], axis=0).min() == 0      # a flat side of the cube
    cyl = make_primitive("cylinder", {"segments": 8})
    assert sorted({len(extract.face_vertices(cyl, k)) for k in range(len(cyl.tris))}) == [4, 8]


@pytest.mark.parametrize("kind,count", [("vertex", 1), ("edge", 2), ("face", 4)])
def test_extract_from_the_plate(shot, kind, count):
    win, cam, mesh = shot
    models, p = win.view3d.models, win.session.project
    win.reg[f"lineup.extract_{kind}"].trigger()
    assert models.kind == kind and win.reg[f"lineup.extract_{kind}"].isChecked()
    assert win.viewport.tool is models.plate_tool
    view = win.view3d.camera_view()
    V = xform.apply(win.view3d.mesh_world(mesh), win.view3d.mesh_data(mesh).vertices)
    px, _ = view.project(V)
    near = np.linalg.norm(V - view.center, axis=1)
    k = int(np.argmin(near))
    if kind == "face":
        at = px.mean(0)
    elif kind == "edge":
        e = next(e for e in win.view3d.mesh_data(mesh).edges if k in e)
        at = px[e].mean(0)
    else:
        at = px[k]
    n0 = len(list(p.points()))
    hit = models.pick_plate(at)
    assert hit is not None and len(hit[1]) == count
    ids = models.extract(*hit)
    assert len(ids) == count and len(list(p.points())) == n0 + count
    for pid, v in zip(ids, hit[1]):
        q = p.find(pid)
        assert q.survey == "lineup" and q.solved          # 3DE: Lineup Only Surveyed
        assert q.color == LINEUP_COLOR
        assert np.allclose(xform.point_world(p, q, 1), V[v])
    assert models.extract(*hit) == ids and len(list(p.points())) == n0 + count   # no doubles
    win.session.undo()
    assert len(list(p.points())) == n0
    win.reg[f"lineup.extract_{kind}"].trigger()
    assert models.kind == "" and win.viewport.tool is not models.plate_tool


def test_extract_in_a_3d_view_and_switching_tools(shot):
    win, cam, mesh = shot
    models = win.view3d.models
    from rexjaw.ui.view3d.camera3d import ViewCamera

    vc = ViewCamera("perspective")
    vc.width, vc.height = 800, 600
    V = xform.apply(win.view3d.mesh_world(mesh), win.view3d.mesh_data(mesh).vertices)
    vc.frame_points(V)
    pane = type("Pane", (), {"vc": vc})()
    win.reg["lineup.extract_vertex"].trigger()
    win.reg["lineup.extract_edge"].trigger()
    assert models.kind == "edge" and not win.reg["lineup.extract_vertex"].isChecked()
    scr, _ = vc.to_screen(V)
    e = win.view3d.mesh_data(mesh).edges[0]
    assert models.pick_3d(pane, *scr[e].mean(0)) is not None
    win.reg["view3d.lineup"].trigger()           # another tool takes over
    win.view3d.changed.emit()
    assert models.kind == ""
    assert not win.reg["lineup.extract_edge"].isChecked()
    win.view3d.lineup.set_active(False)


def test_extract_needs_a_point_group():
    s, _t, cam, _p = solved_shot()
    s.project.groups.clear()
    m = s.add_mesh("primitive:cube")
    assert extract.target_group(s.project, m, cam) is None


def test_lineup_buttons_exist(shot):
    win, *_ = shot
    win.apply_layout("Lineup")
    from PySide6.QtWidgets import QToolButton

    left = next(c for c in win.edges.cols if c.side == "left")      # 3DE: the Lineup's left button column
    texts = [b.text() for b in left.findChildren(QToolButton)]
    for t in ("Extract Vertex", "Extract Line", "Extract Polygon"):
        assert t in texts
    names = set()
    stack = list(win.lineup_window.header_menus())
    while stack:
        for a in stack.pop().actions():
            names.add(a.objectName())
            if a.menu() is not None:
                stack.append(a.menu())
    for aid in ("lineup.project", "lineup.show_projected"):     # in the Lineup's Edit and Calc menus
        assert aid in names


def test_extract_vertex_puts_the_selected_track_on_it(shot):
    """3DE: select a 3D track, Extract Vertex, click a vertex: the track sits there."""
    win, cam, mesh = shot
    models, p = win.view3d.models, win.session.project
    from rexjaw.ui.view3d.camera3d import ViewCamera

    vc = ViewCamera("perspective")
    vc.width, vc.height = 800, 600
    V = xform.apply(win.view3d.mesh_world(mesh), win.view3d.mesh_data(mesh).vertices)
    vc.frame_points(V)
    pane = type("Pane", (), {"vc": vc})()
    track = next(q for q in p.points() if extract.is_tracked(q))
    n0 = len(list(p.points()))
    win.view3d.select_points([track.id])
    win.reg["lineup.extract_vertex"].trigger()
    scr, _ = vc.to_screen(V)
    hit = models.pick_3d(pane, *scr[3])
    assert hit is not None and hit[1] == [3]
    assert models.tool3d.press(pane, None, *scr[3])
    assert len(list(p.points())) == n0                     # no new point
    assert track.survey == "exact" and "vertex 3" in track.survey_source
    assert np.allclose(xform.point_world(p, track, 1), V[3])
    assert np.allclose(track.survey_pos, track.pos)
    win.session.undo()                                     # one step back
    assert track.survey == "free"
    # two tracks selected: nothing happens
    two = [q.id for q in p.points() if extract.is_tracked(q)][:2]
    win.view3d.select_points(two)
    assert models.extract(mesh, [3]) == [] and len(list(p.points())) == n0
    win.reg["lineup.extract_vertex"].trigger()


def test_alt_click_beside_the_tracks_selects_none_while_extracting(shot):
    """A selected track takes the picked vertex; Alt+click on the empty plate
    selects none, and the same pick then makes a new lineup point."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    win, cam, mesh = shot
    win.apply_layout("Lineup")
    win.resize(1500, 900)
    win.show()
    QApplication.processEvents()
    vp, models, p = win.viewport, win.view3d.models, win.session.project
    track = next(q for q in p.points() if extract.is_tracked(q))

    def alt_click(x, y):
        for kind, buttons in ((QMouseEvent.MouseButtonPress, Qt.LeftButton), (QMouseEvent.MouseButtonRelease, Qt.NoButton)):
            pos = QPointF(x, y)
            e = QMouseEvent(kind, pos, vp.mapToGlobal(pos), Qt.LeftButton, buttons, Qt.AltModifier)
            (vp.mousePressEvent if kind == QMouseEvent.MouseButtonPress else vp.mouseReleaseEvent)(e)

    tool = win.track.point_tool
    spots = tool.to_widget([q.tracks[cam.id].at(1) for q in p.points()
                            if cam.id in q.tracks and q.tracks[cam.id].at(1) is not None])
    grid = np.array([(x, y) for x in range(10, vp.width() - 10, 15) for y in range(10, vp.height() - 10, 15)], float)
    empty = grid[np.argmax(np.min(np.linalg.norm(grid[:, None] - spots[None], axis=2), axis=1))]
    for aid in ("", "lineup.extract_vertex", "view3d.lineup"):
        if aid:
            win.reg[aid].trigger()
        win.view3d.select_points([track.id])
        before = vp.xf.widget_to_image(0, 0)
        alt_click(*empty)
        assert win.view3d.selected_point_ids() == [], aid
        assert vp.xf.widget_to_image(0, 0) == before          # nothing panned
        at = tool.to_widget([track.tracks[cam.id].at(1)])[0]
        if 0 < at[0] < vp.width() and 0 < at[1] < vp.height():
            alt_click(*at)                                    # on a track: that one
            assert len(win.view3d.selected_point_ids()) == 1, aid
    win.view3d.lineup.set_active(False)
    win.view3d.select_points([])
    models.set_kind("vertex")
    n0 = len(list(p.points()))
    ids = models.extract(mesh, [0])
    assert len(list(p.points())) == n0 + 1 and track.id not in ids
    QApplication.processEvents()                              # the tool switches off after the pick


def test_projections_button_in_the_3d_orientation_window(shot):
    win, *_ = shot
    win.apply_layout("Orientation")
    from PySide6.QtWidgets import QToolButton

    b = next(x for c in win.edges.cols for x in c.findChildren(QToolButton) if x.text() == "Projections")
    ctx = win.view3d
    drawn = []
    ctx.models.projected.draw_gl = lambda r, view: drawn.append(1)
    for want in (False, True):
        b.click()
        assert ctx.settings.show_projected is want and b.isChecked() is want
        drawn.clear()
        for fn in ctx.extra_draw:
            try:
                fn(None, None)
            except Exception:
                pass
        assert bool(drawn) is want
