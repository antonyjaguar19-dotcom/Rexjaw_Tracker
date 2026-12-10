"""3DE's Object Browser and Timeline edit scripts, written for RexJaw:
duplicate, move, rename, split and shift."""
import numpy as np
import pytest

from rexjaw.core import browser_edit as BE
from tests.tde_fake import shot


def _do(s, cmds, label="edit"):
    s.batch(label, cmds)


def test_duplicate_camera_copies_tracks_and_undoes():
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    n_tracked = sum(1 for q in p.points() if cam.id in q.tracks)
    cmds, new = BE.duplicate_camera(p, cam.id)
    _do(s, cmds)
    assert new.name == f"{cam.name} copy" and new.id != cam.id and len(p.cameras) == 2
    assert sum(1 for q in p.points() if new.id in q.tracks) == n_tracked
    q = next(q for q in p.points() if cam.id in q.tracks)
    assert q.tracks[new.id] == q.tracks[cam.id] and q.tracks[new.id] is not q.tracks[cam.id]
    assert np.array_equal(new.curves["tx"].values, cam.curves["tx"].values)
    s.undo()
    assert len(p.cameras) == 1 and all(len(q.tracks) == 1 for q in p.points() if q.tracks)


def test_duplicate_lens_group_points():
    s = shot(object_group=True, mesh=False)
    p = s.project
    lens = p.lenses[0]
    _do(s, BE.duplicate_lens(p, lens.id)[0])
    assert [l.name for l in p.lenses] == [lens.name, f"{lens.name} copy"]
    cam_group = next(g for g in p.groups if g.kind == "camera")
    cmds, g2 = BE.duplicate_group(p, cam_group.id)
    _do(s, cmds)
    assert g2.kind == "object" and len(g2.points) == len(cam_group.points)       # one camera group only
    assert not {q.id for q in g2.points} & {q.id for q in cam_group.points}
    a, b = cam_group.points[:2]
    cmds, new = BE.duplicate_points(p, [a.id, b.id])
    _do(s, cmds)
    assert [q.name for q in new] == [f"{a.name} copy", f"{b.name} copy"]
    assert cam_group.points[-2:] == new
    assert BE.copy_name(p, "point", a.name) == f"{a.name} copy 2"


def test_move_points_and_rename():
    s = shot(object_group=True, mesh=False)
    p = s.project
    src = next(g for g in p.groups if g.kind == "camera")
    dst = next(g for g in p.groups if g.kind == "object")
    a, b = src.points[:2]
    n = len(dst.points)
    _do(s, BE.move_points(p, [a.id, b.id], dst.id))
    assert len(dst.points) == n + 2 and a.id not in {q.id for q in src.points}
    moved = p.find(a.id)
    assert moved.tracks and not moved.solved                       # tracks go along, calc result does not
    s.undo()
    assert p.group_of(a.id) is src and p.find(a.id).solved
    _do(s, BE.rename_points(p, [a.id, b.id], "rock_", 7, digits=2))
    assert (p.find(a.id).name, p.find(b.id).name) == ("rock_07", "rock_08")


def test_split_and_shift_tracks():
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    pt = next(q for q in p.points() if cam.id in q.tracks and len(q.tracks[cam.id].frames) > 6)
    t = pt.tracks[cam.id].copy()
    mid = int(t.frames[len(t.frames) // 2])
    cmds, new = BE.split_point(p, pt.id, cam.id, mid)
    _do(s, cmds)
    assert pt.tracks[cam.id].frames.max() < mid and new.tracks[cam.id].frames.min() == mid
    assert len(pt.tracks[cam.id].frames) + len(new.tracks[cam.id].frames) == len(t.frames)
    assert BE.split_point(p, pt.id, cam.id, int(t.frames[0]))[0] == []       # nothing before: no split
    s.undo()
    assert pt.tracks[cam.id] == t
    _do(s, BE.shift_tracks(p, [pt.id], cam.id, 5))
    assert np.array_equal(pt.tracks[cam.id].frames, t.frames + 5)
    assert np.array_equal(pt.tracks[cam.id].xy, t.xy)
    assert BE.shift_tracks(p, [pt.id], cam.id, 0) == []


def test_object_browser_entries():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        reg = w.reg
        for aid in ("ob.dup_camera", "ob.dup_lens", "ob.dup_group", "ob.dup_point", "ob.move_points",
                    "ob.rename", "tl.split", "tl.shift", "ob.info.calc", "ob.info.tracking", "ob.info.blend"):
            assert reg[aid].isEnabled(), aid
        for aid in ("ob.info.infinite", "ob.info.fov", "ob.info.autotrack", "ob.copy_ref"):
            assert not reg[aid].isEnabled(), aid
        a, b = list(p.points())[:2]
        w.browser.select([a.id, b.id])
        assert w.panel_windows.rename_points("pt", 1)
        assert (a.name, b.name) == ("pt1", "pt2")
        reg["ob.dup_point"].trigger()
        assert set(w.browser.selected_ids()) == {q.id for q in p.points() if q.name in ("pt1 copy", "pt2 copy")}
        reg["ob.dup_camera"].trigger()
        assert len(p.cameras) == 2
        # point infos: the chosen ones, in 3DE's order
        reg["ob.info.tracking"].trigger()
        reg["ob.info.calc"].trigger()
        assert w.browser._point_state(a) == "Active, Pattern"
        reg["ob.info.calc"].trigger()
        reg["ob.info.tracking"].trigger()
        assert w.browser._point_state(a).startswith("active")          # back to RexJaw's summary
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_transform_2d_tracks():
    from rexjaw.core.browser_edit import transform_tracks
    from tests.tde_fake import shot

    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    pt = next(q for q in p.points() if cam.id in q.tracks)
    old = pt.tracks[cam.id].xy.copy()
    c = (cam.width / 2.0, cam.height / 2.0)
    s.batch("t", transform_tracks(p, [pt.id], cam.id, dx=3.0, dy=-2.0, scale=2.0, angle_deg=90.0, center=c))
    new = pt.tracks[cam.id].xy
    rel = old - c
    want = np.stack([-rel[:, 1], rel[:, 0]], 1) * 2.0 + c + (3.0, -2.0)
    assert np.allclose(new, want)
    assert transform_tracks(p, [pt.id], cam.id) == []
    s.undo()
    assert np.allclose(pt.tracks[cam.id].xy, old)


def test_timeline_auto_center():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow
    from tests.tde_fake import shot

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        w.set_active_camera(w.session.project.cameras[0].id)
        tl = w.panel_windows.timeline
        assert w.reg["tl.auto_center"].isEnabled()
        tl.x0, tl.x1 = 0.5, 10.5
        w.reg["tl.auto_center"].trigger()
        w.playback.seek(12)
        assert (tl.x0 + tl.x1) / 2 == pytest.approx(12) and tl.x1 - tl.x0 == pytest.approx(10)
        w.reg["tl.auto_center"].trigger()
        w.playback.seek(3)
        assert (tl.x0 + tl.x1) / 2 == pytest.approx(12)
    finally:
        w.session.undo_stack.set_clean()
        w.close()
