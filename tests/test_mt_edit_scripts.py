"""3DE's Manual Tracking edit scripts, written for RexJaw."""
import numpy as np

from rexjaw.core.scene import Track2D
from rexjaw.core.track import edit_scripts as ES
from tests.tde_fake import shot


def _tracked(p, cam):
    return next(q for q in p.points() if cam.id in q.tracks and q.solved)


def test_reverse_tracking_curves():
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    pt = _tracked(p, cam)
    t = pt.tracks[cam.id].copy()
    s.batch("rev", ES.reverse_cmds(p, [pt], cam))
    r = pt.tracks[cam.id]
    a, b = cam.first_frame, cam.last_frame
    assert np.array_equal(r.frames, np.sort(a + b - t.frames))
    assert np.allclose(r.xy, t.xy[::-1])
    s.batch("rev", ES.reverse_cmds(p, [pt], cam))
    assert pt.tracks[cam.id] == t


def test_reel_in_matches_backprojection_and_new_points():
    s = shot(object_group=False, mesh=False, distortion=True)
    p = s.project
    cam = p.cameras[0]
    pt = _tracked(p, cam)
    t = pt.tracks[cam.id].copy()
    pt.tracks[cam.id].xy += 3.0                                   # off by 3 px
    frames = range(cam.first_frame, cam.last_frame + 1)
    cmds, new = ES.reel_in_cmds(p, [pt], cam, frames)
    s.batch("reel", cmds)
    v = t.valid
    assert np.allclose(pt.tracks[cam.id].xy[v], t.xy[v], atol=1e-3)   # the fake's tracks are the projections
    cmds, new = ES.reel_in_cmds(p, [pt], cam, [cam.first_frame], mode="new")
    s.batch("reel new", cmds)
    assert len(new) == 1 and new[0].name.endswith("_prj3d") and len(new[0].tracks[cam.id].frames) == 1


def test_reverse_reel_in_moves_point_onto_rays():
    s = shot(object_group=False, mesh=False, distortion=True)
    p = s.project
    cam = p.cameras[0]
    pt = _tracked(p, cam)
    true = np.array(pt.pos)
    pt.pos = tuple(true + (0.5, -0.4, 0.3))
    cmds, failed = ES.reverse_reel_in_cmds(p, [pt], cam, cam.first_frame, cam.last_frame)
    s.batch("rr", cmds)
    assert not failed and pt.survey == "exact"
    assert np.linalg.norm(np.array(pt.pos) - true) < 0.5 * np.linalg.norm((0.5, -0.4, 0.3))


def test_insert_track_fills_gap_with_offset():
    src = Track2D(np.arange(1, 11), np.c_[np.arange(10.0), np.zeros(10)], np.ones(10, bool))
    tgt_frames = np.r_[1:4, 8:11]
    tgt = Track2D(tgt_frames, np.c_[tgt_frames - 1.0, np.full(6, 5.0)], np.ones(6, bool))
    out = ES.insert_track(tgt, src)
    assert out.frames.tolist() == list(range(1, 11))
    assert np.allclose(out.xy[:, 0], np.arange(10.0)) and np.allclose(out.xy[:, 1], 5.0)


def test_edit_track_move_with_fade_and_smooth():
    t = Track2D(np.arange(1, 21), np.c_[np.arange(20.0), np.zeros(20)], np.ones(20, bool))
    e = ES.edit_track(t, 8, 12, dx=0.0, dy=10.0, fade=2)
    assert e.xy[7:12, 1].tolist() == [10.0] * 5 and e.xy[6, 1] == 5.0 and e.xy[5, 1] == 0.0
    noisy = t.copy()
    noisy.xy[:, 1] = np.tile([1.0, -1.0], 10)
    sm = ES.edit_track(noisy, 1, 20, smooth=1)
    assert np.abs(sm.xy[2:-2, 1]).max() < 0.5


def test_manual_tracking_entries():
    import pytest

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
        cam = p.cameras[0]
        w.set_active_camera(cam.id)
        mt = w.manual_tracking
        for aid in ("mt.reverse_curves", "mt.reel_in", "mt.reel_in_frame", "mt.reverse_reel", "mt.insert_track",
                    "mt.edit_tracks", "mt.align_ref", "mt.stereo_match", "mt.stereo_track", "mt.push_points",
                    "mt.rshutter"):
            assert w.reg[aid].isEnabled(), aid
        a, b = [q for q in p.points() if cam.id in q.tracks and q.solved][:2]
        w.browser.select([a.id])
        t = a.tracks[cam.id].copy()
        assert mt.reverse_curves()
        w.session.undo()
        assert a.tracks[cam.id] == t
        assert mt.edit_tracks({"first": int(t.frames[0]), "last": int(t.frames[-1]), "dx": 2.0})
        assert np.allclose(a.tracks[cam.id].xy, t.xy + (2.0, 0.0))
        assert mt.reel_in({"mode": "overwrite", "apply": "all", "crop": 110.0}) == 1
        assert np.allclose(a.tracks[cam.id].xy[t.valid], t.xy[t.valid], atol=1e-3)
        w.playback.seek(int(t.frames[2]))
        assert mt.reel_in_frame() == 1
        assert mt.reverse_reel({"range": f"{t.frames[0]} {t.frames[-1]}"}) == 1
        # Insert Track: a's first frames removed, filled from b
        cut = a.tracks[cam.id].copy()
        cut.valid[:3] = False
        a.tracks[cam.id] = cut
        w.browser.select([a.id, b.id])
        assert mt.insert_track()
        tb = b.tracks[cam.id]
        filled = [f for f in cut.frames[:3] if tb.at(int(f)) is not None]
        assert filled and all(a.tracks[cam.id].at(int(f)) is not None for f in filled)
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_deform_track_workflow():
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    pt = _tracked(p, cam)
    t0 = pt.tracks[cam.id].copy()
    s.batch("buf", ES.buffer_track_cmds(p, [pt], cam))
    f = t0.frames[t0.valid]
    a, b = int(f[3]), int(f[9])
    # the artist moves the point at two frames and keys them
    for fr, d in ((a, (4.0, 0.0)), (b, (0.0, -6.0))):
        t = pt.tracks[cam.id].copy()
        i = int(np.searchsorted(t.frames, fr))
        t.xy[i] += d
        pt.tracks[cam.id] = t
        s.batch("key", ES.set_key_cmds(p, [pt], cam, fr))
    s.batch("deform", ES.deform_cmds(p, [pt], cam))
    d = pt.tracks[cam.id].xy - t0.xy
    ia, ib = int(np.searchsorted(t0.frames, a)), int(np.searchsorted(t0.frames, b))
    assert np.allclose(d[ia], (4, 0)) and np.allclose(d[ib], (0, -6))
    mid = (ia + ib) // 2
    w = (t0.frames[mid] - a) / (b - a)
    assert np.allclose(d[mid], (4 * (1 - w), -6 * w))
    assert np.allclose(d[:ia], 0) and np.allclose(d[ib + 1:], 0)
    s.batch("ext", ES.deform_cmds(p, [pt], cam, extend=True))
    d = pt.tracks[cam.id].xy - t0.xy
    assert np.allclose(d[0], (4, 0)) and np.allclose(d[-1], (0, -6))
    s.batch("rm", ES.remove_key_cmds(p, [pt], cam, b))
    assert list(ES.deform_state(p, pt.id, cam.id)["keys"]) == [str(a)]
    s.batch("restore", ES.restore_track_cmds(p, [pt], cam))
    assert pt.tracks[cam.id] == t0


def test_deform_track_entries():
    import pytest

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
        cam = p.cameras[0]
        w.set_active_camera(cam.id)
        pt = _tracked(p, cam)
        w.browser.select([pt.id])
        t0 = pt.tracks[cam.id].copy()
        assert not w.manual_tracking.deform_track("deform")          # nothing buffered yet
        w.reg["mt.deform.buffer"].trigger()
        fr = int(t0.frames[5])
        w.playback.seek(fr)
        t = pt.tracks[cam.id].copy()
        t.xy[5] += (3.0, 3.0)
        pt.tracks[cam.id] = t
        w.reg["mt.deform.create_key"].trigger()
        w.reg["mt.deform.auto_extend"].trigger()
        assert np.allclose(pt.tracks[cam.id].xy, t0.xy + 3.0)
        w.reg["mt.deform.restore"].trigger()
        assert pt.tracks[cam.id] == t0
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_gauge_markers_automatically(monkeypatch):
    import pytest

    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.core.track import data as D
    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        p = w.session.project
        cam = p.cameras[0]
        w.set_active_camera(cam.id)
        mt, ctl = w.manual_tracking, w.track
        monkeypatch.setattr(mt, "align", lambda pt, a, b: (101.5, 52.25))
        pt = ctl.place(100.0, 50.0, new_point=True)
        assert pt.tracks[cam.id].at(ctl.frame) == (100.0, 50.0)          # off: stays where it was put
        w.reg["mt.gauge_auto"].trigger()
        ctl.place(100.0, 50.0)
        assert pt.tracks[cam.id].at(ctl.frame) == (100.0, 50.0)          # pattern points do not snap
        w.session.batch("marker", D.set_point_settings_cmds(p, [pt.id], mode="marker"))
        ctl.place(100.0, 50.0)
        assert pt.tracks[cam.id].at(ctl.frame) == (101.5, 52.25)
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_cross_image_match_and_stereo_tracking():
    import sys
    from pathlib import Path

    from rexjaw.core.track import cross_match as X
    from rexjaw.core.track.image import FrameView
    from rexjaw.core.track.synthetic import render, texture

    sys.path.insert(0, str(Path(__file__).parent))
    from test_phase3_track import _scene

    tex, margin = texture(320, 240, seed=3)

    def img(dx, dy):
        g = render(tex, margin, 320, 240, np.eye(2), np.array([dx, dy]), 0.7, 0.005)
        return np.dstack([g, g, g, np.ones_like(g)])
    left = {1 + i: img(1.0 * i, 0.5 * i) for i in range(6)}
    right = {f: img(1.0 * (f - 1) + 9.0, 0.5 * (f - 1)) for f in left}       # the partner: 9 px over
    s, cam, ids = _scene(left, [(150.0, 120.0)], {"search_w": 61, "search_h": 61}, first=1)
    partner = s.add_camera(first_frame=1, last_frame=6)
    p = s.find(ids[0])
    s.set_track(p.id, cam.id, Track2D(np.arange(1, 7), [(150.0 + i, 120.0 + 0.5 * i) for i in range(6)],
                                      np.ones(6, bool), np.ones(6, bool)))
    st = X.match_into(s.project, p.id, cam, FrameView(left[1]), (150.0, 120.0), FrameView(right[1]), (152.0, 121.0))
    assert st is not None and np.hypot(st.x - 159.0, st.y - 120.0) < 0.2
    res = X.track_stereo(s.project, p, cam, partner, range(1, 7), lambda f: FrameView(left[f]),
                         lambda f: FrameView(right[f]))
    assert sorted(res) == list(range(1, 7))
    s.batch("stereo", X.key_cmds(s.project, p, partner.id, res, "stereo"))
    t = p.tracks[partner.id]
    assert np.allclose(t.xy, [(159.0 + i, 120.0 + 0.5 * i) for i in range(6)], atol=0.2)
    assert X.reference_keys(p, cam.id) == [(partner.id, f) for f in range(1, 7)]


def test_push_points_moves_along_camera_axes():
    from rexjaw.core.solve import transforms as T

    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    pts = [q for q in p.points() if q.solved][:2]
    f = cam.first_frame
    C = T.camera_to_world(cam, float(f))
    before = [np.array(q.pos) for q in pts]
    s.batch("push", ES.push_points_cmds(p, cam, f, pts, "away", 0.1))
    for q, b in zip(pts, before):
        d0 = np.linalg.norm(b - C[:3, 3])
        assert np.isclose(np.linalg.norm(np.array(q.pos) - C[:3, 3]), d0 * 1.1, rtol=1e-6)
    before = [np.array(q.pos) for q in pts]
    s.batch("push", ES.push_points_cmds(p, cam, f, pts, "up", 0.1))
    move = np.array(pts[0].pos) - before[0]
    assert np.allclose(move / np.linalg.norm(move), C[:3, 1], atol=1e-6)
    assert ES.push_points_cmds(p, cam, f, pts[:1], "left", 0.1, "point") == []   # the pivot itself stays
