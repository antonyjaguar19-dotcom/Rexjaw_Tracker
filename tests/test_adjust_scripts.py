"""The Adjustment menu's scripts: parameters added to the parameter adjustment."""
import numpy as np
import pytest

from rexjaw.core.adjust import params as P
from rexjaw.core.adjust import script_params as S
from rexjaw.core.solve import transforms as T
from tests.tde_fake import shot


def test_script_parameters_list_and_apply():
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    pts = [q for q in p.points() if q.solved][:3]
    pts[0].survey, pts[0].survey_pos = "exact", (1.0, 2.0, 3.0)
    d = s.add_constraint("distance", [pts[1].id, pts[2].id])
    d.value = 5.0
    pl = s.add_constraint("plane", [q.id for q in pts])
    keys = (S.point_keys(pts) + S.distance_keys([d]) + S.plane_keys([pl]) + S.zoom_keys(cam) + S.path_keys(cam))
    assert len(S.point_keys(pts)) == 3                      # only the surveyed point
    s.batch("add", S.add_cmds(p, keys))
    assert S.add_cmds(p, keys) == []
    defs = {d_.key: d_ for d_ in P.list_parameters(p)}
    for k in keys:
        assert k in defs, k
    assert defs[f"{pts[0].id}:survey_y"].current == 2.0
    assert defs[f"{d.id}:distance"].current == 5.0
    assert defs[f"{cam.id}:zoom_scale"].current == 1.0
    # apply
    s.batch("v", P.value_commands(p, {f"{pts[0].id}:survey_z": 7.0, f"{d.id}:distance": 6.0}))
    assert pts[0].survey_pos == (1.0, 2.0, 7.0) and d.value == 6.0
    s.batch("plane", P.value_commands(p, {f"{pl.id}:plane_az": 0.0, f"{pl.id}:plane_el": 90.0,
                                          f"{pl.id}:plane_offset": 1.5}))
    assert np.allclose(pl.extra["normal"], [0, 0, 1], atol=1e-9) and pl.extra["offset"] == 1.5
    assert abs(P.get_value(p, f"{pl.id}:plane_el") - 90.0) < 1e-6
    # camera path: moved 10 along x in global space, the path's shape kept
    f = cam.first_frame
    C0 = T.camera_to_world(cam, float(f))
    s.batch("path", P.value_commands(p, {f"{cam.id}:path_tx": 10.0, f"{cam.id}:path_rz": 5.0}))
    C1 = T.camera_to_world(cam, float(f))
    D = np.eye(4)
    D[:3, :3] = T.euler_to_matrix([0.0, 0.0, 5.0], cam.rotation_order)
    D[:3, 3] = [10.0, 0, 0]
    assert np.allclose(C1, D @ C0, atol=1e-6)
    assert P.get_value(p, f"{cam.id}:path_tx") == 0.0      # relative: reads "as is" again
    # curve vertex
    k = S.cv_keys({type("R", (), {"node_id": cam.id, "channel": "tx"})(): {f}})[0]
    s.batch("cv", S.add_cmds(p, [k]))
    assert P.get_value(p, k) == pytest.approx(cam.curves["tx"].evaluate(float(f)))
    s.batch("cv", P.value_commands(p, {k: 42.0}))
    assert cam.curves["tx"].evaluate(float(f)) == 42.0
    s.undo()
    s.undo()
    assert S.keys(p) == keys


def test_adjustment_menu_entries():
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
        w.set_active_camera(p.cameras[0].id)
        for aid in ("adjust.script_path", "adjust.script_cvs", "adjust.script_distance", "adjust.script_points",
                    "adjust.script_plane", "adjust.script_zoom"):
            assert w.reg[aid].isEnabled(), aid
        mm = w.main_menus
        assert mm.adjust_script("zoom", open_window=False) == 2
        assert mm.adjust_script("points", open_window=False) == 0      # nothing selected
        q = next(x for x in p.points() if x.solved)
        q.survey = "approx"
        w.browser.select([q.id])
        assert mm.adjust_script("points", open_window=False) == 3
        assert len(S.keys(p)) == 5
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_import_reference_frames(tmp_path):
    from rexjaw.core import browser_edit as BE

    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    empty = s.add_camera(kind="reference")
    paths = [str(tmp_path / f"ref_{i}.jpg") for i in range(3)]
    cmds, made = BE.reference_cameras_cmds(p, paths, cam.lens_id, cam, [empty])
    s.batch("refs", cmds)
    assert made[0] is empty and empty.footage == paths[0]
    assert all(c.kind == "reference" and c.first_frame == 1 and c.lens_id == cam.lens_id for c in made[1:])
    assert [c.footage for c in made] == paths and len(p.cameras) == 4
