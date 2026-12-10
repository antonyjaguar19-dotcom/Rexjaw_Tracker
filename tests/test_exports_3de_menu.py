"""3DE's main-menu export / import entries that RexJaw now has: USD, 2D tracks
for After Effects, survey textfile, Import 2D Tracks."""
import re

import numpy as np
import pytest

from rexjaw.core.export import ExportOptions, export_scene
from rexjaw.core.export.tracks2d import read_tracks_ae, tracks3de_commands
from rexjaw.core.geometry import xform
from rexjaw.core.solve import survey as SV
from rexjaw.core.solve import transforms as T
from tests.tde_fake import shot


def _usd_matrix(text: str, prim: str, frame: int) -> np.ndarray:
    block = text[text.index(f'def Camera "{prim}"'):]
    block = block[block.index("xformOp:transform.timeSamples"):]
    m = re.search(rf"\n\s*{frame}: \( (.*?) \),\n", block)
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", m.group(1))]
    return np.array(nums).reshape(4, 4).T


def test_usd_camera_matches_the_scene(tmp_path):
    s = shot(object_group=True, mesh=True)
    p = s.project
    cam = p.cameras[0]
    res = export_scene(p, "usd", tmp_path / "shot.usda", ExportOptions(units="cm"))
    text = (tmp_path / "shot.usda").read_text()
    assert text.startswith("#usda 1.0") and 'upAxis = "Y"' in text and "metersPerUnit = 0.01" in text
    assert res.files == [str(tmp_path / "shot.usda")]
    f = int(cam.first_frame) + 3
    M = _usd_matrix(text, re.search(r'def Camera "([^"]+)"', text).group(1), f)
    ref = T.camera_to_world(cam, float(f))
    k = 1.0 if p.units == "cm" else {"mm": 0.1, "m": 100.0}.get(p.units, 1.0)
    assert np.allclose(M[:3, :3], ref[:3, :3], atol=1e-6) and np.allclose(M[:3, 3], ref[:3, 3] * k, atol=1e-4)
    assert f"horizontalAperture = {cam.filmback[0]:g}" in text.replace(".0\n", "\n")
    assert "def Mesh" in text and text.count("{") == text.count("}")
    assert len(re.findall(r'^        def Xform "', text, re.M)) == sum(len(g.points) for g in p.groups)


def test_ae_keyframes_and_tracks3de_round_trip(tmp_path):
    s = shot(object_group=False, mesh=False)
    p = s.project
    cam = p.cameras[0]
    res = export_scene(p, "tracks_ae", tmp_path / "ae.txt", ExportOptions())
    assert res.files
    pt = next(q for q in p.points() if cam.id in q.tracks)
    f = next(x for x in res.files if x.endswith(f"_{pt.name.replace(' ', '_')}.txt"))
    head = open(f).read()
    assert head.startswith("Adobe After Effects 8.0 Keyframe Data") and "End of Keyframe Data" in head
    rows = read_tracks_ae(f)
    t = pt.tracks[cam.id]
    first = int(cam.first_frame)
    fr, x, y = rows[0]
    assert (fr + first, x, y) == (int(t.frames[t.valid][0]), pytest.approx(t.xy[t.valid][0, 0]),
                                  pytest.approx(t.xy[t.valid][0, 1]))
    # tracks3de out, then read back into a fresh camera group copy
    export_scene(p, "tracks3de", tmp_path / "t.txt", ExportOptions())
    old = {q.name: q.tracks[cam.id].copy() for q in p.points() if cam.id in q.tracks}
    for q in p.points():
        q.tracks.pop(cam.id, None)
    cmds, n = tracks3de_commands(p, cam, tmp_path / "t.txt")
    s.batch("import", cmds)
    assert n == len(old)
    for name, t in old.items():
        q = next(q for q in p.points() if q.name == name)
        v = t.valid
        assert np.array_equal(q.tracks[cam.id].frames, t.frames[v])
        assert np.allclose(q.tracks[cam.id].xy, t.xy[v], atol=1e-6)


def test_survey_textfile_round_trip(tmp_path):
    s = shot(object_group=False, mesh=False)
    p = s.project
    pts = list(p.points())[:3]
    for i, q in enumerate(pts):
        q.survey, q.survey_pos = "exact", (i * 1.5, 2.0, -3.25)
        q.name = f"s{i}"
    path = tmp_path / "survey.txt"
    assert SV.export_survey_text(p, path) == 3
    rows = SV.read_csv(path)
    assert [r[0] for r in rows] == ["s0", "s1", "s2"] and rows[1][1] == (1.5, 2.0, -3.25)
    assert SV.export_survey_text(p, tmp_path / "one.txt", [pts[0].id]) == 1
    _ = xform


def test_menu_entries_are_live(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False)
        w.session.adopt(s.project, None, dirty=True)
        w.set_active_camera(w.session.project.cameras[0].id)
        reg = w.reg
        for aid in ("pipeline.export.usd", "pipeline.export.tracks_ae", "pipeline.export_survey",
                    "pipeline.import_tracks3de"):
            assert aid in reg.actions and reg[aid].isEnabled(), aid
        texts = []
        stack = [w.file_menu]
        while stack:
            for a in stack.pop().actions():
                if a.menu() is not None:
                    stack.append(a.menu())
                elif a.isEnabled():
                    texts.append(a.text().split("\t")[0].replace("&&", "&"))
        for t in ("USD...", "Export 2D Tracks to After Effects...", "Export Survey Textfile...",
                  "Import 2D Tracks..."):
            assert t in texts, t
        export_scene(w.session.project, "tracks3de", tmp_path / "t.txt", ExportOptions())
        assert w.main_menus.import_tracks(str(tmp_path / "t.txt")) > 0
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_triangulate_points_recovers_positions():
    from rexjaw.core.solve.triangulate_tool import triangulate_cmds

    s = shot(object_group=True, mesh=False, distortion=True)
    p = s.project
    pts = [q for q in p.points() if q.solved and q.tracks]
    truth = {q.id: np.array(q.pos) for q in pts}
    for q in pts:
        q.pos, q.solved = (0.0, 0.0, 0.0), False
    cmds, done, failed = triangulate_cmds(p, [q.id for q in pts])
    s.batch("tri", cmds)
    assert done == len(pts) and failed == 0
    for q in pts:
        assert q.solved and np.allclose(q.pos, truth[q.id], atol=1e-3) and q.error_px < 0.05
    s.undo()
    assert not any(q.solved for q in pts)


def test_overscan_bounding_box(monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication, QMessageBox

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.extensions.lens_view import overscan_bounding_box
    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s = shot(object_group=False, mesh=False, distortion=True)
        w.session.adopt(s.project, None, dirty=True)
        cam = w.session.project.cameras[0]
        w.set_active_camera(cam.id)
        box = overscan_bounding_box(w, [cam.first_frame])
        x0, y0, x1, y1 = box
        assert x0 < 0 and x1 > cam.width and x0 + x1 == cam.width and y0 + y1 == cam.height
        shown = []
        monkeypatch.setattr(QMessageBox, "information", lambda *a: shown.append(a[2]))
        assert w.reg["dg.overscan_box"].isEnabled()
        w.reg["dg.overscan_box"].trigger()
        assert shown and "Overscan" in shown[0]
        enabled = []
        stack = [a.menu() for a in w.menuBar().actions() if a.menu() is not None]
        while stack:
            for a in stack.pop().actions():
                if a.menu() is not None:
                    stack.append(a.menu())
                elif a.isEnabled():
                    enabled.append(a.text().split("\t")[0])
        assert "Calc Lens Distortion Overscan Bounding Box" in enabled
        assert "Triangulate Points" in enabled
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_nuke_tracker4_and_ld_node(tmp_path):
    import re

    s = shot(object_group=False, mesh=False, distortion=True)
    p = s.project
    cam = p.cameras[0]
    export_scene(p, "tracks_nuke", tmp_path / "t.nk", ExportOptions())
    text = (tmp_path / "t.nk").read_text()
    pts = [q for q in p.points() if cam.id in q.tracks and q.tracks[cam.id].valid.any()]
    assert f"{{ 1 31 {len(pts)} }}" in text and text.count("{curve K x1 1}") == len(pts)
    q = pts[0]
    t = q.tracks[cam.id]
    f = int(t.frames[t.valid][1])
    row = next(line for line in text.splitlines() if f'"{q.name}"' in line)
    xs, ys = re.findall(r"\{curve (x[^}]*)\}", row)[:2]
    vx = dict(zip(xs.split()[0::2], map(float, xs.split()[1::2])))
    vy = dict(zip(ys.split()[0::2], map(float, ys.split()[1::2])))
    assert abs(vx[f"x{f}"] - t.at(f)[0]) < 1e-3 and abs(vy[f"x{f}"] - (cam.height - t.at(f)[1])) < 1e-3
    res = export_scene(p, "nuke_ld", tmp_path / "ld.nk", ExportOptions())
    ld = (tmp_path / "ld.nk").read_text()
    assert res.files and "LD_3DE4_Radial_Standard_Degree_4 {" in ld and " inputs 0" in ld
    assert "Distortion_Degree_2 0.04" in ld
