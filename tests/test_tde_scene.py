"""Open a 3DEqualizer scene (exported by the tde4 script) and compare solves.

3DE is not available here, so tests/tde_fake.py plays 3DE: the real export
script runs against it, and the JSON it writes is imported. The fake hands out
values 3DE would (cm, unit coordinates, frames from 1) and computes its
backprojections with RexJaw's maths, so a faithful import reproduces them to
round-off. It also hands out rotations transposed and object poses relative to
the camera, to check the importer works out how to read them.
"""
import copy
import json

import numpy as np
import pytest

from rexjaw.core.geometry import xform
from rexjaw.core.geometry.loader import mesh_data
from rexjaw.core.solve import transforms as T
from rexjaw.core.tde import compare, scene_import
from tests.tde_fake import Fake, shot


def _export(tmp_path, project, **kw):
    out = tmp_path / "fake_shot.3de.json"
    Fake(project, **kw).run(out)
    return out


@pytest.fixture(scope="module")
def solved():
    return shot()


def test_script_writes_the_scene(tmp_path, solved):
    out = _export(tmp_path, solved.project, missing=("getCameraFrameOffset",))
    data = json.loads(out.read_text())
    assert data["format"] == "rexjaw-3de-scene"
    assert len(data["cameras"]) == 1 and len(data["lenses"]) == 1
    assert [g["kind"] for g in data["groups"]] == ["CAMERA", "OBJECT"]
    assert data["lenses"][0]["samples"], "lens check samples missing"
    assert "getCameraList" in data["api"]
    # functions the fake does not offer are reported, not fatal
    assert any("getCameraFrameOffset is not available" in p for p in data["problems"])


@pytest.mark.parametrize("transposed,object_mode", [(False, "world"), (True, "camera"), (False, "camera")])
def test_import_reproduces_3de_exactly(tmp_path, solved, transposed, object_mode):
    src = solved.project
    res = scene_import.import_scene(_export(tmp_path, src, transposed=transposed, object_mode=object_mode))
    p = res.project
    ck = res.checks
    # RexJaw's maths on the imported solve gives 3DE's own numbers
    assert ck["pinhole"]["n"] > 100 and ck["pinhole"]["max"] < 1e-6
    assert ck["distorted"]["max"] < 1e-5
    assert all(st["max"] < 1e-6 for st in ck["lens"].values())
    assert ck["deviation_rexjaw"]["max"] < 1e-5
    assert res.conventions["camera_rotation"] == ("transposed" if transposed else "as given")
    assert res.conventions["object:Prop"].startswith(object_mode)
    # nodes
    cam0, cam = src.cameras[0], p.cameras[0]
    assert (cam.width, cam.height) == (1920, 1080)
    assert cam.filmback[0] == pytest.approx(cam0.filmback[0])
    lens = xform.lens_of(p, cam)
    assert lens.model == "radial_standard_deg4"
    assert lens.distortion["Distortion - Degree 2"] == pytest.approx(0.04)
    for f in (1, 7, 16):
        assert np.allclose(T.camera_to_world(cam, f), T.camera_to_world(cam0, f), atol=1e-9)
        assert xform.focal_mm(cam, lens, f) == pytest.approx(xform.focal_mm(cam0, xform.lens_of(src, cam0), f))
    g0 = next(g for g in src.groups if g.kind == "object")
    g = next(g for g in p.groups if g.kind == "object")
    for f in (1, 9, 16):
        assert np.allclose(T.group_to_world(p, g, f), T.group_to_world(src, g0, f), atol=1e-8)
    # points: tracks in pixels, solved positions, keyframes
    a = next(pt for gg in src.groups for pt in gg.points if pt.tracks)
    b = next(pt for gg in p.groups for pt in gg.points if pt.name == a.name)
    ta, tb = a.tracks[cam0.id], b.tracks[cam.id]
    assert np.array_equal(ta.frames, tb.frames)
    assert np.allclose(ta.xy, tb.xy, atol=1e-6)
    assert np.array_equal(ta.keyed, tb.keyed)
    assert np.allclose(a.pos, b.pos) and b.solved
    # 3D model from 3DE's vertices, placed the same
    m = p.meshes[0]
    assert m.source.endswith(".obj")
    md, md0 = mesh_data(p, m), mesh_data(src, src.meshes[0])
    assert np.allclose(xform.apply(xform.mesh_to_world(p, m, 1), md.vertices),
                       xform.apply(xform.mesh_to_world(src, src.meshes[0], 1), md0.vertices), atol=1e-6)


def test_compare_same_solve_and_gauge(tmp_path, solved):
    res = scene_import.import_scene(_export(tmp_path, solved.project))
    p = res.project
    c = compare.compare_solve(p)
    assert not c.ok and c.verdict.startswith("NOT COMPARED") and "Calc" in c.verdict   # nothing solved yet
    # the same solve moved, turned and scaled (the gauge) still matches
    S = np.eye(4)
    S[:3, :3] = 1.7 * T.euler_to_matrix([10.0, 25.0, -5.0], "ZXY")
    S[:3, 3] = (40.0, -12.0, 300.0)
    from rexjaw.core.geometry.orient import scene_transform_commands

    for cmd in scene_transform_commands(p, S):
        cmd.do(p)
    c = compare.compare_solve(p)
    assert c.data["alignment"]["scale"] == pytest.approx(1 / 1.7, rel=1e-6)
    assert c.ok, c.verdict + "\n" + "\n".join(c.lines)


def test_compare_finds_a_different_solve(tmp_path, solved):
    res = scene_import.import_scene(_export(tmp_path, solved.project))
    p = res.project
    cam = p.cameras[0]
    c = cam.curves["tx"]
    vals = c.values.copy()
    vals[5] += 15.0
    cam.curves["tx"] = type(c)(c.frames, vals)
    lens = xform.lens_of(p, cam)
    lens.distortion = dict(lens.distortion, **{"Distortion - Degree 2": 0.05})
    out = compare.compare_solve(p)
    assert not out.ok
    assert "path differs" in out.verdict and "lens" in out.verdict
    assert out.data["cameras"][cam.name]["worst_frame"] == 6
    assert out.data["deviation"]["rexjaw_solve"]["mean"] > out.data["deviation"]["3de_solve_rexjaw_maths"]["mean"]
    # restore puts 3DE's solve back
    for cmd in compare.restore_commands(p, compare.reference(p)):
        cmd.do(p)
    assert "has not been changed" in compare.compare_solve(p).verdict


def test_reference_survives_save_and_load(tmp_path, solved):
    from rexjaw.core.project_io import load_project, save_project

    res = scene_import.import_scene(_export(tmp_path, solved.project))
    save_project(res.project, tmp_path / "shot.rjt")
    p = load_project(tmp_path / "shot.rjt")
    assert compare.reference(p)["checks"]["pinhole"]["n"] > 0
    c = compare.compare_solve(p)
    assert c.data["cameras"] and c.verdict.startswith("NOT COMPARED")


def test_no_backprojections_falls_back(tmp_path):
    s = shot(object_group=False, mesh=False)
    res = scene_import.import_scene(_export(tmp_path, s.project, missing=("calcPointBackProjection2D",)))
    assert "unverified" in res.conventions["camera_rotation"]
    assert res.checks["pinhole"]["n"] == 0
    assert np.allclose(T.camera_to_world(res.project.cameras[0], 3), T.camera_to_world(s.project.cameras[0], 3))


def test_plate_frames_and_units():
    cam = {"start": 1001, "step": 2}
    assert list(scene_import.plate_frame(cam, [1, 2, 3])) == [1001, 1003, 1005]
    assert np.allclose(scene_import.unit_to_px([[0.25, 0.75]], 2000, 1000), [[500, 250]])
    assert scene_import.rexjaw_model("3DE4 Radial - Standard, Degree 4") == "radial_standard_deg4"
    assert scene_import.rexjaw_model("3DE Classic LD Model") == "classic"
    assert scene_import.rexjaw_model("Some Plugin Model") == ""


def test_wrong_file_is_refused(tmp_path):
    f = tmp_path / "x.json"
    f.write_text(json.dumps({"format": "rexjaw-interchange"}))
    with pytest.raises(ValueError, match="Export Scene for RexJaw"):
        scene_import.import_scene(f)


def test_export_script_copy(tmp_path):
    out = scene_import.write_export_script(tmp_path / "export_for_rexjaw.py")
    text = out.read_text()
    assert "import tde4" in text and "rexjaw-3de-scene" in text
    compile(text, str(out), "exec")
    _ = copy  # keep import used


def test_ui_open_compare_restore(tmp_path, solved):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.extensions import tde_scene
    from rexjaw.ui.main_window import MainWindow

    out = _export(tmp_path, solved.project)
    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        assert {"file.open_3de", "file.save_3de_script", "calc.compare_3de", "calc.restore_3de"} <= set(w.reg.actions)
        assert tde_scene.open_scene(w, str(out))
        app.processEvents()
        p = w.session.project
        assert p.cameras and compare.reference(p)
        text = w._tde_report.text.toPlainText()
        assert "pinhole backprojection" in text and "OK" in text
        # a different RexJaw solve, then compare and restore (one undo step)
        cam = p.cameras[0]
        c = cam.curves["ty"]
        w.session.set_curve(cam.id, "ty", type(c)(c.frames, c.values + 5.0))
        w.reg["calc.compare_3de"].trigger()
        assert w._tde_report.text.toPlainText().startswith("DIFFERENT")
        w.reg["calc.restore_3de"].trigger()
        w._tde_report.compare()
        assert w._tde_report.text.toPlainText().startswith("NOT COMPARED")   # 3DE's solve is back
        w.session.undo()
        assert compare.compare_solve(w.session.project).verdict.startswith("DIFFERENT")
    finally:
        w.session.undo_stack.set_clean()
        w._tde_report.close()
        w.close()


def test_points_not_calculated_in_3de_is_not_a_match(tmp_path):
    """Real 3DE 7.1 export (script 1.0): no point counted as calculated, so nothing
    could be compared. That must never read as SAME RESULT."""
    s_ = shot(object_group=False, mesh=False)
    for pt in s_.project.points():
        pt.solved = False
    res = scene_import.import_scene(_export(tmp_path, s_.project))
    p = res.project
    c = p.cameras[0].curves["tx"]
    p.cameras[0].curves["tx"] = type(c)(c.frames, c.values + 1e-3)
    v = compare.compare_solve(p).verdict
    assert v.startswith("NOT COMPARED") and "calculated in 3DE" in v


def test_real_3de_signatures(tmp_path, solved):
    """3DE 7.1: isPointCalculated3D (no getPointCalculated3D), 2-argument
    get3DModelRotationScale3D, parameter types that are not 'LDP_DOUBLE'."""
    f = Fake(solved.project)
    f.getLDModelParameterType = lambda model, name: "LDP_DOUBLE_ADJUST"
    out = tmp_path / "real.3de.json"
    f.run(out)
    data = json.loads(out.read_text())
    assert data["lenses"][0]["params"]["Distortion - Degree 2"] == pytest.approx(0.04)
    assert all(p["calculated"] for p in data["groups"][0]["points"])
    assert data["groups"][0]["models"][0]["rotation_scale"] is not None
    assert not [p for p in data["problems"] if "RotationScale" in p or "Calculated" in p]
