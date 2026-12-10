"""Phase 10 exports: every format re-read and checked against the scene.

Gate: the same synthetic solved shot re-read from the Maya, Nuke and Blender
outputs gives camera values within 1e-4 of the scene and projects the 3D
points within 0.5 px of our own projection.
"""
import json
import sys
from unittest import mock

import numpy as np
import pytest

from rexjaw.core.export import ExportOptions, export_scene, formats
from rexjaw.core.export import readback
from rexjaw.core.export.demo import solved_shot
from rexjaw.core.export.scene_eval import build_snapshot
from rexjaw.core.export.transforms import euler_to_matrix, matrix_to_euler


@pytest.fixture(scope="module")
def shot(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shot")
    return solved_shot(folder), folder


GATE_OPTIONS = [ExportOptions(), ExportOptions(units="m", scale=2.0, frame_shift=-1000)]


@pytest.mark.parametrize("fmt,name", [("maya", "s.ma"), ("nuke", "s.nk"), ("blender", "s_blender.py")])
@pytest.mark.parametrize("opt", range(len(GATE_OPTIONS)))
def test_gate_reread_camera_and_projection(shot, tmp_path, fmt, name, opt):
    s, _ = shot
    o = GATE_OPTIONS[opt]
    export_scene(s.project, fmt, tmp_path / name, o)
    r = readback.verify(s.project, fmt, tmp_path / name, o)
    print(fmt, opt, r)
    assert r["frames"] == 12 and r["points"] == 33
    assert r["channel_error"] < 1e-4
    assert r["focal_error"] < 1e-4
    assert r["projection_error_px"] < 0.5


def test_fbx_reread(shot, tmp_path):
    s, _ = shot
    export_scene(s.project, "fbx", tmp_path / "s.fbx")
    r = readback.verify(s.project, "fbx", tmp_path / "s.fbx")
    assert r["points"] == 33
    assert r["channel_error"] < 1e-4 and r["projection_error_px"] < 0.01


def test_rotation_helpers_match_every_order():
    rng = np.random.default_rng(0)
    for order in ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"):
        a = rng.uniform(-80, 80, (20, 3))
        assert np.allclose(matrix_to_euler(euler_to_matrix(a, order), order), a, atol=1e-9)


def test_every_format_writes_and_is_deterministic(shot, tmp_path):
    s, _ = shot
    for f in formats():
        if f.name == "alembic":       # written by Blender, which stamps the date in the file
            continue
        a = export_scene(s.project, f.name, tmp_path / f.name / f"x{f.extension}")
        first = [open(x, "rb").read() for x in a.files]
        b = export_scene(s.project, f.name, tmp_path / f.name / f"x{f.extension}")
        assert a.files and a.files == b.files, f.name
        assert first == [open(x, "rb").read() for x in b.files], f.name


def test_flame_ascii_matches_scene(shot, tmp_path):
    from rexjaw.core.export.flame import read_flame

    s, _ = shot
    res = export_scene(s.project, "flame", tmp_path / "s.txt")
    assert any(f.endswith(".fbx") for f in res.files)
    d = read_flame(tmp_path / "s.txt")
    snap = build_snapshot(s.project, ExportOptions(units=s.project.units))
    rows = np.array(d["cameras"]["Cam"]["rows"])
    assert np.allclose(rows[:, 0], snap.out_frames)
    assert np.abs(rows[:, 1:7] - snap.primary.channels).max() < 1e-6
    assert np.abs(rows[:, 7] - snap.primary.focal).max() < 1e-9
    assert len(d["points"]) == 33 and "Door" in d["groups"]


def test_2d_track_formats(shot, tmp_path):
    from rexjaw.core.export.tracks2d import read_tracks3de

    s, _ = shot
    cam = s.project.cameras[0]
    p = s.project.groups[0].points[0]
    tr = p.tracks[cam.id]
    export_scene(s.project, "tracks3de", tmp_path / "t.txt")
    d = read_tracks3de(tmp_path / "t.txt")
    rows = np.array(d[p.name])
    assert np.allclose(rows[:, 0], tr.frames)
    assert np.allclose(rows[:, 1], tr.xy[:, 0]) and np.allclose(rows[:, 2], cam.height - tr.xy[:, 1])
    res = export_scene(s.project, "tracks", tmp_path / "pp" / "trk.txt")
    one = [f for f in res.files if f.endswith(p.name.replace(" ", "_") + ".txt")][0]
    data = np.loadtxt(one, comments="#")
    assert np.allclose(data[:, 1:3], rows[:, 1:3])


def test_3de_interchange_and_script_with_stub_api(shot, tmp_path):
    s, _ = shot
    res = export_scene(s.project, "3de", tmp_path / "shot.rjx.json")
    jpath, spath = res.files
    d = json.loads(open(jpath).read())
    cam = s.project.cameras[0]
    assert d["format"] == "rexjaw-interchange" and len(d["cameras"]) == 1
    pt = d["groups"][0]["points"][0]
    tr = s.project.groups[0].points[0].tracks[cam.id]
    x, y = pt["tracks"][cam.id][0][1:3]
    assert x == pytest.approx(tr.xy[0, 0] / cam.width) and y == pytest.approx(1 - tr.xy[0, 1] / cam.height)
    tde4 = mock.MagicMock()
    with mock.patch.dict(sys.modules, {"tde4": tde4}):
        code = open(spath).read()
        exec(compile(code, spath, "exec"), {"__file__": spath, "__name__": "__main__"})
    names = [c[0] for c in tde4.method_calls]
    assert names.count("createPoint") == 33
    assert names.count("setPGroupPosition3D") == 2 * 12      # camera path + door motion
    assert "setCameraPath" in names and "updateGUI" in names


def test_houdini_script_runs_with_stub_api(shot, tmp_path):
    s, _ = shot
    from rexjaw.core.export.houdini import read_data

    res = export_scene(s.project, "houdini", tmp_path / "h.py")
    d = read_data(res.files[0])
    snap = build_snapshot(s.project, ExportOptions(units="m"))
    assert np.abs(np.array(d["cameras"][0]["t"]) - snap.primary.channels[:, :3]).max() < 1e-8
    hou = mock.MagicMock()
    with mock.patch.dict(sys.modules, {"hou": hou}):
        exec(compile(open(res.files[0]).read(), res.files[0], "exec"), {"__name__": "__main__"})
    assert hou.node.called


def test_nuke_lens_node_uses_model_parameter_names(tmp_path):
    from rexjaw.core.export.nuke import LDPK_NUKE_CLASSES, ldpk_knob_name
    from rexjaw.core.lens import get_model

    s = solved_shot(None, lens_model="radial_standard_deg4",
                    distortion={"Distortion - Degree 2": 0.05, "Quartic Distortion - Degree 4": -0.01})
    res = export_scene(s.project, "nuke", tmp_path / "ld.nk")
    text = open(res.files[0]).read()
    assert LDPK_NUKE_CLASSES["radial_standard_deg4"] + " {" in text
    for p in get_model("radial_standard_deg4").params:
        assert f" {ldpk_knob_name(p.name)} " in text
    assert " Distortion_Degree_2 0.05" in text
    assert "STMap {" in text and "direction undistort" in text
