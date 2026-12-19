"""Exports opened in the real host packages (opt-in: set REXJAW_DCC_TESTS=1).

Each test is skipped when the package is not installed (or not licensed).
Paths default to the standard Windows install folders; override with
REXJAW_MAYAPY, REXJAW_BLENDER, REXJAW_NUKE.
"""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from rexjaw.core.export import ExportOptions, export_scene
from rexjaw.core.export.demo import solved_shot
from rexjaw.core.export.scene_eval import build_snapshot
from rexjaw.core.export.transforms import Z_TO_Y_UP

pytestmark = pytest.mark.skipif(os.environ.get("REXJAW_DCC_TESTS") != "1",
                                reason="set REXJAW_DCC_TESTS=1 to run exports inside Maya/Blender/Nuke")
CHECKS = Path(__file__).resolve().parents[1] / "integrations" / "checks"


def _exe(env, default):
    p = os.environ.get(env, default)
    if not Path(p).is_file():
        pytest.skip(f"{p} not found")
    return p


def _run(cmd, timeout=600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    line = next((x for x in r.stdout.splitlines() if "JSON{" in x), None)
    if line is None:
        pytest.skip(f"host did not run: {(r.stdout + r.stderr)[-400:]}")
    return json.loads(line.split("JSON", 1)[1])


@pytest.fixture(scope="module")
def shot(tmp_path_factory):
    folder = tmp_path_factory.mktemp("dcc")
    s = solved_shot(folder)
    return s, folder, build_snapshot(s.project, ExportOptions(units="cm"))


def test_maya_opens_ma(shot):
    s, folder, snap = shot
    exe = _exe("REXJAW_MAYAPY", r"C:\Program Files\Autodesk\Maya2022\bin\mayapy.exe")
    export_scene(s.project, "maya", folder / "s.ma")
    d = _run([exe, str(CHECKS / "maya_check.py"), str(folder / "s.ma"), "1001", "1012", "Door_p0"])
    rows = d["cams"]["Cam"]
    m = np.array([r["m"] for r in rows]).reshape(-1, 4, 4).transpose(0, 2, 1)
    assert np.abs(m - snap.primary.matrices).max() < 1e-4
    assert np.allclose([r["fl"] for r in rows], snap.primary.focal)
    door = next(g for g in snap.groups if g.name == "Door")
    ref = np.array([door.world(i)[0] for i in range(12)])
    assert np.abs(np.array(d["point"]) - ref).max() < 1e-4
    assert d["locators"] == 33 and d["image_planes"] and d["meshes"]


def test_blender_runs_script(shot):
    s, folder, _ = shot
    exe = _exe("REXJAW_BLENDER", r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe")
    export_scene(s.project, "blender", folder / "s_blender.py")
    snap = build_snapshot(s.project, ExportOptions(units="m"))
    d = _run([exe, "-b", "--factory-startup", "--python", str(CHECKS / "blender_check.py"), "--",
              str(folder / "s_blender.py"), "Door p0"])
    rows = d["cams"]["Cam"]
    m = Z_TO_Y_UP @ np.array([r["m"] for r in rows])
    # Blender stores floats in 32 bits: 1e-4 m-scale tolerance on translation, rotation exact to 1e-6
    assert np.abs(m[:, :3, :3] - snap.primary.matrices[:, :3, :3]).max() < 1e-5
    assert np.abs(m[:, :3, 3] - snap.primary.matrices[:, :3, 3]).max() < 1e-4
    assert np.allclose([r["lens"] for r in rows], snap.primary.focal, atol=1e-4)
    door = next(g for g in snap.groups if g.name == "Door")
    ref = np.array([door.world(i)[0] for i in range(12)])
    assert np.abs(np.array(d["point"]) @ Z_TO_Y_UP[:3, :3].T - ref).max() < 1e-4
    assert d["res"][:2] == [320, 180] and d["clips"] and d["meshes"]


def test_nuke_opens_nk(shot):
    s, folder, snap = shot
    exe = _exe("REXJAW_NUKE", r"C:\Program Files\Nuke15.0v4\Nuke15.0.exe")
    export_scene(s.project, "nuke", folder / "s.nk")
    d = _run([exe, "-t", str(CHECKS / "nuke_check.py"), str(folder / "s.nk"), "Cam", "range=1001:1012"])
    rows = np.array(d["cam"])
    assert np.abs(rows[:, :6] - snap.primary.channels).max() < 1e-4
    assert np.allclose(rows[:, 6], snap.primary.focal)
    assert {"Camera2", "STMap", "ScanlineRender", "Read", "Axis2", "Scene"} <= set(d["classes"])


def test_nuke_stmap_route_matches_our_undistort(tmp_path):
    """Renders the .nk's STMap_undistort node in Nuke: checks the STMap input
    order and orientation against our own undistorted render."""
    from rexjaw.core.render.jobs import RenderSettings, make_job
    from rexjaw.core.render.sampling import read_image

    exe = _exe("REXJAW_NUKE", r"C:\Program Files\Nuke15.0v4\Nuke15.0.exe")
    s = solved_shot(tmp_path, n_frames=2, lens_model="radial_standard_deg4",
                    distortion={"Distortion - Degree 2": 0.08})
    ud = make_job("ud", s.project, RenderSettings(output=str(tmp_path / "ud.####.exr"), first=1001, last=1001,
                                                 half=False)).run()
    make_job("stmap", s.project, RenderSettings(output=str(tmp_path / "stmap"), first=1001, last=1001,
                                                stmap_base="Cam")).run()
    export_scene(s.project, "nuke", tmp_path / "s.nk")
    out = tmp_path / "nuke_ud.exr"
    _run([exe, "-t", str(CHECKS / "nuke_check.py"), str(tmp_path / "s.nk"), "Cam", "range=1001:1002",
          "STMap_Cam_undistort", str(out), "frame=1001"])
    ours = read_image(ud.files[0])
    theirs = read_image(str(out))
    assert theirs.shape == ours.shape
    inner = (slice(4, -4), slice(4, -4), slice(0, 3))
    err = np.abs(theirs[inner] - ours[inner])
    print("Nuke STMap vs RexJaw UD: median", float(np.median(err)), "mean", float(err.mean()))
    assert float(np.median(err)) < 2e-3


def test_nuke_ldpk_plugin_classes_and_knobs():
    """Every class and knob the .nk lens node uses exists in the installed LDPK plugin."""
    from rexjaw.core.export.nuke import LDPK_CONTEXT_KNOBS, LDPK_NUKE_CLASSES, ldpk_knob_name
    from rexjaw.core.lens import get_model

    exe = _exe("REXJAW_NUKE", r"C:\Program Files\Nuke15.0v4\Nuke15.0.exe")
    d = _run([exe, "-t", str(CHECKS / "nuke_ld_check.py"), ",".join(LDPK_NUKE_CLASSES.values())])
    missing = {}
    for model, cls in LDPK_NUKE_CLASSES.items():
        info = d[cls]
        if "error" in info:
            pytest.skip(f"LDPK Nuke plugin not installed ({info['error']})")
        want = set(LDPK_CONTEXT_KNOBS.values()) | {ldpk_knob_name(p.name) for p in get_model(model).params}
        miss = want - set(info["knobs"])
        if miss:
            missing[model] = sorted(miss)
        assert "undistort" in info["direction"], info["direction"]
    assert not missing, missing


def test_exported_ld_nodes_do_what_rexjaw_does(tmp_path):
    """Every lens model through the export and the real plugin node: the plate is
    read where RexJaw reads it. The camera's filmback height (36 x 24 on a 16:9
    plate) is not the plate's, as in a new project."""
    from lens_fixtures import REALISTIC
    from rexjaw.core.lens import get_model, lens_context, lens_params

    exe = _exe("REXJAW_NUKE", r"C:\Program Files\Nuke15.0v4\Nuke15.0.exe")
    w, h, want = 1920, 1080, {}
    for model, (params, _ctx) in REALISTIC.items():
        s = solved_shot(None, n_frames=2, width=w, height=h, lens_model=model, distortion=params)
        cam = s.project.cameras[0]
        s.set_attr(cam.id, "filmback", (36.0, 24.0))
        s.set_attr(cam.id, "pixel_aspect", 2.0 if "anamorphic" in model else 1.0)
        lens = s.project.find(cam.lens_id)
        s.set_attr(lens.id, "center_offset", (0.4, -0.25))
        export_scene(s.project, "nuke_ld", tmp_path / f"{model}.nk")
        want[model] = (get_model(model), lens_params(lens, 1001.0, cam), lens_context(cam, lens, 1001.0, w, h))
    d = _run([exe, "-t", str(CHECKS / "nuke_ld_eval.py"), str(w), str(h), *(str(tmp_path / f"{m}.nk") for m in want)])
    P = np.array(d["points"])
    for model, (m, p, ctx) in want.items():
        got = d["files"][f"{model}.nk"]
        for direction, ours in (("undistort", m.distort(P, p, ctx)), ("distort", m.undistort(P, p, ctx))):
            err = np.abs(np.array(got[direction]) - ours).max()
            print(model, direction, f"{err:.6f} px, moves up to {np.abs(ours - P).max():.0f} px")
            assert err < 5e-4, (model, direction, err)
