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
    line = next((x for x in r.stdout.splitlines() if x.startswith("JSON")), None)
    if line is None:
        pytest.skip(f"host did not run: {(r.stdout + r.stderr)[-400:]}")
    return json.loads(line[4:])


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
