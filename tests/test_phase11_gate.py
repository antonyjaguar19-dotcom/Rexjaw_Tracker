"""Phase 11 gate: a synthetic shot is built, solved, rendered undistorted and
exported from the command line with no display, and the results match the
same operations done through the UI code paths."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FORMATS = (("maya", "shot.ma"), ("nuke", "shot.nk"), ("blender", "shot_blender.py"), ("fbx", "shot.fbx"),
           ("3de", "shot.rjx.json"))


def cli(*args, check=True):
    env = {k: v for k, v in os.environ.items() if k not in ("QT_QPA_PLATFORM", "DISPLAY")}
    r = subprocess.run([sys.executable, "-m", "rexjaw.cli", *map(str, args)], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=600)
    if check and r.returncode != 0:
        raise AssertionError(f"cli {args} -> {r.returncode}\n{r.stdout}\n{r.stderr}")
    return r


@pytest.fixture(scope="module")
def batch(tmp_path_factory):
    d = tmp_path_factory.mktemp("batch")
    cli("demo", d / "shot.rjt", "--frames", 6, "--lens-model", "radial_standard_deg4",
        "--distortion", "Distortion - Degree 2=0.05")
    shutil.copy(d / "shot.rjt", d / "unsolved.rjt")
    shutil.copy(d / "shot.rjt.npz", d / "unsolved.rjt.npz")
    solve = cli("solve", d / "shot.rjt", "-q", check=False)
    solver = solve.returncode != 3
    if solver:
        assert solve.returncode == 0, solve.stdout + solve.stderr
    cli("render-ud", d / "shot.rjt", "--out", d / "cli" / "ud.####.exr", "-q")
    for fmt, name in FORMATS:
        extra = ["--verify"] if fmt in ("maya", "nuke", "blender") else []
        cli("export", d / "shot.rjt", "--format", fmt, "--out", d / "cli" / name, *extra)
    return d, solver, solve.stdout


def test_cli_needs_no_display_and_reports_failures(batch, tmp_path):
    d, solver, out = batch
    r = subprocess.run([sys.executable, "-c", "import sys, rexjaw.cli as c; c.main(['info', sys.argv[1]]);"
                        "print('QT' if any(m.startswith('PySide6') for m in sys.modules) else 'NOQT')",
                        str(d / "shot.rjt")], cwd=ROOT, capture_output=True, text=True,
                       env={k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"})
    assert r.stdout.strip().endswith("NOQT") and "solved" in r.stdout
    if not solver:
        pytest.skip("SOLVER NOT MERGED: solve step skipped (exit 3); render and export still gated")
    assert "solved:" in out
    assert cli("info", tmp_path / "missing.rjt", check=False).returncode == 4
    assert cli("export", d / "shot.rjt", "--format", "nope", "--out", tmp_path / "x", check=False).returncode == 2
    assert cli("render-ud", d / "shot.rjt", "--out", tmp_path / "x.####.exr", "--filter", "nope",
               check=False).returncode == 2
    assert cli("frobnicate", check=False).returncode == 2


@pytest.fixture(scope="module")
def ui(batch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def test_ui_solve_matches_cli(batch, ui):
    d, solver, _ = batch
    if not solver:
        pytest.skip("SOLVER NOT MERGED")
    from rexjaw.api import Session

    ui.session.open(d / "unsolved.rjt")
    panel = ui.extensions["solve_panel"]["panel"]
    panel.start(wait=True)
    cli_s = Session()
    cli_s.open(d / "shot.rjt")
    a, b = ui.session.project.cameras[0], cli_s.project.cameras[0]
    for ch in ("tx", "ty", "tz", "rx", "ry", "rz"):
        assert np.abs(a.curves[ch].values - b.curves[ch].values).max() < 1e-6, ch
    pa = {p.name: p.pos for p in ui.session.project.points()}
    pb = {p.name: p.pos for p in cli_s.project.points()}
    assert max(np.abs(np.subtract(pa[n], pb[n])).max() for n in pb) < 1e-6


def test_ui_render_and_exports_match_cli(batch, ui):
    from rexjaw.core.render.sampling import read_image
    from rexjaw.ui.extensions.pipeline_export import open_dialog as export_dialog
    from rexjaw.ui.extensions.pipeline_render import open_dialog as render_dialog

    d, _, _ = batch
    ui.session.open(d / "shot.rjt")
    rd = render_dialog(ui, "ud")
    rd.output.setText(str(d / "ui" / "ud.####.exr"))
    rd.start(wait=True)
    assert rd.error is None, rd.error
    cli_frames = sorted((d / "cli").glob("ud.*.exr"))
    ui_frames = sorted((d / "ui").glob("ud.*.exr"))
    assert len(cli_frames) == len(ui_frames) == 6
    for a, b in zip(cli_frames, ui_frames):
        assert np.array_equal(read_image(str(a)), read_image(str(b)))
    rd.close()

    # Exports: the UI writes to the same paths the CLI used (paths are part of some files).
    (d / "cli_out").mkdir()
    for f in list((d / "cli").glob("shot*")):
        f.rename(d / "cli_out" / f.name)
    ex = export_dialog(ui)
    for fmt, name in FORMATS:
        ex.set_format(fmt)
        ex.path.setText(str(d / "cli" / name))
        ex.verify.setChecked(fmt in ("maya", "nuke", "blender"))
        assert ex.do_export() is not None, ex.report.text()
        for f in ex.last_result.files:
            ui_bytes = Path(f).read_bytes()
            cli_bytes = (d / "cli_out" / Path(f).name).read_bytes()
            assert ui_bytes == cli_bytes, f
    ex.close()


def test_api_examples_run_from_the_command_line(batch, tmp_path):
    d, _, _ = batch
    ex = ROOT / "docs" / "api" / "examples"
    cli("run", ex / "01_build_shot.py", "--", tmp_path / "built.rjt")
    assert (tmp_path / "built.rjt").is_file()
    r = cli("run", ex / "02_export_all.py", d / "shot.rjt", "--", tmp_path / "exports")
    assert "maya check" in r.stdout and (tmp_path / "exports" / "shot_maya.ma").is_file()
    cli("run", ex / "03_render_ud.py", d / "shot.rjt", "--", tmp_path / "r" / "ud.####.exr")
    assert len(list((tmp_path / "r").glob("ud.*.exr"))) == 6
    r = cli("run", ex / "04_custom_tool.py", d / "shot.rjt")
    assert "point(s) above" in r.stdout


def test_api_docs_are_current():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "gen_api_docs.py"), "--check"], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stdout
