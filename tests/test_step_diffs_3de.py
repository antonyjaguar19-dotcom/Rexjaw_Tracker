"""Regression tests for Step-level workflow differences (items 1-8) in docs/QC_WORKFLOW_DIFFS_FOR_AGY.md."""
from __future__ import annotations

import numpy as np
import pytest

from rexjaw.core import lens as lensmod
from rexjaw.core.commands import SetAttr, SetCurve
from rexjaw.core.config import Hotkeys, Prefs
from rexjaw.core.curves.channels import DYNAMIC, ChannelRef, channel_color, read
from rexjaw.core.export.tracks2d import tracks3de_commands
from rexjaw.core.scene import Curve, Lens, Track2D
from rexjaw.core.solve import SolveOptions, solve
from rexjaw.core.solve import postfilter as PF
from rexjaw.core.solve.synthetic import SynthCamera, SynthGroup, box_points, build


@pytest.fixture()
def cfg_env(monkeypatch, tmp_path):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    from rexjaw.ui import start_dirs

    start_dirs.UNITS["focus"] = Prefs().focus_units
    return tmp_path


def _make_window(session, tmp_path):
    from PySide6.QtWidgets import QApplication

    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    prefs = Prefs()
    prefs.save()
    w = MainWindow(prefs=prefs, hotkeys=Hotkeys())
    w.session.adopt(session.project)
    return w


def test_rolling_shutter_units_in_seconds_ae_and_adjust_window(cfg_env):
    """Item 2: Framewise Time Shift shows and edits seconds (frames / fps) while storing frames."""
    from PySide6.QtWidgets import QDoubleSpinBox, QPushButton

    from rexjaw.ui.extensions.adjust_window import COL_MIN, COL_NAME, AdjustWindow
    from tests.tde_fake import shot

    s = shot(object_group=False, mesh=False)
    cam = s.project.cameras[0]
    cam.fps = 24.0
    cam.rolling_shutter = True
    cam.rs_readout = 0.4514

    w = _make_window(s, cfg_env)
    try:
        w.set_active_camera(cam.id)
        w.attrs.set_selection([cam.id])
        fld = w.attrs.fields["rs_readout"]
        spin = fld.signals[0]
        assert isinstance(spin, QDoubleSpinBox)
        assert spin.value() == pytest.approx(0.4514 / 24.0, abs=1e-5)

        # Edit in seconds (e.g. 0.0188 s -> 0.4512 frames)
        spin.setValue(0.0188)
        spin.editingFinished.emit()
        assert cam.rs_readout == pytest.approx(0.0188 * 24.0, abs=1e-4)

        # Changing fps rescales AE readout
        w.session.run(SetAttr(cam.id, "fps", 48.0))
        assert w.attrs.fields["rs_readout"].signals[0].value() == pytest.approx(cam.rs_readout / 48.0, abs=1e-5)

        # Tick Adjust on rs_adjust and verify AdjustWindow displays (s) and converts back to frames
        w.attrs.fields["rs_adjust"].signals[0].setChecked(True)
        aw = AdjustWindow(w)
        try:
            row = aw.row_of(f"{cam.id}:rs_readout")
            assert "(s)" in aw.table.item(row, COL_NAME).text()
            expected_max_s = 1.0 / 48.0
            # a new parameter starts on 3DE's Fine range: +/- 10 % of its value
            assert aw.table.cellWidget(row, COL_MIN).value() == pytest.approx(cam.rs_readout / 48.0 * 0.9, abs=1e-6)
            aw.set_param(f"{cam.id}:rs_readout", start=0.01, minimum=0.0, maximum=expected_max_s)
            pr = aw.ranges()[0]
            assert pr.maximum == pytest.approx(1.0, abs=1e-4)
        finally:
            aw.close()
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_zoom_calc_workflow_solves_from_zero_curves(cfg_env):
    """Item 3: Calculate Zoom Curve switches Focal Length to Dynamic and solves unsolved zoom shot."""
    rng = np.random.default_rng(7)
    frames = np.arange(1, 31)
    focal = lambda f: 25.0 + 30.0 * (f - 1) / 29.0
    pose = lambda s: (
        np.array([-80.0 + 160.0 * (s - 1) / 29.0, 10.0 * np.sin((s - 1) / 5.0), 40.0 * (s - 1) / 29.0]),
        np.array([0.0, -18.0 + 36.0 * (s - 1) / 29.0, 0.0]),
    )
    s, _truth = build([SynthCamera("cam", frames, pose, focal=focal)],
                      [SynthGroup("camera", box_points(rng, 40))], noise=0.0, seed=7)
    cam = s.project.cameras[0]
    cam.focal_mode = "fixed"
    w = _make_window(s, cfg_env)
    try:
        w.set_active_camera(cam.id)
        # Check AE shows 3DE wording "Dynamic"
        w.attrs.set_selection([cam.id])
        fm_cb = w.attrs.fields["focal_mode"].signals[0]
        assert "Dynamic" in [fm_cb.itemText(i) for i in range(fm_cb.count())]

        pw = w.panel_windows
        assert pw.zoom_calc(smoothness=0.2, wait=True)
        assert cam.focal_mode == "animated"
        assert "focal" in cam.curves and len(cam.curves["focal"]) == len(frames)
        # Recovered zoom curve climbs cleanly like ground truth
        vals = cam.curves["focal"].values
        assert vals[-1] > vals[0] + 15.0

        # Classic Finetuning runs cleanly too and preserves/restores points & smoothness
        panel = pw._solve_panel()
        panel.c_points.setChecked(True)
        panel.smooth.setValue(0.25)
        assert pw.zoom_classic(wait=True)
        assert panel.c_points.isChecked() is True
        assert panel.smooth.value() == pytest.approx(0.25)
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_dynamic_distortion_click_setup_and_focus_distance_cm(cfg_env):
    """Items 4 & 5: Dynamic distortion stops & table UI + Focus Distance displayed in cm."""
    from PySide6.QtWidgets import QPushButton

    from rexjaw.ui.extensions.lens_editor import DynamicTableDialog

    rng = np.random.default_rng(11)
    frames = np.arange(1, 37)
    name = "Distortion - Degree 2"
    truth = [0.06, 0.02]
    pose = lambda s: (
        np.array([-100.0 + 200.0 * (s - 1) / 35.0, 15.0 * np.sin((s - 1) / 6.0), 60.0 * (s - 1) / 35.0]),
        np.array([0.0, 20.0 - 40.0 * (s - 1) / 35.0, 0.0]),
    )
    s, _ = build([SynthCamera("cam", frames, pose, focal=lambda _f: 30.0)],
                 [SynthGroup("camera", box_points(rng, 45))], noise=0.02, seed=11)
    cam = s.project.cameras[0]
    lens = s.project.lenses[0]
    lens.model = "radial_standard_deg4"
    lens.dynamic_mode = "focus"
    cam.focus_mode = "animated"
    cam.curves["focus_m"] = Curve([int(frames[0]), int(frames[-1])], [2.0, 8.0])
    lens.dynamic = {name: {"by": "focus", "focus": [2.0, 8.0], "values": list(truth)}}
    W, H = s.project.extra["plate_size"][cam.id]
    for pt in s.project.points():
        tr = pt.tracks.get(cam.id)
        if tr is None:
            continue
        xy = np.array([lensmod.distort(cam, lens, float(f), np.asarray(p, float)[None], W, H)[0]
                       for f, p in zip(tr.frames, tr.xy)])
        s.set_track(pt.id, cam.id, Track2D(list(tr.frames), xy, np.ones(len(xy), bool)))
    # Reset dynamic state before artist UI setup
    lens.dynamic = {}
    lens.dynamic_mode = "off"

    assert Prefs().focus_units == "cm"
    w = _make_window(s, cfg_env)
    try:
        w.set_active_camera(cam.id)
        # 1) AE Lens tab: Focus distance shows cm, Dynamic mode sets focus
        w.attrs.set_selection([lens.id])
        focus_spin = w.attrs.fields["focus_m"].signals[0]
        assert focus_spin.value() == pytest.approx(lens.focus_m * 100.0, abs=1e-2)
        focus_spin.setValue(350.0)
        focus_spin.editingFinished.emit()
        assert lens.focus_m == pytest.approx(3.5, abs=1e-4)

        dyn_cb = w.attrs.fields["dynamic_mode"].signals[0]
        dyn_cb.setCurrentIndex(dyn_cb.findData("focus"))
        dyn_cb.activated.emit(dyn_cb.currentIndex())
        assert lens.dynamic_mode == "focus"

        # Dynamic Keys button appears on Lens AE & seeds stops from focus_m curve (2.0 m, 8.0 m)
        stop_btn = next(b for b in w.attrs.findChildren(QPushButton) if b.text() == "Create Dynamic Stop")
        stop_btn.click()
        assert name in lens.dynamic
        assert lens.dynamic[name]["by"] == "focus"
        assert lens.dynamic[name]["focus"] == [2.0, 8.0]

        # 2) Camera tab Focus Distance shows "Dynamic", Curve Editor shows Camera > focus_m (cm)
        w.attrs.set_selection([cam.id])
        fm_cb = w.attrs.fields["focus_mode"].signals[0]
        assert fm_cb.itemText(fm_cb.findData("animated")) == "Dynamic"

        ge = w.curves.graph
        cam_focus_ref = ChannelRef(cam.id, "focus_m")
        lens_dyn_ref = ChannelRef(lens.id, DYNAMIC + name)
        ge.tree.rebuild()
        tree_texts = []
        root = ge.tree.tree.topLevelItem(0)
        for ti in range(ge.tree.tree.topLevelItemCount()):
            it = ge.tree.tree.topLevelItem(ti)
            for ci in range(it.childCount()):
                tree_texts.append(it.child(ci).text(0))
        assert any("focus_m (cm)" in t for t in tree_texts)
        ge.view.set_channels([cam_focus_ref])
        assert ge.view._xf[cam_focus_ref][0] == pytest.approx(100.0)
        ge.edit_keys({cam_focus_ref: {int(frames[0]): 2.0}})
        assert read(s.project, lens_dyn_ref) is not None

        # 3) LensEditor + DynamicTableDialog display cm and store metres
        le = w.extensions["lens_editor"]
        le.refresh()
        assert "cm" in le.focus.suffix() and le.focus.value() == pytest.approx(200.0, abs=1.0)
        assert le.focus.isReadOnly()
        dlg = DynamicTableDialog(lens.dynamic[name], name, 30.0, 5.0, 0.0)
        assert "cm" in dlg.table.horizontalHeaderItem(0).text()
        assert float(dlg.table.item(0, 0).text()) == pytest.approx(200.0)
        assert dlg.result_table()["focus"] == [2.0, 8.0]

        # 4) Artist solves dynamic table via SolvePanel
        sp = w.extensions["solve_panel"]["panel"]
        sp.dist.setText(name)
        sp.start(wait=True)
        assert np.allclose(lens.dynamic[name]["values"], truth, atol=0.01)
    finally:
        w.session.undo_stack.set_clean()
        w.close()


def test_import_2d_tracks_gaps_status_colors_names_and_curves(cfg_env, tmp_path):
    """Items 6, 7 & 8: 2D tracks import gaps/keys/colors/names verbatim, plus raw vs filtered curves."""
    from tests.tde_fake import shot

    s = shot(object_group=False, mesh=False)
    cam = s.project.cameras[0]
    cam.frame_offset = 1000
    w = _make_window(s, cfg_env)
    try:
        # Item 6 & 8: Import 2D tracks with explicit track names, color idx 2 (#3399ff), and (-1 -1) gap
        txt = tmp_path / "tracks.txt"
        txt.write_text(
            "2\n"
            "Corner_TopLeft\n"
            "2\n"
            "4\n"
            f"1001 100.0 {cam.height - 200.0}\n"
            "1002 -1 -1\n"
            f"1003 110.0 {cam.height - 205.0}\n"
            f"1004 115.0 {cam.height - 208.0}\n"
            "\n"
            "HeroMarker_07\n"
            "3\n"
            "2\n"
            f"1001 400.0 {cam.height - 300.0}\n"
            f"1002 405.0 {cam.height - 305.0}\n",
            encoding="utf-8",
        )
        n = w.main_menus.import_tracks(str(txt))
        assert n == 2
        g = next(x for x in s.project.groups if x.kind == "camera")
        p1 = next(p for p in g.points if p.name == "Corner_TopLeft")
        p2 = next(p for p in g.points if p.name == "HeroMarker_07")
        assert p1.color == "#3399ff"
        assert p2.color == "#ffcc33"
        tr1 = p1.tracks[cam.id]
        assert tr1.frames.tolist() == [1, 2, 3, 4]
        assert tr1.valid.tolist() == [True, False, True, True]
        assert tr1.keyed.tolist() == [True, False, True, True]
        assert tr1.xy[0].tolist() == pytest.approx([100.0, 200.0])

        # create_new=True keeps unique duplicate without overwriting existing
        cmds2, n2 = tracks3de_commands(s.project, cam, txt, create_new=True)
        assert n2 == 2
        s.batch("import copy", cmds2)
        assert any(p.name.startswith("Corner_TopLeft") and p.id != p1.id for p in g.points)

        # Item 8: a new point is named with the next number, as in 3DE ("151")
        from rexjaw.api import Session
        api_s = Session(s.project)
        auto_pt = api_s.add_point(g.id)
        assert auto_pt.name.isdigit()

        # Item 7: raw:<ch> vs filtered <ch> after Calc
        s.batch("pf", PF.settings_cmds(cam, {"tx": ("smooth", 40.0)}))
        res = solve(s.project, SolveOptions(refine=True))
        s.batch("solve pf", res.commands())
        assert "raw:tx" in cam.curves and "tx" in cam.curves
        assert channel_color("raw:tx") == "#8e9196"
        ge = w.curves.graph
        ge.tree.rebuild()
        assert ge.tree.show_raw and ge.tree.show_filtered
        w.reg["ce.rotpos_raw"].trigger()
        assert not ge.tree.show_raw
        w.reg["ce.rotpos_filtered"].trigger()
        assert not ge.tree.show_filtered
    finally:
        w.session.undo_stack.set_clean()
        w.close()
