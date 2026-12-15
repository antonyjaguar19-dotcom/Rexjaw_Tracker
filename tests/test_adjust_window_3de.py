"""3DE Parameter Adjustment Window parity tests (all 12 rows in docs/QC_WORKFLOW_DIFFS_FOR_AGY.md)."""
from __future__ import annotations

import math
import socket
import time

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from rexjaw.core import netcalc  # noqa: E402
from rexjaw.core.adjust import params as P  # noqa: E402
from rexjaw.core.adjust.search import AdjustResult, AdjustSettings, ParamRange, Trial  # noqa: E402
from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.ui.extensions.adjust_window import COL_MAX, COL_METHOD, COL_MIN, COL_ON, COL_RANGE  # noqa: E402
from rexjaw.ui.main_window import MainWindow  # noqa: E402
from test_phase7_shot import DIST, TRUE_FOCAL, make_shot  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _wait_until(cond, timeout_s: float = 120.0) -> None:      # starting the workers can take long on a busy machine
    deadline = time.monotonic() + timeout_s
    while not cond():
        assert time.monotonic() < deadline, "timed out waiting for adjustment state"
        QApplication.processEvents()
        time.sleep(0.02)


def test_ae_two_way_sync_no_silent_default_and_remove_all(app, tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path / "cfg"))
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s0, _ = make_shot(frames=6, points=20)
        win.session.adopt(s0.project, dirty=False)
        p = win.session.project
        cam = p.cameras[0]
        lens = p.lenses[0]
        win.set_active_camera(cam.id)

        aw = win.extensions["adjust_window"]["open"]()
        # Row 11: empty by default; Adjust... refuses silently defaulting focal length
        assert aw.table.rowCount() == 0
        aw.b_start.click()
        assert not aw.running and "Attribute Editor" in aw.status.text()

        # Tick Focal Length + Distortion Adjust checkboxes directly in Attribute Editor
        win.attrs.set_selection([lens.id])
        win.attrs.show_kind("lens")
        focal_chk = next(chk for chk, ks in win.attrs.adjust_checks if ks == [f"{lens.id}:focal_mm"])
        dist_chk = next(chk for chk, ks in win.attrs.adjust_checks if ks == [f"{lens.id}:dist:{DIST}"])
        # 3DE: focal length has a Fixed / Adjust / Passive menu, distortion a checkbox
        focal_chk.setCurrentIndex(1)
        focal_chk.activated.emit(1)
        dist_chk.click()
        assert aw.table.rowCount() == 2
        assert {d.key for d in aw.defs} == {f"{lens.id}:focal_mm", f"{lens.id}:dist:{DIST}"}

        # Tick Rolling Shutter Adjust in Camera tab too
        win.attrs.set_selection([cam.id])
        rs_fld = win.attrs.fields["rs_adjust"].signals[0]
        rs_fld.click()
        assert f"{cam.id}:rs_readout" in {d.key for d in aw.defs}

        # Row 5: Remove All clears list AND unchecks AE toggles two-way (undoable)
        QTest.mouseClick(aw.b_remove_all, Qt.LeftButton)
        assert aw.table.rowCount() == 0
        assert P.adjusted_keys(p) == set()
        win.attrs.set_selection([lens.id])
        focal_chk2 = next(chk for chk, ks in win.attrs.adjust_checks if ks == [f"{lens.id}:focal_mm"])
        assert focal_chk2.currentText() == "Fixed"

        win.session.undo()
        assert aw.table.rowCount() == 3
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_buttons_methods_ranges_plus_minus_all_and_layout(app, tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path / "cfg"))
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        s0, _ = make_shot(frames=6, points=20)
        win.session.adopt(s0.project, dirty=False)
        p = win.session.project
        lens = p.lenses[0]
        lens.focal_mm = 35.0
        aw = win.extensions["adjust_window"]["open"]()
        aw.show()
        QApplication.processEvents()

        fk, dk = f"{lens.id}:focal_mm", f"{lens.id}:dist:{DIST}"
        aw.set_param(fk, True, 35.0, 25.0, 45.0, 5)
        aw.set_param(dk, True, 0.0, -0.1, 0.1, 5)
        aw.set_param(dk, False)

        # Row 6: Brute Force All / Adaptive All only set Method on enabled rows, do NOT run
        assert not aw.running
        QTest.mouseClick(aw.b_adjust, Qt.LeftButton)
        assert not aw.running
        assert aw.table.cellWidget(aw.row_of(fk), COL_METHOD).currentData() == "adaptive"
        assert aw.table.cellWidget(aw.row_of(dk), COL_METHOD).currentData() == "brute"
        QTest.mouseClick(aw.b_brute, Qt.LeftButton)
        assert not aw.running
        assert aw.table.cellWidget(aw.row_of(fk), COL_METHOD).currentData() == "brute"

        # Row 4: + All / - All scale enabled range around start by +-10% (leave unchecked dk untouched)
        QTest.mouseClick(aw.b_every, Qt.LeftButton)
        assert aw.table.cellWidget(aw.row_of(fk), COL_MIN).value() == pytest.approx(24.0)
        assert aw.table.cellWidget(aw.row_of(fk), COL_MAX).value() == pytest.approx(46.0)
        assert aw.table.cellWidget(aw.row_of(dk), COL_MIN).value() == pytest.approx(-0.1)
        QTest.mouseClick(aw.b_none, Qt.LeftButton)
        assert aw.table.cellWidget(aw.row_of(fk), COL_MIN).value() == pytest.approx(25.1)
        assert aw.table.cellWidget(aw.row_of(fk), COL_MAX).value() == pytest.approx(44.9)

        # Row 7: Per-row Range menu updates fields
        rc = aw.table.cellWidget(aw.row_of(fk), COL_RANGE)
        assert [rc.itemText(i) for i in range(rc.count())] == ["Wide", "Fine", "Custom"]
        rc.setCurrentIndex(rc.findData("fine"))          # 3DE Fine: +/- 10 % of the value, read-only
        rc.activated.emit(rc.currentIndex())
        r = aw.row_of(fk)
        assert aw.table.cellWidget(r, COL_MIN).value() == pytest.approx(31.5)
        assert aw.table.cellWidget(r, COL_MAX).value() == pytest.approx(38.5)
        assert aw.table.cellWidget(r, COL_MIN).isReadOnly()
        rc.setCurrentIndex(rc.findData("wide"))          # Wide: broad range, Brute Force only
        rc.activated.emit(rc.currentIndex())
        assert aw.table.cellWidget(r, COL_METHOD).currentData() == "brute"
        assert not aw.table.cellWidget(r, COL_METHOD).isEnabled()
        rc.setCurrentIndex(rc.findData("custom"))        # Custom: editable
        rc.activated.emit(rc.currentIndex())
        assert not aw.table.cellWidget(r, COL_MIN).isReadOnly()
        assert aw.table.cellWidget(r, COL_METHOD).isEnabled()

        # Row 12: RexJaw-only controls sit at the bottom below the main 3DE controls
        assert aw.advanced.y() >= aw.b_start.y()
    finally:
        win.session.undo_stack.set_clean()
        win.close()


def test_prompt_stop_toggle_modal_disable_3d_browser_and_network_stats(app, tmp_path, monkeypatch):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path / "cfg"))
    win = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    try:
        win.show()
        s0, _ = make_shot(frames=10, points=30)
        win.session.adopt(s0.project, dirty=False)
        p = win.session.project
        lens = p.lenses[0]
        fk = f"{lens.id}:focal_mm"
        aw = win.extensions["adjust_window"]["open"]()
        aw.resize(900, 740)
        aw.show()
        QApplication.processEvents()

        # Row 1 + 2 + 3: Adjust... -> Stop, other windows disabled, finish asks Yes/No
        aw.set_param(fk, True, 30.0, 28.0, 42.0, 5, method="brute")
        aw.polish.setChecked(False)
        prompts: list[int] = []
        monkeypatch.setattr(aw, "ask_transfer", lambda dev: (prompts.append(1), False)[1])

        QTest.mouseClick(aw.b_start, Qt.LeftButton)
        assert aw.running
        assert aw.b_start.text() == "Stop" and aw.b_start.isEnabled()
        assert not win.isEnabled()           # Row 3: main window disabled while running
        _wait_until(lambda: not aw.running)

        assert win.isEnabled()               # Row 3: re-enabled after finish
        assert aw.b_start.text() == "Adjust..."
        assert len(prompts) == 1
        assert lens.focal_mm == pytest.approx(s0.project.lenses[0].focal_mm)  # declined -> unchanged
        assert aw.b_apply_best.isEnabled()   # Row 1: Use Result kept enabled for later

        before_focal = lens.focal_mm
        # Answering Yes applies best trial automatically
        monkeypatch.setattr(aw, "ask_transfer", lambda dev: True)
        QTest.mouseClick(aw.b_start, Qt.LeftButton)
        _wait_until(lambda: not aw.running)
        assert lens.focal_mm == pytest.approx(aw.result.best.values[fk])
        assert lens.focal_mm != pytest.approx(before_focal)

        blob = aw.result.trials[0].commands_blob
        # Pressing Adjust... while running stops the run
        aw.set_param(fk, True, 30.0, 20.0, 60.0, 500, method="brute")
        QTest.mouseClick(aw.b_start, Qt.LeftButton)
        assert aw.running and aw.b_start.text() == "Stop"
        QTest.mouseClick(aw.b_start, Qt.LeftButton)
        _wait_until(lambda: not aw.running)
        assert aw.result is not None and aw.result.cancelled

        # Row 8 & 9: 3D sample browser (Show All, Auto, Dev. Max, Alt+LMB apply)
        dk = f"{lens.id}:dist:{DIST}"
        aw.set_param(dk, True, 0.0, -0.05, 0.05, 3, method="brute")
        t_good = Trial(0, {fk: 36.0, dk: 0.01}, "grid", 1.2, True, commands_blob=blob)
        t_pick = Trial(1, {fk: 33.5, dk: 0.02}, "grid", 3.5, True, commands_blob=blob)
        t_high = Trial(2, {fk: 50.0, dk: 0.04}, "grid", 15.0, True, commands_blob=blob)
        st = AdjustSettings([ParamRange(fk, 35.0, 25.0, 55.0, 3), ParamRange(dk, 0.0, -0.05, 0.05, 3)])
        fake_res = AdjustResult(st, [t_good, t_pick, t_high])
        aw.result = fake_res
        aw._depth = win.session.undo_stack.depth
        aw._show(fake_res)
        aw.repaint()
        QApplication.processEvents()

        # Default Show All is False -> >10 px sample filtered out
        vis_default, _, _ = aw.browser3d.visible_trials()
        assert t_high not in vis_default and len(vis_default) == 2

        # Show All checked -> includes 15 px sample
        aw.chk_show_all.setChecked(True)
        vis_all, _, _ = aw.browser3d.visible_trials()
        assert t_high in vis_all and len(vis_all) == 3

        # Auto unchecked + Dev. Max slider caps visible max
        aw.chk_auto_dev.setChecked(False)
        aw.dev_max_slider.setValue(400)     # 4.00 px
        vis_cap, _, emax = aw.browser3d.visible_trials()
        assert emax == pytest.approx(4.0) and t_high not in vis_cap and t_pick in vis_cap

        # Alt + Left click on t_pick dot copies its parameters into the project
        pt = aw.browser3d.point_for_trial(t_pick)
        assert pt is not None
        QTest.mouseClick(aw.browser3d, Qt.LeftButton, Qt.AltModifier, pt.toPoint())
        assert lens.focal_mm == pytest.approx(33.5)
        assert lens.distortion[DIST] == pytest.approx(0.02)

        # Row 10: Network Calc toggle + A / B [C hosts] stats against a local CalcNode
        old_client = dict(netcalc.CLIENT)
        node = netcalc.CalcNode(port=0, host="127.0.0.1")
        try:
            netcalc.CLIENT.update(enabled=True, mode="send", host="127.0.0.1", port=node.port)
            aw.chk_network.setChecked(True)
            _wait_until(lambda: aw._refresh_net_stats() or aw.net_stats.text().endswith("[1 hosts]"))
            assert " / " in aw.net_stats.text()
            with socket.socket() as closed:       # taken, and nobody listens (the next port may be another program's)
                closed.bind(("127.0.0.1", 0))
                netcalc.CLIENT.update(enabled=True, mode="send", host="127.0.0.1", port=closed.getsockname()[1])
                aw._refresh_net_stats()
                assert aw.net_stats.text() == "0 / 0 [0 hosts]"
        finally:
            netcalc.CLIENT.update(old_client)
            node.stop()
    finally:
        win.session.undo_stack.set_clean()
        win.close()
