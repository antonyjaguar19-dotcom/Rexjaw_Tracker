"""Fix round 1, shared core: regression tests for QA defects M10, M12 (mnemonics),
m7, m11, m12 and m13. B1 is covered in tests/qa/test_regressions.py."""
import json

import pytest
from PySide6.QtWidgets import QApplication

from rexjaw.api import Session
from rexjaw.core.config import Hotkeys, Prefs
from rexjaw.core.project_io import load_project
from rexjaw.ui.main_window import MainWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app):
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def test_M10_selecting_a_group_keeps_the_active_camera(win):
    s = win.session
    main = s.add_camera(name="Main")
    witness = s.add_camera(name="Witness")
    grp = s.add_group("camera", camera_id=main.id)
    win.set_active_camera(witness.id)
    win.browser.select([grp.id])
    assert win.camera_id == witness.id
    win.browser.select([main.id])
    assert win.camera_id == main.id


def test_M12_menu_mnemonics_are_reserved_and_reported(win):
    mn = win.menu_mnemonics()
    assert mn.get("alt+x") == "RexJaw" and mn.get("alt+w") == "Windows"
    hk = Hotkeys({"view.fit": "Alt+X"})
    clash = hk.conflicts(["view.fit"], mn)
    assert "alt+x" in clash and "menu:RexJaw" in clash["alt+x"]
    # no action on a mnemonic, no conflict
    assert Hotkeys().conflicts(["view.fit"], mn) == {}


def test_m7_multi_selection_hides_read_only_results(win):
    s = win.session
    g = s.add_group("object")
    a, b = s.add_point(g.id), s.add_point(g.id)
    win.browser.select([a.id, b.id])
    assert "pos" not in win.attrs.fields and "error_px" not in win.attrs.fields
    win.browser.select([a.id])
    assert "pos" in win.attrs.fields


@pytest.mark.parametrize("content", ["[1, 2]", '{"format": "rexjaw-project", "project": null}',
                                     '{"format": "rexjaw-project", "project": {"cameras": "abc"}}'])
def test_m11_malformed_projects_raise_value_error(tmp_path, content):
    p = tmp_path / "bad.rjt"
    p.write_text(content)
    with pytest.raises(ValueError):
        load_project(p)


def test_m12_hotkey_import_of_broken_json_is_reported(win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from rexjaw.ui.dialogs import HotkeyEditor

    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    warned = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(bad), "")))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a)))
    dlg = HotkeyEditor(win.reg, win)
    dlg._import()          # must not raise
    assert warned
    # OK is refused while a shortcut is used twice
    first, second = dlg.ids[0], dlg.ids[1]
    dlg.work.set(first, "Ctrl+Alt+9")
    dlg.work.set(second, "Ctrl+Alt+9")
    dlg.accept()
    assert dlg.result() == 0 and len(warned) == 2


def test_m13_frame_box_is_limited_to_the_range(win):
    win.playback.set_range(1001, 1013)
    box = win.playback_bar.frame_box
    assert (box.minimum(), box.maximum()) == (1001, 1013)
    box.setValue(999999)
    assert box.value() == 1013
