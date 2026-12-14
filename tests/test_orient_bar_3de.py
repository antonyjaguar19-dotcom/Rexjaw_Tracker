"""3D Orientation's Pos / Rot / Scale fields, Locked and the scene transformation record."""
from __future__ import annotations

import numpy as np
import pytest

from rexjaw.core.config import Hotkeys, Prefs
from rexjaw.core.geometry import orient
from tests.phase9_util import solved_shot


@pytest.fixture()
def win(monkeypatch, tmp_path):
    monkeypatch.setenv("REXJAW_CONFIG_DIR", str(tmp_path))
    from PySide6.QtWidgets import QApplication

    from rexjaw.ui.main_window import MainWindow

    QApplication.instance() or QApplication([])
    prefs = Prefs()
    prefs.save()
    w = MainWindow(prefs=prefs, hotkeys=Hotkeys())
    s, _truth, _cam, _pts = solved_shot()
    w.session.adopt(s.project)
    w.reg.actions["env.orientation"].trigger()
    QApplication.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()
    w.deleteLater()


def test_scene_xform_is_recorded_and_undone(win):
    p = win.session.project
    assert np.allclose(orient.scene_xform(p), np.eye(4))
    S = orient.similarity(2.0, None, (1.0, 0.0, 0.0))
    orient.apply_scene_transform(win.session, S)
    assert np.allclose(orient.scene_xform(win.session.project), S)
    win.session.undo()
    assert np.allclose(orient.scene_xform(win.session.project), np.eye(4))


def test_fields_show_and_set_the_scene(win):
    bar = win.orient_bar
    assert not bar.isHidden()
    before = np.array([q.pos for q in win.session.project.groups[0].points])
    assert bar.set_value("pos", 1, 5.0)
    bar.refresh()
    assert float(bar.fields[("pos", 1)].text()) == pytest.approx(5.0)
    after = np.array([q.pos for q in win.session.project.groups[0].points])
    assert np.allclose(after - before, [0.0, 5.0, 0.0])
    assert bar.set_value("scale", 2, 2.0)                   # uniform scene scale
    bar.refresh()
    assert all(float(bar.fields[("scale", i)].text()) == pytest.approx(2.0) for i in range(3))
    assert float(bar.fields[("pos", 1)].text()) == pytest.approx(5.0)


def test_locked_refuses_scene_changes(win):
    bar = win.orient_bar
    bar.locked.setChecked(True)
    assert win.session.project.extra.get("scene_locked")
    before = np.array([q.pos for q in win.session.project.groups[0].points])
    assert not bar.set_value("pos", 0, 3.0)
    orient.apply_scene_transform(win.session, orient.similarity(1.0, None, (1, 1, 1)))
    assert np.allclose(np.array([q.pos for q in win.session.project.groups[0].points]), before)
    bar.locked.setChecked(False)
    assert bar.set_value("pos", 0, 3.0)


def test_bar_only_in_orientation(win):
    from PySide6.QtWidgets import QApplication

    win.reg.actions["env.tracking"].trigger()
    QApplication.processEvents()
    assert win.orient_bar.isHidden()
    assert win.edge_lift == 0
