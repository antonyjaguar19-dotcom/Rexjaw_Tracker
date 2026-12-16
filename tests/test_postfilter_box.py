"""Postfilter section (Point Group and Camera tabs): 3DE's mode and one
strength on top, then Filter Now / Lock All / Unlock All, channels folded."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.scene import Curve  # noqa: E402
from rexjaw.core.solve import postfilter as PF  # noqa: E402
from tests.tde_fake import shot  # noqa: E402


@pytest.fixture
def win():
    from rexjaw.core.config import Hotkeys, Prefs
    from rexjaw.ui.extensions.solve_weights_ui import PostfilterBox
    from rexjaw.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.resize(1400, 900)
    w.show()
    PostfilterBox.channels_open = False
    w.session.adopt(shot(object_group=True, mesh=False).project, None, dirty=True)
    app.processEvents()
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def box(w, node):
    from rexjaw.ui.extensions.solve_weights_ui import PostfilterBox

    w.attrs.set_selection([node.id])
    return next(x for x in w.attrs.extra_widgets if isinstance(x, PostfilterBox))


def shaky(w, node):
    rng = np.random.default_rng(1)
    f = np.arange(1, 41)
    from rexjaw.core.commands import SetCurve

    w.session.batch("curves", [SetCurve(node.id, ch, Curve(f, np.sin(f / 9) * 10 + rng.normal(0, 0.5, 40)))
                               for ch in PF.channels(node) if ch != "focal"])


def pick(b, mode):
    b.all_type.setCurrentIndex(b.all_type.findData(mode))
    b.all_type.activated.emit(b.all_type.currentIndex())


def test_camera_point_group_filters_the_camera_path(win):
    """3DE has the postfilter on the point group; it used to change nothing here."""
    p = win.session.project
    cam, grp = p.cameras[0], next(g for g in p.groups if g.kind == "camera")
    shaky(win, cam)
    before = {ch: cam.curves[ch].values.copy() for ch in ("tx", "ry")}
    b = box(win, grp)
    assert list(win.attrs.section_heads)[:2] == ["Point Group", "Postfilter"]
    pick(b, "fourier")
    b = box(win, grp)
    assert PF.setting(cam, "tx") == ("fourier", 50.0) and PF.setting(cam, "rz")[0] == "fourier"
    b.all_val.committed.emit(80.0) if b.all_val.setValue(80.0) is None else None
    assert PF.setting(cam, "tx") == ("fourier", 80.0)
    assert np.array_equal(cam.curves["tx"].values, before["tx"])          # stored only, as in 3DE
    box(win, grp).b_refilter.click()
    for ch, v in before.items():
        new = cam.curves[ch].values
        assert np.abs(np.diff(new, 2)).mean() < 0.5 * np.abs(np.diff(v, 2)).mean()
    win.session.undo()
    assert np.array_equal(cam.curves["tx"].values, before["tx"])


def test_lock_all_and_unlock_all(win):
    p = win.session.project
    obj = next(g for g in p.groups if g.kind == "object")
    shaky(win, obj)
    b = box(win, obj)
    pick(b, "smooth")
    depth = win.session.undo_stack.depth
    b = box(win, obj)
    b.b_lock_all.click()
    assert set(PF.channels(obj)) <= obj.locked and win.session.undo_stack.depth == depth + 1
    b = box(win, obj)
    assert not b.b_lock_all.isEnabled() and "every channel is locked" in b.status.text().lower()
    before = obj.curves["tx"].values.copy()
    b.b_refilter.click()                                   # says why it does nothing
    assert "locked" in win.statusBar().currentMessage()
    assert np.array_equal(obj.curves["tx"].values, before)
    b.b_unlock_all.click()
    assert not obj.locked & set(PF.channels(obj))
    b = box(win, obj)
    assert b.b_lock_all.isEnabled() and not b.b_unlock_all.isEnabled()


def test_layout_and_channels_fold(win):
    p = win.session.project
    cam = p.cameras[0]
    b = box(win, cam)
    QApplication.processEvents()
    assert not b.channel_box.isVisibleTo(b)
    row = [b.b_refilter, b.b_lock_all, b.b_unlock_all]
    assert [x.text() for x in row] == ["Filter Now", "Lock All", "Unlock All"]
    assert len({x.geometry().y() for x in row}) == 1 and max(x.width() for x in row) - min(x.width() for x in row) <= 2
    b.b_refilter.click()                                   # nothing calculated, or off: it says so
    assert win.statusBar().currentMessage().startswith("Filter Now:")
    b.head.setChecked(True)
    assert b.channel_box.isVisibleTo(b)
    b = box(win, cam)
    assert b.channel_box.isVisibleTo(b)                    # stays open when the editor rebuilds
    b.rows["tx"][0].setCurrentIndex(b.rows["tx"][0].findData("median"))
    b = box(win, cam)
    assert b.all_type.currentIndex() == -1                 # "Per Channel"
    b.all_val.setValue(30.0)
    b.set_all()
    assert PF.setting(cam, "tx") == ("median", 30.0) and PF.setting(cam, "ty")[0] == "off"


def test_every_attribute_tab_fits_a_narrow_editor(win):
    """The right end of sliders and buttons was cut off in a narrow editor."""
    from PySide6.QtWidgets import QLabel

    p = win.session.project
    ed = win.attrs
    ed.setParent(None)
    ed.resize(368, 800)
    ed.show()
    font = ed.body.fontMetrics().averageCharWidth()
    for n in (p, p.cameras[0], p.groups[0], next(iter(p.points())), p.lenses[0]):
        ed.set_selection([n.id])
        for h in ed.section_heads.values():
            h.setChecked(True)
        for _ in range(3):
            QApplication.processEvents()
        assert 110 <= ed.label_width < 190
        labels = [x for x in ed.body.findChildren(QLabel) if x.isVisible() and x.minimumWidth() == x.maximumWidth()]
        assert labels and {x.width() for x in labels} == {ed.label_width}
        if font <= 7:                    # the offscreen test font may be far wider than the real one
            assert ed.body.minimumSizeHint().width() <= ed.body.parentWidget().width(), n.KIND
