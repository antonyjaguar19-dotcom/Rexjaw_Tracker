"""3DE-style slider (rexjaw.ui.delta_slider) and the Preferences built on it."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rexjaw.core.config import Prefs  # noqa: E402
from rexjaw.ui.delta_slider import DeltaSlider  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_bounded_slider_follows_the_mouse_and_commits_once(app):
    s = DeltaSlider(0, 100, 0)
    s.resize(212, 20)
    s.show()
    moved, done = [], []
    s.moved.connect(moved.append)
    s.committed.connect(done.append)
    QTest.mousePress(s, Qt.LeftButton, Qt.NoModifier, QPoint(106, 10))     # the middle
    QTest.mouseMove(s, QPoint(206, 10))
    QTest.mouseRelease(s, Qt.LeftButton, Qt.NoModifier, QPoint(206, 10))
    assert moved and moved[0] == pytest.approx(50, abs=1)
    assert done == [100.0] and s.value() == 100.0
    s.setValue(500)                       # clamped, and no signal
    assert s.value() == 100.0 and done == [100.0]


def test_open_slider_drags_by_step(app):
    s = DeltaSlider(0.1, None, 3, step=0.01)
    s.resize(200, 20)
    s.show()
    s.setValue(28.0)
    QTest.mousePress(s, Qt.LeftButton, Qt.NoModifier, QPoint(100, 10))
    QTest.mouseMove(s, QPoint(150, 10))
    QTest.mouseRelease(s, Qt.LeftButton, Qt.NoModifier, QPoint(150, 10))
    assert s.value() == pytest.approx(28.5)
    QTest.mousePress(s, Qt.LeftButton, Qt.NoModifier, QPoint(100, 10))
    QTest.mouseMove(s, QPoint(-5000, 10))                 # never below the minimum
    QTest.mouseRelease(s, Qt.LeftButton, Qt.NoModifier, QPoint(-5000, 10))
    assert s.value() == pytest.approx(0.1)


def test_preferences_cache_sliders_store_whole_numbers(app, monkeypatch):
    from rexjaw.ui.dialogs import PreferencesDialog

    monkeypatch.setattr(Prefs, "save", lambda self: None)
    p = Prefs()
    d = PreferencesDialog(p)
    d.buf_size.setValue(37.4)
    d.buf_quality.setValue(88)
    d.apply()
    assert p.buffer_percent == 37 and p.buffer_quality == 88


def test_preferences_apply_live_and_new_settings(app, monkeypatch, tmp_path):
    from rexjaw.ui.dialogs import PreferencesDialog

    monkeypatch.setattr(Prefs, "save", lambda self: None)
    p = Prefs()
    d = PreferencesDialog(p)
    calls = []
    d.changed = lambda: calls.append(1)
    d.backups.setValue(3)                      # no OK: applied at once
    assert p.backups == 3 and calls
    d.tooltips.setChecked(False)
    assert p.tooltips is False
    d.fps.setValue(25.0)
    d.fps.committed.emit(25.0)
    d.fb_w.setValue(23.76)
    d.fb_w.committed.emit(23.76)
    assert p.default_fps == 25.0 and p.filmback() == (23.76, 24.0)


def test_project_backups_rotate(tmp_path):
    from rexjaw.ui.main_window import _keep_backups

    f = tmp_path / "shot.rjt"
    for n in range(4):
        f.write_text(str(n))
        _keep_backups(f, 2)
    assert (tmp_path / "shot.rjt~1").read_text() == "3"
    assert (tmp_path / "shot.rjt~2").read_text() == "2"
    assert not (tmp_path / "shot.rjt~3").exists()
