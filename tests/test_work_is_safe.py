"""An artist's work survives: unsaved changes are asked about, autosave never
falls behind, backups can be opened, damaged files are reported and a save that
fails leaves the old project usable."""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from rexjaw.api import Session  # noqa: E402
from rexjaw.core import project_io  # noqa: E402
from rexjaw.core.autosave import AutosaveSession  # noqa: E402
from rexjaw.core.config import Hotkeys, Prefs, config_dir  # noqa: E402
from rexjaw.core.project_io import load_project, save_project, sidecar_path  # noqa: E402
from rexjaw.core.scene import Track2D  # noqa: E402


@pytest.fixture(scope="module")
def app():
    from rexjaw.ui.viewport import set_default_gl_format

    if QApplication.instance() is None:
        set_default_gl_format()
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, monkeypatch):
    from rexjaw.ui.main_window import MainWindow

    monkeypatch.setattr(Prefs, "save", lambda self: None)
    w = MainWindow(Prefs(decode_processes=-1, undo_limit=10), Hotkeys())
    w.show()
    yield w
    w.session.undo_stack.set_clean()
    w.close()


def _shot(tracks: int = 1) -> Session:
    """A camera with `tracks` tracked points (so the project has a .npz)."""
    s = Session()
    cam = s.add_camera("Hero")
    group = s.add_group("camera", camera_id=cam.id)
    for i in range(tracks):
        p = s.add_point(group.id)
        p.tracks[cam.id] = Track2D(np.arange(1, 40), np.full((39, 2), float(i)), np.ones(39, bool), None)
    return s


def _count(path) -> int:
    return len(load_project(path).groups[0].points)


# --------------------------------------------------------------- unsaved work

@pytest.mark.parametrize("do", ["file_new", "file_open"])
def test_a_second_window_asks_before_it_replaces_the_project(win, do, tmp_path, monkeypatch):
    """Both windows show one project: New or Open in the second one dropped
    unsaved work without a question."""
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[1]) or QMessageBox.Cancel)
    other = _shot().save(tmp_path / "other.rjt")
    w2 = win.open_new_window()
    win.session.add_camera("not saved")
    w2.file_new() if do == "file_new" else w2.file_open(str(other))
    assert asked == ["Unsaved changes"]
    assert [c.name for c in win.session.project.cameras] == ["not saved"]
    w2.close()                                  # the first window still has the project: no question
    assert asked == ["Unsaved changes"]


# ------------------------------------------------------------------- autosave

def test_autosave_goes_on_after_the_undo_limit(win):
    """It compared the number of undo steps, which stops growing at the limit."""
    s = win.session
    for total in (12, 17):
        while len(s.project.cameras) < total:
            s.add_camera()
        win._autosave_tick()
        assert len(load_project(win.autosave.file).cameras) == total


def test_autosave_sees_an_undo_and_another_edit(win):
    s = win.session
    s.add_camera("first")
    win._autosave_tick()
    s.undo()
    s.add_camera("second")
    win._autosave_tick()
    assert [c.name for c in load_project(win.autosave.file).cameras] == ["second"]


def test_a_failing_autosave_is_shown(win, monkeypatch):
    def full(*_a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(win.autosave, "write", full)
    win.session.add_camera()
    win._autosave_tick()
    assert "No space left" in win.statusBar().currentMessage()
    assert win._autosaved_revision != win.session.revision          # tried again at the next tick


# ------------------------------------------------------------------- recovery

def _crashed(name: str, original: str, age: float = 0.0) -> AutosaveSession:
    """The autosave of a session that is gone."""
    s = Session()
    s.add_camera(name)
    auto = AutosaveSession()
    auto.write(s.project, original)
    auto.lock.write_text(json.dumps({"pid": 999_999, "original": original}))
    then = time.time() - age
    os.utime(auto.lock, (then, then))
    return auto


@pytest.fixture
def no_crashes():
    for rec in AutosaveSession.find_recoverable():
        rec.discard()


def test_recovered_work_is_kept_until_it_has_a_new_copy(win, no_crashes, monkeypatch):
    from rexjaw import app as app_module

    _crashed("older", "old.rjt", age=60)
    newer = _crashed("newer", "new.rjt")
    monkeypatch.setattr(app_module, "_ask_recovery", lambda _w, _r: "recover")
    monkeypatch.setattr(win, "autosave_now", lambda: False)         # this session cannot write its copy
    assert app_module.offer_recovery(win)
    assert [c.name for c in win.session.project.cameras] == ["newer"] and win.session.dirty
    assert newer.file.exists()                                      # so the old one stays
    monkeypatch.undo()
    monkeypatch.setattr(app_module, "_ask_recovery", lambda _w, _r: "recover")
    assert app_module.offer_recovery(win)
    assert not newer.file.exists() and win.autosave.file.exists()
    assert len(AutosaveSession.find_recoverable()) == 1             # "older" is offered next time


def test_recovery_answers(win, no_crashes, monkeypatch):
    from rexjaw import app as app_module

    auto = _crashed("a", "a.rjt")
    monkeypatch.setattr(app_module, "_ask_recovery", lambda _w, _r: "later")
    assert not app_module.offer_recovery(win) and auto.file.exists()
    monkeypatch.setattr(app_module, "_ask_recovery", lambda _w, _r: "delete")
    assert not app_module.offer_recovery(win) and not auto.file.exists()


def test_closing_the_recovery_question_deletes_nothing(win, no_crashes, app):
    from PySide6.QtCore import QTimer

    from rexjaw import app as app_module

    _crashed("a", "a.rjt")
    rec = AutosaveSession.find_recoverable()[0]
    QTimer.singleShot(50, lambda: app.activeModalWidget().reject())
    assert app_module._ask_recovery(win, rec) == "later"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows gives process numbers out again")
def test_a_reused_process_number_does_not_hide_a_crash(no_crashes):
    other = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        auto = _crashed("a", "a.rjt")
        auto.lock.write_text(json.dumps({"pid": other.pid, "original": "a.rjt"}))
        assert AutosaveSession.find_recoverable() == []             # written while that process runs: alive
        os.utime(auto.lock, (time.time() - 3600,) * 2)              # written before it started: another one
        assert [r.original for r in AutosaveSession.find_recoverable()] == ["a.rjt"]
    finally:
        other.communicate(b"\n")


# -------------------------------------------------------------------- backups

def test_backups_hold_the_tracks(win, tmp_path):
    """Only the .rjt was copied; without its .npz a backup cannot be opened."""
    from rexjaw.ui.main_window import _keep_backups

    f = tmp_path / "shot.rjt"
    for n in (1, 2, 3, 4):
        _keep_backups(f, 2)
        save_project(_shot(n).project, f)
    assert [_count(p) for p in (f, tmp_path / "shot.rjt~1", tmp_path / "shot.rjt~2")] == [4, 3, 2]
    assert not list(tmp_path.glob("shot.rjt~3*"))

    win.file_open(str(tmp_path / "shot.rjt~1"))
    assert len(win.session.project.groups[0].points) == 3
    assert win.session.path is None and win.session.dirty           # Save asks for a name
    assert str(tmp_path / "shot.rjt~1") not in (win.prefs.recent_files or [])


def test_saves_that_fail_do_not_push_older_backups_out(win, tmp_path, monkeypatch):
    f = tmp_path / "shot.rjt"
    win.prefs.backups = 2
    for n in (1, 2, 3):
        win.session.adopt(_shot(n).project)
        assert win._save_to(f)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)
    with monkeypatch.context() as m:
        m.setattr(win.session, "save", lambda _p: (_ for _ in ()).throw(OSError(28, "disk full")))
        for _ in range(4):
            assert not win._save_to(f)
    assert [_count(p) for p in (f, tmp_path / "shot.rjt~1", tmp_path / "shot.rjt~2")] == [3, 3, 2]


def test_a_locked_backup_does_not_stop_a_save(win, tmp_path, monkeypatch):
    from pathlib import Path

    f = tmp_path / "shot.rjt"
    win.prefs.backups = 2
    win.session.add_camera("one")
    assert win._save_to(f)
    (tmp_path / "shot.rjt~1").write_text("held")

    def held(self, target):
        raise PermissionError(13, "in use", str(self))

    monkeypatch.setattr(Path, "replace", held)
    win.session.add_camera("two")
    assert win._save_to(f)
    assert len(load_project(f).cameras) == 2


# ------------------------------------------------------------ saving, loading

@pytest.mark.parametrize("refuse", ["shot.rjt", "shot.rjt.npz"])
def test_a_save_that_fails_leaves_the_old_project(tmp_path, monkeypatch, refuse):
    f = _shot(2).save(tmp_path / "shot.rjt")
    real = os.replace

    def replace(src, dst):
        if os.path.basename(dst) == refuse and str(src).endswith(".tmp"):
            raise PermissionError(13, "in use", str(dst))
        real(src, dst)

    monkeypatch.setattr(project_io.os, "replace", replace)
    monkeypatch.setattr(project_io.time, "monotonic", iter(range(0, 1000, 10)).__next__)     # do not wait
    with pytest.raises(PermissionError):
        save_project(_shot(5).project, f)
    monkeypatch.undo()
    assert _count(f) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shot.rjt", "shot.rjt.npz"]


def test_a_save_waits_for_a_file_held_a_moment(tmp_path, monkeypatch):
    f = _shot(1).save(tmp_path / "shot.rjt")
    real, left = os.replace, [3]

    def replace(src, dst):
        if left[0]:
            left[0] -= 1
            raise PermissionError(13, "in use", str(dst))
        real(src, dst)

    monkeypatch.setattr(project_io.os, "replace", replace)
    save_project(_shot(6).project, f)
    assert _count(f) == 6


def test_a_save_cut_short_between_its_two_files(tmp_path):
    """The old sidecar waits as .npz.old until the new project file is in place."""
    f = _shot(2).save(tmp_path / "shot.rjt")
    side = sidecar_path(f)
    side.rename(side.with_name(side.name + ".old"))
    assert _count(f) == 2                                           # stopped before the new one was moved in
    side.write_bytes(b"cut")
    assert _count(f) == 2


def test_an_unexpected_save_error_is_told(win, tmp_path, monkeypatch):
    told = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: told.append(a[2]))
    monkeypatch.setattr(win.session, "save", lambda _p: (_ for _ in ()).throw(TypeError("not serializable")))
    assert not win._save_to(tmp_path / "x.rjt")
    assert "NOT saved" in told[0]


@pytest.mark.parametrize("npz", [b"", b"hello", "half", "flipped"])
def test_damaged_tracks_are_reported(win, tmp_path, monkeypatch, npz):
    f = _shot(3).save(tmp_path / "shot.rjt")
    good = sidecar_path(f).read_bytes()
    bad = {"half": good[: len(good) // 2], "flipped": good[:300] + bytes(b ^ 255 for b in good[300:420]) + good[420:]}
    sidecar_path(f).write_bytes(bad.get(npz, npz))
    told = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: told.append(a[2]))
    win.file_open(str(f))
    assert len(told) == 1 and "shot.rjt.npz is damaged" in told[0]


# ------------------------------------------------------------------- settings

def test_damaged_settings_do_not_stop_the_start(app, no_crashes):
    from rexjaw.ui.main_window import MainWindow

    d = config_dir()
    names = ("prefs.json", "hotkeys.json", "layouts.json")
    keep = {n: (d / n).read_bytes() for n in names if (d / n).exists()}
    try:
        (d / "prefs.json").write_text(json.dumps({
            "ui_look_version": 3, "units": 5, "autosave_minutes": "soon", "undo_limit": None, "wheel_zoom": 1e999,
            "transparency": 100, "default_filmback": ["a", 2], "recent_files": [1, "a.rjt"], "net_ranges": "x",
            "tooltips": "no", "default_fps": 25, "decode_processes": -1, "auto_cpus": False}))
        (d / "hotkeys.json").write_text("[1, 2]")
        (d / "layouts.json").write_text(json.dumps({"layouts": {"__last__": "not base64 at all!"}}))
        p = Prefs.load()
        fresh = Prefs()
        assert (p.units, p.autosave_minutes, p.undo_limit, p.wheel_zoom, p.tooltips) == \
               (fresh.units, fresh.autosave_minutes, fresh.undo_limit, fresh.wheel_zoom, fresh.tooltips)
        assert p.default_fps == 25.0 and isinstance(p.default_fps, float)        # the good ones stay
        assert p.transparency == 80 and p.default_filmback is None and p.recent_files == ["a.rjt"]
        w = MainWindow(p, Hotkeys.load())
        w.close()
        assert (d / "hotkeys.json.bad").read_text() == "[1, 2]"
    finally:
        for n in names:
            (d / n).unlink(missing_ok=True)
            (d / f"{n}.bad").unlink(missing_ok=True)
            if n in keep:
                (d / n).write_bytes(keep[n])


def test_a_disk_that_refuses_the_settings_is_no_error(monkeypatch, caplog):
    import rexjaw.core.config as C

    def refuse(*_a):
        raise PermissionError(13, "denied")

    monkeypatch.setattr(C, "_write_json", refuse)
    Prefs().save()
    Hotkeys().save()
    assert caplog.text.count("Could not save") == 2


# --------------------------------------------------------------------- closing

def test_one_failing_step_does_not_stop_the_close(app, monkeypatch):
    from rexjaw.ui.main_window import MainWindow

    w = MainWindow(Prefs(decode_processes=-1), Hotkeys())
    w.show()
    monkeypatch.setattr(w.layouts, "save_current", lambda _n: (_ for _ in ()).throw(OSError("disk full")))
    stopped = []
    real = w.plates.shutdown
    monkeypatch.setattr(w.plates, "shutdown", lambda: (stopped.append(1), real()))
    w.close()
    assert stopped and w.isHidden() and not w.autosave.lock.exists()


def test_preferences_reach_every_window(win):
    w2 = win.open_new_window()
    try:
        win.prefs.autosave_enabled = False
        w2._apply_prefs_everywhere()                  # changed in the second window
        assert not win.autosave_timer.isActive()      # the first one does the autosaving
        win.prefs.autosave_enabled = True
        w2._apply_prefs_everywhere()
        assert win.autosave_timer.isActive()
    finally:
        w2.close()
