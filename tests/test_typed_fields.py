"""A field changes the project only when something was typed in it, and only the
object it was shown for. And what was typed counts, whatever the artist does next.

Leaving a field "finishes" it for Qt. Each of these used to happen by looking at
a value: a solved focal length lost its decimals, one camera got the frame rate
or the footage of another, typed notes were not in the saved file."""
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QTextEdit,
    QWidget,
)

from rexjaw.core.config import Hotkeys, Prefs  # noqa: E402
from rexjaw.core.project_io import load_project  # noqa: E402

LONG = 1.234567891e-5            # more decimals than any field shows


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
    w = MainWindow(Prefs(decode_processes=-1, auto_cpus=False), Hotkeys())
    w.resize(1500, 900)
    w.show()
    w.activateWindow()
    assert QTest.qWaitForWindowActive(w, 5000)
    yield w
    w.viewport.setFocus()                    # leaves the field a test typed in last
    w.session.undo_stack.set_clean()
    w.close()


@pytest.fixture
def shot(win, app):
    """Two cameras with lenses, a group and three points, every number with many decimals."""
    s = win.session
    cams = [s.add_camera("CamA"), s.add_camera("CamB")]
    win.set_active_camera(cams[0].id)
    lenses = []
    for cam in cams:
        lens = s.project.try_find(cam.lens_id) or s.add_lens(f"Lens{cam.name}")
        s.set_attr(cam.id, "lens_id", lens.id)
        lenses.append(lens)
    group = s.add_group("camera", camera_id=cams[0].id)
    points = [s.add_point(group.id) for _ in range(3)]
    edits = []
    for node in list(s.project.iter_nodes()):
        for a in node.ATTRS:
            if a.kind in ("float", "vec2", "vec3") and not a.readonly and not a.hidden:
                v = getattr(node, a.name)
                new = float(v) + LONG if a.kind == "float" else tuple(float(x) + LONG for x in v)
                if a.maximum is None or max(new if isinstance(new, tuple) else (new,)) <= a.maximum:
                    edits.append((node.id, a.name, new))
    s.set_attrs(edits, "Many decimals")
    app.processEvents()
    return cams, lenses, group, points


def _boxes(under):
    kinds = (QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit)
    return [b for k in kinds for b in under.findChildren(k)
            if b.isVisible() and b.isEnabled() and b.focusPolicy() != Qt.NoFocus
            and not (isinstance(b, QLineEdit) and isinstance(b.parentWidget(), (QAbstractSpinBox, QComboBox)))]


def _visit(win, under):
    """Give each box the focus and take it away again; the ones that changed the project."""
    app, bad, n = QApplication.instance(), [], 0
    for b in _boxes(under):
        rev = win.session.revision
        b.setFocus()
        app.processEvents()
        n += b.hasFocus()
        win.viewport.setFocus()
        app.processEvents()
        if win.session.revision != rev:
            bad.append((type(b).__name__, win.session.undo_stack.undo_label))
    return n, bad


def _type(box, text):
    box.setFocus()
    QApplication.processEvents()
    assert box.hasFocus()
    box.selectAll()
    QTest.keyClicks(box, text)


def _field(win, node, attr):
    win.attrs.set_selection([n.id for n in node] if isinstance(node, list) else [node.id])
    QApplication.processEvents()
    return win.attrs.fields[attr]


# ------------------------------------------------------------- nothing typed


def test_leaving_a_field_of_the_attribute_editor_changes_nothing(win, shot):
    cams, lenses, group, points = shot
    visited = 0
    for nodes in ([lenses[0]], [cams[0]], [group], [points[0]], [win.session.project], cams, points):
        win.attrs.set_selection([n.id for n in nodes])
        QApplication.processEvents()
        n, bad = _visit(win, win.attrs)
        assert not bad, (nodes[0].KIND, len(nodes), bad)
        visited += n
    assert visited > 40


def test_leaving_a_field_of_any_workspace_changes_nothing(win, shot):
    visited = 0
    for env in [k for k in win.reg.actions if k.startswith("env.") and k not in ("env.configure", "env.basic")]:
        win.reg[env].trigger()
        QApplication.processEvents()
        n, bad = _visit(win, win)
        assert not bad, (env, bad)
        visited += n
    assert visited > 40


def test_the_scene_position_keeps_its_decimals(win, shot):
    win.reg["env.orientation"].trigger()
    QApplication.processEvents()
    bar = next(w for w in win.findChildren(QWidget, "orientBar") if w.isVisible())
    bar.set_value("pos", 0, 1.23456789)
    bar.set_value("rot", 1, 12.3456789)
    QApplication.processEvents()
    assert bar.fields[("pos", 0)].text() == "1.2346"
    n, bad = _visit(win, bar)
    assert n == 9 and not bad, (n, bad)
    assert bar.values()["pos"][0] == pytest.approx(1.23456789, abs=1e-12)
    _type(bar.fields[("pos", 0)], "2")
    win.viewport.setFocus()
    assert bar.values()["pos"][0] == pytest.approx(2.0)


def test_the_roll_keeps_its_decimals(win, shot):
    win.reg["env.lineup"].trigger()
    QApplication.processEvents()
    bar = win.lineup_bar
    bar.set_value("roll", 1.23456)
    QApplication.processEvents()
    assert bar.roll_edit.isVisible() and bar.roll_edit.text() == "1.23"
    n, bad = _visit(win, bar)
    assert n and not bad, bad
    assert bar.read("roll") == pytest.approx(1.23456, abs=1e-9)
    _type(bar.roll_edit, "2.5")
    win.viewport.setFocus()
    assert bar.read("roll") == pytest.approx(2.5)


def test_the_wheel_scrolls_the_panel_and_turns_no_value(win, shot):
    def turn(b, degrees):
        ev = QWheelEvent(QPointF(b.rect().center()), QPointF(b.mapToGlobal(b.rect().center())), QPoint(0, 0),
                         QPoint(0, degrees), Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
        QApplication.sendEvent(b, ev)

    def now(b):
        return b.currentIndex() if isinstance(b, QComboBox) else b.value()

    cams, lenses, group, points = shot
    win.reg["env.solving"].trigger()
    survey = win.extension_docks["dock.solve_survey"][0]
    survey.show()
    survey.raise_()
    panels = [win.image_controls, survey]
    tried = 0
    for node in (cams[0], lenses[0], group, points[0], win.session.project):
        win.attrs.set_selection([node.id])
        QApplication.processEvents()
        for panel in [win.attrs, *panels]:
            for b in panel.findChildren(QAbstractSpinBox) + panel.findChildren(QComboBox):
                if b.isEnabled() and not b.hasFocus():
                    before, rev = now(b), win.session.revision
                    for degrees in (120, -120):
                        turn(b, degrees)
                        assert now(b) == before and win.session.revision == rev, (node.KIND, b.parent())
                    tried += 1
        panels = []
    assert tried > 60
    spin = _field(win, lenses[0], "focal_mm").boxes[0].box         # clicked into: the wheel steps it as ever
    spin.setFocus()
    QApplication.processEvents()
    before = spin.value()
    turn(spin, 120)
    assert spin.value() > before


# ------------------------------------------------------------- the right object


def test_typed_text_goes_to_the_object_it_was_typed_for(win, shot):
    """A point picked in the view or a hotkey moves the selection and takes no focus."""
    cams, lenses, _group, points = shot
    _type(_field(win, cams[0], "name").boxes[0].box, "Hero")
    win.attrs.set_selection([cams[1].id])
    assert [c.name for c in cams] == ["Hero", "CamB"]
    _type(_field(win, lenses[0], "focal_mm").boxes[0].box, "40")
    win.attrs.set_selection([points[0].id])                         # another kind of object
    assert lenses[0].focal_mm == 40 and lenses[1].focal_mm == pytest.approx(35 + LONG)
    box = _field(win, cams[0], "name").boxes[0].box                 # visited only
    box.setFocus()
    win.attrs.set_selection([cams[1].id])
    QApplication.processEvents()
    assert [c.name for c in cams] == ["Hero", "CamB"]


def test_typing_the_number_on_show_sets_exactly_that(win, shot):
    """35.0004 shows as 35.000: typing 35 over it means 35, not "nothing changed"."""
    lens = shot[1][0]
    win.session.set_attr(lens.id, "focal_mm", 35.0004)
    box = _field(win, lens, "focal_mm").boxes[0].box
    _type(box, "35")
    QTest.keyClick(box, Qt.Key_Return)
    assert lens.focal_mm == 35.0
    win.session.set_attr(lens.id, "focal_mm", 35.0004)
    box = _field(win, lens, "focal_mm").boxes[0].box
    _type(box, "41")
    box.selectAll()
    QTest.keyClick(box, Qt.Key_Delete)           # no number: the box puts the old one back
    win.viewport.setFocus()
    QApplication.processEvents()
    assert lens.focal_mm == 35.0004


def test_one_typed_number_of_several_points_leaves_the_others(win, shot):
    points = shot[3]
    for k, p in enumerate(points):
        win.session.set_attr(p.id, "survey_pos", (float(k), 10.123456789 + k, 20.0 + k))
    _type(_field(win, points, "survey_pos").boxes[0].box, "5")
    win.viewport.setFocus()
    QApplication.processEvents()
    assert [p.survey_pos for p in points] == [(5.0, 10.123456789 + k, 20.0 + k) for k in range(3)]


def test_one_number_of_a_3d_model_leaves_the_other_two(win, app):
    from rexjaw.ui.view3d.context import get_context

    mesh = win.session.add_mesh("primitive:cube", translate=(1.123456789, 2.123456789, 3.123456789))
    get_context(win).select_meshes([mesh.id])
    app.processEvents()
    panel = next(d[0].panel for d in win.extension_docks.values() if type(d[0].panel).__name__ == "GeometryPanel")
    panel._build_form()
    boxes = [b for b in panel.findChildren(QAbstractSpinBox) if b.value() in (1.123, 2.123, 3.123)]
    assert len(boxes) == 3
    boxes[0].setValue(5.0)
    assert mesh.translate == (5.0, 2.123456789, 3.123456789)


def test_enter_gives_all_selected_the_value_shown(win, shot):
    cams = shot[0]
    win.session.set_attr(cams[1].id, "fps", 30.0)
    box = _field(win, cams, "fps").boxes[0].box
    box.setFocus()
    QApplication.processEvents()
    menu = QMenu(win)
    menu.addAction("Anything")
    menu.popup(win.mapToGlobal(QPoint(50, 50)))  # a menu opens: the box "finishes" and keeps the focus
    QApplication.processEvents()
    assert QApplication.activePopupWidget() is menu and box.hasFocus()
    menu.close()
    win.viewport.setFocus()                      # only visited: each keeps its own
    assert [c.fps for c in cams] == [pytest.approx(24 + LONG, abs=1e-12), 30.0]
    box = _field(win, cams, "fps").boxes[0].box
    box.setFocus()
    QTest.keyClick(box, Qt.Key_Return)
    assert cams[0].fps == cams[1].fps == pytest.approx(24 + LONG, abs=1e-12)


def test_the_footage_path_stays_with_its_camera(win, shot):
    cams = shot[0]
    for c in cams:
        win.session.set_attr(c.id, "footage", f"{c.name}.####.exr")
    win.dock_footage.show()
    win.dock_footage.raise_()
    win.footage.set_camera(cams[0].id)
    win.footage.path.setFocus()
    QApplication.processEvents()
    assert win.footage.path.hasFocus()
    win.footage.set_camera(cams[1].id)
    assert win.footage.path.text() == "CamB.####.exr"
    win.viewport.setFocus()
    QApplication.processEvents()
    assert [c.footage for c in cams] == ["CamA.####.exr", "CamB.####.exr"]


def test_the_roll_of_one_frame_is_not_given_to_another(win, shot):
    win.reg["env.lineup"].trigger()
    QApplication.processEvents()
    bar = win.lineup_bar
    for f, roll in ((1001, 1.5), (1005, 4.25)):
        win.playback.seek(f)
        QApplication.processEvents()
        bar.set_value("roll", roll)
    f = win.playback.frame
    here = bar.read("roll")
    bar.roll_edit.setFocus()
    QApplication.processEvents()
    win.playback.seek(win.playback.first if f != win.playback.first else win.playback.last)
    QApplication.processEvents()
    there, rev = bar.read("roll"), win.session.revision
    win.viewport.setFocus()
    QApplication.processEvents()
    assert win.session.revision == rev and bar.read("roll") == there
    win.playback.seek(f)
    assert bar.read("roll") == here


# ------------------------------------------------------------- typed counts


def _type_notes(win, text):
    win.attrs.set_selection([win.session.project.id])
    QApplication.processEvents()
    win.attrs.notes.setFocus()
    QApplication.processEvents()
    QTest.keyClicks(win.attrs.notes, text)


def test_typed_notes_are_in_the_saved_file(win, shot, tmp_path):
    f = tmp_path / "shot.rjt"
    _type_notes(win, "roto by friday")
    assert win._save_to(f)                              # Ctrl+S, the cursor still in the notes
    assert load_project(f).notes == "roto by friday" and not win.session.dirty
    assert win.attrs.notes.hasFocus()
    QTest.keyClicks(win.attrs.notes, "!")
    win.attrs.set_selection([shot[0][0].id])
    assert win.session.project.notes == "roto by friday!"


def test_closing_asks_about_what_is_typed(win, shot, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[2]) or QMessageBox.Cancel)
    assert win._save_to(tmp_path / "shot.rjt")
    _type_notes(win, "late note")
    assert not win.close() and len(asked) == 1
    win.session.undo_stack.set_clean()
    _type(_field(win, shot[0][0], "name").boxes[0].box, "Renamed")
    assert not win.close() and len(asked) == 2
    assert shot[0][0].name == "Renamed"


def test_autosave_has_the_notes_being_typed(win, shot):
    _type_notes(win, "half a sen")
    win._autosave_tick()
    assert load_project(win.autosave.file).notes == "half a sen"
    assert win.attrs.notes.hasFocus()
    QTest.keyClicks(win.attrs.notes, "tence")                       # typing goes on where it was
    assert win.attrs.notes.toPlainText() == "half a sentence"


def test_notes_never_go_to_another_project(win, shot):
    from rexjaw.core.scene import Project

    _type_notes(win, "of the first shot")
    win.session.adopt(Project(name="Second"), None)
    win.attrs.finish_typing()
    assert win.session.project.notes == ""


def test_a_typed_value_counts_when_an_action_runs(win, shot):
    """The buttons and hotkeys of the windows take no focus, so the box does not notice."""
    lens = shot[1][0]
    _type(_field(win, lens, "focal_mm").boxes[0].box, "28.5")
    win.reg["view.hide_panes"].trigger()
    win.reg["view.hide_panes"].trigger()
    assert lens.focal_mm == 28.5
