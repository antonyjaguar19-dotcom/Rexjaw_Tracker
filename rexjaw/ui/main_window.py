"""RexJaw Tracker main window."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QToolBar,
)

from rexjaw import __version__
from rexjaw.api import Session
from rexjaw.core.autosave import AutosaveSession
from rexjaw.core.config import Hotkeys, Prefs
from rexjaw.core.project_io import EXTENSION
from rexjaw.core.scene import PointGroup
from rexjaw.ui.actions import ActionRegistry
from rexjaw.ui.attribute_editor import AttributeEditor
from rexjaw.ui.dialogs import HotkeyEditor, PreferencesDialog
from rexjaw.ui.layouts import BUILT_IN, LayoutManager
from rexjaw.ui.log_panel import LogPanel
from rexjaw.ui.object_browser import ObjectBrowser
from rexjaw.ui.viewport import Viewport2D

log = logging.getLogger("rexjaw.ui")

_FILTER = f"RexJaw project (*{EXTENSION})"
_LAST = "__last__"


class MainWindow(QMainWindow):
    def __init__(self, prefs: Prefs | None = None, hotkeys: Hotkeys | None = None):
        super().__init__()
        self.prefs = prefs or Prefs.load()
        self.session = Session(undo_limit=self.prefs.undo_limit)
        self.session.project.units = self.prefs.units
        self.session.undo_stack.set_clean()
        self.autosave = AutosaveSession()
        self.autosave.start()
        self._autosaved_depth = -1

        self.resize(1500, 900)
        self.setDockNestingEnabled(True)
        self.viewport = Viewport2D()
        self.setCentralWidget(self.viewport)

        self.browser = ObjectBrowser(self.session)
        self.attrs = AttributeEditor(self.session)
        self.log_panel = LogPanel()
        self.dock_browser = self._dock("Object Browser", "dock.browser", self.browser)
        self.dock_attrs = self._dock("Attributes", "dock.attributes", self.attrs)
        self.dock_log = self._dock("Log", "dock.log", self.log_panel)
        self.browser.selection_changed.connect(self.attrs.set_selection)

        self.reg = ActionRegistry(self, hotkeys or Hotkeys.load())
        self._build_actions()
        self._build_menus()
        self._build_toolbar()

        self.status_path = QLabel()
        self.status_undo = QLabel()
        self.statusBar().addPermanentWidget(self.status_undo)
        self.statusBar().addPermanentWidget(self.status_path)

        self.layouts = LayoutManager(self, self._arrange_builtin)
        self._arrange_builtin("Tracking")
        if _LAST in self.layouts.saved:
            self.layouts.apply(_LAST)
        self._refresh_layout_combo()

        self.autosave_timer = QTimer(self)
        self.autosave_timer.timeout.connect(self._autosave_tick)
        self._apply_prefs()

        self.session.subscribe(self._on_change)
        self._on_change()
        log.info("RexJaw Tracker %s ready", __version__)

    # ---------------------------------------------------------------- building

    def _dock(self, title: str, name: str, widget) -> QDockWidget:
        d = QDockWidget(title, self)
        d.setObjectName(name)
        d.setWidget(widget)
        d.setAllowedAreas(Qt.AllDockWidgetAreas)
        return d

    def _build_actions(self) -> None:
        a = self.reg.add
        a("file.new", "&New Project", self.file_new)
        a("file.open", "&Open...", self.file_open)
        a("file.save", "&Save", self.file_save)
        a("file.save_as", "Save &As...", self.file_save_as)
        a("file.quit", "&Quit", self.close)
        a("edit.undo", "&Undo", self.session_undo)
        a("edit.redo", "&Redo", self.session_redo)
        a("edit.delete", "&Delete Selected", self.delete_selected)
        a("edit.preferences", "&Preferences...", self.open_preferences)
        a("create.lens", "Lens", lambda: self._create("lens"))
        a("create.camera", "Camera", lambda: self._create("camera"))
        a("create.group_camera", "Camera Point Group", lambda: self._create("group", "camera"))
        a("create.group_object", "Object Point Group", lambda: self._create("group", "object"))
        a("create.group_mocap", "Mocap Point Group", lambda: self._create("group", "mocap"))
        a("create.point", "Point", lambda: self._create("point"))
        a("window.hotkeys", "&Hotkeys...", self.open_hotkeys)
        a("window.layout_save", "Save Layout As...", self.save_layout_as)
        a("window.layout_delete", "Delete or Reset Layout", self.delete_layout)
        self.browser.context_actions = [
            self.reg["create.point"], None,
            self.reg["create.camera"], self.reg["create.lens"],
            self.reg["create.group_camera"], self.reg["create.group_object"],
            self.reg["create.group_mocap"], None,
            self.reg["edit.delete"],
        ]

    def _build_menus(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("&File")
        for aid in ("file.new", "file.open"):
            m.addAction(self.reg[aid])
        self.recent_menu = m.addMenu("Open &Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        m.addSeparator()
        for aid in ("file.save", "file.save_as"):
            m.addAction(self.reg[aid])
        m.addSeparator()
        m.addAction(self.reg["file.quit"])

        m = mb.addMenu("&Edit")
        for aid in ("edit.undo", "edit.redo"):
            m.addAction(self.reg[aid])
        m.addSeparator()
        m.addAction(self.reg["edit.delete"])
        m.addSeparator()
        m.addAction(self.reg["edit.preferences"])

        m = mb.addMenu("&Create")
        for aid in ("create.lens", "create.camera"):
            m.addAction(self.reg[aid])
        m.addSeparator()
        for aid in ("create.group_camera", "create.group_object", "create.group_mocap"):
            m.addAction(self.reg[aid])
        m.addSeparator()
        m.addAction(self.reg["create.point"])

        m = mb.addMenu("&Window")
        for d in (self.dock_browser, self.dock_attrs, self.dock_log):
            m.addAction(d.toggleViewAction())
        m.addSeparator()
        self.layout_menu = m.addMenu("Layouts")
        self.layout_menu.aboutToShow.connect(self._fill_layout_menu)
        m.addAction(self.reg["window.layout_save"])
        m.addAction(self.reg["window.layout_delete"])
        m.addSeparator()
        m.addAction(self.reg["window.hotkeys"])

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main")
        tb.setObjectName("toolbar.main")
        self.addToolBar(tb)
        for aid in ("create.camera", "create.lens", "create.group_object", "create.point"):
            tb.addAction(self.reg[aid])
        tb.addSeparator()
        tb.addWidget(QLabel(" Layout "))
        self.layout_combo = QComboBox()
        self.layout_combo.setMinimumWidth(120)
        self.layout_combo.activated.connect(lambda _i: self.apply_layout(self.layout_combo.currentText()))
        tb.addWidget(self.layout_combo)

    def _arrange_builtin(self, name: str) -> None:
        for d in (self.dock_browser, self.dock_attrs, self.dock_log):
            d.setFloating(False)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_browser)
        self.addDockWidget(Qt.RightDockWidgetArea, self.dock_attrs)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.dock_log)
        show = {
            "Tracking": (True, True, False),
            "Solving": (True, True, True),
            "Lineup": (False, True, False),
        }.get(name, (True, True, True))
        for d, visible in zip((self.dock_browser, self.dock_attrs, self.dock_log), show):
            d.setVisible(visible)
        self.resizeDocks([self.dock_browser, self.dock_attrs], [280, 320], Qt.Horizontal)
        self.resizeDocks([self.dock_log], [160], Qt.Vertical)

    # ------------------------------------------------------------ state refresh

    def _on_change(self) -> None:
        s = self.session
        name = s.path.name if s.path else "Untitled"
        self.setWindowTitle(f"{name}{' *' if s.dirty else ''} - RexJaw Tracker")
        st = s.undo_stack
        self.reg["edit.undo"].setEnabled(st.can_undo)
        self.reg["edit.redo"].setEnabled(st.can_redo)
        self.reg["edit.undo"].setText(f"&Undo {st.undo_label}".rstrip())
        self.reg["edit.redo"].setText(f"&Redo {st.redo_label}".rstrip())
        self.status_path.setText(str(s.path) if s.path else "not saved yet")
        self.status_undo.setText(f"{st.depth} undo steps")

    def _apply_prefs(self) -> None:
        if self.prefs.autosave_enabled:
            self.autosave_timer.start(self.prefs.autosave_minutes * 60_000)
        else:
            self.autosave_timer.stop()

    def _autosave_tick(self) -> None:
        if not self.session.dirty or self.session.undo_stack.depth == self._autosaved_depth:
            return
        try:
            self.autosave.write(self.session.project, str(self.session.path or ""))
            self._autosaved_depth = self.session.undo_stack.depth
            self.statusBar().showMessage("Autosaved", 3000)
        except OSError as exc:
            log.error("Autosave failed: %s", exc)

    # ------------------------------------------------------------------ files

    def _confirm_discard(self) -> bool:
        if not self.session.dirty:
            return True
        r = QMessageBox.question(
            self, "Unsaved changes", "Save changes to this project first?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
        )
        if r == QMessageBox.Save:
            return self.file_save()
        return r == QMessageBox.Discard

    def file_new(self) -> None:
        if self._confirm_discard():
            self.session.new()
            self.session.project.units = self.prefs.units
            self.session.undo_stack.set_clean()
            log.info("New project")

    def file_open(self, path: str | None = None) -> None:
        if not self._confirm_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "Open project", "", _FILTER)
            if not path:
                return
        try:
            self.session.open(path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Could not open project", str(exc))
            log.error("Open failed: %s", exc)
            return
        self._remember(path)
        log.info("Opened %s", path)

    def file_save(self) -> bool:
        if self.session.path is None:
            return self.file_save_as()
        return self._save_to(self.session.path)

    def file_save_as(self) -> bool:
        start = str(self.session.path or f"{self.session.project.name}{EXTENSION}")
        path, _ = QFileDialog.getSaveFileName(self, "Save project", start, _FILTER)
        return bool(path) and self._save_to(Path(path))

    def _save_to(self, path: Path) -> bool:
        try:
            saved = self.session.save(path)
        except OSError as exc:
            QMessageBox.critical(self, "Could not save project", str(exc))
            log.error("Save failed: %s", exc)
            return False
        self._remember(str(saved))
        self.statusBar().showMessage(f"Saved {saved}", 4000)
        log.info("Saved %s", saved)
        return True

    def _remember(self, path: str) -> None:
        self.prefs.add_recent(str(Path(path).resolve()))
        self.prefs.save()

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        files = self.prefs.recent_files or []
        if not files:
            self.recent_menu.addAction("(none)").setEnabled(False)
        for f in files:
            self.recent_menu.addAction(f, lambda f=f: self.file_open(f))

    # ------------------------------------------------------------------ edits

    def session_undo(self) -> None:
        self.session.undo()

    def session_redo(self) -> None:
        self.session.redo()

    def delete_selected(self) -> None:
        ids = self.browser.selected_ids()
        if ids:
            self.session.remove(ids)

    def _create(self, kind: str, group_kind: str = "") -> None:
        s = self.session
        try:
            if kind == "lens":
                node = s.add_lens()
            elif kind == "camera":
                lens_id = s.project.lenses[0].id if s.project.lenses else ""
                node = s.add_camera(lens_id=lens_id)
            elif kind == "group":
                cam_id = s.project.cameras[0].id if group_kind == "camera" and s.project.cameras else ""
                node = s.add_group(group_kind, camera_id=cam_id)
            else:
                group = self._target_group()
                if group is None:
                    QMessageBox.information(self, "No point group", "Create or select a point group first.")
                    return
                node = s.add_point(group.id)
        except ValueError as exc:
            log.warning("%s", exc)
            return
        self.browser.select([node.id])

    def _target_group(self) -> PointGroup | None:
        p = self.session.project
        for nid in self.browser.selected_ids():
            node = p.try_find(nid)
            if isinstance(node, PointGroup):
                return node
            if node is not None and node.KIND == "point":
                _, _, parent = p.locate(nid)
                return p.find(parent)  # type: ignore[return-value]
        return p.groups[0] if p.groups else None

    # ----------------------------------------------------------------- windows

    def open_preferences(self) -> None:
        dlg = PreferencesDialog(self.prefs, self)
        if dlg.exec():
            dlg.apply()
            self._apply_prefs()

    def open_hotkeys(self) -> None:
        dlg = HotkeyEditor(self.reg, self)
        if dlg.exec():
            dlg.apply()

    def apply_layout(self, name: str) -> None:
        self.layouts.apply(name)
        self.layout_combo.setCurrentText(name)

    def _refresh_layout_combo(self) -> None:
        self.layout_combo.clear()
        self.layout_combo.addItems([n for n in self.layouts.names() if not n.startswith("__")])

    def _fill_layout_menu(self) -> None:
        self.layout_menu.clear()
        for n in self.layouts.names():
            if not n.startswith("__"):
                self.layout_menu.addAction(n, lambda n=n: self.apply_layout(n))

    def save_layout_as(self) -> None:
        name, ok = QInputDialog.getText(self, "Save layout", "Layout name:", text=self.layout_combo.currentText())
        name = name.strip()
        if ok and name and not name.startswith("__"):
            self.layouts.save_current(name)
            self._refresh_layout_combo()
            self.layout_combo.setCurrentText(name)

    def delete_layout(self) -> None:
        name = self.layout_combo.currentText()
        what = "Reset" if name in BUILT_IN else "Delete"
        if QMessageBox.question(self, f"{what} layout", f"{what} layout '{name}'?") == QMessageBox.Yes:
            self.layouts.delete(name)
            self._refresh_layout_combo()
            self.apply_layout(name if name in BUILT_IN else BUILT_IN[0])

    # ------------------------------------------------------------------ close

    def closeEvent(self, event) -> None:
        if not self._confirm_discard():
            event.ignore()
            return
        self.layouts.save_current(_LAST)
        self.autosave.end()
        self.log_panel.detach()
        event.accept()
