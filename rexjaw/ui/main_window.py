"""RexJaw Tracker main window."""
from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from rexjaw import __version__
from rexjaw.api import Session
from rexjaw.core.autosave import AutosaveSession
from rexjaw.core.color import ColorManager
from rexjaw.core.config import Hotkeys, Prefs
from rexjaw.core.plates import PlateManager
from rexjaw.core.project_io import EXTENSION
from rexjaw.core.scene import Camera, Node, PointGroup
from rexjaw.ui.actions import ActionRegistry
from rexjaw.ui.attribute_editor import AttributeEditor
from rexjaw.ui.dialogs import HotkeyEditor, PreferencesDialog
from rexjaw.ui.footage_panel import FootagePanel
from rexjaw.ui.image_controls import ImageControlsPanel
from rexjaw.ui.layouts import BUILT_IN, LayoutManager
from rexjaw.ui.log_panel import LogPanel
from rexjaw.ui.object_browser import ObjectBrowser
from rexjaw.ui.playback import PlaybackController
from rexjaw.ui.playback_bar import PlaybackBar
from rexjaw.ui.viewport import Viewport2D

log = logging.getLogger("rexjaw.ui")

_FILTER = f"RexJaw project (*{EXTENSION})"
_LAST = "__last__"
_PREFETCH_SECONDS = 3.0


class _FrameReady(QObject):
    ready = Signal(object)  # FrameKey, emitted from reader threads


class MainWindow(QMainWindow):
    active_camera_changed = Signal(str)

    def __init__(self, prefs: Prefs | None = None, hotkeys: Hotkeys | None = None,
                 load_extensions: bool = True):
        super().__init__()
        self.prefs = prefs or Prefs.load()
        self.session = Session(undo_limit=self.prefs.undo_limit)
        self.session.project.units = self.prefs.units
        self.session.undo_stack.set_clean()
        self.autosave = AutosaveSession()
        self.autosave.start()
        self._autosaved_depth = -1

        # plates and colour
        from rexjaw.core.decode_pool import default_process_count

        n = self.prefs.decode_processes
        procs = default_process_count() if n == 0 else max(0, n)
        self.plates = PlateManager(self.prefs.cache_mb, processes=procs)
        try:
            self.colors: ColorManager | None = ColorManager(self.prefs.ocio_config)
        except Exception as exc:  # broken $OCIO or missing package
            log.error("Colour management unavailable: %s", exc)
            self.colors = None
        if self.colors is not None:
            disp = self.prefs.ocio_display if self.prefs.ocio_display in self.colors.displays() \
                else self.colors.default_display()
            view = self.prefs.ocio_view if self.prefs.ocio_view in self.colors.views(disp) \
                else self.colors.default_view(disp)
            self.display, self.view = disp, view
        else:
            self.display = self.view = ""
        self._lut_key: tuple | None = None
        self.camera_id = ""
        self._frame_ready = _FrameReady()
        # Queued, so a load that is already done when its callback is attached
        # cannot re-enter _show_frame from inside _show_frame (QA B1c).
        self._frame_ready.ready.connect(self._on_frame_ready, Qt.QueuedConnection)

        from PySide6.QtGui import QGuiApplication

        _scr = QGuiApplication.primaryScreen()
        if _scr is not None:  # never open larger than the screen's free area
            _av = _scr.availableGeometry()
            self.resize(min(1500, int(_av.width() * 0.92)), min(900, int(_av.height() * 0.92)))
        else:
            self.resize(1500, 900)
        self.setDockNestingEnabled(True)
        self.viewport = Viewport2D()
        self.playback = PlaybackController(self)
        self.playback.is_ready = self._frame_is_ready
        self.playback_bar = PlaybackBar(self.playback)
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        # Split views (Phase 9): the view area holds self.viewport in its first
        # 2D pane and can show 1, 2 or 4 panes of 2D / 3D views.
        try:
            from rexjaw.ui.view3d.panes import ViewArea

            self.view_area = ViewArea(self.viewport)
            cl.addWidget(self.view_area, 1)
        except Exception:  # never lose the plate view over the split container
            log.exception("Split views unavailable")
            self.view_area = None
            cl.addWidget(self.viewport, 1)
        cl.addWidget(self.playback_bar)
        self.setCentralWidget(central)

        self.browser = ObjectBrowser(self.session)
        self.attrs = AttributeEditor(self.session)
        self.attrs.choice_providers["colorspace"] = self._colorspace_choices
        self.attrs.choice_providers["layer"] = self._layer_choices
        self.footage = FootagePanel(self.session, self.plates, self.colors)
        self.footage.set_display_view(self.display, self.view)
        self.image_controls = ImageControlsPanel(self.session)
        self.log_panel = LogPanel()
        self.dock_browser = self._dock("Object Browser", "dock.browser", self.browser)
        self.dock_attrs = self._dock("Attributes", "dock.attributes", self.attrs)
        self.dock_footage = self._dock("Footage", "dock.footage", self.footage)
        self.dock_ic = self._dock("Image Controls", "dock.image_controls", self.image_controls)
        self.dock_log = self._dock("Log", "dock.log", self.log_panel)
        self.base_docks = (self.dock_browser, self.dock_attrs, self.dock_footage, self.dock_ic, self.dock_log)
        self.docks: list[QDockWidget] = list(self.base_docks)
        # extension docks: name -> (dock, area, layouts it is visible in)
        self.extension_docks: dict[str, tuple[QDockWidget, Qt.DockWidgetArea, set[str]]] = {}
        self.footage.ensure_camera = self.ensure_camera

        self.browser.selection_changed.connect(self.attrs.set_selection)
        self.browser.selection_changed.connect(self._selection_to_camera)
        self.footage.display_changed.connect(self._set_display_view)
        self.footage.cache_whole_range.connect(self._cache_range)
        self.image_controls.preview.connect(self.viewport.set_controls)
        self.playback.frame_changed.connect(self._show_frame)
        self.playback_bar.proxy_changed.connect(lambda _p: self._show_frame(self.playback.frame))
        self.viewport.pixel_hover.connect(self._pixel_readout)

        self.reg = ActionRegistry(self, hotkeys or Hotkeys.load())
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self.extensions: dict[str, object] = {}
        if load_extensions:
            self._load_extensions()
        self.reg.reserved = self.menu_mnemonics()
        for key, ids in self.reg.conflicts().items():
            log.warning("Shortcut %s is used by %s; it will not fire. Change it in Window > Hotkeys.",
                        key, ", ".join(i[5:] + " menu" if i.startswith("menu:") else i for i in ids))

        self.status_pixel = QLabel()
        self.status_path = QLabel()
        self.status_undo = QLabel()
        self.statusBar().addWidget(self.status_pixel)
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
        self.cache_timer = QTimer(self)
        self.cache_timer.timeout.connect(self._refresh_cache_views)
        self.cache_timer.start(500)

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
        a("file.import_footage", "&Import Footage...", self.import_footage)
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
        a("view.fit", "Fit Plate", self.viewport.fit)
        a("view.one_to_one", "Actual Pixels (100%)", self.viewport.one_to_one)
        a("view.safe_areas", "Safe-Area Guides", self._toggle_safe_areas)
        self.reg["view.safe_areas"].setCheckable(True)
        a("play.toggle", "Play / Stop", lambda: self.playback.toggle(1))
        a("play.backward", "Play Backwards", lambda: self.playback.toggle(-1))
        a("play.next", "Next Frame", lambda: self.playback.step(1))
        a("play.prev", "Previous Frame", lambda: self.playback.step(-1))
        a("play.first", "First Frame", lambda: self.playback.seek(self.playback.first))
        a("play.last", "Last Frame", lambda: self.playback.seek(self.playback.last))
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
        self.file_menu = m
        for aid in ("file.new", "file.open"):
            m.addAction(self.reg[aid])
        self.recent_menu = m.addMenu("Open &Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        m.addSeparator()
        m.addAction(self.reg["file.import_footage"])
        self.import_menu = m.addMenu("Import")
        self.export_menu = m.addMenu("Export")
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

        m = mb.addMenu("&View")
        self.view_menu = m
        for aid in ("view.fit", "view.one_to_one", "view.safe_areas"):
            m.addAction(self.reg[aid])

        m = mb.addMenu("&Playback")
        for aid in ("play.toggle", "play.backward", "play.next", "play.prev", "play.first", "play.last"):
            m.addAction(self.reg[aid])

        # Menus that extensions fill: Track, Lens, Solve, Scene, Tools
        self.track_menu = mb.addMenu("&Track")
        self.lens_menu = mb.addMenu("&Lens")
        self.solve_menu = mb.addMenu("&Solve")
        self.scene_menu = mb.addMenu("Sce&ne")
        self.tools_menu = mb.addMenu("T&ools")

        m = mb.addMenu("&Window")
        self.window_menu = m
        self.panels_menu = m.addMenu("Panels")
        for d in self.docks:
            self.panels_menu.addAction(d.toggleViewAction())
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
        tb.addWidget(QLabel(" Camera "))
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(140)
        self.camera_combo.activated.connect(lambda _i: self.set_active_camera(self.camera_combo.currentData() or ""))
        tb.addWidget(self.camera_combo)
        tb.addSeparator()
        tb.addWidget(QLabel(" Layout "))
        self.layout_combo = QComboBox()
        self.layout_combo.setMinimumWidth(120)
        self.layout_combo.activated.connect(lambda _i: self.apply_layout(self.layout_combo.currentText()))
        tb.addWidget(self.layout_combo)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        # Dock layout can grow the window before its first show; keep it on screen.
        screen = self.screen()
        if screen is None or self.isMaximized() or self.isFullScreen():
            return
        av = screen.availableGeometry()
        fg = self.frameGeometry()
        extra_w, extra_h = fg.width() - self.width(), fg.height() - self.height()
        w = min(self.width(), av.width() - extra_w)
        h = min(self.height(), av.height() - extra_h)
        if (w, h) != (self.width(), self.height()):
            self.resize(max(w, self.minimumSizeHint().width()), max(h, self.minimumSizeHint().height()))
        if not av.contains(self.frameGeometry().topLeft()):
            self.move(av.topLeft())

    # ------------------------------------------------------------- extensions

    def add_dock(self, widget, title: str, name: str, area=Qt.RightDockWidgetArea,
                 layouts: tuple[str, ...] = BUILT_IN) -> QDockWidget:
        """Add a panel from an extension. `layouts` = built-in layouts showing it.

        The panel sits in a scroll area so a tall panel never forces the main
        window to grow past the screen; built-in layouts tab panels together."""
        from PySide6.QtWidgets import QAbstractScrollArea, QFrame, QScrollArea

        holder = widget
        if not isinstance(widget, QAbstractScrollArea):
            holder = QScrollArea()
            holder.setWidgetResizable(True)
            holder.setFrameShape(QFrame.NoFrame)
            holder.setWidget(widget)
            holder.setMinimumSize(120, 80)
        d = self._dock(title, name, holder)
        d.panel = widget  # the extension's own widget
        self.addDockWidget(area, d)
        self.docks.append(d)
        self.extension_docks[name] = (d, area, set(layouts))
        self.panels_menu.addAction(d.toggleViewAction())
        return d

    def _load_extensions(self) -> None:
        """Import every module in rexjaw.ui.extensions and call its install(window)."""
        import importlib
        import pkgutil

        import rexjaw.ui.extensions as pkg

        for info in sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name):
            if info.name.startswith("_"):
                continue
            try:
                mod = importlib.import_module(f"{pkg.__name__}.{info.name}")
                install = getattr(mod, "install", None)
                if install is not None:
                    self.extensions[info.name] = install(self)
            except Exception:
                log.exception("Extension %s failed to load", info.name)
        # A panel its extension hid right after adding it is an on-demand tool
        # window (Lens Editor, Lens Calibration): no built-in layout opens it.
        for name, (d, area, layouts) in list(self.extension_docks.items()):
            if d.isHidden():
                self.extension_docks[name] = (d, area, set())

    def _arrange_builtin(self, name: str) -> None:
        for d in self.docks:
            d.setFloating(False)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.dock_browser)
        self.addDockWidget(Qt.RightDockWidgetArea, self.dock_attrs)
        self.tabifyDockWidget(self.dock_attrs, self.dock_footage)
        self.tabifyDockWidget(self.dock_footage, self.dock_ic)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.dock_log)
        # browser, attributes, footage, image controls, log
        show = {
            "Tracking": (True, True, True, True, False),
            "Solving": (True, True, False, False, True),
            "Lineup": (False, True, False, True, False),
        }.get(name, (True,) * 5)
        for d, visible in zip(self.base_docks, show):
            d.setVisible(visible)
        # Extension panels join the tab stack of their side instead of stacking
        # up, so the window keeps a sane minimum size with many panels open.
        anchors = {Qt.LeftDockWidgetArea: self.dock_browser, Qt.RightDockWidgetArea: self.dock_attrs,
                   Qt.BottomDockWidgetArea: self.dock_log}
        last = dict(anchors)
        for d, area, layouts in getattr(self, "extension_docks", {}).values():
            self.addDockWidget(area, d)
            anchor = last.get(area)
            if anchor is not None and anchor is not d:
                self.tabifyDockWidget(anchor, d)
                last[area] = d
            elif area not in last:
                last[area] = d
            d.setVisible(name in layouts)
        # Bring the panel each layout is about to the front of its tab stack.
        front = {"Tracking": ("dock.track_settings", "dock.track_points"),
                 "Solving": ("dock.solve", "dock.graph_editor"),
                 "Lineup": ("dock.view3d_geometry",)}.get(name, ())
        self.dock_footage.raise_() if name == "Tracking" else self.dock_attrs.raise_()
        for key in front:
            entry = getattr(self, "extension_docks", {}).get(key)
            if entry is not None and entry[0].isVisibleTo(self):
                entry[0].raise_()
        # Left side holds the Points panel. At 380 px its buttons fit, and the table
        # shows Name, Group, Frames and Error; the other columns scroll (QA m6).
        self.resizeDocks([self.dock_browser, self.dock_attrs], [380, 420], Qt.Horizontal)
        self.resizeDocks([self.dock_log], [180], Qt.Vertical)
        QTimer.singleShot(0, self._unclip_dock_tabs)

    def menu_mnemonics(self) -> dict[str, str]:
        """Alt+<letter> shortcuts the menu bar uses ("alt+f" -> "File")."""
        out: dict[str, str] = {}
        for act in self.menuBar().actions():
            text = act.text()
            i = text.find("&")
            if 0 <= i < len(text) - 1 and text[i + 1] != "&":
                out[f"alt+{text[i + 1].lower()}"] = text.replace("&", "")
        return out

    def _unclip_dock_tabs(self) -> None:
        """Show whole panel names on dock tabs, scrolling the tab strip when
        they do not fit, instead of cutting names to two letters (QA m5)."""
        from PySide6.QtWidgets import QTabBar

        for tb in self.findChildren(QTabBar):
            if tb.parent() is self:  # dock tab bars belong to the main window
                tb.setElideMode(Qt.ElideNone)
                tb.setUsesScrollButtons(True)
                tb.setExpanding(False)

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
        self._refresh_camera_combo()
        self._sync_camera()

    def _apply_prefs(self) -> None:
        if self.prefs.autosave_enabled:
            self.autosave_timer.start(self.prefs.autosave_minutes * 60_000)
        else:
            self.autosave_timer.stop()
        self.plates.cache.set_limit(self.prefs.cache_mb * 1024 * 1024)

    def _autosave_tick(self) -> None:
        if not self.session.dirty or self.session.undo_stack.depth == self._autosaved_depth:
            return
        try:
            self.autosave.write(self.session.project, str(self.session.path or ""))
            self._autosaved_depth = self.session.undo_stack.depth
            self.statusBar().showMessage("Autosaved", 3000)
        except OSError as exc:
            log.error("Autosave failed: %s", exc)

    # --------------------------------------------------------- active camera

    def active_camera(self) -> Camera | None:
        node = self.session.project.try_find(self.camera_id) if self.camera_id else None
        return node if isinstance(node, Camera) else None

    def set_active_camera(self, camera_id: str) -> None:
        if camera_id == self.camera_id:
            return
        self.camera_id = camera_id
        self.footage.set_camera(camera_id)
        self.image_controls.set_camera(camera_id)
        self._lut_key = None
        self._refresh_camera_combo()
        self._sync_camera(refit=True)
        self.active_camera_changed.emit(camera_id)

    def ensure_camera(self) -> str:
        """Active camera id, creating a lens and camera first if the project has none."""
        cam = self.active_camera()
        if cam is not None:
            return cam.id
        s = self.session
        lens = s.project.lenses[0] if s.project.lenses else s.add_lens()
        cam = s.add_camera(lens_id=lens.id)
        self.set_active_camera(cam.id)
        return cam.id

    def import_footage(self) -> None:
        self.dock_footage.show()
        self.dock_footage.raise_()
        self.footage.browse()

    def _selection_to_camera(self, ids: list[str]) -> None:
        # Only selecting a camera changes the active camera. Selecting a point
        # group used to switch to the group's camera silently, so a Track run
        # that followed went to the wrong camera and replaced its tracks (QA M10).
        p = self.session.project
        for nid in ids:
            node = p.try_find(nid)
            if isinstance(node, Camera):
                self.set_active_camera(node.id)
                return

    def _refresh_camera_combo(self) -> None:
        cams = self.session.project.cameras
        if self.active_camera() is None:
            old = self.camera_id
            self.camera_id = ""
            if cams:
                self.camera_id = cams[0].id
                self.footage.set_camera(self.camera_id)
                self.image_controls.set_camera(self.camera_id)
            else:
                self.footage.set_camera("")
                self.image_controls.set_camera("")
            if self.camera_id != old:
                self.active_camera_changed.emit(self.camera_id)
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()
        for c in cams:
            self.camera_combo.addItem(c.name, c.id)
        self.camera_combo.setCurrentIndex(max(0, self.camera_combo.findData(self.camera_id)))
        self.camera_combo.blockSignals(False)

    def _sync_camera(self, refit: bool = False) -> None:
        """Push the active camera's footage, range, colour and controls to the viewer."""
        cam = self.active_camera()
        if cam is None:
            self.viewport.set_image(None, 0)
            return
        self.playback.fps = cam.fps
        # Reset the playback range only when the camera or its footage range
        # changes, so an In/Out set by the artist survives other edits.
        rng = (cam.id, cam.first_frame, cam.last_frame)
        if rng != getattr(self, "_synced_range", None):
            self._synced_range = rng
            self.playback.set_range(cam.first_frame, cam.last_frame)
        pi = self.plates.plate(cam.footage)
        if pi is not None:
            if refit:
                self.viewport._fitted = False
            self.viewport.set_plate_size(pi.info.width, pi.info.height, cam.pixel_aspect)
        self._update_lut(cam)
        self.viewport.set_controls(self.image_controls.values())
        self._show_frame(self.playback.frame)

    def _update_lut(self, cam: Camera) -> None:
        if self.colors is None:
            return
        space = cam.input_colorspace or self.colors.default_input(cam.footage or "x.exr")
        key = (space, self.display, self.view)
        if key == self._lut_key:
            return
        try:
            self.viewport.set_lut(self.colors.display_lut(space, self.display, self.view))
            self._lut_key = key
        except Exception as exc:
            log.error("Colour transform %s -> %s / %s failed: %s", space, self.display, self.view, exc)

    def _set_display_view(self, display: str, view: str) -> None:
        self.display, self.view = display, view
        self.prefs.ocio_display, self.prefs.ocio_view = display, view
        self.prefs.save()
        self._lut_key = None
        cam = self.active_camera()
        if cam is not None:
            self._update_lut(cam)

    # ---------------------------------------------------------------- frames

    def _key(self, frame: int):
        cam = self.active_camera()
        return None if cam is None else self.plates.key(cam, frame, self.playback_bar.proxy_factor)

    def _frame_is_ready(self, frame: int) -> bool:
        k = self._key(frame)
        return k is None or self.plates.cache.contains(k) or not self.plates.plate(k.pattern).sequence.has(frame)

    def _show_frame(self, frame: int) -> None:
        cam = self.active_camera()
        if cam is None or not cam.footage:
            self.viewport.set_image(None, frame)
            return
        proxy = self.playback_bar.proxy_factor
        k = self.plates.key(cam, frame, proxy)
        if k is None:
            self.viewport.message = f"Footage not found: {cam.footage}"
            self.viewport.set_image(None, frame)
            return
        img = self.plates.cache.get(k)
        if img is not None:
            self.viewport.set_image(img, frame, proxy)
        elif self.plates.is_missing(cam, frame, proxy):
            err = self.plates.cache.errors.get(k)
            if err:
                log.warning("Frame %d: %s", frame, err)
            self.viewport.set_image(None, frame, proxy, missing=True)
        else:
            fut = self.plates.cache.request(k)
            # A cancelled load does not mean the frame is ready; ignoring it also
            # keeps a cancel from re-entering _show_frame (QA B1).
            fut.add_done_callback(lambda f, k=k: None if f.cancelled() else self._frame_ready.ready.emit(k))
        self._prefetch(cam, frame, proxy)

    def _on_frame_ready(self, key) -> None:
        if key == self._key(self.playback.frame):
            self._show_frame(self.playback.frame)

    def _prefetch(self, cam: Camera, frame: int, proxy: int) -> None:
        d = self.playback.direction or 1
        n = int(max(8, cam.fps * _PREFETCH_SECONDS))
        first, last = self.playback.first, self.playback.last
        frames = []
        f = frame
        for _ in range(n):
            f += d
            if f > last:
                f = first
            elif f < first:
                f = last
            if f == frame:
                break
            frames.append(f)
        self.plates.prefetch(cam, frames, proxy)

    def _cache_range(self) -> None:
        cam = self.active_camera()
        if cam is not None:
            frames = list(range(self.playback.first, self.playback.last + 1))
            self.plates.prefetch(cam, frames, self.playback_bar.proxy_factor)

    def _refresh_cache_views(self) -> None:
        cam = self.active_camera()
        if cam is not None and self.isVisible():
            cached = self.plates.cached_frames(cam, self.playback_bar.proxy_factor)
            self.playback_bar.strip.set_state(self.playback.first, self.playback.last, cached)
            self.footage.refresh_cache()

    def _pixel_readout(self, x: float, y: float, rgba) -> None:
        if rgba is None:
            self.status_pixel.setText("")
        else:
            vals = "  ".join(f"{v:.4f}" for v in rgba)
            self.status_pixel.setText(f"x {x:.1f}  y {y:.1f}   {vals}")

    def _toggle_safe_areas(self) -> None:
        self.viewport.show_safe_areas = self.reg["view.safe_areas"].isChecked()
        self.viewport.update()

    # ------------------------------------------------------- attribute choices

    def _colorspace_choices(self, _node: Node) -> list[tuple[str, str]]:
        if self.colors is None:
            return []
        return [(s, s) for s in self.colors.colorspaces()]

    def _layer_choices(self, node: Node) -> list[tuple[str, str]]:
        pi = self.plates.plate(getattr(node, "footage", ""))
        if pi is None:
            return [("(default)", "")]
        return [(l.label, l.id) for l in pi.info.layers]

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
            self.playback.stop()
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
        self.playback.stop()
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
        self.playback.stop()
        self.cache_timer.stop()
        self.layouts.save_current(_LAST)
        self.autosave.end()
        self.plates.shutdown()
        self.log_panel.detach()
        event.accept()
