"""RexJaw Tracker main window."""
from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QHBoxLayout,
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QSizePolicy,
    QMenuBar,
    QMessageBox,
    QTabWidget,
    QTextEdit,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from rexjaw import __version__
from rexjaw.api import Session
from rexjaw.core.autosave import AutosaveSession
from rexjaw.core.color import ColorManager
from rexjaw.core.config import Hotkeys, Prefs, config_dir
from rexjaw.core.imagebuffer import ImageBuffers
from rexjaw.core.plates import PlateManager
from rexjaw.core.project_io import EXTENSION, load_project, sidecar_path
from rexjaw.core.scene import Camera, Node, PointGroup
from rexjaw.ui.actions import ActionRegistry
from rexjaw.ui.attribute_editor import AttributeEditor
from rexjaw.ui.dialogs import HotkeyEditor, PreferencesDialog, ShortcutDialog
from rexjaw.ui.dock_title import DockTitle
from rexjaw.ui.environments import ALL_DOCKS, BY_NAME, ENVIRONMENTS, ControlBar, EnvironmentBar, HintLabel
from rexjaw.ui.footage_panel import FootagePanel
from rexjaw.ui.image_controls import ImageControlsPanel
from rexjaw.ui.layouts import BUILT_IN, LayoutManager
from rexjaw.ui.log_panel import LogPanel
from rexjaw.ui.object_browser import ObjectBrowser
from rexjaw.ui.playback import PlaybackController
from rexjaw.ui.playback_bar import PlaybackBar
from rexjaw.ui.fields import wheel_scrolls
from rexjaw.ui.qt_safe import collector_held
from rexjaw.ui.viewport import Viewport2D

log = logging.getLogger("rexjaw.ui")

_FILTER = f"RexJaw project (*{EXTENSION})"
_FILTER_OPEN = f"{_FILTER};;RexJaw backup (*{EXTENSION}~? *{EXTENSION}~??)"
_LAST = "__last__"
_PREFETCH_SECONDS = 3.0
# With the image buffers on, decoded frames are only the ones around the
# playhead and the tracker's look-ahead: the rest stays compressed.
_DECODED_MB_WITH_BUFFERS = 2048


class _ToolTips(QObject):
    """Preferences > Show Tool Tips: when off, no tool tip opens anywhere."""

    on = True

    def eventFilter(self, obj, ev):  # noqa: N802
        return not self.on and ev.type() == QEvent.ToolTip


_TIPS = _ToolTips()


def _show_tool_tips(on: bool) -> None:
    """The filter sees every event of the application, so it is only there while
    tool tips are off."""
    _TIPS.on = on
    app = QApplication.instance()
    if app is not None:
        app.removeEventFilter(_TIPS)
        if not on:
            app.installEventFilter(_TIPS)


def _is_field(w: QWidget | None) -> bool:
    """Something is typed in it: a line, a number, notes, or a menu that takes new names."""
    return isinstance(w, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)) \
        or (isinstance(w, QComboBox) and w.isEditable())


class _KeysOfTextFields(QObject):
    """While a field is typed in, Tab moves on to the next field (elsewhere it is
    3DE's Hide Panes) and the arrows do not nudge the selected points (keypad,
    Num Lock off). Installed on a field when it gets the focus, not on the
    application: that would run Python for every event there is."""

    KEYS = {Qt.Key_Tab, Qt.Key_Backtab, Qt.Key_Up, Qt.Key_Down, Qt.Key_PageUp, Qt.Key_PageDown}

    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() == QEvent.ShortcutOverride and ev.key() in self.KEYS \
                and not ev.modifiers() & ~(Qt.ShiftModifier | Qt.KeypadModifier) and _is_field(obj):
            ev.accept()          # the field takes the key; no shortcut fires
            if ev.key() in (Qt.Key_Tab, Qt.Key_Backtab):
                _tab_goes_to_fields(obj)
        return False


def _tab_goes_to_fields(box: QWidget) -> None:
    """Tab in a panel goes from field to field. Qt would also stop at each menu, check box
    and list, where the next Tab is Hide Panes: in a panel those take clicks only."""
    panel = box
    while panel is not None and not isinstance(panel, QDockWidget):
        panel = panel.parentWidget()
    for w in panel.findChildren(QWidget) if panel is not None else ():
        if w.focusPolicy() & Qt.TabFocus and not _is_field(w):
            w.setFocusPolicy(Qt.ClickFocus)


_FIELD_KEYS = _KeysOfTextFields()


def _keep_keys_in_fields(_old, new) -> None:
    if _is_field(new):
        new.installEventFilter(_FIELD_KEYS)      # Qt keeps one, however often it is installed


def _usable(w: QWidget | None) -> bool:
    return w is not None and w.isVisible() and w.isEnabled()


class _KeyboardOwner:
    """When the widget with the keyboard is hidden or switched off, Qt gives the keyboard
    to the next field in the tab order. Nobody chose that field, and the next hotkeys
    would be typed into it: a view gets the keyboard instead."""

    usable = False      # the widget with the keyboard was on show when it got it

    def moved(self, old, new) -> None:
        was_usable, self.usable = self.usable, _usable(new)
        if not was_usable or old is None or new is None:
            return
        try:
            win = QWidget.window(new)      # (a panel's own `window` is the main window, not Qt's function)
            if not isinstance(win, MainWindow) or QWidget.window(old) is not win or _usable(old):
                return             # clicked, or reached with Tab
        except RuntimeError:       # the old widget is already gone
            return
        # once whatever hides it is done: a new workspace changes many panels and the views
        QTimer.singleShot(0, win, lambda: win.keys_to_view() if win.focusWidget() is new else None)


_KEYBOARD = _KeyboardOwner()


def _watch_focus(app: QApplication) -> None:
    """Connect the focus watchers once per application, whatever number of windows."""
    if not app.property("rexjaw_watches_focus"):
        app.setProperty("rexjaw_watches_focus", True)
        app.focusChanged.connect(_keep_keys_in_fields)
        app.focusChanged.connect(_KEYBOARD.moved)


def _keep_backups(path: Path, keep: int) -> None:
    """Preferences > Project Backups: shift the older copies (shot.rjt~1 is the
    newest). Each has its track data beside it (shot.rjt~1.npz), as a project has."""
    if keep <= 0 or not path.exists():
        return
    import shutil

    def files(i: int) -> tuple[Path, Path]:
        copy = path.with_name(f"{path.name}~{i}")
        return copy, sidecar_path(copy)

    def same(a: Path, b: Path) -> bool:
        if not (a.exists() and b.exists()):
            return a.exists() == b.exists()
        return a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()

    try:
        if all(same(now, kept) for now, kept in zip((path, sidecar_path(path)), files(1))):
            return                         # kept already: saves that fail must not push older copies out
        for i in range(keep, 0, -1):
            for older, to in zip(files(i), files(i + 1)):
                if i == keep:
                    older.unlink(missing_ok=True)
                elif older.exists():
                    older.replace(to)
        for now, to in zip((path, sidecar_path(path)), files(1)):
            if now.exists():
                shutil.copy2(now, to)
    except OSError as exc:                 # never a reason not to save
        log.warning("No backup of %s: %s", path, exc)


# Windows menu: (id, title, shortcut, dock name or "action:<action id>")
WINDOWS = (
    ("object_browser", "Object Browser...", "Alt+1", "dock.browser"),
    ("deviation_browser", "Deviation Browser...", "Alt+2", "action:devb.show"),
    ("timeline_editor", "Timeline Editor...", "Alt+3", "dock.timeline"),
    ("curve_editor", "Curve Editor...", "Alt+4", "action:curves.show_graph"),
    ("attribute_editor", "Attribute Editor...", "Alt+5", "dock.attributes"),
    ("parameter_adjustment", "Parameter Adjustment Window...", "Alt+6", "action:adjust.open"),
    ("image_controls", "Image Controls Window...", "Alt+7", "dock.image_controls"),
    ("python_console", "Python Console Window...", "Alt+8", "action:pipeline.script_editor"),
    ("online_help", "Online Help Window...", "Alt+9", "call:open_help"),
    ("new_window", "New RexJaw Window...", "Alt+0", "call:open_new_window"),
    ("point_browser", "Point Browser", "", "dock.track_points"),
    ("calc_settings", "Calc Settings", "", "dock.solve"),
)
# name of the plate view in its header, per environment (as 3DE names it)
PLATE_TITLES = {"Lens": "Distortion Grid", "Lineup": "Lineup", "Overview": "Overview",
                "Autotracking": "Autotracking"}
TRACKING_ENVS = ("Default", "Tracking", "Tracking Only", "Timeline")   # the Manual Tracking window
LEFT_WIDTH, RIGHT_WIDTH = 250, 330     # the two side columns of a built-in environment
DEFAULT_LENS_MODEL = "radial_standard_deg4"   # new lenses; all parameters start at 0 (no distortion)


class _TopBar(QWidget):
    """The RexJaw look's top bar; tells the window its width so the tabs can fit."""

    on_resize = None

    def resizeEvent(self, e) -> None:  # noqa: N802
        super().resizeEvent(e)
        if self.on_resize is not None:
            self.on_resize(e.size().width())


class _FrameReady(QObject):
    ready = Signal(object)  # FrameKey, emitted from reader threads


class MainWindow(QMainWindow):
    active_camera_changed = Signal(str)
    environment_changed = Signal(str)

    def __init__(self, prefs: Prefs | None = None, hotkeys: Hotkeys | None = None,
                 load_extensions: bool = True, session: Session | None = None):
        super().__init__()
        self.prefs = prefs or Prefs.load()
        self._is_extra = session is not None
        self._load_extensions_enabled = load_extensions
        self._parent_window: MainWindow | None = None
        self._extra_windows: list[MainWindow] = []
        self._owned_session_listeners: list = []
        if session is not None:
            self.session = session
            self.autosave = None
            _listener_start = len(self.session._listeners)
        else:
            self.session = Session(undo_limit=self.prefs.undo_limit)
            self.session.project.units = self.prefs.units
            self.session.undo_stack.set_clean()
            self.autosave: AutosaveSession | None = None
            try:
                self.autosave = AutosaveSession()
                self.autosave.start()
            except OSError as exc:
                log.error("Autosave is not available: %s", exc)
            _listener_start = 0
        self._autosaved_revision = -1

        # plates and colour
        from rexjaw.core.decode_pool import default_process_count

        n = 0 if self.prefs.auto_cpus else self.prefs.decode_processes      # Autom. Determine # CPUs
        procs = default_process_count() if n == 0 else max(0, n)
        from rexjaw.core.resources import total_ram_mb

        self.buffers = ImageBuffers(self.prefs.buffer_settings(), total_ram_mb() or 0,
                                    str(config_dir() / "imagebuffers"))
        self.plates = PlateManager(self._decoded_mb(), processes=procs, buffers=self.buffers)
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
        self._colour_keys: dict[tuple, tuple[str, object]] = {}
        self._colour_lock = threading.Lock()
        self.plates.color_of = self._buffer_colour
        self._fill_paused = False   # True after Clear cache
        self.camera_id = ""
        self.group_id = ""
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
        self.setTabPosition(Qt.AllDockWidgetAreas, QTabWidget.North)
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)   # side columns are full height
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        central = QWidget()
        cl = QVBoxLayout(central)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        self.env_bar = EnvironmentBar()
        self.env_bar.picked.connect(self.apply_layout)
        self.env_bar.define_shortcut.connect(self.define_shortcut)
        self.env_bar.hide()        # 3DE has no environment tabs: Environments menu and F1 .. F6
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
        self.control_bar = ControlBar(self)
        cl.addWidget(self.control_bar)
        self.setCentralWidget(central)
        self._build_bottom()
        self.setCorner(Qt.TopLeftCorner, Qt.LeftDockWidgetArea)      # 3DE: the left column runs full height,
        self.setCorner(Qt.BottomLeftCorner, Qt.LeftDockWidgetArea)   # panels across the top span the views
        self.setCorner(Qt.TopRightCorner, Qt.TopDockWidgetArea)      # and the right column
        self.setCorner(Qt.BottomRightCorner, Qt.RightDockWidgetArea)
        self.environment = "Tracking"

        self.browser = ObjectBrowser(self.session)
        self.attrs = AttributeEditor(self.session)
        self.attrs.choice_providers["colorspace"] = self._colorspace_choices
        self.attrs.choice_providers["layer"] = self._layer_choices
        self.attrs.browse_footage = self._browse_footage
        self.footage = FootagePanel(self.session, self.plates, self.colors)
        self.footage.set_display_view(self.display, self.view)
        self.image_controls = ImageControlsPanel(self.session)
        self.log_panel = LogPanel()
        self.dock_browser = self._dock("Object Browser", "dock.browser", self.browser)
        self.dock_attrs = self._dock("Attribute Editor", "dock.attributes", self.attrs)
        self.dock_footage = self._dock("Footage", "dock.footage", self.footage)
        self.dock_ic = self._dock("Image Controls", "dock.image_controls", self.image_controls)
        self.dock_log = self._dock("Log", "dock.log", self.log_panel)
        self.base_docks = (self.dock_browser, self.dock_attrs, self.dock_footage, self.dock_ic, self.dock_log)
        self.docks: list[QDockWidget] = list(self.base_docks)
        # extension docks: name -> (dock, area, layouts it is visible in)
        self.extension_docks: dict[str, tuple[QDockWidget, Qt.DockWidgetArea, set[str]]] = {}
        self.footage.ensure_camera = self.ensure_camera

        self.browser.selection_changed.connect(self.attrs.set_selection)
        self.browser.current_ids = lambda: {i for i in (self.camera_id, self._current_of_kind("group")) if i}
        self.attrs.current_of = self._current_of_kind
        self.browser.selection_changed.connect(self._selection_to_camera)
        self.footage.display_changed.connect(self._set_display_view)
        self.footage.cache_whole_range.connect(self._cache_range)
        self.footage.cache_cleared.connect(self._pause_fill)
        self.image_controls.preview.connect(self._set_view_controls)
        self.image_controls.playback = self.playback
        self.playback.frame_changed.connect(self._animated_controls)
        self.playback.frame_changed.connect(self._show_frame)
        self.playback_bar.proxy_changed.connect(lambda _p: self._show_frame(self.playback.frame))
        self.viewport.pixel_hover.connect(self._pixel_readout)

        self.reg = ActionRegistry(self, hotkeys or Hotkeys.load())
        self.reg.before = self.finish_typing
        self.image_controls.actions = self.reg.actions
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        for env in ENVIRONMENTS:
            if not env.tab and env is next(e for e in ENVIRONMENTS if not e.tab):
                self.env_menu.addSeparator()          # RexJaw's own, after 3DE's
            act = self.reg.add(env.aid, env.label,
                               lambda n=env.name: self.apply_layout(n), env.tip,
                               default=env.key)
            self.addAction(act)
            proxy = QAction(env.label, self.env_menu)
            proxy.setToolTip(env.tip)
            proxy.triggered.connect(act.trigger)
            self.env_menu.addAction(proxy)
        self.extensions: dict[str, object] = {}
        if load_extensions:
            self._load_extensions()
        self._shape_menus()
        from rexjaw.ui import pane_menus

        pane_menus.install(self)      # Edit / View / ... menus in the panel headers
        seen_toggles: set[int] = set()
        self._default_toggles: list[tuple[QAction, bool]] = []
        pb_menus = [self.playback_menu, *(a.menu() for a in self.playback_menu.actions() if a.menu())]
        pb_actions = [a for m in pb_menus for a in m.actions()]
        for act in list(self.reg.actions.values()) + pb_actions:
            if act.isCheckable() and id(act) not in seen_toggles:
                seen_toggles.add(id(act))
                self._default_toggles.append((act, act.isChecked()))
        if self.view_area is not None:
            from rexjaw.ui import pane_config

            self.view_area.menus_of = self._view_menus
            self.view_area.title_menu_of = self._view_title_menu
            self.view_area.config_menu_for = lambda pane: pane_config.build_config_menu(
                self, pane, separate=False, include_push=True, parent=pane)
            self.view_area.refresh_headers()
        from rexjaw.ui import button_shortcuts

        self.button_shortcuts = button_shortcuts.install(self)   # right click any button: shortcut
        self.reg.reserved = self.menu_mnemonics()
        for key, ids in self.reg.conflicts().items():
            log.warning("Shortcut %s is used by %s; it will not fire. Change it in Window > Hotkeys.",
                        key, ", ".join(i[5:] + " menu" if i.startswith("menu:") else i for i in ids))

        self.status_line = QLabel()          # 3DE's status line: project, camera, group, frame
        self.status_pixel = QLabel()
        self.status_buffers = QLabel()
        self.statusBar().addWidget(self.status_line)
        self.statusBar().addWidget(self.status_buffers)
        self.statusBar().addPermanentWidget(self.status_pixel)
        self.statusBar().setSizeGripEnabled(False)
        self.playback.frame_changed.connect(lambda _f: self._refresh_status())

        self.apply_look()
        self.layouts = LayoutManager(self, self._arrange_builtin)
        self._arrange_builtin("Tracking")
        if not self.layouts.restore(_LAST):
            self._set_environment_views("Tracking")   # first start of this UI
        self._refresh_layout_combo()
        self._show_environment("Tracking")
        start = self.prefs.startup_environment
        if start and start in self.layouts.names():
            t = QTimer(self)
            t.setSingleShot(True)
            t.timeout.connect(lambda n=start: self.apply_layout(n))     # Make Startup
            t.start(0)
        if hasattr(self, "track"):
            self.track.state_changed.connect(self.control_bar.sync_direction)
        self.playback_bar.strip.bind(self)
        self._dragging_slider = False
        self.playback_bar.strip.drag_state.connect(self._on_drag_state)
        self.hint = HintLabel(self)
        self.statusBar().insertWidget(0, self.hint)
        from rexjaw.ui.toast import Toast

        self.toast = Toast(self)
        self.toast.enabled = bool(getattr(self.prefs, "hint_popups", True))

        self.autosave_timer = QTimer(self)
        self.autosave_timer.timeout.connect(self._autosave_tick)
        _watch_focus(QApplication.instance())
        self._apply_prefs()
        self.cache_timer = QTimer(self)
        self.cache_timer.timeout.connect(self._refresh_cache_views)
        self.cache_timer.start(500)
        # Loads the rest of the plate in the background, a few frames at a time.
        self.fill_timer = QTimer(self)
        self.fill_timer.timeout.connect(self._fill_cache)
        self.fill_timer.start(200)

        self.session.subscribe(self._on_change)
        if self._is_extra:
            self._owned_session_listeners = self.session._listeners[_listener_start:]
        self._on_change()
        log.info("RexJaw Tracker %s ready", __version__)

    # ---------------------------------------------------------------- building

    def _build_bottom(self) -> None:
        """3DE's bottom: the main menus, then the frame deck, full width under
        every panel (the status line follows, as the window's status bar)."""
        self.main_menu = QMenuBar()
        self.main_menu.setObjectName("mainMenu")
        self.main_menu.setNativeMenuBar(False)
        self.main_menu.setMinimumWidth(300)    # never widens the window; extra menus fold into ">>"
        self.hide_panes = QToolButton()
        self.hide_panes.setObjectName("hidePanes")
        self.hide_panes.setText("Hide Panes")
        self.hide_panes.setCheckable(True)
        self.hide_panes.setFocusPolicy(Qt.NoFocus)
        self.hide_panes.setToolTip("Hide every panel and show only the views (again to bring them back). Tab")
        self.hide_panes.toggled.connect(self._hide_panes)
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.playback_bar)
        self._bottom_box = box
        # The RexJaw look: brand, main menus, workspace tabs and Hide Panes along the top
        top = _TopBar()
        top.setObjectName("topBar")
        top.setAttribute(Qt.WA_StyledBackground, True)
        top.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)    # never widens the window
        top.on_resize = self._fit_top
        rows = QVBoxLayout(top)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        tl = QHBoxLayout()
        tl.setContentsMargins(6, 0, 4, 0)
        tl.setSpacing(0)
        rows.addLayout(tl)
        tl2 = QHBoxLayout()            # a narrow window: the workspace tabs wrap under the menus
        tl2.setContentsMargins(6, 0, 4, 0)
        tl2.setSpacing(0)
        rows.addLayout(tl2)
        self._top_row, self._top_row2 = tl, tl2
        self._top_fit = ""
        mark = QLabel()
        mark.setObjectName("brandMark")
        mark.setFixedSize(10, 10)
        mark.setToolTip("RexJaw Tracker")
        tl.addWidget(mark, 0, Qt.AlignVCenter)
        tl.addSpacing(4)
        self._top_menu_at = tl.count()
        tl.addStretch(1)
        self._top_stretch = tl.itemAt(tl.count() - 1)
        tl.addWidget(self.env_bar, 0, Qt.AlignVCenter)       # shown in the RexJaw look only
        tl.addSpacing(10)
        self.top_bar = top
        # A fixed top tool bar, like the bottom one
        tbar = QToolBar("Main Menu and Workspaces")
        tbar.setObjectName("topToolBar")
        tbar.setMovable(False)
        tbar.setFloatable(False)
        tbar.setContentsMargins(0, 0, 0, 0)
        tbar.layout().setContentsMargins(0, 0, 0, 0)
        tbar.layout().setSpacing(0)
        tbar.toggleViewAction().setVisible(False)
        tbar.addWidget(top)
        self.addToolBar(Qt.TopToolBarArea, tbar)
        self.top_tool_bar = tbar
        bar = QToolBar("Main Menu and Frame Deck")
        bar.setObjectName("bottomBar")
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.layout().setContentsMargins(0, 0, 0, 0)
        bar.layout().setSpacing(0)
        bar.toggleViewAction().setVisible(False)
        bar.addWidget(box)
        self.addToolBar(Qt.BottomToolBarArea, bar)
        self.bottom_bar = bar
        self.playback_bar.key_jump = self._key_jump
        self.playback_bar.full_range = self._full_range
        self.playback_bar.strip.full_range = self._full_range
        self.playback_bar.calc_range_hook = self._calc_range_from_playback
        self._hidden_by_panes: list[QDockWidget] = []
        self._look_placed = ""

    def apply_look(self) -> None:
        """Place the main menus for the current look: along the top with the
        workspace tabs (RexJaw), or along the bottom over the frame deck (3DE
        Classic). Called by rexjaw.ui.theme.apply when the look changes."""
        from rexjaw.ui import theme as _th

        look = _th.variant
        if look == self._look_placed:
            return
        modern = _th.modern()
        box_lay = self._bottom_box.layout()
        self._place_tabs("")           # back on the top row with full tabs; _fit_top decides again
        top_lay = self._top_row
        if modern:
            box_lay.removeWidget(self.main_menu)
            self.main_menu.setCornerWidget(None, Qt.TopRightCorner)
            top_lay.insertWidget(self._top_menu_at, self.main_menu, 0, Qt.AlignVCenter)
            top_lay.addWidget(self.hide_panes, 0, Qt.AlignVCenter)
            self.main_menu.setMinimumWidth(0)
            self.env_bar.show()
            self.top_bar.show()
            self.top_tool_bar.show()
        else:
            top_lay.removeWidget(self.main_menu)
            top_lay.removeWidget(self.hide_panes)
            self.env_bar.hide()        # 3DE has no environment tabs: Environments menu and F1 .. F6
            self.top_bar.hide()
            self.top_tool_bar.hide()
            self.main_menu.setMinimumWidth(300)
            box_lay.insertWidget(0, self.main_menu)
            self.main_menu.setCornerWidget(self.hide_panes, Qt.TopRightCorner)
            self.hide_panes.show()
        self.env_bar.apply_look()
        self.playback_bar.apply_look()
        if getattr(self, "attrs", None) is not None:
            self.attrs.apply_look()
        if getattr(self, "browser", None) is not None and hasattr(self.browser, "search"):
            self.browser.search.setVisible(not _th.studio())     # 3DE has no filter there
        self.main_menu.show()
        self._look_placed = look
        if modern:
            self._fit_top(self.top_bar.width())
        if getattr(self, "environment", None) and getattr(self, "control_bar", None) is not None \
                and getattr(self, "edges", None) is not None:
            self._show_environment(self.environment)        # the view's button columns follow the look

    def _fit_top(self, width: int) -> None:
        """RexJaw look: keep every main menu visible on a narrow window. The
        workspace tabs first drop their key hints, then wrap to a row of their own."""
        from rexjaw.ui import theme as _th

        if not _th.modern() or width <= 0:
            return
        full, compact = self.top_widths()
        self._place_tabs("full" if width >= full else "compact" if width >= compact else "wrap")

    def top_widths(self) -> tuple[int, int]:
        """The top bar widths that fit menus and tabs on one row: (full tabs, compact tabs)."""
        m = self._top_row.contentsMargins()
        fixed = (m.left() + m.right() + 10 + 4 + self.main_menu.sizeHint().width()
                 + 10 + self.hide_panes.sizeHint().width() + 12)
        return fixed + self.env_bar.needed_width(False), fixed + self.env_bar.needed_width(True)

    def _place_tabs(self, fit: str) -> None:
        """Put the workspace tabs on the top row ("full", "compact") or the second ("wrap")."""
        if fit == self._top_fit:
            return
        wrap_now, wrap = self._top_fit == "wrap", fit == "wrap"
        self._top_fit = fit
        self.env_bar.set_compact(fit == "compact")
        if wrap != wrap_now:
            if wrap:
                self._top_row.removeWidget(self.env_bar)
                self._top_row2.addWidget(self.env_bar, 0, Qt.AlignVCenter)
                self._top_row2.addStretch(1)
            else:
                while self._top_row2.count():
                    self._top_row2.takeAt(0)
                self._top_row.insertWidget(self._top_row.indexOf(self._top_stretch) + 1,
                                           self.env_bar, 0, Qt.AlignVCenter)
        self.top_bar.updateGeometry()

    def menuBar(self) -> QMenuBar:  # noqa: N802  (Qt name)
        """The main menus, which sit at the bottom (3DE) instead of along the top."""
        return self.main_menu

    def _hide_panes(self, on: bool) -> None:
        if on:
            self._hidden_by_panes = [d for d in self.docks if d.isVisible() and not d.isFloating()]
            for d in self._hidden_by_panes:
                d.hide()
        else:
            for d in self._hidden_by_panes:
                d.show()
            self._hidden_by_panes = []
        self.hide_panes.setText("Show Panes" if on else "Hide Panes")

    def fit_plate(self) -> None:
        """Full Frame: the 2D view under the mouse (else the main one) shows the whole plate."""
        from PySide6.QtGui import QCursor

        from rexjaw.ui.viewport import Viewport2D

        w = QApplication.widgetAt(QCursor.pos())
        while w is not None and not isinstance(w, Viewport2D):
            w = w.parentWidget()
        if w is None:                              # over a view header: the view below it
            pane = QApplication.widgetAt(QCursor.pos())
            while pane is not None and not isinstance(getattr(pane, "content", None), Viewport2D):
                pane = pane.parentWidget()
            w = pane.content if pane is not None else None
        (w if w is not None and w.window() is self else self.viewport).fit()

    def toggle_fullscreen(self, on: bool | None = None) -> None:
        """F: the active view alone on the whole screen (panels hidden, the pane
        maximised, the window full screen); Ctrl+F again puts everything back."""
        on = not getattr(self, "_fullscreen", None) if on is None else on
        if on and getattr(self, "_fullscreen", None) is None:
            va = self.view_area
            self._fullscreen = {"panes": self.hide_panes.isChecked(), "state": self.windowState(),
                                "max": False}
            if not self.hide_panes.isChecked():
                self.hide_panes.setChecked(True)
            if va is not None and va.layout_name != "single" and getattr(va, "_maximized", None) is None:
                from PySide6.QtGui import QCursor

                for i, pane in enumerate(va.panes):       # the pane under the mouse is the one kept
                    if pane.isVisible() and pane.rect().contains(pane.mapFromGlobal(QCursor.pos())):
                        va.active = i
                va.toggle_maximize()
                self._fullscreen["max"] = True
            self.showFullScreen()
        elif not on and getattr(self, "_fullscreen", None) is not None:
            was = self._fullscreen
            self._fullscreen = None
            va = self.view_area
            if was["max"] and va is not None and getattr(va, "_maximized", None) is not None:
                va.toggle_maximize()
            if not was["panes"]:
                self.hide_panes.setChecked(False)
            self.setWindowState(was["state"] & ~Qt.WindowFullScreen)
            if not self.isVisible():
                self.show()
        self.reg["view.fullscreen"].setChecked(getattr(self, "_fullscreen", None) is not None)

    def swap_panel(self, dock: QDockWidget, step: int) -> None:
        """A panel header's up / down marks: the previous / next panel takes its place."""
        if dock.isFloating():
            order = [d for d in self.docks if d.isFloating()] or [dock]
        else:
            order = [d for d in self.docks if d is dock or d.isHidden() or d.isFloating() is False]
        i = order.index(dock)
        for k in range(1, len(order)):
            other = order[(i + step * k) % len(order)]
            if other is dock or (other.isVisible() and not other.isFloating()):
                continue
            if dock.isFloating():
                other.setFloating(True)
                other.setGeometry(dock.geometry())
                other.show()
                dock.hide()
                return
            other.setFloating(False)
            self.addDockWidget(self.dockWidgetArea(dock), other)
            self.tabifyDockWidget(dock, other)
            other.show()
            other.raise_()
            dock.hide()
            QTimer.singleShot(0, self, self._unclip_dock_tabs)
            return

    def _key_jump(self, step: int) -> None:
        """Key- / Key+ on the deck: the previous / next key of the selected points."""
        act = self.reg.actions.get("track.next_key" if step > 0 else "track.prev_key")
        if act is not None:
            act.trigger()

    def _full_range(self) -> tuple[int, int]:
        cam = self.active_camera()
        return (cam.first_frame, cam.last_frame) if cam is not None else (self.playback.first, self.playback.last)

    def _view_menus(self, kind: str) -> list[QMenu]:
        """Menus in the header of a view: the plate view's or a 3D view's."""
        mt = getattr(self, "manual_tracking", None)
        win = mt.active if mt is not None else None
        if win is not None and kind in win.kinds:
            return win.header_menus()         # 3DE's window of this environment (Manual Tracking, Lineup, ...)
        if kind == "2d":
            if getattr(self, "environment", "") == "Lineup":       # 3DE's Lineup view: an orange Calc menu
                return [self.edit_menu, self.view_menu, self._lineup_calc_menu(), self.lens_menu, self.view_config_menu]
            return [self.edit_menu, self.view_menu, self.track_menu, self.lens_menu, self.view_config_menu]
        return [self.edit_menu, self.view_menu, self.scene_menu, self.view_config_menu]

    def dock_config_menu(self, dock: QDockWidget) -> QMenu:
        """The Config menu shown in a dock panel's header."""
        from rexjaw.ui import pane_config

        return pane_config.build_config_menu(self, dock, separate=True, include_push=True, parent=dock)

    def _view_title_menu(self, kind: str) -> QMenu | None:
        """The menu under a view's name (3DE: control-set switcher on every view pane)."""
        mt = getattr(self, "manual_tracking", None)
        if mt is not None and kind in ("2d", "perspective", "camera"):
            return mt.title_menu
        return None

    def _lineup_calc_menu(self) -> QMenu:
        """The Lineup view's Calc menu (orange: 3DE runs these as scripts)."""
        from rexjaw.ui.menu_look import orange

        if getattr(self, "_lineup_calc", None) is None:
            m = orange(QMenu("Calc", self))
            for aid in ("lineup.from_survey", "lineup.from_survey_focal", None, "lineup.whole_shot",
                        "lineup.respect_locks", "lineup.respect_survey", None, "lineup.project", "lineup.project_survey",
                        "lineup.show_projected", None, "view3d.lineup_align", "view3d.lineup_align_scale"):
                if aid is None:
                    m.addSeparator()
                elif aid in self.reg.actions:
                    m.addAction(orange(self.reg[aid]))
            self._lineup_calc = m
        return self._lineup_calc

    def _calc_range_from_playback(self, first: int, last: int) -> None:
        """Time deck > Use Playback Range for Calculation: the active camera's
        Frame Range Calculation (Attribute Editor, Camera) set to the playback
        range and switched on, so the solve uses only those frames."""
        from rexjaw.core.commands import SetAttr

        cam = self.active_camera()
        if cam is None:
            self.statusBar().showMessage("Use Playback Range for Calculation: no camera.", 4000)
            return
        self.session.batch("Camera frame range calculation",
                           [SetAttr(cam.id, "calc_range", (float(first), float(last))),
                            SetAttr(cam.id, "calc_range_on", True)])
        self.statusBar().showMessage(f"{cam.name}: Frame Range Calculation {first} - {last} (on)", 5000)

    def _calc_range_frame(self, which: str) -> None:
        """Special Frames: set or jump to an end of the calc (solve) range."""
        from rexjaw.core.curves.ranges import has_solve_range, set_solve_range_cmd, solve_range

        p, cam = self.session.project, self.active_camera()
        a, b = solve_range(p, cam) if has_solve_range(p) else self._full_range()
        f = self.playback.frame
        if which == "start":
            self.session.run(set_solve_range_cmd(f, max(f, b)))
        elif which == "end":
            self.session.run(set_solve_range_cmd(min(a, f), f))
        elif which == "whole":
            first, last = self._full_range()
            self.session.run(set_solve_range_cmd(first, last))
        else:
            self.playback.seek(a if which == "jump_start" else b)

    def _next_camera(self, mode: str = "all") -> None:
        all_cams = self.session.project.cameras
        if mode == "enabled":
            cams = [c for c in all_cams if c.enabled]
            noun = "enabled cameras"
        elif mode == "sequence":
            cams = [c for c in all_cams if c.kind == "sequence"]
            noun = "sequence cameras"
        else:
            cams = all_cams
            noun = "cameras"
        if not cams:
            self.statusBar().showMessage(f"Set Next Camera: no {noun} in project.", 4000)
            return
        ids = [c.id for c in cams]
        if len(ids) == 1 and ids[0] == self.camera_id:
            self.statusBar().showMessage(f"Set Next Camera: only '{cams[0].name}' matches.", 4000)
            return
        i = ids.index(self.camera_id) if self.camera_id in ids else -1
        nxt = ids[(i + 1) % len(ids)]
        self.set_active_camera(nxt)
        self.statusBar().showMessage(f"Active camera: {self.session.project.find(nxt).name}", 4000)

    def _dock(self, title: str, name: str, widget) -> QDockWidget:
        d = QDockWidget(title, self)
        d.setObjectName(name)
        d.setWidget(widget)
        d.setAllowedAreas(Qt.AllDockWidgetAreas)
        d.setTitleBarWidget(DockTitle(d))
        d.visibilityChanged.connect(lambda shows, d=d: shows or self._panel_gone(d))
        return d

    def _panel_gone(self, d: QDockWidget) -> None:
        """A panel was closed or went behind another one of its tab group. Qt leaves the
        keyboard in a panel behind: what is typed next would go into a field out of sight."""
        box = self.focusWidget()
        if box is not None and d.isAncestorOf(box) and self.isVisible() and not self.isMinimized():
            self.keys_to_view()

    def keys_to_view(self) -> None:
        """Give the keyboard to the active view, or to another one that shows: every hotkey works there."""
        area = self.view_area
        views = [self.viewport] if area is None else \
            [area.panes[i].content for i in (area.active, *area.visible_indices())]
        for v in views:
            if v is not None and v.isVisibleTo(self):
                v.setFocus(Qt.OtherFocusReason)
                return

    def changeEvent(self, e) -> None:  # noqa: N802
        super().changeEvent(e)
        if e.type() == QEvent.ActivationChange and self.isActiveWindow() and not _usable(self.focusWidget()):
            self.keys_to_view()        # the first start, or its panel is gone: Qt would take the first field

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
        a("edit.select_all", "Select &All", lambda: self._selection_action("select_all"))
        a("edit.deselect_all", "Deselect All", lambda: self._selection_action("deselect_all"))
        a("edit.invert_selection", "Invert Selection", lambda: self._selection_action("invert_selection"))
        a("edit.preferences", "&Preferences...", self.open_preferences)
        a("create.lens", "Lens", lambda: self._create("lens"))
        a("create.camera", "Sequence Camera", lambda: self._create("camera"))
        a("create.reference", "Reference Camera", lambda: self._create("camera", "reference"))
        a("create.group_camera", "Camera Point Group", lambda: self._create("group", "camera"))
        a("create.group_object", "Object Point Group", lambda: self._create("group", "object"))
        a("create.group_mocap", "Mocap Point Group", lambda: self._create("group", "mocap"))
        a("create.point", "Point", lambda: self._create("point"))
        a("view.fit", "Fit Plate", self.fit_plate)
        a("view.fullscreen", "Full Screen", self.toggle_fullscreen,
          "The view under the mouse fills the screen: panels hidden, window full screen (Ctrl+F again to go back)")
        self.reg["view.fullscreen"].setCheckable(True)
        a("view.hide_panes", "Hide Panes", self.hide_panes.toggle,
          "Hide every panel and show only the views; again to bring them back (3DE: Tab)", default="Tab", scope="")
        a("view.one_to_one", "Actual Pixels (100%)", self.viewport.one_to_one)
        a("view.safe_areas", "Safe-Area Guides", self._toggle_safe_areas)
        self.reg["view.safe_areas"].setCheckable(True)
        a("play.toggle", "Play / Stop", lambda: self.playback.toggle(1))
        a("play.backward", "Play Backwards", lambda: self.playback.toggle(-1))
        a("play.next", "Next Frame", lambda: self.playback.step(1))
        a("play.prev", "Previous Frame", lambda: self.playback.step(-1))
        a("play.first", "First Frame", lambda: self.playback.seek(self.playback.first))
        a("play.last", "Last Frame", lambda: self.playback.seek(self.playback.last))
        a("play.buffer", "Load Buffer (Cache Footage)", lambda: self._cache_range())
        a("play.clear_buffer", "Clear Imagebuffers...", lambda: self.footage._clear_cache(),
          "Free every decoded frame and every compressed image buffer in memory")
        a("play.clear_render_cache", "Clear Render Cache Only...", self._clear_render_cache,
          "Free the decoded frames only; the compressed image buffers stay")
        a("file.about", "About...", self._about)
        a("options.restore_shortcuts", "Restore Default Shortcuts...", self._restore_shortcuts,
          "Every shortcut back to RexJaw's defaults")
        a("options.reload_toggles", "Reload Default Toggle States...", self._reload_default_toggles,
          "Put every menu toggle back to its default state")
        a("options.save_window_layout", "Save Current Window Layout...", self._save_window_layout,
          "Keep the panels of this environment where they are now")
        a("frames.root_a", "Set Rootframe A", lambda: self._rootframe("a"),
          "The calc starts from this frame and rootframe B (3DE's rootframes)")
        a("frames.root_b", "Set Rootframe B", lambda: self._rootframe("b"),
          "The calc starts from rootframe A and this frame")
        a("frames.jump_root_a", "Jump to Rootframe A", lambda: self._rootframe("jump_a"))
        a("frames.jump_root_b", "Jump to Rootframe B", lambda: self._rootframe("jump_b"))
        a("frames.root_clear", "Automatic Rootframes", lambda: self._rootframe("clear"),
          "Forget rootframes A and B: the calc picks its start frames itself")
        a("play.adjust_range", "Adjust Playback Range...", self.playback_bar.adjust_range,
          "Set the playback start and end frames")
        a("play.reset_range", "Reset Playback Range...", self.playback_bar.reset_range,
          "Reset the playback range to the shot range", default="Shift+P")
        self.playback_bar.bind_range_actions(self.reg["play.adjust_range"], self.reg["play.reset_range"])
        a("play.export_buffer", "Export Buffer Compression File...", self.export_buffer_file,
          "Decode every frame of the camera's sequence once and write it, compressed, into its "
          "buffer compression file (3DE's Playback > Export Buffer Compression File)")
        a("play.import_buffer", "Import Buffer Compression File...", self.import_buffer_file,
          "Load the camera's buffer compression file into the image buffers in memory")
        a("play.delete_buffer_files", "Delete Buffer Compression Files...", self.delete_buffer_files,
          "Free the image buffers and delete the buffer compression files they were read from")
        a("window.hotkeys", "&Hotkeys...", self.open_hotkeys)
        a("window.layout_save", "Save Layout As...", self.save_layout_as)
        a("window.layout_delete", "Delete or Reset Layout", self.delete_layout)
        a("env.configure", "Configure...", self.configure_environments,
          "Add, delete, load and save environments; choose the one RexJaw starts in")
        a("env.basic", "Reset to Defaults", self.reset_environment,
          "Put every panel of this environment back in its standard place")
        a("frames.calc_start", "Set Calc Range Start Here", lambda: self._calc_range_frame("start"),
          "The solve (calc) range starts at the current frame")
        a("frames.calc_end", "Set Calc Range End Here", lambda: self._calc_range_frame("end"),
          "The solve (calc) range ends at the current frame")
        a("frames.jump_start", "Jump to Calc Range Start", lambda: self._calc_range_frame("jump_start"))
        a("frames.jump_end", "Jump to Calc Range End", lambda: self._calc_range_frame("jump_end"))
        a("frames.calc_whole", "Calc Whole Shot", lambda: self._calc_range_frame("whole"),
          "The solve (calc) range is the whole shot again")
        a("camera.next", "Set Next Camera", lambda: self._next_camera("all"),
          "Show the next camera of the project", default="=")
        a("camera.next_enabled", "Set Next Enabled Camera", lambda: self._next_camera("enabled"),
          "Show the next enabled camera of the project")
        a("camera.next_sequence", "Set Next Sequence Camera", lambda: self._next_camera("sequence"),
          "Show the next sequence camera of the project", default="Return")
        a("maya.push_scene", "Push Scene to Maya Now", self.push_scene_to_maya,
          "Write the Maya ASCII (.ma) export next to the project file")
        a("python.camera_diff", "Display Camera Differences...", lambda: None, "Not in RexJaw yet")
        self.reg["python.camera_diff"].setEnabled(False)
        a("python.gui_editor", "Python GUI Editor...", lambda: None, "Not in RexJaw yet")
        self.reg["python.gui_editor"].setEnabled(False)
        from rexjaw.ui.view3d.panes import LAYOUT_LABELS

        for lay_name, label in LAYOUT_LABELS.items():
            a(f"config.views_{lay_name}", label,
              lambda n=lay_name: self.view_area.set_layout(n) if self.view_area is not None else None,
              f"The view area shows: {label.lower()}")
        a("view.image_controls", "Image Controls Enabled", self._toggle_image_controls,
          "Show the plate with or without the image controls", default="I")
        self.reg["view.image_controls"].setCheckable(True)
        self.reg["view.image_controls"].setChecked(True)
        self.image_controls.bind_switch(self.reg["view.image_controls"])
        a("python.command_help", "Python Command Help...", self._python_help,
          "RexJaw's Python API (rexjaw.api) reference")
        a("attrs.close", "Close", self.dock_attrs.close, "Hide the Attribute Editor panel")
        for aid, text, key, target in WINDOWS:
            a(f"window.{aid}", text, lambda t=target: self._show_window(t), f"Open the {text}", default=key)
        # F over the image: Full Frame (3DE); F over the Curve Editor is View All (rexjaw.ui.actions)
        for aid, key in (("play.first", "Z"), ("play.last", "X"), ("play.next", "V"), ("play.prev", "B"),
                         ("view.fit", "F")):
            self.reg.alias(aid, key)
        self.browser.context_actions = [
            self.reg["create.point"], None,
            self.reg["create.camera"], self.reg["create.lens"],
            self.reg["create.group_camera"], self.reg["create.group_object"],
            self.reg["create.group_mocap"], None,
            self.reg["edit.delete"],
        ]
        from rexjaw.ui import browser_menus

        self.browser.context_menu_builder = lambda node, parent=None: browser_menus.object_context_menu(
            self, node, parent
        )

    def _build_menus(self) -> None:
        """The main menus, along the bottom as in 3DEqualizer:

            RexJaw  Windows  Environments  Options  Playback  Special Frames  Calc  Python  Config  Adjustment

        The project menu sits where 3DE has its logo. What 3DE keeps in the
        menus of its panels (Edit, View, Tracking, Lens, 3D Models) are menus
        of their own here too (``edit_menu`` ...), shown in the headers of the
        views and panels (rexjaw.ui.pane_menus, ViewArea.menus_for)."""
        mb = self.main_menu
        m = mb.addMenu("Re&xJaw")
        self.file_menu = m
        for aid in ("file.new", "file.open"):
            m.addAction(self.reg[aid])
        self.recent_menu = m.addMenu("Open Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        for aid in ("file.save", "file.save_as"):
            m.addAction(self.reg[aid])
        m.addSeparator()
        m.addAction(self.reg["file.import_footage"])
        self.import_menu = m.addMenu("Import")
        self.export_menu = m.addMenu("Export Project")
        self._file_tail = m.addSeparator()        # Render goes in front of this one
        for aid in ("edit.undo", "edit.redo"):
            m.addAction(self.reg[aid])
        m.addSeparator()
        m.addAction(self.reg["file.about"])
        m.addAction(self.reg["file.quit"])

        # menus of the panels and views (not on the bar)
        self.edit_menu = QMenu("Edit", self)
        for aid in ("edit.undo", "edit.redo"):
            self.edit_menu.addAction(self.reg[aid])
        self.edit_menu.addSeparator()
        self.edit_menu.addAction(self.reg["edit.select_all"])
        self.edit_menu.addAction(self.reg["edit.deselect_all"])
        self.edit_menu.addAction(self.reg["edit.invert_selection"])
        self.edit_menu.addSeparator()
        self.edit_menu.addAction(self.reg["edit.delete"])
        self.camera_menu = QMenu("Camera", self)
        add = self.camera_menu.addMenu("Add New")
        add.addAction(self.reg["create.camera"])
        add.addAction(self.reg["create.reference"])
        self.group_menu = QMenu("Point Group", self)
        add = self.group_menu.addMenu("Add New")
        for aid in ("create.group_camera", "create.group_object", "create.group_mocap"):
            add.addAction(self.reg[aid])
        self.group_menu.addAction(self.reg["create.point"])
        self.lens_menu = QMenu("Lens", self)
        self.lens_menu.addMenu("Add New").addAction(self.reg["create.lens"])
        self.track_menu = QMenu("Tracking", self)
        self.track_menu.menuAction().setProperty("orange", True)     # 3DE's Manual Tracking pane
        self.view_menu = QMenu("View", self)
        for aid in ("view.fullscreen", "view.fit", "view.one_to_one", "view.safe_areas", "view.image_controls"):
            self.view_menu.addAction(self.reg[aid])
        self.scene_menu = QMenu("3D Models", self)

        m = mb.addMenu("&Windows")
        self.window_menu = m
        for aid, *_rest in WINDOWS:
            if aid in ("attribute_editor", "new_window", "point_browser"):
                m.addSeparator()
            m.addAction(self.reg[f"window.{aid}"])
        self.panels_menu = m.addMenu("Panels")
        for d in self.docks:
            self.panels_menu.addAction(d.toggleViewAction())

        self.env_menu = mb.addMenu("Env&ironments")
        self.env_menu.addAction(self.reg["env.configure"])
        self.env_menu.addAction(self.reg["env.basic"])
        self.env_menu.addSeparator()

        m = mb.addMenu("&Options")
        self.options_menu = m
        m.addAction(self.reg["edit.preferences"])
        m.addAction(self.reg["options.restore_shortcuts"])
        m.addAction(self.reg["options.reload_toggles"])
        m.addAction(self.reg["options.save_window_layout"])
        m.addSeparator()
        m.addAction(self.reg["window.hotkeys"])
        self.layout_menu = m.addMenu("Layouts")
        self.layout_menu.aboutToShow.connect(self._fill_layout_menu)
        m.addAction(self.reg["window.layout_save"])
        m.addAction(self.reg["window.layout_delete"])

        m = mb.addMenu("Pla&yback")
        self.playback_menu = m
        for aid in ("play.import_buffer", "play.export_buffer", "play.clear_buffer", "play.clear_render_cache"):
            m.addAction(self.reg[aid])
        m.addSeparator()
        from rexjaw.ui.menu_look import orange

        self.playback_bar.fill_menu(m)
        for a in (self.playback_bar.a_range, self.playback_bar.a_reset_range):
            orange(a)
        m.addAction(self.reg["play.buffer"])
        m.addAction(self.reg["play.delete_buffer_files"])
        m.addSeparator()
        for aid in ("play.toggle", "play.backward", "play.next", "play.prev", "play.first", "play.last",
                    "play.next.2", "play.prev.2", "play.first.2", "play.last.2"):
            m.addAction(self.reg[aid])
        m.addSeparator()
        self.playback_bar.fill_proxy_menu(m)

        m = mb.addMenu("Special &Frames")
        self.frames_menu = m
        for aid in ("frames.root_a", "frames.root_b", "frames.jump_root_a", "frames.jump_root_b"):
            m.addAction(self.reg[aid])
        m.addSeparator()
        m.addAction(self.reg["frames.root_clear"])

        self.solve_menu = mb.addMenu("C&alc")
        self.tools_menu = mb.addMenu("Pytho&n")
        self.tools_menu.addAction(self.reg["camera.next"])
        self.tools_menu.addSeparator()

        from rexjaw.ui import pane_config

        self.config_menu = pane_config.build_config_menu(self, None, separate=False, include_push=False, parent=mb)
        mb.addMenu(self.config_menu)
        self.view_config_menu = pane_config.build_config_menu(self, None, separate=False, include_push=True, parent=self)

        self.adjust_menu = mb.addMenu("A&djustment")
        self.adjust_menu.menuAction().setProperty("orange", True)

        self.maya_bridge_menu = mb.addMenu("Maya Bridge")
        self.maya_bridge_menu.menuAction().setProperty("orange", True)
        self.maya_bridge_menu.addAction(self.reg["maya.push_scene"])

    def _shape_menus(self) -> None:
        """The Calc, Python and Adjustment menus in 3DE's order, once every
        extension has added its entries. Entries 3DE runs as scripts are orange;
        entries of user extensions nobody placed go at the end."""
        from rexjaw.ui.menu_look import orange

        def rebuild(menu, layout):
            have = {a.objectName(): a for a in menu.actions() if a.objectName()}
            subs = [a for a in menu.actions() if a.menu() is not None and not a.objectName()]
            for a in menu.actions():                  # (clear() would delete the submenus)
                menu.removeAction(a)
                if a.isSeparator():
                    a.deleteLater()
            used = set()
            for item in layout:
                if item is None:
                    menu.addSeparator()
                elif isinstance(item, tuple):           # (submenu title, [ids])
                    title, ids = item
                    sub = menu.addMenu(title)
                    for aid in ids:
                        act = self.reg.actions.get(aid)
                        if act is not None:
                            sub.addAction(act)
                            used.add(aid)
                else:
                    aid, is_orange = (item[1:], True) if item.startswith("*") else (item, False)
                    act = have.get(aid) or self.reg.actions.get(aid)
                    if act is not None:
                        menu.addAction(act)
                        orange(act, is_orange)
                        used.add(aid)
            rest = [a for aid, a in have.items() if aid not in used]
            if rest or subs:
                menu.addSeparator()
                for a in rest:
                    menu.addAction(a)
                for a in subs:
                    menu.addAction(a)

        for aid, text in (("solve.run", "Calc All From Scratch..."), ("solve.refine", "Finetune All Objects..."),
                          ("solve.filter_all", "Filter All Curves..."),
                          ("solve.find_outliers", "Find Badly Tracked Points..."),
                          ("track.next_point", "Select Next Point"), ("track.prev_point", "Select Previous Point")):
            if aid in self.reg.actions:
                self.reg[aid].setText(text)
        rebuild(self.solve_menu, [
            "solve.run", "solve.refine", "solve.filter_all", "solve.find_outliers",
            ("Frame Range Calculation", ["frames.calc_start", "frames.calc_end", "frames.jump_start",
                                         "frames.jump_end", "frames.calc_whole", "solve.current_frame"]),
            None, "solve.cancel",
            "*adjust.open", "*pivot.editor", "*pivot.solve_group", "*solve.add_constraint",
            "*solve.disable_outliers", "*calc.compare_3de", "*calc.restore_3de",
        ])
        con_proxy = QAction("Open Python Console...", self.tools_menu)
        con_proxy.setObjectName("python.open_console")
        con_proxy.setStatusTip(self.reg["window.python_console"].statusTip())
        con_proxy.triggered.connect(self.reg["window.python_console"].trigger)
        self.tools_menu.addAction(con_proxy)
        rebuild(self.tools_menu, [
            "pipeline.run_script", "python.rescan", None, "python.open_console", None,
            "*python.camera_diff", "*python.command_help", "*python.gui_editor",
            "*pipeline.script_editor", "*pipeline.script_db",
            "*track.next_point", "*track.prev_point",
            "*camera.next", "*camera.next_enabled", "*camera.next_sequence",
        ])
        for aid in sorted(a for a in self.reg.actions if a.startswith("adjust.")):
            self.adjust_menu.addAction(self.reg[aid])     # 3DE's Adjustment menu: all scripts
            orange(self.reg[aid])
        orange(self.reg["maya.push_scene"])
        mm = getattr(self, "main_menus", None)
        if mm is not None:
            mm.shape()            # 3DE's entries and scripts (extensions/windows_main_menus.py)

    def _build_toolbar(self) -> None:
        """The camera list, at the right end of the environment tabs. There is no
        tool bar: the menus and the button row under the view already have it all."""
        tb = self.env_bar.right
        self._layout_label = QLabel("Saved layout ")   # shown once the artist has saved a layout of their own
        self.layout_combo = QComboBox()
        self.layout_combo.setMinimumWidth(110)
        self.layout_combo.activated.connect(lambda _i: self.apply_layout(self.layout_combo.currentText()))
        self.camera_combo = QComboBox()
        self.camera_combo.setMinimumWidth(130)
        self.camera_combo.setToolTip("Camera shown in the views")
        self.camera_combo.activated.connect(lambda _i: self.set_active_camera(self.camera_combo.currentData() or ""))
        for w in (self._layout_label, self.layout_combo, self.camera_combo):
            tb.addWidget(w)
        self._layout_item = self.layout_combo

    def showEvent(self, e) -> None:
        from rexjaw.ui import theme as _th

        if self._look_placed != _th.variant:      # the look changed while this window was hidden
            self.apply_look()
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
            wheel_scrolls(widget)
        d = self._dock(title, name, holder)
        d.panel = widget  # the extension's own widget
        self.addDockWidget(area, d)
        self.docks.append(d)
        self.extension_docks[name] = (d, area, set(layouts))
        self.panels_menu.addAction(d.toggleViewAction())
        if getattr(self, "button_shortcuts", None) is not None:   # a panel added later
            self.button_shortcuts.watch(d)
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
        """Panels of one environment, as 3DE lays it out (see rexjaw.ui.environments):
        a full-height column on the left, panels across the top over the views and
        the right column, a right column, rows under the views. Panels in one row
        of a column are stacked, each with its own header; RexJaw's extra panels
        share a place as tabs."""
        env = BY_NAME.get(name) or BY_NAME["Tracking"]
        docks = {d.objectName(): d for d in self.docks}
        for d in self.docks:
            d.setFloating(False)
            d.hide()
        # 3DE's Lineup runs its top row (Timeline, Curve Editors) over the left column too
        self.setCorner(Qt.TopLeftCorner, Qt.TopDockWidgetArea if env.top_full else Qt.LeftDockWidgetArea)
        self.setCorner(Qt.TopRightCorner, Qt.RightDockWidgetArea if env.right_full else Qt.TopDockWidgetArea)
        L, R, T, B = (Qt.LeftDockWidgetArea, Qt.RightDockWidgetArea, Qt.TopDockWidgetArea,
                      Qt.BottomDockWidgetArea)

        def extra(area):      # panels of user extensions
            return [n for n, (_d, ar, lay) in self.extension_docks.items()
                    if ar == area and n not in ALL_DOCKS and name in lay]

        right_rows = list(env.right)
        more = extra(R)
        if more:
            if right_rows:
                first = right_rows[0]
                right_rows[0] = (*((first,) if isinstance(first, str) else first), *more)
            else:
                right_rows = [tuple(more)]
        bottom_rows = [*env.bottom, *((tuple(extra(B)),) if extra(B) else ())]

        placed: list[QDockWidget] = []
        groups: list[list[QDockWidget]] = []

        def column(area, rows, orient):
            """The first panel of each row, split off the one before it (tabs
            come after every split: a panel in a tab cannot be split)."""
            heads = []
            for row in rows:
                group = [docks[n] for n in ((row,) if isinstance(row, str) else row) if n in docks]
                if not group:
                    continue
                head = group[0]
                self.addDockWidget(area, head, orient)
                if heads:
                    self.splitDockWidget(heads[-1], head, orient)
                head.show()
                heads.append(head)
                groups.append(group)
                placed.extend(group)
            return heads

        left = column(L, env.left, Qt.Vertical)
        top = column(T, env.top, Qt.Horizontal)
        right = column(R, right_rows, Qt.Vertical)
        bottom = column(B, bottom_rows, Qt.Vertical)
        for group in groups:                   # panels sharing a place: tabs, env.front or the first in front
            for d in group[1:]:
                self.tabifyDockWidget(group[0], d)
                d.show()
            next((d for d in group if d.objectName() == env.front), group[0]).raise_()

        # sizes: 3DE gives the side columns a fifth of the width each
        w = max(self.width(), 1200)
        h = max(self.height(), 800)
        if left:
            self.resizeDocks([left[0]], [int(w * (0.74 if name == "Motion Curves" else 0.2))], Qt.Horizontal)
            if len(left) > 1:
                self.resizeDocks(left, [int(h / len(left))] * len(left), Qt.Vertical)
        if right:
            self.resizeDocks([right[0]], [int(w * 0.23)], Qt.Horizontal)
            if len(right) > 1:
                self.resizeDocks(right, [int(h * 0.6), int(h * 0.3)][:len(right)], Qt.Vertical)
        if top:
            self.resizeDocks([top[0]], [int(h * (0.3 if name == "Lens" else 0.25))], Qt.Vertical)
            if len(top) > 1:
                self.resizeDocks(top, [int(w / len(top))] * len(top), Qt.Horizontal)
        if bottom:
            share = 0.12 if bottom[0].objectName() == "dock.track_strip" else 0.3 if name in ("Solving", "Curves") else 0.45
            if len(bottom) > 1:
                self.resizeDocks(bottom, [int(h / len(bottom))] * len(bottom), Qt.Vertical)
            else:
                self.resizeDocks([bottom[0]], [int(h * share)], Qt.Vertical)
        if env.graph and getattr(self, "curves", None) is not None:
            g = self.curves.graph
            i = g.mode.findData(env.graph)
            if i >= 0 and g.mode.currentIndex() != i:
                g.mode.setCurrentIndex(i)
        QTimer.singleShot(0, self, self._unclip_dock_tabs)

    def _set_environment_views(self, name: str) -> None:
        env = BY_NAME.get(name)
        if env is None or self.view_area is None:
            return
        area = self.view_area
        for pane, kind in zip([area.panes[i] for i in {"single": (0,), "side": (0, 1), "stacked": (0, 2),
                                                       "quad": (0, 1, 2, 3)}[env.split]], env.panes):
            pane.kind = kind
        area.active = 0
        area.set_layout(env.split)

    def _show_environment(self, name: str) -> None:
        """Light the environment's button and show its button row."""
        self.environment = name
        self.env_bar.set_current(name)
        if self.view_area is not None:
            self.view_area.title_2d = PLATE_TITLES.get(name, "Manual Tracking")
            env = BY_NAME.get(name)
            self.view_area.titles = dict(env.titles) if env is not None else {}
            self.view_area.menu_version += 1          # the Lineup view has its own Calc menu
            self.view_area.refresh_headers()
        if getattr(self, "viewport", None) is not None:
            self.viewport.update()   # the Lineup environment draws the 3D grid over the plate
        self.environment_changed.emit(name)
        if name in BY_NAME:
            # 3DE's Overview environment has no frame deck, only the main menus
            if getattr(self, "playback_bar", None) is not None:
                self.playback_bar.setVisible(BY_NAME[name].deck)
            self.control_bar.set_environment(BY_NAME[name])
            self.control_bar.setVisible(bool(BY_NAME[name].buttons or BY_NAME[name].more))   # 3DE: no button row
            if self.view_area is not None:
                from rexjaw.ui.environments import EdgeColumns

                if getattr(self, "edges", None) is None:
                    self.edges = EdgeColumns(self, self.view_area)
                env = BY_NAME[name]
                target = self.viewport if env.panes and env.panes[0] == "2d" else self.view_area.active_pane()
                self.edges.set_environment(env, target)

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
                tb.setDrawBase(False)
        # a tab already names its panel: no second title under it
        for d in self.docks:
            d.titleBarWidget().set_compact(bool(self.tabifiedDockWidgets(d)) and not d.isFloating())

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
        self.buffers.project_dir = str(Path(s.path).parent) if s.path else ""
        self._refresh_status()
        self._refresh_camera_combo()
        self._sync_camera()

    def _refresh_status(self) -> None:
        """The status line, worded as 3DE's:
        Project: "shot" (MODIFIED), Camera: "cam", Point Group: "grp" - Frame: "plate.1001.exr" [MAIN] - [...]"""
        s = self.session
        proj = f'"{s.path.stem}"' if s.path else "<unnamed>"
        if s.dirty:
            proj += " (MODIFIED)"
        cam = self.active_camera()
        parts = [f"Project: {proj}", f'Camera: "{cam.name}"' if cam else "Camera: <none>"]
        grp = None
        if cam is not None:
            grp = next((g for g in s.project.groups if g.camera_id == cam.id), None)
        parts.append(f'Point Group: "{grp.name}"' if grp else "Point Group: <none>")
        text = ", ".join(parts)
        frame = "<undefined>"
        if cam is not None and cam.footage:
            pi = self.plates.plate(cam.footage)
            path = pi.sequence.path(self.playback.frame) if pi is not None else None
            if path:
                frame = f'"{Path(path).name}"'
        text += f"  -  Frame: {frame}"
        if cam is not None:
            from rexjaw.core.scene import NO_FRAME

            cur_f = int(self.playback.frame)
            rf = [l for l, v in (("A", getattr(cam, "rootframe_a", NO_FRAME)),
                                 ("B", getattr(cam, "rootframe_b", NO_FRAME))) if v == cur_f]
            text += f"  [{'MAIN' if cam.kind != 'reference' else 'REF'}]"
            if rf:                                   # 3DE: after [MAIN]
                text += f"  (ROOTFRAME {''.join(rf)})"
        self.status_line.setText(text)

    def _apply_prefs(self) -> None:
        if self.prefs.autosave_enabled:
            self.autosave_timer.start(self.prefs.autosave_minutes * 60_000)
        else:
            self.autosave_timer.stop()
        new = self.prefs.buffer_settings()
        if new != self.buffers.settings:
            # another store, quality or mode: reopen the buffer files lazily
            self.buffers.close()
            self.buffers.settings = new
            self._lut_key = None
            cam = self.active_camera()
            if cam is not None:
                self._update_lut(cam)
        self.plates.cache.set_limit(self._decoded_mb() * 1024 * 1024)
        self.viewport.wheel_zoom = float(self.prefs.wheel_zoom)
        self.viewport.wheel_invert = bool(self.prefs.wheel_invert)
        _show_tool_tips(bool(self.prefs.tooltips))
        self._apply_look_prefs()
        if getattr(self, "view3d", None) is not None:       # heavy model display limit
            self.view3d.changed.emit()
        self.viewport.update()

    def _apply_look_prefs(self) -> None:
        """Preferences: File Paths, Look And Feel, display units, anaglyph."""
        from PySide6.QtGui import QColor, QPalette

        from rexjaw.ui import start_dirs as SD
        from rexjaw.ui import theme as _th

        pf = self.prefs
        SD.DIRS.update(projects=pf.path_projects, images=pf.path_images, python=pf.path_python, objs=pf.path_objs)
        SD.TEXTEDITOR["command"] = pf.texteditor
        # a new window was built with the shared values; after that each remembers what it shows
        collapse_changed = getattr(self, "_shown_collapse", SD.FLAGS.get("collapse_menus")) != pf.collapse_menus
        self._shown_collapse = pf.collapse_menus
        if getattr(self, "toast", None) is not None:
            self.toast.enabled = bool(pf.hint_popups)
        SD.FLAGS.update(collapse_menus=pf.collapse_menus, auto_close_progress=pf.auto_close_progress,
                        latest_scripts_only=pf.latest_scripts_only, switch_attr_tab=pf.switch_attr_tab)
        units = {"filmback": pf.filmback_units, "focal": pf.focal_units, "focus": pf.focus_units}
        units_changed = getattr(self, "_shown_units", SD.UNITS) != units
        self._shown_units = units
        SD.UNITS.update(units)
        SD.NUMBERS["anaglyph_correction"] = float(pf.anaglyph_correction)
        app = QApplication.instance()
        if app is not None:
            pal, base, view_bg, view3d_bg = _th.base_look(app)      # of the look now on, also after a switch
            f = app.font()
            f.setPointSizeF(float(pf.widget_size) if pf.widget_size > 0 else base)
            if f != app.font():
                with collector_held():
                    app.setFont(f)
            if pf.brightness:
                for role in (QPalette.Window, QPalette.Base, QPalette.Button, QPalette.AlternateBase):
                    c = pal.color(role)
                    pal.setColor(role, c.lighter(100 + pf.brightness) if pf.brightness > 0
                                 else c.darker(100 - pf.brightness))
            if pal != app.palette():
                with collector_held():
                    app.setPalette(pal)
            if pf.display_bg and QColor(pf.display_bg).isValid():
                _th.VIEW_BG = _th.VIEW3D_BG = pf.display_bg
            else:
                _th.VIEW_BG, _th.VIEW3D_BG = view_bg, view3d_bg
        for d in self.findChildren(QDockWidget):
            self._dock_opacity(d)
        if collapse_changed and getattr(self, "view_area", None) is not None:
            self.view_area.menu_version = getattr(self.view_area, "menu_version", 0) + 1
            self.view_area.refresh_headers()
        if units_changed and getattr(self, "attrs", None) is not None:
            self.attrs._build()
        self.viewport.set_legacy(bool(pf.legacy_gl))            # Use Legacy OpenGL Image Rendering
        self._apply_network()

    def _apply_network(self) -> None:
        """Preferences > Network Calculation: where solves run; this RexJaw as a calculation node."""
        from rexjaw.core import netcalc

        if self._is_extra:                  # the first window serves; two would share one port
            return
        pf = self.prefs
        netcalc.CLIENT.update(enabled=bool(pf.net_allow), mode=pf.net_mode, host=pf.net_host, port=int(pf.net_port))
        want = (int(pf.net_port), tuple(tuple(r) for r in (pf.net_ranges or []))) \
            if pf.net_allow and pf.net_mode == "node" else None
        node = getattr(self, "_calc_node", None)
        if node is not None and getattr(self, "_calc_node_key", None) != want:
            node.stop()
            self._calc_node = node = None
        if want is not None and node is None:
            try:
                self._calc_node = netcalc.CalcNode(want[0], want[1])
                self._calc_node_key = want
            except OSError as exc:
                log.warning("network calculation node could not listen on port %s: %s", want[0], exc)

    def _dock_opacity(self, dock) -> None:
        t = int(getattr(self.prefs, "transparency", 0))
        dock.setWindowOpacity(1.0 - t / 100.0 if dock.isFloating() else 1.0)
        if not dock.property("rjOpacityHooked"):
            dock.setProperty("rjOpacityHooked", True)
            dock.topLevelChanged.connect(lambda _f, d=dock: self._dock_opacity(d))

    def _decoded_mb(self) -> int:
        """Budget of decoded frames: the frame cache size, held to a playback /
        tracking window when the image buffers keep the plate."""
        from rexjaw.core.resources import safe_cache_mb

        if getattr(self.prefs, "auto_ram", False):                       # Autom. Determine Ram
            from rexjaw.core.resources import total_ram_mb

            mb = safe_cache_mb(max(1024, int((total_ram_mb() or 16384) * 0.4)))
        else:
            mb = safe_cache_mb(self.prefs.cache_mb)
        return min(mb, _DECODED_MB_WITH_BUFFERS) if self.prefs.buffer_enabled else mb

    def _buffer_colour(self, cam: Camera) -> tuple[str, object]:
        """(colour key, DisplayLUT) baked into a camera's image buffers: its
        input colour space to the current display / view (3DE's 8 bit colour
        conversion). Called from reader threads too."""
        if self.colors is None:
            return "none", None
        space = cam.input_colorspace or self.colors.default_input(cam.footage or "x.exr")
        key = (str(self.colors.config_path), space, self.display, self.view)
        with self._colour_lock:
            hit = self._colour_keys.get(key)
            if hit is None:
                try:
                    lut = self.colors.display_lut(space, self.display, self.view)
                except Exception as exc:  # broken transform: buffer the plain values
                    log.error("Colour transform %s -> %s / %s failed: %s", space, self.display, self.view, exc)
                    lut = None
                hit = self._colour_keys[key] = (hashlib.sha1("|".join(key).encode("utf-8")).hexdigest()[:10], lut)
            return hit

    def _windows(self) -> list["MainWindow"]:
        """The windows of this RexJaw, which share one project: the first one and all opened from it."""
        top = self
        while top._parent_window is not None:
            top = top._parent_window
        found, todo = [], [top]
        while todo:
            w = todo.pop()
            found.append(w)
            todo += w._extra_windows
        return found

    def finish_typing(self) -> None:
        """What is typed and not entered yet counts, whatever comes next: a save, the
        question about unsaved changes, an action. Buttons and hotkeys take no focus,
        so the box would not notice."""
        for w in self._windows():
            w.attrs.finish_typing()
            box = w.focusWidget()
            if isinstance(box, (QLineEdit, QAbstractSpinBox)) and not w.attrs.isAncestorOf(box):
                if not isinstance(box, QLineEdit):
                    box.interpretText()
                box.editingFinished.emit()

    def _autosave_tick(self) -> None:
        self.attrs.commit_notes()          # the other boxes may hold half a number
        # The revision counts every change. (The number of undo steps does not: it
        # stays the same after an undo and another edit, and at the undo limit.)
        if self.autosave is None or not self.session.dirty or self.session.revision == self._autosaved_revision:
            return
        if self.autosave_now():
            self.statusBar().showMessage("Autosaved", 3000)

    def autosave_now(self) -> bool:
        """Write the recovery copy of the project; False when that failed."""
        if self.autosave is None:
            return False
        try:
            self.autosave.write(self.session.project, str(self.session.path or ""))
        except Exception as exc:  # a project that cannot be written must be heard of at once
            log.error("Autosave failed: %s: %s", type(exc).__name__, exc)
            self.statusBar().showMessage(f"Autosave failed: {exc}", 15000)
            return False
        self._autosaved_revision = self.session.revision
        return True

    # --------------------------------------------------------- active camera

    def _current_of_kind(self, kind: str) -> str | None:
        """What an Attribute Editor tab shows before anything of its kind was
        selected: the project, the current camera, its lens, its point group."""
        proj, cam = self.session.project, self.active_camera()
        if kind == "project":
            return proj.id
        if cam is None:
            return None
        if kind == "camera":
            return cam.id
        if kind == "lens":
            return cam.lens_id or None
        if kind == "group":
            if self.group_id and any(g.id == self.group_id for g in proj.groups):
                return self.group_id
            g = next((g for g in proj.groups if g.camera_id == cam.id), None)
            return g.id if g else None
        return None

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
        self.browser.rebuild()                 # the current camera is written in yellow
        self.active_camera_changed.emit(camera_id)

    def set_active_group(self, group_id: str) -> None:
        if group_id == self.group_id:
            return
        self.group_id = group_id
        self.browser.rebuild()
        ctl = getattr(self, "track", None)
        if ctl is not None and getattr(ctl, "points_panel", None) is not None:
            ctl.points_panel.refresh()

    def ensure_camera(self) -> str:
        """Active camera id, creating a lens and camera first if the project has none."""
        cam = self.active_camera()
        if cam is not None:
            return cam.id
        s = self.session
        lens = s.project.lenses[0] if s.project.lenses else s.add_lens(model=DEFAULT_LENS_MODEL)
        cam = s.add_camera(lens_id=lens.id)
        self.set_active_camera(cam.id)
        return cam.id

    def open_dock(self, d: QDockWidget) -> None:
        """Show a panel. One the environment's layout does not place (it is in no
        dock area) opens as its own window over the middle of RexJaw; shown in
        place it would sit, unmanaged, on top of the panels in the top-left corner."""
        if not d.isFloating() and self.dockWidgetArea(d) == Qt.NoDockWidgetArea:
            d.setFloating(True)
            hint = d.sizeHint()
            w = min(max(hint.width(), 420), int(self.width() * 0.6))
            h = min(max(hint.height(), 360), int(self.height() * 0.7))
            c = self.geometry().center()
            d.setGeometry(c.x() - w // 2, c.y() - h // 2, w, h)
        d.show()
        d.raise_()
        if d.isFloating():
            d.activateWindow()

    def import_footage(self) -> None:
        self.open_dock(self.dock_footage)
        self.footage.browse()

    def _browse_footage(self, camera_id: str) -> None:
        """Browse... beside the camera's footage in the Attribute Editor."""
        self.set_active_camera(camera_id)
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

    def _selection_action(self, kind: str) -> None:
        from rexjaw.ui import actions

        scope_map = {
            "curves": f"ce.{ 'select_all' if kind == 'select_all' else 'deselect_all' if kind == 'deselect_all' else 'invert_selection' }",
            "deviation": f"devb.{kind}",
            "timeline": f"tl.{kind}",
            "3d": f"view3d.{kind}",
            "image": f"mt.{kind}",
            "points": f"ptb.{kind}",
            "browser": f"ob.{kind}",
        }
        scopes = actions.scopes_under_mouse() or actions.scopes_of(QApplication.focusWidget())
        for s in scopes:
            aid = scope_map.get(s)
            if aid and aid in self.reg.actions:
                self.reg.actions[aid].trigger()
                return
        fn = getattr(self.browser, kind, None)
        if callable(fn):
            fn()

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
        self.playback.frame_step = max(1, int(getattr(cam, "frame_step", 1)))
        base = int(getattr(cam, "frame_number_base", 0))
        fb = self.playback_bar.frame_box
        off = base - cam.first_frame if base else 0
        if fb.offset != off:
            fb.offset = off
            fb.setValue(fb.value())
            fb.lineEdit().setText(fb.textFromValue(fb.value()))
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
        if getattr(self, "_filled_footage", None) != (cam.id, cam.footage):
            self._filled_footage = (cam.id, cam.footage)
            self._fill_paused = False
        self._update_lut(cam)
        self._set_view_controls(self.image_controls.values())
        self._show_frame(self.playback.frame)

    def _update_lut(self, cam: Camera) -> None:
        if self.colors is None:
            return
        space = cam.input_colorspace or self.colors.default_input(cam.footage or "x.exr")
        buffered = self.plates.buffering()
        key = (space, self.display, self.view, buffered)
        if key == self._lut_key:
            return
        try:
            # buffered frames have the transform baked in already
            self.viewport.set_lut(None if buffered else self.colors.display_lut(space, self.display, self.view))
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

    def _proxy_for(self, cam) -> int:
        """Display proxy: the playback bar's, or the camera's Proxy Footage
        (Attribute Editor) when that is coarser."""
        f = self.playback_bar.proxy_factor
        own = {"1:2": 2, "1:4": 4, "1:8": 8}.get(getattr(cam, "proxy", "off"), 1) if cam is not None else 1
        hook = getattr(self, "proxy_hook", None)          # Overview > Cache Resolution
        return max(int(f), own, int(hook()) if hook is not None else 1)

    def _key(self, frame: int):
        cam = self.active_camera()
        return None if cam is None else self.plates.key(cam, frame, self._proxy_for(cam))

    def _frame_is_ready(self, frame: int) -> bool:
        k = self._key(frame)
        return k is None or self.plates.cache.contains(k) or not self.plates.plate(k.pattern).sequence.has(frame)

    def _on_drag_state(self, dragging: bool) -> None:
        self._dragging_slider = bool(dragging)
        if not dragging:
            self._show_frame(self.playback.frame)

    def _show_frame(self, frame: int) -> None:
        cam = self.active_camera()
        if cam is None or not cam.footage:
            self.viewport.set_image(None, frame)
            return
        if getattr(self, "_dragging_slider", False):
            act = self.reg.actions.get("mt.images_dragging")
            if act is not None and not act.isChecked():
                self.viewport.set_image(None, frame)
                return
        proxy = self._proxy_for(cam)
        k = self.plates.key(cam, frame, proxy)
        if k is None:
            self.viewport.message = f"Footage not found: {cam.footage}"
            self.viewport.set_image(None, frame)
            return
        img = self.plates.cache.get(k)
        hook = getattr(self, "anaglyph_hook", None)
        if img is not None and hook is not None:
            img = hook(cam, frame, proxy, img)            # Overview > Anaglyph Stereoscopic Rendering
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
        """Read ahead at once on a frame change; _fill_cache loads the rest."""
        if self._fill_paused and not self.playback.playing:
            return
        n = min(int(max(8, cam.fps * _PREFETCH_SECONDS)), self.plates.capacity(cam, proxy))
        self.plates.prefetch(cam, self._wanted_frames(n), proxy, self._max_pending())

    def _max_pending(self) -> int:
        """Loads queued at once: enough to keep every reader busy, few enough
        that a jump on the timeline is served quickly."""
        return max(16, 2 * self.plates.cache.workers)

    def _wanted_frames(self, n: int) -> list[int]:
        """Up to n frames of the playback range, most useful first: three ahead
        of the playhead (in the play direction) for each one behind it."""
        first, last, cur = self.playback.first, self.playback.last, self.playback.frame
        count = last - first + 1
        d = self.playback.direction or 1
        out, ahead, behind = [cur], 1, 1
        while len(out) < min(n, count):
            if len(out) % 4:
                out.append(first + (cur - first + d * ahead) % count)
                ahead += 1
            else:
                out.append(first + (cur - first - d * behind) % count)
                behind += 1
        return out

    def _fill_cache(self) -> None:
        cam = self.active_camera()
        if cam is None or not cam.footage or self._fill_paused or not self.isVisible():
            return
        proxy = self._proxy_for(cam)
        if self.plates.buffering():
            # the whole range into the image buffers (decoded once, kept compressed),
            # decoded frames only around the playhead
            n = self.plates.buffer_capacity(cam, proxy)
            if n:
                self.plates.buffer_frames(cam, self._wanted_frames(n), proxy, self._max_pending())
            n = min(int(max(8, cam.fps * _PREFETCH_SECONDS)), self.plates.capacity(cam, proxy))
        else:
            n = self.plates.capacity(cam, proxy)
        if n:
            self.plates.prefetch(cam, self._wanted_frames(n), proxy, self._max_pending())

    # ------------------------------------------------------- image buffers

    def export_buffer_file(self) -> None:
        cam = self.active_camera()
        if cam is None or not cam.footage:
            self.statusBar().showMessage("Export Buffer Compression File: the camera has no footage", 5000)
            return
        if not self.plates.buffering():
            self.statusBar().showMessage("Image buffers are off (Edit > Preferences > Image Cache)", 6000)
            return
        pi = self.plates.plate(cam.footage)
        if pi is None:
            return
        self._fill_paused = False
        proxy = self._proxy_for(cam)
        self.plates.buffer_frames(cam, list(pi.sequence.frames), proxy)
        k = self.plates.key(cam, pi.sequence.first, proxy)
        self.buffers.open_file(k, (pi.info.height // proxy, pi.info.width // proxy))
        self.statusBar().showMessage(f"Buffering {len(pi.sequence.frames)} frames into "
                                     f"{self.buffers.file_path(k) or 'memory'}", 8000)

    def import_buffer_file(self) -> None:
        cam = self.active_camera()
        pi = self.plates.plate(cam.footage) if cam is not None and cam.footage else None
        if pi is None or not self.plates.buffering():
            return
        proxy = self._proxy_for(cam)
        n = self.buffers.import_file(lambda f: self.plates.key(cam, f, proxy), pi.sequence.frames)
        self.statusBar().showMessage(f"Imported {n} buffered frames" + (
            "" if n else ": no buffer compression file for this camera yet (Export Buffer Compression File)"), 6000)

    def delete_buffer_files(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        if QMessageBox.question(self, "Delete Buffer Compression Files",
                                "Free the image buffers and delete the buffer compression files in use? "
                                "Plates are decoded again the next time they are shown.") != QMessageBox.Yes:
            return
        self._pause_fill()
        self.plates.clear_buffers(delete_files=True)
        self._show_frame(self.playback.frame)

    def buffer_status(self) -> str:
        """3DE-style "x % in use | y:1 compressed" of the image buffers."""
        b = self.buffers
        if not self.plates.buffering():
            return ""
        used, limit = b.bytes_used, b.max_bytes
        ratio = b.ratio()
        text = f"[{100.0 * used / max(1, limit):.2f} % in use"
        if b.settings.ssd_mode:
            text += " | SSD mode"
        elif ratio:
            text += f" | {ratio:.0f}:1 compressed"
        return text + "]"

    def _pause_fill(self) -> None:
        """After Clear cache, stay clear until Cache range or another plate."""
        self._fill_paused = True

    def _cache_range(self) -> None:
        self._fill_paused = False
        self._fill_cache()
        cam = self.active_camera()
        if cam is not None and cam.footage:
            self.statusBar().showMessage(f"Caching frames {self.playback.first}..{self.playback.last}...", 4000)
        else:
            self.statusBar().showMessage("Load Buffer: no footage loaded for this camera.", 4000)

    def _refresh_cache_views(self) -> None:
        cam = self.active_camera()
        if cam is not None and self.isVisible():
            cached = self.plates.cached_frames(cam, self._proxy_for(cam))
            self.playback_bar.strip.set_state(self.playback.first, self.playback.last, cached)
            pi = self.plates.plate(cam.footage)
            rng = range(self.playback.first, self.playback.last + 1)
            total = sum(1 for f in rng if pi.sequence.has(f)) if pi is not None else 0
            proxy = self._proxy_for(cam)
            fits = self.plates.buffer_capacity(cam, proxy) if self.plates.buffering() \
                else self.plates.capacity(cam, proxy)
            self.footage.set_cache_state(sum(1 for f in cached if f in rng), total, fits,
                                         self.plates.unreadable(cam, proxy))
        self.status_buffers.setText(self.buffer_status())

    def _pixel_readout(self, x: float, y: float, rgba) -> None:
        if rgba is None:
            self.status_pixel.setText("")
        else:
            vals = "  ".join(f"{v:.4f}" for v in rgba)
            self.status_pixel.setText(f"x {x:.1f}  y {y:.1f}   {vals}")

    def _set_view_controls(self, values: dict) -> None:
        """Image controls only change what is shown, so they can be switched off (I).
        With Manual Tracking's Apply ICtrls to Tracking Boxes Only the plate is
        shown as it is; the tracking boxes (zoom views, tracker) still use them."""
        mt = getattr(self, "manual_tracking", None)
        boxes_only = bool(getattr(getattr(mt, "o", None), "ictrl_boxes", False))
        cam = self.active_camera()
        own = getattr(cam, "ic_enabled", "on") != "off"          # the camera's Image Controls menu
        on = self.reg["view.image_controls"].isChecked() and not boxes_only and own
        self.viewport.set_controls(values if on else {})

    def _animated_controls(self, _f=None) -> None:
        """Image controls keyed over time (Image Controls Animation Tool)
        follow the frame."""
        from rexjaw.core import image_controls as IC

        cam = self.active_camera()
        if cam is not None and IC.animated(cam):
            self._set_view_controls(self.image_controls.values())

    def _toggle_image_controls(self) -> None:
        self._set_view_controls(self.image_controls.values())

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
        """Ask before the project makes way for another one or RexJaw ends. Also
        in a second window: it shows the same project (closing it asks nothing)."""
        self.finish_typing()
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
            clip = self.prefs.default_clip                       # Preferences: Default Clipping Planes
            if clip:
                for a in ("clip_near_lineup", "clip_near_3d"):
                    if hasattr(self.session.project, a) and clip[0] > 0:
                        setattr(self.session.project, a, float(clip[0]))
                for a in ("clip_far_lineup", "clip_far_3d"):
                    if hasattr(self.session.project, a) and clip[1] > 0:
                        setattr(self.session.project, a, float(clip[1]))
            self.session.undo_stack.set_clean()
            log.info("New project")

    def file_open(self, path: str | None = None) -> None:
        if not self._confirm_discard():
            return
        if not path:
            from rexjaw.ui.start_dirs import start

            path, _ = QFileDialog.getOpenFileName(self, "Open project", start("projects"), _FILTER_OPEN)
            if not path:
                return
        self.playback.stop()
        backup = "~" in Path(path).suffix            # shot.rjt~1
        try:
            if backup:
                self.session.adopt(load_project(path), None, dirty=True)
            else:
                self.session.open(path)
        except (OSError, ValueError, KeyError) as exc:
            QMessageBox.critical(self, "Could not open project", str(exc))
            log.error("Open failed: %s", exc)
            return
        if backup:                                   # never saved over the project by itself
            self.statusBar().showMessage(f"Backup {Path(path).name}: save it under a name to keep it", 15000)
            log.info("Opened the backup %s", path)
            return
        self._remember(path)
        log.info("Opened %s", path)

    def file_save(self) -> bool:
        if self.session.path is None:
            return self.file_save_as()
        return self._save_to(self.session.path)

    def file_save_as(self) -> bool:
        from rexjaw.ui.start_dirs import DIRS

        start = str(self.session.path or (Path(DIRS["projects"]) / f"{self.session.project.name}{EXTENSION}"
                                          if DIRS["projects"] else f"{self.session.project.name}{EXTENSION}"))
        path, _ = QFileDialog.getSaveFileName(self, "Save project", start, _FILTER)
        return bool(path) and self._save_to(Path(path))

    def _save_to(self, path: Path) -> bool:
        self.finish_typing()
        try:
            _keep_backups(Path(path), int(self.prefs.backups))
            saved = self.session.save(path)
        except Exception as exc:  # whatever it is: an artist must never believe the work is saved
            log.error("Save failed: %s: %s", type(exc).__name__, exc, exc_info=not isinstance(exc, OSError))
            QMessageBox.critical(self, "Could not save project",
                                 f"{exc}\n\nThe project is NOT saved. Try another folder with Save As.")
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
                node = s.add_lens(model=DEFAULT_LENS_MODEL)
            elif kind == "camera":
                lens = s.project.lenses[0] if s.project.lenses else s.add_lens(model=DEFAULT_LENS_MODEL)
                pf = self.prefs
                node = s.add_camera(lens_id=lens.id, kind=group_kind or "sequence", fps=float(pf.default_fps),
                                    first_frame=int(pf.default_first_frame),
                                    last_frame=int(pf.default_first_frame) + 99, filmback=pf.filmback())
                edits = [(node.id, a, v) for a, v in (("gamma_8bit", float(pf.default_gamma)),
                                                       ("softclip", float(pf.default_softclip)))
                         if hasattr(node, a) and getattr(node, a) != v]
                if edits:                                         # Preferences: Default Gamma / Softclip
                    s.set_attrs(edits, "Camera defaults")
                self.set_active_camera(node.id)
            elif kind == "group":
                cam_id = s.project.cameras[0].id if group_kind == "camera" and s.project.cameras else ""
                node = s.add_group(group_kind, camera_id=cam_id)
            else:
                group = self._target_group()
                if group is None:
                    QMessageBox.information(self, "No point group", "Create or select a point group first.")
                    return
                node = s.add_point(group.id)
                if self.prefs.compensate_luminance:              # Preferences: Compensate Luminance Default
                    from rexjaw.core.track import data as _D

                    s.batch("Point defaults", _D.set_point_settings_cmds(s.project, [node.id], luma=True))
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
        dlg.changed = self._apply_prefs_everywhere          # live, as in 3DE
        dlg.exec()
        dlg.apply()
        self._apply_prefs_everywhere()
        dlg.deleteLater()

    def _apply_prefs_everywhere(self) -> None:
        """The windows of one RexJaw share their preferences, whichever was used to change them."""
        for w in self._windows():
            w._apply_prefs()

    def _show_window(self, target: str) -> None:
        """Open a window of the Windows menu: a panel, or whatever its action opens."""
        if target.startswith("call:"):
            getattr(self, target[5:])()
            return
        if target.startswith("action:"):
            act = self.reg.actions.get(target[7:])
            if act is not None:
                if target == "action:curves.show_graph" and hasattr(self, "curves"):
                    g = self.curves.graph
                    if g.mode.currentData() == "deviation":      # the Deviation Browser shares this panel
                        g.mode.setCurrentIndex(g.mode.findData("normal"))
                act.trigger()
            return
        for d in self.docks:
            if d.objectName() == target:
                self.open_dock(d)
                if d.widget() is not None:
                    d.widget().setFocus()
                return

    def define_shortcut(self, action_id: str) -> None:
        """Right click on a button: give its action another shortcut."""
        if ShortcutDialog(self.reg, action_id, self).exec():
            self.env_bar.update_tips(self.reg)
            if self.environment in BY_NAME:
                self.control_bar.set_environment(BY_NAME[self.environment])

    # ------------------------------------------------- 3DE menu entries

    def _about(self) -> None:
        QMessageBox.about(self, "About RexJaw Tracker",
                          f"<b>RexJaw Tracker</b> {__version__}<br>Matchmove tracking and solving.")

    def push_scene_to_maya(self) -> Path | None:
        """Maya Bridge > Push Scene to Maya Now: write Maya .ma export next to the project."""
        from rexjaw.core.export import ExportOptions, export_scene

        if self.session.path is not None:
            target = Path(self.session.path).with_suffix(".ma")
        else:
            p, _ = QFileDialog.getSaveFileName(self, "Push Scene to Maya Now", "scene.ma", "Maya ASCII (*.ma)")
            if not p:
                return None
            target = Path(p)
        opts = ExportOptions(units="cm", shot_name=target.stem)
        try:
            res = export_scene(self.session.project, "maya", target, opts)
        except Exception as exc:
            log.exception("Maya push export failed")
            self.statusBar().showMessage(f"Push Scene to Maya Now failed: {exc}", 6000)
            return None
        written = Path(res.files[0]) if res.files else target
        self.statusBar().showMessage(f"Maya scene written: {written}", 8000)
        log.info("Pushed Maya scene to %s", written)
        return written

    def open_help(self) -> None:
        """Windows > Online Help Window (Alt+9)."""
        from rexjaw.ui.help_window import HelpWindow

        if getattr(self, "_help", None) is None:
            self._help = HelpWindow(self)
        self._help.show()
        self._help.raise_()

    def open_new_window(self) -> "MainWindow":
        """Windows > New RexJaw Window... (Alt+0): another view onto the same project."""
        w = MainWindow(
            prefs=self.prefs,
            hotkeys=self.reg.hotkeys,
            load_extensions=self._load_extensions_enabled,
            session=self.session,
        )
        w._parent_window = self
        self._extra_windows.append(w)
        w.show()
        return w

    def _python_help(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        doc = Path(__file__).resolve().parents[2] / "docs" / "api" / "index.md"
        if doc.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(doc)))
        else:
            self.statusBar().showMessage("The API reference is not installed", 5000)

    def _clear_render_cache(self) -> None:
        self.plates.cache.clear()
        self.statusBar().showMessage("Decoded frames freed; the image buffers stay", 4000)

    def _restore_shortcuts(self) -> None:
        if QMessageBox.question(self, "Restore Default Shortcuts",
                                "Put every shortcut back to its default?") != QMessageBox.Yes:
            return
        self.reg.hotkeys.reset()
        self.reg.hotkeys.save()
        self.reg.apply_all()
        self.statusBar().showMessage("Default shortcuts restored", 4000)

    def _reload_default_toggles(self) -> None:
        if QMessageBox.question(self, "Reload Default Toggle States",
                                "Put every menu toggle back to its default state?") != QMessageBox.Yes:
            return
        for want in (True, False):
            for act, default in self._default_toggles:
                if default is want and act.isChecked() != default:
                    if act.isEnabled():
                        act.trigger()
                    else:
                        act.setChecked(default)
        self.statusBar().showMessage("Default toggle states reloaded", 4000)

    def _save_window_layout(self) -> None:
        name = self.environment if getattr(self, "environment", "") else "Tracking"
        self.layouts.save_current(name)
        self.statusBar().showMessage(f"Window layout of {BY_NAME[name].label if name in BY_NAME else name} saved",
                                     4000)

    def _rootframe(self, which: str) -> None:
        """Special Frames: 3DE's rootframes A and B, the two frames the calc starts from."""
        from rexjaw.core.scene import NO_FRAME

        cam = self.active_camera()
        if cam is None:
            return
        if which in ("a", "b"):
            self.session.set_attr(cam.id, f"rootframe_{which}", int(self.playback.frame))
            self.playback_bar.strip.reload()
            self._refresh_status()
        elif which == "clear":
            self.session.set_attrs([(cam.id, "rootframe_a", NO_FRAME), (cam.id, "rootframe_b", NO_FRAME)],
                                   "Automatic rootframes")
            self.playback_bar.strip.reload()
            self._refresh_status()
        else:
            f = getattr(cam, f"rootframe_{which[-1]}")
            if f == NO_FRAME:
                self.statusBar().showMessage(f"Rootframe {which[-1].upper()} is not set", 4000)
            else:
                self.playback.seek(f)

    def _add_pane(self, horizontal: bool, kind: str) -> None:
        """Config > Add Horizontal / Vertical Pane: one more view, beside or under."""
        va = self.view_area
        if va is None:
            return
        step = {("single", True): ("side", 1), ("single", False): ("stacked", 2),
                ("side", True): ("quad", 3), ("side", False): ("quad", 2),
                ("stacked", True): ("quad", 1), ("stacked", False): ("quad", 3)}.get((va.layout_name, horizontal))
        if step is None:
            self.statusBar().showMessage("The view area already shows four panes", 4000)
            return
        va.set_layout(step[0])
        va.set_pane_type(step[1], kind)

    def open_hotkeys(self) -> None:
        dlg = HotkeyEditor(self.reg, self)
        if dlg.exec():
            dlg.apply()

    def apply_layout(self, name: str) -> None:
        self.layouts.apply(name)
        self._set_environment_views(name)
        self._show_environment(name)
        self.layout_combo.setCurrentText(name)
        self.keys_to_view()

    def configure_environments(self) -> None:
        from rexjaw.ui.env_config import EnvironmentsDialog

        EnvironmentsDialog(self).exec()

    def reset_environment(self) -> None:
        """Environments > Reset to Defaults: the panels of this environment back in
        their standard places, whatever was moved or closed."""
        name = self.environment if self.environment in BY_NAME else "Tracking"
        self.layouts.delete(name)
        self._arrange_builtin(name)
        self._set_environment_views(name)
        self._show_environment(name)
        self.keys_to_view()
        self.statusBar().showMessage(f"Environment '{name}' reset to defaults", 4000)

    def _refresh_layout_combo(self) -> None:
        self.layout_combo.clear()
        names = [n for n in self.layouts.names() if not n.startswith("__")]
        self.layout_combo.addItems(names)
        own = any(n not in BUILT_IN for n in names)
        self._layout_label.setVisible(own)
        self._layout_item.setVisible(own)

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
        # another window still shows the project when a second one closes
        self.finish_typing()
        if not self._is_extra and not self._confirm_discard():
            event.ignore()
            return
        for w in list(self._extra_windows):
            w.close()
        # Each step on its own: one that fails (full disk, locked file) must not
        # leave the threads and processes of the others running.
        steps = [self.playback.stop, self.cache_timer.stop, self.fill_timer.stop, self.autosave_timer.stop]
        steps += [self._leave_session] if self._is_extra else [self._save_last_layout, self._end_autosave]
        steps += [self.plates.shutdown, self._stop_calc_node, self.log_panel.detach]
        for step in steps:
            try:
                step()
            except Exception:
                log.exception("Closing the window: %s failed", getattr(step, "__name__", step))
        event.accept()
        if self._is_extra:
            # Deleted by Qt once this event is done. Left to Python's garbage
            # collector it would go at some later moment, in the middle of other work.
            self.deleteLater()

    def _save_last_layout(self) -> None:
        if getattr(self.prefs, "auto_save_layout", True):        # Preferences: Autom. Save Window Layout
            self.layouts.save_current(_LAST)

    def _end_autosave(self) -> None:
        if self.autosave is not None:
            self.autosave.end()

    def _leave_session(self) -> None:
        """A second window closes: the session goes on without it."""
        for fn in self._owned_session_listeners:
            self.session.unsubscribe(fn)
        if self._parent_window is not None and self in self._parent_window._extra_windows:
            self._parent_window._extra_windows.remove(self)

    def _stop_calc_node(self) -> None:
        if getattr(self, "_calc_node", None) is not None:
            self._calc_node.stop()
            self._calc_node = None
