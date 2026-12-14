"""Split views for the central area: 1 pane, 2 side by side, 2 stacked or 4.

Each pane shows one view type: the 2D plate view, a 3D perspective, top,
front or side view, or the through-camera view. ``window.viewport`` (the
primary 2D view, with every tool and overlay) always sits in the first
visible 2D pane; further 2D panes are mirrors (same image, overlays and
colour, own zoom/pan, no tools). 3D panes are created on first use by
``factory_3d(kind)`` (set by the view3d extension) and kept, so each keeps
its own navigation.
"""
from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QMenuBar, QSplitter, QVBoxLayout, QWidget

from rexjaw.ui.viewport import Viewport2D

log = logging.getLogger("rexjaw.view3d")

LAYOUTS = ("single", "side", "stacked", "quad")
LAYOUT_LABELS = {"single": "One view", "side": "Two side by side", "stacked": "Two stacked", "quad": "Four views"}
PANE_TYPES = ("2d", "perspective", "top", "front", "side", "camera")
PANE_LABELS = {"2d": "2D plate", "perspective": "3D", "top": "Top", "front": "Front", "side": "Side",
               "camera": "Through camera"}
PANE_TITLES = {"perspective": "3D Orientation", "top": "Top View", "front": "Front View", "side": "Side View",
               "camera": "Through Camera"}
DEFAULT_TYPES = ["2d", "perspective", "top", "camera"]


class Mirror2D(Viewport2D):
    """A second 2D view showing what the primary viewport shows (view only)."""

    def __init__(self, primary: Viewport2D, parent=None):
        super().__init__(parent)
        self.primary = primary
        self.overlays = primary.overlays        # same list: every overlay draws here too
        self._sig = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.sync)
        self._timer.start(40)

    def sync(self) -> None:
        p = self.primary
        if not self.isVisible():
            return
        sig = (id(p._image), p.frame, p.missing, id(p._lut), id(p.warp), tuple(sorted(p.controls.items())),
               p.xf.img_w, p.xf.img_h, p.xf.pixel_aspect, p.message)
        if sig == self._sig:
            return
        self._sig = sig
        if (p.xf.img_w, p.xf.img_h, p.xf.pixel_aspect) != (self.xf.img_w, self.xf.img_h, self.xf.pixel_aspect):
            self.set_plate_size(p.xf.img_w, p.xf.img_h, p.xf.pixel_aspect)
        if p._lut is not self._lut:
            self.set_lut(p._lut)
        if p.warp is not self.warp:
            if p.warp is None:
                self.set_warp(None)
            else:
                self.set_warp(p.warp, p.warp_rect, p._warp_fwd, p._warp_inv)
        self.message = p.message
        self.controls = dict(p.controls)
        self.set_image(p._image, p.frame, p._proxy, p.missing)


class Pane(QWidget):
    """One view of the central area, with a 3DE header: the view's name, its
    menus ("Edit  View  Tracking ..."), and up / down marks that switch the view
    type (3DE's pane arrows)."""

    focused = Signal(object)

    def __init__(self, area: "ViewArea", index: int):
        super().__init__()
        from rexjaw.ui.dock_title import HEIGHT, HeadButton

        self.area = area
        self.index = index
        self.kind = "2d"
        self.content: QWidget | None = None
        self.widgets: dict[str, QWidget] = {}   # cached content per family ("2d", "3d")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = QWidget()
        self.header.setObjectName("paneHeader")
        self.header.setAttribute(Qt.WA_StyledBackground, True)
        self.header.setFixedHeight(HEIGHT)
        hl = QHBoxLayout(self.header)
        hl.setContentsMargins(6, 0, 2, 0)
        hl.setSpacing(0)
        from rexjaw.ui.dock_title import TitleLabel

        self.title = TitleLabel("")
        self.title.setObjectName("paneTitle")
        self.title.pressed.connect(self._open_title_menu)
        self.menus = QMenuBar()
        self.menus.setObjectName("paneMenu")
        self.menus.setNativeMenuBar(False)
        self.menus.setMinimumWidth(40)         # a narrow view folds its menus into ">>"
        self.title.setMinimumWidth(30)
        self._menus_kind = None
        self.combo = QComboBox()                # the view types, for scripts and the context menu
        for k in PANE_TYPES:
            self.combo.addItem(PANE_LABELS[k], k)
        self.combo.hide()
        self.mark = QLabel()
        self.b_up = HeadButton("up", "Previous view type")
        self.b_down = HeadButton("down", "Next view type")
        self.b_up.clicked.connect(lambda: self._cycle(-1))
        self.b_down.clicked.connect(lambda: self._cycle(1))
        hl.addWidget(self.title)
        hl.addSpacing(10)
        hl.addWidget(self.menus, 1)
        hl.addWidget(self.mark)
        hl.addWidget(self.b_up)
        hl.addWidget(self.b_down)
        lay.addWidget(self.header)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        lay.addLayout(self.body, 1)

    def _open_title_menu(self) -> None:
        m = self.area.title_menu_of(self.kind)
        if m is not None:
            self.area._title_pane = self.index
            try:
                m.exec(self.title.mapToGlobal(self.title.rect().bottomLeft()))
            finally:
                self.area._title_pane = None

    def hotkey_scope(self) -> str:
        """Hotkeys over the header are those of the view below it (rexjaw.ui.actions)."""
        s = self.content.property("hotkey_scope") if self.content is not None else None
        return s if isinstance(s, str) else ""

    def _cycle(self, step: int) -> None:
        i = PANE_TYPES.index(self.kind) if self.kind in PANE_TYPES else 0
        self.area.set_pane_type(self.index, PANE_TYPES[(i + step) % len(PANE_TYPES)])

    def set_content(self, w: QWidget) -> None:
        if self.content is w:
            return
        if self.content is not None:
            self.body.removeWidget(self.content)
            if self.content is self.area.primary:
                if self.content.parent() is self:
                    self.area.park(self.content)
            else:
                self.content.hide()
        self.content = w
        self.body.addWidget(w)
        w.show()
        w.installEventFilter(self.area)

    def show_header(self, multi: bool, active: bool) -> None:
        self.header.setVisible(True)
        self.title.setText(self.area.title_of(self.kind))
        menu = self.area.title_menu_of(self.kind)
        self.title.is_menu = menu is not None
        self.title.setCursor(Qt.PointingHandCursor if menu is not None else Qt.ArrowCursor)
        self.title.setToolTip(f"{self.title.text()} menu" if menu is not None else "")
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(max(0, self.combo.findData(self.kind)))
        self.combo.blockSignals(False)
        self.mark.setText("●  " if active and multi else "")
        if self._menus_kind != (self.kind, self.area.menu_version):
            self._menus_kind = (self.kind, self.area.menu_version)
            self.menus.clear()
            from rexjaw.ui.start_dirs import FLAGS

            ms = list(self.area.menus_of(self.kind))
            if FLAGS.get("collapse_menus") and ms:      # Preferences: Always Collapse Menus
                from PySide6.QtWidgets import QMenu

                one = QMenu("Menus", self.menus)
                for m in ms:
                    one.addMenu(self._pane_menu(m))
                self.menus.addMenu(one)
                self._collapsed = one
            else:
                for m in ms:
                    self.menus.addMenu(self._pane_menu(m))

    def _pane_menu(self, menu):
        if menu is not None and menu.title().replace("&", "") == "Config" and self.area.config_menu_for is not None:
            cfg = getattr(self, "_pane_config_menu", None)
            if cfg is None:
                cfg = self._pane_config_menu = self.area.config_menu_for(self)
            return cfg
        return menu


class ViewArea(QWidget):
    """The central view area. ``window.viewport`` must be passed as `primary`."""

    layout_changed = Signal(str)
    pane_changed = Signal(int, str)

    def __init__(self, primary: Viewport2D, parent=None):
        super().__init__(parent)
        self.primary = primary
        self.factory_3d = None       # kind -> 3D widget; set by the view3d extension
        self.title_2d = PANE_LABELS["2d"]   # the plate view's name in the header (set per environment)
        self.titles: dict[str, str] = {}     # other view names of the environment (kind -> name)
        self.menus_of = lambda _kind: []    # kind -> QMenus in the pane header (set by the window)
        self.title_menu_of = lambda _kind: None   # kind -> the menu under the view's name (or None)
        self.config_menu_for = None          # Pane -> QMenu("Config") bound to that pane (set by the window)
        self.menu_version = 0
        self.layout_name = "single"
        self.active = 0
        self._park = QWidget(self)
        self._park.setLayout(QVBoxLayout())
        self._park.hide()
        self.panes = [Pane(self, i) for i in range(4)]
        for p, k in zip(self.panes, DEFAULT_TYPES):
            p.kind = k
        self.outer = QSplitter(Qt.Vertical)
        self.top = QSplitter(Qt.Horizontal)
        self.bottom = QSplitter(Qt.Horizontal)
        for s in (self.outer, self.top, self.bottom):
            s.setChildrenCollapsible(False)
            s.setHandleWidth(3)
        self.top.addWidget(self.panes[0])
        self.top.addWidget(self.panes[1])
        self.bottom.addWidget(self.panes[2])
        self.bottom.addWidget(self.panes[3])
        self.outer.addWidget(self.top)
        self.outer.addWidget(self.bottom)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.outer)
        self._maximized: tuple[str, int] | None = None
        self.apply()

    # -------------------------------------------------------------- queries

    def visible_indices(self) -> list[int]:
        return {"single": [self.active if self._maximized else 0], "side": [0, 1], "stacked": [0, 2],
                "quad": [0, 1, 2, 3]}[self.layout_name]

    def active_pane(self) -> Pane:
        return self.panes[self.active]

    def views_3d(self) -> list:
        """Visible 3D pane widgets."""
        return [self.panes[i].content for i in self.visible_indices()
                if self.panes[i].kind != "2d" and self.panes[i].content is not None]

    def content(self, index: int):
        return self.panes[index].content

    # ------------------------------------------------------------- changes

    def park(self, w: QWidget) -> None:
        self._park.layout().addWidget(w)

    def set_layout(self, name: str) -> None:
        if name not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}")
        self._maximized = None
        self.layout_name = name
        if self.active not in self.visible_indices():
            self.active = self.visible_indices()[0]
        self.apply()
        self.layout_changed.emit(name)

    def cycle_layout(self) -> None:
        self.set_layout(LAYOUTS[(LAYOUTS.index(self.layout_name) + 1) % len(LAYOUTS)])

    def toggle_maximize(self) -> None:
        """Show only the active pane, or go back to the split."""
        if self._maximized is not None:
            name, _i = self._maximized
            self._maximized = None
            self.layout_name = name
        elif self.layout_name != "single":
            self._maximized = (self.layout_name, self.active)
            self.layout_name = "single"
        self.apply()
        self.layout_changed.emit(self.layout_name)

    def title_of(self, kind: str) -> str:
        if kind == "2d":
            return self.title_2d
        return self.titles.get(kind) or PANE_TITLES.get(kind, kind)

    def refresh_headers(self) -> None:
        """Names and menus of the pane headers again (environment or menus changed)."""
        self.menu_version += 1
        self.apply(headers_only=True)

    def set_pane_type(self, index: int, kind: str) -> None:
        if kind not in PANE_TYPES:
            raise ValueError(f"pane type must be one of {PANE_TYPES}")
        self.panes[index].kind = kind
        self.active = index
        self.apply()
        self.pane_changed.emit(index, kind)

    def swap_panes(self, i: int, j: int) -> None:
        """Swap two panes in the view area, keeping each pane's view type and cached 3D camera."""
        if i == j or not (0 <= i < len(self.panes) and 0 <= j < len(self.panes)):
            return
        pa, pb = self.panes[i], self.panes[j]
        for p in (pa, pb):
            if p.content is not None:
                p.body.removeWidget(p.content)
                if p.content is self.primary:
                    self.park(p.content)
                else:
                    p.content.hide()
                p.content = None
        pa.kind, pb.kind = pb.kind, pa.kind
        pa.widgets, pb.widgets = pb.widgets, pa.widgets
        if self.active == i:
            self.active = j
        elif self.active == j:
            self.active = i
        self.apply()
        self.pane_changed.emit(i, pa.kind)
        self.pane_changed.emit(j, pb.kind)

    def push_pane(self, pane: Pane, step: int) -> bool:
        """Swap `pane` with its previous (step < 0) or next (step > 0) visible sibling."""
        vis = self.visible_indices()
        if pane.index not in vis:
            return False
        pos = vis.index(pane.index) + (1 if step > 0 else -1)
        if not 0 <= pos < len(vis):
            return False
        self.swap_panes(pane.index, vis[pos])
        return True

    def set_active(self, index: int) -> None:
        if index != self.active:
            self.active = index
            self.apply(headers_only=True)

    def eventFilter(self, obj, ev) -> bool:
        from PySide6.QtCore import QEvent

        if ev.type() in (QEvent.FocusIn, QEvent.MouseButtonPress):
            for p in self.panes:
                if p.content is obj:
                    self.set_active(p.index)
                    break
        return False

    def apply(self, headers_only: bool = False) -> None:
        vis = self.visible_indices()
        multi = len(vis) > 1
        if not headers_only:
            self.panes[0].setVisible(0 in vis)
            self.panes[1].setVisible(1 in vis)
            self.panes[2].setVisible(2 in vis)
            self.panes[3].setVisible(3 in vis)
            self.top.setVisible(0 in vis or 1 in vis)
            self.bottom.setVisible(2 in vis or 3 in vis)
            primary_done = False
            for i in vis:
                pane = self.panes[i]
                if pane.kind == "2d":
                    if not primary_done:
                        w = self.primary
                        primary_done = True
                        for other in self.panes:
                            if other is not pane and other.content is self.primary:
                                other.body.removeWidget(self.primary)
                                other.content = None
                        self.primary._tex_size = (0, 0)   # safe re-upload if the context was recreated
                        self.primary._dirty_tex = self.primary._image is not None
                        self.primary._dirty_lut = True
                        self.primary._dirty_warp = self.primary.warp is not None
                    else:
                        w = pane.widgets.get("2d")
                        if w is None:
                            w = pane.widgets["2d"] = Mirror2D(self.primary)
                    pane.set_content(w)
                else:
                    w = pane.widgets.get("3d")
                    if w is None:
                        if self.factory_3d is None:
                            pane.kind = "2d"
                            continue
                        w = pane.widgets["3d"] = self.factory_3d(pane.kind)
                    w.set_kind(pane.kind)
                    pane.set_content(w)
            if not primary_done and self.primary.parent() is not self._park:
                for p in self.panes:
                    if p.content is self.primary:
                        p.body.removeWidget(self.primary)
                        p.content = None
                self.park(self.primary)
            if self.layout_name != getattr(self, "_sized_for", None):
                self._sized_for = self.layout_name
                self._equalize()
                QTimer.singleShot(0, self, self._equalize)   # again once the splitters have their real size
                # (self as context: dropped if the window is deleted first)
        for i, p in enumerate(self.panes):
            p.show_header(multi, i == self.active)

    def _equalize(self) -> None:
        for s, n in ((self.top, 2), (self.bottom, 2), (self.outer, 2)):
            tot = sum(s.sizes()) or 2
            s.setSizes([tot // n] * n)

    # --------------------------------------------------------------- state

    def state(self) -> dict:
        return {"layout": self._maximized[0] if self._maximized else self.layout_name,
                "types": [p.kind for p in self.panes], "active": self.active}

    def restore(self, st: dict) -> None:
        types = st.get("types", [])
        for p, k in zip(self.panes, types):
            if k in PANE_TYPES:
                p.kind = k
        a = st.get("active", 0)
        self.active = a if isinstance(a, int) and 0 <= a < 4 else 0
        name = st.get("layout", "single")
        self.set_layout(name if name in LAYOUTS else "single")
