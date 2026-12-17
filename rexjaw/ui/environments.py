"""Workspaces ("environments"), laid out as 3DEqualizer's (Environments menu):

    Default         the Manual Tracking view, nothing else
    Basic (F2)      Object Browser, Point Browser and Deviation Browser stacked on
                    the left, the Manual Tracking view, Attribute Editor right
    Overview (F1)   one 3D overview of the scene
    Tracking Only   the Manual Tracking view, nothing else
    Timeline        Basic with the Timeline Editor across the top
    Edit Distortion (F3)  Object Browser left, Curve Editor over the Distortion Grid view
    Motion Curves   Curve Editor and Deviation Browser large, the scene view,
                    Object Browser and Timeline Editor under it
    Orientation (F6)  Object Browser left, the 3D Orientation view
    Lineup (F5)     Timeline and Curve Editor across the top, Object and Point
                    Browser left, the Lineup view, Attribute Editor right

    Autotracking (F4)  Timeline Editor across the top, Object Browser left, the
                    Autotracking view (RexJaw has no automatic tracking yet:
                    its entries are greyed)

and one of RexJaw's own: Calc (Ctrl+4).

The Manual Tracking view of Default, Basic, Tracking Only and Timeline has 3DE's
own controls and no button row (extensions/track_window.py).

Every panel has its own header (name, menus, marks), stacked one under the
other as in 3DE; panels of RexJaw that 3DE has not got share a place as tabs.
Right click a button to define its shortcut.

Like 3DE, the button row stays short: only the few actions an environment is
used for most are buttons (``buttons``); everything else it offers is in the
"More" menu at the end of the row (``more``) and in the menus.
"""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QFrame, QHBoxLayout, QLabel, QLayout, QMenu, QSizePolicy,
                               QToolButton, QVBoxLayout, QWidget)


from rexjaw.ui import icons, theme


@dataclass(frozen=True)
class Environment:
    name: str                               # layout name (kept in saved layouts and the env.* action ids)
    label: str                              # in the Environments menu (3DE's name)
    key: str                                # hotkey
    tip: str
    split: str                              # ViewArea layout
    panes: tuple[str, ...]                  # pane types, in pane order
    left: tuple = ()                        # rows of the left column, top to bottom (full height)
    right: tuple = ()                       # rows of the right column, top to bottom
    top: tuple = ()                         # panels side by side across the top (over views and right column)
    bottom: tuple = ()                      # rows under the views
    buttons: tuple[tuple[str, str] | str | None, ...] = ()  # (action id, label); "@direction"; None = gap
    more: tuple[str | None, ...] = ()       # action ids in the "More" menu; None = separator
    tab: bool = True                        # shown on the (hidden) tab row
    front: str = ""                         # the tab in front where panels share a place
    graph: str = ""                         # mode of the Curve Editor panel ("normal", ...)
    titles: tuple[tuple[str, str], ...] = ()  # view kind -> name in the view's header
    # 3DE's button columns on the view, bottom-aligned: (action id, label), "*id" for an
    # orange (tool) button, None for a gap
    edge_left: tuple = ()
    edge_right: tuple = ()
    # button rows along the view's bottom edge: ((anchor, specs), ...), anchor
    # "bottom-left" (the left column then stands on it) or "bottom-center"
    edge_rows: tuple = ()
    deck: bool = True          # the frame deck (Key- -1 frame Play> ...) under the main menus
    top_full: bool = False     # panels across the top run over the left column too (3DE Lineup)
    right_full: bool = False   # the right column runs full height, beside the panels across the top

    @property
    def aid(self) -> str:
        """Its action id: env.tracking, env.motion_curves ..."""
        return "env." + self.name.lower().replace(" ", "_")

    def rows(self) -> tuple:
        return (*self.left, *self.right, *self.top, *self.bottom)

    def docks(self) -> set[str]:
        """Every panel the environment shows."""
        out: set[str] = set()
        for r in self.rows():
            out.update((r,) if isinstance(r, str) else r)
        return out


_VIEWS = ("view.fit", "view.one_to_one")
_V3 = ("view3d.frame_selected", "view3d.frame_all", "view3d.select_tracks", "view3d.select_geo")
_BROWSERS = ("dock.browser", "dock.track_points")
_CURVE_BUTTONS = (("curves.deviation", "View All"), ("curves.frame", "Frame"), None,
                  ("curves.insert_key", "Key"), ("curves.lock", "Lock"), ("curves.unlock", "Unlock"))
_CURVE_MORE = ("solve.filter_all", None, "curves.smooth", "curves.reduce", "curves.bake", None, "solve.run")

_3D_RIGHT = (("view3d.select_tracks", "3D Points"), ("view3d.select_geo", "3D Models"), None,
             ("view3d.frame_selected", "Center 3D"), ("view3d.frame_all", "View All"))

# 3DE's 3D Orientation window (extensions/windows_orientation.py builds the actions)
_OR = dict(edge_left=(("*lu.toggle_survey", "Toggle Survey"), ("*or.subdivide", "Subdivide"),
                      ("*mt.push_points", "Push Points"), ("*lu.objectpg_z", "ObjectPG Z"), None,
                      ("or.remove_poly", "Remove Poly"), ("lu.mode.vertex", "Extract Vertex"),
                      ("lu.mode.line", "Extract Line"), ("lu.mode.polygon", "Extract Polygon"), None,
                      ("or.manip.translate", "Translate"), ("or.manip.rotate", "Rotate"), ("or.manip.scale", "Scale"),
                      None, ("or.local", "Local")),
           edge_right=(("or.center_origin", "Origin"), ("or.center_selected", "Center"), None,
                       ("or.view.front", "Front"), ("or.view.side", "Side"), ("or.view.top", "Top"), None,
                       ("or.view.persp", "Persp"), None, ("lineup.show_projected", "Projections")))

# 3DE's Lineup window (extensions/windows_lineup.py builds the actions)
_LU = dict(edge_left=(("*lu.trans_poses", "Trans Poses"), ("*lu.toggle_survey", "Toggle Survey"),
                      ("*mt.push_points", "Push Points"), ("*lu.objectpg_z", "ObjectPG Z"),
                      ("*mt.edit_tracks", "Edit Tracks"), ("*mt.point_defaults", "Point Defaults"), None,
                      ("lineup.store_pose", "Store Pose"), ("lineup.recall_pose", "Recall Pose"),
                      ("lu.remove_pose", "Remove Pose"), None, ("lu.center_models", "Center Models"), None,
                      ("lineup.from_survey", "Match Frame"), None, ("lu.mode.vertex", "Extract Vertex"),
                      ("lu.mode.line", "Extract Line"), ("lu.mode.polygon", "Extract Polygon")),
           edge_right=(("lu.center.off", "Don't Center"), ("lu.center.2d", "Center 2D"), ("lu.center.3d", "Center 3D"),
                       None, ("lu.p3d.none", "No 3D Points"), ("lu.p3d.undistorted", "3D Points"),
                       ("lu.p3d.distorted", "3D Distortion"), None, ("lu.models_toggle", "3D Models"),
                       ("lu.geo_toggle", "Geo"), None, ("lu.mblur_toggle", "Motion Blur"),
                       ("view.lens_undistort", "Undistort"), None, ("lu.full_frame", "Full Frame")))

# 3DE's Manual Tracking window (extensions/track_window.py builds the actions)
_MT = dict(edge_left=(("*mt.deform_tool", "Deform Track"), ("*mt.toggle_lock", "Lock Curve"),
                      ("*mt.toggle_hide", "Hide"), ("*mt.anim_img_ctrls", "Anim Img Ctrls"),
                      ("*mt.edit_tracks", "Edit Tracks"), ("*mt.point_defaults", "Point Defaults"),
                      ("*mt.align_key", "Align to Key")),
           edge_right=(("mt.chroma_reset", "Reset"), ("mt.pick_plus", "Pick +"), ("mt.pick_minus", "Pick -"), None,
                       ("mt.center.off", "Don't Center"), ("mt.center.2d", "Center 2D"),
                       ("mt.center.3d", "Center 3D"), ("mt.center.box", "Center Box"), None,
                       ("mt.p3d.none", "No 3D Points"), ("mt.p3d.undistorted", "3D Points"),
                       ("mt.p3d.distorted", "3D Distortion"), None, ("mt.full_frame", "Full Frame")),
           edge_rows=(("bottom-left", (("track.end_here", "End Point"), ("track.delete_key", "Remove Key"),
                                       ("mt.gauge", "Gauge Marker"))),
                      ("bottom-center", (("track.one_back", "\u25c0"), ("mt.track", "Track"),
                                         ("track.one_forward", "\u25b6"), None, ("mt.fast", "Fast")))))
_MT_RIGHT = (("dock.attributes", "dock.track_settings", "dock.image_controls"),)

ENVIRONMENTS: tuple[Environment, ...] = (
    Environment("Default", "Default", "", "The Manual Tracking view and nothing else", "single", ("2d",), **_MT),
    Environment("Tracking", "Basic", "F2", "Browsers left, the Manual Tracking view, Attribute Editor right",
                "single", ("2d",), left=(*_BROWSERS, "dock.deviation_browser"), right=("dock.attributes",),
                **_MT),
    Environment("Overview", "Overview", "F1", "The footage with the 3D scene rendered over it", "single", ("2d",),
                deck=False),
    Environment("Tracking Only", "Tracking Only", "", "The Manual Tracking view and nothing else", "single", ("2d",),
                **_MT),
    Environment("Autotracking", "Autotracking", "F4", "Timeline Editor across the top, Object Browser left, "
                "the Autotracking view", "single", ("2d",), left=("dock.browser",), top=("dock.timeline",),
                edge_left=(("*mt.toggle_lock", "Lock Curve"), ("*mt.toggle_hide", "Hide"),
                           ("*at.duplicate_masks", "Duplicate Masks"), None, ("at.add_mask", "Add Mask"),
                           ("at.delete_masks", "Delete Masks"), ("at.join_masks", "Join Masks"),
                           ("at.split_masks", "Split Masks"), None, ("at.select_all_cvs", "Select All CVs"),
                           ("at.delete_cvs", "Delete CVs")),
                edge_rows=(("bottom-center", (("at.auto", "Auto..."),)),),
                edge_right=(("at.p3d.none", "No 3D Points"), ("at.p3d.undistorted", "3D Points"),
                            ("at.p3d.distorted", "3D Distortion"), None, ("at.full_frame", "Full Frame"))),
    Environment("Timeline", "Timeline", "", "Basic with the Timeline Editor across the top", "single", ("2d",),
                left=(*_BROWSERS, "dock.deviation_browser"), right=("dock.attributes",), top=("dock.timeline",),
                **_MT),
    Environment("Lens", "Edit Distortion", "F3", "Lens model, calibration and the undistorted plate", "single",
                ("2d",), left=("dock.browser",), right=("dock.lens_calibration",), top=("dock.graph_editor",),
                right_full=True, graph="normal",
                edge_left=(("*dg.smart_reset", "Smart Reset"), ("*dg.image_warp", "Image Warp"),
                           ("*dg.animate", "Animate Distortion"), ("*dg.lookup", "2D Lookup Table"), None,
                           ("dg.enable_btn", "Enable Points"), ("dg.disable_btn", "Disable Points")),
                edge_rows=(("bottom-center", (("dg.reset_matrix", "Reset Matrix"), ("dg.snap", "Snap"),
                                             ("dg.auto_snap", "Auto Snap"))),),
                edge_right=(("view.lens_undistort", "Undistort"), ("dg.full_frame", "Full Frame"))),
    Environment("Motion Curves", "Motion Curves", "", "Curve Editor and Deviation Browser large, the scene beside",
                "single", ("perspective",), left=("dock.graph_editor", "dock.graph_editor2", "dock.deviation_browser"),
                bottom=("dock.browser", "dock.timeline"), buttons=_CURVE_BUTTONS, more=_CURVE_MORE,
                graph="normal", titles=(("perspective", "Overview"),)),
    Environment("Orientation", "Orientation", "F6", "Set origin, axes, ground plane and scale", "single",
                ("perspective",), left=("dock.browser",),
                titles=(("perspective", "3D Orientation"),), **_OR),
    Environment("Lineup", "Lineup", "F5", "Geometry over the plate", "single", ("2d",),
                left=("dock.browser", "dock.deviation_browser"), right=("dock.attributes",),
                top=("dock.timeline", "dock.graph_editor", "dock.graph_editor2"), top_full=True,
                graph="normal", **_LU),
    Environment("Solving", "Calc", "Ctrl+4", "Solve the camera, objects and lens", "side", ("2d", "perspective"),
                left=_BROWSERS,
                right=(("dock.solve", "dock.solve_constraints", "dock.solve_survey", "dock.pivot_editor",
                        "dock.solve_outliers"), "dock.attributes"),
                bottom=(("dock.deviation_browser", "dock.graph_editor", "dock.log"),),
                buttons=(("solve.run", "Calc All From Scratch"), ("solve.refine", "Calc Refine"),
                         ("solve.cancel", "Cancel"), None, ("adjust.open", "Parameter Adjustment...")),
                more=("solve.current_frame", None, "curves.deviation", "solve.find_outliers", None, *_VIEWS, *_V3),
                tab=False, front="dock.solve"),
)
BY_NAME = {e.name: e for e in ENVIRONMENTS}
# panels the built-in environments place (or, for the last ones, used to place and now close)
ALL_DOCKS = {d for e in ENVIRONMENTS for d in e.docks()} | {
    "dock.browser", "dock.attributes", "dock.track_strip", "dock.track_zoom",
    "dock.track_settings", "dock.image_controls",
}


def _shortcut_menu(button, pos, slot) -> None:
    m = QMenu(button)
    m.addAction("Define Shortcut...", slot)
    m.exec(button.mapToGlobal(pos))


class EnvTab(QToolButton):
    """A notebook tab: the picked one is the same dark as the view under it."""

    def __init__(self, env: Environment):
        super().__init__()
        self.env = env
        self.key = env.key
        self.setText(env.label)
        self.setCheckable(True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setToolTip(f"{env.tip} ({env.key})")
        self.hover = False
        self.compact = False      # RexJaw look on a narrow window: no key hint, tighter padding

    def label(self) -> str:
        return MODERN_TAB_LABELS.get(self.env.name, self.env.label) if theme.modern() else self.env.label

    def sizeHint(self) -> QSize:
        if theme.modern():
            return QSize(self.modern_width(self.compact), 30)
        fm = QFontMetrics(theme.ui_font(9, True))
        key = QFontMetrics(theme.ui_font(8)).horizontalAdvance(self.key) + 6 if self._key() else 0
        return QSize(fm.horizontalAdvance(self.env.label) + key + 26, 26)

    def modern_width(self, compact: bool) -> int:
        """The tab's width in the RexJaw look, full or compact."""
        text = QFontMetrics(theme.ui_font(9, True)).horizontalAdvance(self.label())
        if compact:
            return text + 12
        key = QFontMetrics(theme.ui_font(7.5)).horizontalAdvance(self._key()) + 5 if self._key() else 0
        return text + key + 16

    def minimumSizeHint(self) -> QSize:
        return QSize(30, 26)

    def _key(self) -> str:
        return self.key if self.key.startswith("F") else ""

    def shown_text(self, fm: QFontMetrics, room: int) -> str:
        """The label, without "Controls" when the tab is too narrow for all of it."""
        short = self.env.label.removesuffix(" Controls")
        for text in (self.env.label, short):
            if fm.horizontalAdvance(text) <= room:
                return text
        return fm.elidedText(short, Qt.ElideRight, room)

    def enterEvent(self, e) -> None:
        self.hover = True
        self.update()

    def leaveEvent(self, e) -> None:
        self.hover = False
        self.update()

    def paintEvent(self, _e) -> None:
        if theme.modern():
            self._paint_modern()
            return
        p = QPainter(self)
        on, r = self.isChecked(), self.rect()
        p.fillRect(r, QColor(theme.BASE if on else theme.BUTTON if self.hover else theme.RECESS))
        p.setPen(QColor(theme.BASE if on else theme.EDGE_LO))
        p.drawLine(r.topRight(), r.bottomRight())
        x = 13
        if self._key():
            p.setFont(theme.ui_font(8))
            p.setPen(QColor(theme.MUTED if on else theme.INK_SOFT))
            w = p.fontMetrics().horizontalAdvance(self._key())
            p.drawText(QRect(x, 1, w + 2, r.height()), Qt.AlignVCenter | Qt.AlignLeft, self._key())
            x += w + 6
        p.setFont(theme.ui_font(9, on))
        p.setPen(QColor(theme.TEXT if on else theme.INK))
        p.drawText(QRect(x, 0, r.width() - x, r.height()), Qt.AlignVCenter | Qt.AlignLeft,
                   self.shown_text(p.fontMetrics(), r.width() - x - 4))


    def _paint_modern(self) -> None:
        """A workspace tab of the top bar: the name, its key dimmed, a teal rule when picked."""
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        on, r = self.isChecked(), self.rect()
        if self.hover and not on:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.HOVER))
            p.drawRoundedRect(r.adjusted(1, 4, -1, -4), 4, 4)
        if on:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(theme.SELECT))
            p.drawRoundedRect(r.adjusted(1, 4, -1, -4), 4, 4)
            p.fillRect(QRect(r.left() + 8, r.bottom() - 1, r.width() - 16, 2), QColor(theme.ACCENT_UI))
        label = self.label()
        p.setFont(theme.ui_font(9, on))
        fm = p.fontMetrics()
        key = "" if self.compact else self._key()
        kf = theme.ui_font(7.5)
        kw = QFontMetrics(kf).horizontalAdvance(key) + 5 if key else 0
        tw = fm.horizontalAdvance(label)
        x = max(4, (r.width() - tw - kw) // 2)
        p.setPen(QColor(theme.TEXT if on or self.hover else theme.INK_SOFT))
        p.drawText(QRect(x, 0, tw + 2, r.height()), Qt.AlignVCenter | Qt.AlignLeft, label)
        if key:
            p.setFont(kf)
            p.setPen(QColor(theme.ACCENT_UI if on else theme.INK_OFF))
            p.drawText(QRect(x + tw + 5, 1, kw, r.height()), Qt.AlignVCenter | Qt.AlignLeft, key)


# RexJaw look: the workspace tabs of the top bar, in the order of the work
MODERN_TABS = ("Tracking", "Autotracking", "Lens", "Solving", "Orientation", "Lineup", "Overview")
MODERN_TAB_LABELS = {"Tracking": "Track", "Autotracking": "Autotrack", "Lens": "Lens", "Solving": "Solve",
                     "Orientation": "Orient", "Lineup": "Lineup", "Overview": "Overview"}


class EnvironmentBar(QFrame):
    """The row of environment buttons above the views."""

    picked = Signal(str)
    define_shortcut = Signal(str)     # action id, from a right click on a tab

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("envBar")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(0)
        self.setFixedHeight(26)
        self.setMinimumWidth(300)     # may be squeezed on a small screen, never widens the window
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict[str, QToolButton] = {}
        for e in ENVIRONMENTS:
            b = EnvTab(e)
            b.clicked.connect(lambda _c=False, n=e.name: self.picked.emit(n))
            b.setContextMenuPolicy(Qt.CustomContextMenu)
            b.customContextMenuRequested.connect(
                lambda pos, b=b, a=e.aid: _shortcut_menu(b, pos, lambda: self.define_shortcut.emit(a)))
            self.group.addButton(b)
            self.buttons[e.name] = b
            lay.addWidget(b)
            b.setVisible(e.tab)
        lay.addStretch(1)
        self.right = lay          # the main window adds the camera list here

    def apply_look(self) -> None:
        """RexJaw look: the work's workspaces as tabs, in work order; else 3DE's tab row."""
        lay = self.layout()
        modern = theme.modern()
        order = list(MODERN_TABS) + [e.name for e in ENVIRONMENTS if e.name not in MODERN_TABS] if modern \
            else [e.name for e in ENVIRONMENTS]
        for b in self.buttons.values():
            lay.removeWidget(b)
        for i, name in enumerate(order):
            b = self.buttons[name]
            lay.insertWidget(i, b)
            b.setVisible(name in MODERN_TABS if modern else b.env.tab)
            b.updateGeometry()
        lay.setContentsMargins(0, 0, 0, 0) if modern else lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(2 if modern else 0)
        self.setFixedHeight(30 if modern else 26)
        self.setMinimumWidth(0 if modern else 300)

    def set_compact(self, on: bool) -> None:
        """RexJaw look: drop the key hints from the tabs to save room."""
        for b in self.buttons.values():
            if b.compact != on:
                b.compact = on
                b.updateGeometry()
                b.update()

    def needed_width(self, compact: bool) -> int:
        """The width the bar wants in the RexJaw look, with full or compact tabs."""
        lay = self.layout()
        tabs = [b for b in self.buttons.values() if not b.isHidden()]
        w = sum(b.modern_width(compact) for b in tabs) + lay.spacing() * max(0, len(tabs) - 1)
        for i in range(lay.count()):
            c = lay.itemAt(i).widget()
            if c is not None and c not in tabs and not c.isHidden() and not isinstance(c, EnvTab):
                w += c.sizeHint().width() + lay.spacing()
        m = lay.contentsMargins()
        return w + m.left() + m.right()

    def update_tips(self, reg) -> None:
        """Show the shortcuts as they are now (they can be redefined)."""
        for e in ENVIRONMENTS:
            b = self.buttons[e.name]
            b.key = reg[e.aid].shortcut().toString()
            b.setToolTip(f"{e.tip} ({b.key})" if b.key else e.tip)
            b.updateGeometry()
            b.update()

    def set_current(self, name: str) -> None:
        self.group.setExclusive(False)
        for n, b in self.buttons.items():
            b.setChecked(n == name)
        self.group.setExclusive(True)


class FlowRow(QLayout):
    """Buttons side by side; they go on in a second row when the window is too
    narrow. A gap (a plain QWidget) is dropped at the start of a row."""

    GAP = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: list = []

    @staticmethod
    def _hint(item) -> QSize:
        """Size of a button, also before it is first shown (Qt reports 0 then)."""
        w = item.widget()
        if w is None:
            return item.sizeHint()
        return w.sizeHint().expandedTo(w.minimumSize()).boundedTo(w.maximumSize())

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        m = self.contentsMargins()
        return self._place(QRect(0, 0, w - m.left() - m.right(), 0), False) + m.top() + m.bottom()

    def setGeometry(self, r: QRect) -> None:
        super().setGeometry(r)
        self._place(r.marginsRemoved(self.contentsMargins()), True)

    def sizeHint(self) -> QSize:
        w = sum(self._hint(it).width() for it in self._items)
        return QSize(w, max((self._hint(it).height() for it in self._items), default=22))

    def minimumSize(self) -> QSize:
        return QSize(30, max((self._hint(it).height() for it in self._items), default=22))

    def _place(self, r: QRect, move: bool) -> int:
        # a whole group of buttons moves to the next row together when it fits there
        groups, cur = [], []
        for it in self._items:
            if type(it.widget()) is QWidget:
                groups.append(cur)
                cur = []
            else:
                cur.append(it)
        groups = [g for g in groups + [cur] if g]
        x, y, row_h = r.x(), r.y(), 0
        for g in groups:
            width = sum(self._hint(it).width() for it in g)
            lead = 10 if x > r.x() else 0
            if x > r.x() and x + lead + width > r.right() + 1 and (width <= r.width() or x > r.x() + r.width() // 2):
                x, y, row_h, lead = r.x(), y + row_h + self.GAP, 0, 0
            x += lead
            for it in g:
                s = self._hint(it)
                if x > r.x() and x + s.width() > r.right() + 1:
                    x, y, row_h = r.x(), y + row_h + self.GAP, 0
                if move:
                    it.setGeometry(QRect(x, y, s.width(), s.height()))
                x += s.width()
                row_h = max(row_h, s.height())
        return y + row_h - r.y()


class ControlBar(QFrame):
    """The button rows under the views."""

    def __init__(self, window, parent=None):
        super().__init__(parent)
        self.setObjectName("controlBar")
        self.win = window
        self.row = FlowRow(self)
        self.row.setContentsMargins(4, 3, 4, 3)
        self.buttons: list[QWidget] = []
        self.more: QToolButton | None = None     # the "More" menu of the environment
        self.direction: QComboBox | None = None
        self.setMinimumWidth(0)
        sp = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._fit_height()

    def event(self, e) -> bool:
        if e.type() == QEvent.LayoutRequest:
            self._fit_height()
        return super().event(e)

    def _fit_height(self) -> None:
        h = self.row.heightForWidth(max(30, self.width()))
        if h != self.height() or h != self.minimumHeight():
            self.setFixedHeight(h)

    def sync_direction(self) -> None:
        """The Direction menu may also be changed in the tracking panel."""
        if self.direction is not None:
            self.direction.setCurrentIndex(self.direction.findData(self.win.track.direction))

    def set_environment(self, env: Environment) -> None:
        while self.row.count():
            w = self.row.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.buttons = []
        self.more = None
        self.direction = None
        for spec in env.buttons:
            if spec is None:
                gap = QWidget()
                gap.setFixedWidth(10)
                self.row.addWidget(gap)
                continue
            if spec == "@direction":
                self._add_direction()
                continue
            act = self.win.reg.actions.get(spec[0])
            if act is None:      # its extension is missing
                continue
            b = QToolButton()
            art = icons.FOR_ACTION.get(spec[0])
            if art:
                icons.put(b, art)
                b.setFixedSize(28, 22)
            else:
                b.setText(spec[1])
                b.setFixedHeight(22)
            key = act.shortcut().toString()
            b.setToolTip(act.text().replace("&", "") + (f"  ({key})" if key else ""))
            b.setFocusPolicy(Qt.NoFocus)
            b.setEnabled(act.isEnabled())
            if act.isCheckable():
                b.setCheckable(True)
                b.setChecked(act.isChecked())
                act.toggled.connect(b.setChecked)
            b.clicked.connect(lambda _c=False, a=act: a.trigger())
            b.setContextMenuPolicy(Qt.CustomContextMenu)
            b.customContextMenuRequested.connect(
                lambda pos, b=b, i=spec[0]: _shortcut_menu(b, pos, lambda: QTimer.singleShot(
                    0, lambda: self.win.define_shortcut(i))))    # the dialog rebuilds this row
            self.row.addWidget(b)
            self.buttons.append(b)
        self._add_more(env)
        self.row.invalidate()
        self._fit_height()

    def _add_more(self, env: Environment) -> None:
        """The rest of the environment's actions, in one menu (3DE keeps them in menus)."""
        acts = [None if aid is None else self.win.reg.actions.get(aid) for aid in env.more]
        if not any(acts):
            return
        gap = QWidget()
        gap.setFixedWidth(10)
        self.row.addWidget(gap)
        menu = QMenu(self)
        last_sep = True
        for a in acts:
            if a is None:
                if not last_sep:
                    menu.addSeparator()
                last_sep = True
            else:
                menu.addAction(a)       # the action itself: checkable ones show their state
                last_sep = False
        b = QToolButton()
        b.setText("More")
        b.setFixedHeight(22)
        b.setFocusPolicy(Qt.NoFocus)
        b.setToolTip(f"More {env.name} tools")
        b.setPopupMode(QToolButton.InstantPopup)
        b.setMenu(menu)
        self.row.addWidget(b)
        self.more = b

    def _add_direction(self) -> None:
        from rexjaw.ui.extensions.track_main import DIRECTIONS

        ctl = getattr(self.win, "track", None)
        if ctl is None:          # the tracking extension is not loaded
            return
        c = QComboBox()
        c.setFixedHeight(22)
        c.setFocusPolicy(Qt.NoFocus)
        c.setToolTip("Which way the Track button runs")
        for k, label in DIRECTIONS.items():
            c.addItem(label, k)
        c.setCurrentIndex(c.findData(ctl.direction))
        c.activated.connect(lambda _i, c=c: ctl.set_direction(c.currentData()))
        self.row.addWidget(c)
        self.direction = c
        self.buttons.append(c)


def edge_button(win, spec) -> QToolButton | None:
    """One button of 3DE's view columns: ``(action id, label)``, ``"*id"`` orange."""
    aid, label = spec
    orange = aid.startswith("*")
    aid = aid.lstrip("*")
    act = win.reg.actions.get(aid)
    if act is None:
        return None
    b = QToolButton()
    b.setObjectName("edgeButton")
    b.setProperty("orange", orange)
    b.setText(label)
    key = act.shortcut().toString()
    b.setToolTip(act.text().replace("&", "") + (f"  ({key})" if key else ""))
    b.setFocusPolicy(Qt.NoFocus)
    b.setEnabled(act.isEnabled())
    act.changed.connect(lambda b=b, a=act: _sync_button(b, a))
    if act.isCheckable():
        b.setCheckable(True)
        b.setChecked(act.isChecked())
        act.toggled.connect(lambda on, b=b: _alive(b) and b.setChecked(on))
    b.clicked.connect(lambda _c=False, a=act: a.trigger())
    b.setContextMenuPolicy(Qt.CustomContextMenu)
    b.customContextMenuRequested.connect(
        lambda pos, b=b, i=aid: _shortcut_menu(b, pos, lambda: QTimer.singleShot(0, lambda: win.define_shortcut(i))))
    return b


def _alive(w) -> bool:
    try:
        w.objectName()
        return True
    except RuntimeError:
        return False


def _sync_button(b, act) -> None:
    if _alive(b):
        b.setEnabled(act.isEnabled())


class EdgeColumns(QObject):
    """3DE's button columns standing on the bottom corners of the view
    (left: the view's tools, orange; right: centring and display)."""

    MARGIN = 4
    BOTTOM = 34         # clear of the slider row and the hints along the view's bottom

    def __init__(self, window, area: QWidget):
        super().__init__(area)
        self.win = window
        self.area = area
        self.cols: list[QFrame] = []
        self.target = None
        area.installEventFilter(self)

    def set_environment(self, env: Environment, target: QWidget | None) -> None:
        for c in self.cols:
            c.hide()
            c.deleteLater()
        self.cols = []
        self.target = target
        for anchor, specs in env.edge_rows:
            if not theme.tool_ui():
                continue
            row = QFrame(self.area)
            row.setObjectName("edgeColumn")
            row.setAttribute(Qt.WA_TranslucentBackground)
            row.side = anchor
            lay = QHBoxLayout(row)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(3)
            for spec in specs:
                if spec is None:
                    lay.addSpacing(14)
                    continue
                b = edge_button(self.win, spec)
                if b is not None:
                    if spec[1] == "Track":         # 3DE's big Track button
                        b.setProperty("big", True)
                    elif len(spec[1]) == 1:        # the one-frame arrows
                        b.setProperty("arrow", True)
                    lay.addWidget(b)
            row.adjustSize()
            row.show()
            self.cols.append(row)
        for specs, side in ((env.edge_left, "left"), (env.edge_right, "right")):
            if not specs or not theme.tool_ui():
                continue
            col = QFrame(self.area)
            col.setObjectName("edgeColumn")
            col.setAttribute(Qt.WA_TranslucentBackground)
            col.side = side
            lay = QVBoxLayout(col)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(2)
            made = []
            for spec in specs:
                if spec is None:
                    lay.addSpacing(8)
                    continue
                b = edge_button(self.win, spec)
                if b is not None:
                    lay.addWidget(b)
                    made.append(b)
            if made:          # one width for the column: the widest label
                b0 = made[0]
                b0.ensurePolished()
                fm = b0.fontMetrics()
                w = max(fm.horizontalAdvance(b.text()) for b in made) + 18
                for b in made:
                    b.setFixedWidth(w)
            col.adjustSize()
            col.show()
            self.cols.append(col)
        self.place()

    def place(self) -> None:
        if not self.cols or not _alive(self.area):      # (a placing queued before the window went)
            return
        t = self.target if self.target is not None and _alive(self.target) and self.target.isVisible() else self.area
        top_left = t.mapTo(self.area, t.rect().topLeft()) if t is not self.area else self.area.rect().topLeft()
        r = QRect(top_left, t.size())
        lift = 0          # the left column stands on the bottom-left row
        for col in self.cols:
            if col.side == "bottom-left":
                lift = col.sizeHint().height() + 6
        for col in self.cols:
            col.adjustSize()
            h = min(col.sizeHint().height(), max(40, r.height() - 30))
            w = col.sizeHint().width()
            y = r.bottom() - h - self.BOTTOM - int(getattr(self.win, "edge_lift", 0) or 0)
            if col.side in ("left", "bottom-left"):
                x = r.left() + self.MARGIN
                if col.side == "left":
                    y -= lift
            elif col.side == "bottom-center":
                x = r.left() + (r.width() - w) // 2
                left = next((c for c in self.cols if c.side == "bottom-left"), None)
                if left is not None:      # never over the bottom-left row
                    x = max(x, r.left() + self.MARGIN + left.sizeHint().width() + 12)
            else:
                x = r.right() - w - self.MARGIN
            col.setGeometry(x, y, w, h)
            col.raise_()

    def eventFilter(self, obj, ev):  # noqa: N802
        if ev.type() in (QEvent.Resize, QEvent.LayoutRequest, QEvent.Show):
            QTimer.singleShot(0, self, self.place)
        return False


def next_step(project, camera) -> str:
    """One line saying what the artist does next."""
    if camera is None or not camera.footage:
        return "Step 1: Camera > Add New > Sequence Camera, then Browse in the Attribute Editor"
    points = list(project.points())
    tracked = [p for p in points if any(int(t.valid.sum()) >= 2 for t in p.tracks.values())]
    if not points:
        return "Step 2: F2, then Ctrl+click on the plate to make points"
    if not tracked:
        return f"Step 2: select the {len(points)} point(s) and press T to track"
    solved = [p for p in points if p.solved and not p.passive]
    if not solved:
        n = len(tracked)
        if n < 6:
            return f"{n} points tracked: a moving camera needs at least 6, better 12 or more"
        if n < 12:
            return f"{n} points tracked: enough to try Calc All From Scratch (Alt+C), 12 or more gives a safer result"
        return f"{n} points tracked: press Alt+C to calc the camera"
    err = sum(p.error_px for p in solved) / len(solved)
    return f"Solved: {len(solved)} points, average deviation {err:.2f} px. Next: Deviation Browser, F6 orientation, F5 lineup"


class HintLabel(QLabel):
    def __init__(self, window):
        super().__init__("")
        self.setObjectName("hint")
        self.setMinimumWidth(0)
        self.win = window
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self.refresh)
        window.session.subscribe(self._timer.start)
        window.active_camera_changed.connect(lambda _c: self._timer.start())
        self.refresh()

    def refresh(self) -> None:
        text = next_step(self.win.session.project, self.win.active_camera())
        self.setText(text)
        # 3DE's status line starts with the project; in that look the next step is
        # kept as the status line's tool tip
        if theme.studio():
            self.hide()
        elif not self.win.statusBar().currentMessage():      # (it would lie over the message)
            self.show()
        self.win.statusBar().setToolTip(f"Next step: {text}" if theme.studio() else "")
