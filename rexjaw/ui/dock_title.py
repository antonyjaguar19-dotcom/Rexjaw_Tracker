"""A panel's header, as in 3DEqualizer: the panel's name, its own menus
("Edit  View  Config"), then small up / down / close marks at the right end.

The up and down marks put the previous or next panel in this panel's place
(3DE's pane arrows); close hides the panel. Drag the empty part of the strip to
move the panel, double-click it to float it. A floating panel shows left and
right marks instead, as 3DE's own windows do.
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QDockWidget, QHBoxLayout, QLabel, QMenuBar, QToolButton, QWidget

from rexjaw.ui import theme

HEIGHT = 26


class HeadButton(QToolButton):
    """A small light square with a dark mark: up / down / left / right / close."""

    def __init__(self, kind: str, tip: str, parent=None):
        super().__init__(parent)
        self.kind = kind
        self.setToolTip(tip)
        self.setFixedSize(19, HEIGHT - 2)
        self.setFocusPolicy(Qt.NoFocus)
        self.setObjectName("headButton")
        self.setCursor(Qt.ArrowCursor)

    def sizeHint(self) -> QSize:
        return QSize(19, HEIGHT - 2)

    def paintEvent(self, _e) -> None:
        if theme.modern():
            self._paint_modern()
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        s = 13.0
        r = QRectF((self.width() - s) / 2, (self.height() - s) / 2, s, s)
        face = QColor(theme.INK)
        if self.isDown():
            face = face.darker(140)
        elif self.underMouse():
            face = face.lighter(105)
        p.setPen(QPen(QColor(theme.EDGE_LO), 1))
        p.setBrush(face)
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), 2, 2)
        c = r.center()
        mark = QColor(theme.RECESS)
        if self.kind == "close":
            p.setPen(QPen(mark, 1.7))
            d = 2.6
            p.drawLine(QPointF(c.x() - d, c.y() - d), QPointF(c.x() + d, c.y() + d))
            p.drawLine(QPointF(c.x() + d, c.y() - d), QPointF(c.x() - d, c.y() + d))
            return
        tri = {"up": ((0, -2.7), (3.4, 2.3), (-3.4, 2.3)), "down": ((0, 2.7), (3.4, -2.3), (-3.4, -2.3)),
               "left": ((-2.7, 0), (2.3, 3.4), (2.3, -3.4)), "right": ((2.7, 0), (-2.3, 3.4), (-2.3, -3.4))}
        p.setPen(Qt.NoPen)
        p.setBrush(mark)
        p.drawPolygon(QPolygonF([QPointF(c.x() + x, c.y() + y) for x, y in tri[self.kind]]))


    def _paint_modern(self) -> None:
        """RexJaw look: a thin glyph, a rounded hover cell (red for close)."""
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        s = 17.0
        r = QRectF((self.width() - s) / 2, (self.height() - s) / 2, s, s)
        hot = self.underMouse() or self.isDown()
        if hot:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#c4453a" if self.kind == "close" else theme.HOVER))
            p.drawRoundedRect(r, 4, 4)
        ink = QColor(theme.TEXT if hot else theme.MUTED)
        p.setPen(QPen(ink, 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        c = r.center()
        if self.kind == "close":
            d = 3.2
            p.drawLine(QPointF(c.x() - d, c.y() - d), QPointF(c.x() + d, c.y() + d))
            p.drawLine(QPointF(c.x() + d, c.y() - d), QPointF(c.x() - d, c.y() + d))
            return
        chev = {"up": ((-3.5, 1.8), (0, -1.8), (3.5, 1.8)), "down": ((-3.5, -1.8), (0, 1.8), (3.5, -1.8)),
                "left": ((1.8, -3.5), (-1.8, 0), (1.8, 3.5)), "right": ((-1.8, -3.5), (1.8, 0), (-1.8, 3.5))}
        p.drawPolyline(QPolygonF([QPointF(c.x() + x, c.y() + y) for x, y in chev[self.kind]]))

    def enterEvent(self, e) -> None:
        super().enterEvent(e)
        self.update()

    def leaveEvent(self, e) -> None:
        super().leaveEvent(e)
        self.update()


class TitleLabel(QLabel):
    """The panel's name; ``pressed`` when it is a menu (3DE's window menu)."""

    pressed = Signal()

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.is_menu = False

    def mousePressEvent(self, e) -> None:
        if self.is_menu and e.button() == Qt.LeftButton:
            self.pressed.emit()
            e.accept()
            return
        super().mousePressEvent(e)


class DockTitle(QWidget):
    """The header strip of one panel (QDockWidget title bar widget)."""

    def __init__(self, dock: QDockWidget):
        super().__init__(dock)
        self.dock = dock
        self.compact = False
        self.setObjectName("paneHeader")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.label = TitleLabel(dock.windowTitle())
        self.label.setObjectName("paneTitle")
        self.menu: QMenuBar | None = None
        self.b_prev = HeadButton("up", "Show the previous panel here")
        self.b_next = HeadButton("down", "Show the next panel here")
        self.b_close = HeadButton("close", "Close this panel")
        self.b_prev.clicked.connect(lambda: self._cycle(-1))
        self.b_next.clicked.connect(lambda: self._cycle(1))
        self.b_close.clicked.connect(dock.close)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 0, 2, 0)
        lay.setSpacing(0)
        lay.addWidget(self.label)
        lay.addSpacing(10)
        self._menu_at = lay.count()
        lay.addStretch(1)
        for b in (self.b_prev, self.b_next, self.b_close):
            lay.addWidget(b)
        dock.windowTitleChanged.connect(self.label.setText)
        dock.topLevelChanged.connect(self._floating)

    # ------------------------------------------------------------------ menus

    def set_title_menu(self, menu) -> None:
        """Clicking the panel's name opens this menu (3DE: "Deviation Browser" is a menu)."""
        self.title_menu = menu
        self.label.is_menu = True
        self.label.setCursor(Qt.PointingHandCursor)
        self.label.setToolTip(f"{self.dock.windowTitle()} menu")
        self.label.pressed.connect(self._open_title_menu)

    def _open_title_menu(self) -> None:
        self.title_menu.exec(self.label.mapToGlobal(self.label.rect().bottomLeft()))

    def set_menu(self, bar: QMenuBar) -> None:
        """Put the panel's own menus right after its name."""
        self.menu = bar
        bar.setParent(self)
        bar.setMinimumWidth(40)          # a narrow panel folds its menus into ">>"
        self.layout().insertWidget(self._menu_at, bar, 1)     # takes the room the stretch had

    # ------------------------------------------------------------------ state

    def set_compact(self, on: bool) -> None:
        """Behind a tab the tab carries the name: the strip keeps only menus and marks."""
        if on != self.compact:
            self.compact = on
            self.label.setVisible(not on)

    def _floating(self, floating: bool) -> None:
        self.b_prev.kind = "left" if floating else "up"
        self.b_next.kind = "right" if floating else "down"
        self.b_prev.update()
        self.b_next.update()
        if floating:
            self.set_compact(False)

    def sizeHint(self) -> QSize:
        return QSize(super().sizeHint().width(), HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(60, HEIGHT)

    def _cycle(self, step: int) -> None:
        win = self.dock.parent()
        swap = getattr(win, "swap_panel", None)
        if swap is not None:
            swap(self.dock, step)

    # ---------------------------------------------- the dock does drag / float

    def mousePressEvent(self, e) -> None:
        e.ignore()

    def mouseMoveEvent(self, e) -> None:
        e.ignore()

    def mouseReleaseEvent(self, e) -> None:
        e.ignore()

    def mouseDoubleClickEvent(self, e) -> None:
        e.ignore()
