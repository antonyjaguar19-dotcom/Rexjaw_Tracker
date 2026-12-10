"""3DEqualizer's menus, drawn by hand in the Studio look.

Qt's style sheets colour every entry of a menu alike; 3DE writes the entries
that run a script (and the menus made of them, Adjustment, Calc of the Lineup
view ...) in orange, its shortcuts as ``(Alt+1)`` and its submenu arrows as
outline triangles. Mark an action orange with ``action.setProperty("orange",
True)`` (or ``orange(action)``); for a whole menu, mark its ``menuAction()``.

``Style`` is the application style (Fusion underneath): it hands every menu and
menu bar to ``MenuPainter``, which paints them while the Studio look is on.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPointF, QRect, Qt
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QMenuBar, QProxyStyle, QStyle, QStyleFactory

from rexjaw.ui import theme


def orange(action, on: bool = True):
    """Write this entry (or, given a menu, its title) in 3DE's script orange."""
    a = action.menuAction() if isinstance(action, QMenu) else action
    a.setProperty("orange", bool(on))
    return action


def is_orange(action) -> bool:
    return bool(action.property("orange"))


def shortcut_text(action) -> str:
    """3DE writes shortcuts in brackets: ``(Alt+1)``."""
    text = action.text()
    sc = action.shortcut().toString(QKeySequence.NativeText)
    if not sc and "\t" in text:
        sc = text.split("\t", 1)[1]
    return f"({sc})" if sc else ""


class MenuPainter(QObject):
    """Paints QMenu and QMenuBar while the Studio look is on."""

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt name)
        if ev.type() != QEvent.Paint or not theme.studio():
            return False
        if isinstance(obj, QMenu):
            self.paint_menu(obj)
            return True
        if isinstance(obj, QMenuBar):
            self.paint_bar(obj)
            return True
        return False

    # ------------------------------------------------------------------ bars

    @staticmethod
    def paint_bar(bar: QMenuBar) -> None:
        p = QPainter(bar)
        p.fillRect(bar.rect(), QColor(theme.HEAD))
        p.setFont(bar.font())
        active = bar.activeAction()
        for a in bar.actions():
            if not a.isVisible() or a.isSeparator():
                continue
            r = bar.actionGeometry(a)
            if r.isEmpty() or not bar.rect().intersects(r):
                continue
            if a is active and a.isEnabled():
                p.fillRect(r, QColor(theme.TAB_ON))
            p.setPen(QColor(theme.INK_OFF if not a.isEnabled() else theme.ORANGE if is_orange(a) else theme.INK))
            p.drawText(r, Qt.AlignCenter | Qt.TextHideMnemonic, a.text().split("\t", 1)[0])
        p.end()

    # ----------------------------------------------------------------- menus

    @staticmethod
    def paint_menu(menu: QMenu) -> None:
        p = QPainter(menu)
        p.setRenderHint(QPainter.Antialiasing, False)
        rect = menu.rect()
        p.fillRect(rect, QColor(theme.HEAD))
        p.setPen(QColor(theme.EDGE_LO))
        p.drawRect(rect.adjusted(0, 0, -1, -1))
        acts = [a for a in menu.actions() if a.isVisible()]
        checks = any(a.isCheckable() for a in acts)
        icons = any(not a.icon().isNull() for a in acts)
        gutter = 18 if (checks or icons) else 0
        font = menu.font()
        small = menu.font()
        small.setPointSizeF(font.pointSizeF() * 0.8)
        active = menu.activeAction()
        for a in acts:
            r = menu.actionGeometry(a)
            if r.isEmpty():
                continue
            if a.isSeparator():
                y = r.center().y()
                p.setPen(QColor(theme.INK_OFF))
                p.drawLine(r.left() + 1, y, r.right() - 1, y)
                continue
            on = a.isEnabled()
            if a is active and on:
                p.fillRect(r, QColor(theme.TAB_ON))
            ink = QColor(theme.INK_OFF if not on else theme.ORANGE if is_orange(a) else theme.INK)
            if a.isCheckable():
                box = QRect(r.left() + 5, r.center().y() - 6, 12, 12)
                p.fillRect(box, QColor("#3a3a3a" if on else theme.BG))
                p.setPen(QColor(theme.EDGE_LO))
                p.drawRect(box.adjusted(0, 0, -1, -1))
                if a.isChecked():
                    p.setRenderHint(QPainter.Antialiasing, True)
                    p.setPen(QPen(QColor(theme.INK if on else theme.INK_OFF), 1.4))
                    b = box.adjusted(3, 3, -3, -3)
                    p.drawLine(b.topLeft(), b.bottomRight())
                    p.drawLine(b.topRight(), b.bottomLeft())
                    p.setRenderHint(QPainter.Antialiasing, False)
            elif not a.icon().isNull():
                a.icon().paint(p, QRect(r.left() + 3, r.center().y() - 7, 14, 14))
            text_r = r.adjusted(8 + gutter, 0, -8, 0)
            p.setFont(font)
            p.setPen(ink)
            p.drawText(text_r, Qt.AlignVCenter | Qt.AlignLeft | Qt.TextHideMnemonic,
                       a.text().split("\t", 1)[0])
            if a.menu() is not None:
                cy, x = r.center().y() + 0.5, r.right() - 12.5
                p.setRenderHint(QPainter.Antialiasing, True)
                p.setPen(QPen(ink, 1))
                p.setBrush(Qt.NoBrush)
                p.drawPolygon(QPolygonF([QPointF(x, cy - 5), QPointF(x, cy + 5), QPointF(x + 7, cy)]))
                p.setRenderHint(QPainter.Antialiasing, False)
                continue
            sc = shortcut_text(a)
            if sc:
                p.setFont(small)
                p.drawText(text_r, Qt.AlignVCenter | Qt.AlignRight, sc)
        p.end()


PAINTER = MenuPainter()


def paint_grip(p: QPainter, rect: QRect, horizontal: bool) -> None:
    """3DE's splitter: a black bar with three small dots in its middle."""
    p.fillRect(rect, QColor(theme.EDGE_LO))
    c = rect.center()
    for k in (-5, 0, 5):
        if horizontal:          # a bar across (panes above and below): dots side by side
            p.fillRect(c.x() + k - 1, c.y() - 1, 2, 2, QColor("#a0a09a"))
        else:
            p.fillRect(c.x() - 1, c.y() + k - 1, 2, 2, QColor("#a0a09a"))


class Style(QProxyStyle):
    """Fusion, with 3DE's menus (see MenuPainter) and splitters (paint_grip)."""

    GRIP = 4

    def pixelMetric(self, m, opt=None, w=None):  # noqa: N802
        if theme.studio() and m in (QStyle.PM_DockWidgetSeparatorExtent, QStyle.PM_SplitterWidth):
            return self.GRIP
        return super().pixelMetric(m, opt, w)

    def drawPrimitive(self, el, opt, p, w=None):  # noqa: N802
        if el == QStyle.PE_IndicatorDockWidgetResizeHandle and theme.studio():
            # State_Horizontal: the separator lies between panels side by side (a vertical bar)
            paint_grip(p, opt.rect, not (opt.state & QStyle.State_Horizontal))
            return
        super().drawPrimitive(el, opt, p, w)

    def drawControl(self, el, opt, p, w=None):  # noqa: N802
        if el == QStyle.CE_Splitter and theme.studio():
            paint_grip(p, opt.rect, not (opt.state & QStyle.State_Horizontal))
            return
        super().drawControl(el, opt, p, w)

    def __init__(self):
        super().__init__(QStyleFactory.create("Fusion"))

    def polish(self, arg):
        r = super().polish(arg)
        if isinstance(arg, (QMenu, QMenuBar)):
            arg.removeEventFilter(PAINTER)
            arg.installEventFilter(PAINTER)
        return r
