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

import json
import re
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetrics, QKeySequence, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QMenuBar, QProxyStyle, QStyle, QStyleFactory

from rexjaw.ui import theme

_VERSIONS_FILE = Path(__file__).with_name("script_versions.json")
_VERSIONS: dict[str, str] | None = None


def script_versions() -> dict[str, str]:
    global _VERSIONS
    if _VERSIONS is None:
        if _VERSIONS_FILE.is_file():
            raw = json.loads(_VERSIONS_FILE.read_text(encoding="utf-8"))
            _VERSIONS = {str(k): str(v) for k, v in raw.items() if str(v).startswith("v")}
        else:
            _VERSIONS = {}
    return _VERSIONS


def script_version(text: str) -> str:
    """Return 3DE's bundled script version (e.g. ``'v1.9'``) for ``text``, or ``''``."""
    vers = script_versions()
    base = text.split("\t", 1)[0].replace("&&", "&")
    ver = vers.get(base)
    if ver:
        return ver
    plain = re.sub(r"&(?!&)", "", base)
    return vers.get(plain, "")


def orange(action, on: bool = True):
    """Write this entry (or, given a menu, its title) in 3DE's script orange."""
    a = action.menuAction() if isinstance(action, QMenu) else action
    a.setProperty("orange", bool(on))
    if isinstance(action, QMenu):
        return action
    text = a.text()
    base, sep, tail = text.partition("\t")
    if on:
        ver = script_version(base)
        a.setProperty("script_version", ver or None)
        if ver:
            sc = a.shortcut().toString(QKeySequence.NativeText)
            if not sc and sep and tail and tail != ver and not tail.startswith(f"{ver}  ("):
                key = tail[1:-1] if (tail.startswith("(") and tail.endswith(")")) else tail
                a.setText(f"{base}\t{ver}  ({key})")
            else:
                a.setText(f"{base}\t{ver}")
    else:
        old = a.property("script_version")
        a.setProperty("script_version", None)
        if old and sep:
            if tail == old:
                a.setText(base)
            elif tail.startswith(f"{old}  (") and tail.endswith(")"):
                a.setText(f"{base}\t{tail[len(old) + 3:-1]}")
    return action


def is_orange(action) -> bool:
    return bool(action.property("orange"))


def shortcut_text(action) -> str:
    """3DE writes shortcuts in brackets: ``(Alt+1)``, and script versions right-aligned."""
    text = action.text()
    sc = action.shortcut().toString(QKeySequence.NativeText)
    ver = action.property("script_version") or ""
    if sc and ver:
        return f"{ver}  ({sc})"
    if sc:
        return f"({sc})"
    if "\t" not in text:
        return ver
    tail = text.split("\t", 1)[1]
    if ver and (tail == ver or tail.startswith(f"{ver}  (")):
        return tail
    return f"({tail})" if tail else ""


def painted() -> bool:
    """Menus are drawn by hand in 3DE Classic and in RexJaw's own look."""
    return theme.studio() or theme.modern()


class MenuPainter(QObject):
    """Paints QMenu and QMenuBar while the 3DE Classic or RexJaw look is on."""

    def eventFilter(self, obj, ev):  # noqa: N802 (Qt name)
        if ev.type() != QEvent.Paint or not painted():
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
        if theme.modern():
            MenuPainter.paint_bar_modern(bar)
            return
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
    def paint_bar_modern(bar: QMenuBar) -> None:
        p = QPainter(bar)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(bar.rect(), QColor(theme.HEAD))
        p.setFont(bar.font())
        active = bar.activeAction()
        pane = bar.objectName() == "paneMenu"
        for a in bar.actions():
            if not a.isVisible() or a.isSeparator():
                continue
            r = bar.actionGeometry(a)
            if r.isEmpty() or not bar.rect().intersects(r):
                continue
            hot = a is active and a.isEnabled()
            if hot:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(theme.HOVER))
                p.drawRoundedRect(r.adjusted(1, 3, -1, -3), 4, 4)
            col = (theme.INK_OFF if not a.isEnabled() else theme.ORANGE if is_orange(a)
                   else theme.TEXT if hot else theme.INK_SOFT if pane else theme.INK)
            p.setPen(QColor(col))
            p.drawText(r, Qt.AlignCenter | Qt.TextHideMnemonic, a.text().split("\t", 1)[0])
        p.end()

    @staticmethod
    def paint_menu_modern(menu: QMenu) -> None:
        p = QPainter(menu)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = menu.rect()
        p.fillRect(rect, QColor(theme.PANEL))
        p.setPen(QColor(theme.EDGE_HI))
        p.setBrush(Qt.NoBrush)
        p.drawRect(rect.adjusted(0, 0, -1, -1))
        acts = [a for a in menu.actions() if a.isVisible()]
        gutter = 20 if any(a.isCheckable() or not a.icon().isNull() for a in acts) else 0
        font = menu.font()
        small = menu.font()
        small.setPointSizeF(font.pointSizeF() * 0.9)
        active = menu.activeAction()
        for a in acts:
            r = menu.actionGeometry(a)
            if r.isEmpty():
                continue
            if a.isSeparator():
                y = r.center().y()
                p.setPen(QColor(theme.EDGE_HI))
                p.drawLine(r.left() + 6, y, r.right() - 6, y)
                continue
            on = a.isEnabled()
            if a is active and on:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(theme.SELECT))
                p.drawRoundedRect(r.adjusted(3, 0, -3, 0), 4, 4)
            ink = QColor(theme.INK_OFF if not on else theme.ORANGE if is_orange(a)
                         else theme.TEXT if a is active else theme.INK)
            if a.isCheckable():
                box = QRectF(r.left() + 9, r.center().y() - 6.5, 13, 13)
                checked = a.isChecked()
                p.setPen(QPen(QColor(theme.ACCENT_UI if checked else "#4a525d"), 1))
                p.setBrush(QColor(theme.ACCENT_UI if checked and on else theme.FIELD))
                if a.actionGroup() is not None and a.actionGroup().isExclusive():
                    p.drawEllipse(box)
                    if checked:
                        p.setPen(Qt.NoPen)
                        p.setBrush(QColor(theme.ON_INK))
                        p.drawEllipse(box.adjusted(4, 4, -4, -4))
                else:
                    p.drawRoundedRect(box, 3, 3)
                    if checked:
                        p.setPen(QPen(QColor(theme.ON_INK), 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                        p.drawPolyline(QPolygonF([QPointF(box.left() + 3, box.center().y() + 0.2),
                                                  QPointF(box.left() + 5.5, box.bottom() - 3.5),
                                                  QPointF(box.right() - 2.8, box.top() + 3.2)]))
            elif not a.icon().isNull():
                a.icon().paint(p, QRect(r.left() + 8, r.center().y() - 7, 14, 14))
            text_r = r.adjusted(12 + gutter, 0, -12, 0)
            p.setFont(font)
            p.setPen(ink)
            p.drawText(text_r, Qt.AlignVCenter | Qt.AlignLeft | Qt.TextHideMnemonic,
                       a.text().split("\t", 1)[0])
            if a.menu() is not None:
                cy, x = r.center().y() + 0.5, r.right() - 14.5
                p.setPen(QPen(ink, 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                p.setBrush(Qt.NoBrush)
                p.drawPolyline(QPolygonF([QPointF(x, cy - 4), QPointF(x + 4, cy), QPointF(x, cy + 4)]))
                continue
            sc = shortcut_text(a)
            if sc:
                if sc.startswith("(") and sc.endswith(")"):
                    sc = sc[1:-1]
                p.setFont(small)
                p.setPen(QColor(theme.INK_OFF if not on else theme.MUTED))
                p.drawText(text_r, Qt.AlignVCenter | Qt.AlignRight, sc)
        p.end()

    @staticmethod
    def paint_menu(menu: QMenu) -> None:
        if theme.modern():
            MenuPainter.paint_menu_modern(menu)
            return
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

    def sizeFromContents(self, ct, opt, sz, w=None):  # noqa: N802
        r = super().sizeFromContents(ct, opt, sz, w)
        if painted() and ct == QStyle.CT_MenuItem and isinstance(w, QMenu):
            for a in w.actions():
                if not a.isSeparator() and a.text() == opt.text:
                    sc = shortcut_text(a)
                    if sc:
                        left = a.text().split("\t", 1)[0]
                        fm = QFontMetrics(w.font())
                        small = w.font()
                        small.setPointSizeF(small.pointSizeF() * 0.8)
                        need = (64 if theme.modern() else 48) + fm.horizontalAdvance(left) + QFontMetrics(small).horizontalAdvance(sc)
                        if need > r.width():
                            r.setWidth(need)
                    break
        return r

    def polish(self, arg):
        r = super().polish(arg)
        if isinstance(arg, (QMenu, QMenuBar)):
            arg.removeEventFilter(PAINTER)
            arg.installEventFilter(PAINTER)
        return r
