"""Icons, drawn as 16 x 16 line art so they match each other and every screen scale.

Only actions with a symbol everybody knows get one (transport, keys, zoom, lock,
shapes). Matchmove verbs stay words: an invented picture for "End Point" would
only have to be learned.
"""
from __future__ import annotations

from functools import lru_cache

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from rexjaw.ui import theme

# F = filled shape, S = stroked line
_F = 'fill="{c}" stroke="none"'
_S = 'fill="none" stroke="{c}" stroke-width="1.5"'
ART: dict[str, str] = {
    "first": f'<path {_F} d="M2 3h2v10H2zM14 3v10L5 8z"/>',
    "last": f'<path {_F} d="M12 3h2v10h-2zM2 3v10l9-5z"/>',
    "prev": f'<path {_F} d="M10 3v10L4 8zM11 3h2v10h-2z"/>',
    "next": f'<path {_F} d="M6 3v10l6-5zM3 3h2v10H3z"/>',
    "play": f'<path {_F} d="M4 2.5v11L13 8z"/>',
    "back": f'<path {_F} d="M12 2.5v11L3 8z"/>',
    "pause": f'<path {_F} d="M4 3h3v10H4zM9 3h3v10H9z"/>',
    "stop": f'<path {_F} d="M3.5 3.5h9v9h-9z"/>',
    "loop": f'<path {_S} d="M4 5h7a3 3 0 0 1 0 6H5"/><path {_F} d="M7 8v6l-4-3z"/>',
    "key": f'<path {_F} d="M8 2l5 6-5 6-5-6z"/>',
    "prev_key": f'<path {_F} d="M10 3l4 5-4 5-4-5zM5 4v8L1 8z"/>',
    "next_key": f'<path {_F} d="M6 3l4 5-4 5-4-5zM11 4v8l4-4z"/>',
    "step_prev": f'<path {_S} d="M10 3L5 8l5 5"/>',
    "step_next": f'<path {_S} d="M6 3l5 5-5 5"/>',
    "cut_before": f'<path {_S} d="M9 2v12"/><path {_S} stroke-dasharray="2 2" d="M1 8h7"/><path {_S} d="M9 8h6"/>',
    "cut_after": f'<path {_S} d="M7 2v12"/><path {_S} d="M1 8h6"/><path {_S} stroke-dasharray="2 2" d="M8 8h7"/>',
    "mask": f'<path {_S} d="M2.5 4.5L7 2.5l6.5 3-1.5 7-7 1z"/>',
    "fit": f'<path {_S} d="M2 5V2h3M11 2h3v3M14 11v3h-3M5 14H2v-3"/><path {_F} d="M5 6h6v4H5z"/>',
    "one": f'<path {_S} d="M2 3.5h12v9H2z"/><path {_F} d="M4.2 6h1.6v4.5H4.2zM10.2 6h1.6v4.5h-1.6zM7.3 6.4h1.4v1.4H7.3zM7.3 8.9h1.4v1.4H7.3z"/>',
    "center3d": f'<circle {_S} cx="8" cy="8" r="4"/><path {_S} d="M8 1v4M8 11v4M1 8h4M11 8h4"/>',
    "viewall": f'<path {_S} d="M2 5V2h3M11 2h3v3M14 11v3h-3M5 14H2v-3"/><path {_F} d="M5 5h1.6v1.6H5zM9.4 6h1.6v1.6H9.4zM6.6 9.6h1.6v1.6H6.6z"/>',
    "lock": f'<path {_F} d="M3 7h10v7H3z"/><path {_S} d="M5.2 7V5a2.8 2.8 0 0 1 5.6 0v2"/>',
    "unlock": f'<path {_F} d="M3 7h10v7H3z"/><path {_S} d="M5.2 7V4.2a2.8 2.8 0 0 1 5.4-1"/>',
    "cube": f'<path {_S} d="M8 1.8l5.5 3v6.4L8 14.2l-5.5-3V4.800zM2.500 4.800L8 7.800l5.500-3M8 7.800v6.400"/>',
    "plane": f'<path {_S} d="M5 4h9.500l-3.500 8H1.500zM3.300 8h9.400M9.700 4l-3.500 8"/>',
    "undo": f'<path {_S} d="M4 6h6a3.500 3.500 0 0 1 0 7H6"/><path {_F} d="M6 2v8L1.500 6z"/>',
    "filter": f'<path {_S} d="M2 3h12L9.500 8.500V13l-3-1.500v-3z"/>',
    "open": f'<path {_S} d="M4 6l4 4 4-4"/>',
    "closed": f'<path {_S} d="M6 4l4 4-4 4"/>',
    "tri_open": f'<path {_S} d="M2.5 4.5h11L8 12.5z"/>',          # 3DE's open fold: an outline triangle down
    "tri_closed": f'<path {_S} d="M4.5 2.5v11l8-5.5z"/>',          # and closed: pointing right
    "close": f'<path {_S} d="M4.500 4.500l7 7M11.500 4.500l-7 7"/>',
}


def pixmap(name: str, color: str, size: int = 16, ratio: float = 2.0) -> QPixmap:
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">' + ART[name].replace("{c}", color) + "</svg>")
    pm = QPixmap(int(size * ratio), int(size * ratio))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    QSvgRenderer(QByteArray(svg.encode())).render(p, QRectF(0, 0, pm.width(), pm.height()))
    p.end()
    pm.setDevicePixelRatio(ratio)
    return pm


@lru_cache(maxsize=256)
def _icon(name: str, ink: str, off: str, on: str) -> QIcon:
    ic = QIcon()
    ic.addPixmap(pixmap(name, ink), QIcon.Normal, QIcon.Off)
    ic.addPixmap(pixmap(name, on), QIcon.Normal, QIcon.On)
    ic.addPixmap(pixmap(name, off), QIcon.Disabled, QIcon.Off)
    return ic


def icon(name: str) -> QIcon:
    """Icon for a button on the window grey; light when the button is pressed in."""
    return _icon(name, theme.INK, theme.INK_OFF, theme.TEXT)


def mark(name: str) -> QIcon:
    """A sign that stays ink in every button state (fold marks)."""
    return _icon(name, theme.INK, theme.INK_OFF, theme.INK)


def put(button, name: str) -> None:
    """Show an icon at its full size on a small button."""
    button.setProperty("art", True)
    button.setIcon(icon(name))
    button.setIconSize(QSize(16, 16))


# action id -> icon, for actions whose symbol is common knowledge
FOR_ACTION = {
    "track.stop": "stop", "track.one_back": "step_prev", "track.one_forward": "step_next",
    "track.prev_key": "prev_key", "track.next_key": "next_key", "track.toggle_key": "key",
    "track.cut_before": "cut_before", "track.cut_after": "cut_after", "track.mask_tool": "mask",
    "view.fit": "fit", "view.one_to_one": "one", "view3d.frame_selected": "center3d",
    "view3d.frame_all": "viewall", "curves.lock": "lock", "curves.unlock": "unlock",
    "curves.insert_key": "key", "view3d.add_cube": "cube", "view3d.add_plane": "plane",
    "view3d.lineup_undo_point": "undo",
}
