"""RexJaw Tracker look.

Four variants, switched in Options > Preferences > Look:

* **RexJaw** (the default): RexJaw's own look. Graphite panels, upright Segoe UI
  lettering, flat rounded controls and a teal accent for whatever is on,
  selected or current. The main menus sit along the top with the workspace
  tabs, the frame deck is a slim transport bar along the bottom.
* **3DE Classic** (``studio``): the look and layout matchmove artists know from
  3DEqualizer, kept as a template: flat mid greys, near-black panel headers,
  warm white italic lettering, orange for script and toggle entries, main menus
  and the big frame deck along the bottom.
* **Grey card** and **Dark room**: plain Bahnschrift looks.

Colour always means something:

    TRACKED green   a point is tracked or a value is good
    KEY     yellow  a key frame, the current item, or "look at this"
    INVALID red     invalid frame, too few points, large deviation
    ORANGE          tool (script) entries and on/off buttons of a view
                    (soft teal in RexJaw, 3DE orange in 3DE Classic)
    NOTICE          a remark in running text (yellow in RexJaw, amber elsewhere)
    ACCENT_UI       on, selected (teal in RexJaw)
    CURRENT         the current camera / point group in the browsers

Lettering: Inter in RexJaw (Segoe UI Variable, then Segoe UI where Inter is
not installed), Segoe UI italic in 3DE Classic, Bahnschrift in the other two.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

ASSETS = Path(__file__).resolve().parent / "assets"

# wells (lists, views, graphs) of the Grey card and Dark room variants
_WELLS = dict(BASE="#242524", PANEL="#313231", WELL_EDGE="#191a19", TEXT="#dedfd9", MUTED="#9b9c96",
              SELECT="#bccad6", SELECT_INK="#0e0f0e", VIEW_BG="#161716", VIEW3D_BG="#1f1f1f",
              HEAD="", FIELD="", ATTR_BG="", TAB="", TAB_ON="", ON="", ON_INK="", STATUS="", STATUS_INK="")

# Graphite + teal: RexJaw's own look
_REXJAW = dict(BG="#1f2228", RECESS="#181b20", BUTTON="#2a2f37", EDGE_HI="#363c46", EDGE_LO="#111317",
               INK="#d5dae1", INK_SOFT="#a7aeb8", INK_OFF="#636a74",
               BASE="#191c21", PANEL="#23272e", WELL_EDGE="#111317", TEXT="#e4e8ed", MUTED="#8a919b",
               SELECT="#1d4a46", SELECT_INK="#ffffff", VIEW_BG="#141619", VIEW3D_BG="#16191d",
               HEAD="#181b20", FIELD="#14171b", ATTR_BG="#1f2228", TAB="#23272e", TAB_ON="#2c323b",
               ON="#2bb3a3", ON_INK="#06110f", STATUS="#15181c", STATUS_INK="#8a919b",
               ORANGE="#7cc7bd", NOTICE="#ffcc00", ACCENT="#2bb3a3", PLAYHEAD="#2bb3a3", ACCENT_UI="#2bb3a3",
               ACCENT_HOVER="#3fcab9", HOVER="#2f353e", CURRENT="#45cdbc")
_CLASSIC_SHARED = dict(ORANGE="#ff7f00", NOTICE="#e8a33a", ACCENT="#f3f3ec", PLAYHEAD="#f3f3ec", ACCENT_UI="#ffcc00",
                       ACCENT_HOVER="#ffdd55", HOVER="#383838", CURRENT="#ffcc00")

VARIANTS = {
    "rexjaw": _REXJAW,
    "studio": dict(BG="#404040", RECESS="#252525", BUTTON="#2d2d2d", EDGE_HI="#4c4c4a", EDGE_LO="#0d0d0d",
                   INK="#fffff2", INK_SOFT="#cfcfcf", INK_OFF="#8c8c86",
                   BASE="#2d2d2d", PANEL="#252525", WELL_EDGE="#0d0d0d", TEXT="#fffff2", MUTED="#a0a09a",
                   SELECT="#515151", SELECT_INK="#ffcc00", VIEW_BG="#404040", VIEW3D_BG="#404040",
                   HEAD="#252525", FIELD="#47433c", ATTR_BG="#4d4d4d", TAB="#313131", TAB_ON="#515151",
                   ON="#c9c9c1", ON_INK="#1a1a1a", STATUS="#3e3e3e", STATUS_INK="#cfcfcf", **_CLASSIC_SHARED),
    "grey": dict(BG="#7c7d7b", RECESS="#6b6c6a", BUTTON="#8a8b89", EDGE_HI="#a5a6a4", EDGE_LO="#4d4e4c",
                 INK="#0e0f0e", INK_SOFT="#262725", INK_OFF="#5a5b59", **_WELLS, **_CLASSIC_SHARED),
    "dark": dict(BG="#3d3e3d", RECESS="#333433", BUTTON="#4b4c4b", EDGE_HI="#616261", EDGE_LO="#222322",
                 INK="#e2e3de", INK_SOFT="#b9bab5", INK_OFF="#7b7c79", **_WELLS, **_CLASSIC_SHARED),
}
LABELS = {"rexjaw": "RexJaw (default)", "studio": "3DE Classic (template)", "grey": "Grey card",
          "dark": "Dark room"}
DEFAULT = "rexjaw"

# the same in every variant
TRACKED = GOOD = "#74bd78"
KEY = "#ffcc00"
INVALID = BAD = "#e0604e"
CYAN = "#59ffff"

BG = RECESS = BUTTON = EDGE_HI = EDGE_LO = INK = INK_SOFT = INK_OFF = ""
BASE = PANEL = WELL_EDGE = TEXT = MUTED = SELECT = SELECT_INK = VIEW_BG = VIEW3D_BG = ""
HEAD = FIELD = ATTR_BG = TAB = TAB_ON = ON = ON_INK = STATUS = STATUS_INK = ""
ORANGE = NOTICE = ACCENT = PLAYHEAD = ACCENT_UI = ACCENT_HOVER = HOVER = CURRENT = ""
variant = DEFAULT
globals().update(VARIANTS[DEFAULT])

# a short message that must be noticed, readable on either window colour
NOTE_STYLE = f"background: {BASE}; color: {KEY}; padding: 4px 6px;"


_STYLE = None
_BASE_LOOK: dict = {}      # palette and letter size as the look defines them, see base_look()


def studio() -> bool:
    """The 3DE Classic look (3DE's lettering, menus, splitters and bottom menu bar)."""
    return variant == "studio"


def modern() -> bool:
    """RexJaw's own look (menus along the top, workspace tabs, slim transport bar)."""
    return variant == "rexjaw"


def tool_ui() -> bool:
    """Looks that carry the full tool set on the views (button columns on the view
    edges, colour menus): 3DE Classic and RexJaw. Grey card and Dark room are the
    older plain looks."""
    return variant in ("studio", "rexjaw")


def ui_font(size: float = 9.0, bold: bool = False) -> QFont:
    """The lettering of the current variant. Studio is italic and never bold
    (3DE has no bold lettering); it runs a little larger to match 3DE's size."""
    if studio():
        f = QFont("Segoe UI")
        f.setPointSizeF(size * 1.1)
        f.setItalic(True)
        f.setWeight(QFont.Normal)
        return f
    if modern():
        f = QFont(_modern_family())
        f.setPointSizeF(size)
        f.setWeight(QFont.DemiBold if bold else QFont.Normal)
        f.setHintingPreference(QFont.PreferFullHinting)
        return f
    family = "Bahnschrift" if "Bahnschrift" in QFontDatabase.families() else "Segoe UI"
    f = QFont(family)
    f.setPointSizeF(size)
    f.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return f


_FAMILY = None


def _modern_family() -> str:
    """Inter where installed, else Windows 11's Segoe UI Variable, else Segoe UI."""
    global _FAMILY
    if _FAMILY is None:
        have = set(QFontDatabase.families())
        _FAMILY = next((f for f in ("Inter", "Segoe UI Variable Text", "Segoe UI") if f in have), "Segoe UI")
    return _FAMILY


_HATCH = None


def hatch_brush():
    """3DE's fine diagonal hatch over its graphs, timelines and the frame deck."""
    global _HATCH
    if _HATCH is None:
        from PySide6.QtGui import QBrush, QPixmap

        pm = QPixmap(4, 4)
        pm.fill(QColor(0, 0, 0, 0))
        from PySide6.QtGui import QPainter

        q = QPainter(pm)
        q.setPen(QColor(255, 255, 255, 13))
        for i in range(4):
            q.drawPoint(i, 3 - i)
        q.end()
        _HATCH = QBrush(pm)
    return _HATCH


def paint_well(p, rect, colour: str | None = None) -> None:
    """Background of a graph, timeline or strip: in Studio 3DE's grey with its
    hatch, otherwise the plain well colour."""
    if studio():
        p.fillRect(rect, QColor(WELL_3DE))
        p.fillRect(rect, hatch_brush())
    else:
        p.fillRect(rect, QColor(colour or BASE))


WELL_3DE = "#393939"


def gl_rgb(name: str) -> tuple[float, float, float]:
    """A theme colour as 0..1 floats for glClearColor."""
    c = QColor(name)
    return c.redF(), c.greenF(), c.blueF()


def apply(app: QApplication, name: str | None = None) -> None:
    """Give the application the look `name` (None keeps the current one; an
    unknown name means the default)."""
    from rexjaw.ui.qt_safe import collector_held

    with collector_held():                   # Qt walks all widgets while our code runs, see there
        _apply(app, name)


def _apply(app: QApplication, name: str | None) -> None:
    global variant, NOTE_STYLE
    if name is not None:
        variant = name if name in VARIANTS else DEFAULT
    globals().update(VARIANTS[variant])
    NOTE_STYLE = f"background: {BASE}; color: {KEY}; padding: 4px 6px;"
    from rexjaw.ui import menu_look

    global _STYLE
    if _STYLE is None:
        _STYLE = menu_look.Style()       # Fusion, with 3DE's hand-drawn menus in Studio
    app.setStyle(_STYLE)
    app.setFont(ui_font())
    # Windows gives menus, the status bar, tips and headers fonts of their own
    for cls in ("QMenu", "QMenuBar", "QStatusBar", "QToolTip", "QHeaderView", "QMessageBox", "QTreeView",
                "QTableView", "QListView", "QAbstractItemView"):
        app.setFont(ui_font(), cls)
    pal = QPalette()
    for role, col in (
        (QPalette.Window, BG), (QPalette.WindowText, INK), (QPalette.Base, BASE),
        (QPalette.AlternateBase, "#303030" if studio() else "#1d2025" if modern() else "#2a2b2a"), (QPalette.ToolTipBase, BASE),
        (QPalette.ToolTipText, TEXT),
        (QPalette.Text, TEXT), (QPalette.Button, BUTTON), (QPalette.ButtonText, INK),
        (QPalette.Highlight, SELECT), (QPalette.HighlightedText, SELECT_INK), (QPalette.PlaceholderText, MUTED),
        (QPalette.Light, EDGE_HI), (QPalette.Dark, EDGE_LO), (QPalette.Link, INK),
    ):
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#6f706b"))
    for role in (QPalette.ButtonText, QPalette.WindowText):
        pal.setColor(QPalette.Disabled, role, QColor(INK_OFF))
    if modern():
        pal.setColor(QPalette.Disabled, QPalette.Text, QColor(INK_OFF))
        pal.setColor(QPalette.Base, QColor(FIELD))
    if studio():
        pal.setColor(QPalette.Base, QColor(FIELD))       # 3DE's warm number fields (spin boxes paint Base)
    app.setPalette(pal)
    _BASE_LOOK.update(palette=QPalette(pal), point=ui_font().pointSizeF())
    app.setStyleSheet(_sheet() + (_studio_sheet() if studio() else _modern_sheet() if modern() else ""))
    from rexjaw.ui.qt_safe import top_level_widgets

    for w in top_level_widgets():            # windows that place things by look (menus top or bottom);
        relook = getattr(w, "apply_look", None)      # hidden ones catch up when shown again
        if callable(relook) and w.isVisible():
            relook()


def base_look(app: QApplication) -> tuple[QPalette, float, str, str]:
    """The current look as it is defined: palette, letter size, 2D and 3D view
    background. The Preferences (brightness, font size, display background) start
    from these, never from what the application shows now, which may already hold
    their changes or belong to the look before a switch."""
    if not _BASE_LOOK:                       # no look applied yet (scripts, tests)
        _BASE_LOOK.update(palette=QPalette(app.palette()), point=app.font().pointSizeF())
    v = VARIANTS[variant]
    return QPalette(_BASE_LOOK["palette"]), _BASE_LOOK["point"], v["VIEW_BG"], v["VIEW3D_BG"]


def _sheet() -> str:
    raised = (f"border: 1px solid; border-color: {EDGE_HI} {EDGE_LO} {EDGE_LO} {EDGE_HI};")
    sunk = (f"border: 1px solid; border-color: {EDGE_LO} {EDGE_HI} {EDGE_HI} {EDGE_LO};")
    down = (ASSETS / ("down.svg" if variant == "grey" else "down_light.svg")).as_posix()
    # Studio draws its splitters itself (rexjaw.ui.menu_look.paint_grip): a rule here would win
    seps = "" if studio() else (f"QMainWindow::separator {{ background: {EDGE_LO}; width: 3px; height: 3px; }} "
                                f"QMainWindow::separator:hover {{ background: {INK}; }}")
    handles = "" if studio() else f"QSplitter::handle {{ background: {EDGE_LO}; }}"
    return f"""
    QMenuBar {{ background: {BG}; }}
    QMenuBar::item {{ padding: 3px 8px; background: transparent; }}
    QMenuBar::item:selected {{ background: {BASE}; color: {TEXT}; }}
    QMenuBar#paneMenu {{ background: {RECESS}; border-bottom: 1px solid {EDGE_LO}; }}
    QMenuBar#paneMenu::item {{ padding: 2px 7px; }}
    QMenu {{ background: {BUTTON}; {raised} padding: 2px; }}
    QMenu::item {{ padding: 3px 26px 3px 22px; }}
    QMenu::item:selected {{ background: {BASE}; color: {TEXT}; }}
    QMenu::item:disabled {{ color: {INK_OFF}; }}
    QMenu::separator {{ height: 1px; background: {EDGE_LO}; margin: 3px 4px; }}

    {seps}
    QStatusBar {{ background: {BG}; color: {INK_SOFT}; }}
    QStatusBar::item {{ border: none; }}

    QPushButton, QToolButton {{ background: {BUTTON}; color: {INK}; {raised} border-radius: 0;
        padding: 2px 8px; min-height: 15px; }}
    QPushButton:hover, QToolButton:hover {{ background: {EDGE_HI}; }}
    QPushButton:pressed, QToolButton:pressed, QPushButton:checked, QToolButton:checked {{
        background: {BASE}; color: {TEXT}; {sunk} }}
    QPushButton:disabled, QToolButton:disabled {{ background: {BG}; color: {INK_OFF};
        border-color: {RECESS}; }}
    QPushButton:focus {{ border-color: {INK}; }}
    QToolButton:autoRaise {{ background: transparent; border: 1px solid transparent; padding: 1px 4px; }}
    QToolButton:autoRaise:hover {{ background: {BUTTON}; }}
    QToolButton::menu-indicator {{ image: url({down}); subcontrol-position: right center; right: 3px;
        width: 8px; height: 8px; }}

    QLineEdit, QPlainTextEdit, QTextEdit {{ background: {BASE}; color: {TEXT}; {sunk} border-radius: 0;
        padding: 1px 4px; selection-background-color: {SELECT}; selection-color: {SELECT_INK}; }}
    QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {INK}; }}
    QSpinBox QLineEdit, QDoubleSpinBox QLineEdit, QComboBox QLineEdit {{ border: none; background: transparent; }}
    QComboBox {{ background: {BUTTON}; color: {INK}; {raised} border-radius: 0; padding: 1px 6px;
        min-height: 16px; }}
    QComboBox:hover {{ background: {EDGE_HI}; }}
    QComboBox:disabled {{ background: {BG}; color: {INK_OFF}; }}
    QComboBox::drop-down {{ border: none; width: 16px; }}
    QComboBox::down-arrow {{ image: url({down}); width: 9px; height: 9px; }}
    QComboBox QAbstractItemView {{ background: {BASE}; color: {TEXT}; border: 1px solid {WELL_EDGE};
        selection-background-color: {SELECT}; selection-color: {SELECT_INK}; }}

    QTreeView, QTableView, QListView {{ background: {BASE}; color: {TEXT}; {sunk}
        gridline-color: {PANEL}; outline: none; }}
    QTreeView::item, QListView::item {{ height: 18px; }}
    QTreeView::item:selected, QListView::item:selected, QTableView::item:selected {{
        background: {SELECT}; color: {SELECT_INK}; }}
    QHeaderView {{ background: {PANEL}; }}
    QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none;
        border-right: 1px solid {BASE}; padding: 2px 5px; }}
    QTableCornerButton::section {{ background: {PANEL}; border: none; }}

    QTabBar {{ background: {RECESS}; }}
    QTabBar::tab {{ background: {RECESS}; color: {INK}; border: none; border-right: 1px solid {EDGE_LO};
        padding: 4px 8px; }}
    QTabBar::tab:selected {{ background: {BG}; font-weight: 600; }}
    QTabBar::tab:hover:!selected {{ background: {BUTTON}; }}

    QGroupBox {{ border: none; border-top: 1px solid {EDGE_LO}; margin-top: 16px; padding-top: 4px; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 0; padding-right: 6px; color: {INK}; }}
    QProgressBar {{ background: {BASE}; color: {TEXT}; {sunk} text-align: center; min-height: 15px; }}
    QProgressBar::chunk {{ background: #4c7a50; }}
    {handles}
    QScrollArea {{ border: none; }}

    QScrollBar:vertical {{ background: {RECESS}; width: 11px; margin: 0; }}
    QScrollBar:horizontal {{ background: {RECESS}; height: 11px; margin: 0; }}
    QScrollBar::handle {{ background: {BUTTON}; {raised} }}
    QScrollBar::handle:vertical {{ min-height: 24px; }}
    QScrollBar::handle:horizontal {{ min-width: 24px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
    QToolTip {{ background: {BASE}; color: {TEXT}; border: 1px solid {WELL_EDGE}; padding: 3px 5px; }}

    QToolButton[art="true"] {{ padding: 0; }}

    #envBar {{ background: {RECESS}; }}
    #controlBar, #controlScroll {{ background: {BG}; }}
    #deckBar {{ background: {BG}; }}
    #hint {{ color: {INK}; padding-left: 6px; }}
    #sectionHead {{ background: transparent; border: none; border-bottom: 1px solid {EDGE_LO};
        text-align: left; padding: 4px 2px 2px 2px; font-weight: 600; color: {INK}; }}
    #sectionHead:hover {{ background: {BUTTON}; }}
    #sectionHead:checked {{ background: transparent; color: {INK}; border: none;
        border-bottom: 1px solid {EDGE_LO}; }}
    #nodeTitle {{ font-size: 11pt; font-weight: 600; padding: 3px 5px; }}
    #paneHeader {{ background: {RECESS}; }}
    #paneTitle {{ color: {INK}; }}
    #mainMenu {{ background: {RECESS}; }}
    #deckButton {{ background: {BG}; border: none; border-right: 1px solid {EDGE_LO}; padding: 0; }}
    #deckFrame {{ background: {BASE}; color: {TEXT}; border: none; border-right: 1px solid {EDGE_LO}; }}
    """


def _studio_sheet() -> str:
    """3DE's flat cells: one dark line round every control, no bevels, no bold."""
    flat = f"border: 1px solid {EDGE_LO};"
    check_x = (ASSETS / "check_x.svg").as_posix()
    lines = (ASSETS / "menu_lines.svg").as_posix()
    tri_c = (ASSETS / "tri_closed.svg").as_posix()
    tri_o = (ASSETS / "tri_open.svg").as_posix()
    return f"""
    QWidget {{ font-weight: normal; font-style: italic; }}
    QMainWindow, QDockWidget > QWidget {{ background: {BG}; }}

    QMenuBar, QMenuBar#paneMenu {{ background: {HEAD}; color: {INK}; border: none; spacing: 0; }}
    QMenuBar::item {{ padding: 2px 7px; color: {INK}; }}
    QMenuBar::item:selected, QMenuBar::item:pressed {{ background: {TAB_ON}; color: {INK}; }}
    QMenuBar#mainMenu::item {{ padding: 3px 8px; }}
    QMenuBar#mainMenu, QMenuBar#paneMenu, #paneTitle {{ font-size: 11pt; }}
    QMenuBar#paneMenu {{ padding: 0; margin: 0; }}
    QMenuBar#paneMenu::item {{ padding: 0px 7px; margin: 0; }}
    QMenu {{ background: {HEAD}; color: {INK}; border: 1px solid {EDGE_LO}; padding: 1px; }}
    QMenu::item {{ padding: 2px 26px 2px 8px; background: transparent; }}
    QMenu::item:selected {{ background: {TAB_ON}; color: {INK}; }}
    QMenu::item:disabled {{ color: {INK_OFF}; }}
    QMenu::separator {{ height: 1px; background: {INK_OFF}; margin: 2px 0; }}
    QMenu::indicator {{ width: 12px; height: 12px; left: 6px; }}
    QMenu::right-arrow {{ width: 10px; height: 10px; }}

    QStatusBar {{ background: {STATUS}; color: {STATUS_INK}; border-top: 1px solid {EDGE_LO}; }}
    QStatusBar QLabel {{ color: {STATUS_INK}; }}

    QPushButton, QToolButton {{ background: {BUTTON}; color: {INK}; {flat} border-radius: 2px;
        padding: 2px 7px; min-height: 15px; }}
    QPushButton:hover, QToolButton:hover {{ background: #383838; }}
    QPushButton:pressed, QToolButton:pressed {{ background: {TAB_ON}; color: {INK}; {flat} }}
    QPushButton:checked, QToolButton:checked {{ background: {ON}; color: {ON_INK}; {flat} }}
    QPushButton:disabled, QToolButton:disabled {{ background: {BG}; color: {INK_OFF}; border-color: #333333; }}
    QPushButton:focus {{ border-color: {INK_OFF}; }}
    QToolButton:autoRaise {{ background: transparent; border: 1px solid transparent; }}
    QToolButton:autoRaise:hover {{ background: {BUTTON}; }}
    QToolButton#headButton {{ background: transparent; border: none; padding: 0; min-height: 0; }}

    QLineEdit, QPlainTextEdit, QTextEdit {{ background: {FIELD}; color: {TEXT}; {flat}
        border-radius: 0; padding: 1px 4px; selection-background-color: {TAB_ON}; selection-color: {KEY}; }}
    QLineEdit:focus, QPlainTextEdit:focus {{ border-color: {INK_OFF}; }}
    QLineEdit:disabled {{ background: {TAB}; color: {INK_OFF}; }}
    QComboBox {{ background: {TAB}; color: {INK}; {flat} border-radius: 0; padding: 1px 6px; }}
    QComboBox:hover {{ background: #383838; }}
    QComboBox:disabled {{ background: {BG}; color: {INK_OFF}; }}

    QTreeView, QTableView, QListView {{ background: {BASE}; color: {TEXT}; border: 1px solid {EDGE_LO};
        alternate-background-color: #303030; }}
    QTreeView::item:hover, QListView::item:hover {{ background: #353535; }}
    QHeaderView, QHeaderView::section {{ background: {HEAD}; color: {INK}; }}
    QTreeView::branch:has-children:closed {{ image: url({tri_c}); }}
    QTreeView::branch:has-children:open {{ image: url({tri_o}); }}
    QTreeView#objectTree {{ background: {BASE}; border: none; }}
    QTreeView#objectTree::item {{ border-bottom: 1px solid #333333; padding: 0 2px; }}

    QTabBar {{ background: {TAB}; }}
    QTabBar::tab {{ background: {TAB}; color: {INK}; border: none; border-right: 1px solid {EDGE_LO};
        padding: 3px 12px; font-weight: normal; }}
    QTabBar::tab:selected {{ background: {TAB_ON}; font-weight: normal; }}
    QTabBar::tab:hover:!selected {{ background: #3a3a3a; }}

    QGroupBox {{ border-top: 1px solid {EDGE_LO}; }}
    QScrollBar:vertical {{ background: {BASE}; width: 10px; }}
    QScrollBar:horizontal {{ background: {BASE}; height: 10px; }}
    QScrollBar::handle {{ background: #5a5a58; border: 1px solid {EDGE_LO}; }}
    QToolTip {{ background: {HEAD}; color: {INK}; border: 1px solid {EDGE_LO}; }}
    QCheckBox::indicator {{ width: 12px; height: 12px; border: 1px solid {EDGE_LO}; background: #3a3a3a; }}
    QCheckBox::indicator:checked {{ background: #3a3a3a; image: url({check_x}); }}
    QCheckBox::indicator:disabled {{ background: {BG}; border-color: #333333; }}
    QComboBox::drop-down {{ border: none; width: 18px; }}
    QComboBox::down-arrow {{ image: url({lines}); width: 11px; height: 11px; }}

    #sectionHead {{ background: transparent; border: none; border-top: 1px solid #5c5c58;
        text-align: left; padding: 3px 2px 2px 2px; color: {INK}; font-weight: normal; font-size: 10.5pt; }}
    #sectionHead:hover {{ background: transparent; color: #ffffff; }}
    #sectionHead:checked {{ background: transparent; color: {INK}; border: none; border-top: 1px solid #5c5c58; }}
    #attrBody, QScrollArea > QWidget > QWidget#attrBody {{ background: {ATTR_BG}; }}
    QDialog {{ background: {ATTR_BG}; }}
    #attrTabs::tab {{ background: {TAB}; color: {INK}; border: none; border-right: 1px solid {EDGE_LO};
        padding: 3px 10px; font-size: 10.5pt; }}
    #attrTabs::tab:selected {{ background: {TAB_ON}; }}

    #paneHeader {{ background: {HEAD}; }}
    #paneTitle {{ color: {INK}; }}
    #mainMenu {{ background: {HEAD}; }}
    #deckBar {{ background: {BG}; border-top: 1px solid {EDGE_LO}; }}
    #deckButton {{ background: {BG}; color: {INK}; border: none; border-right: 1px solid {BUTTON};
        border-radius: 0; padding: 0; }}
    #deckButton:hover {{ background: #4a4a4a; }}
    #deckButton:pressed {{ background: {TAB_ON}; }}
    #deckFrame QLineEdit {{ background: #433f38; color: #ffffff; border: none; padding: 0;
        selection-background-color: #433f38; selection-color: #ffffff; }}
    #hidePanes {{ background: {HEAD}; color: {INK}; border: none; border-left: 1px solid {EDGE_LO};
        padding: 2px 12px; }}
    #hidePanes:checked {{ background: {TAB_ON}; color: {INK}; }}
    #nodeTitle {{ font-weight: normal; }}
    QToolButton#edgeButton {{ background: {BUTTON}; color: {INK}; font-size: 9pt; padding: 1px 4px;
        min-width: 74px; min-height: 16px; border: 1px solid {EDGE_LO}; border-radius: 2px; }}
    QToolButton#edgeButton[orange="true"] {{ color: {ORANGE}; }}
    QToolButton#edgeButton[big="true"] {{ font-size: 13pt; min-width: 72px; padding: 0px 8px; }}
    QToolButton#edgeButton[arrow="true"] {{ font-size: 9pt; min-width: 18px; }}
    QToolButton#edgeButton:checked {{ background: {ON}; color: {ON_INK}; }}
    QToolButton#edgeButton:disabled {{ color: {INK_OFF}; }}
    QPushButton#bigButton {{ font-size: 12pt; padding: 2px 12px; }}
    QPushButton#wideToggle {{ background: {TAB}; color: {INK}; font-size: 11pt; padding: 3px; }}
    QPushButton#wideToggle:checked {{ background: {ON}; color: {ON_INK}; }}
    #icSection {{ color: {INK_SOFT}; border-top: 1px solid #5c5c58; padding-top: 3px; }}
    """


def _modern_sheet() -> str:
    """RexJaw's own look: flat graphite surfaces, 4 px rounded controls, one
    hairline border, teal for on / selected / focus, upright lettering.

    Spin boxes are styled only when they show their arrows: any border or
    sub-control rule on a spin box without arrows squeezes its digits to 1 px
    (Qt); those keep the palette (Base = the field colour)."""
    a, ah = ACCENT_UI, ACCENT_HOVER
    line = f"border: 1px solid {EDGE_HI};"
    check = (ASSETS / "check_modern.svg").as_posix()
    down = (ASSETS / "down_modern.svg").as_posix()
    up = (ASSETS / "up_modern.svg").as_posix()
    tri_c = (ASSETS / "tri_closed_modern.svg").as_posix()
    tri_o = (ASSETS / "tri_open_modern.svg").as_posix()
    return f"""
    QWidget {{ font-style: normal; }}
    /* sizes 3DE Classic sets: named again so a live switch back drops them */
    QMenuBar#mainMenu, QMenuBar#paneMenu, #paneTitle, #sectionHead, QTabBar#attrTabs::tab,
    QPushButton#wideToggle, QToolButton#edgeButton {{ font-size: 9pt; }}
    QMainWindow, QDockWidget > QWidget {{ background: {BG}; }}
    QMainWindow::separator {{ background: {EDGE_LO}; width: 3px; height: 3px; }}
    QMainWindow::separator:hover {{ background: {a}; }}
    QSplitter::handle {{ background: {EDGE_LO}; }}
    QSplitter::handle:hover {{ background: {a}; }}

    QMenuBar, QMenuBar#paneMenu {{ background: transparent; color: {INK}; border: none; spacing: 1px; }}
    QMenuBar::item {{ padding: 3px 8px; border-radius: 4px; background: transparent; }}
    QMenuBar::item:selected, QMenuBar::item:pressed {{ background: {HOVER}; color: {TEXT}; }}
    QMenuBar#paneMenu::item {{ padding: 1px 7px; color: {INK_SOFT}; }}
    QMenuBar#paneMenu::item:selected {{ color: {TEXT}; }}
    QMenu {{ background: {PANEL}; color: {INK}; border: 1px solid {EDGE_HI}; border-radius: 6px; padding: 4px; }}
    QMenu::item {{ padding: 4px 26px 4px 10px; border-radius: 4px; }}
    QMenu::item:selected {{ background: {SELECT}; color: {TEXT}; }}
    QMenu::item:disabled {{ color: {INK_OFF}; }}
    QMenu::separator {{ height: 1px; background: {EDGE_HI}; margin: 4px 6px; }}

    QStatusBar {{ background: {STATUS}; color: {STATUS_INK}; border-top: 1px solid {EDGE_LO}; }}
    QStatusBar QLabel {{ color: {STATUS_INK}; padding: 0 6px; }}
    QStatusBar::item {{ border: none; border-right: 1px solid {EDGE_LO}; }}

    QPushButton, QToolButton {{ background: {BUTTON}; color: {INK}; {line} border-radius: 4px;
        padding: 3px 10px; min-height: 16px; }}
    QPushButton:hover, QToolButton:hover {{ background: {HOVER}; border-color: #48505b; color: {TEXT}; }}
    QPushButton:pressed, QToolButton:pressed {{ background: {EDGE_LO}; }}
    QPushButton:checked, QToolButton:checked {{ background: {a}; color: {ON_INK}; border-color: {a}; }}
    QPushButton:checked:hover, QToolButton:checked:hover {{ background: {ah}; border-color: {ah}; }}
    QPushButton:disabled, QToolButton:disabled {{ background: {PANEL}; color: {INK_OFF}; border-color: {PANEL}; }}
    QPushButton:focus {{ border-color: {a}; }}
    QPushButton:default {{ border-color: {a}; }}
    QToolButton:autoRaise {{ background: transparent; border: 1px solid transparent; padding: 2px 5px; }}
    QToolButton:autoRaise:hover {{ background: {HOVER}; }}
    QToolButton::menu-indicator {{ image: url({down}); subcontrol-position: right center; right: 4px;
        width: 8px; height: 8px; }}

    QLineEdit, QPlainTextEdit, QTextEdit, QAbstractSpinBox[buttonSymbols="UpDownArrows"] {{ background: {FIELD}; color: {TEXT}; {line}
        border-radius: 4px; padding: 2px 5px; selection-background-color: {SELECT}; selection-color: {TEXT}; }}
    QLineEdit:hover, QAbstractSpinBox[buttonSymbols="UpDownArrows"]:hover {{ border-color: #48505b; }}
    QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QAbstractSpinBox[buttonSymbols="UpDownArrows"]:focus {{ border-color: {a}; }}
    QLineEdit:disabled, QAbstractSpinBox[buttonSymbols="UpDownArrows"]:disabled {{ background: {PANEL}; color: {INK_OFF}; border-color: {PANEL}; }}
    QSpinBox QLineEdit, QDoubleSpinBox QLineEdit, QComboBox QLineEdit {{ border: none; background: transparent;
        padding: 0; }}
    QAbstractSpinBox[buttonSymbols="UpDownArrows"]::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: 15px;
        border: none; background: transparent; }}
    QAbstractSpinBox[buttonSymbols="UpDownArrows"]::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: 15px;
        border: none; background: transparent; }}
    QAbstractSpinBox[buttonSymbols="UpDownArrows"]::up-button:hover, QAbstractSpinBox[buttonSymbols="UpDownArrows"]::down-button:hover {{ background: {HOVER}; }}
    QAbstractSpinBox[buttonSymbols="UpDownArrows"]::up-arrow {{ image: url({up}); width: 8px; height: 8px; }}
    QAbstractSpinBox[buttonSymbols="UpDownArrows"]::down-arrow {{ image: url({down}); width: 8px; height: 8px; }}

    QComboBox {{ background: {BUTTON}; color: {INK}; {line} border-radius: 4px; padding: 2px 8px;
        min-height: 16px; }}
    QComboBox:hover {{ background: {HOVER}; border-color: #48505b; }}
    QComboBox:on {{ border-color: {a}; }}
    QComboBox:disabled {{ background: {PANEL}; color: {INK_OFF}; border-color: {PANEL}; }}
    QComboBox::drop-down {{ border: none; width: 18px; }}
    QComboBox::down-arrow {{ image: url({down}); width: 9px; height: 9px; }}
    QComboBox QAbstractItemView {{ background: {PANEL}; color: {TEXT}; border: 1px solid {EDGE_HI};
        selection-background-color: {SELECT}; selection-color: {TEXT}; outline: none; padding: 2px; }}

    QCheckBox, QRadioButton {{ spacing: 6px; }}
    QCheckBox::indicator, QRadioButton::indicator {{ width: 13px; height: 13px; border: 1px solid #4a525d;
        background: {FIELD}; border-radius: 3px; }}
    QRadioButton::indicator {{ border-radius: 7px; }}
    QCheckBox::indicator:hover, QRadioButton::indicator:hover {{ border-color: {a}; }}
    QCheckBox::indicator:checked {{ background: {a}; border-color: {a}; image: url({check}); }}
    QRadioButton::indicator:checked {{ background: {a}; border: 3px solid {FIELD}; outline: 1px solid {a}; }}
    QCheckBox::indicator:disabled {{ background: {PANEL}; border-color: {EDGE_HI}; }}

    QTreeView, QTableView, QListView {{ background: {BASE}; color: {TEXT}; border: none;
        alternate-background-color: #1d2025; gridline-color: {PANEL}; outline: none;
        selection-background-color: {SELECT}; selection-color: {TEXT}; }}
    QTreeView::item, QListView::item {{ min-height: 20px; }}
    QTreeView::item:hover, QListView::item:hover, QTableView::item:hover {{ background: #22262d; }}
    QTreeView::item:selected, QListView::item:selected, QTableView::item:selected {{
        background: {SELECT}; color: {TEXT}; }}
    QTreeView::branch:has-children:closed {{ image: url({tri_c}); }}
    QTreeView::branch:has-children:open {{ image: url({tri_o}); }}
    QTreeView#objectTree {{ border: none; }}
    QHeaderView {{ background: {PANEL}; border: none; }}
    QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none;
        border-right: 1px solid {EDGE_LO}; border-bottom: 1px solid {EDGE_LO}; padding: 3px 6px; }}
    QTableCornerButton::section {{ background: {PANEL}; border: none; }}

    QTabBar {{ background: transparent; }}
    QTabBar::tab {{ background: transparent; color: {INK_SOFT}; border: none;
        border-bottom: 2px solid transparent; padding: 5px 12px; }}
    QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {a}; }}
    QTabBar::tab:hover:!selected {{ color: {TEXT}; background: {HOVER}; }}
    QTabBar#attrTabs {{ background: {HEAD}; border-bottom: 1px solid {EDGE_LO}; }}
    QTabBar#attrTabs::tab {{ padding: 6px 8px; }}
    QDockWidget > QTabBar, QMainWindow > QTabBar {{ background: {HEAD}; }}

    QGroupBox {{ border: 1px solid {EDGE_HI}; border-radius: 6px; margin-top: 18px; padding: 8px 6px 6px 6px; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {MUTED}; }}
    QProgressBar {{ background: {FIELD}; color: {TEXT}; border: 1px solid {EDGE_HI}; border-radius: 4px;
        text-align: center; min-height: 14px; }}
    QProgressBar::chunk {{ background: {a}; border-radius: 3px; }}
    QSlider::groove:horizontal {{ height: 4px; background: {EDGE_HI}; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {a}; border-radius: 2px; }}
    QSlider::handle:horizontal {{ width: 12px; margin: -5px 0; border-radius: 6px; background: {TEXT}; }}

    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
    QScrollBar::handle {{ background: #3a414b; border: 2px solid transparent; border-radius: 5px;
        background-clip: padding; }}
    QScrollBar::handle:hover {{ background: #56606c; }}
    QScrollBar::handle:vertical {{ min-height: 28px; }}
    QScrollBar::handle:horizontal {{ min-width: 28px; }}
    QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {EDGE_HI}; border-radius: 4px;
        padding: 4px 7px; }}
    QDialog {{ background: {BG}; }}

    #topBar {{ background: {HEAD}; border-bottom: 1px solid {EDGE_LO}; }}
    QToolBar#topToolBar {{ background: {HEAD}; border: none; padding: 0; margin: 0; spacing: 0; }}
    #brand {{ color: {TEXT}; font-size: 11pt; font-weight: 600; padding: 0 10px 0 8px; }}
    #brandMark {{ background: {a}; border-radius: 3px; }}
    QMenuBar#mainMenu {{ background: transparent; }}
    QMenuBar#mainMenu::item {{ padding: 4px 9px; color: {INK}; }}
    #envBar {{ background: transparent; }}
    #hidePanes {{ background: transparent; color: {INK_SOFT}; border: 1px solid {EDGE_HI}; border-radius: 4px;
        padding: 2px 10px; margin: 0 6px; }}
    #hidePanes:hover {{ color: {TEXT}; background: {HOVER}; }}
    #hidePanes:checked {{ background: {a}; color: {ON_INK}; border-color: {a}; }}

    #paneHeader {{ background: {HEAD}; border-bottom: 1px solid {EDGE_LO}; }}
    #paneTitle {{ color: {TEXT}; font-weight: 600; }}
    QToolButton#headButton {{ background: transparent; border: none; padding: 0; min-height: 0; }}
    #controlBar, #controlScroll {{ background: {HEAD}; }}
    #hint {{ color: {STATUS_INK}; padding-left: 8px; }}
    #sectionHead {{ background: transparent; border: none; border-bottom: 1px solid {EDGE_HI}; border-radius: 0;
        text-align: left; padding: 6px 2px 3px 2px; color: {TEXT}; font-weight: 600; }}
    #sectionHead:hover {{ background: transparent; color: {ah}; }}
    #sectionHead:checked {{ background: transparent; color: {TEXT}; border: none; border-bottom: 1px solid {EDGE_HI}; }}
    #attrBody, QScrollArea > QWidget > QWidget#attrBody {{ background: {ATTR_BG}; }}
    #nodeTitle {{ font-size: 11pt; font-weight: 600; padding: 4px 6px; }}
    #icSection {{ color: {MUTED}; border-top: 1px solid {EDGE_HI}; padding-top: 4px; }}

    #deckBar {{ background: {HEAD}; border-top: 1px solid {EDGE_LO}; }}
    #deckButton {{ background: transparent; color: {INK}; border: none; border-radius: 4px; padding: 0; }}
    #deckButton:hover {{ background: {HOVER}; color: {TEXT}; }}
    #deckButton:pressed {{ background: {EDGE_LO}; }}
    #deckButton[play="true"] {{ background: {a}; color: {ON_INK}; }}
    #deckButton[play="true"]:hover {{ background: {ah}; }}
    #deckFrame {{ background: {FIELD}; border: none; padding: 0; }}
    #deckFrame QLineEdit {{ background: transparent; color: {TEXT}; border: none; padding: 0;
        selection-background-color: {SELECT}; selection-color: {TEXT}; }}

    #edgeColumn {{ background: transparent; }}
    QToolButton#edgeButton {{ background: rgba(20, 23, 28, 215); color: {INK}; font-size: 8.5pt;
        padding: 2px 8px; min-height: 17px; border: 1px solid rgba(255, 255, 255, 22); border-radius: 4px; }}
    QToolButton#edgeButton:hover {{ background: rgba(44, 50, 59, 235); color: {TEXT};
        border-color: rgba(255, 255, 255, 45); }}
    QToolButton#edgeButton[orange="true"] {{ color: {ORANGE}; }}
    QToolButton#edgeButton[big="true"] {{ font-size: 11pt; font-weight: 600; min-width: 72px; padding: 1px 12px; }}
    QToolButton#edgeButton[arrow="true"] {{ min-width: 18px; padding: 2px 4px; }}
    QToolButton#edgeButton:checked {{ background: {a}; color: {ON_INK}; border-color: {a}; }}
    QToolButton#edgeButton:disabled {{ color: {INK_OFF}; background: rgba(20, 23, 28, 160); }}
    QPushButton#bigButton {{ font-size: 11pt; font-weight: 600; padding: 4px 14px; background: {a};
        color: {ON_INK}; border-color: {a}; }}
    QPushButton#bigButton:hover {{ background: {ah}; }}
    QPushButton#wideToggle {{ padding: 4px; }}
    """
