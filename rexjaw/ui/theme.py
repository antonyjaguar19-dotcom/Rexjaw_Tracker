"""RexJaw Tracker look.

Three variants. **Studio** (the default) is the look matchmove artists know from
3DEqualizer: flat mid greys, near-black panel headers and menus, warm white
italic lettering, orange for script and toggle entries, light cells for
switches that are on. **Grey card** is the 18 % grey of a photographer's grey
card with black lettering; **Dark room** only darkens that window.

Colour always means something:

    TRACKED green   a point is tracked or a value is good
    KEY     yellow  a key frame, the current item, or "look at this"
    INVALID red     invalid frame, too few points, large deviation
    ORANGE          script-like entries and on/off buttons of a view (Studio)

Lettering is Segoe UI italic in Studio, Bahnschrift (the DIN road and
instrument face that ships with Windows) in the other two.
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

VARIANTS = {
    "studio": dict(BG="#404040", RECESS="#252525", BUTTON="#2d2d2d", EDGE_HI="#4c4c4a", EDGE_LO="#0d0d0d",
                   INK="#fffff2", INK_SOFT="#cfcfcf", INK_OFF="#8c8c86",
                   BASE="#2d2d2d", PANEL="#252525", WELL_EDGE="#0d0d0d", TEXT="#fffff2", MUTED="#a0a09a",
                   SELECT="#515151", SELECT_INK="#ffcc00", VIEW_BG="#404040", VIEW3D_BG="#404040",
                   HEAD="#252525", FIELD="#47433c", ATTR_BG="#4d4d4d", TAB="#313131", TAB_ON="#515151",
                   ON="#c9c9c1", ON_INK="#1a1a1a", STATUS="#3e3e3e", STATUS_INK="#cfcfcf"),
    "grey": dict(BG="#7c7d7b", RECESS="#6b6c6a", BUTTON="#8a8b89", EDGE_HI="#a5a6a4", EDGE_LO="#4d4e4c",
                 INK="#0e0f0e", INK_SOFT="#262725", INK_OFF="#5a5b59", **_WELLS),
    "dark": dict(BG="#3d3e3d", RECESS="#333433", BUTTON="#4b4c4b", EDGE_HI="#616261", EDGE_LO="#222322",
                 INK="#e2e3de", INK_SOFT="#b9bab5", INK_OFF="#7b7c79", **_WELLS),
}
LABELS = {"studio": "Studio (3DE look)", "grey": "Grey card", "dark": "Dark room"}
DEFAULT = "studio"

# the same in every variant
TRACKED = GOOD = "#74bd78"
KEY = "#ffcc00"
INVALID = BAD = "#e0604e"
ACCENT = PLAYHEAD = "#f3f3ec"
ORANGE = "#ff7f00"
CYAN = "#59ffff"

BG = RECESS = BUTTON = EDGE_HI = EDGE_LO = INK = INK_SOFT = INK_OFF = ""
BASE = PANEL = WELL_EDGE = TEXT = MUTED = SELECT = SELECT_INK = VIEW_BG = VIEW3D_BG = ""
HEAD = FIELD = ATTR_BG = TAB = TAB_ON = ON = ON_INK = STATUS = STATUS_INK = ""
variant = DEFAULT
globals().update(VARIANTS[DEFAULT])

# a short message that must be noticed, readable on either window colour
NOTE_STYLE = f"background: {BASE}; color: {KEY}; padding: 4px 6px;"


_STYLE = None


def studio() -> bool:
    return variant == "studio"


def ui_font(size: float = 9.0, bold: bool = False) -> QFont:
    """The lettering of the current variant. Studio is italic and never bold
    (3DE has no bold lettering); it runs a little larger to match 3DE's size."""
    if studio():
        f = QFont("Segoe UI")
        f.setPointSizeF(size * 1.1)
        f.setItalic(True)
        f.setWeight(QFont.Normal)
        return f
    family = "Bahnschrift" if "Bahnschrift" in QFontDatabase.families() else "Segoe UI"
    f = QFont(family)
    f.setPointSizeF(size)
    f.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return f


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
    global variant, NOTE_STYLE
    variant = name if name in VARIANTS else variant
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
        (QPalette.AlternateBase, "#2a2b2a" if not studio() else "#303030"), (QPalette.ToolTipBase, BASE),
        (QPalette.ToolTipText, TEXT),
        (QPalette.Text, TEXT), (QPalette.Button, BUTTON), (QPalette.ButtonText, INK),
        (QPalette.Highlight, SELECT), (QPalette.HighlightedText, SELECT_INK), (QPalette.PlaceholderText, MUTED),
        (QPalette.Light, EDGE_HI), (QPalette.Dark, EDGE_LO), (QPalette.Link, INK),
    ):
        pal.setColor(role, QColor(col))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor("#6f706b"))
    for role in (QPalette.ButtonText, QPalette.WindowText):
        pal.setColor(QPalette.Disabled, role, QColor(INK_OFF))
    if studio():
        pal.setColor(QPalette.Base, QColor(FIELD))       # 3DE's warm number fields (spin boxes paint Base)
    app.setPalette(pal)
    app.setStyleSheet(_sheet() + (_studio_sheet() if studio() else ""))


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
