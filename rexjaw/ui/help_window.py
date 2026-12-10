"""Windows > Online Help Window (Alt+9), laid out as 3DEqualizer's: the topics
on top, the text of the chosen one below.

The text is RexJaw's own, gathered from the program itself: every menu entry
with its shortcut and tip, every environment with its panels, every panel.
It is always as current as the build it runs in.
"""
from __future__ import annotations

import html
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QHBoxLayout,
    QPushButton,
    QSplitter,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

MANUAL = Path(__file__).resolve().parents[2] / "docs" / "RexJaw_Tracker_User_Manual.pdf"


def _entries(menu, depth: int = 0) -> list[str]:
    rows = []
    for a in menu.actions():
        if a.isSeparator() or not a.isVisible():
            continue
        text = html.escape(a.text().replace("&", "").split("\t")[0])
        sc = a.shortcut().toString()
        tip = a.statusTip() if a.statusTip() and a.statusTip() != a.text().replace("&", "") else ""
        line = f"<b>{text}</b>" + (f" <i>({html.escape(sc)})</i>" if sc else "")
        if tip:
            line += f" &mdash; {html.escape(tip)}"
        rows.append(f"<div style='margin-left:{14 * depth}px'>{line}</div>")
        if a.menu() is not None:
            rows += _entries(a.menu(), depth + 1)
    return rows


class HelpWindow(QWidget):
    def __init__(self, window):
        super().__init__(window, Qt.Window)
        self.setWindowTitle("RexJaw Online Help")
        self.resize(1000, 760)
        self.window_ = window
        self.topics = QTreeWidget()
        self.topics.setHeaderHidden(True)
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(True)
        split = QSplitter(Qt.Vertical)
        split.addWidget(self.topics)
        split.addWidget(self.text)
        split.setSizes([300, 460])
        manual = QPushButton("User Manual (PDF)...")
        manual.setEnabled(MANUAL.exists())
        manual.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(MANUAL))))
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(manual)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.addWidget(split, 1)
        lay.addLayout(row)
        self.pages: dict[int, str] = {}
        self._build()
        self.topics.currentItemChanged.connect(self._show)
        if self.topics.topLevelItemCount():
            self.topics.setCurrentItem(self.topics.topLevelItem(0))

    def _page(self, parent, title: str, body: str):
        it = QTreeWidgetItem([title])
        if parent is None:
            self.topics.addTopLevelItem(it)
        else:
            parent.addChild(it)
        self.pages[id(it)] = f"<h3>{html.escape(title)}</h3>{body}"
        it.setData(0, Qt.UserRole, id(it))
        return it

    def _build(self) -> None:
        w = self.window_
        from rexjaw.ui.environments import ENVIRONMENTS

        main = self._page(None, "RexJaw Main Window",
                          "<p>The main menus run along the bottom, above the frame deck and the status line. "
                          "Entries in orange run a tool of their own (3DE runs these as scripts).</p>")
        for a in w.main_menu.actions():
            if a.menu() is not None:
                self._page(main, a.text().replace("&", "") + " Menu", "".join(_entries(a.menu())))
        envs = self._page(None, "Environments",
                          "<p>An environment is a set of panels around the views, for one step of the job. "
                          "Environments &gt; Reset to Defaults puts its panels back.</p>")
        docks = {d.objectName(): d for d in w.docks}
        for e in ENVIRONMENTS:
            names = [docks[n].windowTitle() for n in e.docks() if n in docks]
            body = (f"<p>{html.escape(e.tip)}</p>" if e.tip else "") + (
                f"<p>Shortcut: <b>{html.escape(e.key)}</b></p>" if e.key else "") + (
                "<p>Panels: " + html.escape(", ".join(names)) + "</p>" if names else "<p>The views only.</p>")
            self._page(envs, e.label, body)
        panels = self._page(None, "Panels", "<p>Every panel can float, be closed, or be stacked with others; "
                                            "its header holds its menus.</p>")
        for d in sorted(w.docks, key=lambda d: d.windowTitle()):
            widget = getattr(d, "panel", None) or d.widget()
            tip = (widget.toolTip() or widget.whatsThis()) if widget is not None else ""
            menus = getattr(d, "pane_menu", None)
            body = f"<p>{html.escape(tip)}</p>" if tip else ""
            if menus is not None:
                for m in menus.actions():
                    if m.menu() is not None:
                        body += f"<p><b>{html.escape(m.text().replace('&', ''))}</b></p>" + "".join(
                            _entries(m.menu(), 1))
            self._page(panels, d.windowTitle(), body or "<p>No further notes.</p>")
        keys = []
        for aid, act in sorted(w.reg.actions.items(), key=lambda kv: kv[1].text().replace("&", "")):
            sc = act.shortcut().toString()
            if sc:
                keys.append(f"<tr><td>{html.escape(act.text().replace('&', ''))}</td>"
                            f"<td><b>{html.escape(sc)}</b></td></tr>")
        self._page(None, "Shortcuts", "<table cellspacing=4>" + "".join(keys) + "</table>"
                   "<p>Options &gt; Hotkeys changes them; right click a button to give it one.</p>")

    def _show(self, item, _old=None) -> None:
        if item is not None:
            self.text.setHtml(self.pages.get(item.data(0, Qt.UserRole), ""))
