"""Object browser: the project tree of lenses, cameras, point groups and points."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QAbstractItemView, QMenu, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget

from rexjaw.api import Session
from rexjaw.core.scene import Node

ID_ROLE = Qt.UserRole + 1
_HEADERS = {"lens": "Lenses", "camera": "Cameras", "group": "Point Groups"}
_KIND_LABEL = {"camera": "camera", "object": "object", "mocap": "mocap"}


class ObjectBrowser(QWidget):
    selection_changed = Signal(list)  # list of node ids

    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Name", "Type"])
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.setColumnWidth(0, 200)
        self.tree.itemSelectionChanged.connect(self._emit_selection)
        self.tree.itemChanged.connect(self._renamed)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.tree)
        self.context_actions: list = []  # set by the main window
        self._building = False
        session.subscribe(self.rebuild)
        self.rebuild()

    # ------------------------------------------------------------------ build

    def rebuild(self) -> None:
        keep = set(self.selected_ids())
        expanded = self._expanded_ids()
        self._building = True
        self.tree.blockSignals(True)
        self.tree.clear()
        p = self.session.project
        root = self._item(None, p, "project")
        sections = {k: self._header(root, v) for k, v in _HEADERS.items()}
        for lens in p.lenses:
            self._item(sections["lens"], lens, "lens")
        for cam in p.cameras:
            self._item(sections["camera"], cam, "camera")
        for g in p.groups:
            gi = self._item(sections["group"], g, f"{_KIND_LABEL[g.kind]} group")
            for pt in g.points:
                self._item(gi, pt, "point")
        self.tree.expandToDepth(1)
        it = self._iter_items()
        for item in it:
            nid = item.data(0, ID_ROLE)
            if nid in expanded:
                item.setExpanded(True)
            if nid in keep:
                item.setSelected(True)
        self.tree.blockSignals(False)
        self._building = False
        if set(self.selected_ids()) != keep:
            self._emit_selection()

    def _header(self, parent: QTreeWidgetItem, text: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem(parent, [text, ""])
        item.setFlags(Qt.ItemIsEnabled)
        item.setForeground(0, QBrush(QColor("#8b9197")))
        return item

    def _item(self, parent: QTreeWidgetItem | None, node: Node, type_text: str) -> QTreeWidgetItem:
        item = QTreeWidgetItem([node.name, type_text])
        item.setData(0, ID_ROLE, node.id)
        flags = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        if node.KIND != "project":
            flags |= Qt.ItemIsEditable
        item.setFlags(flags)
        if node.KIND == "point":
            item.setForeground(0, QBrush(QColor(getattr(node, "color", "#ffffff"))))
        if parent is None:
            self.tree.addTopLevelItem(item)
        else:
            parent.addChild(item)
        return item

    def _iter_items(self):
        stack = [self.tree.topLevelItem(i) for i in range(self.tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            yield item
            stack.extend(item.child(i) for i in range(item.childCount()))

    def _expanded_ids(self) -> set[str]:
        return {i.data(0, ID_ROLE) for i in self._iter_items() if i.isExpanded() and i.data(0, ID_ROLE)}

    # -------------------------------------------------------------- selection

    def selected_ids(self) -> list[str]:
        return [i.data(0, ID_ROLE) for i in self.tree.selectedItems() if i.data(0, ID_ROLE)]

    def select(self, node_ids: list[str]) -> None:
        wanted = set(node_ids)
        self.tree.blockSignals(True)
        for item in self._iter_items():
            item.setSelected(item.data(0, ID_ROLE) in wanted)
        self.tree.blockSignals(False)
        self._emit_selection()

    def _emit_selection(self) -> None:
        if not self._building:
            self.selection_changed.emit(self.selected_ids())

    # ----------------------------------------------------------------- editing

    def _renamed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._building or column != 0:
            return
        nid = item.data(0, ID_ROLE)
        if not nid:
            return
        new = item.text(0).strip()
        node = self.session.project.try_find(nid)
        if node is None or not new or new == node.name:
            self.rebuild()
            return
        self.session.set_attr(nid, "name", new)

    def _context_menu(self, pos) -> None:
        menu = QMenu(self)
        for act in self.context_actions:
            if act is None:
                menu.addSeparator()
            else:
                menu.addAction(act)
        menu.exec(self.tree.viewport().mapToGlobal(pos))
