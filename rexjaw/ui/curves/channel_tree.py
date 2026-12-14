"""Channel tree: every node with animated values and its channels.

Columns: name (in the channel's curve colour) and a lock column. Clicking the
lock cell of a channel locks or unlocks it; on a node row it locks or unlocks
all of that node's channels. Each click is one undo step. Read-only channels
(solve error, track quality, dynamic lens tables) show "ro" instead of a lock.

Selection decides what the curve view shows: selected channel rows, plus every
channel that has data under a selected node row.
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QHBoxLayout, QLineEdit, QToolButton, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from rexjaw.core.curves.channels import (
    ChannelRef, channel_color, channel_name, is_locked, node_channels, read, set_lock,
)
from rexjaw.core.scene import Point, PointGroup
from rexjaw.ui import theme

REF_ROLE = Qt.UserRole + 1
NODE_ROLE = Qt.UserRole + 2
LOCK_COL = 1


def lock_icon(closed: bool) -> QIcon:
    """Small padlock drawn here (no image files)."""
    pm = QPixmap(14, 14)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    col = QColor(theme.ACCENT) if closed else QColor(90, 96, 102)
    p.setPen(QPen(col, 1.6))
    path = QPainterPath()
    if closed:
        path.moveTo(4, 7)
        path.lineTo(4, 4.5)
        path.arcTo(QRectF(4, 1.5, 6, 6), 180, -180)
        path.lineTo(10, 7)
    else:
        path.moveTo(4, 7)
        path.lineTo(4, 4.5)
        path.arcTo(QRectF(4, 1.5, 6, 6), 180, -150)
    p.drawPath(path)
    p.setBrush(col if closed else Qt.NoBrush)
    p.drawRoundedRect(QRectF(2.5, 7, 9, 6), 1.2, 1.2)
    p.end()
    return QIcon(pm)


class ChannelTree(QWidget):
    channels_changed = Signal()   # what the curve view should show changed

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        # Curve Editor > View > 3D Rot/Pos Curves: the unfiltered solve (raw:) and the filtered curves
        self.show_raw = True
        self.show_filtered = True
        self.show_global = False       # object groups: world-space curves (Show Curves in Global Space)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search channels")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda _t: self._apply_filter())
        self.follow = QCheckBox("Follow selection")
        self.follow.setToolTip("Show only the objects selected in the Object Browser")
        self.follow.setChecked(True)
        self.follow.toggled.connect(lambda _v: self.rebuild())
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Channel", ""])
        self.tree.setColumnCount(2)
        self.tree.header().setStretchLastSection(False)
        self.tree.setColumnWidth(0, 190)
        self.tree.setColumnWidth(LOCK_COL, 26)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.itemSelectionChanged.connect(self._selection_changed)
        self.tree.itemClicked.connect(self._clicked)
        self.tree.itemExpanded.connect(lambda _i: None)

        def tbtn(text, tip, slot):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.clicked.connect(slot)
            return b

        self.b_isolate = tbtn("Isolate", "List only the selected channels (Ctrl+Shift+I toggles)", self.toggle_isolate)
        self.b_isolate.setCheckable(True)
        self.b_all = tbtn("Show all", "Clear the search and isolation", self.show_all)
        self.b_lock = tbtn("Lock", "Lock the selected channels (Ctrl+L)", lambda: self.lock_selected(True))
        self.b_unlock = tbtn("Unlock", "Unlock the selected channels (Ctrl+Shift+L)", lambda: self.lock_selected(False))
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        for b in (self.b_isolate, self.b_all, self.b_lock, self.b_unlock):
            row.addWidget(b)
        row.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.search)
        lay.addWidget(self.follow)
        lay.addWidget(self.tree, 1)
        lay.addLayout(row)
        self.browser_ids: list[str] = []
        self.isolated: set[ChannelRef] | None = None
        self._icons = {True: lock_icon(True), False: lock_icon(False)}
        self._building = False
        self.rebuild()

    # ------------------------------------------------------------------ build

    def set_browser_selection(self, ids: list[str]) -> None:
        self.browser_ids = list(ids)
        if self.follow.isChecked():
            self.rebuild()

    def _nodes(self):
        p = self.session.project
        ids = self.browser_ids if self.follow.isChecked() else []
        if ids:
            chosen = []
            for nid in ids:
                n = p.try_find(nid)
                if n is None or n.KIND == "project":
                    continue
                chosen.append(n)
                if isinstance(n, PointGroup):
                    chosen.extend(n.points)
            return list({n.id: n for n in chosen}.values())
        out = list(p.cameras) + list(p.lenses)
        out += [g for g in p.groups if g.kind != "camera" or g.curves]
        out += list(p.points())
        return out

    def _rotpos(self, node, chs: list[str]) -> list[str]:
        from rexjaw.core.curves.channels import GLOBAL, RAW

        motion = ("tx", "ty", "tz", "rx", "ry", "rz", "focal")
        if self.show_global and node.KIND == "group" and getattr(node, "kind", "") == "object":
            chs = [GLOBAL + c if c in motion else c for c in chs]
        if self.show_raw and self.show_filtered:
            return chs
        out = []
        for ch in chs:
            if ch.startswith(RAW) and ch[len(RAW):] in motion and not self.show_raw:
                continue
            if ch in motion and node.KIND in ("camera", "group") and not self.show_filtered:
                continue
            out.append(ch)
        return out

    def _signature(self):
        """What the tree shows: the same after an edit that changed none of it
        (a key moved, a point tracked) means no rebuild."""
        from rexjaw.ui.attribute_editor import channel_display_factor

        p = self.session.project
        out = [self.show_raw, self.show_filtered]
        for node in self._nodes():
            chs = self._rotpos(node, node_channels(p, node))
            if not chs:
                continue
            row = [node.id, node.name, getattr(node, "color", None)]
            for ch in chs:
                ref = ChannelRef(node.id, ch)
                row.append((ch, channel_name(p, ch), channel_display_factor(ch)[1], read(p, ref) is not None,
                            None if ref.readonly else is_locked(p, ref)))
            out.append(tuple(row))
        return tuple(out)

    def rebuild(self) -> None:
        sig = self._signature()
        if self.tree.topLevelItemCount() and sig == getattr(self, "_sig", None):
            return
        self._sig = sig
        keep = set(self.selected_refs(expand_nodes=False)) | {("n", i) for i in self._selected_node_ids()}
        expanded = {it.data(0, NODE_ROLE) for it in self._iter() if it.isExpanded() and it.data(0, NODE_ROLE)}
        first = not self.tree.topLevelItemCount()
        self._building = True
        self.tree.blockSignals(True)
        self.tree.clear()
        p = self.session.project
        for node in self._nodes():
            chs = self._rotpos(node, node_channels(p, node))
            if not chs:
                continue
            ni = QTreeWidgetItem([node.name, ""])
            ni.setData(0, NODE_ROLE, node.id)
            if isinstance(node, Point):
                ni.setForeground(0, QBrush(QColor(node.color)))
            kind = {"camera": "camera", "lens": "lens", "group": "object", "point": "point"}.get(node.KIND, node.KIND)
            ni.setToolTip(0, f"{node.name} ({kind})")
            self.tree.addTopLevelItem(ni)
            all_locked = True
            any_lockable = False
            for ch in chs:
                ref = ChannelRef(node.id, ch)
                from rexjaw.ui.attribute_editor import channel_display_factor

                _f, unit = channel_display_factor(ch)
                label = channel_name(p, ch) + (f" ({unit})" if unit else "")
                ci = QTreeWidgetItem([label, ""])
                ci.setData(0, REF_ROLE, ref)
                has = read(p, ref) is not None
                col = QColor(channel_color(ch))
                if not has:
                    col.setAlpha(110)
                ci.setForeground(0, QBrush(col))
                ci.setToolTip(0, ch + ("" if has else "  (no keys yet: insert a key to animate)"))
                if ref.readonly:
                    ci.setText(LOCK_COL, "ro")
                    ci.setForeground(LOCK_COL, QBrush(QColor(theme.MUTED)))
                    ci.setToolTip(LOCK_COL, "Read-only")
                else:
                    lk = is_locked(p, ref)
                    any_lockable = True
                    all_locked &= lk
                    ci.setIcon(LOCK_COL, self._icons[lk])
                    ci.setToolTip(LOCK_COL, "Locked: filters and edit tools leave it alone" if lk else "Click to lock")
                ni.addChild(ci)
                if ref in keep:
                    ci.setSelected(True)
            ni.setIcon(LOCK_COL, self._icons[any_lockable and all_locked])
            ni.setToolTip(LOCK_COL, "Lock or unlock every channel of this object")
            if node.id in expanded or (first and len(self._nodes()) <= 4):
                ni.setExpanded(True)
            if ("n", node.id) in keep:
                ni.setSelected(True)
        self.tree.blockSignals(False)
        self._building = False
        self._apply_filter()
        self.channels_changed.emit()

    def _iter(self):
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            yield top
            for j in range(top.childCount()):
                yield top.child(j)

    def _apply_filter(self) -> None:
        text = self.search.text().strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            node_match = not text or text in top.text(0).lower()
            any_child = False
            for j in range(top.childCount()):
                c = top.child(j)
                ref = c.data(0, REF_ROLE)
                show = node_match or text in c.text(0).lower() or text in ref.channel.lower()
                if self.isolated is not None:
                    show = show and ref in self.isolated
                c.setHidden(not show)
                any_child |= show
            top.setHidden(not any_child)
            if text and any_child:
                top.setExpanded(True)

    # -------------------------------------------------------------- selection

    def _selected_node_ids(self) -> list[str]:
        return [it.data(0, NODE_ROLE) for it in self.tree.selectedItems() if it.data(0, NODE_ROLE)]

    def selected_refs(self, expand_nodes: bool = True) -> list[ChannelRef]:
        """Channels the view should show: selected channel rows and, for a
        selected node row, its channels that have data (visible rows only)."""
        out: list[ChannelRef] = []
        p = self.session.project
        for it in self.tree.selectedItems():
            ref = it.data(0, REF_ROLE)
            if ref is not None:
                if not it.isHidden():
                    out.append(ref)
            elif expand_nodes:
                for j in range(it.childCount()):
                    c = it.child(j)
                    r = c.data(0, REF_ROLE)
                    if not c.isHidden() and read(p, r) is not None:
                        out.append(r)
        return list(dict.fromkeys(out))

    def all_refs(self) -> list[ChannelRef]:
        return [it.data(0, REF_ROLE) for it in self._iter() if it.data(0, REF_ROLE) is not None]

    def select_refs(self, refs) -> None:
        want = set(refs)
        self.tree.blockSignals(True)
        for it in self._iter():
            it.setSelected(it.data(0, REF_ROLE) in want)
            if it.data(0, REF_ROLE) in want and it.parent() is not None:
                it.parent().setExpanded(True)
        self.tree.blockSignals(False)
        self.channels_changed.emit()

    def _selection_changed(self) -> None:
        if not self._building:
            self.channels_changed.emit()

    # -------------------------------------------------------------- actions

    def _clicked(self, item: QTreeWidgetItem, col: int) -> None:
        if col != LOCK_COL:
            return
        ref = item.data(0, REF_ROLE)
        p = self.session.project
        if ref is not None:
            if not ref.readonly:
                set_lock(self.session, [ref], not is_locked(p, ref))
            return
        refs = [item.child(j).data(0, REF_ROLE) for j in range(item.childCount())]
        refs = [r for r in refs if not r.readonly]
        if refs:
            set_lock(self.session, refs, not all(is_locked(p, r) for r in refs))

    def lock_selected(self, locked: bool) -> int:
        """Lock / unlock every selected channel (a selected node row = all its channels)."""
        refs = set(self.selected_refs(expand_nodes=False))
        for it in self.tree.selectedItems():
            if it.data(0, NODE_ROLE):
                refs.update(it.child(j).data(0, REF_ROLE) for j in range(it.childCount()))
        return set_lock(self.session, refs, locked)

    def toggle_isolate(self) -> None:
        if self.isolated is None:
            sel = self.selected_refs()
            self.isolated = set(sel) if sel else None
        else:
            self.isolated = None
        self.b_isolate.setChecked(self.isolated is not None)
        self._apply_filter()
        self.channels_changed.emit()

    def show_all(self) -> None:
        self.isolated = None
        self.b_isolate.setChecked(False)
        self.search.clear()
        self._apply_filter()
        self.channels_changed.emit()
