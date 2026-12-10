"""Graph editor panel: channel tree, curve view, key tools, filters, curve maths.

What a tool works on ("targets"): the channels that have selected keys, and
only those keys; with no keys selected, every channel shown in the view, whole.
Locked and read-only channels are never changed; the status line says how many
were skipped.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QHBoxLayout, QLabel, QMenu, QMessageBox,
    QSplitter, QToolButton, QVBoxLayout, QWidget,
)

from rexjaw.core.curves import edit, filters
from rexjaw.core.curves import keys as K
from rexjaw.core.curves.channels import (
    DYNAMIC, ChannelData, ChannelRef, CommitResult, channel_label, commit, empty_data, error_channel,
    is_locked, read, static_value,
)
from rexjaw.core.scene import Point
from rexjaw.ui import theme
from rexjaw.ui.curves.channel_tree import ChannelTree
from rexjaw.ui.curves.curve_view import MODE_LABELS, MODES, CurveView

TANGENT_BUTTONS = (("Linear", "linear"), ("Flat", "flat"), ("Smooth", "smooth"), ("Step", "step"),
                   ("Broken", "broken"))


def _btn(text: str, tip: str, slot=None, checkable: bool = False) -> QToolButton:
    b = QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setAutoRaise(True)
    b.setCheckable(checkable)
    if slot is not None:
        b.clicked.connect(lambda _c=False: slot())
    return b


def _spin(value: float, lo: float, hi: float, decimals: int = 3, step: float = 0.1, width: int = 80) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setKeyboardTracking(False)
    s.setFixedWidth(width)
    return s


class GraphEditor(QWidget):
    status = Signal(str)

    def __init__(self, session, frame_source=lambda: 1, parent=None):
        super().__init__(parent)
        self.setProperty("hotkey_scope", "curves")     # hotkeys of the Curve Editor (rexjaw.ui.actions)
        self.session = session
        self.frame_source = frame_source
        self.clipboard: list[K.Clip] = []
        self.tree = ChannelTree(session)
        self.view = CurveView(session)
        self.tree.channels_changed.connect(self._channels_from_tree)
        self.view.edited.connect(self._report)
        self.view.context_menu_requested.connect(self._view_menu)
        self.tree.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.tree.customContextMenuRequested.connect(self._tree_menu)
        self._preview_on = False

        # ---- top bar: view, tools, tangents
        self.mode = QComboBox()
        for m in MODES:
            self.mode.addItem(MODE_LABELS[m], m)
        self.mode.setToolTip("Curves: real values. Normalised: every curve scaled to the same height. "
                             "Stacked: one lane per channel. Deviation: solve error of the points shown.")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.b_frame = _btn("Frame", "Frame the selected keys, or everything (Alt+G; double-click in the view)",
                            self.frame_selected)
        self.b_move = _btn("Move", "Drag moves keys (whole frames)", checkable=True)
        self.b_scale = _btn("Scale", "Drag scales keys about their centre", checkable=True)
        self.b_move.setChecked(True)
        grp = QButtonGroup(self)
        grp.setExclusive(True)
        grp.addButton(self.b_move)
        grp.addButton(self.b_scale)
        self.b_move.toggled.connect(lambda on: setattr(self.view, "tool", "move" if on else "scale"))
        self.b_insert = _btn("Key", "Insert a key at the current frame on the channels shown (Alt+B). "
                             "Ctrl+click in the view inserts at the cursor.", self.insert_key)
        self.b_delete = _btn("Delete", "Delete the selected keys", self.delete_keys)
        self.b_snap = _btn("To frame", "Move the selected keys so the first sits on the current frame",
                           self.snap_to_frame)
        self.tangent_buttons = []
        for label, mode in TANGENT_BUTTONS:
            b = _btn(label, f"Tangent mode of the selected keys: {label.lower()}", lambda m=mode: self.set_tangent(m))
            self.tangent_buttons.append(b)
        self.threshold = _spin(1.0, 0.0, 1e4, 2, 0.1, 70)
        self.threshold.setToolTip("Deviation view: frames with an error above this many pixels are marked red")
        self.threshold.valueChanged.connect(self._threshold_changed)
        self.threshold_label = QLabel("Over")
        top = QHBoxLayout()
        top.setContentsMargins(4, 2, 4, 0)
        top.setSpacing(2)
        top.addWidget(self.mode)
        top.addWidget(self.b_frame)
        top.addSpacing(8)
        for w in (self.b_move, self.b_scale, self.b_insert, self.b_delete, self.b_snap):
            top.addWidget(w)
        top.addSpacing(8)
        top.addWidget(QLabel("Tangents"))
        for b in self.tangent_buttons:
            top.addWidget(b)
        top.addSpacing(8)
        top.addWidget(self.threshold_label)
        top.addWidget(self.threshold)
        top.addWidget(QLabel("px"))
        top.addStretch(1)

        # ---- filter bar
        self.filter = QComboBox()
        for name, (label, _params) in filters.FILTERS.items():
            self.filter.addItem(label, name)
        self.filter.currentIndexChanged.connect(self._filter_changed)
        self.param_label = QLabel()
        self.param = _spin(2.0, 0, 1e6, 2, 0.5, 80)
        self.param.valueChanged.connect(lambda _v: self._refresh_preview())
        self.keys_only = QCheckBox("Selected keys only")
        self.keys_only.setToolTip("Filter only the span of the selected keys of each channel")
        self.keys_only.toggled.connect(lambda _v: self._refresh_preview())
        self.b_preview = _btn("Preview", "Show the filtered curves over the originals without changing anything",
                              self.toggle_preview, checkable=True)
        self.b_apply = _btn("Apply", "Write the filter to the channels (one undo step)", self.apply_filter)
        self.b_cancel = _btn("Cancel", "Drop the preview; nothing changes", self.cancel_preview)
        frow = QHBoxLayout()
        frow.setContentsMargins(4, 0, 4, 0)
        frow.setSpacing(4)
        frow.addWidget(QLabel("Filter"))
        frow.addWidget(self.filter)
        frow.addWidget(self.param_label)
        frow.addWidget(self.param)
        frow.addWidget(self.keys_only)
        frow.addWidget(self.b_preview)
        frow.addWidget(self.b_apply)
        frow.addWidget(self.b_cancel)
        frow.addStretch(1)

        # ---- curve maths
        self.offset_amount = _spin(0.0, -1e9, 1e9, 4, 0.1, 90)
        self.scale_amount = _spin(1.0, -1e6, 1e6, 4, 0.1, 80)
        mrow = QHBoxLayout()
        mrow.setContentsMargins(4, 0, 4, 2)
        mrow.setSpacing(4)
        mrow.addWidget(QLabel("Maths"))
        mrow.addWidget(self.offset_amount)
        mrow.addWidget(_btn("Offset", "Add this amount to the targets", self.offset))
        mrow.addWidget(self.scale_amount)
        mrow.addWidget(_btn("Scale", "Multiply the targets by this factor about their mean", self.scale))
        mrow.addWidget(_btn("Average", "Average two channels: both get the mean of the two", self.average))
        mrow.addSpacing(8)
        mrow.addWidget(_btn("Copy", "Copy the selected keys (or whole curves)", self.copy))
        mrow.addWidget(_btn("Paste", "Paste at the current frame onto the channels shown", self.paste_at_frame))
        mrow.addWidget(_btn("Paste in place", "Paste on the frames the keys were copied from", self.paste_in_place))
        mrow.addStretch(1)
        self.status_label = QLabel("")
        self.status_label.setStyleSheet(f"color: {theme.MUTED};")
        mrow.addWidget(self.status_label)

        # 3DE: the curves left, the channel list on the right with View All under it
        self.b_view_all = _btn("View All", "Frame every curve shown", self.view.frame_all)
        self.tree.layout().addWidget(self.b_view_all)
        split = QSplitter(Qt.Horizontal)
        if theme.studio():
            split.addWidget(self.view)
            split.addWidget(self.tree)
            split.setStretchFactor(0, 1)
            split.setSizes([700, 240])
        else:
            split.addWidget(self.tree)
            split.addWidget(self.view)
            split.setStretchFactor(1, 1)
            split.setSizes([240, 700])
        # the tool rows sit in widgets: 3DE's Curve Editor shows none of them
        # (set_tool_rows), its Edit menu opens them as dialogs (tool_dialog)
        self.top_bar, self.filter_bar, self.maths_bar = QWidget(), QWidget(), QWidget()
        for w, row in ((self.top_bar, top), (self.filter_bar, frow), (self.maths_bar, mrow)):
            w.setLayout(row)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.top_bar)
        lay.addWidget(split, 1)
        lay.addWidget(self.filter_bar)
        lay.addWidget(self.maths_bar)
        self._dialogs: dict[str, QDialog] = {}
        self._filter_changed()
        self._mode_changed()
        session.subscribe(self.refresh)

    # ------------------------------------------------------------- 3DE look

    def set_tool_rows(self, visible: bool) -> None:
        """Show or hide RexJaw's tool rows (3DE's Curve Editor has none)."""
        for w in (self.top_bar, self.filter_bar, self.maths_bar):
            if w.parent() is self:
                w.setVisible(visible)

    def tool_dialog(self, which: str) -> QDialog:
        """One tool row in a small window of its own ("filter": Filter Curves...,
        "maths": Transform Curves...); it goes back when the window closes."""
        bar = {"filter": self.filter_bar, "maths": self.maths_bar}[which]
        d = self._dialogs.get(which)
        if d is None:
            d = QDialog(self)
            d.setWindowTitle({"filter": "Filter Curves", "maths": "Transform Curves"}[which])
            QVBoxLayout(d)
            self._dialogs[which] = d

            def back(_r=0, bar=bar, d=d):
                d.layout().removeWidget(bar)
                bar.setParent(self)
                self.layout().addWidget(bar)
                bar.setVisible(self.top_bar.isVisible())

            d.finished.connect(back)
        d.layout().addWidget(bar)
        bar.show()
        d.show()
        d.raise_()
        return d

    # ------------------------------------------------------------------ state

    def refresh(self) -> None:
        """After any project change: rebuild the tree, re-read curves, keep the preview fresh."""
        self.tree.rebuild()
        self.view.reload()
        self._update_deviation()
        if self._preview_on:
            self._refresh_preview()

    def set_frame(self, f: int) -> None:
        self.view.set_frame(f)

    def _channels_from_tree(self) -> None:
        self.view.set_channels(self.tree.selected_refs())
        self._update_deviation()
        if self._preview_on:
            self._refresh_preview()

    def _mode_changed(self) -> None:
        mode = self.mode.currentData()
        dev = mode == "deviation"
        self.threshold.setVisible(dev)
        self.threshold_label.setVisible(dev)
        self._update_deviation()
        self.view.set_mode(mode)

    def _threshold_changed(self, v: float) -> None:
        self.view.threshold = float(v)
        self.view.update()

    def _update_deviation(self) -> None:
        """Error channels of the points whose channels are shown (or selected in the tree)."""
        p = self.session.project
        ids = [r.node_id for r in self.tree.selected_refs()] + self.tree._selected_node_ids()
        pts = [n for n in (p.try_find(i) for i in dict.fromkeys(ids)) if isinstance(n, Point)]
        if not pts:
            pts = [n for n in (p.try_find(i) for i in self.tree.browser_ids) if isinstance(n, Point)]
        if not pts:
            pts = [pt for pt in p.points() if pt.solved]
        refs = [ChannelRef(pt.id, error_channel(c)) for pt in pts for c in pt.errors]
        self.view.deviation_refs = refs
        for r in refs:
            if r not in self.view.data:
                d = read(p, r)
                if d is not None:
                    self.view.data[r] = d

    def over_threshold_frames(self) -> set[int]:
        """Frames where any shown point's solve error is above the threshold."""
        out: set[int] = set()
        for r in self.view.deviation_refs:
            d = read(self.session.project, r)
            if d is not None:
                out.update(int(f) for f in d.frames[d.values > self.threshold.value()])
        return out

    # ---------------------------------------------------------------- targets

    def targets(self) -> dict[ChannelRef, set[int] | None]:
        """Selected keys per channel, or every shown channel whole (None)."""
        sel = self.view.selection()
        if sel:
            return sel
        return {r: None for r in self.view.refs}

    def _run(self, label: str, fn, include_empty: bool = False, select_after=None) -> CommitResult:
        tg = self.targets()
        res = edit.run(self.session, list(tg), lambda r, d: fn(r, d, tg[r]), label, include_empty)
        if select_after is not None:
            self.view.selected = select_after
            self.view.reload()
        self._report(res, label)
        return res

    def _report(self, res: CommitResult, label: str = "") -> None:
        if res is None:
            return
        parts = []
        if res.changed:
            n = len(res.changed)
            parts.append(f"{label + ': ' if label else ''}{n} channel{'s' if n != 1 else ''} changed")
        if res.skipped:
            n = len(res.skipped)
            parts.append(f"{n} locked or read-only skipped")
        msg = ", ".join(parts) or (f"{label}: nothing to change" if label else "")
        self.status_label.setText(msg)
        if msg:
            self.status.emit(msg)

    # -------------------------------------------------------------- key tools

    def insert_key(self, frame: int | None = None) -> CommitResult:
        f = int(self.frame_source() if frame is None else frame)
        p = self.session.project

        def fn(r, d, _sel):
            if d is None:
                return K.insert_key(empty_data(r), f, static_value(p, r, f))
            if d.is_track and not np.isfinite(d.evaluate([f])[0]):
                return None   # no position to key on a track outside its samples
            return K.insert_key(d, f)

        tg = {r: None for r in self.view.refs}
        res = edit.run(self.session, list(tg), lambda r, d: fn(r, d, None), "Insert key", include_empty=True)
        self.view.selected = {r: {f} for r in res.changed}
        self.view.reload()
        self._report(res, "Insert key")
        return res

    def delete_keys(self) -> CommitResult:
        sel = self.view.selection()
        if not sel:
            self._report(CommitResult(), "Delete keys")
            return CommitResult()
        res = edit.run(self.session, list(sel), lambda r, d: K.delete_keys(d, sel[r]), "Delete keys")
        self.view.selected = {}
        self._report(res, "Delete keys")
        return res

    def snap_to_frame(self) -> CommitResult:
        f = int(self.frame_source())
        sel = self.view.selection()
        new: dict = {}

        def fn(r, d):
            out, new[r] = K.snap_to_frame(d, sel[r], f)
            return out

        res = edit.run(self.session, list(sel), fn, "Keys to frame")
        self.view.selected = new
        self.view.reload()
        self._report(res, "Keys to frame")
        return res

    def set_tangent(self, mode: str) -> CommitResult:
        return self._run(f"Tangents {mode}", lambda r, d, s: K.set_tangent(d, s, mode))

    def offset(self, amount: float | None = None) -> CommitResult:
        a = self.offset_amount.value() if amount is None else amount
        return self._run("Offset", lambda r, d, s: K.offset(d, s, a), select_after=self.view.selection())

    def scale(self, factor: float | None = None) -> CommitResult:
        k = self.scale_amount.value() if factor is None else factor
        return self._run("Scale values", lambda r, d, s: K.scale_values(d, s, k),
                         select_after=self.view.selection())

    def patch_cvs(self) -> CommitResult:
        """Patch CVs...: the selected keys follow a smooth curve through the
        keys around them."""
        sel = self.view.selection()
        if not sel:
            self.status_label.setText("Patch CVs: select the CVs to patch first")
            return CommitResult()
        return self._run("Patch CVs", lambda r, d, s: K.patch(d, s), select_after=sel)

    def edit_keys(self, values: dict | None = None) -> CommitResult:
        """Edit Curve Keys...: type the values of the selected keys.
        values: {ChannelRef: {frame: value}} (asked for when None)."""
        sel = self.view.selection()
        if not sel:
            self.status_label.setText("Edit Curve Keys: select CVs first")
            return CommitResult()
        p = self.session.project
        if values is None:
            from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTableWidget, QTableWidgetItem, QVBoxLayout

            rows = []
            for r, frames in sel.items():
                d = read(p, r)
                if d is None:
                    continue
                for f in sorted(frames):
                    v = d.evaluate([f])[0]
                    rows.append((r, int(f), float(v)))
            dlg = QDialog(self)
            dlg.setWindowTitle("Edit Curve Keys")
            lay = QVBoxLayout(dlg)
            tab = QTableWidget(len(rows), 3)
            tab.setHorizontalHeaderLabels(["Curve", "Frame", "Value"])
            for i, (r, f, v) in enumerate(rows):
                node = p.try_find(r.node_id)
                for j, text in enumerate((f"{getattr(node, 'name', r.node_id)}.{r.channel}", str(f), f"{v:.6g}")):
                    it = QTableWidgetItem(text)
                    if j < 2:
                        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                    tab.setItem(i, j, it)
            lay.addWidget(tab)
            bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
            bb.accepted.connect(dlg.accept)
            bb.rejected.connect(dlg.reject)
            lay.addWidget(bb)
            if dlg.exec() != QDialog.Accepted:
                return CommitResult()
            values = {}
            for i, (r, f, _v) in enumerate(rows):
                try:
                    values.setdefault(r, {})[f] = float(tab.item(i, 2).text())
                except ValueError:
                    pass
        res = edit.run(self.session, list(values), lambda r, d: K.set_key_values(d, values[r]), "Edit curve keys")
        self.view.reload()
        self._report(res, "Edit curve keys")
        return res

    def average(self) -> CommitResult:
        refs = [r for r in self.view.refs if r in self.view.data]
        if len(refs) != 2:
            self.status_label.setText("Average: show exactly two channels")
            return CommitResult()
        a, b = (self.view.data[r] for r in refs)
        changes = {refs[0]: K.average(a, b), refs[1]: K.average(b, a)}
        res = commit(self.session, changes, "Average curves")
        self._report(res, "Average")
        return res

    def copy(self) -> int:
        tg = self.targets()
        self.clipboard = []
        p = self.session.project
        for r, sel in tg.items():
            d = self.view.data.get(r)
            if d is not None:
                c = K.copy_keys(d, sel, channel_label(p, r))
                if c is not None:
                    self.clipboard.append(c)
        self.status_label.setText(f"Copied {len(self.clipboard)} channel{'s' if len(self.clipboard) != 1 else ''}")
        return len(self.clipboard)

    def _paste(self, at_frame: int | None) -> CommitResult:
        if not self.clipboard:
            self.status_label.setText("Nothing copied")
            return CommitResult()
        refs = list(self.view.refs)
        if not refs:
            return CommitResult()
        clips = self.clipboard
        pairs = {r: clips[i if len(clips) == len(refs) else 0] for i, r in enumerate(refs)}
        if len(clips) not in (1, len(refs)):
            self.status_label.setText(f"Paste: copied {len(clips)} channels, showing {len(refs)}")
            return CommitResult()
        res = edit.run(self.session, refs,
                       lambda r, d: K.paste(d if d is not None else empty_data(r), pairs[r], at_frame),
                       "Paste keys", include_empty=True)
        self._report(res, "Paste")
        return res

    def paste_at_frame(self) -> CommitResult:
        return self._paste(int(self.frame_source()))

    def paste_in_place(self) -> CommitResult:
        return self._paste(None)

    def frame_selected(self) -> None:
        self.view.frame_selected()

    # ----------------------------------------------------------------- filters

    def _filter_changed(self) -> None:
        name = self.filter.currentData()
        prm = filters.FILTERS[name][1][0]
        self.param.blockSignals(True)
        self.param.setDecimals(prm.decimals)
        self.param.setRange(prm.minimum, prm.maximum)
        self.param.setSingleStep(prm.step)
        self.param.setValue(prm.default)
        self.param.blockSignals(False)
        self.param_label.setText(prm.label)
        self._refresh_preview()

    def select_filter(self, name: str, preview: bool = True) -> None:
        self.filter.setCurrentIndex(self.filter.findData(name))
        if preview and not self._preview_on:
            self.toggle_preview()

    def filter_params(self) -> dict:
        name = self.filter.currentData()
        return {filters.FILTERS[name][1][0].name: self.param.value()}

    def _filter_fn(self):
        name = self.filter.currentData()
        params = self.filter_params()
        tg = self.targets()
        only = self.keys_only.isChecked()

        def fn(r, d):
            if d.is_track and name not in filters.TRACK_FILTERS:
                return None
            sel = tg.get(r)
            rng = (min(sel), max(sel)) if (only and sel) else None
            return filters.apply(d, name, params, rng)

        return list(tg), fn

    def compute_filter(self) -> tuple[dict[ChannelRef, ChannelData], list[ChannelRef]]:
        refs, fn = self._filter_fn()
        return edit.compute(self.session.project, refs, lambda r, d: fn(r, d))

    def toggle_preview(self) -> None:
        self._preview_on = not self._preview_on
        self.b_preview.setChecked(self._preview_on)
        if self._preview_on:
            self._refresh_preview()
        else:
            self.view.set_preview(None)

    def _refresh_preview(self) -> None:
        if not self._preview_on:
            return
        changes, skipped = self.compute_filter()
        self.view.set_preview(changes)
        label = self.filter.currentText()
        self.status_label.setText(f"Preview {label}: {len(changes)} channels"
                                  + (f", {len(skipped)} locked or read-only skipped" if skipped else ""))

    def apply_filter(self) -> CommitResult:
        name = self.filter.currentText()
        refs, fn = self._filter_fn()
        res = edit.run(self.session, refs, lambda r, d: fn(r, d), name)
        self._preview_on = False
        self.b_preview.setChecked(False)
        self.view.set_preview(None)
        self._report(res, name)
        return res

    def cancel_preview(self) -> None:
        self._preview_on = False
        self.b_preview.setChecked(False)
        self.view.set_preview(None)
        self.status_label.setText("Preview cancelled")

    def run_filter(self, name: str, params: dict | None = None) -> CommitResult:
        """Apply a filter straight away (hotkeys, scripting)."""
        self.filter.setCurrentIndex(self.filter.findData(name))
        if params:
            self.param.setValue(float(next(iter(params.values()))))
        return self.apply_filter()

    # ------------------------------------------------------------- locks, menus

    def lock_targets(self, locked: bool) -> int:
        """Ctrl+L / Ctrl+Shift+L: with keys selected on camera / object channels,
        lock (unlock) those frames; otherwise lock the selected channels."""
        n = self.lock_frames(locked)
        if n:
            return n
        n = self.tree.lock_selected(locked)
        self.status_label.setText(f"{'Locked' if locked else 'Unlocked'} {n} channel{'s' if n != 1 else ''}")
        return n

    def lock_frames(self, locked: bool) -> int:
        """Lock / unlock the frames of the selected keys (camera and object
        channels only, see core/curves/frame_locks.py). Returns frames changed."""
        from rexjaw.core.curves import frame_locks as FL

        sel = self.view.selection()
        by_node: dict[str, dict] = {}
        nf = 0
        for ref, frames in sel.items():
            node = self.session.project.try_find(ref.node_id)
            if node is None or not FL.lockable(node, ref.channel) or not frames:
                continue
            by_node.setdefault(node.id, {})[ref.channel] = sorted(frames)
            nf += len(frames)
        cmds = []
        for nid, items in by_node.items():
            cmds += FL.set_many_cmds(self.session.project.find(nid), items, locked)
        if not cmds:
            return 0
        self.session.batch("Lock frames" if locked else "Unlock frames", cmds)
        self.status_label.setText(f"{'Locked' if locked else 'Unlocked'} {nf} key frame{'s' if nf != 1 else ''}"
                                  " (Calc and post filters keep locked frames)")
        return nf

    def _view_menu(self, gpos) -> None:
        m = QMenu(self)
        m.addAction("Insert key at current frame", self.insert_key)
        m.addAction("Delete selected keys", self.delete_keys)
        m.addAction("Selected keys to current frame", self.snap_to_frame)
        tm = m.addMenu("Tangents")
        for label, mode in TANGENT_BUTTONS:
            tm.addAction(label, lambda mode=mode: self.set_tangent(mode))
        m.addSeparator()
        m.addAction("Copy", self.copy)
        m.addAction("Paste at current frame", self.paste_at_frame)
        m.addAction("Paste in place", self.paste_in_place)
        m.addSeparator()
        m.addAction("Lock frames of selected keys", lambda: self.lock_frames(True))
        m.addAction("Unlock frames of selected keys", lambda: self.lock_frames(False))
        m.addSeparator()
        m.addAction("Select all keys", self.view.select_all)
        m.addAction("Clear key selection", self.view.clear_selection)
        m.addAction("Frame selection", self.frame_selected)
        m.exec(gpos)

    def _tree_menu(self, pos) -> None:
        m = QMenu(self)
        m.addAction("Lock", lambda: self.lock_targets(True))
        m.addAction("Unlock", lambda: self.lock_targets(False))
        m.addAction("Isolate / show all", self.tree.toggle_isolate)
        dyn = [r for r in self.tree.selected_refs(expand_nodes=False) if r.channel.startswith(DYNAMIC)]
        if dyn:
            m.addSeparator()
            m.addAction("Edit dynamic table...", lambda: self.edit_dynamic(dyn[0]))
            m.addAction("Bake dynamic table to animated curve", lambda: self.bake_dynamic(dyn))
        m.exec(self.tree.tree.viewport().mapToGlobal(pos))

    # ------------------------------------------------------------ lens tables

    def bake_dynamic(self, refs: list[ChannelRef]) -> CommitResult:
        """Per-frame dist:<param> curve from each dynamic table (the curve then
        wins over the table, see rexjaw.core.lens.lens_params)."""
        changes = {}
        p = self.session.project
        for r in refs:
            d = read(p, r)
            if d is not None and len(d):
                changes[ChannelRef(r.node_id, "dist:" + r.channel[len(DYNAMIC):])] = d.copy()
        res = commit(self.session, changes, "Bake dynamic distortion")
        self._report(res, "Bake dynamic")
        return res

    def edit_dynamic(self, ref: ChannelRef) -> bool:
        """Edit a dynamic table with the lens editor's table dialog (one undo step).
        Refused when the parameter's dist: channel is locked."""
        p = self.session.project
        lens = p.try_find(ref.node_id)
        param = ref.channel[len(DYNAMIC):]
        if lens is None or param not in getattr(lens, "dynamic", {}):
            return False
        if is_locked(p, ChannelRef(lens.id, "dist:" + param)):
            self.status_label.setText(f"dist:{param} is locked")
            return False
        try:
            from rexjaw.core.lens import focal_at
            from rexjaw.core.lens.dynamic import validate_table
            from rexjaw.ui.extensions.lens_editor import DynamicTableDialog
        except ImportError:
            return False
        from rexjaw.core.curves.channels import lens_frame_range

        cam, _a, _b = lens_frame_range(p, lens)
        f = int(self.frame_source())
        d = read(p, ref)
        cur = float(d.evaluate([f])[0]) if d is not None and len(d) else 0.0
        dlg = DynamicTableDialog(lens.dynamic[param], param, focal_at(cam, lens, f),
                                 float(lens.value("focus_m", f)), cur if np.isfinite(cur) else 0.0, self)
        if dlg.exec() != QDialog.Accepted:
            return False
        table = dlg.result_table()
        try:
            validate_table(table)
        except ValueError as exc:
            QMessageBox.warning(self, "Dynamic table", str(exc))
            return False
        dyn = dict(lens.dynamic)
        dyn[param] = table
        self.session.set_data(lens.id, "dynamic", dyn, f"Dynamic table {param}")
        return True
