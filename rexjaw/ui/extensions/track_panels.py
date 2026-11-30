"""Tracking panels: Tracking (settings, run buttons, masks) and Points (list,
filters, named sets, batch actions). The zoom window and the frame strip are
in track_zoom.py and track_strip.py."""
from __future__ import annotations

import fnmatch
import re

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from rexjaw.core.commands import AddNode, Macro, RemoveNode
from rexjaw.core.track import data as D
from rexjaw.core.track import masks as Mk

ID_ROLE = Qt.UserRole + 7


def natural_key(text: str) -> list:
    """Sort key that orders digit runs by value: "Point 2" < "Point 10"."""
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)", str(text))]


class _TableItem(QTableWidgetItem):
    """Table cell that sorts text naturally (point and group names)."""

    def __lt__(self, other) -> bool:
        a, b = self.data(Qt.DisplayRole), other.data(Qt.DisplayRole)
        if isinstance(a, str) and isinstance(b, str):
            return natural_key(a) < natural_key(b)
        return super().__lt__(other)

_MODE_LABELS = {"pattern": "Pattern", "marker": "Marker (dot centroid)", "corner": "Corner (edge meeting)"}
_DEFORM_LABELS = {"translation": "Position only", "similarity": "+ rotation and scale", "affine": "Full affine"}
_TEMPLATE_LABELS = {"fixed": "Keep reference frame", "every": "Update every frame",
                    "drift": "Update when quality drops"}
_PREDICT_LABELS = {"none": "None", "velocity": "Velocity", "acceleration": "Velocity + acceleration"}
_IMAGE_LABELS = {"controls": "Image controls (as viewed)", "raw": "Plate values"}
_CHANNEL_LABELS = {"auto": "Automatic", "luma": "Luminance", "red": "Red", "green": "Green", "blue": "Blue"}
_POL_LABELS = {"auto": "Automatic", "bright": "Bright dots", "dark": "Dark dots"}


def _debounced(widget, fn):
    t = QTimer(widget)
    t.setSingleShot(True)
    t.setInterval(30)
    t.timeout.connect(fn)
    return t.start


class _Combo(QComboBox):
    def __init__(self, labels: dict[str, str]):
        super().__init__()
        for k, v in labels.items():
            self.addItem(v, k)

    def value(self) -> str:
        return self.currentData()

    def set_value(self, v: str) -> None:
        self.blockSignals(True)
        self.setCurrentIndex(max(0, self.findData(v)))
        self.blockSignals(False)


# ======================================================================= Tracking


class TrackingPanel(QWidget):
    def __init__(self, ctl):
        super().__init__()
        self.ctl = ctl
        self._loading = False
        lay = QVBoxLayout(self)

        run = QHBoxLayout()
        self.b_bwd = QPushButton("<  Backwards")
        self.b_both = QPushButton("<>  Both ways")
        self.b_fwd = QPushButton("Forwards  >")
        self.b_stop = QPushButton("Stop")
        self.b_bwd.clicked.connect(lambda: ctl.track("backward"))
        self.b_both.clicked.connect(lambda: ctl.track("both"))
        self.b_fwd.clicked.connect(lambda: ctl.track("forward"))
        self.b_stop.clicked.connect(ctl.stop)
        for b in (self.b_bwd, self.b_both, self.b_fwd, self.b_stop):
            run.addWidget(b)
        lay.addLayout(run)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.progress)
        lay.addWidget(self.status)

        self.title = QLabel("")
        lay.addWidget(self.title)
        form = QFormLayout()
        self.w: dict[str, QWidget] = {}

        def combo(name, labels, label):
            c = _Combo(labels)
            c.activated.connect(lambda _i, n=name: self._edit(n, self.w[n].value()))
            self.w[name] = c
            form.addRow(label, c)

        def spin(name, label, lo, hi, step=1.0, dec=1, integer=False):
            s = QSpinBox() if integer else QDoubleSpinBox()
            s.setRange(lo, hi)
            if not integer:
                s.setDecimals(dec)
                s.setSingleStep(step)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(lambda v, n=name: self._edit(n, v))
            self.w[name] = s
            form.addRow(label, s)

        combo("mode", _MODE_LABELS, "Track")
        spin("pattern_w", "Pattern width", 5, 501)
        spin("pattern_h", "Pattern height", 5, 501)
        spin("search_w", "Search width", 7, 2001)
        spin("search_h", "Search height", 7, 2001)
        spin("angle", "Box rotation", -360, 360, 1.0, 1)
        combo("deform", _DEFORM_LABELS, "Pattern change")
        combo("template", _TEMPLATE_LABELS, "Reference")
        spin("refresh_quality", "Update below", 0.0, 1.0, 0.01, 3)
        spin("min_quality", "Stop below", 0.0, 1.0, 0.01, 3)
        combo("predict", _PREDICT_LABELS, "Prediction")
        combo("image", _IMAGE_LABELS, "Track on")
        combo("channel", _CHANNEL_LABELS, "Channel")
        combo("polarity", _POL_LABELS, "Markers")
        spin("max_occlusion", "Max hidden frames", 0, 100000, integer=True)
        box = QGroupBox("Settings (selected points, or defaults when none)")
        box.setLayout(form)
        lay.addWidget(box)
        b_def = QPushButton("Use as defaults for new points")
        b_def.clicked.connect(self._make_default)
        lay.addWidget(b_def)

        opts = QGroupBox("Display")
        ol = QVBoxLayout(opts)
        self.c_follow = QCheckBox("Follow the run in the viewer")
        self.c_names = QCheckBox("Point names")
        self.c_trails = QCheckBox("Motion trails")
        self.c_boxes = QCheckBox("Boxes on every point")
        self.c_manual = QCheckBox("Manual keyframe mode (Shift+K)")
        for c, attr in ((self.c_follow, "follow"), (self.c_names, "show_names"), (self.c_trails, "show_trails"),
                        (self.c_boxes, "show_all_boxes")):
            c.setChecked(getattr(ctl, attr))
            c.toggled.connect(lambda v, a=attr: (setattr(ctl, a, v), ctl.window.viewport.update()))
            ol.addWidget(c)
        self.c_manual.toggled.connect(self._manual)
        ol.addWidget(self.c_manual)
        lay.addWidget(opts)

        mbox = QGroupBox("Occlusion masks (M draws a mask)")
        ml = QVBoxLayout(mbox)
        self.masks = QListWidget()
        self.masks.itemChanged.connect(self._mask_toggled)
        self.masks.currentItemChanged.connect(lambda *_: self._mask_selected())
        ml.addWidget(self.masks)
        row = QHBoxLayout()
        self.m_first = QSpinBox()
        self.m_last = QSpinBox()
        for s in (self.m_first, self.m_last):
            s.setRange(-10_000_000, 10_000_000)
            s.setKeyboardTracking(False)
        self.m_first.valueChanged.connect(lambda _v: self._mask_range())
        self.m_last.valueChanged.connect(lambda _v: self._mask_range())
        b_del = QPushButton("Delete")
        b_del.clicked.connect(self._mask_delete)
        row.addWidget(QLabel("Frames"))
        row.addWidget(self.m_first)
        row.addWidget(self.m_last)
        row.addWidget(b_del)
        ml.addLayout(row)
        lay.addWidget(mbox)
        lay.addStretch(1)

        self._schedule = _debounced(self, self.refresh)
        ctl.session.subscribe(self._schedule)
        ctl.state_changed.connect(self._schedule)
        ctl.run_started.connect(lambda _r: self._busy(True))
        ctl.run_finished.connect(lambda _r: self._busy(False))
        ctl.progress.connect(self._progress)
        self._busy(False)
        self.refresh()

    # -------------------------------------------------------------- state

    def _targets(self):
        return self.ctl.selected_points()

    def refresh(self) -> None:
        ctl = self.ctl
        pts = self._targets()
        proj = ctl.project
        st = D.settings_for(proj, pts[0].id) if pts else D.default_settings(proj)
        self.title.setText(f"{len(pts)} point(s) selected" if pts else "No points selected: editing defaults")
        self._loading = True
        for name, w in self.w.items():
            v = getattr(st, name)
            if isinstance(w, _Combo):
                w.set_value(v)
            else:
                w.blockSignals(True)
                w.setValue(v)
                w.blockSignals(False)
        self._loading = False
        self.c_manual.blockSignals(True)
        self.c_manual.setChecked(ctl.manual_mode)
        self.c_manual.blockSignals(False)
        self._refresh_masks()

    def _edit(self, name: str, value) -> None:
        if self._loading:
            return
        try:
            self.ctl.set_settings(self.ctl.editable(self._targets()), **{name: value})
        except (ValueError, KeyError) as exc:
            self.ctl.message(str(exc))

    def _make_default(self) -> None:
        pts = self._targets()
        if pts:
            st = D.settings_for(self.ctl.project, pts[0].id).to_dict()
            self.ctl.session.run(D.set_default_settings_cmd(self.ctl.project, **st))

    def _manual(self, on: bool) -> None:
        act = self.ctl.actions["manual"]
        if act.isChecked() != on:
            act.trigger()

    def _busy(self, busy: bool) -> None:
        for b in (self.b_bwd, self.b_both, self.b_fwd):
            b.setEnabled(not busy)
        self.b_stop.setEnabled(busy)
        if not busy:
            self.progress.setValue(0)
            self.status.setText(self.ctl.last_summary)

    def _progress(self, info: dict) -> None:
        if "total" in info:
            self.progress.setValue(int(1000 * info["done"] / max(1, info["total"])))
            self.status.setText(f"Frame {info['frame']}: {info['active']} point(s) tracking")

    # -------------------------------------------------------------- masks

    def _refresh_masks(self) -> None:
        cur = self._mask_id()
        self.masks.blockSignals(True)
        self.masks.clear()
        for mid, m in Mk.masks_for(self.ctl.project, self.ctl.camera_id).items():
            it = QListWidgetItem(f"{m.get('name', 'Mask')}  ({m.get('first')}-{m.get('last')}, "
                                 f"{len(m.get('keys', {}))} key(s))")
            it.setData(ID_ROLE, mid)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if m.get("enabled", True) else Qt.Unchecked)
            self.masks.addItem(it)
            if mid == cur:
                self.masks.setCurrentItem(it)
        self.masks.blockSignals(False)
        self._mask_selected()

    def _mask_id(self) -> str:
        it = self.masks.currentItem()
        return it.data(ID_ROLE) if it is not None else ""

    def _mask(self):
        return Mk.masks_for(self.ctl.project, self.ctl.camera_id).get(self._mask_id())

    def _mask_selected(self) -> None:
        m = self._mask()
        for s, k in ((self.m_first, "first"), (self.m_last, "last")):
            s.blockSignals(True)
            s.setValue(int(m.get(k, 0)) if m else 0)
            s.setEnabled(m is not None)
            s.blockSignals(False)

    def _mask_toggled(self, it: QListWidgetItem) -> None:
        mid = it.data(ID_ROLE)
        m = Mk.masks_for(self.ctl.project, self.ctl.camera_id).get(mid)
        if m is not None:
            on = it.checkState() == Qt.Checked
            if on != m.get("enabled", True):
                self.ctl.session.run(Mk.set_mask_cmd(mid, {**m, "enabled": on}))

    def _mask_range(self) -> None:
        m = self._mask()
        if m is not None:
            a, b = sorted((self.m_first.value(), self.m_last.value()))
            if (a, b) != (m.get("first"), m.get("last")):
                self.ctl.session.run(Mk.set_mask_cmd(self._mask_id(), {**m, "first": a, "last": b}))

    def _mask_delete(self) -> None:
        if self._mask() is not None:
            self.ctl.session.run(Mk.set_mask_cmd(self._mask_id(), None))


# ========================================================================= Points

COLUMNS = ("Name", "Group", "Frames", "Error", "Weight", "Mode", "Locked", "Hidden")


class PointsPanel(QWidget):
    def __init__(self, ctl):
        super().__init__()
        self.ctl = ctl
        self._syncing = False
        lay = QVBoxLayout(self)

        flt = QHBoxLayout()
        self.f_name = QLineEdit()
        self.f_name.setPlaceholderText("Name filter (wildcards: * ?)")
        self.f_set = QComboBox()
        self.f_err = QDoubleSpinBox()
        self.f_err.setRange(0, 1e6)
        self.f_err.setDecimals(2)
        self.f_err.setPrefix("error >= ")
        self.f_frames = QSpinBox()
        self.f_frames.setRange(0, 10_000_000)
        self.f_frames.setPrefix("frames >= ")
        self.f_max = QSpinBox()
        self.f_max.setRange(0, 10_000_000)
        self.f_max.setSpecialValueText("no max")
        self.f_max.setPrefix("frames <= ")
        for w in (self.f_name, self.f_set):
            flt.addWidget(w, 1)
        lay.addLayout(flt)
        flt2 = QHBoxLayout()
        for w in (self.f_err, self.f_frames, self.f_max):
            # huge ranges plus prefixes would ask for ~260 px each (QA m6)
            w.setMinimumWidth(64)
            flt2.addWidget(w)
        lay.addLayout(flt2)
        self.f_name.textChanged.connect(lambda _t: self.refresh())
        self.f_set.activated.connect(lambda _i: self.refresh())
        for w in (self.f_err, self.f_frames, self.f_max):
            w.valueChanged.connect(lambda _v: self.refresh())

        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        # Columns sized to their content and Name to a fixed start width, so Name,
        # Group, Frames and Error fit the 380 px left dock; the rest scroll (QA m6).
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.Interactive)
        hh.resizeSection(0, 110)
        self.table.setSortingEnabled(True)
        self.table.itemSelectionChanged.connect(self._table_selected)
        self.table.itemChanged.connect(self._item_changed)
        lay.addWidget(self.table, 1)
        self.count = QLabel("")
        lay.addWidget(self.count)

        # Rows are laid out in grids of at most three columns so the panel
        # fits a narrow left dock without a horizontal scroll bar (QA m6).
        # named sets
        sbox = QGroupBox("Sets")
        sg = QGridLayout(sbox)
        self.set_combo = QComboBox()
        self.set_combo.setEditable(True)
        self.set_combo.setInsertPolicy(QComboBox.NoInsert)
        sg.addWidget(self.set_combo, 0, 0, 1, 3)
        for n, (text, fn) in enumerate((("Save", self.set_save), ("Add", self.set_add),
                                        ("Remove", self.set_remove), ("Select", self.set_select),
                                        ("Delete", self.set_delete))):
            b = QPushButton(text)
            b.clicked.connect(fn)
            sg.addWidget(b, 1 + n // 3, n % 3)
        lay.addWidget(sbox)

        # batch actions
        box = QGroupBox("Selected points")
        g = QGridLayout(box)
        row = 0
        for n, (text, d) in enumerate((("<  Track", "backward"), ("<>  Track", "both"), ("Track  >", "forward"))):
            b = QPushButton(text)
            b.clicked.connect(lambda _c=False, d=d: ctl.track(d))
            g.addWidget(b, row, n)
        row += 1
        b = QPushButton("Interpolate keys")
        b.clicked.connect(lambda: ctl.interpolate())
        g.addWidget(b, row, 0, 1, 3)
        row += 1
        self.d_first = QSpinBox()
        self.d_last = QSpinBox()
        for s in (self.d_first, self.d_last):
            s.setRange(-10_000_000, 10_000_000)
        self.d_first.setPrefix("from ")
        self.d_last.setPrefix("to ")
        self.d_keys = QCheckBox("keys too")
        g.addWidget(self.d_first, row, 0)
        g.addWidget(self.d_last, row, 1)
        g.addWidget(self.d_keys, row, 2)
        row += 1
        b = QPushButton("Delete frames")
        b.clicked.connect(self.delete_range)
        g.addWidget(b, row, 0, 1, 3)
        row += 1
        self.weight = QDoubleSpinBox()
        self.weight.setRange(0, 100)
        self.weight.setValue(1.0)
        self.weight.setPrefix("weight ")
        b = QPushButton("Set weight")
        b.clicked.connect(self.set_weight)
        g.addWidget(self.weight, row, 0, 1, 2)
        g.addWidget(b, row, 2)
        row += 1
        self.fade_in = QSpinBox()
        self.fade_out = QSpinBox()
        for s in (self.fade_in, self.fade_out):
            s.setRange(0, 100000)
        self.fade_in.setPrefix("fade in ")
        self.fade_out.setPrefix("out ")
        bf = QPushButton("Set fades")
        bf.clicked.connect(self.set_fades)
        g.addWidget(self.fade_in, row, 0)
        g.addWidget(self.fade_out, row, 1)
        g.addWidget(bf, row, 2)
        row += 1
        self.group_combo = QComboBox()
        b = QPushButton("Move to group")
        b.clicked.connect(self.move_to_group)
        g.addWidget(self.group_combo, row, 0, 1, 2)
        g.addWidget(b, row, 2)
        row += 1
        bc = QPushButton("Colour...")
        bc.clicked.connect(self.pick_colour)
        bp = QPushButton("Passive on/off")
        bp.clicked.connect(self.toggle_passive)
        g.addWidget(bc, row, 0)
        g.addWidget(bp, row, 1, 1, 2)
        for c in range(3):
            g.setColumnStretch(c, 1)
        # Value boxes may shrink below their text-based hint; the grid gives
        # them their full width whenever the dock is wide enough (QA m6).
        for wdg in (self.d_first, self.d_last, self.weight, self.fade_in, self.fade_out, self.group_combo):
            wdg.setMinimumWidth(56)
        lay.addWidget(box)

        self._schedule = _debounced(self, self.refresh)
        ctl.session.subscribe(self._schedule)
        ctl.state_changed.connect(self._sync_selection)
        ctl.window.playback.range_changed.connect(self._range)
        self._range(*ctl.frame_range())
        self.refresh()

    def _range(self, first: int, last: int) -> None:
        self.d_first.setValue(first)
        self.d_last.setValue(last)

    # ------------------------------------------------------------- listing

    def visible_points(self):
        proj, cam_id = self.ctl.project, self.ctl.camera_id
        pat = self.f_name.text().strip().lower()
        sets = D.point_sets(proj)
        sname = self.f_set.currentData()
        in_set = set(sets.get(sname, [])) if sname else None
        out = []
        for g in proj.groups:
            for p in g.points:
                t = p.tracks.get(cam_id)
                n = int(t.valid.sum()) if t is not None else 0
                if pat and not fnmatch.fnmatch(p.name.lower(), pat if any(c in pat for c in "*?[") else f"*{pat}*"):
                    continue
                if in_set is not None and p.id not in in_set:
                    continue
                if p.error_px < self.f_err.value() or n < self.f_frames.value():
                    continue
                if self.f_max.value() and n > self.f_max.value():
                    continue
                out.append((p, g, n))
        return out

    def refresh(self) -> None:
        proj = self.ctl.project
        # filter and target combos
        sets = D.point_sets(proj)
        cur = self.f_set.currentData()
        self.f_set.blockSignals(True)
        self.f_set.clear()
        self.f_set.addItem("All points", "")
        for k in sorted(sets):
            self.f_set.addItem(f"Set: {k} ({len(sets[k])})", k)
        self.f_set.setCurrentIndex(max(0, self.f_set.findData(cur)))
        self.f_set.blockSignals(False)
        text = self.set_combo.currentText()
        self.set_combo.blockSignals(True)
        self.set_combo.clear()
        self.set_combo.addItems(sorted(sets))
        self.set_combo.setEditText(text)
        self.set_combo.blockSignals(False)
        gcur = self.group_combo.currentData()
        self.group_combo.clear()
        for g in proj.groups:
            self.group_combo.addItem(g.name, g.id)
        self.group_combo.setCurrentIndex(max(0, self.group_combo.findData(gcur)))

        rows = self.visible_points()
        self._syncing = True
        self.table.setSortingEnabled(False)
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for r, (p, g, n) in enumerate(rows):
            st = D.settings_for(proj, p.id)
            vals = (p.name, g.name, n, round(p.error_px, 3), p.weight, st.mode)
            for c, v in enumerate(vals):
                it = _TableItem()
                it.setData(Qt.DisplayRole, v)
                it.setData(ID_ROLE, p.id)
                if c == 0:
                    it.setForeground(QBrush(QColor(p.color)))
                    it.setData(Qt.DecorationRole, QColor(p.color))
                self.table.setItem(r, c, it)
            for c, on in ((6, D.is_locked(p)), (7, D.is_hidden(proj, p.id))):
                it = QTableWidgetItem()
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                it.setCheckState(Qt.Checked if on else Qt.Unchecked)
                it.setData(ID_ROLE, p.id)
                self.table.setItem(r, c, it)
        self.table.blockSignals(False)
        self.table.setSortingEnabled(True)
        self._syncing = False
        self.count.setText(f"{len(rows)} of {sum(1 for _ in proj.points())} points")
        self._sync_selection()

    def _sync_selection(self) -> None:
        want = {p.id for p in self.ctl.selected_points()}
        self._syncing = True
        self.table.blockSignals(True)
        self.table.clearSelection()
        sm = self.table.selectionModel()
        for r in range(self.table.rowCount()):
            it = self.table.item(r, 0)
            if it is not None and it.data(ID_ROLE) in want:
                sm.select(self.table.model().index(r, 0),
                          sm.SelectionFlag.Select | sm.SelectionFlag.Rows)
        self.table.blockSignals(False)
        self._syncing = False

    def selected_ids(self) -> list[str]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.table.item(r, 0).data(ID_ROLE) for r in rows if self.table.item(r, 0)]

    def _table_selected(self) -> None:
        if not self._syncing:
            self.ctl.select(self.selected_ids())

    def _item_changed(self, it: QTableWidgetItem) -> None:
        if self._syncing or it.column() not in (6, 7):
            return
        pid = it.data(ID_ROLE)
        p = self.ctl.project.try_find(pid)
        on = it.checkState() == Qt.Checked
        if p is None:
            return
        if it.column() == 6:
            self.ctl.session.set_locked(pid, [D.LOCK_CHANNEL], on)
        else:
            self.ctl.batch("Hide point" if on else "Show point",
                           D.set_point_settings_cmds(self.ctl.project, [pid], hidden=on))

    def _points(self):
        return self.ctl.selected_points()

    # -------------------------------------------------------------- sets

    def _set_name(self) -> str:
        return self.set_combo.currentText().strip()

    def set_save(self) -> None:
        name = self._set_name()
        if not name:
            name, ok = QInputDialog.getText(self, "New point set", "Name:")
            name = name.strip()
            if not ok or not name:
                return
        self.ctl.session.run(D.set_point_set_cmd(name, [p.id for p in self._points()]))
        self.set_combo.setEditText(name)

    def set_add(self) -> None:
        name = self._set_name()
        if name:
            cur = D.point_sets(self.ctl.project).get(name, [])
            self.ctl.session.run(D.set_point_set_cmd(name, cur + [p.id for p in self._points()]))

    def set_remove(self) -> None:
        name = self._set_name()
        sets = D.point_sets(self.ctl.project)
        if name in sets:
            drop = {p.id for p in self._points()}
            self.ctl.session.run(D.set_point_set_cmd(name, [i for i in sets[name] if i not in drop]))

    def set_select(self) -> None:
        self.ctl.select(D.point_sets(self.ctl.project).get(self._set_name(), []))

    def set_delete(self) -> None:
        if self._set_name() in D.point_sets(self.ctl.project):
            self.ctl.session.run(D.set_point_set_cmd(self._set_name(), None))

    # ---------------------------------------------------------- batches

    def delete_range(self) -> None:
        a, b = sorted((self.d_first.value(), self.d_last.value()))
        self.ctl.delete_range(a, b, self.d_keys.isChecked())

    def set_weight(self) -> None:
        pts = self._points()
        self.ctl.session.set_attrs([(p.id, "weight", self.weight.value()) for p in pts], "Set weight")

    def set_fades(self) -> None:
        pts = self._points()
        if pts:
            self.ctl.set_settings(pts, fade_in=self.fade_in.value(), fade_out=self.fade_out.value())

    def toggle_passive(self) -> None:
        pts = self._points()
        if pts:
            on = not all(p.passive for p in pts)
            self.ctl.session.set_attrs([(p.id, "passive", on) for p in pts], "Passive points")

    def pick_colour(self) -> None:
        pts = self._points()
        if not pts:
            return
        c = QColorDialog.getColor(QColor(pts[0].color), self, "Point colour")
        if c.isValid():
            self.ctl.session.set_attrs([(p.id, "color", c.name()) for p in pts], "Point colour")

    def move_to_group(self, group_id: str | None = None) -> None:
        gid = group_id or self.group_combo.currentData()
        proj = self.ctl.project
        if not gid or proj.try_find(gid) is None:
            return
        cmds = []
        for p in self._points():
            if proj.group_of(p.id).id != gid:
                cmds += [RemoveNode(p.id), AddNode(p, gid)]
        if cmds:
            self.ctl.session.run(Macro("Move points to group", cmds))


def install_panels(window, ctl) -> None:
    from rexjaw.ui.extensions.track_strip import FrameStrip
    from rexjaw.ui.extensions.track_zoom import ZoomView

    ctl.tracking_panel = TrackingPanel(ctl)
    ctl.points_panel = PointsPanel(ctl)
    ctl.zoom = ZoomView(ctl)
    ctl.strip = FrameStrip(ctl)
    ctl.dock_tracking = window.add_dock(ctl.tracking_panel, "Tracking", "dock.track_settings",
                                        Qt.RightDockWidgetArea, ("Tracking",))
    ctl.dock_points = window.add_dock(ctl.points_panel, "Points", "dock.track_points",
                                      Qt.LeftDockWidgetArea, ("Tracking", "Solving"))
    ctl.dock_zoom = window.add_dock(ctl.zoom, "Pattern Zoom", "dock.track_zoom", Qt.RightDockWidgetArea,
                                    ("Tracking",))
    ctl.dock_strip = window.add_dock(ctl.strip, "Track Frames", "dock.track_strip", Qt.BottomDockWidgetArea,
                                     ("Tracking",))

    def show_zoom():
        ctl.dock_zoom.show()
        ctl.dock_zoom.raise_()

    a = window.reg.add("track.zoom_window", "Pattern Zoom Window", show_zoom, default="Ctrl+M")
    window.track_menu.addSeparator()
    window.track_menu.addAction(a)
    ctl.actions["zoom"] = a
