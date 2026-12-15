"""Constraint editor and survey editor panels (Solving layout), plus
File > Import > Survey... All edits go through the session (undoable)."""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from rexjaw.core.scene import CONSTRAINT_KINDS, SURVEY_KINDS, UNITS
from rexjaw.core.solve import survey
from rexjaw.ui.fields import wheel_scrolls

log = logging.getLogger("rexjaw.solve")

POINT_KINDS = ("distance", "plane", "line")
COLS = ("Name", "Type", "On", "Value", "Weight", "Points / camera", "Extra")


def _extra_text(c) -> str:
    return " ".join(f"{k}={','.join(str(x) for x in v) if isinstance(v, (list, tuple)) else v}"
                    for k, v in (c.extra or {}).items())


def _parse_extra(text: str) -> dict:
    out: dict = {}
    for part in text.split():
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if "," in v:
            out[k] = [float(x) for x in v.split(",") if x]
        else:
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


class ConstraintEditor(QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.s = window.session
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.kind = QComboBox()
        self.kind.addItems(list(CONSTRAINT_KINDS))
        self.b_add = QPushButton("Add from selection")
        self.b_add.clicked.connect(self.add_from_selection)
        self.b_remove = QPushButton("Remove")
        self.b_remove.clicked.connect(self.remove_selected)
        row.addWidget(self.kind)
        row.addWidget(self.b_add)
        row.addWidget(self.b_remove)
        lay.addLayout(row)
        self.table = QTableWidget(0, len(COLS))
        self.table.setHorizontalHeaderLabels(COLS)
        self.table.itemChanged.connect(self._edited)
        lay.addWidget(self.table, 1)
        lay.addWidget(QLabel("Extra: camera_axis channel=ry, camera_plane normal=0,1,0 offset=120, "
                             "plane normal=... offset=..."))
        self._ids: list[str] = []
        self.s.subscribe(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        if not self.isVisible() and self.table.rowCount() == len(self.s.project.constraints):
            pass
        cons = self.s.project.constraints
        self.table.blockSignals(True)
        self.table.setRowCount(len(cons))
        self._ids = [c.id for c in cons]
        for r, c in enumerate(cons):
            what = f"{len(c.point_ids)} points" if c.kind in POINT_KINDS else \
                getattr(self.s.project.try_find(c.camera_id), "name", "all cameras")
            vals = (c.name, c.kind, "", f"{c.value:g}", f"{c.weight:g}", what, _extra_text(c))
            for k, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if k in (1, 5):
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                if k == 2:
                    it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
                    it.setCheckState(Qt.Checked if c.enabled else Qt.Unchecked)
                self.table.setItem(r, k, it)
        self.table.blockSignals(False)

    def _edited(self, it: QTableWidgetItem) -> None:
        cid = self._ids[it.row()]
        col = it.column()
        try:
            if col == 0:
                self.s.set_attr(cid, "name", it.text())
            elif col == 2:
                self.s.set_attr(cid, "enabled", it.checkState() == Qt.Checked)
            elif col == 3:
                self.s.set_attr(cid, "value", float(it.text()))
            elif col == 4:
                self.s.set_attr(cid, "weight", float(it.text()))
            elif col == 6:
                self.s.set_data(cid, "extra", _parse_extra(it.text()), label="Edit constraint")
        except ValueError as exc:
            log.error("Constraint edit: %s", exc)
            self.refresh()

    def add_from_selection(self, kind: str | None = None, name: str | None = None,
                           value: float | None = None, weight: float | None = None):
        kind = kind or self.kind.currentText()
        p = self.s.project
        ids = list(self.win.browser.selected_ids())
        v3d = getattr(self.win, "view3d", None)
        if not ids and v3d is not None and hasattr(v3d, "selected_point_ids"):
            ids = list(v3d.selected_point_ids())
        pts = list(dict.fromkeys(i for i in ids if getattr(p.try_find(i), "KIND", "") == "point"))
        if kind in POINT_KINDS:
            need = {"distance": 2, "plane": 3, "line": 2}[kind]
            if len(pts) < need or (kind == "distance" and len(pts) != 2):
                msg = f"{kind.title()} constraint: select {'two' if kind == 'distance' else f'{need}+'} points"
                log.info(msg)
                if hasattr(self.win, "statusBar"):
                    self.win.statusBar().showMessage(msg, 5000)
                return None
            if value is None:
                value = 0.0 if kind in ("plane", "line") else 100.0
                if kind == "distance":
                    a, b = (p.find(i) for i in pts)
                    if a.solved and b.solved:
                        value = float(np.linalg.norm(np.subtract(a.pos, b.pos)))
            kw = {"value": float(value)}
            if weight is not None:
                kw["weight"] = float(weight)
            return self.s.add_constraint(kind, pts, name=name or "", **kw)
        cam = self.win.active_camera()
        extra = {"camera_axis": {"channel": "ty"}, "camera_plane": {"normal": [0.0, 1.0, 0.0], "offset": 0.0}}
        c = self.s.add_constraint(kind, [], name=name or "", camera_id=cam.id if cam is not None else "")
        if kind in extra:
            self.s.set_data(c.id, "extra", extra[kind], label="Constraint settings")
        return c

    def remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedItems()})
        ids = [self._ids[r] for r in rows]
        if ids:
            self.s.remove(ids)


class SurveyEditor(QWidget):
    COLS = ("Point", "Survey", "X", "Y", "Z", "Weight")

    def __init__(self, window):
        super().__init__()
        self.win = window
        self.s = window.session
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.group = QComboBox()
        self.group.activated.connect(lambda _i: self.refresh())
        row.addWidget(QLabel("Group"))
        row.addWidget(self.group, 1)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.unit = QComboBox()
        self.unit.addItems(list(UNITS))
        self.unit.setCurrentText("cm")
        self.import_kind = QComboBox()
        self.import_kind.addItems(["exact", "approximate"])
        self.b_import = QPushButton("Import CSV / OBJ...")
        self.b_import.clicked.connect(self.browse)
        row.addWidget(QLabel("Unit"))
        row.addWidget(self.unit)
        row.addWidget(self.import_kind)
        row.addWidget(self.b_import)
        lay.addLayout(row)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.itemChanged.connect(self._edited)
        lay.addWidget(self.table, 1)
        self._ids: list[str] = []
        self.s.subscribe(self.refresh)
        self.refresh()

    def group_id(self) -> str:
        return self.group.currentData() or ""

    def refresh(self) -> None:
        p = self.s.project
        cur = self.group_id()
        self.group.blockSignals(True)
        self.group.clear()
        for g in p.groups:
            if g.kind != "mocap":
                self.group.addItem(g.name, g.id)
        k = self.group.findData(cur)
        self.group.setCurrentIndex(k if k >= 0 else 0)
        self.group.blockSignals(False)
        g = p.try_find(self.group_id()) if self.group_id() else None
        pts = g.points if g is not None else []
        self.table.blockSignals(True)
        self.table.setRowCount(len(pts))
        self._ids = [q.id for q in pts]
        for r, q in enumerate(pts):
            # Rows are kept and only changed where they differ: building a menu per
            # point on every edit made each new point slower than the last.
            combo = self.table.cellWidget(r, 1)
            if combo is None:
                name = QTableWidgetItem()
                name.setFlags(name.flags() & ~Qt.ItemIsEditable)
                self.table.setItem(r, 0, name)
                combo = QComboBox()
                combo.addItems(list(SURVEY_KINDS))
                combo.currentTextChanged.connect(lambda t, r=r: self.s.set_attr(self._ids[r], "survey", t))
                self.table.setCellWidget(r, 1, combo)
                wheel_scrolls(combo)
                for c in range(2, 6):
                    self.table.setItem(r, c, QTableWidgetItem())
            if combo.currentText() != q.survey:
                combo.blockSignals(True)
                combo.setCurrentText(q.survey)
                combo.blockSignals(False)
            texts = (q.name, None, *(f"{v:g}" for v in q.survey_pos), f"{q.survey_weight:g}")
            for c, text in enumerate(texts):
                if text is not None and self.table.item(r, c).text() != text:
                    self.table.item(r, c).setText(text)
        self.table.blockSignals(False)

    def _edited(self, it: QTableWidgetItem) -> None:
        pid = self._ids[it.row()]
        q = self.s.project.find(pid)
        try:
            if 2 <= it.column() <= 4:
                pos = list(q.survey_pos)
                pos[it.column() - 2] = float(it.text())
                self.s.set_attr(pid, "survey_pos", tuple(pos))
            elif it.column() == 5:
                self.s.set_attr(pid, "survey_weight", float(it.text()))
        except ValueError as exc:
            log.error("Survey edit: %s", exc)
            self.refresh()

    def import_file(self, path: str, unit: str | None = None, kind: str | None = None) -> int:
        gid = self.group_id()
        if not gid:
            log.error("Survey import: create a point group first")
            return 0
        cmds = survey.import_survey(self.s.project, path, unit or self.unit.currentText(), gid,
                                    kind or self.import_kind.currentText())
        if cmds:
            self.s.batch("Import survey", cmds)
        log.info("Imported survey from %s (%d edits)", path, len(cmds))
        return len(cmds)

    def browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import survey", "", "Survey (*.csv *.txt *.obj)")
        if path:
            self.import_file(path)


def install(window):
    cons = ConstraintEditor(window)
    surv = SurveyEditor(window)
    window.add_dock(cons, "Constraints", "dock.solve_constraints", Qt.RightDockWidgetArea, layouts=("Solving",))
    window.add_dock(surv, "Survey", "dock.solve_survey", Qt.RightDockWidgetArea, layouts=("Solving",))
    window.import_menu.addAction(window.reg.add("solve.import_survey", "&Survey...", surv.browse,
                                                "Import survey points (CSV name,x,y,z or OBJ)"))
    window.solve_menu.addAction(window.reg.add("solve.add_constraint", "Add &constraint from selection",
                                               cons.add_from_selection))
    return {"constraints": cons, "survey": surv}
