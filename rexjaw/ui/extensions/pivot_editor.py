"""Pivot editor panel (Phase 6 UI).

For the selected point group (a group, or a point inside one):

* Pivot position: typed, or taken from a picked 3D point / locator (mesh).
* Orientation: typed angles, an axis aimed from pick 1 to pick 2, or an axis
  set to the normal of the plane through picks 1-3.
* "Set pivot" only writes pivot_pos / pivot_rot (the motion curves are kept,
  so the object moves). "Change pivot keeping motion" calls the solver's
  ``convert_pivot`` so the object stays where it is on every frame.
* Solved channels tx..rz: writes ``solve_channels`` and locks the others
  (on the group; for a camera group, on its camera, which is what moves).
* Rotation order, pivot parent (loops refused), read-only scale.
* "Solve this group": the solver with options limited to this group.

Every change is one undo step. Hotkeys: F6 shows the panel, Ctrl+F6 solves
the selected group.
"""
from __future__ import annotations

import copy
import logging

import numpy as np
from PySide6.QtCore import QThread
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox,
                               QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

from rexjaw.core.scene import ROTATION_ORDERS, Camera, PointGroup

log = logging.getLogger("rexjaw.pivot")

CHANNELS = ("tx", "ty", "tz", "rx", "ry", "rz")
_BIG = 1e9


def _spin(decimals: int = 4) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(-_BIG, _BIG)
    w.setDecimals(decimals)
    w.setButtonSymbols(QDoubleSpinBox.NoButtons)
    w.setKeyboardTracking(False)
    w.setMinimumWidth(60)
    return w


class PivotEditor(QWidget):
    def __init__(self, window):
        super().__init__()
        self.win = window
        self.session = window.session
        self.group_id = ""
        self._pending = False
        self._loading = False
        self.thread: QThread | None = None
        self.worker = None
        self.last_result = None

        lay = QVBoxLayout(self)
        self.title = QLabel("Select a point group")
        self.title.setStyleSheet("font-weight: 600; padding: 2px;")
        lay.addWidget(self.title)
        self.kind_note = QLabel("")
        self.kind_note.setWordWrap(True)
        lay.addWidget(self.kind_note)

        # ---- picks
        picks = QGroupBox("Picked points")
        pg = QGridLayout(picks)
        self.picks = [QComboBox() for _ in range(3)]
        for i, c in enumerate(self.picks):
            pg.addWidget(QLabel(f"{i + 1}"), i, 0)
            pg.addWidget(c, i, 1)
        self.b_from_sel = QPushButton("Fill from selection")
        self.b_from_sel.setToolTip("Use the points selected in the Object Browser, in order")
        self.b_from_sel.clicked.connect(self.picks_from_selection)
        pg.addWidget(self.b_from_sel, 3, 1)
        lay.addWidget(picks)

        # ---- position
        pos_box = QGroupBox("Pivot position (group rest space)")
        pf = QVBoxLayout(pos_box)
        row = QHBoxLayout()
        self.pos = [_spin() for _ in range(3)]
        for s in self.pos:
            row.addWidget(s)
            s.valueChanged.connect(self._mark)
        pf.addLayout(row)
        self.b_pos_pick = QPushButton("Position at pick 1")
        self.b_pos_pick.clicked.connect(self.position_from_pick)
        pf.addWidget(self.b_pos_pick)
        lay.addWidget(pos_box)

        # ---- orientation
        rot_box = QGroupBox("Pivot orientation (degrees)")
        rf = QVBoxLayout(rot_box)
        row = QHBoxLayout()
        self.rot = [_spin(3) for _ in range(3)]
        for s in self.rot:
            row.addWidget(s)
            s.valueChanged.connect(self._mark)
        rf.addLayout(row)
        row = QHBoxLayout()
        self.aim_axis = QComboBox()
        self.aim_axis.addItems(["X", "Y", "Z"])
        self.b_aim = QPushButton("Aim axis 1 → 2")
        self.b_aim.clicked.connect(self.orient_from_two)
        row.addWidget(self.aim_axis)
        row.addWidget(self.b_aim)
        rf.addLayout(row)
        row = QHBoxLayout()
        self.normal_axis = QComboBox()
        self.normal_axis.addItems(["X", "Y", "Z"])
        self.normal_axis.setCurrentText("Y")
        self.b_plane = QPushButton("Axis = normal of plane 1 2 3")
        self.b_plane.clicked.connect(self.orient_from_plane)
        row.addWidget(self.normal_axis)
        row.addWidget(self.b_plane)
        rf.addLayout(row)
        lay.addWidget(rot_box)

        row = QHBoxLayout()
        self.b_default = QPushButton("Default")
        self.b_default.setToolTip("Group origin and world axes (press Set or Change to apply)")
        self.b_default.clicked.connect(self.reset_default)
        self.b_revert = QPushButton("Revert")
        self.b_revert.clicked.connect(self.load)
        row.addWidget(self.b_default)
        row.addWidget(self.b_revert)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.b_set = QPushButton("Set pivot")
        self.b_set.setToolTip("Write the pivot; motion curves are kept, so the object moves")
        self.b_set.clicked.connect(self.set_pivot)
        self.b_convert = QPushButton("Change pivot keeping motion")
        self.b_convert.setToolTip("Re-express the motion curves so the object stays put on every frame")
        self.b_convert.clicked.connect(self.change_pivot_keeping_motion)
        row.addWidget(self.b_set)
        row.addWidget(self.b_convert)
        lay.addLayout(row)
        self.pivot_state = QLabel("")
        lay.addWidget(self.pivot_state)

        # ---- channels, order, parent, scale
        ch_box = QGroupBox("Solved channels (the others are locked)")
        cl = QHBoxLayout(ch_box)
        self.ch = {}
        for c in CHANNELS:
            cb = QCheckBox(c)
            cb.toggled.connect(lambda _on, c=c: self.channels_changed())
            self.ch[c] = cb
            cl.addWidget(cb)
        lay.addWidget(ch_box)
        form = QFormLayout()
        self.order = QComboBox()
        self.order.addItems(list(ROTATION_ORDERS))
        self.order.activated.connect(lambda _i: self.set_rotation_order(self.order.currentText()))
        form.addRow("Rotation order", self.order)
        self.parent = QComboBox()
        self.parent.activated.connect(lambda _i: self.set_parent(self.parent.currentData() or ""))
        form.addRow("Pivot parent", self.parent)
        self.scale = QLabel("1.000  1.000  1.000  (fixed, never solved)")
        form.addRow("Scale", self.scale)
        lay.addLayout(form)

        row = QHBoxLayout()
        self.b_solve = QPushButton("Solve this group")
        self.b_solve.clicked.connect(self.solve_group)
        self.b_cancel = QPushButton("Cancel")
        self.b_cancel.setEnabled(False)
        self.b_cancel.clicked.connect(self.cancel)
        row.addWidget(self.b_solve)
        row.addWidget(self.b_cancel)
        lay.addLayout(row)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        lay.addStretch(1)

        window.browser.selection_changed.connect(self.follow_selection)
        self.session.subscribe(self.refresh)
        self.load()

    # ----------------------------------------------------------------- state
    def group(self) -> PointGroup | None:
        n = self.session.project.try_find(self.group_id) if self.group_id else None
        return n if isinstance(n, PointGroup) else None

    def mover(self, g: PointGroup):
        """The node whose channels move: the group, or a camera group's camera."""
        if g.kind == "camera":
            cam = self.session.project.try_find(g.camera_id) if g.camera_id else None
            return cam if isinstance(cam, Camera) else None
        return g

    def follow_selection(self, ids: list[str]) -> None:
        p = self.session.project
        for nid in ids:
            n = p.try_find(nid)
            if isinstance(n, PointGroup):
                return self.set_group(n.id)
            if n is not None and n.KIND == "point":
                return self.set_group(p.group_of(n.id).id)

    def set_group(self, group_id: str) -> None:
        if group_id != self.group_id:
            self.group_id = group_id
            self._pending = False
            self.load()

    def _mark(self, *_):
        if not self._loading:
            self._pending = True
            self._update_state()

    def refresh(self) -> None:
        if self.group() is None and self.group_id:
            self.group_id = ""
        if self._pending:
            self._fill_lists()
            self._load_flags()
        else:
            self.load()

    def load(self) -> None:
        """Show the group's current values (drops pending edits)."""
        self._pending = False
        g = self.group()
        enabled = g is not None and g.kind != "mocap"
        for w in self.findChildren(QPushButton) + self.findChildren(QDoubleSpinBox) + \
                self.findChildren(QCheckBox) + self.findChildren(QComboBox):
            w.setEnabled(enabled)
        self.b_cancel.setEnabled(self.running)
        if self.running:
            self.b_solve.setEnabled(False)
        self._fill_lists()
        if g is None:
            self.title.setText("Select a point group")
            self.kind_note.setText("")
            self.pivot_state.setText("")
            return
        self.title.setText(f"{g.name}  ({g.kind} group)")
        self.kind_note.setText(
            "Mocap groups have no pivot." if g.kind == "mocap" else
            "Camera group: the channels and rotation order are the camera's." if g.kind == "camera" else "")
        self._loading = True
        try:
            for s, v in zip(self.pos, g.pivot_pos):
                s.setValue(float(v))
            for s, v in zip(self.rot, g.pivot_rot):
                s.setValue(float(v))
        finally:
            self._loading = False
        self._load_flags()
        self._update_state()

    def _load_flags(self) -> None:
        g = self.group()
        if g is None:
            return
        mover = self.mover(g)
        solved = set(g.solve_channels.split())
        locked = set(mover.locked) if mover is not None else set()
        for c, cb in self.ch.items():
            cb.blockSignals(True)
            cb.setChecked(c in solved and c not in locked)
            cb.blockSignals(False)
        self.order.setCurrentText(mover.rotation_order if mover is not None else g.rotation_order)

    def _fill_lists(self) -> None:
        p = self.session.project
        for combo in self.picks:
            keep = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("(none)", "")
            for grp in p.groups:
                for pt in grp.points:
                    if pt.solved:
                        combo.addItem(f"{pt.name}  [{grp.name}]", pt.id)
            for m in p.meshes:
                combo.addItem(f"{m.name}  [locator]", m.id)
            i = combo.findData(keep)
            combo.setCurrentIndex(max(0, i))
            combo.blockSignals(False)
        g = self.group()
        self.parent.blockSignals(True)
        self.parent.clear()
        self.parent.addItem("(world)", "")
        for other in p.groups:
            if g is not None and other.id != g.id and other.kind == "object":
                self.parent.addItem(other.name, other.id)
        if g is not None:
            self.parent.setCurrentIndex(max(0, self.parent.findData(g.pivot_parent_id)))
        self.parent.blockSignals(False)

    def _update_state(self) -> None:
        pos, rot = self.values()
        default = not np.any(pos) and not np.any(rot)
        text = "Default pivot (group origin, world axes)" if default else "Custom pivot"
        self.pivot_state.setText(text + ("  - not applied" if self._pending else ""))

    def values(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return tuple(s.value() for s in self.pos), tuple(s.value() for s in self.rot)

    def set_values(self, pos=None, rot=None) -> None:
        self._loading = True
        try:
            if pos is not None:
                for s, v in zip(self.pos, pos):
                    s.setValue(float(v))
            if rot is not None:
                for s, v in zip(self.rot, rot):
                    s.setValue(float(v))
        finally:
            self._loading = False
        self._pending = True
        self._update_state()

    def _say(self, text: str, warn: bool = False) -> None:
        self.status.setText(text)
        (log.warning if warn else log.info)("%s", text)
        if hasattr(self.win, "statusBar"):
            self.win.statusBar().showMessage(text, 5000)

    # ------------------------------------------------------------------ picks
    def picks_from_selection(self) -> None:
        ids = [i for i in self.win.browser.selected_ids()
               if getattr(self.session.project.try_find(i), "KIND", "") in ("point", "mesh")]
        for combo, nid in zip(self.picks, ids + [""] * 3):
            i = combo.findData(nid)
            combo.setCurrentIndex(max(0, i))
        if len(ids) and all(self.picks[k].currentData() != ids[k] for k in range(min(3, len(ids)))):
            self._say("Only solved points and locators can be picked", warn=True)

    def _picked(self, n: int) -> list[np.ndarray] | None:
        from rexjaw.core.adjust.rotations import to_group_rest

        g = self.group()
        ids = [c.currentData() for c in self.picks[:n]]
        if g is None or not all(ids):
            self._say(f"Pick {n} point{'s' if n > 1 else ''} first", warn=True)
            return None
        frame = float(self.win.playback.frame)
        return [to_group_rest(self.session.project, g, i, frame) for i in ids]

    def position_from_pick(self) -> None:
        pts = self._picked(1)
        if pts:
            self.set_values(pos=pts[0])

    def _set_rotation_matrix(self, R) -> None:
        from rexjaw.core.adjust.rotations import matrix_to_euler

        self.set_values(rot=matrix_to_euler(R, self.order.currentText()))

    def orient_from_two(self) -> None:
        from rexjaw.core.adjust.rotations import frame_from_two_points

        pts = self._picked(2)
        if pts:
            try:
                self._set_rotation_matrix(frame_from_two_points(pts[0], pts[1], self.aim_axis.currentText()))
            except ValueError as exc:
                self._say(str(exc), warn=True)

    def orient_from_plane(self) -> None:
        from rexjaw.core.adjust.rotations import frame_from_plane

        pts = self._picked(3)
        if pts:
            try:
                self._set_rotation_matrix(frame_from_plane(*pts, self.normal_axis.currentText()))
            except ValueError as exc:
                self._say(str(exc), warn=True)

    def reset_default(self) -> None:
        self.set_values((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    # ---------------------------------------------------------------- writes
    def set_pivot(self) -> None:
        g = self.group()
        if g is None:
            return
        pos, rot = self.values()
        try:
            self.session.set_attrs([(g.id, "pivot_pos", pos), (g.id, "pivot_rot", rot)], label="Set pivot")
        except (ValueError, KeyError) as exc:
            return self._say(str(exc), warn=True)
        self._pending = False
        self.load()
        self._say("Pivot set (motion curves unchanged)")

    def change_pivot_keeping_motion(self) -> None:
        g = self.group()
        if g is None:
            return
        try:
            from rexjaw.core.solve import convert_pivot
        except ImportError as exc:
            return self._say(f"The solver is not available: {exc}", warn=True)
        pos, rot = self.values()
        try:
            cmds = convert_pivot(self.session.project, g.id, pos, rot)
            self.session.batch("Change pivot keeping motion", cmds)
        except (ValueError, KeyError) as exc:
            return self._say(str(exc), warn=True)
        self._pending = False
        self.load()
        self._say("Pivot changed; the motion is unchanged")

    def channels_changed(self) -> None:
        g = self.group()
        if g is None:
            return
        on = [c for c in CHANNELS if self.ch[c].isChecked()]
        off = [c for c in CHANNELS if c not in on]
        mover = self.mover(g)
        cmds = []
        from rexjaw.core.commands import SetAttr, SetLocked
        if " ".join(on) != g.solve_channels:
            cmds.append(SetAttr(g.id, "solve_channels", " ".join(on)))
        if mover is not None:
            if on:
                cmds.append(SetLocked(mover.id, on, False))
            if off:
                cmds.append(SetLocked(mover.id, off, True))
        self.session.batch("Set solved channels", cmds)

    def set_rotation_order(self, order: str) -> None:
        g = self.group()
        mover = self.mover(g) if g is not None else None
        if mover is None or mover.rotation_order == order:
            return
        edits = [(mover.id, "rotation_order", order)]
        if mover is not g:
            edits.append((g.id, "rotation_order", order))
        self.session.set_attrs(edits, label="Set rotation order")

    def set_parent(self, parent_id: str) -> None:
        g = self.group()
        if g is None or g.pivot_parent_id == parent_id:
            return
        try:
            self.session.set_attr(g.id, "pivot_parent_id", parent_id)
            self._say("Pivot parent set" if parent_id else "Pivot parent cleared")
        except ValueError as exc:
            self._say(f"Refused: {exc}", warn=True)
            self._fill_lists()

    # ------------------------------------------------------------------ solve
    @property
    def running(self) -> bool:
        return self.thread is not None

    def solve_options(self):
        """Solver options limited to this group. Starts from the Solver panel's
        settings when that panel is installed."""
        from rexjaw.core.solve import SolveOptions
        from rexjaw.core.solve.build import camera_has_pose

        g = self.group()
        ext = getattr(self.win, "extensions", {}).get("solve_panel")
        opts = ext["panel"].options(refine=False) if isinstance(ext, dict) and "panel" in ext else SolveOptions()
        opts = copy.copy(opts)
        opts.groups = [g.id]
        p = self.session.project
        if g.kind == "camera":
            opts.cameras = [g.camera_id] if g.camera_id else []
        else:
            # Hold every camera that is already solved (an id that is no camera
            # selects none); solve the group's camera only if it has no pose yet.
            cam = p.try_find(g.camera_id) if g.camera_id else None
            unsolved = [c.id for c in p.cameras if not camera_has_pose(c)]
            opts.cameras = unsolved if unsolved else [g.id]
            opts.refine = any(len(g.curves.get(c, ())) for c in CHANNELS) and cam is not None
        return opts

    def solve_group(self, wait: bool = False) -> None:
        g = self.group()
        if g is None:
            self._say("Solve Selected Group: select a point group first.")
            return
        if self.running:
            self._say("Solve Selected Group: calculation already in progress.")
            return
        try:
            from rexjaw.ui.extensions.solve_panel import _Worker
            opts = self.solve_options()
        except ImportError as exc:
            return self._say(f"The solver is not available: {exc}", warn=True)
        note = " (its parents are held; solve them first)" if g.pivot_parent_id else ""
        self._say(f"Solving {g.name}{note}...")
        self.worker = _Worker(copy.deepcopy(self.session.project), opts)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(lambda f, t: self.status.setText(f"{t} ({100 * f:.0f} %)"))
        self.worker.finished.connect(self._finished)
        self._label = f"Solve group {g.name}"
        self.b_solve.setEnabled(False)
        self.b_cancel.setEnabled(True)
        self.thread.start()
        if wait:
            from PySide6.QtWidgets import QApplication
            while self.running:
                self.thread.wait(20)
                QApplication.processEvents()

    def cancel(self) -> None:
        if self.worker is not None:
            self.worker.cancelled = True
            self._say("Cancelling...")

    def _finished(self, res, err) -> None:
        self.thread.quit()
        self.thread.wait()
        self.thread = self.worker = None
        self.b_solve.setEnabled(self.group() is not None)
        self.b_cancel.setEnabled(False)
        if err is not None:
            from rexjaw.core.solve import SolveCancelled
            return self._say("Solve cancelled" if isinstance(err, SolveCancelled) else f"Solve failed: {err}",
                             warn=not isinstance(err, SolveCancelled))
        try:
            self.session.batch(self._label, res.commands())
        except Exception as exc:
            return self._say(f"Could not apply the solve: {exc}", warn=True)
        self.last_result = res
        self._say(f"{self._label}: {res.report.summary()}")


def install(window):
    panel = PivotEditor(window)
    dock = window.add_dock(panel, "Pivot Editor", "dock.pivot_editor", layouts=("Solving",))

    def show():
        dock.show()
        dock.raise_()

    m = window.solve_menu
    m.addSeparator()
    m.addAction(window.reg.add("pivot.editor", "&Pivot editor", show, "Show the pivot editor", default="Alt+F6"))
    m.addAction(window.reg.add("pivot.solve_group", "Solve selected &group", panel.solve_group,
                               "Solve only the selected point group", default="Ctrl+F6"))
    return {"panel": panel, "dock": dock}
