"""Attribute Editor sections for point weights and camera / object post filters.

* Point "Weight" section: the selected points' weight on one camera (or on
  every camera), 0..100, and the animated weighting switches (keyframed
  curve, timeline blending, position blending, automatic from the track
  quality). See rexjaw/core/track/weights.py.
* Camera / object group "Postfilter" section: a filter type and a strength
  0..100 per channel, a lock per channel, "Filter and Lock", and the locked
  frame ranges. See rexjaw/core/solve/postfilter.py and
  rexjaw/core/curves/frame_locks.py.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from rexjaw.core.commands import SetCurve, SetLocked
from rexjaw.core.curves import frame_locks as FL
from rexjaw.core.scene import Camera, Curve, Point, PointGroup
from rexjaw.core.solve import postfilter as PF
from rexjaw.core.track import weights as W


def _spin(lo, hi, dec, step, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setSingleStep(step)
    s.setKeyboardTracking(False)
    if suffix:
        s.setSuffix(suffix)
    return s


_SHORT = {"off": "Off", "smooth": "Smooth", "fourier": "Fourier", "median": "Median"}


def _ranges_text(rs) -> str:
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in rs)


# ------------------------------------------------------------------ weights


class WeightBox(QWidget):
    """Weight of the selected points on one camera (or all their cameras)."""

    def __init__(self, window, ids: list[str]):
        super().__init__()
        self.window, self.session, self.ids = window, window.session, list(ids)
        self._busy = False
        g = QGridLayout(self)
        g.setContentsMargins(4, 2, 4, 4)
        g.setVerticalSpacing(3)
        self.cam = QComboBox()
        self.cam.setToolTip("The camera whose weight is shown and edited")
        self.all_cams = QCheckBox("All cameras")
        self.all_cams.setToolTip("Edits apply to the points' weight on every camera they are tracked in")
        self.weight = _spin(0.0, 100.0, 3, 0.1)
        self.weight.setToolTip("Static weight 0..100 (default 1). 0 leaves the point out of the solve.")
        self.curve = QCheckBox("Keyframed curve")
        self.curve.setToolTip("Use the keyed weight curve (Curve Editor: 'weight keys') instead of the static weight")
        self.b_key = QPushButton("Key")
        self.b_key.setToolTip("Key the weight at the current frame (turns the keyframed curve on)")
        self.b_clear = QPushButton("Clear")
        self.b_clear.setToolTip("Delete the weight keys and turn the keyframed curve off")
        self.timeline = QCheckBox("Timeline blending")
        self.timeline.setToolTip("Fade the weight in / out at the start and end of every tracked stretch")
        self.fade_in = QSpinBox()
        self.fade_out = QSpinBox()
        for sp, t in ((self.fade_in, "in "), (self.fade_out, "out ")):
            sp.setRange(0, 10000)
            sp.setPrefix(t)
            sp.setSuffix(" fr")
            sp.setKeyboardTracking(False)
        self.position = QCheckBox("Position blending")
        self.position.setToolTip("Fade the weight to 0 near the image border")
        self.border = _spin(0.0, 50.0, 1, 1.0, " %")
        self.border.setToolTip("Border width in percent of the image width / height")
        self.auto = QCheckBox("Automatic (quality)")
        self.auto.setToolTip("Scale by the tracker's match quality: 0 below the minimum, 1 at quality 1")
        self.min_q = _spin(0.0, 0.99, 2, 0.05)
        self.min_q.setPrefix("min ")
        self.now = QLabel()
        self.now.setObjectName("dim")
        r = 0
        g.addWidget(QLabel("Camera"), r, 0, Qt.AlignRight)
        g.addWidget(self.cam, r, 1, 1, 2)
        r += 1
        g.addWidget(self.all_cams, r, 1, 1, 2)
        r += 1
        g.addWidget(QLabel("Weight"), r, 0, Qt.AlignRight)
        g.addWidget(self.weight, r, 1, 1, 2)
        r += 1
        g.addWidget(self.curve, r, 0, 1, 1)
        h = QHBoxLayout()
        h.addWidget(self.b_key)
        h.addWidget(self.b_clear)
        g.addLayout(h, r, 1, 1, 2)
        r += 1
        g.addWidget(self.timeline, r, 0)
        g.addWidget(self.fade_in, r, 1)
        g.addWidget(self.fade_out, r, 2)
        r += 1
        g.addWidget(self.position, r, 0)
        g.addWidget(self.border, r, 1)
        r += 1
        g.addWidget(self.auto, r, 0)
        g.addWidget(self.min_q, r, 1)
        r += 1
        g.addWidget(self.now, r, 0, 1, 3)
        self.cam.currentIndexChanged.connect(lambda _i: self.refresh())
        self.weight.valueChanged.connect(lambda v: self.set(weight=float(v)))
        self.curve.toggled.connect(lambda on: self.set(curve=on))
        self.timeline.toggled.connect(lambda on: self.set(timeline=on))
        self.fade_in.valueChanged.connect(lambda v: self.set(fade_in=int(v)))
        self.fade_out.valueChanged.connect(lambda v: self.set(fade_out=int(v)))
        self.position.toggled.connect(lambda on: self.set(position=on))
        self.border.valueChanged.connect(lambda v: self.set(border=float(v)))
        self.auto.toggled.connect(lambda on: self.set(auto=on))
        self.min_q.valueChanged.connect(lambda v: self.set(min_quality=float(v)))
        self.b_key.clicked.connect(self.key)
        self.b_clear.clicked.connect(self.clear_keys)
        self._fill_cameras()
        self.refresh()

    def points(self) -> list[Point]:
        out = [self.session.project.try_find(i) for i in self.ids]
        return [p for p in out if isinstance(p, Point)]

    def _fill_cameras(self) -> None:
        cams = []
        for p in self.points():
            for c in self.session.project.cameras:
                if c.id in p.tracks and c not in cams:
                    cams.append(c)
        self.cam.blockSignals(True)
        self.cam.clear()
        for c in cams:
            self.cam.addItem(c.name, c.id)
        act = self.window.active_camera() if hasattr(self.window, "active_camera") else None
        i = self.cam.findData(act.id) if act is not None else -1
        self.cam.setCurrentIndex(max(i, 0))
        self.cam.blockSignals(False)

    def camera_id(self) -> str:
        return self.cam.currentData() or ""

    def _cams_of(self, p: Point) -> list[str]:
        if self.all_cams.isChecked():
            return list(p.tracks) or [self.camera_id()]
        return [self.camera_id()] if self.camera_id() else []

    def _frame(self) -> int:
        pb = getattr(self.window, "playback", None)
        return int(pb.frame) if pb is not None else 1

    def set(self, **changes) -> None:
        if self._busy:
            return
        cmds = []
        for p in self.points():
            cmds += W.settings_cmds(p, self._cams_of(p), **changes)
        if cmds:
            self.session.batch("Point weight", cmds)

    def key(self) -> None:
        f = self._frame()
        cmds = []
        for p in self.points():
            for cid in self._cams_of(p):
                s = W.settings(p, cid)
                ch = W.key_channel(cid)
                old = p.curves.get(ch)
                if s.curve and old is not None and len(old):
                    val = float(old.evaluate(float(f)))
                else:
                    val = s.weight
                fr = [f] + ([int(x) for x in old.frames if x != f] if old is not None else [])
                vs = [val] + ([float(v) for x, v in zip(old.frames, old.values) if x != f] if old is not None else [])
                cmds.append(SetCurve(p.id, ch, Curve(fr, vs, old.interp if old is not None else "linear")))
                cmds += W.settings_cmds(p, [cid], curve=True)
        if cmds:
            self.session.batch("Key point weight", cmds)

    def clear_keys(self) -> None:
        cmds = []
        for p in self.points():
            for cid in self._cams_of(p):
                if W.key_channel(cid) in p.curves:
                    cmds.append(SetCurve(p.id, W.key_channel(cid), None))
                cmds += W.settings_cmds(p, [cid], curve=False)
        if cmds:
            self.session.batch("Clear point weight keys", cmds)

    def refresh(self) -> None:
        pts = self.points()
        if pts and self.camera_id() not in pts[0].tracks:
            self._fill_cameras()          # a track was added or deleted
        cid = self.camera_id()
        if not pts or not cid or cid not in pts[0].tracks:
            self.now.setText("No 2D track: track the point first")
            return
        p = pts[0]
        s = W.settings(p, cid)
        self._busy = True
        try:
            for w, v in ((self.weight, s.weight), (self.border, s.border), (self.min_q, s.min_quality)):
                w.setValue(v)
            for w, v in ((self.fade_in, s.fade_in), (self.fade_out, s.fade_out)):
                w.setValue(v)
            for w, v in ((self.curve, s.curve), (self.timeline, s.timeline), (self.position, s.position),
                         (self.auto, s.auto)):
                w.setChecked(v)
        finally:
            self._busy = False
        self.weight.setEnabled(not s.curve)
        self.fade_in.setEnabled(s.timeline)
        self.fade_out.setEnabled(s.timeline)
        self.border.setEnabled(s.position)
        self.min_q.setEnabled(s.auto)
        cam = self.session.project.try_find(cid)
        size = (cam.width, cam.height) if isinstance(cam, Camera) and cam.width and cam.height else None
        f = self._frame()
        nk = len(p.curves.get(W.key_channel(cid), ()))
        keys = f"   ({nk} keys)" if nk else ""
        if p.passive:
            self.now.setText("Passive: not used by the solve" + keys)
        elif p.tracks.get(cid) is None or p.tracks[cid].at(f) is None:
            self.now.setText(f"No 2D position on frame {f}" + keys)
        else:
            self.now.setText(f"Weight at frame {f}: {W.frame_weight(p, cid, f, size):.3f}" + keys)


# -------------------------------------------------------------- post filters


class PostfilterBox(QWidget):
    """Post filter type and strength per channel of a camera or object group,
    with channel locks and the locked frame ranges.

    As in 3DE, setting a type or strength only stores it: Calc (Alt+C) filters
    the new solve with it. Filter Now (or Calc > Filter All Curves) applies it
    to the curves there are without a new Calc."""

    def __init__(self, window, node_id: str):
        super().__init__()
        self.window, self.session, self.node_id = window, window.session, node_id
        self._busy = False
        # ask(node, channels) -> "raw" | "current" | None; replaced in tests
        self.ask = self._ask
        node = self.node()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 4)
        g = QGridLayout()
        g.setVerticalSpacing(2)
        for c, t in enumerate(("", "Filter", "Strength", "Lock")):
            lab = QLabel(t)
            lab.setObjectName("dim")
            g.addWidget(lab, 0, c)
        self.all_type = QComboBox()
        self.all_val = _spin(0.0, 100.0, 1, 5.0, " %")
        self.all_type.setMaximumWidth(96)
        self.all_val.setMaximumWidth(84)
        self.all_type.setToolTip("Filter for every unlocked channel")
        self.all_val.setToolTip("Strength for every unlocked channel (0 = no filtering)")
        g.addWidget(QLabel("All"), 1, 0)
        g.addWidget(self.all_type, 1, 1)
        g.addWidget(self.all_val, 1, 2)
        for t in PF.TYPES:
            self.all_type.addItem(_SHORT[t], t)
            self.all_type.setItemData(self.all_type.count() - 1, PF.TYPE_LABELS[t], Qt.ToolTipRole)
        self.rows: dict[str, tuple[QComboBox, QDoubleSpinBox, QCheckBox, QLabel]] = {}
        for i, ch in enumerate(PF.channels(node)):
            combo = QComboBox()
            for t in PF.TYPES:
                combo.addItem(_SHORT[t], t)
                combo.setItemData(combo.count() - 1, PF.TYPE_LABELS[t], Qt.ToolTipRole)
            val = _spin(0.0, 100.0, 1, 5.0, " %")
            combo.setMaximumWidth(96)
            val.setMaximumWidth(84)
            lock = QCheckBox()
            lock.setToolTip(f"Lock {ch}: Calc and the post filter leave it alone")
            fr = QLabel(ch)
            r = i + 3
            g.addWidget(fr, r, 0)
            g.addWidget(combo, r, 1)
            g.addWidget(val, r, 2)
            g.addWidget(lock, r, 3, Qt.AlignCenter)
            combo.currentIndexChanged.connect(lambda _i, ch=ch: self._row_changed(ch))
            val.valueChanged.connect(lambda _v, ch=ch: self._row_changed(ch))
            lock.toggled.connect(lambda on, ch=ch: self.lock([ch], on))
            self.rows[ch] = (combo, val, lock, fr)
        lay.addLayout(g)
        h = QHBoxLayout()
        self.b_refilter = QPushButton("Filter Now")
        self.b_refilter.setToolTip("Filter the curves with these settings now, without a new Calc "
                                   "(Calc, Alt+C, filters the new solve by itself)")
        self.b_filter_lock = QPushButton("Filter and Lock")
        self.b_filter_lock.setToolTip("Filter, then lock every filtered channel (one undo step)")
        self.b_unlock_frames = QPushButton("Unlock frames")
        self.b_unlock_frames.setToolTip("Remove every locked frame range of this node")
        for b in (self.b_refilter, self.b_filter_lock):
            h.addWidget(b)
        lay.addLayout(h)
        lay.addWidget(self.b_unlock_frames)
        self.status = QLabel()
        self.status.setObjectName("dim")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.all_type.activated.connect(lambda _i: self.set_all())
        self.all_val.valueChanged.connect(lambda _v: self.set_all())
        self.b_refilter.clicked.connect(lambda: self.apply({}))
        self.b_filter_lock.clicked.connect(self.filter_and_lock)
        self.b_unlock_frames.clicked.connect(self.unlock_frames)
        self.refresh()

    def node(self):
        return self.session.project.try_find(self.node_id)

    # ------------------------------------------------------------ editing

    def _ask(self, node, chans) -> str | None:
        box = QMessageBox(self)
        box.setWindowTitle("Post filter")
        box.setText(f"{node.name}: {' '.join(chans)} were edited after filtering.\n\n"
                    "Re-filtering from the raw solve replaces those edits.")
        raw = box.addButton("Re-filter from raw solve", QMessageBox.AcceptRole)
        cur = box.addButton("Filter current keys", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Cancel)
        box.exec()
        return "raw" if box.clickedButton() is raw else "current" if box.clickedButton() is cur else None

    def apply(self, changes: dict, lock_after: bool = False) -> bool:
        node = self.node()
        if node is None:
            return False
        edited = [ch for ch in PF.hand_edited(node) if ch not in node.locked]
        from_current = False
        if edited:
            how = self.ask(node, edited)
            if how is None:
                self.refresh()
                return False
            from_current = how == "current"
        cmds = PF.apply_cmds(node, changes, from_current=from_current)
        if lock_after:
            probe_pf = PF.with_settings(node, changes) if changes else node.postfilter
            chans = [ch for ch in PF.channels(node) if (probe_pf.get(ch) or {}).get("type", "off") != "off"
                     and float((probe_pf.get(ch) or {}).get("value", 0)) > 0 and ch not in node.locked]
            if chans:
                cmds.append(SetLocked(node.id, chans, True))
        if cmds:
            self.session.batch("Filter and lock" if lock_after else "Post filter", cmds)
        return True

    def store(self, changes: dict) -> None:
        """Keep new settings; the next Calc (or Filter Now) filters with them."""
        node = self.node()
        if node is None or not changes:
            return
        cmds = PF.settings_cmds(node, changes)
        if cmds:
            self.session.batch("Post filter settings", cmds)

    def _row_changed(self, ch: str) -> None:
        if self._busy:
            return
        combo, val, _lock, _fr = self.rows[ch]
        self.store({ch: (combo.currentData(), float(val.value()))})

    def set_all(self) -> None:
        if self._busy:
            return
        node = self.node()
        t, v = self.all_type.currentData(), float(self.all_val.value())
        self.store({ch: (t, v) for ch in PF.channels(node) if ch not in node.locked})

    def filter_and_lock(self) -> None:
        self.apply({}, lock_after=True)

    def lock(self, chans, on: bool) -> None:
        if self._busy:
            return
        node = self.node()
        chans = [c for c in chans if (c in node.locked) != on]
        if chans:
            self.session.run(SetLocked(node.id, chans, on))

    def unlock_frames(self) -> None:
        node = self.node()
        cmds = FL.clear_cmds(node, list(getattr(node, "locked_frames", {})))
        if cmds:
            self.session.batch("Unlock frames", cmds)

    def refresh(self) -> None:
        node = self.node()
        if node is None:
            return
        self._busy = True
        try:
            for ch, (combo, val, lock, fr) in self.rows.items():
                t, v = PF.setting(node, ch)
                combo.setCurrentIndex(max(combo.findData(t), 0))
                val.setValue(v)
                lock.setChecked(ch in node.locked)
                combo.setEnabled(ch not in node.locked)
                val.setEnabled(ch not in node.locked)
                rs = FL.ranges(node, ch)
                fr.setText(ch + (" *" if rs else ""))
                fr.setToolTip(f"Locked frames {_ranges_text(rs)}" if rs else "")
        finally:
            self._busy = False
        edited = PF.hand_edited(node)
        raw = [ch for ch in PF.channels(node) if PF.raw_channel(ch) in node.curves]
        later = PF.out_of_date(node)
        bits = [f"filters: {PF.summary(node)}"]
        if later:
            bits.append(f"not applied yet to {' '.join(later)}: Calc (Alt+C) or Filter Now applies them")
        if raw:
            bits.append(f"raw solve kept for {' '.join(raw)}")
        if edited:
            bits.append(f"edited by hand: {' '.join(edited)}")
        locks = [f"{ch} {_ranges_text(FL.ranges(node, ch))}" for ch in PF.channels(node) if FL.ranges(node, ch)]
        if locks:
            bits.append(f"locked frames (*): {', '.join(locks)}")
        self.status.setText("; ".join(bits))


# ------------------------------------------------------------------ install


def install(window):
    ed = getattr(window, "attrs", None)
    if ed is None:
        return None

    def weight_section(nodes):
        if nodes and all(isinstance(n, Point) for n in nodes):
            return "Weight", WeightBox(window, [n.id for n in nodes])
        return None

    def postfilter_section(nodes):
        if len(nodes) == 1 and PF.channels(nodes[0]):
            return "Postfilter", PostfilterBox(window, nodes[0].id)
        return None

    ed.section_hooks += [weight_section, postfilter_section]

    def filter_all(how: str | None = None) -> str:
        """Calc > Filter All Curves (3DE): every camera and object group with
        its post filter settings, without a new Calc. how: "raw" / "current"
        when curves were edited after filtering (None asks)."""
        proj = window.session.project
        nodes = list(proj.cameras) + [g for g in proj.groups if g.kind == "object"]
        edited = {n.name: [c for c in PF.hand_edited(n) if c not in n.locked] for n in nodes}
        edited = {k: v for k, v in edited.items() if v}
        if not edited:
            how = "raw"
        elif how is None:
            box = QMessageBox(window)
            box.setWindowTitle("Filter All Curves")
            box.setText("Edited after filtering: " + "; ".join(f"{k}: {' '.join(v)}" for k, v in edited.items())
                        + "\n\nRe-filtering from the raw solve replaces those edits.")
            raw = box.addButton("Re-filter from raw solve", QMessageBox.AcceptRole)
            cur = box.addButton("Filter current keys", QMessageBox.ActionRole)
            box.addButton(QMessageBox.Cancel)
            box.exec()
            how = "raw" if box.clickedButton() is raw else "current" if box.clickedButton() is cur else None
            if how is None:
                return ""
        cmds, done = PF.filter_all_cmds(proj, how)
        msg = ("Filtered: " + "; ".join(done)) if done else "No post filter is set (Attribute Editor > Camera > Postfilter)"
        if cmds:
            window.session.batch("Filter all curves", cmds)
        window.statusBar().showMessage(msg, 6000)
        return msg

    reg = getattr(window, "reg", None)
    if reg is not None and "solve.filter_all" not in reg.actions:
        act = reg.add("solve.filter_all", "Filter All Curves", lambda: filter_all(),
                      "Filter every camera and object path with its post filter settings, without a new Calc")
        menu = getattr(window, "solve_menu", None)
        if menu is not None:
            menu.addSeparator()
            menu.addAction(act)
    if hasattr(window, "active_camera_changed"):
        window.active_camera_changed.connect(lambda _c: ed._build() if ed.ids else None)
    pb = getattr(window, "playback", None)
    if pb is not None and hasattr(pb, "frame_changed"):
        def on_frame(*_a):
            for w in ed.extra_widgets:
                if isinstance(w, WeightBox):
                    w.refresh()
        pb.frame_changed.connect(on_frame)
    return {"weight_section": weight_section, "postfilter_section": postfilter_section, "filter_all": filter_all}
