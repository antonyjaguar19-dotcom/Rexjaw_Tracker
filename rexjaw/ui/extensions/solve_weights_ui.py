"""Attribute Editor sections for point weights and camera / object post filters.

* Point "Weight" section: the selected points' weight on one camera (or on
  every camera), 0..100, and the animated weighting switches (keyframed
  curve, timeline blending, position blending, automatic from the track
  quality). See rexjaw/core/track/weights.py.
* "Postfilter" section of a point group or camera: 3DE's Postfilter Mode and
  one strength for every channel, the buttons Filter Now, Lock All and Unlock
  All, and folded below them a filter, strength and lock per channel, "Filter
  and Lock" and the locked frame ranges. A camera point group's postfilter is
  that of its cameras' paths. See rexjaw/core/solve/postfilter.py and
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


def filtered_nodes(project, node) -> list:
    """Whose curves the Postfilter section of a node filters: a camera's or an
    object point group's own, and for a camera point group (3DE keeps the
    setting there) those of its camera, or of every camera."""
    if PF.channels(node):
        return [node]
    if isinstance(node, PointGroup) and node.kind == "camera":
        own = project.try_find(node.camera_id) if node.camera_id else None
        return [own] if isinstance(own, Camera) else list(project.cameras)
    return []


class PostfilterBox(QWidget):
    """Postfilter Mode and strength for a whole path, with the channels one by
    one folded below.

    As in 3DE, setting a type or strength only stores it: Calc (Alt+C) filters
    the new solve with it. Filter Now (or Calc > Filter All Curves) applies it
    to the curves there are without a new Calc."""

    channels_open = False          # the folded part, kept while the editor rebuilds

    def __init__(self, window, node_id: str):
        super().__init__()
        self.window, self.session, self.node_id = window, window.session, node_id
        self._busy = False
        # ask(node, channels) -> "raw" | "current" | None; replaced in tests
        self.ask = self._ask
        from rexjaw.ui.attribute_editor import CHOICES_3DE, COMBO_WIDTH, LABEL_WIDTH
        label_width = getattr(getattr(window, "attrs", None), "label_width", LABEL_WIDTH)
        from rexjaw.ui.delta_slider import DeltaSlider

        names = CHOICES_3DE["~pf_mode"]
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 2)
        lay.setSpacing(4)

        # 3DE's two rows
        def row(text: str, w: QWidget) -> None:
            h = QHBoxLayout()
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lab = QLabel(text)
            lab.setFixedWidth(label_width)
            lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            h.addWidget(lab)
            h.addWidget(w, 1)
            lay.addLayout(h)

        self.all_type = QComboBox()
        for t in PF.TYPES:
            self.all_type.addItem(names[t], t)
            self.all_type.setItemData(self.all_type.count() - 1, PF.TYPE_LABELS[t], Qt.ToolTipRole)
        self.all_type.setPlaceholderText("Per Channel")
        self.all_type.setMinimumWidth(60)
        self.all_type.setMaximumWidth(COMBO_WIDTH)
        self.all_type.setToolTip("Filter for every channel that is not locked")
        self.all_val = DeltaSlider(0.0, 100.0, 2, step=1.0)
        self.all_val.setAccessibleName("Strength")
        self.all_val.setToolTip("Strength for every channel that is not locked (0 = no filtering): click or drag, "
                                "double-click to type")
        row("Postfilter Mode", self.all_type)
        row("Strength", self.all_val)

        self.b_refilter = QPushButton("Filter Now")
        self.b_refilter.setToolTip("Filter the curves with these settings now, without a new Calc "
                                   "(Calc, Alt+C, filters the new solve by itself)")
        self.b_lock_all = QPushButton("Lock All")
        self.b_lock_all.setToolTip("Lock every channel: Calc and the postfilter leave the curves alone")
        self.b_unlock_all = QPushButton("Unlock All")
        self.b_unlock_all.setToolTip("Unlock every channel and every locked frame range")
        lay.addLayout(self._buttons(self.b_refilter, self.b_lock_all, self.b_unlock_all))
        self.status = QLabel()
        self.status.setObjectName("dim")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        # folded: the channels one by one (RexJaw)
        self.head = QPushButton("Channels")
        self.head.setObjectName("sectionHead")
        self.head.setCheckable(True)
        self.head.setFocusPolicy(Qt.NoFocus)
        lay.addWidget(self.head)
        self.channel_box = QWidget()
        cl = QVBoxLayout(self.channel_box)
        cl.setContentsMargins(8, 0, 0, 0)
        cl.setSpacing(4)
        g = QGridLayout()
        g.setVerticalSpacing(2)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(2, 1)
        for c, t in enumerate(("Channel", "Filter", "Strength", "Lock")):
            lab = QLabel(t)
            lab.setObjectName("dim")
            g.addWidget(lab, 0, c, Qt.AlignCenter if c == 3 else Qt.AlignLeft)
        self.rows: dict[str, tuple[QComboBox, QDoubleSpinBox, QCheckBox, QLabel]] = {}
        first = self.node()
        for i, ch in enumerate(PF.channels(first) if first is not None else ()):
            combo = QComboBox()
            for t in PF.TYPES:
                combo.addItem(_SHORT[t], t)
                combo.setItemData(combo.count() - 1, PF.TYPE_LABELS[t], Qt.ToolTipRole)
            val = _spin(0.0, 100.0, 1, 5.0, " %")
            combo.setMinimumWidth(50)
            val.setMinimumWidth(50)
            lock = QCheckBox()
            lock.setToolTip(f"Lock {ch}: Calc and the postfilter leave it alone")
            fr = QLabel(ch)
            g.addWidget(fr, i + 1, 0)
            g.addWidget(combo, i + 1, 1)
            g.addWidget(val, i + 1, 2)
            g.addWidget(lock, i + 1, 3, Qt.AlignCenter)
            combo.currentIndexChanged.connect(lambda _i, ch=ch: self._row_changed(ch))
            val.valueChanged.connect(lambda _v, ch=ch: self._row_changed(ch))
            lock.toggled.connect(lambda on, ch=ch: self.lock([ch], on))
            self.rows[ch] = (combo, val, lock, fr)
        cl.addLayout(g)
        self.b_filter_lock = QPushButton("Filter and Lock")
        self.b_filter_lock.setToolTip("Filter, then lock every filtered channel (one undo step)")
        self.b_unlock_frames = QPushButton("Unlock Frames")
        self.b_unlock_frames.setToolTip("Remove every locked frame range")
        cl.addLayout(self._buttons(self.b_filter_lock, self.b_unlock_frames))
        lay.addWidget(self.channel_box)

        self.head.setChecked(PostfilterBox.channels_open)
        self.head.toggled.connect(self._fold)
        self._fold(PostfilterBox.channels_open)
        self.all_type.activated.connect(lambda _i: self._mode_picked())
        self.all_val.committed.connect(lambda _v: self.set_all())
        self.b_refilter.clicked.connect(self.filter_now)
        self.b_lock_all.clicked.connect(lambda: self.lock_all(True))
        self.b_unlock_all.clicked.connect(lambda: self.lock_all(False))
        self.b_filter_lock.clicked.connect(self.filter_and_lock)
        self.b_unlock_frames.clicked.connect(self.unlock_frames)
        self.refresh()

    @staticmethod
    def _buttons(*bs) -> QHBoxLayout:
        """A row of buttons of the same width."""
        h = QHBoxLayout()
        h.setSpacing(4)
        for b in bs:
            b.setFocusPolicy(Qt.NoFocus)
            b.setMinimumWidth(50)
            h.addWidget(b, 1)
        return h

    def _fold(self, on: bool) -> None:
        from rexjaw.ui.attribute_editor import head_icon

        PostfilterBox.channels_open = bool(on)
        self.head.setIcon(head_icon(on))
        self.channel_box.setVisible(on)
        fit = getattr(getattr(self.window, "attrs", None), "_fit_height", None)
        if fit is not None:
            fit()

    def nodes(self) -> list:
        n = self.session.project.try_find(self.node_id)
        return [] if n is None else filtered_nodes(self.session.project, n)

    def node(self):
        """The node whose settings are shown (the first camera of a camera group)."""
        ns = self.nodes()
        return ns[0] if ns else None

    def message(self, text: str) -> None:
        self.window.statusBar().showMessage(text, 6000)

    # ------------------------------------------------------------ editing

    def _ask(self, node, chans) -> str | None:
        box = QMessageBox(self)
        box.setWindowTitle("Postfilter")
        box.setText(f"{node.name}: {' '.join(chans)} were edited after filtering.\n\n"
                    "Re-filtering from the raw solve replaces those edits.")
        raw = box.addButton("Re-filter from raw solve", QMessageBox.AcceptRole)
        cur = box.addButton("Filter current keys", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Cancel)
        box.exec()
        return "raw" if box.clickedButton() is raw else "current" if box.clickedButton() is cur else None

    def filter_now(self) -> None:
        """Filter Now, saying why when there is nothing for it to do."""
        ns = self.nodes()
        have = [(n, ch) for n in ns for ch in PF.channels(n) if len(n.curves.get(ch, ()))]
        if not have:
            self.message("Filter Now: there are no calculated curves yet. Calc (Alt+C) first.")
            return
        free = [(n, ch) for n, ch in have if ch not in n.locked]
        if not free:
            self.message("Filter Now: every channel is locked. Unlock All first.")
            return
        if not any(PF.is_on(n, ch) or PF.raw_channel(ch) in n.curves for n, ch in free):
            self.message("Filter Now: Postfilter Mode is Off or the strength is 0.")
            return
        if self.apply({}):
            on = sum(PF.is_on(n, ch) for n, ch in free)
            self.message(f"Filter Now: {on} curve(s) filtered" if on else "Filter Now: the unfiltered curves are back")

    def apply(self, changes: dict, lock_after: bool = False) -> bool:
        cmds = []
        for node in self.nodes():
            edited = [ch for ch in PF.hand_edited(node) if ch not in node.locked]
            from_current = False
            if edited:
                how = self.ask(node, edited)
                if how is None:
                    self.refresh()
                    return False
                from_current = how == "current"
            cmds += PF.apply_cmds(node, changes, from_current=from_current)
            if lock_after:
                probe_pf = PF.with_settings(node, changes) if changes else node.postfilter
                chans = [ch for ch in PF.channels(node) if (probe_pf.get(ch) or {}).get("type", "off") != "off"
                         and float((probe_pf.get(ch) or {}).get("value", 0)) > 0 and ch not in node.locked]
                if chans:
                    cmds.append(SetLocked(node.id, chans, True))
        if cmds:
            self.session.batch("Filter and lock" if lock_after else "Post filter", cmds)
        return bool(self.nodes())

    def _store(self, per_node) -> None:
        cmds = [c for node, changes in per_node if changes for c in PF.settings_cmds(node, changes)]
        if cmds:
            self.session.batch("Post filter settings", cmds)

    def store(self, changes: dict) -> None:
        """Keep new settings; the next Calc (or Filter Now) filters with them."""
        self._store([(n, {ch: v for ch, v in changes.items() if ch in PF.channels(n)}) for n in self.nodes()])

    def _row_changed(self, ch: str) -> None:
        if self._busy:
            return
        combo, val, _lock, _fr = self.rows[ch]
        self.store({ch: (combo.currentData(), float(val.value()))})

    def _mode_picked(self) -> None:
        """A filter switched on at strength 0 would do nothing: it starts at 50."""
        if self.all_type.currentData() != "off" and self.all_val.value() <= 0:
            self.all_val.setValue(50.0)
        self.set_all()

    def set_all(self) -> None:
        if self._busy:
            return
        v = float(self.all_val.value())
        t = self.all_type.currentData()           # None: the channels have different filters
        free = [(n, [ch for ch in PF.channels(n) if ch not in n.locked]) for n in self.nodes()]
        if not any(chs for _n, chs in free):
            self.message("Postfilter: every channel is locked. Unlock All first.")
            self.refresh()
            return
        self._store([(n, {ch: (PF.setting(n, ch)[0] if t is None else t, v) for ch in chs}) for n, chs in free])

    def filter_and_lock(self) -> None:
        self.apply({}, lock_after=True)

    def lock(self, chans, on: bool) -> None:
        if self._busy:
            return
        cmds = []
        for node in self.nodes():
            change = [c for c in chans if c in PF.channels(node) and (c in node.locked) != on]
            if change:
                cmds.append(SetLocked(node.id, change, on))
        if cmds:
            self.session.batch("Lock channels" if on else "Unlock channels", cmds)

    def lock_all(self, on: bool) -> None:
        """Lock All / Unlock All: every channel, and unlocking also every frame range."""
        cmds = []
        for node in self.nodes():
            change = [c for c in PF.channels(node) if (c in node.locked) != on]
            if change:
                cmds.append(SetLocked(node.id, change, on))
            if not on:
                cmds += FL.clear_cmds(node, list(getattr(node, "locked_frames", {})))
        if cmds:
            self.session.batch("Lock all channels" if on else "Unlock all channels", cmds)
        self.message("Every channel is locked: Calc and the postfilter leave the curves alone" if on
                     else "Every channel is unlocked")

    def unlock_frames(self) -> None:
        cmds = [c for n in self.nodes() for c in FL.clear_cmds(n, list(getattr(n, "locked_frames", {})))]
        if cmds:
            self.session.batch("Unlock frames", cmds)

    def refresh(self) -> None:
        node = self.node()
        for w in (self.all_type, self.all_val, self.b_refilter, self.b_lock_all, self.b_unlock_all):
            w.setEnabled(node is not None)
        self.head.setVisible(node is not None)
        if node is None:
            self.channel_box.hide()
            self.status.setText("No 3D path to filter: a mocap point group has none, and a camera point group needs "
                                "a camera.")
            return
        nodes = self.nodes()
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
            # locked channels keep their own setting: they do not count
            every = [(n, ch) for n in nodes for ch in PF.channels(n)]
            free = [(n, ch) for n, ch in every if ch not in n.locked] or every
            free = [(n, ch) for n, ch in free if len(n.curves.get(ch, ()))] or free      # a fixed focal length
            kinds = {PF.setting(n, ch)[0] for n, ch in free}
            self.all_type.setCurrentIndex(self.all_type.findData(kinds.pop()) if len(kinds) == 1 else -1)
            self.all_val.setValue(max(PF.setting(n, ch)[1] for n, ch in free))
        finally:
            self._busy = False
        n_lock = sum(ch in n.locked for n, ch in every)
        self.b_lock_all.setEnabled(n_lock < len(every))
        self.b_unlock_all.setEnabled(n_lock > 0 or any(FL.ranges(n, ch) for n, ch in every))
        bits = []
        if n_lock:
            bits.append("every channel is locked" if n_lock == len(every) else
                        "locked: " + " ".join(dict.fromkeys(ch for n, ch in every if ch in n.locked)))
        later = list(dict.fromkeys(ch for n in nodes for ch in PF.out_of_date(n)))
        if later:
            bits.append(f"not applied yet to {' '.join(later)}: Calc (Alt+C) or Filter Now applies them")
        edited = list(dict.fromkeys(ch for n in nodes for ch in PF.hand_edited(n)))
        if edited:
            bits.append(f"edited by hand: {' '.join(edited)}")
        locks = [f"{ch} {_ranges_text(FL.ranges(n, ch))}" for n, ch in every if FL.ranges(n, ch)]
        if locks:
            bits.append(f"locked frames (*): {', '.join(locks)}")
        text = "; ".join(bits)
        self.status.setText(text[:1].upper() + text[1:])
        self.status.setVisible(bool(text))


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
        if len(nodes) == 1 and isinstance(nodes[0], (Camera, PointGroup)):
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
