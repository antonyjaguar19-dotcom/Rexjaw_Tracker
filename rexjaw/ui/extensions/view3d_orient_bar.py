"""3D Orientation transform fields (3DE's F6 window, bottom of the 3D view).

Three rows of three fields: Pos, Rot and Scale, with a Locked toggle and a
Zoom strip beside them.

- With one 3D model selected they show and set that model's translation,
  rotation (degrees) and scale.
- Otherwise they show the scene transformation applied so far (every move,
  turn and scale of the scene, see ``orient.scene_xform``). Typing a value
  moves the whole scene so that the total matches, as one undo step. The
  scene scale is uniform, so any of the three Scale fields sets all three.
- Locked: the scene transformation cannot be changed (fields, the Translate /
  Rotate / Scale handles and the Move/Align menu entries refuse with a hint).
- Camera Size: how big the cameras are drawn in the 3D views, in percent
  (double-click to type a value). Kept with the other view settings.
- Zoom: drag left or right to dolly the 3D view in or out.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QDoubleValidator
from PySide6.QtWidgets import QGridLayout, QLabel, QLineEdit, QPushButton, QWidget

from rexjaw.core.commands import SetAttr
from rexjaw.core.geometry import orient
from rexjaw.ui.delta_slider import DeltaSlider
from rexjaw.ui.fields import Typed
from rexjaw.ui.view3d.context import CAMERA_SIZE, get_context

ROW_H = 18
BAR_H = 3 * ROW_H + 10
ENV = "Orientation"


def _euler(R) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(np.asarray(R, np.float64)).as_euler("xyz", degrees=True)


def _matrix(deg) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", np.asarray(deg, np.float64), degrees=True).as_matrix()


class ZoomStrip(QLabel):
    """3DE's Zoom strip: drag sideways to move the 3D view's camera in or out."""

    def __init__(self, bar: "OrientBar"):
        super().__init__("ΔZoom", bar)
        self.bar = bar
        self.setObjectName("orientZoom")
        self.setAlignment(Qt.AlignCenter)
        self.setCursor(Qt.SizeHorCursor)
        self.setToolTip("Drag left or right to zoom the 3D view out or in")
        self._x = None

    def mousePressEvent(self, e):  # noqa: N802
        self._x = e.position().x()

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._x is None:
            return
        dx = e.position().x() - self._x
        self._x = e.position().x()
        self.bar.zoom(dx / 20.0)

    def mouseReleaseEvent(self, e):  # noqa: N802
        self._x = None


class OrientBar(QWidget):
    def __init__(self, window):
        super().__init__(window.view_area if getattr(window, "view_area", None) is not None else window.viewport)
        self.w = window
        self.ctx = get_context(window)
        self.setObjectName("orientBar")
        g = QGridLayout(self)
        g.setContentsMargins(4, 4, 4, 4)
        g.setHorizontalSpacing(4)
        g.setVerticalSpacing(1)
        self.fields: dict[tuple[str, int], QLineEdit] = {}
        self._typed: dict[tuple[str, int], Typed] = {}
        for r, key in enumerate(("pos", "rot", "scale")):
            for c in range(3):
                f = QLineEdit(self)
                f.setObjectName("orientField")
                f.setFixedHeight(ROW_H)
                f.setFixedWidth(84)
                f.setValidator(QDoubleValidator(-1e9, 1e9, 6, f))
                f.editingFinished.connect(lambda k=key, i=c: self.typed(k, i))
                g.addWidget(f, r, c)
                self.fields[(key, c)] = f
                self._typed[(key, c)] = Typed(f)
            g.addWidget(QLabel({"pos": "Pos", "rot": "Rot", "scale": "Scale"}[key], self), r, 3)
        self.locked = QPushButton("Locked", self)
        self.locked.setObjectName("edgeButton")
        self.locked.setCheckable(True)
        self.locked.setFocusPolicy(Qt.NoFocus)
        self.locked.setToolTip("Lock the scene transformation: it cannot be moved, turned or scaled")
        self.locked.toggled.connect(self._lock)
        g.addWidget(self.locked, 2, 4)
        self.zoom_strip = ZoomStrip(self)
        self.zoom_strip.setFixedHeight(ROW_H)
        self.zoom_strip.setMinimumWidth(220)
        self.zoom_strip.setStyleSheet("QLabel#orientZoom { border: 1px solid #5a5a5a; background: #2e2e2e;"
                                      " font-style: italic; }")
        g.addWidget(self.zoom_strip, 2, 5)
        self.camera_size = DeltaSlider(CAMERA_SIZE[0] * 100, CAMERA_SIZE[1] * 100, 0, " %", label="Camera Size")
        self.camera_size.setFixedHeight(ROW_H)
        self.camera_size.setFocusPolicy(Qt.NoFocus)        # the arrow keys keep stepping frames
        self.camera_size.setToolTip("How big the cameras are drawn in the 3D views (double-click to type a value)")
        self.camera_size.moved.connect(self._camera_size_live)
        self.camera_size.committed.connect(lambda v: self.ctx.set(camera_size=v / 100.0))
        g.addWidget(self.camera_size, 1, 5)
        g.setColumnStretch(6, 1)
        self.parentWidget().installEventFilter(self)
        window.session.subscribe(self.refresh)
        if getattr(window, "playback", None) is not None:
            window.playback.frame_changed.connect(lambda _f: self.refresh())
        if hasattr(window, "environment_changed"):
            window.environment_changed.connect(lambda _n: self.sync_visible())
        self.ctx.changed.connect(self.refresh)
        self.sync_visible()

    # ------------------------------------------------------------- layout

    def eventFilter(self, obj: QObject, e: QEvent) -> bool:  # noqa: N802
        if obj is self.parentWidget() and e.type() in (QEvent.Resize, QEvent.Show, QEvent.LayoutRequest):
            self.place()
        return False

    def place(self) -> None:
        """Along the bottom of the 3D view the button columns stand on."""
        area = self.parentWidget()
        edges = getattr(self.w, "edges", None)
        t = getattr(edges, "target", None)
        try:
            ok = t is not None and t.isVisible() and t is not area
        except RuntimeError:
            ok = False
        if ok:
            top_left = t.mapTo(area, t.rect().topLeft())
            x, w, bottom = top_left.x(), t.width(), top_left.y() + t.height()
        else:
            x, w, bottom = 0, area.width(), area.height()
        self.setGeometry(x, bottom - BAR_H, w, BAR_H)
        self.raise_()

    def sync_visible(self, *_a) -> None:
        on = getattr(self.w, "environment", "") == ENV
        self.setVisible(on)
        self.w.edge_lift = BAR_H - 28 if on else 0     # the view's button columns stand on it
        if on:
            self.place()
            self.refresh()
        cols = getattr(self.w, "edges", None)
        if cols is not None:
            cols.place()

    # -------------------------------------------------------------- values

    def model(self):
        ms = self.ctx.selected_meshes()
        return ms[0] if len(ms) == 1 else None

    def values(self) -> dict[str, np.ndarray]:
        m = self.model()
        if m is not None:
            return {"pos": np.asarray(m.translate, float), "rot": np.asarray(m.rotate, float),
                    "scale": np.asarray(m.scale, float)}
        try:
            s, R, t = orient.decompose(orient.scene_xform(self.ctx.project))
        except ValueError:
            s, R, t = 1.0, np.eye(3), np.zeros(3)
        return {"pos": t, "rot": _euler(R), "scale": np.full(3, s)}

    def refresh(self, *_a) -> None:
        if self.isHidden():
            return
        self.camera_size.setValue(self.ctx.settings.camera_size * 100)
        v, m = self.values(), self.model()
        for (k, i), typed in self._typed.items():
            typed.show_text(f"{float(v[k][i]):.4f}", m.id if m is not None else "")
        is_lock = bool((self.ctx.project.extra or {}).get("scene_locked"))
        if self.locked.isChecked() != is_lock:
            self.locked.blockSignals(True)
            self.locked.setChecked(is_lock)
            self.locked.blockSignals(False)

    def _camera_size_live(self, percent: float) -> None:
        """While dragging: redraw only, the setting is saved on release."""
        self.ctx.settings.camera_size = percent / 100.0
        self.ctx.changed.emit()

    def is_locked(self) -> bool:
        return bool((self.ctx.project.extra or {}).get("scene_locked"))

    def _lock(self, on: bool) -> None:
        import copy

        from rexjaw.core.commands import SetData

        p = self.ctx.project
        ex = copy.deepcopy(p.extra or {})
        ex["scene_locked"] = bool(on)
        self.w.session.batch("Lock scene transformation" if on else "Unlock scene transformation",
                             [SetData(p.id, "extra", ex)])

    def typed(self, key: str, i: int) -> None:
        typed = self._typed[(key, i)]
        if not typed.changed():           # it only lost the focus
            return
        typed.settle()
        try:
            val = float(typed.now())
        except ValueError:
            self.refresh()
            return
        self.set_value(key, i, val)

    def set_value(self, key: str, i: int, val: float) -> bool:
        v = self.values()
        if abs(float(v[key][i]) - val) < 1e-9:
            return False
        m = self.model()
        if m is not None:
            vec = [float(x) for x in v[key]]
            vec[i] = val
            attr = {"pos": "translate", "rot": "rotate", "scale": "scale"}[key]
            self.w.session.batch(f"3D model {attr}", [SetAttr(m.id, attr, tuple(vec))])
            return True
        if self.is_locked():
            self.w.statusBar().showMessage("The scene transformation is locked (Locked button).", 6000)
            self.refresh()
            return False
        if key == "scale":
            if val <= 0:
                self.refresh()
                return False
            v["scale"] = np.full(3, val)
        else:
            v[key] = np.asarray(v[key], float).copy()
            v[key][i] = val
        want = orient.similarity(float(v["scale"][0]), _matrix(v["rot"]), v["pos"])
        S = want @ np.linalg.inv(orient.scene_xform(self.ctx.project))
        orient.apply_scene_transform(self.w.session, S, "Scene transformation")
        return True

    def zoom(self, steps: float) -> None:
        reg = getattr(self.ctx, "views", None)
        views = [v for v in (reg.targets() if reg is not None else []) if getattr(v, "vc", None) is not None]
        for v in views:
            v.vc.dolly(steps)
            v.update()


def install(window):
    window.edge_lift = 0
    bar = OrientBar(window)
    window.orient_bar = bar
    return bar
