"""Attribute editor: every value of the selected nodes, built from their AttrSpecs."""
from __future__ import annotations

import logging
from typing import Any, Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from rexjaw.api import Session
from rexjaw.core.scene import AttrSpec, Node

log = logging.getLogger("rexjaw.ui")

_BIG = 1e9


class _Field:
    """One attribute row: a widget plus how to read and write its value."""

    def __init__(self, widget: QWidget, setter: Callable[[Any], None], signals: list[QWidget]):
        self.widget = widget
        self.setter = setter
        self.signals = signals

    def show(self, value: Any) -> None:
        for w in self.signals:
            w.blockSignals(True)
        try:
            self.setter(value)
        finally:
            for w in self.signals:
                w.blockSignals(False)


class AttributeEditor(QWidget):
    def __init__(self, session: Session, parent=None):
        super().__init__(parent)
        self.session = session
        # kind -> function(node) returning [(label, value)] for combo-box kinds
        # such as "colorspace" and "layer"; set by the main window.
        self.choice_providers: dict[str, Callable[[Node], list[tuple[str, str]]]] = {}
        self.ids: list[str] = []
        self.fields: dict[str, _Field] = {}
        self.title = QLabel("Nothing selected")
        self.title.setStyleSheet("font-weight: 600; padding: 4px;")
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(4, 4, 4, 4)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(self.body)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.title)
        lay.addWidget(scroll)
        session.subscribe(self.refresh)

    # ----------------------------------------------------------------- binding

    def set_selection(self, node_ids: list[str]) -> None:
        self.ids = list(node_ids)
        self._build()

    def _nodes(self) -> list[Node]:
        nodes = [self.session.project.try_find(i) for i in self.ids]
        nodes = [n for n in nodes if n is not None]
        if nodes and len({n.KIND for n in nodes}) > 1:
            first = nodes[0].KIND
            nodes = [n for n in nodes if n.KIND == first]
        return nodes

    def _build(self) -> None:
        while self.body_layout.count():
            w = self.body_layout.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.fields.clear()
        nodes = self._nodes()
        if not nodes:
            self.title.setText("Nothing selected")
            return
        n0 = nodes[0]
        self.title.setText(
            n0.name if len(nodes) == 1 else f"{len(nodes)} {n0.KIND}s selected (edits apply to all)"
        )
        boxes: dict[str, QFormLayout] = {}
        for spec in n0.ATTRS:
            # With several nodes selected, per-node read-only results (solved
            # position, error) have no single value; showing the first node's
            # (or zeros) misleads (QA m7), so leave them out.
            if spec.hidden or (len(nodes) > 1 and (spec.name == "name" or spec.readonly)):
                continue
            form = boxes.get(spec.group)
            if form is None:
                box = QGroupBox(spec.group)
                form = QFormLayout(box)
                form.setLabelAlignment(Qt.AlignRight)
                boxes[spec.group] = form
                self.body_layout.addWidget(box)
            fld = self._make_field(spec)
            label = spec.label + (f" ({spec.unit})" if spec.unit else "")
            form.addRow(label, fld.widget)
            self.fields[spec.name] = fld
        self.body_layout.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        nodes = self._nodes()
        if not nodes:
            if self.fields:
                self._build()
            return
        n0 = nodes[0]
        if len(nodes) == 1:
            self.title.setText(n0.name)
        for name, fld in self.fields.items():
            fld.show(getattr(n0, name))

    # ------------------------------------------------------------------ commit

    def _commit(self, attr: str, value: Any) -> None:
        nodes = self._nodes()
        edits = [(n.id, attr, value) for n in nodes if getattr(n, attr) != value]
        if not edits:
            return
        try:
            self.session.set_attrs(edits, label=f"Set {attr}")
        except (ValueError, KeyError) as exc:
            log.warning("%s", exc)
            self.refresh()

    # ----------------------------------------------------------------- widgets

    def _make_field(self, spec: AttrSpec) -> _Field:
        k = spec.kind
        if k == "float":
            w = self._spin(spec)
            w.editingFinished.connect(lambda: self._commit(spec.name, w.value()))
            return _Field(w, w.setValue, [w])
        if k == "int":
            w = QSpinBox()
            w.setRange(int(spec.minimum if spec.minimum is not None else -2**31 + 1),
                       int(spec.maximum if spec.maximum is not None else 2**31 - 1))
            w.setKeyboardTracking(False)
            w.setReadOnly(spec.readonly)
            w.editingFinished.connect(lambda: self._commit(spec.name, w.value()))
            return _Field(w, w.setValue, [w])
        if k == "bool":
            w = QCheckBox()
            w.setEnabled(not spec.readonly)
            w.toggled.connect(lambda v: self._commit(spec.name, bool(v)))
            return _Field(w, w.setChecked, [w])
        if k == "enum":
            w = QComboBox()
            w.addItems(list(spec.choices))
            w.setEnabled(not spec.readonly)
            w.currentTextChanged.connect(lambda t: self._commit(spec.name, t))
            return _Field(w, w.setCurrentText, [w])
        if k == "ref":
            return self._ref_field(spec)
        if k in self.choice_providers:
            return self._choice_field(spec, self.choice_providers[k])
        if k in ("vec2", "vec3"):
            return self._vec_field(spec, 2 if k == "vec2" else 3)
        if k == "color":
            w = QPushButton()
            w.setFixedWidth(80)

            def show(c: str) -> None:
                w.setText(c)
                w.setStyleSheet(f"background: {c}; color: #111;")

            def pick() -> None:
                c = QColorDialog.getColor(QColor(w.text()), self, "Point colour")
                if c.isValid():
                    self._commit(spec.name, c.name())

            w.clicked.connect(pick)
            return _Field(w, show, [w])
        # str
        w = QLineEdit()
        w.setReadOnly(spec.readonly)
        w.editingFinished.connect(lambda: self._commit(spec.name, w.text()))
        return _Field(w, lambda v: w.setText(str(v)), [w])

    def _spin(self, spec: AttrSpec) -> QDoubleSpinBox:
        w = QDoubleSpinBox()
        w.setMinimumWidth(60)
        w.setButtonSymbols(QDoubleSpinBox.NoButtons)
        w.setDecimals(spec.decimals)
        w.setRange(spec.minimum if spec.minimum is not None else -_BIG,
                   spec.maximum if spec.maximum is not None else _BIG)
        w.setKeyboardTracking(False)
        w.setReadOnly(spec.readonly)
        return w

    def _vec_field(self, spec: AttrSpec, n: int) -> _Field:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        spins = [self._spin(spec) for _ in range(n)]
        for s in spins:
            row.addWidget(s)
            s.editingFinished.connect(lambda: self._commit(spec.name, tuple(x.value() for x in spins)))

        def show(v) -> None:
            for s, x in zip(spins, v):
                s.setValue(float(x))

        return _Field(holder, show, list(spins))

    def _choice_field(self, spec: AttrSpec, provider: Callable[[Node], list[tuple[str, str]]]) -> _Field:
        w = QComboBox()

        def show(value: str) -> None:
            nodes = self._nodes()
            w.clear()
            choices = provider(nodes[0]) if nodes else []
            for label, val in choices:
                w.addItem(label, val)
            i = w.findData(value)
            if i < 0 and value:
                w.addItem(f"{value} (not available)", value)
                i = w.count() - 1
            w.setCurrentIndex(max(0, i))

        w.activated.connect(lambda _i: self._commit(spec.name, w.currentData() or ""))
        return _Field(w, show, [w])

    def _ref_field(self, spec: AttrSpec) -> _Field:
        w = QComboBox()

        def fill() -> None:
            w.clear()
            w.addItem("(none)", "")
            own = set(self.ids)
            for node in self.session.project.iter_nodes():
                if node.KIND == spec.ref_kind and node.id not in own:
                    w.addItem(node.name, node.id)

        def show(node_id: str) -> None:
            fill()
            i = w.findData(node_id)
            w.setCurrentIndex(i if i >= 0 else 0)

        w.activated.connect(lambda _i: self._commit(spec.name, w.currentData() or ""))
        return _Field(w, show, [w])
