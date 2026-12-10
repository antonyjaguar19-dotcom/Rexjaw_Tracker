"""3DEqualizer's folding sections ("▽ Image Cache"): a flat head with an outline
triangle, a thin line under it, and a form of right-aligned labels below.
Used by the Preferences and the Attribute Editor."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFormLayout, QPushButton, QVBoxLayout, QWidget

from rexjaw.ui import icons

LABEL_WIDTH = 190


def head_icon(open_: bool):
    return icons.mark("tri_open" if open_ else "tri_closed")


class FoldSection(QWidget):
    def __init__(self, title: str, open_: bool = True, parent=None):
        super().__init__(parent)
        self.head = QPushButton(title)
        self.head.setObjectName("sectionHead")
        self.head.setCheckable(True)
        self.head.setFocusPolicy(Qt.NoFocus)
        self.body = QWidget()
        self.form = QFormLayout(self.body)
        self.form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.form.setContentsMargins(4, 2, 6, 6)
        self.form.setVerticalSpacing(4)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.head)
        lay.addWidget(self.body)
        self.head.toggled.connect(self._fold)
        self.head.setChecked(open_)
        self._fold(open_)

    def _fold(self, on: bool) -> None:
        self.head.setIcon(head_icon(on))
        self.body.setVisible(on)

    def row(self, label: str, field) -> None:
        """A row: the label right-aligned in a fixed column, as in 3DE."""
        from PySide6.QtWidgets import QLabel

        if not label:
            self.form.addRow(field)
            return
        lab = QLabel(label)
        lab.setMinimumWidth(LABEL_WIDTH)
        lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.form.addRow(lab, field)
