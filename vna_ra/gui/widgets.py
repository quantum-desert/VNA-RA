"""Small reusable widgets."""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QSizePolicy,
                               QVBoxLayout, QWidget)

from . import theme


class Card(QFrame):
    """Rounded panel with an optional uppercase title."""

    def __init__(self, title: str = "", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(14, 12, 14, 14)
        self.body.setSpacing(8)
        if title:
            label = QLabel(title.upper())
            label.setObjectName("cardTitle")
            self.body.addWidget(label)


class Lamp(QWidget):
    """Status indicator: a coloured dot followed by a label."""

    def __init__(self, text: str, on_color: str = theme.GREEN, off_color: str = "#4b5263",
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._on = False
        self._on_color = QColor(on_color)
        self._off_color = QColor(off_color)
        self._dot = _Dot(self)
        self._label = QLabel(text)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(self._dot)
        lay.addWidget(self._label)
        lay.addStretch(1)

    def is_on(self) -> bool:
        return self._on

    def set_on(self, on: bool) -> None:
        self._on = bool(on)
        self._dot.update()

    def color(self) -> QColor:
        return self._on_color if self._on else self._off_color

    def set_colors(self, on_color: str, off_color: str | None = None) -> None:
        self._on_color = QColor(on_color)
        if off_color:
            self._off_color = QColor(off_color)
        self._dot.update()


class _Dot(QWidget):
    def __init__(self, lamp: Lamp):
        super().__init__(lamp)
        self._lamp = lamp
        self.setFixedSize(QSize(14, 14))

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt naming)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = self._lamp.color()
        if self._lamp.is_on():
            glow = QColor(c)
            glow.setAlpha(70)
            p.setPen(Qt.NoPen)
            p.setBrush(glow)
            p.drawEllipse(QRectF(0, 0, 14, 14))
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawEllipse(QRectF(3, 3, 8, 8))


class Metric(QWidget):
    """A big value with a small caption underneath."""

    def __init__(self, caption: str, value: str = "—", parent: QWidget | None = None):
        super().__init__(parent)
        self.value = QLabel(value)
        self.value.setObjectName("metricValue")
        self.value.setTextInteractionFlags(Qt.TextSelectableByMouse)
        cap = QLabel(caption)
        cap.setObjectName("metricLabel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.value)
        lay.addWidget(cap)

    def set_text(self, text: str) -> None:
        self.value.setText(text or "—")

    def text(self) -> str:
        return self.value.text()


def number_box(value: float, minimum: float, maximum: float, decimals: int = 3,
               suffix: str = "", step: float = 1.0) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setValue(value)
    box.setKeyboardTracking(False)
    box.setButtonSymbols(QDoubleSpinBox.NoButtons)
    box.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    if suffix:
        box.setSuffix(f" {suffix}")
    return box
