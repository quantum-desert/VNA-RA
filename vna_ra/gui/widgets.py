"""Small reusable widgets."""

from __future__ import annotations

import math
import re

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QValidator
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

    def set_text(self, text: str) -> None:
        self._label.setText(text)

    def text(self) -> str:
        return self._label.text()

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


# --------------------------------------------------------------------------- number entry
#: Frequency units, largest first: (name, Hz per unit).
FREQ_UNITS: tuple[tuple[str, float], ...] = (("GHz", 1e9), ("MHz", 1e6), ("kHz", 1e3), ("Hz", 1.0))
_UNIT_SCALE = {name.lower(): scale for name, scale in FREQ_UNITS}
_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
#: A complete entry: number, optional unit ("k", "kHz", "MHz", "G", "Hz" ..., any case).
_FREQ_TEXT = re.compile(rf"^\s*({_NUMBER})\s*([kmg](?:hz)?|hz)?\s*$", re.IGNORECASE)
#: Something that can still become a complete entry while the user types.
_FREQ_PARTIAL = re.compile(r"^\s*[-+]?[\d.]*(?:[eE][-+]?\d*)?\s*[kmgh]?[hz]{0,2}\s*$",
                           re.IGNORECASE)
_COUNT_TEXT = re.compile(rf"^\s*({_NUMBER})\s*$")
_COUNT_PARTIAL = re.compile(r"^\s*[-+]?[\d.]*(?:[eE][-+]?\d*)?\s*$")


def frequency_unit(hz: float, default: str = "MHz") -> tuple[str, float]:
    """The unit that shows ``hz`` as a number from 1 to below 1000 (Hz and GHz at the ends)."""
    if hz == 0 or not math.isfinite(hz):
        return default, _UNIT_SCALE[default.lower()]
    for name, scale in FREQ_UNITS:
        if abs(hz) >= scale * (1 - 1e-12):
            return name, scale
    return "Hz", 1.0


def format_frequency(hz: float, digits: int = 10, default_unit: str = "MHz") -> str:
    """``60.5 MHz``, ``500 kHz``, ``1.25 GHz``: the number kept between 1 and 1000."""
    unit, scale = frequency_unit(hz, default_unit)
    number = round(hz / scale, 9)  # drop float noise such as 499.99999999997
    return f"{number:.{digits}g} {unit}"


def parse_frequency(text: str, default_unit: str = "MHz") -> float:
    """Hz from ``"60.5"`` (in ``default_unit``), ``"500 kHz"``, ``"1.2e9 Hz"``, ``"7M"`` ..."""
    m = _FREQ_TEXT.match(text)
    if not m:
        raise ValueError(f"not a frequency: {text!r}")
    unit = (m.group(2) or default_unit).lower()
    if not unit.endswith("hz"):
        unit += "hz"
    return float(m.group(1)) * _UNIT_SCALE[unit]


class FrequencyBox(QDoubleSpinBox):
    """Frequency entry whose unit follows the value.

    ``value()`` / ``setValue()`` work in ``base_unit`` (e.g. MHz), so it drops in
    for a plain spin box. What is shown always uses the unit that keeps the number
    between 1 and 1000: type ``0.5`` while it shows MHz and it becomes ``500 kHz``;
    type ``1500`` and it becomes ``1.5 GHz``. A number typed without a unit is read
    in the unit currently shown; a unit can also be typed (``250 kHz``, ``2G``,
    ``1.2e9 Hz``). Scientific notation works everywhere.
    """

    def __init__(self, value: float, minimum: float, maximum: float, base_unit: str = "MHz",
                 parent: QWidget | None = None):
        super().__init__(parent)
        self._base_unit = base_unit
        self._base = _UNIT_SCALE[base_unit.lower()]
        # Resolution: 1 mHz, whatever the base unit.
        self.setDecimals(max(0, round(math.log10(self._base / 1e-3))))
        self.setRange(minimum, maximum)
        self.setValue(value)
        self.setKeyboardTracking(False)
        self.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    @property
    def base_unit(self) -> str:
        return self._base_unit

    def value_hz(self) -> float:
        return self.value() * self._base

    def set_value_hz(self, hz: float) -> None:
        self.setValue(hz / self._base)

    def shown_unit(self) -> str:
        """The unit used for the current value (and for a number typed without one)."""
        return frequency_unit(self.value_hz(), self._base_unit)[0]

    # -- QDoubleSpinBox hooks -------------------------------------------------
    def textFromValue(self, value: float) -> str:  # noqa: N802 (Qt naming)
        return format_frequency(value * self._base, default_unit=self._base_unit)

    def valueFromText(self, text: str) -> float:  # noqa: N802
        try:
            # value() is still the old value here, so a bare number uses the unit on screen.
            return parse_frequency(text, self.shown_unit()) / self._base
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):  # noqa: D102
        if _FREQ_TEXT.match(text):
            hz = parse_frequency(text, self.shown_unit())
            inside = self.minimum() * self._base <= hz <= self.maximum() * self._base * (1 + 1e-12)
            return (QValidator.Acceptable if inside else QValidator.Intermediate), text, pos
        if _FREQ_PARTIAL.match(text):
            return QValidator.Intermediate, text, pos
        return QValidator.Invalid, text, pos

    def fixup(self, text: str) -> str:
        """Clamp an out-of-range entry instead of throwing it away."""
        if _FREQ_TEXT.match(text):
            hz = parse_frequency(text, self.shown_unit())
            clamped = min(max(hz / self._base, self.minimum()), self.maximum())
            return self.textFromValue(clamped)
        return text


class CountBox(QDoubleSpinBox):
    """Whole-number entry that also takes scientific notation (``1e5``, ``2.5E4``)."""

    def __init__(self, value: float, minimum: float, maximum: float, step: float = 1.0,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setDecimals(0)
        self.setRange(minimum, maximum)
        self.setSingleStep(step)
        self.setValue(value)
        self.setKeyboardTracking(False)
        self.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def textFromValue(self, value: float) -> str:  # noqa: N802
        return f"{round(value):d}"

    def valueFromText(self, text: str) -> float:  # noqa: N802
        try:
            return float(round(float(text.strip())))
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):  # noqa: D102
        if _COUNT_TEXT.match(text):
            v = round(float(text))
            ok = self.minimum() <= v <= self.maximum()
            return (QValidator.Acceptable if ok else QValidator.Intermediate), text, pos
        if _COUNT_PARTIAL.match(text):
            return QValidator.Intermediate, text, pos
        return QValidator.Invalid, text, pos

    def fixup(self, text: str) -> str:
        if _COUNT_TEXT.match(text):
            v = min(max(round(float(text)), self.minimum()), self.maximum())
            return self.textFromValue(v)
        return text
