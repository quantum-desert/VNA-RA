"""Accordion: stacked collapsible sections, exactly one expanded at a time."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

EXPANDED_ARROW = "▾"
COLLAPSED_ARROW = "▸"


class _Header(QWidget):
    """Clickable header row: arrow, title and (when collapsed) a one-line summary."""

    clicked = Signal()

    def __init__(self, title: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("sectionHeader")
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.arrow = QLabel(EXPANDED_ARROW, objectName="sectionArrow")
        self.title = QLabel(title.upper(), objectName="cardTitle")
        self.summary = QLabel("", objectName="metricLabel")
        self.summary.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.summary.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(self.arrow)
        lay.addWidget(self.title)
        lay.addSpacing(12)
        lay.addWidget(self.summary, 1)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt naming)
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
            event.accept()
        else:
            super().mousePressEvent(event)


class Section(QFrame):
    """A card with a clickable header and a body that can be hidden."""

    def __init__(self, title: str, body: QWidget, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("card")
        self.header = _Header(title)
        self.body = body
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        lay.addWidget(self.header)
        lay.addWidget(body, 1)
        self._summary = ""
        self._expanded = True

    @property
    def title(self) -> str:
        return self.header.title.text()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self.body.setVisible(expanded)
        self.header.arrow.setText(EXPANDED_ARROW if expanded else COLLAPSED_ARROW)
        self.header.summary.setText("" if expanded else self._summary)
        self.header.setToolTip("Click to collapse" if expanded else "Click to expand")
        self.setSizePolicy(QSizePolicy.Preferred,
                           QSizePolicy.Expanding if expanded else QSizePolicy.Maximum)

    def set_summary(self, text: str) -> None:
        """Text shown in the header while the section is collapsed."""
        self._summary = text
        if not self._expanded:
            self.header.summary.setText(text)

    def summary(self) -> str:
        return self._summary


class Accordion(QWidget):
    """Sections stacked vertically; exactly one is expanded.

    Clicking a collapsed header expands it (collapsing the others). Clicking the
    expanded header collapses it and expands the next section instead.
    """

    current_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.sections: list[Section] = []
        self._current = -1
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(12)

    def add_section(self, title: str, body: QWidget) -> Section:
        section = Section(title, body)
        index = len(self.sections)
        self.sections.append(section)
        self._lay.addWidget(section)
        section.header.clicked.connect(lambda i=index: self._on_header_clicked(i))
        if self._current < 0:
            self.set_current(index)
        else:
            section.set_expanded(False)
            self._lay.setStretch(index, 0)
        return section

    def current(self) -> int:
        return self._current

    def set_current(self, index: int) -> None:
        if not 0 <= index < len(self.sections):
            raise IndexError(index)
        changed = index != self._current
        self._current = index
        for i, section in enumerate(self.sections):
            section.set_expanded(i == index)
            self._lay.setStretch(i, 1 if i == index else 0)
        if changed:
            self.current_changed.emit(index)

    def _on_header_clicked(self, index: int) -> None:
        if index == self._current and len(self.sections) > 1:
            self.set_current((index + 1) % len(self.sections))
        else:
            self.set_current(index)
