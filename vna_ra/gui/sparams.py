"""S-parameter selection grid and the matching plot panels."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ..data import MAX_PORTS, normalize_s_param, s_param_ports
from . import theme

#: Curve colour per panel position.
PANEL_COLORS = (theme.ACCENT, "#22d3ee", theme.PURPLE, theme.AMBER)


class SParamSelector(QWidget):
    """4x4 grid of toggle buttons (row i = receive port, column j = drive port).

    At most ``max_selected`` parameters can be on; the remaining buttons are
    disabled once the limit is reached. Selection order is kept: it is the
    panel order.
    """

    selection_changed = Signal(list)

    def __init__(self, max_selected: int = 4, initial: Iterable[str] = ("S21",),
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.max_selected = max_selected
        self._order: list[str] = []
        self._ports: int | None = None
        self.buttons: dict[str, QPushButton] = {}

        grid = QGridLayout()
        grid.setSpacing(4)
        corner = QLabel("i \\ j", objectName="metricLabel")
        corner.setAlignment(Qt.AlignCenter)
        grid.addWidget(corner, 0, 0)
        for k in range(1, MAX_PORTS + 1):
            for row, col in ((0, k), (k, 0)):
                lab = QLabel(str(k), objectName="metricLabel")
                lab.setAlignment(Qt.AlignCenter)
                grid.addWidget(lab, row, col)
        for i in range(1, MAX_PORTS + 1):
            for j in range(1, MAX_PORTS + 1):
                name = f"S{i}{j}"
                btn = QPushButton(name, objectName="sparam", checkable=True)
                btn.setToolTip(f"{name}: response at port {i}, stimulus at port {j}")
                btn.toggled.connect(lambda checked, n=name: self._on_toggled(n, checked))
                self.buttons[name] = btn
                grid.addWidget(btn, i, j)

        self.count_label = QLabel("", objectName="metricLabel")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addLayout(grid)
        lay.addWidget(self.count_label)
        self.set_selected(list(initial))

    # ------------------------------------------------------------------ API
    def selected(self) -> list[str]:
        return list(self._order)

    def set_selected(self, params: Iterable[str]) -> None:
        wanted = []
        for p in params:
            p = normalize_s_param(p)
            if p not in wanted and len(wanted) < self.max_selected and self._available(p):
                wanted.append(p)
        self._order = wanted
        for name, btn in self.buttons.items():
            btn.blockSignals(True)
            btn.setChecked(name in wanted)
            btn.blockSignals(False)
        self._refresh()
        self.selection_changed.emit(self.selected())

    def set_port_count(self, ports: int | None) -> None:
        """Disable parameters that need more ports than the analyzer has."""
        self._ports = ports
        kept = [p for p in self._order if self._available(p)]
        if kept != self._order:
            self.set_selected(kept)
        else:
            self._refresh()

    # ------------------------------------------------------------------ internals
    def _available(self, param: str) -> bool:
        return self._ports is None or max(s_param_ports(param)) <= self._ports

    def _on_toggled(self, name: str, checked: bool) -> None:
        if checked and name not in self._order:
            self._order.append(name)
        elif not checked and name in self._order:
            self._order.remove(name)
        self._refresh()
        self.selection_changed.emit(self.selected())

    def _refresh(self) -> None:
        full = len(self._order) >= self.max_selected
        for name, btn in self.buttons.items():
            btn.setEnabled(self._available(name) and (btn.isChecked() or not full))
        n = len(self._order)
        hint = " (maximum)" if full else ""
        self.count_label.setText(f"{n} of {self.max_selected} selected{hint}"
                                 if n else "Select at least one parameter")


class SParamPanels(QWidget):
    """One |Sij| (dB) plot per selected parameter: 1, 1x2, 2+1 or 2x2 layout."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.params: list[str] = []
        self.plots: dict[str, pg.PlotWidget] = {}
        self.curves: dict[str, pg.PlotDataItem] = {}
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(8)

    def set_params(self, params: Iterable[str]) -> None:
        params = list(params)[:4]
        if params == self.params:
            return
        for w in self.plots.values():
            self._grid.removeWidget(w)
            w.deleteLater()
        self.plots.clear()
        self.curves.clear()
        self.params = params
        for r in range(2):
            self._grid.setRowStretch(r, 0)
        for c in range(2):
            self._grid.setColumnStretch(c, 0)

        positions = {1: [(0, 0, 1, 1)],
                     2: [(0, 0, 1, 1), (0, 1, 1, 1)],
                     3: [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 2)],
                     4: [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 1, 1)]}.get(len(params), [])
        first: pg.PlotWidget | None = None
        for k, (p, pos) in enumerate(zip(params, positions)):
            plot = pg.PlotWidget()
            plot.setTitle(f"|{p}|", color=theme.TEXT, size="10pt")
            plot.showGrid(x=True, y=True, alpha=0.15)
            plot.setLabel("bottom", "Frequency (MHz)")
            plot.setLabel("left", "dB")
            for axis in ("bottom", "left"):
                plot.getPlotItem().getAxis(axis).enableAutoSIPrefix(False)
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            self.curves[p] = plot.plot(pen=pg.mkPen(PANEL_COLORS[k], width=1.5))
            if first is None:
                first = plot
            else:
                plot.setXLink(first)  # zoom/pan the frequency axis together
            self.plots[p] = plot
            self._grid.addWidget(plot, *pos)
        rows = 2 if len(params) >= 3 else 1
        cols = 2 if len(params) >= 2 else 1
        for r in range(rows):
            self._grid.setRowStretch(r, 1)
        for c in range(cols):
            self._grid.setColumnStretch(c, 1)

    def show_sweep(self, freq_hz: np.ndarray, s: dict[str, np.ndarray]) -> None:
        f_mhz = np.asarray(freq_hz) / 1e6
        for p, curve in self.curves.items():
            if p in s:
                with np.errstate(divide="ignore"):
                    curve.setData(f_mhz, 20 * np.log10(np.abs(s[p])))
            else:
                curve.setData([], [])
