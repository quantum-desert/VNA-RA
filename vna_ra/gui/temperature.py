"""Flange temperatures vs. time: background poller and plot panel."""

from __future__ import annotations

import logging
import math
import time
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QVBoxLayout, QWidget)

from .. import config
from ..bluefors import BlueforsClient
from . import theme

log = logging.getLogger(__name__)

CHANNEL_COLORS = {1: theme.RED, 2: theme.AMBER, 5: theme.GREEN, 6: theme.ACCENT}
MAX_POINTS = 200_000


def format_temperature(kelvin: float) -> str:
    if kelvin is None or not math.isfinite(kelvin):
        return "—"
    if kelvin < 1.0:
        return f"{kelvin * 1e3:.2f} mK"
    if kelvin < 100:
        return f"{kelvin:.3f} K"
    return f"{kelvin:.1f} K"


class TemperatureMonitor(QObject):
    """Polls :meth:`BlueforsClient.read_temperatures` on its own thread."""

    reading = Signal(float, object)  # unix time, {channel: K}

    def __init__(self, client_factory: Callable[[], BlueforsClient], interval_s: float):
        super().__init__()
        self.client_factory = client_factory
        self.interval_s = interval_s
        self.client: BlueforsClient | None = None
        self._timer: QTimer | None = None

    @Slot()
    def start(self) -> None:
        if self._timer is None:
            self._timer = QTimer(self)
            self._timer.timeout.connect(self.poll)
        self._timer.start(int(self.interval_s * 1000))
        self.poll()

    @Slot()
    def stop(self) -> None:
        if self._timer is not None:
            self._timer.stop()

    @Slot(float)
    def set_interval(self, seconds: float) -> None:
        self.interval_s = seconds
        if self._timer is not None and self._timer.isActive():
            self._timer.start(int(seconds * 1000))

    @Slot()
    def reset_client(self) -> None:
        self.client = None

    @Slot()
    def poll(self) -> None:
        try:
            if self.client is None:
                self.client = self.client_factory()
            temps = self.client.read_temperatures()
        except Exception as exc:
            log.warning("Temperature poll failed: %s", exc)
            return
        self.reading.emit(time.time(), temps)


class TemperaturePanel(QWidget):
    """Temperature of each flange vs. time, all on one plot.

    Channels can be shown/hidden, the Y axis switched between log and linear,
    and its range set anywhere from 1 mK to 310 K (or left on auto).

    A panel made with ``source=<another panel>`` has no poller of its own: it shows
    the source's readings, and its *Live*, interval and *Clear* controls act on the
    source (so the fridge is polled once however many panels show it). Channel
    visibility and the axis settings stay per panel.
    ``compact`` puts the channel checkboxes in two columns, for a narrow plot area.
    """

    #: Emitted after new readings arrive or the history is cleared.
    updated = Signal()

    _start_requested = Signal()
    _stop_requested = Signal()
    _interval_changed = Signal(float)
    _client_reset = Signal()

    def __init__(self, client_factory: Callable[[], BlueforsClient] | None = None,
                 poll_s: float = config.TEMPERATURE_POLL_S,
                 labels: dict[int, str] = config.FLANGE_LABELS,
                 parent: QWidget | None = None, *, source: "TemperaturePanel | None" = None,
                 compact: bool = False):
        super().__init__(parent)
        if (client_factory is None) == (source is None):
            raise ValueError("Give either client_factory or source.")
        self.source = source
        if source is not None:
            labels, poll_s = source.labels, source.interval_box.value()
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(8)
        self.labels = dict(labels)
        self.times: list[float] = []
        self.values: dict[int, list[float]] = {ch: [] for ch in self.labels}
        self.latest: dict[int, float] = {}

        # --- controls -------------------------------------------------------
        top = QHBoxLayout()
        top.setSpacing(14)
        checks = QGridLayout()
        checks.setHorizontalSpacing(14)
        checks.setVerticalSpacing(4)
        per_row = 2 if compact else len(self.labels)
        self.channel_checks: dict[int, QCheckBox] = {}
        for i, (ch, label) in enumerate(self.labels.items()):
            cb = QCheckBox()
            cb.setChecked(True)
            cb.setStyleSheet(f"QCheckBox {{ color: {CHANNEL_COLORS.get(ch, theme.TEXT)}; }}")
            cb.toggled.connect(lambda on, c=ch: self.curves[c].setVisible(on))
            self.channel_checks[ch] = cb
            checks.addWidget(cb, i // per_row, i % per_row)
        top.addLayout(checks)
        top.addStretch(1)
        self.live_check = QCheckBox("Live, every")
        self.live_check.setChecked(True)
        self.live_check.toggled.connect(self._on_live_toggled)
        self.interval_box = QDoubleSpinBox(decimals=1, minimum=0.5, maximum=3600, suffix=" s")
        self.interval_box.setValue(poll_s)
        self.interval_box.setKeyboardTracking(False)
        self.interval_box.valueChanged.connect(self._interval_changed.emit)
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self.clear)
        for w in (self.live_check, self.interval_box, self.clear_button):
            top.addWidget(w, 0, Qt.AlignTop)
        self.body.addLayout(top)

        axis_row = QHBoxLayout()
        axis_row.setSpacing(10)
        self.log_check = QCheckBox("Log scale")
        self.log_check.setChecked(True)
        self.log_check.toggled.connect(self._apply_axis)
        self.auto_check = QCheckBox("Auto range")
        self.auto_check.toggled.connect(self._apply_axis)
        self.ymin_box = self._kelvin_box(config.TEMPERATURE_MIN_K)
        self.ymax_box = self._kelvin_box(config.TEMPERATURE_MAX_K)
        self.ymin_box.valueChanged.connect(self._apply_axis)
        self.ymax_box.valueChanged.connect(self._apply_axis)
        axis_row.addWidget(self.log_check)
        axis_row.addWidget(self.auto_check)
        axis_row.addSpacing(8)
        axis_row.addWidget(QLabel("Y from", objectName="metricLabel"))
        axis_row.addWidget(self.ymin_box)
        axis_row.addWidget(QLabel("to", objectName="metricLabel"))
        axis_row.addWidget(self.ymax_box)
        axis_row.addStretch(1)
        self.body.addLayout(axis_row)

        # --- plot -----------------------------------------------------------
        self.plot = pg.PlotWidget(axisItems={"bottom": pg.DateAxisItem(orientation="bottom")})
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.setLabel("left", "T (K)")
        self.plot.setLabel("bottom", "Time")
        self.plot.getPlotItem().getAxis("left").enableAutoSIPrefix(False)
        self.curves: dict[int, pg.PlotDataItem] = {}
        for ch, label in self.labels.items():
            self.curves[ch] = self.plot.plot(
                [], [], name=label, connect="finite",
                pen=pg.mkPen(CHANNEL_COLORS.get(ch, theme.TEXT), width=2))
        self.body.addWidget(self.plot, 1)
        self._update_check_labels()
        self._apply_axis()

        if source is not None:
            self._follow(source)
            return

        # --- poller thread --------------------------------------------------
        self._thread: QThread | None = QThread(self)
        self.monitor = TemperatureMonitor(client_factory, poll_s)
        self.monitor.moveToThread(self._thread)
        self.monitor.reading.connect(self.add_reading)
        self._start_requested.connect(self.monitor.start)
        self._stop_requested.connect(self.monitor.stop)
        self._interval_changed.connect(self.monitor.set_interval)
        self._client_reset.connect(self.monitor.reset_client)
        self._thread.start()

    @staticmethod
    def _kelvin_box(value: float) -> QDoubleSpinBox:
        box = QDoubleSpinBox(decimals=4, suffix=" K")
        box.setRange(config.TEMPERATURE_MIN_K, config.TEMPERATURE_MAX_K)
        box.setStepType(QDoubleSpinBox.AdaptiveDecimalStepType)
        box.setKeyboardTracking(False)
        box.setValue(value)
        box.setMinimumWidth(96)
        return box

    def _follow(self, source: "TemperaturePanel") -> None:
        self._thread = None
        self.monitor = None
        self.live_check.setChecked(source.live_check.isChecked())
        self.live_check.toggled.disconnect(self._on_live_toggled)
        self.live_check.toggled.connect(source.live_check.setChecked)
        source.live_check.toggled.connect(self.live_check.setChecked)
        self.interval_box.valueChanged.disconnect(self._interval_changed.emit)
        self.interval_box.valueChanged.connect(source.interval_box.setValue)
        source.interval_box.valueChanged.connect(self.interval_box.setValue)
        self.clear_button.clicked.disconnect(self.clear)
        self.clear_button.clicked.connect(source.clear)
        source.updated.connect(self._sync_from_source)
        self._sync_from_source()

    def _sync_from_source(self) -> None:
        src = self.source
        assert src is not None
        self.times = list(src.times)
        self.values = {ch: list(v) for ch, v in src.values.items()}
        self.latest = dict(src.latest)
        self._redraw()
        self._update_check_labels()
        self.updated.emit()

    # ------------------------------------------------------------------ polling
    def start_monitoring(self) -> None:
        if self.source is not None:
            self.source.start_monitoring()
        elif self.live_check.isChecked():
            self._start_requested.emit()

    def source_changed(self) -> None:
        """The Bluefors URL or simulation setting changed: rebuild the client."""
        if self.source is not None:
            self.source.source_changed()
        else:
            self._client_reset.emit()

    def _on_live_toggled(self, on: bool) -> None:
        (self._start_requested if on else self._stop_requested).emit()

    def shutdown(self, timeout_ms: int = 10_000) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._stop_requested.emit()
            self._thread.quit()
            self._thread.wait(timeout_ms)

    # ------------------------------------------------------------------ data
    @Slot(float, object)
    def add_reading(self, timestamp: float, temps: dict[int, float]) -> None:
        self.times.append(timestamp)
        for ch in self.values:
            t = temps.get(ch, math.nan)
            self.values[ch].append(t if t is not None else math.nan)
        if len(self.times) > MAX_POINTS:
            del self.times[: len(self.times) - MAX_POINTS]
            for v in self.values.values():
                del v[: len(v) - MAX_POINTS]
        self.latest = {ch: v[-1] for ch, v in self.values.items()}
        self._redraw()
        self._update_check_labels()
        self.updated.emit()

    def clear(self) -> None:
        self.times.clear()
        for v in self.values.values():
            v.clear()
        self.latest = {}
        self._redraw()
        self._update_check_labels()
        self.updated.emit()

    def summary(self) -> str:
        """One-line latest readings, e.g. ``50K flange 44.3 K · MXC 11.83 mK``."""
        if not self.latest:
            return "No readings yet"
        return "  ·  ".join(f"{self.labels[ch]} {format_temperature(self.latest.get(ch, math.nan))}"
                            for ch in self.labels)

    def _redraw(self) -> None:
        x = np.asarray(self.times, dtype=float)
        for ch, curve in self.curves.items():
            y = np.asarray(self.values[ch], dtype=float)
            y[~(y > 0)] = np.nan  # log scale needs positive values; NaN breaks the line
            curve.setData(x, y, connect="finite")

    def _update_check_labels(self) -> None:
        for ch, cb in self.channel_checks.items():
            cb.setText(f"{self.labels[ch]}  {format_temperature(self.latest.get(ch, math.nan))}")

    # ------------------------------------------------------------------ axis
    def y_range(self) -> tuple[float, float]:
        lo, hi = self.ymin_box.value(), self.ymax_box.value()
        return (lo, hi) if lo < hi else (hi, lo)

    def _apply_axis(self) -> None:
        log_y = self.log_check.isChecked()
        auto = self.auto_check.isChecked()
        self.plot.setLogMode(x=False, y=log_y)
        self.ymin_box.setEnabled(not auto)
        self.ymax_box.setEnabled(not auto)
        vb = self.plot.getPlotItem().getViewBox()
        if auto:
            vb.enableAutoRange(axis=pg.ViewBox.YAxis)
            return
        lo, hi = self.y_range()
        if lo == hi:
            return
        if log_y:
            vb.setYRange(math.log10(lo), math.log10(hi), padding=0)
        else:
            vb.setYRange(lo, hi, padding=0)
