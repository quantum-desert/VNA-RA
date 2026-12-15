"""Zurich UHF lock-in tab: segmented frequency / power sweeps and kinetics on two routes."""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QObject, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices, QFont
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox,
                               QFileDialog, QFormLayout, QGridLayout, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSplitter,
                               QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from .. import config
from ..bluefors import BlueforsClient
from ..zurich.driver import ZurichUHF
from ..zurich.engine import (DIRECTIONS, MAX_VPK, POINT_TYPES, SEGMENT_COUNT, ChannelConfig,
                             ChannelRunner, GroupResult, RunConfig, RunEvents, Route, Segment,
                             SegmentPlot, ZurichRun, result_from_sweeper_trace)
from ..zurich.simulator import SimulatedLabOne
from ..zurich.units import FREQ_UNITS, POWER_UNITS, format_short
from . import theme
from .accordion import Accordion
from .temperature import TemperaturePanel
from .trace_png import TracePngRenderer
from .widgets import Card, CountBox, Lamp, format_frequency, number_box, parse_frequency

PROFILE_FOLDER = "Profiles"  # inside the save folder: <Save folder>\Profiles\<name>.json
PROFILE_KIND = "VNA-RA Zurich UHF profile"

log = logging.getLogger(__name__)

#: ``core_factory(simulate)`` -> a ``zhinst.core`` stand-in, or ``None`` for the real one.
CoreFactory = Callable[[bool], object | None]

INSTALL_HINT = ("The Python package for LabOne is not installed. Run  vna.bat zurich-setup  "
                "once (installs zhinst-core into the app's .venv), then restart the app.")

STATUS_COLORS = {"Disabled": "#5b6273", "Awaiting": theme.MUTED, "Running": theme.ACCENT,
                 "Completed": theme.GREEN, "Incomplete": theme.AMBER, "Stopped": theme.RED,
                 "Error": theme.RED}
OPTION_COLORS = ["#4f8cff", "#ff7f0e", "#22c55e", "#ef4444", "#a855f7", "#8c564b",
                 "#e377c2", "#9ca3af", "#eab308", "#06b6d4"]


def default_core_factory(simulate: bool):
    return SimulatedLabOne() if simulate else None


def _combo(items, current=None, editable=False) -> QComboBox:
    box = QComboBox(editable=editable)
    box.addItems([str(i) for i in items])
    if current is not None:
        box.setCurrentText(str(current))
    return box


# =========================================================================== segment table
class SegmentTable(QTableWidget):
    """20 frequency / power segments. Frequencies take any unit and are shown auto-scaled."""

    COLS = ("Use", "F start", "F stop", "Points", "P start", "P stop", "P step", "P list",
            "Status")
    USE, F_START, F_STOP, POINTS, P_START, P_STOP, P_STEP, P_LIST, STATUS = range(9)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(SEGMENT_COUNT, len(self.COLS), parent)
        self.default_unit = "MHz"
        self._updating = False
        self.setHorizontalHeaderLabels(self.COLS)
        self.setVerticalHeaderLabels([str(i + 1) for i in range(SEGMENT_COUNT)])
        self.verticalHeader().setDefaultSectionSize(24)
        self.verticalHeader().setToolTip("Option number")
        hh = self.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        for col, width in ((self.USE, 40), (self.F_START, 92), (self.F_STOP, 92),
                           (self.POINTS, 62), (self.P_START, 62), (self.P_STOP, 62),
                           (self.P_STEP, 56), (self.P_LIST, 150), (self.STATUS, 86)):
            self.setColumnWidth(col, width)
        hh.setStretchLastSection(True)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        for row in range(SEGMENT_COUNT):
            use = QTableWidgetItem()
            use.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            use.setCheckState(Qt.Checked if row == 0 else Qt.Unchecked)
            self.setItem(row, self.USE, use)
            for col in range(1, len(self.COLS)):
                self.setItem(row, col, QTableWidgetItem(""))
            status = self.item(row, self.STATUS)
            status.setFlags(Qt.ItemIsEnabled)
            self.set_row(row, Segment(row + 1, enabled=row == 0,
                                      start_hz=1e6 if row == 0 else None,
                                      stop_hz=10e6 if row == 0 else None))
        self.itemChanged.connect(self._on_item_changed)
        self.set_power_mode("Step")
        self.setToolTip("Frequencies: a bare number is read in the Unit chosen above; you can "
                        "also type a unit (500 kHz, 1.2 GHz).\nThe value is shown in the unit "
                        "that keeps it between 1 and 1000. Points take 1e3 notation.")

    # ------------------------------------------------------------------ cells
    def _set_freq(self, row: int, col: int, hz: float | None) -> None:
        item = self.item(row, col)
        item.setData(Qt.UserRole, hz)
        item.setText("" if hz is None else format_frequency(hz, default_unit=self.default_unit))
        item.setForeground(QBrush(QColor(theme.TEXT)))

    def _set_number(self, row: int, col: int, value, integer: bool = False) -> None:
        item = self.item(row, col)
        if value is None or value == "":
            item.setData(Qt.UserRole, None)
            item.setText("")
        else:
            v = int(round(float(value))) if integer else float(value)
            item.setData(Qt.UserRole, v)
            item.setText(str(v) if integer else format_short(v))
        item.setForeground(QBrush(QColor(theme.TEXT)))

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating:
            return
        row, col = item.row(), item.column()
        self._updating = True
        try:
            text = item.text().strip()
            if col == self.USE:
                self._refresh_row_style(row)
            elif col in (self.F_START, self.F_STOP):
                if not text:
                    self._set_freq(row, col, None)
                else:
                    try:
                        self._set_freq(row, col, parse_frequency(text, self.default_unit))
                    except ValueError:
                        self._mark_invalid(item)
            elif col in (self.POINTS, self.P_START, self.P_STOP, self.P_STEP):
                if not text:
                    self._set_number(row, col, None)
                else:
                    try:
                        value = float(text)
                        if not math.isfinite(value):
                            raise ValueError
                        self._set_number(row, col, value, integer=col == self.POINTS)
                    except ValueError:
                        self._mark_invalid(item)
        finally:
            self._updating = False

    @staticmethod
    def _mark_invalid(item: QTableWidgetItem) -> None:
        item.setData(Qt.UserRole, "invalid")
        item.setForeground(QBrush(QColor(theme.RED)))

    def _refresh_row_style(self, row: int) -> None:
        enabled = self.item(row, self.USE).checkState() == Qt.Checked
        self.set_status(row + 1, "Awaiting" if enabled else "Disabled")
        color = QColor(theme.TEXT if enabled else "#5b6273")
        for col in range(1, self.STATUS):
            item = self.item(row, col)
            if item.data(Qt.UserRole) != "invalid":
                item.setForeground(QBrush(color))

    # ------------------------------------------------------------------ public
    def set_default_unit(self, unit: str) -> None:
        self.default_unit = unit

    def set_power_mode(self, mode: str) -> None:
        listed = mode == "List"
        for col in (self.P_START, self.P_STOP, self.P_STEP):
            self.setColumnHidden(col, listed)
        self.setColumnHidden(self.P_LIST, not listed)

    def set_status(self, option: int, status: str) -> None:
        item = self.item(option - 1, self.STATUS)
        if item is None:
            return
        self._updating = True
        item.setText(status)
        item.setForeground(QBrush(QColor(STATUS_COLORS.get(status, theme.MUTED))))
        font = item.font()
        font.setBold(status not in ("Disabled", "Awaiting"))
        item.setFont(font)
        self._updating = False

    def reset_statuses(self) -> None:
        for row in range(SEGMENT_COUNT):
            enabled = self.item(row, self.USE).checkState() == Qt.Checked
            self.set_status(row + 1, "Awaiting" if enabled else "Disabled")

    def set_row(self, row: int, seg: Segment) -> None:
        self._updating = True
        try:
            self.item(row, self.USE).setCheckState(Qt.Checked if seg.enabled else Qt.Unchecked)
            self._set_freq(row, self.F_START, seg.start_hz)
            self._set_freq(row, self.F_STOP, seg.stop_hz)
            self._set_number(row, self.POINTS, seg.points, integer=True)
            self._set_number(row, self.P_START, seg.power_start)
            self._set_number(row, self.P_STOP, seg.power_stop)
            self._set_number(row, self.P_STEP, seg.power_step)
            self.item(row, self.P_LIST).setText(seg.power_list)
            self._refresh_row_style(row)
        finally:
            self._updating = False

    def segment(self, row: int) -> Segment:
        """The row as entered (``ValueError`` for an unreadable cell in an enabled row)."""
        enabled = self.item(row, self.USE).checkState() == Qt.Checked

        def value(col):
            v = self.item(row, col).data(Qt.UserRole)
            if v == "invalid":
                if enabled:
                    raise ValueError(f"Option {row + 1}: cannot read "
                                     f"{self.COLS[col]} {self.item(row, col).text()!r}.")
                return None
            return v

        return Segment(row + 1, enabled, value(self.F_START), value(self.F_STOP),
                       value(self.POINTS), value(self.P_START), value(self.P_STOP),
                       value(self.P_STEP), self.item(row, self.P_LIST).text().strip())

    def segments(self) -> list[Segment]:
        return [self.segment(row) for row in range(SEGMENT_COUNT)]

    def set_locked(self, locked: bool) -> None:
        self.setEditTriggers(QAbstractItemView.NoEditTriggers if locked else
                             QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed
                             | QAbstractItemView.AnyKeyPressed)
        self._updating = True  # flag changes emit itemChanged; keep the row statuses
        try:
            for row in range(SEGMENT_COUNT):
                flags = Qt.ItemIsEnabled | (Qt.NoItemFlags if locked else Qt.ItemIsUserCheckable)
                self.item(row, self.USE).setFlags(flags)
        finally:
            self._updating = False

    def to_state(self) -> list[dict]:
        out = []
        for row in range(SEGMENT_COUNT):
            try:
                seg = self.segment(row)
            except ValueError:
                seg = Segment(row + 1, False)
            out.append({k: getattr(seg, k) for k in ("enabled", "start_hz", "stop_hz", "points",
                                                     "power_start", "power_stop", "power_step",
                                                     "power_list")})
        return out

    def from_state(self, rows: list[dict]) -> None:
        for row, data in enumerate(rows[:SEGMENT_COUNT]):
            self.set_row(row, Segment(row + 1, **{k: data.get(k) for k in (
                "enabled", "start_hz", "stop_hz", "points", "power_start", "power_stop",
                "power_step")}, power_list=str(data.get("power_list") or "")))


# =========================================================================== one route
class RouteTab(QWidget):
    """Routing, frequency settings, segment table and LabOne state of Sweep 1 or Sweep 2."""

    DEFAULT_ROUTES = {1: Route(1, 1, 4, 1), 2: Route(2, 2, 8, 2)}

    verify_requested = Signal(int)
    enabled_changed = Signal(int, bool)

    def __init__(self, index: int, parent: QWidget | None = None):
        super().__init__(parent)
        self.index = index
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 8, 6, 6)
        lay.setSpacing(8)

        # --- routing + frequency settings -------------------------------------
        r = self.DEFAULT_ROUTES[index]
        top = QGridLayout()
        top.setHorizontalSpacing(8)
        top.setVerticalSpacing(6)
        self.enable_check = QCheckBox(f"Enable Sweep {index}")
        self.enable_check.setChecked(index == 1)
        self.enable_check.setEnabled(index != 1)
        self.enable_check.toggled.connect(lambda on: self.enabled_changed.emit(self.index, on))
        if index == 1:
            self.enable_check.setText("Sweep 1 (always on)")
        self.output_combo = _combo([1, 2], r.output)
        self.input_combo = _combo([1, 2], r.input)
        self.demod_combo = _combo(range(1, 9), r.demod)
        self.osc_combo = _combo([1, 2], r.osc)
        self.verify_button = QPushButton("Read / verify")
        self.verify_button.setToolTip("Check this route against LabOne and show its state")
        self.verify_button.clicked.connect(lambda: self.verify_requested.emit(self.index))
        top.addWidget(self.enable_check, 0, 0, 1, 2)
        col = 2
        for label, w in (("Output", self.output_combo), ("Input", self.input_combo),
                         ("Demod", self.demod_combo), ("Osc", self.osc_combo)):
            top.addWidget(QLabel(label, objectName="metricLabel"), 0, col)
            top.addWidget(w, 0, col + 1)
            col += 2
        top.addWidget(self.verify_button, 0, col)

        self.unit_combo = _combo(FREQ_UNITS, "MHz")
        self.unit_combo.setToolTip("Unit for bare numbers typed in the table, and for the plot")
        self.type_combo = _combo(POINT_TYPES, "Linear")
        self.direction_combo = _combo(DIRECTIONS, "Forward")
        self.direction_combo.setToolTip("Bidirectional runs a forward and then a backward sweep "
                                        "at every power")
        self.gap_box = number_box(1.0, 0, 86_400, 2, "s")
        self.gap_box.setToolTip("Pause between segments (not between powers)")
        self.power_unit_combo = _combo(POWER_UNITS, "dBm")
        self.power_mode_combo = _combo(("Step", "List"), "Step")
        self.power_mode_combo.setToolTip("Step: P start → P stop in P step (both ends included).\n"
                                         "List: comma-separated powers in the P list column.")
        row = 1
        col = 0
        for label, w in (("Unit", self.unit_combo), ("Type", self.type_combo),
                         ("Direction", self.direction_combo), ("Gap", self.gap_box),
                         ("P unit", self.power_unit_combo), ("P mode", self.power_mode_combo)):
            top.addWidget(QLabel(label, objectName="metricLabel"), row, col)
            top.addWidget(w, row, col + 1)
            col += 2
            if col >= 6:
                row, col = row + 1, 0
        lay.addLayout(top)

        # Optional per-route data output, like the original's "Data Output <n>".
        out = QHBoxLayout()
        out.setSpacing(8)
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText(f"<save folder>\\Sweep{index}_Data")
        self.folder_edit.setToolTip("Folder for this route's files. Leave blank for "
                                    f"Sweep{index}_Data inside the save folder.")
        self.folder_button = QPushButton("…")
        self.folder_button.setFixedWidth(30)
        self.folder_button.clicked.connect(self._choose_folder)
        self.file_text_edit = QLineEdit()
        self.file_text_edit.setPlaceholderText("added to this route's file names")
        out.addWidget(QLabel("Folder", objectName="metricLabel"))
        out.addWidget(self.folder_edit, 3)
        out.addWidget(self.folder_button)
        out.addWidget(QLabel("File text", objectName="metricLabel"))
        out.addWidget(self.file_text_edit, 2)
        lay.addLayout(out)

        # --- segments -------------------------------------------------------
        self.table = SegmentTable()
        self.unit_combo.currentTextChanged.connect(self.table.set_default_unit)
        self.power_mode_combo.currentTextChanged.connect(self.table.set_power_mode)
        lay.addWidget(self.table, 1)

        # --- LabOne state + progress ------------------------------------------
        state = QGridLayout()
        state.setHorizontalSpacing(14)
        state.setVerticalSpacing(2)
        self.state_labels: dict[str, QLabel] = {}
        keys = ("Device", "Out", "In", "Demod", "Osc", "Out ON", "Amp", "Freq", "Rate", "Node")
        for i, key in enumerate(keys):
            name = QLabel(key, objectName="metricLabel")
            value = QLabel("—")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.state_labels[key] = value
            r_, c_ = divmod(i, 5)
            state.addWidget(name, r_ * 2, c_)
            state.addWidget(value, r_ * 2 + 1, c_)
        lay.addLayout(state)
        prog = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status_label = QLabel("Idle", objectName="metricLabel")
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        prog.addWidget(self.progress, 1)
        prog.addWidget(self.status_label, 2)
        lay.addLayout(prog)

    # ------------------------------------------------------------------ api
    @property
    def enabled(self) -> bool:
        return self.index == 1 or self.enable_check.isChecked()

    def route(self) -> Route:
        return Route(int(self.output_combo.currentText()), int(self.input_combo.currentText()),
                     int(self.demod_combo.currentText()), int(self.osc_combo.currentText()))

    def config(self) -> ChannelConfig:
        return ChannelConfig(
            index=self.index, route=self.route(), segments=self.table.segments(),
            freq_unit=self.unit_combo.currentText(), point_type=self.type_combo.currentText(),
            direction=self.direction_combo.currentText(), gap_s=self.gap_box.value(),
            power_unit=self.power_unit_combo.currentText(),
            power_mode=self.power_mode_combo.currentText(),
            folder=self.folder_edit.text().strip(), file_text=self.file_text_edit.text().strip())

    def _choose_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, f"Folder for Sweep {self.index}",
                                                self.folder_edit.text())
        if path:
            self.folder_edit.setText(path)

    def set_running(self, running: bool) -> None:
        for w in (self.output_combo, self.input_combo, self.demod_combo, self.osc_combo,
                  self.unit_combo, self.type_combo, self.direction_combo, self.gap_box,
                  self.power_unit_combo, self.power_mode_combo, self.verify_button,
                  self.folder_edit, self.folder_button, self.file_text_edit):
            w.setEnabled(not running)
        self.enable_check.setEnabled(not running and self.index != 1)
        self.table.set_locked(running)

    def show_settings(self, s: dict) -> None:
        def f(v, unit):
            return "—" if v is None else f"{v:.12g} {unit}"
        values = {"Device": s.get("device", ""), "Out": s.get("output_label", ""),
                  "In": s.get("input_label", ""), "Demod": s.get("demod_label", ""),
                  "Osc": s.get("oscillator_label", ""), "Out ON": str(s.get("output_on", "")),
                  "Amp": f(s.get("amplitude_vpk"), "Vpk"),
                  "Freq": "—" if s.get("frequency_hz") is None
                  else format_frequency(s["frequency_hz"]),
                  "Rate": f(s.get("data_rate_hz"), "Sa/s"), "Node": s.get("amplitude_path", "")}
        for key, value in values.items():
            self.state_labels[key].setText(str(value) or "—")

    def set_progress(self, percent: float | None, text: str) -> None:
        if percent is not None:
            self.progress.setValue(int(max(0, min(100, percent))))
        self.status_label.setText(text)

    def to_state(self) -> dict:
        return {"enabled": self.enable_check.isChecked(), "output": self.output_combo.currentText(),
                "input": self.input_combo.currentText(), "demod": self.demod_combo.currentText(),
                "osc": self.osc_combo.currentText(), "unit": self.unit_combo.currentText(),
                "type": self.type_combo.currentText(),
                "direction": self.direction_combo.currentText(), "gap_s": self.gap_box.value(),
                "power_unit": self.power_unit_combo.currentText(),
                "power_mode": self.power_mode_combo.currentText(),
                "folder": self.folder_edit.text().strip(),
                "file_text": self.file_text_edit.text(),
                "segments": self.table.to_state()}

    def from_state(self, d: dict) -> None:
        if self.index != 1 and "enabled" in d:
            self.enable_check.setChecked(bool(d["enabled"]))
        for key, combo in (("output", self.output_combo), ("input", self.input_combo),
                           ("demod", self.demod_combo), ("osc", self.osc_combo),
                           ("unit", self.unit_combo), ("type", self.type_combo),
                           ("direction", self.direction_combo),
                           ("power_unit", self.power_unit_combo),
                           ("power_mode", self.power_mode_combo)):
            if key in d and combo.findText(str(d[key])) >= 0:
                combo.setCurrentText(str(d[key]))
        if "gap_s" in d:
            self.gap_box.setValue(float(d["gap_s"]))
        self.folder_edit.setText(str(d.get("folder") or ""))
        self.file_text_edit.setText(str(d.get("file_text") or ""))
        if d.get("segments"):
            self.table.from_state(d["segments"])


# =========================================================================== thread bridge
class _Bridge(QObject, RunEvents):
    """Turns engine callbacks (worker threads) into queued Qt signals."""

    log_line = Signal(int, str)
    status = Signal(int, int, str)
    progress = Signal(int, object, str)
    trace = Signal(int, object)
    saved = Signal(int, str)
    settings = Signal(int, object)
    finished = Signal(object)
    segment_plot = Signal(int, object, object)

    def on_log(self, channel, message):
        self.log_line.emit(channel, message)

    def on_status(self, channel, option, status):
        self.status.emit(channel, option, status)

    def on_progress(self, channel, percent, text):
        self.progress.emit(channel, percent, text)

    def on_trace(self, channel, result):
        self.trace.emit(channel, result)

    def on_saved(self, channel, path):
        self.saved.emit(channel, str(path))

    def on_settings(self, channel, settings):
        self.settings.emit(channel, dict(settings))

    def on_finished(self, outcomes):
        self.finished.emit(dict(outcomes))

    def on_segment_plot(self, channel, path, plot):
        self.segment_plot.emit(channel, path, plot)


# =========================================================================== the tab
class ZurichPanel(QWidget):
    """Everything for the Zurich UHF: connection, run controls, two routes, plot and log."""

    def __init__(self, *, simulate: bool = False, data_dir: Path | str = "UHF_data",
                 core_factory: CoreFactory = default_core_factory,
                 bluefors_factory: Callable[[], BlueforsClient] | None = None,
                 temperature_source: TemperaturePanel | None = None,
                 parent: QWidget | None = None):
        """``bluefors_factory`` makes a client for the Bluefors URL in use (default: a real
        client for :attr:`bluefors_edit`). ``temperature_source``: the panel whose poller the
        temperature plot follows (default: a plot with its own poller, not started)."""
        super().__init__(parent)
        self.setObjectName("central")
        self.core_factory = core_factory
        self.bluefors_factory = bluefors_factory or (
            lambda: BlueforsClient(self.bluefors_edit.text().strip() or config.BLUEFORS_BASE_URL))
        self._temperature_source = temperature_source
        self.drivers: dict[int, ZurichUHF] = {}
        self.run: ZurichRun | None = None
        self.last_run: ZurichRun | None = None
        self.results: dict[int, GroupResult] = {}
        self._core = None
        self.bridge = _Bridge()
        b = self.bridge
        b.log_line.connect(self._on_log)
        b.status.connect(lambda ch, opt, st: self.routes[ch].table.set_status(opt, st))
        b.progress.connect(lambda ch, pct, text: self.routes[ch].set_progress(pct, text))
        b.trace.connect(self._on_trace)
        b.saved.connect(self._on_saved)
        b.settings.connect(lambda ch, s: self.routes[ch].show_settings(s))
        b.finished.connect(self._on_finished)
        b.segment_plot.connect(self._on_segment_plot)
        self._png_renderer: TracePngRenderer | None = None
        self._png_counts: dict[int, int] = {}
        self._settings: QSettings | None = None
        self.profiles: dict[str, dict] = {}
        self._devices_searched = False

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        root.addWidget(self._build_sidebar(simulate, Path(data_dir)))
        root.addWidget(self._build_content(), 1)
        self._update_controls()

    # ------------------------------------------------------------------ UI
    def _build_sidebar(self, simulate: bool, data_dir: Path) -> QWidget:
        side = QWidget()
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(12)

        conn = Card("LabOne connection")
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        self.host_edit = QLineEdit("localhost")
        self.port_box = CountBox(8004, 1, 65535)
        self.api_combo = _combo((6, 5, 4), 6)
        self.interface_combo = _combo(("USB", "Auto", "1GbE", "PCIe"), "USB")
        self.device_combo = _combo(["Auto"], "Auto", editable=True)
        self.device_combo.setToolTip("Device ID (e.g. DEV2xxx). Auto: the first UHF found.")
        self.refresh_button = QPushButton("Find")
        self.refresh_button.setToolTip("List the devices LabOne can see")
        self.refresh_button.clicked.connect(self.refresh_devices)
        dev_row = QHBoxLayout()
        dev_row.addWidget(self.device_combo, 1)
        dev_row.addWidget(self.refresh_button)
        form.addRow("Host", self.host_edit)
        form.addRow("Port", self.port_box)
        form.addRow("API level", self.api_combo)
        form.addRow("Interface", self.interface_combo)
        form.addRow("Device", dev_row)
        conn.body.addLayout(form)
        self.simulate_check = QCheckBox("Simulate LabOne + UHF")
        self.simulate_check.setChecked(simulate)
        self.simulate_check.toggled.connect(self._update_controls)
        conn.body.addWidget(self.simulate_check)
        self.connect_button = QPushButton("Connect", objectName="connect")
        self.connect_button.clicked.connect(self.connect_device)
        self.disconnect_button = QPushButton("Disconnect")
        self.disconnect_button.clicked.connect(self.disconnect_device)
        row = QHBoxLayout()
        row.addWidget(self.connect_button)
        row.addWidget(self.disconnect_button)
        conn.body.addLayout(row)
        self.read_labone_button = QPushButton("Read LabOne")
        self.read_labone_button.setToolTip("Read and check every enabled route against LabOne "
                                           "(the original's Read LabOne)")
        self.read_labone_button.clicked.connect(self.read_all_routes)
        self.read_trace_button = QPushButton("Read trace")
        self.read_trace_button.setToolTip(
            "Show the last LabOne sweeper trace of each enabled route, including a sweep "
            "stopped part-way; Save CSV / Save PNG then save it")
        self.read_trace_button.clicked.connect(self.read_trace)
        row = QHBoxLayout()
        row.addWidget(self.read_labone_button)
        row.addWidget(self.read_trace_button)
        conn.body.addLayout(row)
        self.connected_lamp = Lamp("Connected")
        conn.body.addWidget(self.connected_lamp)
        self.idn_label = QLabel(f"zhinst: {ZurichUHF.zhinst_package_version()}",
                                objectName="metricLabel", wordWrap=True)
        conn.body.addWidget(self.idn_label)
        lay.addWidget(conn)

        # --- run --------------------------------------------------------------
        run = Card("Run")
        self.single_button = QPushButton("Single", objectName="mode", checkable=True)
        self.single_button.setToolTip("One pass over the enabled segments")
        self.repeat_button = QPushButton("Repeat", objectName="mode", checkable=True)
        self.repeat_button.setToolTip("Passes back to back until Stop (\"Continuous Scan\")")
        self.kinetics_button = QPushButton("Kinetics", objectName="mode", checkable=True)
        self.kinetics_button.setToolTip("Dwell cycles of fixed length (\"Continuous Sweep\")")
        self.mode_group = QButtonGroup(self)
        for btn in (self.single_button, self.repeat_button, self.kinetics_button):
            self.mode_group.addButton(btn)
        self.single_button.setChecked(True)
        self.mode_group.buttonToggled.connect(lambda *_: self._update_controls())
        mode_row = QHBoxLayout()
        mode_row.setSpacing(4)
        for btn in (self.single_button, self.repeat_button, self.kinetics_button):
            mode_row.addWidget(btn)
        run.body.addLayout(mode_row)
        self.power_sweep_check = QCheckBox("Power sweep (every power in each segment)")
        self.power_sweep_check.setToolTip(
            "Off: each segment is measured once, at its P start (or first listed power).\n"
            "On: each segment is measured at every power, P start → P stop or the P list.")
        run.body.addWidget(self.power_sweep_check)

        self.kinetics_widget = QWidget()
        kform = QFormLayout(self.kinetics_widget)
        kform.setContentsMargins(0, 0, 0, 0)
        self.dwell_box = number_box(200, 0.01, 1e7, 2, "s")
        self.dwell_box.setToolTip("Length of each cycle, counted from its start (includes the wait)")
        self.wait_box = number_box(30, 0, 1e7, 2, "s")
        self.wait_box.setToolTip("Initial wait at the start of each cycle")
        self.repeat_spectra_check = QCheckBox("Repeat spectra until the dwell ends")
        self.cycle_limit_check = QCheckBox("Stop after")
        self.cycles_box = CountBox(1, 1, 1_000_000)
        self.cycle_limit_check.toggled.connect(self._update_controls)
        kform.addRow("Dwell", self.dwell_box)
        kform.addRow("Wait", self.wait_box)
        kform.addRow(self.repeat_spectra_check)
        cyc = QHBoxLayout()
        cyc.addWidget(self.cycle_limit_check)
        cyc.addWidget(self.cycles_box, 1)
        cyc.addWidget(QLabel("cycles"))
        kform.addRow(cyc)
        run.body.addWidget(self.kinetics_widget)
        self.restore_check = QCheckBox("Set the amplitude back after the run")
        self.restore_check.setChecked(True)
        self.restore_check.setToolTip("Write the output amplitude each route had before the run "
                                      "back when it ends")
        run.body.addWidget(self.restore_check)
        alarm_row = QHBoxLayout()
        self.alarm_check = QCheckBox("Beep when the run ends, for")
        self.alarm_check.toggled.connect(lambda *_: self._update_controls())
        self.alarm_box = number_box(2.0, 0.05, 600, 1, "s")
        alarm_row.addWidget(self.alarm_check)
        alarm_row.addWidget(self.alarm_box, 1)
        run.body.addLayout(alarm_row)
        lay.addWidget(run)

        # --- saving -----------------------------------------------------------
        save = Card("Data")
        self.data_dir_edit = QLineEdit(str(data_dir))
        self.browse_button = QPushButton("…")
        self.browse_button.setFixedWidth(34)
        self.browse_button.clicked.connect(self.choose_data_dir)
        row = QHBoxLayout()
        row.addWidget(self.data_dir_edit, 1)
        row.addWidget(self.browse_button)
        save.body.addWidget(QLabel("Save folder (Sweep1_Data / Sweep2_Data inside)",
                                   objectName="metricLabel"))
        save.body.addLayout(row)
        sform = QFormLayout()
        self.file_text_edit = QLineEdit()
        self.file_text_edit.setPlaceholderText("added to file names")
        self.operator_edit = QLineEdit()
        self.operator_edit.setPlaceholderText("saved in the metadata")
        sform.addRow("File text", self.file_text_edit)
        sform.addRow("Data taken by", self.operator_edit)
        save.body.addLayout(sform)
        self.save_csv_check = QCheckBox("Save CSV during the run")
        self.save_csv_check.setChecked(True)
        self.log_with_data_check = QCheckBox("Log file next to each CSV")
        self.log_with_data_check.setChecked(True)
        self.live_graph_check = QCheckBox("Live graph (partial sweeps)")
        self.save_png_check = QCheckBox("Save plots during sweep (PNG per segment)")
        self.save_png_check.setToolTip(
            "One PNG for every segment at every power, saved as it is measured, next to the "
            "CSVs (the original's \"Plots during sweep\"). Amplitude axis as in the plot.")
        for w in (self.save_csv_check, self.log_with_data_check, self.live_graph_check,
                  self.save_png_check):
            save.body.addWidget(w)
        self.bluefors_check = QCheckBox("Log Bluefors temperatures")
        self.bluefors_check.setChecked(True)
        self.bluefors_check.setToolTip("Read the fridge temperatures when each sweep pass ends and "
                                       "save them with its CSV and in a per-run temperature log")
        self.bluefors_check.toggled.connect(lambda *_: self._update_controls())
        self.bluefors_edit = QLineEdit(config.BLUEFORS_BASE_URL)
        self.bluefors_edit.setToolTip("Bluefors URL, shared with the ZNB tab")
        save.body.addWidget(self.bluefors_check)
        save.body.addWidget(self.bluefors_edit)
        lay.addWidget(save)

        # --- buttons ------------------------------------------------------------
        self.start_button = QPushButton("Start", objectName="primary")
        self.start_button.clicked.connect(self.start_run)
        self.stop_button = QPushButton("Stop", objectName="danger")
        self.stop_button.clicked.connect(self.stop_run)
        row = QHBoxLayout()
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        lay.addLayout(row)
        self.save_csv_button = QPushButton("Save CSV")
        self.save_csv_button.setToolTip("Save the last result of each enabled route again")
        self.save_csv_button.clicked.connect(self.save_csv)
        self.save_png_button = QPushButton("Save PNG")
        self.save_png_button.setToolTip("Save the plot as shown")
        self.save_png_button.clicked.connect(self.save_png)
        self.open_folder_button = QPushButton("Open folder")
        self.open_folder_button.clicked.connect(self.open_data_dir)
        row = QHBoxLayout()
        for w in (self.save_csv_button, self.save_png_button, self.open_folder_button):
            row.addWidget(w)
        lay.addLayout(row)

        # --- named profiles (the original's "Defaults") ---------------------------
        prof = Card("Profiles")
        self.profile_combo = QComboBox()
        self.profile_combo.setToolTip("Saved sets of all the settings on this tab, kept as "
                                      "<Save folder>\\Profiles\\<name>.json")
        self.profile_name_edit = QLineEdit()
        self.profile_name_edit.setPlaceholderText("name for Save")
        self.profile_save_button = QPushButton("Save")
        self.profile_save_button.clicked.connect(lambda: self.save_profile())
        self.profile_load_button = QPushButton("Load")
        self.profile_load_button.clicked.connect(lambda: self.load_profile())
        self.profile_delete_button = QPushButton("Delete")
        self.profile_delete_button.clicked.connect(lambda: self.delete_profile())
        row = QHBoxLayout()
        row.addWidget(self.profile_name_edit, 1)
        row.addWidget(self.profile_save_button)
        prof.body.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(self.profile_combo, 1)
        row.addWidget(self.profile_load_button)
        row.addWidget(self.profile_delete_button)
        prof.body.addLayout(row)
        self.profile_folder_label = QLabel("", objectName="metricLabel")
        self.profile_folder_label.setWordWrap(True)
        prof.body.addWidget(self.profile_folder_label)
        lay.addWidget(prof)
        lay.addStretch(1)
        # The list follows the save folder: re-read it shortly after the folder is edited.
        self._profile_timer = QTimer(self)
        self._profile_timer.setSingleShot(True)
        self._profile_timer.setInterval(300)
        self._profile_timer.timeout.connect(lambda: self.refresh_profiles())
        self.data_dir_edit.textChanged.connect(lambda _text: self._profile_timer.start())
        self.refresh_profiles()

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(340)
        return scroll

    def _build_content(self) -> QWidget:
        self.route_tabs = QTabWidget()
        self.routes: dict[int, RouteTab] = {}
        for idx in (1, 2):
            tab = RouteTab(idx)
            tab.verify_requested.connect(self.verify_route)
            tab.enabled_changed.connect(lambda *_: self._update_controls())
            self.routes[idx] = tab
            self.route_tabs.addTab(tab, f"Sweep {idx}")
        self.route_tabs.currentChanged.connect(lambda *_: self._replot())

        plot_body = QWidget()
        plot_lay = QVBoxLayout(plot_body)
        plot_lay.setContentsMargins(0, 0, 0, 0)
        plot_lay.setSpacing(8)
        head = QHBoxLayout()
        self.showing_label = QLabel("Showing Sweep 1", objectName="metricLabel")
        self.amp_mode_combo = _combo(("Linear", "Log", "dB"), "Linear")
        self.amp_mode_combo.currentTextChanged.connect(lambda *_: self._replot())
        head.addWidget(self.showing_label, 1)
        head.addWidget(QLabel("Amplitude", objectName="metricLabel"))
        head.addWidget(self.amp_mode_combo)
        plot_lay.addLayout(head)
        self.graphics = pg.GraphicsLayoutWidget()
        self.amp_plot = self.graphics.addPlot(row=0, col=0)
        self.phase_plot = self.graphics.addPlot(row=1, col=0)
        self.phase_plot.setXLink(self.amp_plot)
        for p in (self.amp_plot, self.phase_plot):
            p.showGrid(x=True, y=True, alpha=0.15)
            for axis in ("bottom", "left"):
                p.getAxis(axis).enableAutoSIPrefix(False)
        self.phase_plot.setLabel("left", "Phase (deg)")
        self.legend = self.amp_plot.addLegend(offset=(-10, 10), labelTextSize="8pt")
        self.plot_title = QLabel("No data yet", objectName="metricLabel")
        plot_lay.addWidget(self.graphics, 1)
        plot_lay.addWidget(self.plot_title)

        if self._temperature_source is not None:
            self.temperature_panel = TemperaturePanel(source=self._temperature_source,
                                                      compact=True)
        else:
            self.temperature_panel = TemperaturePanel(self.bluefors_factory, compact=True)
        # Like the ZNB tab: only one of the two is expanded at a time.
        self.views = Accordion()
        self.sweep_section = self.views.add_section("Selected sweep trace  (Ctrl+1)", plot_body)
        self.temperature_section = self.views.add_section("Flange temperatures  (Ctrl+2)",
                                                          self.temperature_panel)
        self.temperature_panel.updated.connect(
            lambda: self.temperature_section.set_summary(self.temperature_panel.summary()))
        self.temperature_section.set_summary(self.temperature_panel.summary())

        top = QSplitter(Qt.Horizontal)
        top.addWidget(self.route_tabs)
        top.addWidget(self.views)
        top.setStretchFactor(0, 5)
        top.setStretchFactor(1, 4)
        top.setChildrenCollapsible(False)

        log_card = Card("Log")
        log_buttons = QHBoxLayout()
        log_buttons.addStretch(1)
        self.save_log_button = QPushButton("Save log")
        self.save_log_button.clicked.connect(lambda: self.save_log())
        self.clear_log_button = QPushButton("Clear")
        self.clear_log_button.clicked.connect(self.log_view_clear)
        log_buttons.addWidget(self.save_log_button)
        log_buttons.addWidget(self.clear_log_button)
        log_card.body.addLayout(log_buttons)
        self.log_view = QPlainTextEdit(readOnly=True)
        self.log_view.setMaximumBlockCount(5000)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        self.log_view.setFont(mono)
        log_card.body.addWidget(self.log_view, 1)

        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(log_card)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        return split

    # ------------------------------------------------------------------ state
    @property
    def is_running(self) -> bool:
        return self.run is not None

    @property
    def is_connected(self) -> bool:
        return bool(self.drivers) and all(d.connected for d in self.drivers.values())

    def mode(self) -> str:
        return ("kinetics" if self.kinetics_button.isChecked()
                else "repeat" if self.repeat_button.isChecked() else "single")

    def set_mode(self, mode: str) -> None:
        if not self.is_running:
            {"single": self.single_button, "repeat": self.repeat_button,
             "kinetics": self.kinetics_button}[mode].setChecked(True)

    def _update_controls(self) -> None:
        running, connected = self.is_running, self.is_connected
        idle = not running
        for w in (self.host_edit, self.port_box, self.api_combo, self.interface_combo,
                  self.device_combo, self.refresh_button, self.simulate_check):
            w.setEnabled(idle and not connected)
        self.connect_button.setEnabled(idle and not connected)
        self.disconnect_button.setEnabled(idle and connected)
        self.start_button.setEnabled(idle and connected)
        self.stop_button.setEnabled(running)
        for w in (self.single_button, self.repeat_button, self.kinetics_button,
                  self.power_sweep_check, self.dwell_box, self.wait_box,
                  self.repeat_spectra_check, self.cycle_limit_check, self.restore_check,
                  self.data_dir_edit, self.browse_button, self.file_text_edit,
                  self.operator_edit, self.save_csv_check, self.log_with_data_check,
                  self.live_graph_check, self.bluefors_check, self.save_png_check,
                  self.alarm_check, self.profile_save_button, self.profile_load_button,
                  self.profile_delete_button, self.profile_combo, self.profile_name_edit):
            w.setEnabled(idle)
        self.alarm_box.setEnabled(idle and self.alarm_check.isChecked())
        self.read_labone_button.setEnabled(idle and connected)
        self.read_trace_button.setEnabled(idle and connected)
        self.bluefors_edit.setEnabled(idle and self.bluefors_check.isChecked())
        self.cycles_box.setEnabled(idle and self.cycle_limit_check.isChecked())
        self.kinetics_widget.setVisible(self.mode() == "kinetics")
        self.save_csv_button.setEnabled(idle and self.last_run is not None)
        for tab in self.routes.values():
            tab.set_running(running)
            tab.verify_button.setEnabled(idle and connected)
        self.route_tabs.setTabText(1, "Sweep 2" if self.routes[2].enabled else "Sweep 2 (off)")

    def run_config(self) -> RunConfig:
        return RunConfig(
            mode=self.mode(), power_sweep=self.power_sweep_check.isChecked(),
            dwell_s=self.dwell_box.value(), wait_s=self.wait_box.value(),
            repeat_spectra=self.repeat_spectra_check.isChecked(),
            cycle_limit=int(self.cycles_box.value()) if self.cycle_limit_check.isChecked()
            else None,
            save_csv=self.save_csv_check.isChecked(),
            log_with_data=self.log_with_data_check.isChecked(),
            live_graph=self.live_graph_check.isChecked(),
            restore_amplitude=self.restore_check.isChecked(),
            save_png=self.save_png_check.isChecked(),
            amp_mode=self.amp_mode_combo.currentText(),
            data_dir=Path(self.data_dir_edit.text().strip() or "UHF_data"),
            file_text=self.file_text_edit.text().strip(),
            operator=self.operator_edit.text().strip(),
            host=self.host_edit.text().strip() or "localhost", port=int(self.port_box.value()))

    # ------------------------------------------------------------------ connection
    def refresh_devices(self) -> None:
        if self.is_running:
            return
        try:
            core = self._shared_core()
            devices = ZurichUHF.discover_devices(core=core)
        except Exception as exc:
            self._log(0, self._explain(exc))
            return
        current = self.device_combo.currentText()
        self.device_combo.clear()
        self.device_combo.addItems(["Auto"] + [d["label"] for d in devices])
        self.device_combo.setCurrentText(current or "Auto")
        self._log(0, f"Found {len(devices)} device(s): "
                     + (", ".join(d["label"] for d in devices) or "none"))

    def _shared_core(self):
        """One simulated instrument per connection (both routes talk to the same device)."""
        if self._core is None or not self.simulate_check.isChecked():
            self._core = self.core_factory(self.simulate_check.isChecked())
        return self._core

    @staticmethod
    def _explain(exc: Exception) -> str:
        text = str(exc)
        if "zhinst" in text and ("Import" in text or "install" in text.lower()):
            return INSTALL_HINT
        return text

    def connect_device(self) -> None:
        if self.is_running:
            return
        self.disconnect_device()
        self._core = None
        core = self._shared_core()
        device = self.device_combo.currentText().strip()
        device = "" if device.lower() == "auto" else device
        args = dict(host=self.host_edit.text().strip() or "localhost",
                    port=int(self.port_box.value()), api_level=int(self.api_combo.currentText()),
                    interface=self.interface_combo.currentText())
        self.setCursor(Qt.WaitCursor)
        drivers = {1: ZurichUHF(core=core), 2: ZurichUHF(core=core)}
        try:
            idn = drivers[1].connect(device, **args)
            drivers[2].connect(drivers[1].device, **args)
        except Exception as exc:
            for d in drivers.values():
                d.disconnect()
            self.connected_lamp.set_colors(theme.GREEN, theme.RED)
            self.connected_lamp.set_on(False)
            self._log(0, f"Connection failed: {self._explain(exc)}")
            return
        finally:
            self.unsetCursor()
        self.drivers = drivers
        idn = " ".join(idn.split())  # LabOne lists the options one per line
        self.device_combo.setCurrentText(drivers[1].device)
        self.connected_lamp.set_colors(theme.GREEN, "#4b5263")
        self.connected_lamp.set_on(True)
        self.idn_label.setText(f"{idn}  ·  zhinst {ZurichUHF.zhinst_package_version()}"
                               if not self.simulate_check.isChecked() else f"{idn}  ·  simulated")
        self._log(0, f"Connected to {drivers[1].device} via {drivers[1].interface}: {idn}")
        for idx in self.routes:
            self._read_route(idx, quiet=True)
        self._update_controls()

    def disconnect_device(self) -> None:
        if self.is_running or not self.drivers:
            return
        for d in self.drivers.values():
            d.disconnect()
        self.drivers = {}
        self.connected_lamp.set_colors(theme.GREEN, "#4b5263")
        self.connected_lamp.set_on(False)
        self._log(0, "Disconnected")
        self._update_controls()

    def _read_route(self, idx: int, quiet: bool = False) -> bool:
        tab = self.routes[idx]
        driver = self.drivers[idx]
        runner = ChannelRunner(driver, ChannelConfig(idx, tab.route()), RunConfig(), None,
                               RunEvents())
        try:
            settings = runner.preflight()
        except Exception as exc:
            if not quiet:
                self._log(idx, f"Route check failed: {exc}")
            try:
                tab.show_settings(driver.read_labone_settings(tab.route().zero_based()))
            except Exception:
                pass
            return False
        tab.show_settings(settings)
        for line in runner.log_lines:
            self._log(idx, line.split("] ", 2)[-1])
        if not quiet:
            self._log(idx, f"Route verified: {tab.route().describe()}")
        return True

    def verify_route(self, idx: int) -> None:
        if self.is_connected and not self.is_running:
            self._read_route(idx)

    def read_all_routes(self) -> None:
        """Read LabOne for every enabled route (the original's Read LabOne button)."""
        if not self.is_connected or self.is_running:
            return
        for idx, tab in self.routes.items():
            if tab.enabled:
                self._read_route(idx)

    def read_trace(self) -> None:
        """Show the last sweeper trace each enabled route's LabOne session holds (the
        original's Read Trace). After a Stop this is the part of the sweep that was measured.
        Save CSV / Save PNG then save it."""
        if not self.is_connected or self.is_running:
            return
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        for idx, tab in self.routes.items():
            if not tab.enabled:
                continue
            trace = getattr(self.drivers.get(idx), "last_sweeper_trace", None)
            if not trace:
                self._log(idx, "No sweeper trace in this session yet. Run a sweep first; "
                               "traces taken in LabOne's own UI are not shared.")
                continue
            ch = ChannelConfig(idx, tab.route(), freq_unit=tab.unit_combo.currentText(),
                               folder=tab.folder_edit.text().strip(),
                               file_text=tab.file_text_edit.text().strip())
            result = result_from_sweeper_trace(ch, trace, stamp)
            self.results[idx] = result
            n = result.traces[1][0].freq_hz.size
            self._log(idx, f"Read trace: {n} points, {format_frequency(result.plans[0].start_hz)}"
                           f" to {format_frequency(result.plans[0].stop_hz)}.")
        self._replot()
        self._update_controls()

    def _on_segment_plot(self, idx: int, path, plot: SegmentPlot) -> None:
        try:
            if self._png_renderer is None:
                self._png_renderer = TracePngRenderer()
            self._png_renderer.render(path, plot.title, plot.trace, plot.freq_unit, plot.amp_mode)
            self._png_counts[idx] = self._png_counts.get(idx, 0) + 1
            log.info("[Sweep%d] Saved %s", idx, path)
        except Exception as exc:
            self._log(idx, f"Option {plot.trace.option} plot save failed: {exc}")

    # ------------------------------------------------------------------ run
    def start_run(self) -> None:
        if self.is_running or not self.is_connected:
            return
        try:
            channels = [tab.config() for tab in self.routes.values() if tab.enabled]
            run = self.run_config()
            zrun = ZurichRun(self.drivers, channels, run, self.bridge,
                             bluefors_factory=self.bluefors_factory
                             if self.bluefors_check.isChecked() else None)
        except ValueError as exc:
            self._warn("Invalid Zurich sweep settings", str(exc))
            return
        for ch in channels:
            self.routes[ch.index].table.reset_statuses()
            self.routes[ch.index].set_progress(0, "Starting…")
        self.run = zrun
        self.last_run = zrun
        self._png_counts = {}
        self._log(0, f"Run {zrun.run_id} started: {run.mode}"
                     f"{', power sweep' if run.power_sweep else ''} on "
                     + ", ".join(ch.label for ch in channels))
        zrun.start()
        self._update_controls()

    def stop_run(self) -> None:
        if self.run is not None:
            self.run.stop()
            self.stop_button.setEnabled(False)
            self._log(0, "Stopping…")

    def _on_finished(self, outcomes: dict) -> None:
        self.run = None
        summary = ", ".join(f"Sweep {k}: {v}" for k, v in sorted(outcomes.items()))
        self._log(0, f"Run finished ({summary})")
        for idx, outcome in outcomes.items():
            text = {"complete": "Complete", "stopped": "Stopped", "error": "Error"}.get(outcome,
                                                                                         outcome)
            self.routes[idx].status_label.setText(text)
        for idx, n in sorted(self._png_counts.items()):
            self._log(idx, f"Saved {n} segment plot(s) (PNG).")
        self._update_controls()
        if self.alarm_check.isChecked():
            self.play_alarm(self.alarm_box.value())

    def play_alarm(self, seconds: float) -> None:
        """Beep for ``seconds`` (880 Hz pulses, as the original), without blocking the GUI."""
        try:
            import winsound
        except ImportError:
            from PySide6.QtWidgets import QApplication
            QApplication.beep()
            return

        def beep() -> None:
            end = time.monotonic() + max(0.05, seconds)
            while time.monotonic() < end:
                try:
                    winsound.Beep(880, max(40, min(180, int((end - time.monotonic()) * 1000))))
                except Exception:
                    return
                time.sleep(0.08)

        threading.Thread(target=beep, name="zurich-alarm", daemon=True).start()

    def wait_for_run(self, timeout_s: float = 30.0) -> bool:
        """Block until the run thread has ended (used on shutdown)."""
        if self.run is None:
            return True
        return self.run.join(timeout_s)

    # ------------------------------------------------------------------ results
    def _on_trace(self, idx: int, result: GroupResult) -> None:
        self.results[idx] = result
        if idx == self.route_tabs.currentIndex() + 1:
            self._replot()

    def _on_saved(self, idx: int, path: str) -> None:
        pass  # already in the log

    def _replot(self) -> None:
        idx = self.route_tabs.currentIndex() + 1
        self.showing_label.setText(f"Showing Sweep {idx}")
        self.amp_plot.clear()
        self.phase_plot.clear()
        self.legend.clear()
        result = self.results.get(idx)
        mode = self.amp_mode_combo.currentText()
        self.amp_plot.setLogMode(y=mode == "Log")
        self.amp_plot.setLabel("left", {"Linear": "Amplitude (V)", "Log": "Amplitude (V)",
                                        "dB": "Amplitude (dB V)"}[mode])
        unit = self.routes[idx].unit_combo.currentText() if result is None else result.freq_unit
        scale = FREQ_UNITS.get(unit, 1e6)
        self.phase_plot.setLabel("bottom", f"Frequency ({unit})")
        if result is None:
            self.plot_title.setText("No data yet")
            return
        for plan in result.plans:
            traces = result.traces.get(plan.option, [])
            if not traces:
                continue
            shown = traces if result.power_sweep else traces[-1:]
            cmap = pg.colormap.get("viridis")
            for k, t in enumerate(shown):
                if result.power_sweep and len(plan.power_values) > 1:
                    frac = (t.power_index - 1) / max(1, len(plan.power_values) - 1)
                    color = cmap.map(0.1 + 0.85 * frac, mode="qcolor")
                else:
                    color = QColor(OPTION_COLORS[(plan.option - 1) % len(OPTION_COLORS)])
                name = f"Opt {plan.option}" + (f" · {t.power_label}" if result.power_sweep else "")
                labelled = k in (0, len(shown) - 1)
                x = t.freq_hz / scale
                for amp, phase, style, suffix in ((t.fwd_amp, t.fwd_phase, Qt.SolidLine, " F"),
                                                  (t.bwd_amp, t.bwd_phase, Qt.DashLine, " B")):
                    if amp is None:
                        continue
                    y = self._amp_values(amp, mode)
                    pen = pg.mkPen(color, width=1.3, style=style)
                    self.amp_plot.plot(x, y, pen=pen, name=(name + suffix) if labelled else None,
                                       connect="finite")
                    self.phase_plot.plot(x, phase, pen=pen, connect="finite")
        state = "live" if result.preview else ("incomplete" if result.incomplete else "")
        powers = ("power sweep" if result.power_sweep
                  else ", ".join(sorted({t.power_label for ts in result.traces.values()
                                         for t in ts})))
        self.plot_title.setText(f"{result.label} · Sweep {idx} · {result.timestamp} · {powers}"
                                + (f" · {state}" if state else ""))

    @staticmethod
    def _amp_values(amp: np.ndarray, mode: str) -> np.ndarray:
        a = np.asarray(amp, dtype=float)
        if mode == "dB":
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(a > 0, 20 * np.log10(a), np.nan)
        if mode == "Log":
            return np.where(a > 0, a, np.nan)
        return a

    def _runner_for(self, idx: int) -> ChannelRunner:
        """A runner to name and write files for route ``idx`` outside a run."""
        tab = self.routes[idx]
        ch = ChannelConfig(idx, tab.route(), freq_unit=tab.unit_combo.currentText(),
                           direction=tab.direction_combo.currentText(),
                           power_unit=tab.power_unit_combo.currentText(),
                           power_mode=tab.power_mode_combo.currentText(),
                           folder=tab.folder_edit.text().strip(),
                           file_text=tab.file_text_edit.text().strip())
        return ChannelRunner(self.drivers.get(idx), ch, self.run_config(), threading.Event(),
                             self.bridge, run_id=datetime.now().strftime("%Y%m%d-%H%M%S"))

    def save_csv(self) -> None:
        read = {idx: r for idx, r in self.results.items()
                if r.label == "Read Trace" and self.routes[idx].enabled}
        for idx, result in read.items():
            try:
                self._runner_for(idx).save_result(result)
            except Exception as exc:
                self._warn("Could not save CSV", str(exc))
        if self.last_run is None:
            return
        for idx, runner in self.last_run.runners.items():
            if idx in read:
                continue
            result = runner.last_result
            if result is None or not result.has_data():
                self._log(idx, "Nothing to save yet.")
                continue
            try:
                runner.save_result(result)
            except Exception as exc:
                self._warn("Could not save CSV", str(exc))

    def save_png(self) -> None:
        idx = self.route_tabs.currentIndex() + 1
        result = self.results.get(idx)
        folder = Path(self.data_dir_edit.text().strip() or "UHF_data") / f"Sweep{idx}_Data"
        name = (f"{result.timestamp}_Sweep{idx}_plot.png" if result else f"Sweep{idx}_plot.png")
        from pyqtgraph.exporters import ImageExporter

        from ..zurich.units import unique_file_path
        folder.mkdir(parents=True, exist_ok=True)
        path = unique_file_path(folder / name)
        ImageExporter(self.graphics.ci).export(str(path))
        self._log(idx, f"Saved {path}")
        return path

    # ------------------------------------------------------------------ misc
    def choose_data_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose data folder",
                                                self.data_dir_edit.text())
        if path:
            self.data_dir_edit.setText(path)

    def open_data_dir(self) -> None:
        path = Path(self.data_dir_edit.text().strip() or "UHF_data")
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _on_log(self, idx: int, message: str) -> None:
        self._log(idx, message, echo=False)

    def _log(self, idx: int, message: str, echo: bool = True) -> None:
        from datetime import datetime
        prefix = f"[Sweep{idx}] " if idx else ""
        self.log_view.appendPlainText(f"{datetime.now():%H:%M:%S}  {prefix}{message}")
        if echo:
            log.info("%s%s", prefix, message)

    def log_view_clear(self) -> None:
        self.log_view.clear()

    def save_log(self, path: str | Path | None = None) -> Path | None:
        """Write the log shown to a text file (the original's Save Log)."""
        if path is None:
            default = (Path(self.data_dir_edit.text().strip() or "UHF_data")
                       / f"zurich_uhf_log_{datetime.now():%Y%m%d-%H%M%S}.txt")
            path, _ = QFileDialog.getSaveFileName(self, "Save log", str(default),
                                                  "Text (*.txt);;All files (*)")
            if not path:
                return None
        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self.log_view.toPlainText() + "\n", encoding="utf-8")
        except OSError as exc:
            self._warn("Could not save the log", str(exc))
            return None
        self._log(0, f"Log saved: {path}")
        return path

    def _warn(self, title: str, text: str) -> None:
        self._log(0, f"{title}: {text}")
        QMessageBox.warning(self, title, text)

    def save_state(self, settings: QSettings) -> None:
        settings.setValue("zurich/state", json.dumps(self.get_state()))

    def get_state(self) -> dict:
        """All the settings on the tab: what is remembered, and what a profile holds."""
        return {
            "host": self.host_edit.text().strip(), "port": int(self.port_box.value()),
            "api": self.api_combo.currentText(), "interface": self.interface_combo.currentText(),
            "device": self.device_combo.currentText(), "mode": self.mode(),
            "power_sweep": self.power_sweep_check.isChecked(), "dwell_s": self.dwell_box.value(),
            "wait_s": self.wait_box.value(),
            "repeat_spectra": self.repeat_spectra_check.isChecked(),
            "cycle_limit": self.cycle_limit_check.isChecked(),
            "cycles": int(self.cycles_box.value()), "restore": self.restore_check.isChecked(),
            "data_dir": self.data_dir_edit.text().strip(),
            "file_text": self.file_text_edit.text(), "operator": self.operator_edit.text(),
            "save_csv": self.save_csv_check.isChecked(),
            "log_with_data": self.log_with_data_check.isChecked(),
            "live_graph": self.live_graph_check.isChecked(),
            "bluefors": self.bluefors_check.isChecked(),
            "view": self.views.current(),
            "amp_mode": self.amp_mode_combo.currentText(),
            "save_png": self.save_png_check.isChecked(),
            "alarm": self.alarm_check.isChecked(), "alarm_s": self.alarm_box.value(),
            "routes": {str(i): tab.to_state() for i, tab in self.routes.items()},
        }

    def restore_state(self, settings: QSettings) -> None:
        self._settings = settings
        raw = settings.value("zurich/state")
        if raw:
            try:
                self.apply_state(json.loads(raw))
            except (TypeError, ValueError) as exc:
                log.warning("Ignoring saved Zurich settings: %s", exc)
        self._move_ini_profiles(settings)
        self.refresh_profiles()

    def apply_state(self, d: dict) -> None:
        """Set the tab from :meth:`get_state` output (saved settings or a profile)."""
        try:
            self.host_edit.setText(str(d.get("host") or "localhost"))
            self.port_box.setValue(float(d.get("port", 8004)))
            for key, combo in (("api", self.api_combo), ("interface", self.interface_combo),
                               ("amp_mode", self.amp_mode_combo)):
                if combo.findText(str(d.get(key))) >= 0:
                    combo.setCurrentText(str(d[key]))
            if d.get("device"):
                self.device_combo.setCurrentText(str(d["device"]))
            if d.get("mode") in ("single", "repeat", "kinetics"):
                self.set_mode(d["mode"])
            for key, check in (("power_sweep", self.power_sweep_check),
                               ("repeat_spectra", self.repeat_spectra_check),
                               ("cycle_limit", self.cycle_limit_check),
                               ("restore", self.restore_check), ("save_csv", self.save_csv_check),
                               ("log_with_data", self.log_with_data_check),
                               ("live_graph", self.live_graph_check),
                               ("bluefors", self.bluefors_check),
                               ("save_png", self.save_png_check), ("alarm", self.alarm_check)):
                if key in d:
                    check.setChecked(bool(d[key]))
            for key, box in (("dwell_s", self.dwell_box), ("wait_s", self.wait_box),
                             ("cycles", self.cycles_box), ("alarm_s", self.alarm_box)):
                if key in d:
                    box.setValue(float(d[key]))
            if d.get("data_dir"):
                self.data_dir_edit.setText(str(d["data_dir"]))
            self.file_text_edit.setText(str(d.get("file_text") or ""))
            self.operator_edit.setText(str(d.get("operator") or ""))
            if d.get("view") in (0, 1):
                self.views.set_current(int(d["view"]))
            for i, tab in self.routes.items():
                if str(i) in d.get("routes", {}):
                    tab.from_state(d["routes"][str(i)])
        except Exception as exc:  # a bad value must not stop the app from opening
            log.warning("Could not restore some Zurich settings: %s", exc)
        self._update_controls()

    # ------------------------------------------------------------------ profiles
    def profiles_dir(self) -> Path:
        """Where profiles are kept: ``Profiles`` in the selected save folder."""
        return Path(self.data_dir_edit.text().strip() or "UHF_data") / PROFILE_FOLDER

    def profile_path(self, name: str) -> Path:
        return self.profiles_dir() / f"{name}.json"

    def _read_profiles(self) -> dict[str, dict]:
        folder = self.profiles_dir()
        found: dict[str, dict] = {}
        try:
            files = sorted(folder.glob("*.json")) if folder.is_dir() else []
        except OSError as exc:
            log.warning("Cannot list profiles in %s: %s", folder, exc)
            return found
        for f in files:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                log.warning("Ignoring profile %s: %s", f, exc)
                continue
            state = d.get("state") if isinstance(d, dict) and "state" in d else d
            if isinstance(state, dict):
                found[f.stem] = state
        return found

    def refresh_profiles(self, current: str | None = None) -> None:
        """Re-read the profiles in the save folder into the list."""
        self._profile_timer.stop()
        self.profiles = self._read_profiles()
        self._refresh_profile_combo(current)
        self.profile_folder_label.setText(f"In {self.profiles_dir()}")

    def _refresh_profile_combo(self, current: str | None = None) -> None:
        current = current if current is not None else self.profile_combo.currentText()
        self.profile_combo.clear()
        self.profile_combo.addItems(sorted(self.profiles))
        if current in self.profiles:
            self.profile_combo.setCurrentText(current)

    def _write_profile(self, name: str, state: dict) -> Path:
        path = self.profile_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"kind": PROFILE_KIND, "version": 1, "name": name,
                   "saved_at": datetime.now().isoformat(timespec="seconds"), "state": state}
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)
        return path

    def _move_ini_profiles(self, settings: QSettings) -> None:
        """Profiles from before they were files (``zurich/profiles`` in VNA-RA.ini) are
        written to the save folder once; the INI entry is dropped only if all were written."""
        raw = settings.value("zurich/profiles")
        if raw is None:
            return
        try:
            old = dict(json.loads(raw or "{}"))
        except (TypeError, ValueError) as exc:
            log.warning("Ignoring old Zurich profiles in the settings file: %s", exc)
            return
        try:
            for name, state in old.items():
                if isinstance(state, dict) and not self.profile_path(name).exists():
                    self._write_profile(name, state)
        except OSError as exc:
            log.warning("Could not move profiles to %s: %s", self.profiles_dir(), exc)
            return
        settings.remove("zurich/profiles")
        if old:
            self._log(0, f"Moved {len(old)} profile(s) to {self.profiles_dir()}")

    def save_profile(self, name: str | None = None) -> str | None:
        """Save every setting on the tab under ``name`` (the original's Defaults → Save)."""
        from ..zurich.units import sanitize_filename
        name = sanitize_filename((name if name is not None else
                                  self.profile_name_edit.text().strip()
                                  or self.profile_combo.currentText()) or "")
        if not name:
            self._log(0, "Type a name for the profile first.")
            return None
        try:
            path = self._write_profile(name, self.get_state())
        except OSError as exc:
            self._warn("Profile not saved", f"Could not write {self.profile_path(name)}: {exc}")
            return None
        self.refresh_profiles(name)
        self.profile_name_edit.clear()
        self._log(0, f"Profile saved: {path}")
        return name

    def load_profile(self, name: str | None = None) -> bool:
        name = name if name is not None else self.profile_combo.currentText()
        if self.is_running:
            return False
        self.refresh_profiles(name)  # the file may have been changed or removed outside
        if name not in self.profiles:
            return False
        folder = self.profiles_dir()
        self.apply_state(self.profiles[name])
        self.refresh_profiles(name)  # the profile may point the save folder elsewhere
        self._log(0, f"Profile loaded: {name} (from {folder})")
        return True

    def delete_profile(self, name: str | None = None, confirm: bool = True) -> bool:
        name = name if name is not None else self.profile_combo.currentText()
        if name not in self.profiles:
            return False
        if confirm and QMessageBox.question(self, "Delete profile",
                                            f"Delete the profile '{name}'?") != QMessageBox.Yes:
            return False
        try:
            self.profile_path(name).unlink(missing_ok=True)
        except OSError as exc:
            self._warn("Profile not deleted", f"Could not delete {self.profile_path(name)}: {exc}")
            return False
        self.refresh_profiles()
        self._log(0, f"Profile deleted: {name}")
        return True

    # ------------------------------------------------------------------ first show
    def showEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().showEvent(event)
        if not self._devices_searched:
            # Like the original: look for devices shortly after the tab first appears.
            self._devices_searched = True
            QTimer.singleShot(200, self._initial_device_search)

    def _initial_device_search(self) -> None:
        if not self.is_connected and not self.is_running:
            self.refresh_devices()

    def shutdown(self, timeout_s: float = 30.0) -> None:
        if self.run is not None:
            self.run.stop()
            self.run.join(timeout_s)
            self.run = None
        for d in self.drivers.values():
            d.disconnect()
        self.drivers = {}
        self.temperature_panel.shutdown()
