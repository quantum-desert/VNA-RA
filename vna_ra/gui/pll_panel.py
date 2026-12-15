"""Zurich UHF PID/PLL tab: read / apply the PID settings and record the demodulator to CSV.

Set the loop up in LabOne, press *Read from LabOne*, then *Start*: the demodulator the
PID reads is streamed to rolling CSV files (time, frequency, amplitude, ...) until Stop
or the chosen duration. *Apply to LabOne* writes what was changed here back to the
instrument (after a confirmation listing every change).
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pyqtgraph as pg
from pathlib import PureWindowsPath

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
                               QPushButton, QScrollArea, QSizePolicy, QSpinBox, QSplitter,
                               QVBoxLayout, QWidget)

from .. import config
from ..bluefors import BlueforsClient
from ..disks import Disk, disk_for_path, find_disk, format_bytes, list_disks, move_to_disk
from ..zurich.driver import ZurichUHF
from ..zurich.pll import (DEMOD_INPUTS, FIELD_BY_NODE, HIGH_RATE, OUTPUT_OSC_FREQUENCY,
                          PID_FIELDS, PllRecorder, RecordConfig, RecorderEvents, RecordingPlan,
                          apply_pid, bw_to_tc, format_rate, format_si, is_supported_rate,
                          nearest_rate, parse_si, pid_changes, read_clockbase, read_pid,
                          read_pid_indicators, set_demod_rate, supported_rates, tc_to_bw)
from . import theme
from .widgets import Card, CountBox, Lamp, number_box
from .zurich_panel import INSTALL_HINT, CoreFactory, _combo, default_core_factory

log = logging.getLogger(__name__)

#: Units of the setpoint (by PID input) and of center / limits (by PID output).
SETPOINT_UNITS = {0: "V", 1: "V", 2: "V", 3: "deg", 4: "V", 5: "V", 6: "", 7: ""}
OUTPUT_UNITS = {0: "V", 1: "V", 2: "Hz", 3: "deg", 5: "V", 7: "V"}
PLOT_WINDOWS = (("10 min", 600.0), ("1 h", 3600.0), ("6 h", 21600.0), ("24 h", 86400.0),
                ("All", math.inf))
MAX_PLOT_POINTS = 200_000
#: Digits shown (LabOne style); the exact device value is kept unless the text is edited.
FIELD_DIGITS = {"center": 10, "limitlower": 10, "limitupper": 10, "demod/timeconstant": 4,
                "rate": 4, "stream/rate": 4}
CHANGED_STYLE = f"color: {theme.AMBER}; font-weight: 600;"


# =========================================================================== small widgets
class SiEdit(QLineEdit):
    """Number entry in LabOne style (``499.6m``, ``64.10601568M``, ``-25k``, ``1e3``).

    Keeps the exact value it was given: reading back a value that was only displayed
    (rounded) does not change it, so unchanged settings are never rewritten.
    """

    def __init__(self, digits: int = 10, parent: QWidget | None = None):
        super().__init__(parent)
        self.digits = digits
        self._value: float | None = None
        self._shown = ""
        self.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.textChanged.connect(self._check)

    def set_value(self, value: float | None) -> None:
        self._value = None if value is None else float(value)
        self._shown = "" if value is None else format_si(value, self.digits)
        self.setText(self._shown)

    def edited(self) -> bool:
        return self.text().strip() != self._shown

    def value(self) -> float | None:
        """The value (``ValueError`` if the text cannot be read)."""
        if not self.edited():
            return self._value
        return parse_si(self.text())

    def _check(self) -> None:
        try:
            self.value()
            self.setStyleSheet("")
        except ValueError:
            self.setStyleSheet(f"color: {theme.RED};")


class RateCombo(QComboBox):
    """Demodulator rate: type a number (``13.41``, ``1.717k``) or pick a supported rate.

    A typed rate the UHF does not have selects the nearest one and opens the list, with a
    note in :attr:`note`.
    """

    rate_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.NoInsert)
        self.setMaxVisibleItems(20)
        self.note = QLabel("", objectName="metricLabel", wordWrap=True)
        self.note.setVisible(False)
        self.clockbase = 1.8e9
        self._fill()
        self.lineEdit().editingFinished.connect(self.check_typed)
        self.activated.connect(lambda _i: self._picked())

    def _set_note(self, text: str) -> None:
        self.note.setText(text)
        self.note.setVisible(bool(text))

    def _fill(self) -> None:
        self.blockSignals(True)
        self.clear()
        for r in supported_rates(self.clockbase):
            self.addItem(format_rate(r), r)
        self.blockSignals(False)

    def set_clockbase(self, clockbase: float) -> None:
        if clockbase > 0 and clockbase != self.clockbase:
            current = self.rate()
            self.clockbase = clockbase
            self._fill()
            if current:
                self.set_rate(current)

    def index_of(self, rate: float) -> int:
        rates = [self.itemData(i) for i in range(self.count())]
        return int(np.argmin([abs(math.log(r / rate)) for r in rates]))

    def set_rate(self, rate: float) -> None:
        self.setCurrentIndex(self.index_of(nearest_rate(rate, self.clockbase)))
        self._set_note("")
        self.note.setStyleSheet("")

    def rate(self) -> float | None:
        """The selected rate, if the text is one the UHF supports."""
        try:
            typed = parse_si(self.currentText())
        except ValueError:
            return None
        if not is_supported_rate(typed, self.clockbase):
            return None
        return nearest_rate(typed, self.clockbase)

    def _picked(self) -> None:
        self._set_note("")
        self.note.setStyleSheet("")
        if self.rate():
            self.rate_changed.emit(self.rate())

    def check_typed(self) -> bool:
        """Normalise a typed rate; ``False`` (and the list opened) if it is not supported."""
        text = self.currentText()
        try:
            typed = parse_si(text)
            nearest = nearest_rate(typed, self.clockbase)
        except ValueError:
            self._set_note(f"Cannot read {text!r} as a rate. Pick one from the list.")
            self.note.setStyleSheet(f"color: {theme.RED};")
            QTimer.singleShot(0, self.showPopup)
            return False
        self.setCurrentIndex(self.index_of(nearest))
        if is_supported_rate(typed, self.clockbase):
            self._set_note("")
            self.note.setStyleSheet("")
            self.rate_changed.emit(nearest)
            return True
        self._set_note(f"The UHF cannot stream at {format_si(typed)} Sa/s; it streams at "
                          f"1.8 GHz / 2^k. Nearest: {format_rate(nearest)} (selected). "
                          f"Pick another from the list if needed.")
        self.note.setStyleSheet(f"color: {theme.AMBER};")
        QTimer.singleShot(0, self.showPopup)
        self.rate_changed.emit(nearest)
        return False


# =========================================================================== thread bridge
class _Bridge(QObject, RecorderEvents):
    log_line = Signal(str)
    stats = Signal(object)
    data = Signal(object, object, object)
    file = Signal(str)
    folder = Signal(str)
    finished = Signal(str, str)

    def on_folder(self, folder):
        self.folder.emit(str(folder))

    def on_log(self, message):
        self.log_line.emit(message)

    def on_stats(self, stats):
        self.stats.emit(dict(stats))

    def on_data(self, t, freq, amp):
        self.data.emit(t, freq, amp)

    def on_file(self, path):
        self.file.emit(str(path))

    def on_finished(self, outcome, message):
        self.finished.emit(outcome, message)


# =========================================================================== the tab
class PllPanel(QWidget):
    """PID/PLL settings of a Zurich UHF and long demodulator recordings to CSV."""

    def __init__(self, *, simulate: bool = False, data_dir: Path | str = "UHF_PLL_data",
                 core_factory: CoreFactory = default_core_factory,
                 bluefors_factory: Callable[[], BlueforsClient] | None = None,
                 disk_lister: Callable[[], list[Disk]] = list_disks,
                 parent: QWidget | None = None):
        """``disk_lister``: the connected disks (tests pass a stand-in)."""
        super().__init__(parent)
        self.setObjectName("central")
        self.disk_lister = disk_lister
        self.disks: list[Disk] = []
        self._disk_serial = ""  # volume serial of the save folder's disk (follows its letter)
        self._default_dir = Path(data_dir)
        self.core_factory = core_factory
        self.bluefors_factory = bluefors_factory or (
            lambda: BlueforsClient(config.BLUEFORS_BASE_URL))
        self.driver: ZurichUHF | None = None
        self.recorder: PllRecorder | None = None
        self._core = None
        self._connect_args: dict = {}
        self._device_pid: dict = {}  # PID settings as last read from the device
        self._monitor_error = False
        self._awake = False
        self._t = np.empty(0)
        self._f = np.empty(0)
        self._a = np.empty(0)
        self._f_ref: float | None = None
        self.bridge = _Bridge()
        self.bridge.log_line.connect(self._log)
        self.bridge.stats.connect(self._on_stats)
        self.bridge.data.connect(self._on_data)
        self.bridge.finished.connect(self._on_finished)
        self.bridge.folder.connect(self._on_fallback)

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        root.addWidget(self._build_sidebar(simulate, Path(data_dir)))
        root.addWidget(self._build_content(), 1)

        self.monitor_timer = QTimer(self)
        self.monitor_timer.setInterval(1000)
        self.monitor_timer.timeout.connect(self.update_indicators)
        self.plot_timer = QTimer(self)
        self.plot_timer.setInterval(1000)
        self.plot_timer.timeout.connect(self._replot)
        # New disks show up in the list without pressing Refresh (only while idle and shown).
        self.disk_timer = QTimer(self)
        self.disk_timer.setInterval(10_000)
        self.disk_timer.timeout.connect(lambda: self.refresh_disks(quiet=True)
                                        if self.isVisible() and not self.is_running else None)
        self.disk_timer.start()
        self.refresh_disks(quiet=True)
        self._update_estimate()
        self._update_controls()

    # ------------------------------------------------------------------ UI
    def _build_sidebar(self, simulate: bool, data_dir: Path) -> QWidget:
        side = QWidget()
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(12)

        conn = Card("LabOne connection")
        form = QFormLayout()
        self.host_edit = QLineEdit("localhost")
        self.port_box = CountBox(8004, 1, 65535)
        self.api_combo = _combo((6, 5, 4), 6)
        self.interface_combo = _combo(("USB", "Auto", "1GbE", "PCIe"), "USB")
        self.device_combo = _combo(["Auto"], "Auto", editable=True)
        self.device_combo.setToolTip("Device ID (e.g. DEV2576). Auto: the first UHF found.")
        self.find_button = QPushButton("Find")
        self.find_button.clicked.connect(self.find_devices)
        dev_row = QHBoxLayout()
        dev_row.addWidget(self.device_combo, 1)
        dev_row.addWidget(self.find_button)
        form.addRow("Host", self.host_edit)
        form.addRow("Port", self.port_box)
        form.addRow("API level", self.api_combo)
        form.addRow("Interface", self.interface_combo)
        form.addRow("Device", dev_row)
        conn.body.addLayout(form)
        self.simulate_check = QCheckBox("Simulate LabOne + UHF")
        self.simulate_check.setChecked(simulate)
        conn.body.addWidget(self.simulate_check)
        self.connect_button = QPushButton("Connect", objectName="connect")
        self.connect_button.clicked.connect(self.connect_device)
        self.disconnect_button = QPushButton("Disconnect")
        self.disconnect_button.clicked.connect(self.disconnect_device)
        row = QHBoxLayout()
        row.addWidget(self.connect_button)
        row.addWidget(self.disconnect_button)
        conn.body.addLayout(row)
        self.connected_lamp = Lamp("Connected")
        conn.body.addWidget(self.connected_lamp)
        self.idn_label = QLabel(f"zhinst: {ZurichUHF.zhinst_package_version()}",
                                objectName="metricLabel", wordWrap=True)
        conn.body.addWidget(self.idn_label)
        lay.addWidget(conn)

        rec = Card("Recording")
        rform = QFormLayout()
        self.demod_combo = _combo(range(1, 9), 4)
        self.demod_combo.setToolTip("Demodulator to record. Read from LabOne sets it to the one "
                                    "the PID reads.")
        rform.addRow("Demodulator", self.demod_combo)
        self.rate_combo = RateCombo()
        self.rate_combo.set_rate(1.8e9 / 2 ** 27)
        self.rate_combo.setToolTip(
            "Demodulator rate (Sa/s): the samples per second written to the CSV. The UHF "
            "streams at 1.8 GHz / 2^k only; type a value (13.41, 1.717k) or pick one.")
        self.rate_combo.rate_changed.connect(lambda _r: self._update_estimate())
        self.rate_combo.rate_changed.connect(lambda _r: self._sync_disk_combo())
        rform.addRow("Rate", self.rate_combo)
        rec.body.addLayout(rform)
        rec.body.addWidget(self.rate_combo.note)
        self.device_rate_label = QLabel("On the device: —", objectName="metricLabel")
        rec.body.addWidget(self.device_rate_label)
        self.set_rate_check = QCheckBox("Set this rate on the demodulator at Start")
        self.set_rate_check.setChecked(True)
        self.set_rate_check.setToolTip("Off: record at whatever rate LabOne has")
        rec.body.addWidget(self.set_rate_check)
        fform = QFormLayout()
        self.rollover_box = number_box(1.0, 0.01, 720, 2, "h")
        self.rollover_box.setToolTip("Start a new CSV after this much data")
        self.rollover_rows_box = CountBox(1_000_000, 1000, 1e9)
        self.rollover_rows_box.setToolTip("…or after this many rows, whichever comes first.\n"
                                          "Excel opens at most 1,048,576 rows.")
        for w in (self.rollover_box, self.rollover_rows_box):
            w.valueChanged.connect(lambda *_: self._update_estimate())
        fform.addRow("New file every", self.rollover_box)
        fform.addRow("or every (rows)", self.rollover_rows_box)
        stop_row = QHBoxLayout()
        self.stop_after_check = QCheckBox("Stop after")
        self.stop_after_check.toggled.connect(lambda *_: self._update_controls())
        self.stop_after_box = number_box(30, 0.001, 3650, 3, "days")
        stop_row.addWidget(self.stop_after_check)
        stop_row.addWidget(self.stop_after_box, 1)
        fform.addRow(stop_row)
        rec.body.addLayout(fform)
        self.estimate_label = QLabel("", objectName="metricLabel", wordWrap=True)
        rec.body.addWidget(self.estimate_label)
        lay.addWidget(rec)

        save = Card("Data")
        self.disk_combo = QComboBox()
        self.disk_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.disk_combo.setMinimumContentsLength(12)
        self.disk_combo.view().setMinimumWidth(460)  # the list shows the full names
        self.disk_combo.setToolTip("Disk to write to. External (USB) disks are listed first.\n"
                                   "Choosing one puts the save folder on it.")
        self.disk_combo.activated.connect(lambda _i: self.choose_disk())
        self.refresh_disks_button = QPushButton("⟳")
        self.refresh_disks_button.setFixedWidth(34)
        self.refresh_disks_button.setToolTip("Look for disks again (e.g. after plugging one in)")
        self.refresh_disks_button.clicked.connect(lambda: self.refresh_disks())
        row = QHBoxLayout()
        row.addWidget(self.disk_combo, 1)
        row.addWidget(self.refresh_disks_button)
        save.body.addWidget(QLabel("Disk", objectName="metricLabel"))
        save.body.addLayout(row)
        self.data_dir_edit = QLineEdit(str(data_dir))
        self.data_dir_edit.textChanged.connect(lambda *_: self._sync_disk_combo())
        self.browse_button = QPushButton("…")
        self.browse_button.setFixedWidth(34)
        self.browse_button.clicked.connect(self.choose_data_dir)
        row = QHBoxLayout()
        row.addWidget(self.data_dir_edit, 1)
        row.addWidget(self.browse_button)
        save.body.addWidget(QLabel("Save folder (one PLL_<run> folder per run inside)",
                                   objectName="metricLabel", wordWrap=True))
        save.body.addLayout(row)
        self.disk_label = QLabel("", objectName="metricLabel", wordWrap=True)
        save.body.addWidget(self.disk_label)
        self.fallback_check = QCheckBox("If the disk is unplugged or fails, continue in:")
        self.fallback_check.setChecked(True)
        self.fallback_check.setToolTip(
            "Keeps a long recording going when an external disk disappears, fills up or "
            "stops taking data: the run folder is recreated here and the data continues "
            "in a new file. Off: the recording stops.")
        self.fallback_check.toggled.connect(lambda *_: self._update_controls())
        self.fallback_edit = QLineEdit(str(data_dir))
        self.fallback_edit.setToolTip("A folder on another disk, normally the PC's own")
        self.fallback_button = QPushButton("…")
        self.fallback_button.setFixedWidth(34)
        self.fallback_button.clicked.connect(self.choose_fallback_dir)
        save.body.addWidget(self.fallback_check)
        row = QHBoxLayout()
        row.addWidget(self.fallback_edit, 1)
        row.addWidget(self.fallback_button)
        save.body.addLayout(row)
        sform = QFormLayout()
        self.file_text_edit = QLineEdit()
        self.file_text_edit.setPlaceholderText("added to folder and file names")
        self.operator_edit = QLineEdit()
        self.operator_edit.setPlaceholderText("saved in the metadata")
        sform.addRow("File text", self.file_text_edit)
        sform.addRow("Data taken by", self.operator_edit)
        save.body.addLayout(sform)
        brow = QHBoxLayout()
        self.bluefors_check = QCheckBox("Log Bluefors temperatures every")
        self.bluefors_check.setChecked(True)
        self.bluefors_check.setToolTip("Bluefors URL as on the ZNB tab. C5 and C6 go in the "
                                       "C5/C6_Temperature_K columns of every row (latest "
                                       "reading); all channels go in each file's metadata and "
                                       "in <run>_temperatures.csv")
        self.bluefors_check.toggled.connect(lambda *_: self._update_controls())
        self.temp_interval_box = number_box(60, 5, 3600, 0, "s")
        brow.addWidget(self.bluefors_check)
        brow.addWidget(self.temp_interval_box, 1)
        save.body.addLayout(brow)
        self.awake_check = QCheckBox("Keep the PC awake while recording")
        self.awake_check.setChecked(True)
        self.awake_check.setToolTip("Stops Windows from sleeping (which would end the "
                                    "recording); the screen may still turn off")
        save.body.addWidget(self.awake_check)
        lay.addWidget(save)

        self.start_button = QPushButton("Start", objectName="primary")
        self.start_button.clicked.connect(self.start_recording)
        self.stop_button = QPushButton("Stop", objectName="danger")
        self.stop_button.clicked.connect(self.stop_recording)
        row = QHBoxLayout()
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        lay.addLayout(row)
        self.new_file_button = QPushButton("New file now")
        self.new_file_button.setToolTip("Close the current CSV and continue in a new one")
        self.new_file_button.clicked.connect(lambda: self.new_file("requested from the app"))
        self.open_folder_button = QPushButton("Open folder")
        self.open_folder_button.clicked.connect(self.open_data_dir)
        row = QHBoxLayout()
        row.addWidget(self.new_file_button)
        row.addWidget(self.open_folder_button)
        lay.addLayout(row)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(340)
        return scroll

    def _build_pid_card(self) -> QWidget:
        card = Card("PID / PLL")
        top = QHBoxLayout()
        self.pid_combo = _combo(range(1, 5), 1)
        self.pid_combo.setToolTip("Which of the UHF's four PIDs")
        self.pid_combo.currentIndexChanged.connect(lambda *_: self.read_from_labone(quiet=True))
        self.read_button = QPushButton("Read from LabOne")
        self.read_button.setToolTip("Load this PID's settings, and the rate of the demodulator "
                                    "it reads, from the instrument")
        self.read_button.clicked.connect(lambda: self.read_from_labone())
        self.apply_button = QPushButton("Apply to LabOne")
        self.apply_button.setToolTip("Write the settings changed here (amber) to the instrument")
        self.apply_button.clicked.connect(lambda: self.apply_to_labone())
        top.addWidget(QLabel("PID", objectName="metricLabel"))
        top.addWidget(self.pid_combo)
        top.addStretch(1)
        top.addWidget(self.read_button)
        top.addWidget(self.apply_button)
        card.body.addLayout(top)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        self.pid_widgets: dict[str, QWidget] = {}
        self.pid_labels: dict[str, QLabel] = {}
        self.unit_labels: dict[str, QLabel] = {}
        sections = {"enable": "Loop", "input": "Input", "output": "Output", "p": "Controller",
                    "rate": "Rate / streaming"}
        row = 0
        for f in PID_FIELDS:
            if f.node in sections:
                head = QLabel(sections[f.node].upper(), objectName="cardTitle")
                grid.addWidget(head, row, 0, 1, 3)
                row += 1
            label = QLabel(f.label)
            if f.tip:
                label.setToolTip(f.tip)
            w = self._make_field(f)
            unit = QLabel("", objectName="metricLabel")
            self.pid_widgets[f.node], self.pid_labels[f.node] = w, label
            self.unit_labels[f.node] = unit
            grid.addWidget(label, row, 0)
            grid.addWidget(w, row, 1)
            grid.addWidget(unit, row, 2)
            row += 1
        # The filter is shown as a bandwidth, like LabOne.
        self.pid_labels["demod/timeconstant"].setText("Filter BW")
        self.unit_labels["demod/timeconstant"].setText("Hz")
        self.unit_labels["dlimittimeconstant"].setText("s")
        self.unit_labels["rate"].setText("Hz")
        self.unit_labels["stream/rate"].setText("Sa/s")
        self.unit_labels["p"].setText("/unit")
        grid.setColumnStretch(1, 1)
        card.body.addLayout(grid)

        ind = Card("PID indicators")
        igrid = QGridLayout()
        self.locked_lamp = Lamp("PLL locked", on_color=theme.GREEN, off_color=theme.RED)
        igrid.addWidget(self.locked_lamp, 0, 0, 1, 2)
        self.indicator_labels: dict[str, QLabel] = {}
        for i, (node, text) in enumerate((("error", "Error"), ("shift", "Shift"),
                                          ("value", "Value"),
                                          ("stream/effectiverate", "Stream rate"))):
            value = QLabel("—")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.indicator_labels[node] = value
            igrid.addWidget(QLabel(text, objectName="metricLabel"), i + 1, 0)
            igrid.addWidget(value, i + 1, 1)
        ind.body.addLayout(igrid)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.addWidget(card)
        lay.addWidget(ind)
        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidget(body)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(400)
        scroll.setMaximumWidth(460)
        return scroll

    def _make_field(self, f) -> QWidget:
        if f.kind == "bool":
            w = QCheckBox()
            w.toggled.connect(lambda *_: self._mark_changes())
        elif f.kind == "enum":
            w = QComboBox()
            for value, text in f.options:
                w.addItem(text, value)
            w.currentIndexChanged.connect(lambda *_: self._on_enum_changed())
        elif f.kind == "int":
            w = QSpinBox()
            w.setRange(1, 1023) if not f.one_based else w.setRange(1, 8)
            w.valueChanged.connect(lambda *_: self._mark_changes())
        else:
            w = SiEdit(FIELD_DIGITS.get(f.node, 7))
            w.textChanged.connect(lambda *_: self._mark_changes())
        w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        w.setMinimumWidth(130)
        return w

    def _build_content(self) -> QWidget:
        pid = self._build_pid_card()

        plot_body = QWidget()
        pl = QVBoxLayout(plot_body)
        pl.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        self.plot_title = QLabel("No data yet", objectName="metricLabel")
        self.window_combo = _combo([w for w, _ in PLOT_WINDOWS], "1 h")
        self.window_combo.currentTextChanged.connect(lambda *_: self._replot())
        self.clear_plot_button = QPushButton("Clear plot")
        self.clear_plot_button.clicked.connect(self.clear_plot)
        head.addWidget(self.plot_title, 1)
        head.addWidget(QLabel("Show", objectName="metricLabel"))
        head.addWidget(self.window_combo)
        head.addWidget(self.clear_plot_button)
        pl.addLayout(head)
        self.graphics = pg.GraphicsLayoutWidget()
        self.freq_plot = self.graphics.addPlot(row=0, col=0)
        self.amp_plot = self.graphics.addPlot(row=1, col=0)
        self.amp_plot.setXLink(self.freq_plot)
        for p in (self.freq_plot, self.amp_plot):
            p.showGrid(x=True, y=True, alpha=0.15)
            p.setClipToView(True)
            p.setDownsampling(auto=True, mode="peak")
        self.freq_plot.setLabel("left", "Frequency − ref (Hz)")
        self.amp_plot.setLabel("left", "Amplitude R (V)")
        self.amp_plot.getAxis("left").enableAutoSIPrefix(True)
        self.freq_curve = self.freq_plot.plot(pen=pg.mkPen(theme.ACCENT, width=1.2))
        self.amp_curve = self.amp_plot.plot(pen=pg.mkPen(theme.GREEN, width=1.2))
        pl.addWidget(self.graphics, 1)

        stats = Card("Run")
        sgrid = QGridLayout()
        sgrid.setHorizontalSpacing(14)
        self.stat_labels: dict[str, QLabel] = {}
        keys = ("Status", "Elapsed", "Samples", "Effective rate", "Files", "Data written",
                "Missing samples", "Reconnects", "PLL unlocked", "Disk free", "Last f",
                "Last R")
        for i, key in enumerate(keys):
            value = QLabel("—")
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            self.stat_labels[key] = value
            r, c = divmod(i, 6)
            sgrid.addWidget(QLabel(key, objectName="metricLabel"), r * 2, c)
            sgrid.addWidget(value, r * 2 + 1, c)
        stats.body.addLayout(sgrid)
        self.file_label = QLabel("", objectName="metricLabel", wordWrap=True)
        self.file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        stats.body.addWidget(self.file_label)
        pl.addWidget(stats)

        right = QSplitter(Qt.Horizontal)
        right.addWidget(pid)
        right.addWidget(plot_body)
        right.setStretchFactor(0, 2)
        right.setStretchFactor(1, 5)
        right.setChildrenCollapsible(False)

        log_card = Card("Log")
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.save_log_button = QPushButton("Save log")
        self.save_log_button.clicked.connect(lambda: self.save_log())
        self.clear_log_button = QPushButton("Clear")
        self.clear_log_button.clicked.connect(lambda: self.log_view.clear())
        buttons.addWidget(self.save_log_button)
        buttons.addWidget(self.clear_log_button)
        log_card.body.addLayout(buttons)
        self.log_view = QPlainTextEdit(readOnly=True)
        self.log_view.setMaximumBlockCount(5000)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        self.log_view.setFont(mono)
        log_card.body.addWidget(self.log_view, 1)

        split = QSplitter(Qt.Vertical)
        split.addWidget(right)
        split.addWidget(log_card)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        return split

    # ------------------------------------------------------------------ state
    @property
    def is_running(self) -> bool:
        return self.recorder is not None

    @property
    def is_connected(self) -> bool:
        return self.driver is not None and self.driver.connected

    @property
    def pid_index(self) -> int:
        return self.pid_combo.currentIndex()

    def _update_controls(self) -> None:
        running, connected = self.is_running, self.is_connected
        idle = not running
        for w in (self.host_edit, self.port_box, self.api_combo, self.interface_combo,
                  self.device_combo, self.find_button, self.simulate_check):
            w.setEnabled(idle and not connected)
        self.connect_button.setEnabled(idle and not connected)
        self.disconnect_button.setEnabled(idle and connected)
        self.start_button.setEnabled(idle and connected)
        self.stop_button.setEnabled(running)
        self.new_file_button.setEnabled(running)
        for w in (self.demod_combo, self.rate_combo, self.set_rate_check, self.rollover_box,
                  self.rollover_rows_box, self.stop_after_check, self.data_dir_edit,
                  self.browse_button, self.file_text_edit, self.operator_edit,
                  self.bluefors_check, self.awake_check, self.pid_combo, self.disk_combo,
                  self.refresh_disks_button, self.fallback_check):
            w.setEnabled(idle)
        for w in (self.fallback_edit, self.fallback_button):
            w.setEnabled(idle and self.fallback_check.isChecked())
        self.stop_after_box.setEnabled(idle and self.stop_after_check.isChecked())
        self.temp_interval_box.setEnabled(idle and self.bluefors_check.isChecked())
        self.read_button.setEnabled(connected)
        self.apply_button.setEnabled(connected)

    def _update_estimate(self) -> None:
        rate = self.rate_combo.rate()
        if not rate:
            self.estimate_label.setText("")
            return
        plan = RecordingPlan(rate, int(self.rollover_rows_box.value()),
                             self.rollover_box.value() * 3600)
        per_file = plan.file_seconds
        text = (f"≈ {plan.mb_per_hour:.3g} MB/h, {plan.gb_per_day:.3g} GB/day; "
                f"each file ≈ {per_file / 3600:.3g} h, "
                f"{min(plan.rows_per_file, rate * plan.seconds_per_file):,.0f} rows.")
        if rate > HIGH_RATE:
            text += " High rate: make sure the disk keeps up."
        self.estimate_label.setText(text)

    def record_config(self) -> RecordConfig:
        rate = None
        if self.set_rate_check.isChecked():
            self.rate_combo.check_typed()
            rate = self.rate_combo.rate()
            if rate is None:
                raise ValueError("Choose a demodulator rate from the list.")
        return RecordConfig(
            demod=self.demod_combo.currentIndex(), pid=self.pid_index, rate=rate,
            data_dir=Path(self.data_dir_edit.text().strip() or "UHF_PLL_data"),
            file_text=self.file_text_edit.text().strip(),
            operator=self.operator_edit.text().strip(),
            rollover_s=self.rollover_box.value() * 3600,
            rollover_rows=int(self.rollover_rows_box.value()),
            duration_s=(self.stop_after_box.value() * 86400
                        if self.stop_after_check.isChecked() else None),
            temperature_interval_s=self.temp_interval_box.value(),
            fallback_dir=(Path(self.fallback_edit.text().strip() or self._default_dir)
                          if self.fallback_check.isChecked() else None),
            host=self._connect_args.get("host", "localhost"),
            port=self._connect_args.get("port", 8004))

    # ------------------------------------------------------------------ connection
    def _shared_core(self):
        if self._core is None or not self.simulate_check.isChecked():
            self._core = self.core_factory(self.simulate_check.isChecked())
        return self._core

    @staticmethod
    def _explain(exc: Exception) -> str:
        text = str(exc)
        if "zhinst" in text and ("Import" in text or "install" in text.lower()):
            return INSTALL_HINT
        return text

    def find_devices(self) -> None:
        try:
            devices = ZurichUHF.discover_devices(core=self._shared_core())
        except Exception as exc:
            self._log(self._explain(exc))
            return
        current = self.device_combo.currentText()
        self.device_combo.clear()
        self.device_combo.addItems(["Auto"] + [d["label"] for d in devices])
        self.device_combo.setCurrentText(current or "Auto")
        self._log(f"Found {len(devices)} device(s): "
                  + (", ".join(d["label"] for d in devices) or "none"))

    def _new_driver(self) -> ZurichUHF:
        """A connected driver on a session of its own (the recorder gets one too)."""
        d = ZurichUHF(core=self._core)
        d.connect(self._connect_args["device"], host=self._connect_args["host"],
                  port=self._connect_args["port"], api_level=self._connect_args["api_level"],
                  interface=self._connect_args["interface"])
        return d

    def connect_device(self) -> None:
        if self.is_running:
            return
        self.disconnect_device()
        self._core = None
        self._shared_core()
        device = self.device_combo.currentText().strip()
        self._connect_args = dict(
            device="" if device.lower() == "auto" else ZurichUHF.label_to_device_id(device),
            host=self.host_edit.text().strip() or "localhost", port=int(self.port_box.value()),
            api_level=int(self.api_combo.currentText()),
            interface=self.interface_combo.currentText())
        self.setCursor(Qt.WaitCursor)
        try:
            self.driver = self._new_driver()
        except Exception as exc:
            self.driver = None
            self.connected_lamp.set_on(False)
            self._log(f"Connection failed: {self._explain(exc)}")
            return
        finally:
            self.unsetCursor()
        self._connect_args["device"] = self.driver.device
        idn = " ".join(self.driver.idn().split())
        self.device_combo.setCurrentText(self.driver.device)
        self.connected_lamp.set_on(True)
        self.idn_label.setText(f"{idn}  ·  simulated" if self.simulate_check.isChecked()
                               else f"{idn}  ·  zhinst {ZurichUHF.zhinst_package_version()}")
        self._log(f"Connected to {self.driver.device}: {idn}")
        if "PID" not in idn.upper() and not self.simulate_check.isChecked():
            self._log("Warning: the PID option is not listed for this device.")
        self.rate_combo.set_clockbase(read_clockbase(self.driver))
        self._monitor_error = False
        self.read_from_labone(quiet=True)
        self.monitor_timer.start()
        self._update_controls()

    def disconnect_device(self) -> None:
        if self.is_running or self.driver is None:
            return
        self.monitor_timer.stop()
        self.driver.disconnect()
        self.driver = None
        self.connected_lamp.set_on(False)
        self._log("Disconnected")
        self._update_controls()

    # ------------------------------------------------------------------ PID settings
    def _show_pid(self, values: dict) -> None:
        """Fill the form with device values (they become the reference for changes)."""
        self._device_pid = dict(values)
        for f in PID_FIELDS:
            w, v = self.pid_widgets[f.node], values.get(f.node)
            w.blockSignals(True)
            try:
                if v is None:
                    w.setEnabled(False)
                    continue
                w.setEnabled(True)
                if f.kind == "bool":
                    w.setChecked(bool(v))
                elif f.kind == "enum":
                    i = w.findData(int(v))
                    if i < 0:
                        w.addItem(str(v), int(v))
                        i = w.count() - 1
                    w.setCurrentIndex(i)
                elif f.kind == "int":
                    w.setValue(int(v) + (1 if f.one_based else 0))
                elif f.node == "demod/timeconstant":
                    w.set_value(tc_to_bw(float(v), int(values.get("demod/order") or 1)))
                else:
                    w.set_value(float(v))
            finally:
                w.blockSignals(False)
        self._update_units()
        self._mark_changes()

    def form_values(self) -> dict:
        """The PID settings as entered (``ValueError`` names an unreadable field)."""
        out: dict = {}
        for f in PID_FIELDS:
            w = self.pid_widgets[f.node]
            if not w.isEnabled() and f.node in self._device_pid:
                continue  # a node the device does not have
            if f.kind == "bool":
                out[f.node] = int(w.isChecked())
            elif f.kind == "enum":
                out[f.node] = int(w.currentData())
            elif f.kind == "int":
                out[f.node] = w.value() - (1 if f.one_based else 0)
            else:
                try:
                    value = w.value()
                except ValueError:
                    raise ValueError(f"Cannot read {self.pid_labels[f.node].text()}: "
                                     f"{w.text()!r}.") from None
                if f.node == "demod/timeconstant":
                    order = int(self.pid_widgets["demod/order"].currentData())
                    old_tc = self._device_pid.get(f.node)
                    if not w.edited() and old_tc is not None:
                        value = old_tc  # unchanged bandwidth: keep the exact time constant
                    elif value is not None:
                        if not value > 0:
                            raise ValueError("The filter bandwidth must be more than 0.")
                        value = bw_to_tc(value, order)
                out[f.node] = value
        return out

    def _on_enum_changed(self) -> None:
        # A new filter order with an untouched bandwidth keeps the time constant (as written).
        w = self.pid_widgets["demod/timeconstant"]
        tc = self._device_pid.get("demod/timeconstant")
        if not w.edited() and tc:
            order = int(self.pid_widgets["demod/order"].currentData())
            w.blockSignals(True)
            w.set_value(tc_to_bw(tc, order))
            w.blockSignals(False)
        self._update_units()
        self._mark_changes()

    def _update_units(self) -> None:
        inp = self.pid_widgets["input"].currentData()
        out = self.pid_widgets["output"].currentData()
        self.unit_labels["setpoint"].setText(SETPOINT_UNITS.get(inp, ""))
        for node in ("center", "limitlower", "limitupper"):
            self.unit_labels[node].setText(OUTPUT_UNITS.get(out, ""))
        self.pid_labels["inputchannel"].setText(
            "Input demod" if inp in DEMOD_INPUTS else "Input channel")
        self.pid_labels["outputchannel"].setText(
            "Oscillator" if out == OUTPUT_OSC_FREQUENCY else "Output channel")

    def changes(self) -> list:
        """``(field, device value, form value)`` for every setting edited here."""
        if not self._device_pid:
            return []
        try:
            return pid_changes(self._device_pid, self.form_values())
        except ValueError:
            return []

    def _mark_changes(self) -> None:
        changed = {f.node for f, *_ in self.changes()}
        for node, label in self.pid_labels.items():
            label.setStyleSheet(CHANGED_STYLE if node in changed else "")
        n = len(changed)
        self.apply_button.setText(f"Apply to LabOne ({n})" if n else "Apply to LabOne")

    def read_from_labone(self, quiet: bool = False) -> bool:
        """Load the PID settings and the rate of the demodulator it reads."""
        if not self.is_connected:
            return False
        try:
            values = read_pid(self.driver, self.pid_index)
        except Exception as exc:
            self._log(f"Could not read PID {self.pid_index + 1}: {exc}")
            return False
        self._show_pid(values)
        if not self.is_running and values.get("input") in DEMOD_INPUTS \
                and values.get("inputchannel") is not None:
            self.demod_combo.setCurrentIndex(int(values["inputchannel"]))
        rate = self._device_rate()
        if rate and not self.is_running:
            self.rate_combo.set_rate(rate)
            self._update_estimate()
        self.update_indicators()
        if not quiet:
            mode = FIELD_BY_NODE["mode"].text(values.get("mode"))
            state = "on" if values.get("enable") else "off"
            self._log(f"Read PID {self.pid_index + 1} from LabOne: {mode}, {state}; "
                      f"Demod {self.demod_combo.currentText()} at "
                      f"{format_rate(rate) if rate else '?'}.")
        return True

    def _device_rate(self) -> float | None:
        try:
            return self.driver.get_double(self.driver.node(
                f"demods/{self.demod_combo.currentIndex()}/rate"))
        except Exception:
            return None

    def apply_to_labone(self, confirm: bool = True) -> bool:
        """Write the changed PID settings (and, when idle, the rate) to the instrument."""
        if not self.is_connected:
            return False
        try:
            wanted = self.form_values()
        except ValueError as exc:
            self._warn("Cannot apply", str(exc))
            return False
        pid = self.pid_index
        try:
            current = read_pid(self.driver, pid)
        except Exception as exc:
            self._warn("Cannot apply", f"Could not read PID {pid + 1}: {exc}")
            return False
        changes = pid_changes(current, wanted)
        lines = [f"{f.label}: {f.text(old)} → {f.text(new)}" for f, old, new in changes]
        rate = None
        if not self.is_running:
            self.rate_combo.check_typed()
            rate = self.rate_combo.rate()
            device_rate = self._device_rate()
            if rate and device_rate and abs(rate - device_rate) > 1e-3 * rate:
                lines.append(f"Demod {self.demod_combo.currentText()} rate: "
                             f"{format_rate(device_rate)} → {format_rate(rate)}")
            else:
                rate = None
        if not lines:
            self._log(f"PID {pid + 1}: nothing to change.")
            self._show_pid(current)
            return False
        if confirm:
            text = (f"Write {len(lines)} change(s) to {self.driver.device}, PID {pid + 1}?\n\n"
                    + "\n".join(lines))
            if self.is_running:
                text += "\n\nThe recording continues in a new file."
            if QMessageBox.question(self, "Apply to LabOne", text) != QMessageBox.Yes:
                return False
        try:
            report = apply_pid(self.driver, pid, wanted, current)
            if rate:
                got = set_demod_rate(self.driver, self.demod_combo.currentIndex(), rate)
                self.rate_combo.set_rate(got)
        except Exception as exc:
            self._warn("Apply failed", str(exc))
            return False
        for line in lines:
            self._log(f"Applied PID {pid + 1} " + line if not line.startswith("Demod")
                      else f"Applied {line}")
        for f, asked, got in report.adjusted:
            self._log(f"Note: the device set {f.label} to {f.text(got)} (asked {f.text(asked)}).")
        self._show_pid(report.readback)
        self.update_indicators()
        if self.is_running and report.changes:
            self.new_file(f"PID {pid + 1} settings applied from the app")
        return True

    def update_indicators(self) -> None:
        """PID error / shift / value / lock and the device rate, once a second."""
        if not self.is_connected:
            return
        try:
            ind = read_pid_indicators(self.driver, self.pid_index)
            rate = self._device_rate()
        except Exception as exc:
            if not self._monitor_error:
                self._log(f"Could not read the PID indicators: {exc}")
            self._monitor_error = True
            return
        self._monitor_error = False
        mode = self._device_pid.get("mode")
        inp = self._device_pid.get("input")
        out = self._device_pid.get("output")
        units = {"error": SETPOINT_UNITS.get(inp, ""), "shift": OUTPUT_UNITS.get(out, ""),
                 "value": OUTPUT_UNITS.get(out, ""), "stream/effectiverate": "Sa/s"}
        for node, label in self.indicator_labels.items():
            v = ind.get(node)
            label.setText("—" if v is None else
                          f"{format_si(v, 10 if node == 'value' else 5)} {units[node]}")
        locked = ind.get("pll/locked")
        self.locked_lamp.set_on(bool(locked))
        self.locked_lamp.set_text(
            "PLL locked" if locked else ("PLL not locked" if mode == 1 else "Not in PLL mode"))
        self.device_rate_label.setText(
            f"On the device: {format_rate(rate)}" if rate else "On the device: —")

    # ------------------------------------------------------------------ recording
    def start_recording(self) -> None:
        if self.is_running or not self.is_connected:
            return
        if not self.check_data_disk():
            return
        try:
            cfg = self.record_config()
            recorder = PllRecorder(self._new_driver, cfg, self.bridge,
                                   bluefors=self.bluefors_factory()
                                   if self.bluefors_check.isChecked() else None)
        except ValueError as exc:
            self._warn("Cannot start", str(exc))
            return
        if self.changes():
            self._log("Note: PID changes made here but not applied are not used; the "
                      "recording uses the instrument's settings.")
        self.recorder = recorder
        self.clear_plot()
        self._log(f"Recording {recorder.run_id} started: Demod {cfg.demod + 1}"
                  + (f" at {format_rate(cfg.rate)}" if cfg.rate else " at the LabOne rate")
                  + (f" for {self.stop_after_box.value():g} days" if cfg.duration_s else
                     ", until Stop") + ".")
        self.stat_labels["Status"].setText("Starting…")
        self._keep_awake(self.awake_check.isChecked())
        recorder.start()
        self.plot_timer.start()
        self._update_controls()

    def stop_recording(self) -> None:
        if self.recorder is not None:
            self.recorder.stop()
            self.stop_button.setEnabled(False)
            self._log("Stopping…")

    def new_file(self, reason: str) -> None:
        if self.recorder is not None:
            self.recorder.request_roll(reason)

    def _on_fallback(self, folder: str) -> None:
        self.stat_labels["Status"].setText("Recording (fallback disk)")
        self.stat_labels["Status"].setStyleSheet(f"color: {theme.AMBER};")
        box = QMessageBox(QMessageBox.Warning, "Data disk failed",
                          f"Writing to the save folder failed (disk unplugged, full or "
                          f"failing). The recording continues in\n{folder}\n\nFiles written "
                          f"before are still on the other disk.", parent=self)
        box.setModal(False)  # don't hold anything up; it is there when someone looks
        box.show()
        self._fallback_box = box

    def _on_finished(self, outcome: str, message: str) -> None:
        rec, self.recorder = self.recorder, None
        self.plot_timer.stop()
        self._replot()
        self._keep_awake(False)
        text = {"complete": "Complete", "stopped": "Stopped", "error": "Error",
                "disk full": "Stopped: disk full"}.get(outcome, outcome)
        if rec is not None and rec.on_fallback:
            text += " (on the fallback disk)"
        self.stat_labels["Status"].setText(text)
        self.refresh_disks(quiet=True)
        if rec is not None:
            self._on_stats(rec.stats(), final=True)
        self._log(f"Recording finished ({outcome})." + (f" {message}" if message else ""))
        if outcome in ("error", "disk full"):
            QMessageBox.warning(self, "Recording ended",
                                f"The recording ended: {message or outcome}.")
        self._update_controls()

    def wait_for_run(self, timeout_s: float = 30.0) -> bool:
        return self.recorder is None or self.recorder.join(timeout_s)

    def _keep_awake(self, on: bool) -> None:
        """Tell Windows not to sleep while recording (``SetThreadExecutionState``)."""
        if on == self._awake:
            return
        try:
            import ctypes
            es_continuous, es_system_required = 0x80000000, 0x00000001
            flags = es_continuous | (es_system_required if on else 0)
            ctypes.windll.kernel32.SetThreadExecutionState(flags)
            self._awake = on
        except (AttributeError, OSError):
            pass

    # ------------------------------------------------------------------ display
    def _on_stats(self, s: dict, final: bool = False) -> None:
        def dur(sec: float) -> str:
            sec = int(sec)
            d, rem = divmod(sec, 86400)
            return (f"{d} d " if d else "") + f"{rem // 3600:02d}:{rem % 3600 // 60:02d}:" \
                                              f"{rem % 60:02d}"
        if not final and not s.get("on_fallback"):
            self.stat_labels["Status"].setText("Recording")
            self.stat_labels["Status"].setStyleSheet("")
        locked = s.get("locked")
        free = s.get("disk_free_gb")
        values = {
            "Elapsed": dur(s.get("elapsed_s", 0)),
            "Samples": f"{s.get('rows_total', 0):,}",
            "Effective rate": "—" if not math.isfinite(s.get("effective_rate", math.nan))
            else format_rate(s["effective_rate"]),
            "Files": str(s.get("files", 0)),
            "Data written": f"{s.get('bytes_total', 0) / 1e6:,.1f} MB",
            "Missing samples": f"{s.get('missing_total', 0):,} ({s.get('gap_events', 0)} gaps)",
            "Reconnects": str(s.get("reconnects", 0)),
            "PLL unlocked": "—" if locked is None else
            f"{'now, ' if not locked else ''}{s.get('unlock_events', 0)}×, "
            f"{s.get('unlocked_s', 0):.0f} s",
            "Disk free": "—" if free is None else f"{free:,.1f} GB",
            "Last f": "—" if not math.isfinite(s.get("last_freq", math.nan))
            else f"{format_si(s['last_freq'], 12)}Hz",
            "Last R": "—" if not math.isfinite(s.get("last_r", math.nan))
            else f"{format_si(s['last_r'], 5)}V",
        }
        for key, text in values.items():
            self.stat_labels[key].setText(text)
        if s.get("file"):
            self.file_label.setText(f"{s['file']}  ({s.get('rows_in_file', 0):,} rows)")

    def _on_data(self, t, f, a) -> None:
        t, f, a = np.asarray(t), np.asarray(f), np.asarray(a)
        if self._f_ref is None and f.size and np.isfinite(f[0]):
            self._f_ref = round(float(f[0]))
        self._t = np.concatenate([self._t, t])
        self._f = np.concatenate([self._f, f])
        self._a = np.concatenate([self._a, a])
        if self._t.size > MAX_PLOT_POINTS:  # thin out the oldest half
            half = self._t.size // 2
            keep = np.r_[np.arange(0, half, 2), np.arange(half, self._t.size)]
            self._t, self._f, self._a = self._t[keep], self._f[keep], self._a[keep]

    def clear_plot(self) -> None:
        self._t, self._f, self._a = np.empty(0), np.empty(0), np.empty(0)
        self._f_ref = None
        self._replot()

    def _replot(self) -> None:
        if not self._t.size:
            self.freq_curve.setData([], [])
            self.amp_curve.setData([], [])
            self.plot_title.setText("No data yet")
            return
        window = dict(PLOT_WINDOWS)[self.window_combo.currentText()]
        sel = self._t >= self._t[-1] - window
        t = self._t[sel]
        span = t[-1] - t[0] if t.size else 0
        unit, scale = (("h", 3600.0) if span > 7200 else ("min", 60.0) if span > 120
                       else ("s", 1.0))
        x = t / scale
        self.freq_curve.setData(x, self._f[sel] - (self._f_ref or 0.0), connect="finite")
        self.amp_curve.setData(x, self._a[sel], connect="finite")
        self.amp_plot.setLabel("bottom", f"Time ({unit})")
        self.freq_plot.setLabel("left", f"Frequency − {self._f_ref or 0:,.0f} Hz (Hz)")
        self.plot_title.setText(f"Demod {self.demod_combo.currentText()} · last "
                                f"{self.window_combo.currentText()} · {self._t.size:,} points shown "
                                f"(decimated)")

    # ------------------------------------------------------------------ misc
    # ------------------------------------------------------------------ disks
    def refresh_disks(self, quiet: bool = False) -> None:
        """List the connected disks; if the save folder's disk came back under another
        letter, move the save folder to it."""
        try:
            disks = self.disk_lister()
        except Exception as exc:
            self._log(f"Could not list the disks: {exc}")
            disks = []
        disks = sorted(disks, key=lambda d: (not d.external, d.root))  # external first
        before = {d.root for d in self.disks}
        self.disks = disks
        added = [d for d in disks if d.root not in before]
        if before:
            for d in added:
                self._log(f"Disk connected: {d.describe()}")
        here = disk_for_path(self.data_dir_edit.text(), disks)
        moved = find_disk(self._disk_serial, disks)
        if moved is not None and (here is None or here.serial != self._disk_serial):
            old = self.data_dir_edit.text()
            new = move_to_disk(old, moved)
            if new != old and not self.is_running:
                self._log(f"Disk {moved.label or moved.serial} is now {moved.letter}: save "
                          f"folder moved from {old} to {new}.")
                self.data_dir_edit.setText(new)
        self._fill_disk_combo()
        if not quiet:
            self._log("Disks: " + ("; ".join(d.describe() for d in disks) or "none found"))

    def _fill_disk_combo(self) -> None:
        self.disk_combo.blockSignals(True)
        self.disk_combo.clear()
        for d in self.disks:
            self.disk_combo.addItem(d.describe(), d.root)
            self.disk_combo.setItemData(self.disk_combo.count() - 1,
                                        f"{d.describe()}\n{d.product or ''}  serial {d.serial}",
                                        Qt.ToolTipRole)
            if d.external:
                self.disk_combo.setItemData(self.disk_combo.count() - 1, QColor(theme.ACCENT),
                                            Qt.ForegroundRole)
        self.disk_combo.blockSignals(False)
        self._sync_disk_combo()

    def current_disk(self) -> Disk | None:
        return disk_for_path(self.data_dir_edit.text(), self.disks)

    def _sync_disk_combo(self) -> None:
        """Show the save folder's disk, its free space and how long it lasts."""
        disk = self.current_disk()
        self.disk_combo.blockSignals(True)
        missing = self.disk_combo.findData("missing")
        if missing >= 0:
            self.disk_combo.removeItem(missing)
        if disk is not None:
            self.disk_combo.setCurrentIndex(self.disk_combo.findData(disk.root))
            self._disk_serial = disk.serial or self._disk_serial
        else:
            drive = PureWindowsPath(self.data_dir_edit.text().strip()).drive or "?"
            self.disk_combo.addItem(f"{drive}  not connected / network folder", "missing")
            self.disk_combo.setCurrentIndex(self.disk_combo.count() - 1)
        self.disk_combo.blockSignals(False)
        if disk is None:
            self.disk_label.setText("The save folder is not on a connected disk.")
            self.disk_label.setStyleSheet(f"color: {theme.AMBER};")
            return
        rate = self.rate_combo.rate() or 0
        text = f"{format_bytes(disk.free_bytes)} free on {disk.letter}"
        if rate and disk.free_bytes:
            plan = RecordingPlan(rate, 1, 1)
            days = disk.free_bytes / 1e9 / max(plan.gb_per_day, 1e-12)
            text += f", enough for about {days:,.0f} days at {format_rate(rate)}"
        self.disk_label.setText(text + ".")
        low = disk.free_bytes and disk.free_bytes < 10e9
        self.disk_label.setStyleSheet(f"color: {theme.AMBER};" if low else "")

    def choose_disk(self) -> None:
        """Put the save folder on the disk picked in the list: ``<disk>\\<folder name>``."""
        root = self.disk_combo.currentData()
        disk = next((d for d in self.disks if d.root == root), None)
        if disk is None:
            return
        current = self.current_disk()
        if current is not None and current.root == disk.root:
            return
        name = PureWindowsPath(self.data_dir_edit.text().strip()).name or self._default_dir.name
        self.data_dir_edit.setText(str(PureWindowsPath(disk.root, name)))
        self._disk_serial = disk.serial
        self._log(f"Saving to {disk.describe()}: {self.data_dir_edit.text()}")
        if disk.external and self.fallback_check.isChecked():
            fb = disk_for_path(self.fallback_edit.text(), self.disks)
            if fb is not None and fb.root == disk.root:
                self.fallback_edit.setText(str(self._default_dir))

    def check_data_disk(self) -> bool:
        """Before Start: the save folder's disk is there and takes a file."""
        folder = Path(self.data_dir_edit.text().strip() or self._default_dir)
        self.refresh_disks(quiet=True)
        try:
            folder.mkdir(parents=True, exist_ok=True)
            probe = folder / ".vna_ra_write_test"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
        except OSError as exc:
            self._warn("Cannot write to the save folder",
                       f"{folder}: {exc}\n\nIs the disk connected? Pick one in the Disk list.")
            return False
        disk = self.current_disk()
        fb = disk_for_path(self.fallback_edit.text(), self.disks)
        if (self.fallback_check.isChecked() and disk is not None and fb is not None
                and fb.root == disk.root):
            self._log("Note: the fallback folder is on the same disk as the save folder, so it "
                      "will not help if that disk fails.")
        return True

    def choose_fallback_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Fallback folder",
                                                self.fallback_edit.text())
        if path:
            self.fallback_edit.setText(path)

    def choose_data_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose data folder",
                                                self.data_dir_edit.text())
        if path:
            self.data_dir_edit.setText(path)

    def open_data_dir(self) -> None:
        path = (Path(self.recorder.folder) if self.recorder is not None
                else Path(self.data_dir_edit.text().strip() or "UHF_PLL_data"))
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _log(self, message: str) -> None:
        self.log_view.appendPlainText(f"{datetime.now():%H:%M:%S}  {message}")

    def save_log(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            default = (Path(self.data_dir_edit.text().strip() or "UHF_PLL_data")
                       / f"zurich_pll_log_{datetime.now():%Y%m%d-%H%M%S}.txt")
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
        return path

    def _warn(self, title: str, text: str) -> None:
        self._log(f"{title}: {text}")
        QMessageBox.warning(self, title, text)

    # ------------------------------------------------------------------ settings
    def get_state(self) -> dict:
        return {
            "host": self.host_edit.text().strip(), "port": int(self.port_box.value()),
            "api": self.api_combo.currentText(), "interface": self.interface_combo.currentText(),
            "device": self.device_combo.currentText(), "pid": self.pid_combo.currentText(),
            "demod": self.demod_combo.currentText(), "rate": self.rate_combo.rate(),
            "set_rate": self.set_rate_check.isChecked(),
            "rollover_h": self.rollover_box.value(),
            "rollover_rows": int(self.rollover_rows_box.value()),
            "stop_after": self.stop_after_check.isChecked(),
            "stop_days": self.stop_after_box.value(),
            "data_dir": self.data_dir_edit.text().strip(),
            "file_text": self.file_text_edit.text(), "operator": self.operator_edit.text(),
            "bluefors": self.bluefors_check.isChecked(),
            "temp_interval_s": self.temp_interval_box.value(),
            "awake": self.awake_check.isChecked(), "window": self.window_combo.currentText(),
            "disk_serial": self._disk_serial, "fallback": self.fallback_check.isChecked(),
            "fallback_dir": self.fallback_edit.text().strip(),
        }

    def apply_state(self, d: dict) -> None:
        try:
            self.host_edit.setText(str(d.get("host") or "localhost"))
            self.port_box.setValue(float(d.get("port", 8004)))
            for key, combo in (("api", self.api_combo), ("interface", self.interface_combo),
                               ("pid", self.pid_combo), ("demod", self.demod_combo),
                               ("window", self.window_combo)):
                if combo.findText(str(d.get(key))) >= 0:
                    combo.setCurrentText(str(d[key]))
            if d.get("device"):
                self.device_combo.setCurrentText(str(d["device"]))
            if d.get("rate"):
                self.rate_combo.set_rate(float(d["rate"]))
            for key, check in (("set_rate", self.set_rate_check),
                               ("stop_after", self.stop_after_check),
                               ("bluefors", self.bluefors_check), ("awake", self.awake_check)):
                if key in d:
                    check.setChecked(bool(d[key]))
            for key, box in (("rollover_h", self.rollover_box),
                             ("rollover_rows", self.rollover_rows_box),
                             ("stop_days", self.stop_after_box),
                             ("temp_interval_s", self.temp_interval_box)):
                if key in d:
                    box.setValue(float(d[key]))
            if d.get("data_dir"):
                self.data_dir_edit.setText(str(d["data_dir"]))
            if "fallback" in d:
                self.fallback_check.setChecked(bool(d["fallback"]))
            if d.get("fallback_dir"):
                self.fallback_edit.setText(str(d["fallback_dir"]))
            self._disk_serial = str(d.get("disk_serial") or "")
            self.refresh_disks(quiet=True)
            self.file_text_edit.setText(str(d.get("file_text") or ""))
            self.operator_edit.setText(str(d.get("operator") or ""))
        except Exception as exc:  # a bad value must not stop the app from opening
            log.warning("Could not restore some PID/PLL settings: %s", exc)
        self._update_estimate()
        self._update_controls()

    def save_state(self, settings: QSettings) -> None:
        settings.setValue("zurich_pll/state", json.dumps(self.get_state()))

    def restore_state(self, settings: QSettings) -> None:
        raw = settings.value("zurich_pll/state")
        if raw:
            try:
                self.apply_state(json.loads(raw))
            except (TypeError, ValueError) as exc:
                log.warning("Ignoring saved PID/PLL settings: %s", exc)

    def shutdown(self, timeout_s: float = 30.0) -> None:
        self.monitor_timer.stop()
        self.plot_timer.stop()
        if self.recorder is not None:
            self.recorder.stop()
            self.recorder.join(timeout_s)
            self.recorder = None
        self._keep_awake(False)
        if self.driver is not None:
            self.driver.disconnect()
            self.driver = None
