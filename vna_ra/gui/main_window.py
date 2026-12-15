"""Main application window."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Callable

import pyqtgraph as pg
from PySide6.QtCore import QObject, QSettings, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFormLayout,
                               QTabWidget,
                               QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
                               QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QScrollArea, QSizePolicy, QSplitter,
                               QVBoxLayout, QWidget)

from .. import __version__, config
from ..bluefors import BlueforsClient
from ..controller import (MAX_S_PARAMS, RunStatus, SavedSweep, SweepController, SweepSettings,
                          count_power_levels, plan_power_levels, plan_windows)
from ..data import format_dbm, read_trace_csv
from ..instrument import CompletionMode, PyVisaTransport, Transport, ZNB, list_resources
from ..simulator import SimulatedBluefors, SimulatedZNB
from . import persist, theme
from .accordion import Accordion
from .alarm import AlarmOverlay
from .sparams import SParamPanels, SParamSelector
from .temperature import TemperaturePanel
from .widgets import Card, CountBox, FrequencyBox, Lamp, Metric, number_box
from .pll_panel import PllPanel
from .zurich_panel import CoreFactory, ZurichPanel, default_core_factory
from .worker import SweepWorker

log = logging.getLogger(__name__)

TransportFactory = Callable[[str, bool], Transport]
BlueforsFactory = Callable[[str, bool], BlueforsClient]


def default_transport_factory(resource: str, simulate: bool) -> Transport:
    if simulate:
        return SimulatedZNB()
    return PyVisaTransport(resource)


def default_bluefors_factory(base_url: str, simulate: bool) -> BlueforsClient:
    if simulate:
        return BlueforsClient(base_url, fetch_json=SimulatedBluefors())
    return BlueforsClient(base_url)


class _LogEmitter(QObject):
    line = Signal(str)


class QtLogHandler(logging.Handler):
    """Forwards log records (from any thread) to a Qt signal."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.emitter = _LogEmitter()
        self.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s", "%H:%M:%S"))

    #: Loggers whose records belong to the Zurich tab's own log, not the VNA messages.
    EXCLUDE = ("vna_ra.zurich", "vna_ra.gui.zurich_panel", "vna_ra.gui.pll_panel")

    def emit(self, record: logging.LogRecord) -> None:
        if record.name.startswith(self.EXCLUDE):
            return
        try:
            self.emitter.line.emit(self.format(record))
        except RuntimeError:  # emitter already deleted during shutdown
            pass


class MainWindow(QMainWindow):
    def __init__(self, *, simulate: bool = False, resource: str | None = None,
                 data_dir: Path | str | None = None,
                 transport_factory: TransportFactory = default_transport_factory,
                 bluefors_factory: BlueforsFactory = default_bluefors_factory,
                 monitor_temperatures: bool = True,
                 temperature_poll_s: float = config.TEMPERATURE_POLL_S,
                 settings: QSettings | None = None,
                 zurich_core_factory: CoreFactory = default_core_factory):
        """``resource`` / ``data_dir`` given explicitly override the saved values.

        ``settings``: where the sidebar settings are remembered between sessions
        (``None`` = not remembered, e.g. in tests). ``zurich_core_factory`` supplies the
        LabOne API for the Zurich UHF tab (the simulator in simulate mode).
        """
        super().__init__()
        self.zurich_core_factory = zurich_core_factory
        self.settings = settings
        self.transport_factory = transport_factory
        self.bluefors_factory = bluefors_factory
        self._temperature_poll_s = temperature_poll_s
        # Bluefors source, mirrored here so the poller thread never reads widgets.
        self._bf_source = (config.BLUEFORS_BASE_URL, simulate)
        self.vna: ZNB | None = None
        self.controller: SweepController | None = None
        self._thread: QThread | None = None
        self._worker: SweepWorker | None = None
        self._history_x: list[float] = []
        self._history_y: list[float] = []

        self.setWindowTitle(f"VNA-RA  ·  ZNB sweep logger  v{__version__}")
        self.setWindowIcon(theme.app_icon())
        self.resize(1440, 980)
        self.setMinimumSize(1100, 760)

        theme.configure_pyqtgraph()
        self._build_ui(simulate, resource or config.DEFAULT_RESOURCE,
                       Path(data_dir or config.DEFAULT_DATA_DIR))
        self._install_log_handler()
        self.infinity_alarm = AlarmOverlay(self)
        if settings is not None:
            skip = {k for k, given in (("instrument/resource", resource),
                                       ("data/dir", data_dir)) if given is not None}
            persist.restore(self, settings, skip)
            self.zurich_panel.restore_state(settings)
            self.pll_panel.restore_state(settings)
            self.zurich_panel.bluefors_edit.setText(self.bluefors_edit.text())
            self.panels.set_params(self.sparam_selector.selected())
            self._bf_source = (self.bluefors_edit.text().strip() or config.BLUEFORS_BASE_URL,
                               simulate)
        self._update_controls()
        if monitor_temperatures:
            self.temperature_panel.start_monitoring()

    # ================================================================== UI construction
    def _build_ui(self, simulate: bool, resource: str, data_dir: Path) -> None:
        central = QWidget(objectName="central")
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)
        root.addWidget(self._build_sidebar(simulate, resource, data_dir))
        root.addWidget(self._build_content(), 1)

        # One tab per instrument; each keeps running while the other is shown.
        self.instrument_tabs = QTabWidget(objectName="instrumentTabs")
        self.instrument_tabs.setDocumentMode(True)
        self.instrument_tabs.addTab(central, "R&&S ZNB  ·  VNA")
        # The UHF tab logs from the same Bluefors source and its temperature plot follows
        # this tab's poller, so the fridge is polled once.
        self.zurich_panel = ZurichPanel(simulate=simulate, data_dir=data_dir.parent / "UHF_data",
                                        core_factory=self.zurich_core_factory,
                                        bluefors_factory=lambda: self.bluefors_factory(
                                            *self._bf_source),
                                        temperature_source=self.temperature_panel)
        self.instrument_tabs.addTab(self.zurich_panel, "Zurich UHF  ·  lock-in")
        self.pll_panel = PllPanel(simulate=simulate, data_dir=data_dir.parent / "UHF_PLL_data",
                                  core_factory=self.zurich_core_factory,
                                  bluefors_factory=lambda: self.bluefors_factory(
                                      *self._bf_source))
        self.instrument_tabs.addTab(self.pll_panel, "Zurich UHF  ·  PID/PLL")
        self.setCentralWidget(self.instrument_tabs)
        self.simulate_check.toggled.connect(self._on_bluefors_source_changed)
        self.bluefors_edit.editingFinished.connect(self._on_bluefors_source_changed)
        self.zurich_panel.bluefors_edit.editingFinished.connect(self._on_zurich_bluefors_edited)
        for key, index in (("Ctrl+1", 0), ("Ctrl+2", 1)):
            QShortcut(QKeySequence(key), self, activated=lambda i=index: self._show_view(i))
        self.statusBar().showMessage("Not connected")

    def _build_sidebar(self, simulate: bool, resource: str, data_dir: Path) -> QWidget:
        side = QWidget()
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(12)

        logo = QLabel()
        logo.setPixmap(theme.app_icon().pixmap(44, 44))
        title = QLabel("VNA-RA", objectName="appTitle")
        subtitle = QLabel("R&S ZNB20 sweep logger", objectName="appSubtitle")
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header = QHBoxLayout()
        header.setSpacing(10)
        header.addWidget(logo)
        header.addLayout(titles, 1)
        lay.addLayout(header)

        # --- instrument -----------------------------------------------------
        inst = Card("Instrument")
        self.resource_combo = QComboBox(editable=True)
        self.resource_combo.addItem(resource)
        self.resource_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.resource_combo.setMinimumContentsLength(12)
        self.resource_combo.setToolTip("VISA resource string of the network analyzer")
        self.scan_button = QPushButton("Scan")
        self.scan_button.setToolTip("List VISA resources")
        self.scan_button.clicked.connect(self.scan_resources)
        row = QHBoxLayout()
        row.addWidget(self.resource_combo, 1)
        row.addWidget(self.scan_button)
        inst.body.addLayout(row)

        self.simulate_check = QCheckBox("Simulate hardware (VNA + Bluefors)")
        self.simulate_check.setChecked(simulate)
        self.simulate_check.toggled.connect(self._update_controls)
        inst.body.addWidget(self.simulate_check)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        self.completion_combo = QComboBox()
        self.completion_combo.addItem("*ESR? polling", CompletionMode.ESR)
        self.completion_combo.addItem("*OPC? query (legacy)", CompletionMode.OPC_QUERY)
        self.completion_combo.setToolTip(
            "How sweep completion is detected.\n"
            "*ESR? polling: INIT;*OPC then poll the event status register (non-blocking).\n"
            "*OPC? query: poll *OPC? with a 1 s timeout, as the MATLAB app did.")
        form.addRow("Sweep done check", self.completion_combo)
        inst.body.addLayout(form)

        self.connect_button = QPushButton("Connect", objectName="connect")
        self.connect_button.clicked.connect(self.connect_instrument)
        self.disconnect_button = QPushButton("Disconnect")
        self.disconnect_button.clicked.connect(self.disconnect_instrument)
        row = QHBoxLayout()
        row.addWidget(self.connect_button)
        row.addWidget(self.disconnect_button)
        inst.body.addLayout(row)
        self.idn_label = QLabel("", objectName="metricLabel", wordWrap=True)
        inst.body.addWidget(self.idn_label)
        lay.addWidget(inst)

        # --- sweep ----------------------------------------------------------
        sweep = Card("Sweep")
        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        form.setVerticalSpacing(8)
        self.start_box = FrequencyBox(config.DEFAULT_START_MHZ, 0, 1e5, "MHz")
        self.stop_box = FrequencyBox(config.DEFAULT_STOP_MHZ, 0, 1e5, "MHz")
        self.rbw_box = FrequencyBox(config.DEFAULT_RBW_HZ, 0, 1e7, "Hz")
        self.rbw_box.setToolTip("IF / resolution bandwidth. 0 leaves the instrument setting unchanged.")
        self.points_box = CountBox(config.DEFAULT_POINTS, 1, 1_000_001, step=100)
        self.points_box.setToolTip("Points per sweep. Scientific notation works: 1e5, 2.5e4.")
        self.runtime_box = number_box(config.DEFAULT_RUNTIME_HR, 0, 1e4, 3, "hr")
        self.runtime_label = QLabel("Runtime")
        self.power_check = QCheckBox("Power")
        self.power_check.setToolTip("Send the source power to the VNA (the MATLAB app left this unset).")
        self.power_box = number_box(config.DEFAULT_POWER_DBM, -150, 30, 2, "dBm")
        self.power_check.toggled.connect(self._update_controls)
        self.infinite_check = QCheckBox("∞  Infinity mode (sweep until Stop)",
                                        objectName="infinity")
        self.infinite_check.setToolTip("Ignore the runtime and keep sweeping until you press Stop.\n"
                                       "With split sweep, the windows are repeated forever.")
        self.infinite_check.toggled.connect(self._on_infinite_toggled)
        self.split_check = QCheckBox("Split sweep into windows")
        self.split_check.toggled.connect(self._update_controls)
        self.window_label = QLabel("Window")
        self.window_box = FrequencyBox(config.DEFAULT_WINDOW_MHZ, 0, 1e5, "MHz")

        # Mode: repeat at one power (normal), single sweep, or power sweep (step the power).
        self.fixed_mode_button = QPushButton("Repeat", objectName="mode", checkable=True)
        self.fixed_mode_button.setToolTip("Normal mode: sweep over and over at one source power\n"
                                          "until the runtime is over (or Stop, in infinity mode).")
        self.power_mode_button = QPushButton("Power sweep", objectName="mode", checkable=True)
        self.power_mode_button.setToolTip(
            "Step the source power from start to stop. At every level the span (or every\n"
            "split window) is swept and saved, then the power steps on. The runtime is\n"
            "ignored, and the instrument gets its old power back at the end.")
        self.single_mode_button = QPushButton("Single", objectName="mode", checkable=True)
        self.single_mode_button.setToolTip(
            "Take one sweep (one pass over the split windows) at the power set below,\n"
            "save it and stop. The runtime and infinity mode are ignored.")
        self.mode_group = QButtonGroup(self)
        self.mode_group.setExclusive(True)
        for b in (self.fixed_mode_button, self.single_mode_button, self.power_mode_button):
            self.mode_group.addButton(b)
        self.fixed_mode_button.setChecked(True)
        self.mode_group.buttonToggled.connect(lambda *_: self._update_controls())
        mode_row = QHBoxLayout()
        mode_row.setSpacing(4)
        mode_row.addWidget(self.fixed_mode_button)
        mode_row.addWidget(self.single_mode_button)
        mode_row.addWidget(self.power_mode_button)

        lo, hi = config.POWER_MIN_DBM, config.POWER_MAX_DBM
        self.power_start_box = number_box(config.DEFAULT_POWER_START_DBM, lo, hi, 2, "dBm")
        self.power_stop_box = number_box(config.DEFAULT_POWER_STOP_DBM, lo, hi, 2, "dBm")
        self.power_step_box = number_box(config.DEFAULT_POWER_STEP_DBM, 0.01, hi - lo, 2, "dB")
        self.power_step_box.setToolTip("Size of each power step. The sweep goes from start "
                                       "towards stop,\nup or down; stop is included when the "
                                       "steps land on it.")
        self.sweeps_per_power_box = CountBox(config.DEFAULT_SWEEPS_PER_POWER, 1, 10_000)
        self.sweeps_per_power_box.setToolTip("Sweeps saved at each power level before stepping on")
        self.power_plan_label = QLabel("", objectName="metricLabel", wordWrap=True)
        for box in (self.power_start_box, self.power_stop_box, self.power_step_box,
                    self.sweeps_per_power_box):
            box.valueChanged.connect(self._update_power_plan)
        self.split_check.toggled.connect(self._update_power_plan)
        for box in (self.start_box, self.stop_box, self.window_box):
            box.valueChanged.connect(self._update_power_plan)

        form.addRow("Mode", mode_row)
        form.addRow("Sweep start", self.start_box)
        form.addRow("Sweep stop", self.stop_box)
        form.addRow("RBW", self.rbw_box)
        form.addRow(self.power_check, self.power_box)
        form.addRow("Power start", self.power_start_box)
        form.addRow("Power stop", self.power_stop_box)
        form.addRow("Power step", self.power_step_box)
        form.addRow("Sweeps / level", self.sweeps_per_power_box)
        form.addRow(self.power_plan_label)
        form.addRow("# Points", self.points_box)
        form.addRow(self.runtime_label, self.runtime_box)
        form.addRow(self.infinite_check)
        form.addRow(self.split_check)
        form.addRow(self.window_label, self.window_box)
        self._sweep_form = form
        sweep.body.addLayout(form)
        lay.addWidget(sweep)

        # --- S-parameters ---------------------------------------------------
        sp_card = Card("S-parameters")
        self.sparam_selector = SParamSelector(MAX_S_PARAMS, initial=("S21",))
        self.sparam_selector.selection_changed.connect(self._on_sparams_changed)
        sp_card.body.addWidget(self.sparam_selector)
        lay.addWidget(sp_card)

        # --- data -----------------------------------------------------------
        data = Card("Data")
        self.data_dir_edit = QLineEdit(str(data_dir))
        self.browse_button = QPushButton("…")
        self.browse_button.setFixedWidth(34)
        self.browse_button.setToolTip("Choose data folder")
        self.browse_button.clicked.connect(self.choose_data_dir)
        row = QHBoxLayout()
        row.addWidget(self.data_dir_edit, 1)
        row.addWidget(self.browse_button)
        data.body.addWidget(QLabel("Save folder", objectName="metricLabel"))
        data.body.addLayout(row)
        self.bluefors_check = QCheckBox("Log Bluefors temperatures")
        self.bluefors_check.setChecked(True)
        self.bluefors_check.toggled.connect(self._update_controls)
        self.bluefors_edit = QLineEdit(config.BLUEFORS_BASE_URL)
        data.body.addWidget(self.bluefors_check)
        data.body.addWidget(self.bluefors_edit)
        lay.addWidget(data)

        # --- run ------------------------------------------------------------
        self.start_button = QPushButton("Start", objectName="primary")
        self.start_button.clicked.connect(self.start_run)
        self.stop_button = QPushButton("Stop", objectName="danger")
        self.stop_button.clicked.connect(self.stop_run)
        row = QHBoxLayout()
        row.addWidget(self.start_button)
        row.addWidget(self.stop_button)
        lay.addLayout(row)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(340)
        return scroll

    def _build_content(self) -> QWidget:
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        # --- status row -----------------------------------------------------
        status = Card()
        grid = QGridLayout()
        grid.setHorizontalSpacing(28)
        self.state_metric = Metric("State", "IDLE")
        self.elapsed_metric = Metric("Elapsed", "00:00:00")
        self.remaining_metric = Metric("Remaining")
        self.sweep_metric = Metric("Sweep #", "0")
        self.total_metric = Metric("Data collected", "0.00 MB")
        for i, m in enumerate((self.state_metric, self.elapsed_metric, self.remaining_metric,
                               self.sweep_metric, self.total_metric)):
            grid.addWidget(m, 0, i)
        lamps = QVBoxLayout()
        lamps.setSpacing(4)
        self.connected_lamp = Lamp("Connected")
        self.sweeping_lamp = Lamp("Sweeping", theme.ACCENT)
        self.saving_lamp = Lamp("Saving data", theme.AMBER)
        for lamp in (self.connected_lamp, self.sweeping_lamp, self.saving_lamp):
            lamps.addWidget(lamp)
        grid.addLayout(lamps, 0, 5)
        grid.setColumnStretch(6, 1)
        status.body.addLayout(grid)

        prog_row = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p%")
        prog_row.addWidget(QLabel("Progress", objectName="metricLabel"))
        prog_row.addWidget(self.progress, 1)
        status.body.addLayout(prog_row)
        lay.addWidget(status)

        # --- S-parameter panels ---------------------------------------------
        sweep_body = QWidget()
        sweep_lay = QVBoxLayout(sweep_body)
        sweep_lay.setContentsMargins(0, 0, 0, 0)
        sweep_lay.setSpacing(8)
        self.sparam_title = QLabel("", objectName="metricLabel")
        self.panels = SParamPanels()
        self.panels.set_params(self.sparam_selector.selected())
        sweep_lay.addWidget(self.sparam_title)
        sweep_lay.addWidget(self.panels, 1)

        # --- temperatures ----------------------------------------------------
        self.temperature_panel = TemperaturePanel(
            lambda: self.bluefors_factory(*self._bf_source), poll_s=self._temperature_poll_s)

        # Only one of the two is expanded at a time; the other shrinks to its header.
        self.views = Accordion()
        self.sweep_section = self.views.add_section("VNA sweep  (Ctrl+1)", sweep_body)
        self.temperature_section = self.views.add_section(
            "Flange temperatures  (Ctrl+2)", self.temperature_panel)
        self.temperature_panel.updated.connect(
            lambda: self.temperature_section.set_summary(self.temperature_panel.summary()))
        self.temperature_section.set_summary(self.temperature_panel.summary())
        self._set_sparam_title("No data yet")

        # --- bottom row: files / data collected / messages -------------------
        files_card = Card("Collected files")
        self.current_file_label = QLabel("—", objectName="metricLabel")
        self.current_file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.current_file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.files_list = QListWidget()
        self.files_list.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self.files_list.setMinimumWidth(180)
        self.files_list.setTextElideMode(Qt.ElideMiddle)
        self.files_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.files_list.setToolTip("Double-click a file to plot it")
        self.files_list.itemDoubleClicked.connect(self._plot_file_item)
        self.open_folder_button = QPushButton("Open data folder")
        self.open_folder_button.clicked.connect(self.open_data_dir)
        files_card.body.addWidget(self.current_file_label)
        files_card.body.addWidget(self.files_list, 1)
        files_card.body.addWidget(self.open_folder_button)

        size_card = Card("Total data collected")
        self.size_plot = pg.PlotWidget()
        self.size_plot.showGrid(x=True, y=True, alpha=0.15)
        self.size_plot.setLabel("bottom", "Time (hr)")
        self.size_plot.setLabel("left", "Data (MB)")
        for axis in ("bottom", "left"):
            self.size_plot.getPlotItem().getAxis(axis).enableAutoSIPrefix(False)
        self.size_curve = self.size_plot.plot(
            pen=pg.mkPen(theme.ORANGE, width=2), symbol="o", symbolSize=5,
            symbolBrush=theme.ORANGE, symbolPen=None)
        size_card.body.addWidget(self.size_plot, 1)

        msg_card = Card("Messages")
        self.message_label = QLabel("", wordWrap=True)
        self.message_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.Monospace)
        self.message_label.setFont(mono)
        self.log_view = QPlainTextEdit(readOnly=True)
        self.log_view.setMaximumBlockCount(5000)
        self.log_view.setFont(mono)
        msg_card.body.addWidget(self.message_label)
        msg_card.body.addWidget(self.log_view, 1)

        bottom = QSplitter(Qt.Horizontal)
        for w in (files_card, size_card, msg_card):
            bottom.addWidget(w)
        for i, stretch in enumerate((3, 3, 4)):
            bottom.setStretchFactor(i, stretch)
        bottom.setChildrenCollapsible(False)

        vsplit = QSplitter(Qt.Vertical)
        vsplit.addWidget(self.views)
        vsplit.addWidget(bottom)
        for i, stretch in enumerate((5, 2)):
            vsplit.setStretchFactor(i, stretch)
        vsplit.setChildrenCollapsible(False)
        lay.addWidget(vsplit, 1)
        return content

    def _install_log_handler(self) -> None:
        self._log_handler = QtLogHandler()
        self._log_handler.emitter.line.connect(self.log_view.appendPlainText)
        pkg_logger = logging.getLogger("vna_ra")
        if pkg_logger.getEffectiveLevel() > logging.INFO:
            pkg_logger.setLevel(logging.INFO)
        pkg_logger.addHandler(self._log_handler)

    # ================================================================== state helpers
    @property
    def is_running(self) -> bool:
        return self._thread is not None

    @property
    def is_connected(self) -> bool:
        return self.vna is not None

    def _update_controls(self) -> None:
        running, connected = self.is_running, self.is_connected
        simulate = self.simulate_check.isChecked()
        split = self.split_check.isChecked()
        idle = not running

        self.resource_combo.setEnabled(idle and not connected and not simulate)
        self.scan_button.setEnabled(idle and not connected and not simulate)
        self.simulate_check.setEnabled(idle and not connected)
        self.completion_combo.setEnabled(idle and not connected)
        self.connect_button.setEnabled(idle)
        self.disconnect_button.setEnabled(idle and connected)
        self.start_button.setEnabled(idle and connected)
        self.stop_button.setEnabled(running)

        power_sweep = self.is_power_sweep()
        for w in (self.start_box, self.stop_box, self.rbw_box, self.points_box,
                  self.split_check, self.power_check, self.data_dir_edit, self.browse_button,
                  self.bluefors_check, self.fixed_mode_button, self.single_mode_button,
                  self.power_mode_button, self.power_start_box, self.power_stop_box,
                  self.power_step_box, self.sweeps_per_power_box):
            w.setEnabled(idle)
        self.power_box.setEnabled(idle and self.power_check.isChecked())
        self.sparam_selector.setEnabled(idle)
        self.bluefors_edit.setEnabled(idle and self.bluefors_check.isChecked())
        self.window_label.setVisible(split)
        self.window_box.setVisible(split)
        self.window_box.setEnabled(idle)
        # Fixed power: one (optional) power. Power sweep: start / stop / step instead.
        form = self._sweep_form
        form.setRowVisible(self.power_box, not power_sweep)
        for w in (self.power_start_box, self.power_stop_box, self.power_step_box,
                  self.sweeps_per_power_box, self.power_plan_label):
            form.setRowVisible(w, power_sweep)
        single = self.is_single_sweep()
        self.infinite_check.setEnabled(idle and not single)
        timed = (not split and not power_sweep and not single
                 and not self.infinite_check.isChecked())
        self.runtime_box.setEnabled(idle and timed)
        self.runtime_label.setEnabled(timed)
        self.infinite_check.setText("∞  Infinity mode (repeat power sweep until Stop)"
                                    if power_sweep else "∞  Infinity mode (sweep until Stop)")
        self._update_power_plan()

    # ------------------------------------------------------------------ sweep mode
    MODES = ("fixed", "single", "power_sweep")

    def is_power_sweep(self) -> bool:
        return self.power_mode_button.isChecked()

    def is_single_sweep(self) -> bool:
        return self.single_mode_button.isChecked()

    def sweep_mode(self) -> str:
        """``"fixed"`` (repeat at one power), ``"single"`` or ``"power_sweep"``."""
        return ("power_sweep" if self.is_power_sweep()
                else "single" if self.is_single_sweep() else "fixed")

    def set_sweep_mode(self, mode: str) -> None:
        """Switch the sweep mode (ignored while a run is going)."""
        if mode not in self.MODES:
            raise ValueError(f"unknown sweep mode {mode!r}")
        if self.is_running:
            return
        {"fixed": self.fixed_mode_button, "single": self.single_mode_button,
         "power_sweep": self.power_mode_button}[mode].setChecked(True)

    def set_power_sweep(self, on: bool) -> None:
        """Switch between fixed-power and power-sweep mode (only while no run is going)."""
        self.set_sweep_mode("power_sweep" if on else "fixed")

    def _update_power_plan(self) -> None:
        """Preview of the power sweep under its settings: levels and number of sweeps."""
        if not self.is_power_sweep():
            return
        start, stop = self.power_start_box.value(), self.power_stop_box.value()
        step = self.power_step_box.value()
        try:
            n = count_power_levels(start, stop, step)
            if n > config.MAX_POWER_LEVELS:
                raise ValueError(f"{n} levels: too many (max {config.MAX_POWER_LEVELS})")
            levels = plan_power_levels(start, stop, step)
        except ValueError as exc:
            self.power_plan_label.setText(str(exc))
            return
        shown = [format_dbm(p) for p in levels]
        if len(shown) > 6:
            shown = shown[:3] + ["…"] + shown[-2:]
        windows = 1
        if self.split_check.isChecked() and self.window_box.value() > 0 \
                and self.stop_box.value() > self.start_box.value():
            windows = len(plan_windows(self.start_box.value(), self.stop_box.value(),
                                       self.window_box.value()))
        sweeps = n * int(self.sweeps_per_power_box.value()) * windows
        text = (f"{n} level{'s' if n != 1 else ''}: {', '.join(shown)} dBm\n"
                f"{sweeps} sweep{'s' if sweeps != 1 else ''} in total")
        if levels[-1] != stop:
            text += f" (stops at {format_dbm(levels[-1])} dBm)"
        self.power_plan_label.setText(text)

    def settings_from_ui(self) -> SweepSettings:
        rbw = self.rbw_box.value()
        return SweepSettings(
            start_hz=self.start_box.value() * 1e6,
            stop_hz=self.stop_box.value() * 1e6,
            points=int(round(self.points_box.value())),
            rbw_hz=rbw if rbw > 0 else None,
            runtime_hr=self.runtime_box.value(),
            split_sweep=self.split_check.isChecked(),
            infinite=self.infinite_check.isChecked() and not self.is_single_sweep(),
            window_hz=self.window_box.value() * 1e6 if self.split_check.isChecked() else None,
            power_dbm=self.power_box.value() if self.power_check.isChecked() else None,
            s_params=tuple(self.sparam_selector.selected()),
            power_sweep=self.is_power_sweep(),
            power_start_dbm=self.power_start_box.value(),
            power_stop_dbm=self.power_stop_box.value(),
            power_step_dbm=self.power_step_box.value(),
            sweeps_per_power=int(round(self.sweeps_per_power_box.value())),
            single=self.is_single_sweep(),
        )

    def _set_sparam_title(self, text: str) -> None:
        self.sparam_title.setText(text)
        self.sweep_section.set_summary(text)

    def _on_sparams_changed(self, params: list[str]) -> None:
        if not self.is_running:
            self.panels.set_params(params)

    def _on_infinite_toggled(self, on: bool) -> None:
        self._update_controls()
        if on:
            self.infinity_alarm.trigger("INFINITY MODE ARMED", self._infinity_warning_text())
        else:
            self.infinity_alarm.dismiss()

    def _infinity_warning_text(self) -> str:
        lines = ["The next run will sweep FOREVER.",
                 "It will NOT stop on its own. Only the STOP button ends it.",
                 "Every sweep is saved, and files keep piling up until the disk is full."]
        folder = Path(self.data_dir_edit.text().strip() or config.DEFAULT_DATA_DIR)
        probe = next((p for p in (folder, *folder.parents) if p.exists()), None)
        if probe is not None:
            try:
                free_gb = shutil.disk_usage(probe).free / 1e9
                lines.append(f"Free space on {probe.anchor or probe}: {free_gb:,.1f} GB")
            except OSError:
                pass
        lines.append("")
        lines.append("(click to dismiss)")
        return "\n".join(lines)

    def _on_bluefors_source_changed(self) -> None:
        self._bf_source = (self.bluefors_edit.text().strip() or config.BLUEFORS_BASE_URL,
                           self.simulate_check.isChecked())
        self.zurich_panel.bluefors_edit.setText(self.bluefors_edit.text())
        self.temperature_panel.source_changed()

    def _on_zurich_bluefors_edited(self) -> None:
        """The Bluefors URL was edited on the UHF tab: it is the same source for both tabs."""
        text = self.zurich_panel.bluefors_edit.text()
        if text != self.bluefors_edit.text():
            self.bluefors_edit.setText(text)
            self._on_bluefors_source_changed()

    def _show_view(self, index: int) -> None:
        """Ctrl+1 / Ctrl+2: sweep plot or temperatures, on the tab being shown."""
        views = (self.zurich_panel.views if self.instrument_tabs.currentWidget()
                 is self.zurich_panel else self.views)
        views.set_current(index)

    # ================================================================== instrument
    def scan_resources(self) -> None:
        try:
            found = list_resources()
        except Exception as exc:
            self._warn("VISA scan failed", str(exc))
            return
        current = self.resource_combo.currentText()
        self.resource_combo.clear()
        self.resource_combo.addItems(sorted(set(found) | {current}))
        self.resource_combo.setCurrentText(current)
        self.statusBar().showMessage(f"Found {len(found)} VISA resource(s)", 5000)

    def connect_instrument(self) -> None:
        if self.is_running:
            return
        self.disconnect_instrument()
        simulate = self.simulate_check.isChecked()
        resource = config.SIMULATED_RESOURCE if simulate else self.resource_combo.currentText().strip()
        self.setCursor(Qt.WaitCursor)
        transport = None
        try:
            transport = self.transport_factory(resource, simulate)
            vna = ZNB(transport, completion_mode=self.completion_combo.currentData())
            idn = vna.identify()
        except Exception as exc:
            if transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass
            log.error("Connection to %s failed: %s", resource, exc)
            self.connected_lamp.set_colors(theme.GREEN, theme.RED)
            self.connected_lamp.set_on(False)
            self.statusBar().showMessage(f"Connection failed: {exc}")
            return
        finally:
            self.unsetCursor()
        self.vna = vna
        ports = vna.port_count()
        self.sparam_selector.set_port_count(ports)
        self.connected_lamp.set_on(True)
        self.idn_label.setText(idn + (f" · {ports} ports" if ports else ""))
        log.info("Connected to %s: %s", resource, idn)
        self.statusBar().showMessage(f"Connected: {idn}")
        self._update_controls()

    def disconnect_instrument(self) -> None:
        if self.is_running or self.vna is None:
            return
        try:
            self.vna.close()
        except Exception as exc:
            log.warning("Error while closing instrument: %s", exc)
        self.vna = None
        self.sparam_selector.set_port_count(None)
        self.connected_lamp.set_colors(theme.GREEN, "#4b5263")
        self.connected_lamp.set_on(False)
        self.idn_label.setText("")
        self.statusBar().showMessage("Disconnected")
        log.info("Disconnected")
        self._update_controls()

    # ================================================================== run control
    def start_run(self) -> None:
        if self.is_running:
            return
        if self.vna is None:
            self.statusBar().showMessage("Not connected.")
            return
        settings = self.settings_from_ui()
        try:
            settings.validate()
        except ValueError as exc:
            self._warn("Invalid sweep settings", str(exc))
            return
        self.save_settings()  # so a crash mid-run doesn't lose them
        data_dir = Path(self.data_dir_edit.text().strip() or config.DEFAULT_DATA_DIR)
        bluefors = (self.bluefors_factory(*self._bf_source)
                    if self.bluefors_check.isChecked() else None)
        self.panels.set_params(settings.s_params)

        self.controller = SweepController(self.vna, settings, data_dir, bluefors=bluefors)
        self._history_x.clear()
        self._history_y.clear()
        self.size_curve.setData([], [])
        self.total_metric.set_text("0.00 MB")
        self.progress.setValue(0)

        self._thread = QThread(self)
        self._worker = SweepWorker(self.controller)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        w = self._worker
        w.state_changed.connect(self.state_metric.set_text)
        w.status_changed.connect(self._on_status)
        w.message.connect(self._on_message)
        w.sweeping_changed.connect(self.sweeping_lamp.set_on)
        w.saving_changed.connect(self.saving_lamp.set_on)
        w.sweep_saved.connect(self._on_sweep_saved)
        w.error.connect(self._on_error)
        w.run_finished.connect(self._on_run_finished)
        # Direct connection: quit() is thread-safe and must not depend on the GUI event loop
        # (shutdown() blocks the GUI thread in QThread.wait()).
        w.done.connect(self._thread.quit, Qt.DirectConnection)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.start()
        self.statusBar().showMessage("Running…")
        self._update_controls()

    def stop_run(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()
            self.stop_button.setEnabled(False)
            self.statusBar().showMessage("Stopping after the current step…")

    def _on_status(self, status: RunStatus) -> None:
        self.state_metric.set_text(status.state.value)
        self.elapsed_metric.set_text(status.elapsed_text)
        self.remaining_metric.set_text(status.remaining_text)
        self.sweep_metric.set_text(str(status.sweep_index))
        self._set_progress_busy(status.indeterminate)
        if not status.indeterminate:
            self.progress.setValue(status.percent)

    def _set_progress_busy(self, busy: bool) -> None:
        """Infinity mode has no percentage: show a moving busy bar instead."""
        if busy and self.progress.maximum() != 0:
            self.progress.setRange(0, 0)
        elif not busy and self.progress.maximum() == 0:
            self.progress.setRange(0, 100)

    def _on_message(self, lines: list[str]) -> None:
        self.message_label.setText("\n".join(lines))

    def _on_sweep_saved(self, result: SavedSweep) -> None:
        self.panels.show_sweep(result.data.freq_hz, result.data.s)
        power = ""
        if result.power_step is not None:
            power = (f" · {format_dbm(result.power_dbm)} dBm "  # type: ignore[arg-type]
                     f"({result.power_step[0]}/{result.power_step[1]})")
        elif result.power_dbm is not None:
            power = f" · {format_dbm(result.power_dbm)} dBm"
        self._set_sparam_title(
            f"Live · sweep {result.sweep_index} · {', '.join(result.data.params)}{power} · "
            f"{result.start_hz / 1e6:.6f} – {result.stop_hz / 1e6:.6f} MHz")
        self._history_x.append(result.elapsed_hr)
        self._history_y.append(result.total_mb)
        self.size_curve.setData(self._history_x, self._history_y)
        self.total_metric.set_text(f"{result.total_mb:.2f} MB")

        self.current_file_label.setText(result.path.name)
        self.current_file_label.setToolTip(str(result.path))
        item = QListWidgetItem(result.path.name)
        item.setData(Qt.UserRole, str(result.path))
        item.setToolTip(str(result.path))
        self.files_list.addItem(item)
        self.files_list.setCurrentItem(item)
        self.files_list.scrollToItem(item)

    def _on_error(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def _on_run_finished(self, completed: bool, reason: str) -> None:
        if completed:
            self.progress.setValue(100)
        self.statusBar().showMessage(reason)

    def _on_thread_finished(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
        if self._worker is not None:
            self._worker.deleteLater()
        self._thread = None
        self._worker = None
        self.sweeping_lamp.set_on(False)
        self.saving_lamp.set_on(False)
        self._set_progress_busy(False)
        self._update_controls()

    # ================================================================== files
    def choose_data_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose data folder", self.data_dir_edit.text())
        if path:
            self.data_dir_edit.setText(path)

    def open_data_dir(self) -> None:
        path = Path(self.data_dir_edit.text().strip() or config.DEFAULT_DATA_DIR)
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _plot_file_item(self, item: QListWidgetItem) -> None:
        self.plot_file(Path(item.data(Qt.UserRole)))

    def plot_file(self, path: Path) -> None:
        try:
            loaded = read_trace_csv(path)
        except Exception as exc:
            self._warn("Could not read file", f"{path}\n\n{exc}")
            return
        if not self.is_running:  # during a run keep the live panel layout
            self.panels.set_params(loaded.params)
        self.panels.show_sweep(loaded.freq_hz, loaded.data.s)
        self._set_sparam_title(f"File · {path.name} · {', '.join(loaded.params)}")

    # ================================================================== misc
    def _warn(self, title: str, text: str) -> None:
        log.warning("%s: %s", title, text)
        QMessageBox.warning(self, title, text)

    def show_startup_warning(self) -> None:
        box = QMessageBox(QMessageBox.Warning, "Warning", config.STARTUP_WARNING, parent=self)
        box.addButton("OK, I checked", QMessageBox.AcceptRole)
        box.exec()

    def save_settings(self) -> None:
        if self.settings is not None:
            persist.save(self, self.settings)
            self.zurich_panel.save_state(self.settings)
            self.pll_panel.save_state(self.settings)
            self.settings.sync()

    def shutdown(self, timeout_ms: int = 120_000) -> None:
        """Save settings, stop any run, wait for the worker thread and release the instrument."""
        self.save_settings()
        if self._worker is not None:
            self._worker.request_stop()
        if self._thread is not None:
            self._thread.wait(timeout_ms)
            self._on_thread_finished()
        self.disconnect_instrument()
        self.zurich_panel.shutdown()
        self.pll_panel.shutdown()
        self.temperature_panel.shutdown()
        logging.getLogger("vna_ra").removeHandler(self._log_handler)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self.is_running or self.zurich_panel.is_running or self.pll_panel.is_running:
            answer = QMessageBox.question(
                self, "Run in progress",
                "A run is in progress. Stop it and quit?\n"
                "(The current step is allowed to finish first.)")
            if answer != QMessageBox.Yes:
                event.ignore()
                return
        self.shutdown()
        event.accept()
