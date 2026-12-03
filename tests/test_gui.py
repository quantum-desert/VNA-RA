from __future__ import annotations

import math

import pytest

pytest.importorskip("pytestqt")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from vna_ra import config  # noqa: E402
from vna_ra.controller import SweepSettings  # noqa: E402
from vna_ra.data import SweepMetadata, TraceData, read_trace_csv, write_trace_csv  # noqa: E402
from vna_ra.gui.main_window import MainWindow  # noqa: E402
from vna_ra.simulator import SimulatedZNB  # noqa: E402

pytestmark = pytest.mark.gui


class Factory:
    def __init__(self, fail: Exception | None = None):
        self.fail = fail
        self.created: list[SimulatedZNB] = []

    def __call__(self, resource: str, simulate: bool):
        if self.fail:
            raise self.fail
        sim = SimulatedZNB(max_sweep_time_s=0.02, seed=0)
        self.created.append(sim)
        return sim


@pytest.fixture
def warnings(monkeypatch):
    """Capture QMessageBox.warning instead of opening a modal dialog."""
    calls = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: calls.append(a[1:3]))
    return calls


@pytest.fixture
def factory():
    return Factory()


@pytest.fixture
def window(qtbot, tmp_path, factory, warnings):
    w = MainWindow(simulate=True, data_dir=tmp_path / "VNA_data", transport_factory=factory,
                   monitor_temperatures=False)
    qtbot.addWidget(w)
    w.bluefors_check.setChecked(False)
    w.points_box.setValue(51)
    w.rbw_box.setValue(10_000)
    w.show()
    yield w
    w.shutdown(timeout_ms=10_000)


def connect(qtbot, w):
    qtbot.mouseClick(w.connect_button, Qt.LeftButton)
    assert w.is_connected


def wait_until_idle(qtbot, w, timeout=15_000):
    qtbot.waitUntil(lambda: not w.is_running, timeout=timeout)


def test_initial_state(window):
    assert window.connect_button.isEnabled()
    assert not window.disconnect_button.isEnabled()
    assert not window.start_button.isEnabled()
    assert not window.stop_button.isEnabled()
    assert not window.window_box.isVisible()
    assert window.runtime_box.isEnabled()
    assert not window.power_box.isEnabled()
    assert window.state_metric.text() == "IDLE"


def test_split_checkbox_toggles_window_and_runtime(window):
    window.split_check.setChecked(True)
    assert window.window_box.isVisible()
    assert not window.runtime_box.isEnabled()
    window.split_check.setChecked(False)
    assert not window.window_box.isVisible()
    assert window.runtime_box.isEnabled()


def test_power_checkbox_enables_power(window):
    window.power_check.setChecked(True)
    assert window.power_box.isEnabled()


def test_settings_from_ui(window):
    window.start_box.setValue(61.5)
    window.stop_box.setValue(62.25)
    window.rbw_box.setValue(0)
    window.split_check.setChecked(True)
    window.window_box.setValue(0.25)
    s = window.settings_from_ui()
    assert s == SweepSettings(start_hz=61.5e6, stop_hz=62.25e6, points=51, rbw_hz=None,
                              runtime_hr=22.0, split_sweep=True, window_hz=0.25e6,
                              power_dbm=None, s_params=("S21",))
    window.power_check.setChecked(True)
    assert window.settings_from_ui().power_dbm == -30.0


def test_connect_and_disconnect(qtbot, window, factory):
    connect(qtbot, window)
    assert window.connected_lamp.is_on()
    assert window.start_button.isEnabled()
    assert window.disconnect_button.isEnabled()
    assert "SIMULATED" in window.idn_label.text()
    assert not window.simulate_check.isEnabled()

    qtbot.mouseClick(window.disconnect_button, Qt.LeftButton)
    assert not window.is_connected
    assert factory.created[0].closed
    assert not window.start_button.isEnabled()
    assert not window.connected_lamp.is_on()


def test_reconnect_closes_previous_connection(qtbot, window, factory):
    connect(qtbot, window)
    connect(qtbot, window)
    assert factory.created[0].closed and not factory.created[1].closed


def test_connection_failure(qtbot, tmp_path, warnings):
    w = MainWindow(simulate=False, data_dir=tmp_path,
                   transport_factory=Factory(fail=OSError("VI_ERROR_RSRC_NFOUND")),
                   monitor_temperatures=False)
    qtbot.addWidget(w)
    qtbot.mouseClick(w.connect_button, Qt.LeftButton)
    assert not w.is_connected
    assert not w.start_button.isEnabled()
    assert "Connection failed" in w.statusBar().currentMessage()
    w.shutdown()


def test_invalid_settings_show_warning(qtbot, window, warnings):
    connect(qtbot, window)
    window.start_box.setValue(70)
    window.stop_box.setValue(60)
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    assert not window.is_running
    assert warnings and "greater" in warnings[0][1]


def test_full_split_run(qtbot, window, tmp_path):
    connect(qtbot, window)
    window.split_check.setChecked(True)
    window.window_box.setValue(2.0)  # 60-62, 62-64, 64-66, 66-67 MHz
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    assert window.is_running
    assert not window.start_button.isEnabled()
    assert window.stop_button.isEnabled()
    assert not window.connect_button.isEnabled()
    assert not window.disconnect_button.isEnabled()

    wait_until_idle(qtbot, window)

    files = sorted((tmp_path / "VNA_data").glob("*.csv"))
    assert len(files) == 4
    assert window.files_list.count() == 4
    assert window.progress.value() == 100
    assert window.state_metric.text() == "STOPPED"
    assert window.remaining_metric.text() == "0 windows"
    assert window.sweep_metric.text() == "4"
    assert window.current_file_label.text() == files[-1].name
    c = window.panels.curves["S21"]
    x, y = c.xData, c.yData  # raw data (getData() is clipped to the view)
    assert len(x) == 51 and x[0] == pytest.approx(66.0)
    hx, hy = window.size_curve.getData()
    assert len(hx) == 4 and list(hy) == sorted(hy)
    assert not window.sweeping_lamp.is_on() and not window.saving_lamp.is_on()
    assert window.start_button.isEnabled()
    assert "Finished all sweep windows" in window.statusBar().currentMessage()
    qtbot.waitUntil(lambda: "Run finished" in window.log_view.toPlainText(), timeout=2000)
    assert "Saved" in window.log_view.toPlainText()


def test_stop_button_ends_timed_run(qtbot, window, tmp_path):
    connect(qtbot, window)
    window.runtime_box.setValue(1.0)
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    qtbot.waitUntil(lambda: window.files_list.count() >= 2, timeout=15_000)
    qtbot.mouseClick(window.stop_button, Qt.LeftButton)
    wait_until_idle(qtbot, window)
    assert window.state_metric.text() == "STOPPED"
    assert window.progress.value() < 100
    assert "Stopped by user" in window.statusBar().currentMessage()
    assert window.start_button.isEnabled()


def test_plot_file(window, tmp_path):
    trace = TraceData.from_interleaved([1e6, 2e6, 3e6], [0.1, 0, 1, 0, 0.1, 0])
    from datetime import datetime
    path = write_trace_csv(tmp_path / "t.csv", trace,
                           SweepMetadata(datetime(2026, 1, 1), 1, 1e6, 3e6))
    window.plot_file(path)
    assert window.panels.params == ["S21"]
    c = window.panels.curves["S21"]
    x, y = c.xData, c.yData
    assert list(x) == [1.0, 2.0, 3.0]
    assert y[1] == pytest.approx(0.0)
    assert "t.csv" in window.sparam_title.text()


def test_plot_bad_file_warns(window, tmp_path, warnings):
    bad = tmp_path / "bad.csv"
    bad.write_text("nope")
    window.plot_file(bad)
    assert warnings and warnings[0][0] == "Could not read file"


def test_close_releases_instrument(qtbot, window, factory):
    connect(qtbot, window)
    window.close()
    assert factory.created[0].closed


# ------------------------------------------------------------------ S-parameter selection
def click(qtbot, w, name):
    qtbot.mouseClick(w.sparam_selector.buttons[name], Qt.LeftButton)


def test_default_selection_is_s21(window):
    assert window.sparam_selector.selected() == ["S21"]
    assert window.panels.params == ["S21"]


def test_select_up_to_four_and_panels_follow(qtbot, window):
    sel = window.sparam_selector
    for name in ("S11", "S31", "S44"):
        click(qtbot, window, name)
    assert sel.selected() == ["S21", "S11", "S31", "S44"]  # click order = panel order
    assert window.panels.params == ["S21", "S11", "S31", "S44"]
    assert len(window.panels.plots) == 4
    # Limit reached: unchecked buttons are disabled, checked ones stay clickable.
    assert not sel.buttons["S12"].isEnabled()
    assert sel.buttons["S11"].isEnabled()
    assert "maximum" in sel.count_label.text()
    click(qtbot, window, "S11")
    assert sel.selected() == ["S21", "S31", "S44"]
    assert sel.buttons["S12"].isEnabled()
    assert len(window.panels.plots) == 3


def test_panel_layouts(window):
    panels = window.panels
    grid = panels._grid
    for params, expected in [
        (["S11"], [(0, 0, 1, 1)]),
        (["S11", "S21"], [(0, 0, 1, 1), (0, 1, 1, 1)]),
        (["S11", "S21", "S12"], [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 2)]),
        (["S11", "S21", "S12", "S22"], [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 1, 1)]),
    ]:
        panels.set_params(params)
        got = [grid.getItemPosition(grid.indexOf(panels.plots[p])) for p in params]
        assert got == expected


def test_settings_include_selection(qtbot, window):
    click(qtbot, window, "S12")
    assert window.settings_from_ui().s_params == ("S21", "S12")


def test_empty_selection_blocks_start(qtbot, window, warnings):
    connect(qtbot, window)
    click(qtbot, window, "S21")
    assert window.sparam_selector.selected() == []
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    assert not window.is_running
    assert warnings and "at least one" in warnings[0][1]


def test_port_count_limits_selection(qtbot, tmp_path, warnings):
    def two_port(resource, simulate):
        return SimulatedZNB(max_sweep_time_s=0.02, ports=2)

    w = MainWindow(simulate=True, data_dir=tmp_path, transport_factory=two_port,
                   monitor_temperatures=False)
    qtbot.addWidget(w)
    w.sparam_selector.set_selected(["S21", "S31", "S22"])
    connect(qtbot, w)
    assert w.sparam_selector.selected() == ["S21", "S22"]  # S31 dropped: 2-port analyzer
    assert not w.sparam_selector.buttons["S33"].isEnabled()
    assert "2 ports" in w.idn_label.text()
    qtbot.mouseClick(w.disconnect_button, Qt.LeftButton)
    assert w.sparam_selector.buttons["S33"].isEnabled()
    w.shutdown()


def test_selector_locked_while_running(qtbot, window):
    connect(qtbot, window)
    window.runtime_box.setValue(1.0)
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    assert not window.sparam_selector.isEnabled()
    qtbot.mouseClick(window.stop_button, Qt.LeftButton)
    wait_until_idle(qtbot, window)
    assert window.sparam_selector.isEnabled()


def test_four_param_run_fills_all_panels(qtbot, window, tmp_path):
    connect(qtbot, window)
    window.sparam_selector.set_selected(["S11", "S21", "S12", "S22"])
    window.split_check.setChecked(True)
    window.window_box.setValue(7.0)
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    wait_until_idle(qtbot, window)
    for p in ("S11", "S21", "S12", "S22"):
        x = window.panels.curves[p].xData
        assert len(x) == 51
    files = list((tmp_path / "VNA_data").glob("*.csv"))
    assert len(files) == 1
    assert read_trace_csv(files[0]).params == ["S11", "S21", "S12", "S22"]
    # Re-plotting the saved file restores the same four panels.
    window.sparam_selector.set_selected(["S33"])
    window.plot_file(files[0])
    assert window.panels.params == ["S11", "S21", "S12", "S22"]


# ------------------------------------------------------------------ temperatures
def test_temperature_panel_receives_live_readings(qtbot, tmp_path):
    w = MainWindow(simulate=True, data_dir=tmp_path, transport_factory=Factory(),
                   temperature_poll_s=0.05)
    qtbot.addWidget(w)
    panel = w.temperature_panel
    qtbot.waitUntil(lambda: len(panel.times) >= 3, timeout=5000)
    x = panel.curves[6].xData
    assert len(x) >= 3
    assert "mK" in panel.channel_checks[6].text()  # simulated MXC ~ 12 mK
    assert " K" in panel.channel_checks[1].text()
    panel.live_check.setChecked(False)
    qtbot.wait(200)
    n = len(panel.times)
    qtbot.wait(300)
    assert len(panel.times) == n  # polling paused
    w.shutdown()


def test_temperature_channel_toggle(window):
    panel = window.temperature_panel
    panel.channel_checks[2].setChecked(False)
    assert not panel.curves[2].isVisible()
    panel.channel_checks[2].setChecked(True)
    assert panel.curves[2].isVisible()


def test_temperature_axis_modes(window):
    panel = window.temperature_panel
    vb = panel.plot.getPlotItem().getViewBox()
    panel.add_reading(1_700_000_000.0, {1: 45.0, 2: 3.2, 5: 0.8, 6: 0.012})
    panel.add_reading(1_700_000_010.0, {1: 46.0, 2: 3.3, 5: float("nan"), 6: 0.0})
    # Default: log scale over the full 1 mK - 310 K range.
    assert panel.log_check.isChecked()
    lo, hi = vb.viewRange()[1]
    assert lo == pytest.approx(-3) and hi == pytest.approx(math.log10(310))
    # Custom range.
    panel.ymin_box.setValue(0.01)
    panel.ymax_box.setValue(4.0)
    lo, hi = vb.viewRange()[1]
    assert lo == pytest.approx(-2) and hi == pytest.approx(math.log10(4))
    # Linear scale uses the same range in kelvin.
    panel.log_check.setChecked(False)
    lo, hi = vb.viewRange()[1]
    assert lo == pytest.approx(0.01) and hi == pytest.approx(4.0)
    # Range limits.
    panel.ymin_box.setValue(0.0)
    panel.ymax_box.setValue(1000)
    assert panel.ymin_box.value() == pytest.approx(0.001)
    assert panel.ymax_box.value() == pytest.approx(310)
    # Auto range disables the boxes.
    panel.auto_check.setChecked(True)
    assert not panel.ymin_box.isEnabled()


def test_temperature_nonpositive_values_become_gaps(window):
    panel = window.temperature_panel
    panel.add_reading(1.0, {6: 0.012})
    panel.add_reading(2.0, {6: 0.0})
    panel.add_reading(3.0, {6: -1.0})
    _, y = panel.curves[6].getData()
    assert y[0] > -3  # log10(0.012)
    # pyqtgraph stores log-transformed data; non-positive inputs must be NaN.
    assert all(math.isnan(v) for v in y[1:])
    panel.clear()
    assert panel.times == []
    assert panel.channel_checks[6].text().endswith("—")


@pytest.mark.parametrize("kelvin, text", [
    (0.0123, "12.30 mK"), (3.2, "3.200 K"), (295.4, "295.4 K"), (float("nan"), "—")])
def test_format_temperature(kelvin, text):
    from vna_ra.gui.temperature import format_temperature
    assert format_temperature(kelvin) == text


# ------------------------------------------------------------------ collapse / expand
def expanded(window):
    return [s.is_expanded() for s in (window.sweep_section, window.temperature_section)]


def test_sweep_view_expanded_by_default(window):
    assert expanded(window) == [True, False]
    assert window.panels.isVisibleTo(window)
    assert not window.temperature_panel.isVisibleTo(window)
    assert window.temperature_section.header.arrow.text() == "▸"


def test_clicking_collapsed_header_swaps_views(qtbot, window):
    qtbot.mouseClick(window.temperature_section.header, Qt.LeftButton)
    assert expanded(window) == [False, True]
    assert window.temperature_panel.isVisibleTo(window)
    assert not window.panels.isVisibleTo(window)
    qtbot.mouseClick(window.sweep_section.header, Qt.LeftButton)
    assert expanded(window) == [True, False]


def test_clicking_expanded_header_collapses_it(qtbot, window):
    qtbot.mouseClick(window.sweep_section.header, Qt.LeftButton)
    assert expanded(window) == [False, True]  # the other one opens: never both, never none
    qtbot.mouseClick(window.temperature_section.header, Qt.LeftButton)
    assert expanded(window) == [True, False]


def test_keyboard_shortcuts(qtbot, window):
    window.activateWindow()
    qtbot.keyClick(window, Qt.Key_2, Qt.ControlModifier)
    assert expanded(window) == [False, True]
    qtbot.keyClick(window, Qt.Key_1, Qt.ControlModifier)
    assert expanded(window) == [True, False]


def test_collapsed_headers_show_summaries(qtbot, window):
    temp_summary = window.temperature_section.header.summary
    assert temp_summary.text() == "No readings yet"
    window.temperature_panel.add_reading(1.0, {1: 44.3, 2: 3.2, 5: 0.85, 6: 0.0118})
    assert "MXC 11.80 mK" in temp_summary.text()
    assert "50K flange 44.300 K" in temp_summary.text()
    # Expanded headers carry no summary; the collapsed sweep header shows the sweep title.
    window.views.set_current(1)
    assert temp_summary.text() == ""
    assert window.sweep_section.header.summary.text() == "No data yet"


def test_run_continues_while_sweep_view_collapsed(qtbot, window, tmp_path):
    connect(qtbot, window)
    window.views.set_current(1)
    window.split_check.setChecked(True)
    window.window_box.setValue(3.5)
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    wait_until_idle(qtbot, window)
    assert len(list((tmp_path / "VNA_data").glob("*.csv"))) == 2
    assert window.sweep_section.header.summary.text().startswith("Live · sweep 2 · S21")
    window.views.set_current(0)
    assert len(window.panels.curves["S21"].xData) == 51


def test_accordion_with_three_sections(qtbot):
    from PySide6.QtWidgets import QLabel

    from vna_ra.gui.accordion import Accordion

    acc = Accordion()
    qtbot.addWidget(acc)
    secs = [acc.add_section(f"S{i}", QLabel(str(i))) for i in range(3)]
    changes = []
    acc.current_changed.connect(changes.append)
    assert acc.current() == 0 and [s.is_expanded() for s in secs] == [True, False, False]
    qtbot.mouseClick(secs[2].header, Qt.LeftButton)
    assert [s.is_expanded() for s in secs] == [False, False, True]
    qtbot.mouseClick(secs[2].header, Qt.LeftButton)  # collapse -> next (wraps to 0)
    assert acc.current() == 0
    assert changes == [2, 0]
    with pytest.raises(IndexError):
        acc.set_current(3)


# ------------------------------------------------------------------ remembered settings
def _ini(tmp_path):
    from PySide6.QtCore import QSettings
    return QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)


def _open(qtbot, tmp_path, **kw):
    w = MainWindow(simulate=True, transport_factory=Factory(), monitor_temperatures=False,
                   settings=_ini(tmp_path), **kw)
    qtbot.addWidget(w)
    return w


def test_settings_survive_restart(qtbot, tmp_path, warnings):
    w = _open(qtbot, tmp_path)
    w.start_box.setValue(55.5)
    w.stop_box.setValue(71.25)
    w.rbw_box.setValue(200)
    w.points_box.setValue(10000)
    w.runtime_box.setValue(0.2)
    w.power_check.setChecked(True)
    w.power_box.setValue(-25)
    w.split_check.setChecked(True)
    w.window_box.setValue(0.5)
    w.sparam_selector.set_selected(["S21", "S11"])
    w.completion_combo.setCurrentIndex(1)
    w.resource_combo.setCurrentText("TCPIP::10.0.0.5::INSTR")
    w.data_dir_edit.setText(str(tmp_path / "elsewhere"))
    w.bluefors_check.setChecked(False)
    w.bluefors_edit.setText("http://10.1.1.1:5001")
    w.close()  # closeEvent -> shutdown -> save

    w2 = _open(qtbot, tmp_path)
    s = w2.settings_from_ui()
    assert (s.start_hz, s.stop_hz, s.rbw_hz, s.points) == (55.5e6, 71.25e6, 200, 10000)
    assert s.runtime_hr == 0.2 and s.power_dbm == -25
    assert s.split_sweep and s.window_hz == 0.5e6
    assert s.s_params == ("S21", "S11")
    assert w2.completion_combo.currentIndex() == 1
    assert w2.resource_combo.currentText() == "TCPIP::10.0.0.5::INSTR"
    assert w2.data_dir_edit.text() == str(tmp_path / "elsewhere")
    assert not w2.bluefors_check.isChecked()
    assert w2.bluefors_edit.text() == "http://10.1.1.1:5001"
    assert w2._bf_source[0] == "http://10.1.1.1:5001"
    w2.shutdown()


def test_explicit_arguments_override_saved(qtbot, tmp_path, warnings):
    w = _open(qtbot, tmp_path)
    w.data_dir_edit.setText(str(tmp_path / "saved"))
    w.resource_combo.setCurrentText("SAVED::INSTR")
    w.shutdown()
    w2 = _open(qtbot, tmp_path, resource="CLI::INSTR", data_dir=tmp_path / "cli")
    assert w2.resource_combo.currentText() == "CLI::INSTR"
    assert w2.data_dir_edit.text() == str(tmp_path / "cli")
    w2.shutdown()


def test_bad_saved_values_fall_back_to_defaults(qtbot, tmp_path, warnings):
    ini = _ini(tmp_path)
    ini.setValue("sweep/points", "not a number")
    ini.setValue("sweep/start_mhz", "58")
    ini.setValue("instrument/completion", "bogus")
    ini.sync()
    w = _open(qtbot, tmp_path)
    assert w.points_box.value() == config.DEFAULT_POINTS
    assert w.start_box.value() == 58
    assert w.completion_combo.currentIndex() == 0
    w.shutdown()


# ------------------------------------------------------------------ infinity mode
def test_infinity_toggle_flashes_alarm_then_clears(qtbot, window):
    window.infinity_alarm.duration_ms = 300
    assert not window.infinity_alarm.active
    window.infinite_check.setChecked(True)
    assert window.infinity_alarm.active
    assert window.infinity_alarm.geometry() == window.rect()
    assert "FOREVER" in window.infinity_alarm.details
    assert not window.runtime_box.isEnabled()
    assert window.settings_from_ui().infinite
    qtbot.waitUntil(lambda: not window.infinity_alarm.active, timeout=2000)


def test_infinity_alarm_click_dismisses_and_untick_clears(qtbot, window):
    window.infinite_check.setChecked(True)
    qtbot.mouseClick(window.infinity_alarm, Qt.LeftButton)
    assert not window.infinity_alarm.active
    window.infinite_check.setChecked(False)
    window.infinite_check.setChecked(True)
    window.infinite_check.setChecked(False)
    assert not window.infinity_alarm.active
    assert window.runtime_box.isEnabled()


def test_infinite_run_until_stop(qtbot, window):
    connect(qtbot, window)
    window.runtime_box.setValue(0.0001)  # would end after 0.36 s if not infinite
    window.infinite_check.setChecked(True)
    window.infinity_alarm.dismiss()
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    qtbot.waitUntil(lambda: window.files_list.count() >= 3, timeout=15_000)
    qtbot.wait(600)
    assert window.is_running
    assert window.remaining_metric.text() == "∞"
    assert window.progress.maximum() == 0  # busy bar
    assert not window.infinite_check.isEnabled()
    qtbot.mouseClick(window.stop_button, Qt.LeftButton)
    wait_until_idle(qtbot, window)
    assert window.progress.maximum() == 100
    assert "Stopped by user" in window.statusBar().currentMessage()


# ------------------------------------------------------------------ power sweep mode
def test_mode_switch_shows_power_sweep_fields(window):
    form = window._sweep_form
    assert window.fixed_mode_button.isChecked() and not window.is_power_sweep()
    assert form.isRowVisible(window.power_box)
    assert not form.isRowVisible(window.power_start_box)

    window.power_mode_button.click()
    assert window.is_power_sweep() and not window.fixed_mode_button.isChecked()
    assert not form.isRowVisible(window.power_box)
    for w in (window.power_start_box, window.power_stop_box, window.power_step_box,
              window.sweeps_per_power_box, window.power_plan_label):
        assert form.isRowVisible(w)
    assert not window.runtime_box.isEnabled()  # a power sweep has no runtime
    assert "repeat power sweep" in window.infinite_check.text()

    window.fixed_mode_button.click()
    assert not window.is_power_sweep()
    assert form.isRowVisible(window.power_box) and window.runtime_box.isEnabled()


def test_power_plan_preview(window):
    window.set_power_sweep(True)
    window.power_start_box.setValue(-30)
    window.power_stop_box.setValue(0)
    window.power_step_box.setValue(7)
    text = window.power_plan_label.text()
    assert text.startswith("5 levels: -30, -23, -16, -9, -2 dBm")
    assert "5 sweeps in total" in text and "stops at -2 dBm" in text
    window.split_check.setChecked(True)
    window.window_box.setValue(3.0)  # 3 windows over 60-67 MHz
    window.sweeps_per_power_box.setValue(2)
    assert "30 sweeps in total" in window.power_plan_label.text()


def test_settings_from_ui_power_sweep(window):
    window.set_power_sweep(True)
    window.power_start_box.setValue(-50)
    window.power_stop_box.setValue(-20)
    window.power_step_box.setValue(10)
    window.sweeps_per_power_box.setValue(3)
    s = window.settings_from_ui()
    assert s.power_sweep and s.power_levels == [-50, -40, -30, -20]
    assert s.sweeps_per_power == 3
    window.set_power_sweep(False)
    assert not window.settings_from_ui().power_sweep


def test_gui_power_sweep_then_back_to_fixed(qtbot, window, tmp_path, factory):
    connect(qtbot, window)
    sim = factory.created[-1]
    sim.power_dbm = -12.0
    window.set_power_sweep(True)
    window.power_start_box.setValue(-40)
    window.power_stop_box.setValue(-30)
    window.power_step_box.setValue(5)
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    assert window.is_running
    assert not window.power_mode_button.isEnabled() and not window.fixed_mode_button.isEnabled()
    window.set_power_sweep(False)  # ignored while running
    assert window.is_power_sweep()
    wait_until_idle(qtbot, window)

    files = sorted((tmp_path / "VNA_data").glob("*.csv"))
    assert [f.name.rsplit("_", 1)[1] for f in files] == ["-40dBm.csv", "-35dBm.csv",
                                                         "-30dBm.csv"]
    assert window.remaining_metric.text() == "0 sweeps"
    assert window.progress.value() == 100
    assert "Finished all power levels" in window.statusBar().currentMessage()
    assert "-30 dBm (3/3)" in window.sparam_title.text()
    assert sim.power_dbm == -12.0  # power given back after the sweep
    assert window.power_mode_button.isEnabled()

    # back to normal mode: fixed-power timed run, stopped by hand
    window.set_power_sweep(False)
    window.runtime_box.setValue(1.0)
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    qtbot.waitUntil(lambda: window.files_list.count() >= 4, timeout=15_000)
    qtbot.mouseClick(window.stop_button, Qt.LeftButton)
    wait_until_idle(qtbot, window)
    newest = sorted((tmp_path / "VNA_data").glob("*.csv"))[-1]
    assert newest.name.endswith("Hz.csv")
    assert "Stopped by user" in window.statusBar().currentMessage()


def test_power_sweep_settings_survive_restart(qtbot, tmp_path, warnings):
    w = _open(qtbot, tmp_path)
    w.set_power_sweep(True)
    w.power_start_box.setValue(-60)
    w.power_stop_box.setValue(-45)
    w.power_step_box.setValue(2.5)
    w.sweeps_per_power_box.setValue(4)
    w.close()

    w2 = _open(qtbot, tmp_path)
    s = w2.settings_from_ui()
    assert s.power_sweep
    assert (s.power_start_dbm, s.power_stop_dbm, s.power_step_dbm, s.sweeps_per_power) == \
        (-60, -45, 2.5, 4)
    w2.set_power_sweep(False)
    w2.close()
    w3 = _open(qtbot, tmp_path)
    assert not w3.is_power_sweep()
    w3.shutdown()


def test_single_sweep_mode(qtbot, window, tmp_path):
    connect(qtbot, window)
    window.infinite_check.setChecked(True)
    window.set_sweep_mode("single")
    assert window.sweep_mode() == "single"
    assert not window.infinite_check.isEnabled() and not window.runtime_box.isEnabled()
    assert window._sweep_form.isRowVisible(window.power_box)
    s = window.settings_from_ui()
    assert s.single and not s.infinite
    qtbot.mouseClick(window.start_button, Qt.LeftButton)
    wait_until_idle(qtbot, window)
    assert len(list((tmp_path / "VNA_data").glob("*.csv"))) == 1
    assert "Single sweep finished" in window.statusBar().currentMessage()
    assert window.progress.value() == 100
    window.set_sweep_mode("fixed")
    assert window.infinite_check.isEnabled()
    window.infinite_check.setChecked(False)
    with pytest.raises(ValueError):
        window.set_sweep_mode("bogus")


def test_single_mode_survives_restart(qtbot, tmp_path, warnings):
    w = _open(qtbot, tmp_path)
    w.set_sweep_mode("single")
    w.close()
    w2 = _open(qtbot, tmp_path)
    assert w2.sweep_mode() == "single"
    w2.shutdown()
