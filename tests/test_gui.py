from __future__ import annotations

import math

import pytest

pytest.importorskip("pytestqt")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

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
