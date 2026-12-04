"""Zurich UHF: units, segment planning, the run engine (on the simulator) and the GUI tab."""

from __future__ import annotations

import csv
import importlib.util
import math
import threading
from pathlib import Path

import numpy as np
import pytest

from vna_ra.zurich.driver import ZurichUHF
from vna_ra.zurich.engine import (MAX_VPK, ChannelConfig, ChannelRunner, DeadlineStopEvent,
                                  RunConfig, RunEvents, Route, Segment, ZurichRun, align_to,
                                  plan_segments, route_collisions, sweeper_config)
from vna_ra.zurich.simulator import SimulatedLabOne
from vna_ra.zurich.units import (dbm_to_vpk, make_power_values, parse_power_list, power_to_vpk,
                                 sanitize_filename, unique_file_path, vpk_to_dbm)


# ------------------------------------------------------------------ helpers
def read_csv(path: Path) -> tuple[dict[str, str], list[str], np.ndarray]:
    meta, header, rows = {}, None, []
    with Path(path).open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            if row[0].startswith("# ") and header is None:
                if row[0] != "# Metadata":
                    meta[row[0][2:]] = row[1] if len(row) > 1 else ""
                continue
            if header is None:
                header = row
                continue
            rows.append([float(v) if v else math.nan for v in row])
    return meta, header, np.array(rows)


class Recorder(RunEvents):
    def __init__(self):
        self.logs, self.statuses, self.traces, self.saved = [], [], [], []
        self.finished = threading.Event()
        self.outcomes = None

    def on_log(self, channel, message):
        self.logs.append((channel, message))

    def on_status(self, channel, option, status):
        self.statuses.append((channel, option, status))

    def on_trace(self, channel, result):
        self.traces.append((channel, result))

    def on_saved(self, channel, path):
        self.saved.append((channel, Path(path)))

    def on_finished(self, outcomes):
        self.outcomes = outcomes
        self.finished.set()


@pytest.fixture
def sim():
    return SimulatedLabOne()


def connect(sim, n=1):
    drivers = {}
    for i in range(1, n + 1):
        d = ZurichUHF(core=sim)
        d.connect("DEV2000")
        drivers[i] = d
    return drivers


def segs(*rows):
    return [Segment(i + 1, True, *r) for i, r in enumerate(rows)]


def channel(index=1, segments=None, **kw):
    route = Route(1, 1, 4, 1) if index == 1 else Route(2, 2, 8, 2)
    return ChannelConfig(index, route, segments or segs((5.1e6, 5.3e6, 51, -30, -20, 5)),
                         gap_s=0, **kw)


def run_engine(drivers, channels, run, timeout=30):
    rec = Recorder()
    z = ZurichRun(drivers, channels, run, rec)
    z.start()
    assert rec.finished.wait(timeout), "run did not finish"
    return z, rec


def amplitude_writes(sim, demod=3, output=0):
    path = f"/dev2000/sigouts/{output}/amplitudes/{demod}"
    return [v for p, v in sim.writes if p == path]


# ------------------------------------------------------------------ units
def test_dbm_conversions():
    assert dbm_to_vpk(0) == pytest.approx(0.316227766)
    assert dbm_to_vpk(-30) == pytest.approx(0.01, rel=1e-3)
    assert vpk_to_dbm(dbm_to_vpk(-17.5)) == pytest.approx(-17.5)
    assert power_to_vpk(250, "mVpk") == pytest.approx(0.25)
    assert power_to_vpk(1, "Vrms") == pytest.approx(math.sqrt(2))
    with pytest.raises(ValueError):
        power_to_vpk(1, "W")


@pytest.mark.parametrize("start, stop, step, expected", [
    (-30, -10, 10, [-30, -20, -10]),
    (-10, -30, 10, [-10, -20, -30]),
    (-30, -10, -10, [-30, -20, -10]),
    (-30, -25, 2, [-30, -28, -26]),
    (0.1, 0.3, 0.1, [0.1, 0.2, 0.3]),
])
def test_make_power_values(start, stop, step, expected):
    assert make_power_values(start, stop, step) == pytest.approx(expected)


def test_make_power_values_has_no_float_drift():
    values = make_power_values(-30, -20, 0.1)
    assert len(values) == 101 and values[10] == -29.0 and values[-1] == -20.0


def test_parse_power_list():
    assert parse_power_list("-30, -20,-10") == [-30, -20, -10]
    assert parse_power_list("5,5") == [5, 5]
    for bad in ("", "1,,2", "a", "nan"):
        with pytest.raises(ValueError):
            parse_power_list(bad)


def test_sanitize_and_unique(tmp_path):
    assert sanitize_filename(' a<b>  c:"d"/e ') == "a_b_c_d_e"
    p = tmp_path / "x.csv"
    assert unique_file_path(p) == p
    p.write_text("")
    assert unique_file_path(p).name == "x_001.csv"


# ------------------------------------------------------------------ planning
def test_plan_uses_first_power_without_power_sweep():
    [plan] = plan_segments(channel(), power_sweep=False)
    assert plan.power_values == [-30]
    [plan] = plan_segments(channel(), power_sweep=True)
    assert plan.power_values == [-30, -25, -20]


def test_plan_list_mode_and_skips_disabled():
    ch = channel(segments=[Segment(1, False, 1e6, 2e6, 11),
                           Segment(2, True, 3e6, 4e6, 11, power_list="-40, -35")],
                 power_mode="List")
    [plan] = plan_segments(ch, power_sweep=True)
    assert plan.option == 2 and plan.power_values == [-40, -35]
    assert plan_segments(ch, power_sweep=False)[0].power_values == [-40]


@pytest.mark.parametrize("segment, kw, message", [
    (Segment(1, True, 1e6, 2e6, 1), {}, "at least 2 points"),
    (Segment(1, True, None, 2e6, 11), {}, "Option 1: invalid"),
    (Segment(1, True, 2e6, 2e6, 11), {}, "same"),
    (Segment(1, True, -1e6, 2e6, 11), {}, "positive"),
    (Segment(1, True, 1e6, 2e6, 11, power_start=20), {}, "Vpk output limit"),
    (Segment(1, True, 1e6, 2e6, 11, power_start=-5), {"power_unit": "Vpk"}, "negative"),
    (Segment(3, False, 1e6, 2e6, 11), {}, "enable at least one"),
])
def test_plan_rejects(segment, kw, message):
    with pytest.raises(ValueError, match=message):
        plan_segments(channel(segments=[segment], **kw), power_sweep=False)


def test_max_amplitude_constant():
    assert power_to_vpk(MAX_VPK, "Vpk") == MAX_VPK
    plan_segments(channel(segments=[Segment(1, True, 1e6, 2e6, 11, power_start=1500)],
                          power_unit="mVpk"), power_sweep=False)  # exactly at the limit


def test_route_collisions():
    a, b = channel(1), channel(2)
    assert route_collisions([a, b]) == ([], [])
    b.route = Route(1, 1, 4, 2)
    errors, warnings = route_collisions([a, b])
    assert any("output" in e for e in errors) and any("demodulator" in e for e in errors)
    assert warnings and "input" in warnings[0]


def test_sweeper_config_matches_original():
    [plan] = plan_segments(channel(point_type="Logarithmic"), power_sweep=False)
    cfg = sweeper_config(plan, channel(point_type="Logarithmic"), scan=3)
    assert cfg == {"start": 5.1e6, "stop": 5.3e6, "samplecount": 51, "xmapping": 1, "scan": 3,
                   "bandwidthcontrol": 2, "bandwidthoverlap": 0, "settling/time": 0,
                   "settling/inaccuracy": 0.001, "averaging/tc": 10, "averaging/sample": 10}


def test_align_to():
    f = np.array([1.0, 2.0, 3.0])
    v = np.array([10.0, 20.0, 30.0])
    assert list(align_to(f, f, v)) == [10, 20, 30]
    assert list(align_to(f, f[::-1], v)) == [30, 20, 10]
    out = align_to(f, np.array([1.0, 3.0]), np.array([5.0, 7.0]))
    assert out[0] == 5 and math.isnan(out[1]) and out[2] == 7


def test_deadline_event():
    t = [0.0]
    user = threading.Event()
    ev = DeadlineStopEvent(user, deadline=10.0, clock=lambda: t[0])
    assert not ev.is_set()
    t[0] = 10.0
    assert ev.is_set() and ev.deadline_reached
    user2 = threading.Event()
    user2.set()
    ev2 = DeadlineStopEvent(user2, 1e9)
    assert ev2.is_set() and not ev2.deadline_reached


# ------------------------------------------------------------------ engine
def test_single_scan_writes_one_csv(sim, tmp_path):
    drivers = connect(sim)
    ch = channel(segments=segs((5.1e6, 5.3e6, 51, -30), (5.0e6, 5.05e6, 21, -20)))
    z, rec = run_engine(drivers, [ch], RunConfig(data_dir=tmp_path, file_text="cooldown 3"))
    assert rec.outcomes == {1: "complete"}
    [path] = [p for _, p in rec.saved]
    assert path.parent == tmp_path / "Sweep1_Data"
    assert path.name.endswith("_Sweep1_F_SegmentStartPowers_cooldown_3_single.csv")
    meta, header, data = read_csv(path)
    assert header[:5] == ["Option1_Frequency_Hz", "Option1_Forward_Amplitude_R",
                          "Option1_Forward_Phase_deg", "Option1_Backward_Amplitude_R",
                          "Option1_Backward_Phase_deg"]
    assert header[5] == "Option2_Frequency_Hz" and len(header) == 10
    assert data.shape[0] == 51
    assert data[0, 0] == 5.1e6 and data[-1, 0] == 5.3e6
    assert np.isnan(data[0, 3])  # forward only
    assert np.isnan(data[30, 5])  # option 2 has only 21 rows
    assert meta["Module"] == "Single Scan" and meta["Device"] == "DEV2000"
    assert meta["Option 2 power values"] == "-20"
    assert meta["Selected demodulator"] == "4"
    assert (path.with_name(path.stem + "_log.txt")).exists()
    # each segment's power, then the amplitude from before the run
    writes = amplitude_writes(sim)
    assert writes == pytest.approx([dbm_to_vpk(-30), dbm_to_vpk(-20), 0.1])
    assert sim.nodes["/dev2000/sigouts/0/amplitudes/3"] == 0.1
    assert ("Completed" in {s for _, _, s in rec.statuses})


def test_power_sweep_writes_one_file_per_option(sim, tmp_path):
    drivers = connect(sim)
    ch = channel(segments=segs((5.1e6, 5.3e6, 51, -30, -20, 5), (5.0e6, 5.05e6, 21, -40, -35, 5)),
                 direction="Bidirectional")
    _, rec = run_engine(drivers, [ch], RunConfig(data_dir=tmp_path, power_sweep=True))
    paths = sorted(p for _, p in rec.saved)
    assert [p.parent.name for p in paths] == ["Option01", "Option02"]
    assert paths[0].name.endswith("_Sweep1_B_PowerSweep_single_Option01.csv")
    meta, header, data = read_csv(paths[0])
    assert header[:2] == ["Option01_P001_-30dBm_Frequency_Hz",
                          "Option01_P001_-30dBm_Forward_Amplitude_R"]
    assert header[10] == "Option01_P003_-20dBm_Frequency_Hz" and len(header) == 15
    assert meta["Saved option"] == "1" and meta["Saved option power trace count"] == "3"
    # backward sweep aligned to the forward axis
    assert not np.isnan(data[:, 3]).any()
    assert np.allclose(data[:, 3], data[:, 1], rtol=0.2)
    # more power -> more signal
    assert np.nanmedian(data[:, 11]) > np.nanmedian(data[:, 1])
    assert len(amplitude_writes(sim)) == 5 + 1
    assert [s.params["scan"] for s in sim.sweepers[:2]] == [0, 3]


def test_restore_amplitude_can_be_switched_off(sim, tmp_path):
    drivers = connect(sim)
    run_engine(drivers, [channel()], RunConfig(data_dir=tmp_path, restore_amplitude=False))
    assert amplitude_writes(sim) == pytest.approx([dbm_to_vpk(-30)])


def test_repeat_runs_until_stopped(sim, tmp_path):
    drivers = connect(sim)
    rec = Recorder()
    z = ZurichRun(drivers, [channel()], RunConfig(mode="repeat", data_dir=tmp_path), rec)
    z.start()
    deadline = threading.Event()
    for _ in range(200):
        if len(rec.saved) >= 3:
            break
        deadline.wait(0.02)
    z.stop()
    assert rec.finished.wait(10)
    assert rec.outcomes == {1: "stopped"}
    names = sorted(p.name for _, p in rec.saved)
    assert names[0].endswith("_continuous_0001.csv") and names[2].endswith("_continuous_0003.csv")
    assert sim.nodes["/dev2000/sigouts/0/amplitudes/3"] == 0.1


def test_kinetics_cycles(sim, tmp_path):
    drivers = connect(sim)
    run = RunConfig(mode="kinetics", dwell_s=0.4, wait_s=0.05, cycle_limit=2, data_dir=tmp_path)
    _, rec = run_engine(drivers, [channel()], run)
    assert rec.outcomes == {1: "complete"}
    names = sorted(p.name for _, p in rec.saved)
    assert len(names) == 2
    assert names[0].endswith("_0001.csv") and names[1].endswith("_0002.csv")
    meta, _, _ = read_csv(rec.saved[0][1])
    assert meta["Module"] == "Continuous Sweep" and meta["Continuous sweep index"] == "1"
    assert meta["Continuous dwell s"] == "0.4" and meta["Continuous incomplete"] == "False"


def test_kinetics_repeat_spectra(sim, tmp_path):
    sim.sweep_duration_s = 0.05
    drivers = connect(sim)
    run = RunConfig(mode="kinetics", dwell_s=0.6, wait_s=0, cycle_limit=1, repeat_spectra=True,
                    data_dir=tmp_path)
    _, rec = run_engine(drivers, [channel()], run)
    names = [p.name for _, p in rec.saved]
    assert len(names) >= 2
    # one file per spectrum within the dwell: cycle 0001, spectra 001, 002, ...
    for k, name in enumerate(names, 1):
        assert f"_0001_{k:03d}" in name, name
    assert all("incomplete" not in n for n in names[:-1])


def test_kinetics_dwell_cuts_a_long_sweep(sim, tmp_path):
    sim.sweep_duration_s = 5.0
    drivers = connect(sim)
    run = RunConfig(mode="kinetics", dwell_s=0.4, wait_s=0, cycle_limit=1, data_dir=tmp_path)
    _, rec = run_engine(drivers, [channel()], run)
    assert rec.outcomes == {1: "complete"}
    [path] = [p for _, p in rec.saved]
    assert path.name.endswith("_0001_incomplete.csv")
    assert read_csv(path)[0]["Incomplete"] == "True"
    assert any(s == "Incomplete" for _, _, s in rec.statuses)
    assert sim.sweepers[0].finished_early


def test_two_routes_in_parallel(sim, tmp_path):
    drivers = connect(sim, 2)
    _, rec = run_engine(drivers, [channel(1), channel(2)], RunConfig(data_dir=tmp_path))
    assert rec.outcomes == {1: "complete", 2: "complete"}
    assert {p.parent.name for _, p in rec.saved} == {"Sweep1_Data", "Sweep2_Data"}
    assert amplitude_writes(sim, demod=7, output=1)  # route 2 wrote its own node


def test_colliding_routes_are_refused(sim, tmp_path):
    drivers = connect(sim, 2)
    b = channel(2)
    b.route = Route(1, 2, 8, 2)
    with pytest.raises(ValueError, match="same output"):
        ZurichRun(drivers, [channel(1), b], RunConfig(data_dir=tmp_path), Recorder())


def test_preflight_error(sim, tmp_path):
    sim.nodes["/dev2000/demods/3/enable"] = 0
    drivers = connect(sim)
    _, rec = run_engine(drivers, [channel()], RunConfig(data_dir=tmp_path))
    assert rec.outcomes == {1: "error"}
    assert any("Demod 4 is disabled" in m for _, m in rec.logs)
    assert not rec.saved and not amplitude_writes(sim)


def test_error_mid_run_saves_partial(sim, tmp_path):
    drivers = connect(sim)
    calls = {"n": 0}
    original = drivers[1].run_sweeper_trace

    def flaky(**kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("LabOne sweeper timed out after 1800 s.")
        return original(**kw)

    drivers[1].run_sweeper_trace = flaky
    ch = channel(segments=segs((5.1e6, 5.3e6, 21, -30), (5.0e6, 5.05e6, 21, -20)))
    _, rec = run_engine(drivers, [ch], RunConfig(data_dir=tmp_path))
    assert rec.outcomes == {1: "error"}
    [path] = [p for _, p in rec.saved]
    assert path.name.endswith("_error_partial.csv")
    assert read_csv(path)[0]["Saved after channel error"] == "True"
    assert sim.nodes["/dev2000/sigouts/0/amplitudes/3"] == 0.1  # still restored


def test_runner_preflight_warns_when_output_off(sim):
    sim.nodes["/dev2000/sigouts/0/on"] = 0
    [driver] = connect(sim).values()
    runner = ChannelRunner(driver, channel(), RunConfig(), threading.Event(), Recorder())
    runner.preflight()
    assert any("Output 1 is OFF" in line for line in runner.log_lines)


# ------------------------------------------------------------------ GUI tab
pytest.importorskip("pytestqt")
from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402

from vna_ra.gui.main_window import MainWindow  # noqa: E402


@pytest.fixture
def warnings(monkeypatch):
    calls = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: calls.append(a[1:3]))
    return calls


@pytest.fixture
def window(qtbot, tmp_path, warnings):
    w = MainWindow(simulate=True, data_dir=tmp_path / "VNA_data", monitor_temperatures=False)
    qtbot.addWidget(w)
    w.show()
    yield w
    w.shutdown(timeout_ms=10_000)


def panel_ready(qtbot, w):
    z = w.zurich_panel
    w.instrument_tabs.setCurrentIndex(1)
    qtbot.mouseClick(z.connect_button, Qt.LeftButton)
    assert z.is_connected
    z.routes[1].gap_box.setValue(0)
    t = z.routes[1].table
    t.item(0, t.F_START).setText("5.1")
    t.item(0, t.F_STOP).setText("5.3")
    t.item(0, t.POINTS).setText("51")
    return z


@pytest.mark.gui
def test_tabs_and_defaults(window, tmp_path):
    assert window.instrument_tabs.count() == 2
    z = window.zurich_panel
    assert z.data_dir_edit.text() == str(tmp_path / "UHF_data")
    assert not z.start_button.isEnabled() and z.connect_button.isEnabled()
    assert z.routes[1].route() == Route(1, 1, 4, 1)
    assert z.routes[2].route() == Route(2, 2, 8, 2) and not z.routes[2].enabled
    assert z.route_tabs.tabText(1) == "Sweep 2 (off)"
    assert not z.kinetics_widget.isVisible()
    z.set_mode("kinetics")
    window.instrument_tabs.setCurrentIndex(1)
    assert z.kinetics_widget.isVisible()


@pytest.mark.gui
def test_segment_table_frequency_units(window):
    t = window.zurich_panel.routes[1].table
    t.item(0, t.F_START).setText("0.5")  # bare number: read in MHz (the Unit combo)
    assert t.item(0, t.F_START).text() == "500 kHz"
    assert t.item(0, t.F_START).data(Qt.UserRole) == 500e3
    t.item(0, t.F_STOP).setText("1500")
    assert t.item(0, t.F_STOP).text() == "1.5 GHz"
    window.zurich_panel.routes[1].unit_combo.setCurrentText("kHz")
    t.item(0, t.F_STOP).setText("750")
    assert t.item(0, t.F_STOP).text() == "750 kHz"
    t.item(0, t.F_STOP).setText("2 GHz")
    assert t.item(0, t.F_STOP).data(Qt.UserRole) == 2e9
    t.item(0, t.POINTS).setText("1e3")
    assert t.item(0, t.POINTS).text() == "1000"
    t.item(0, t.F_START).setText("lots")
    with pytest.raises(ValueError, match="Option 1: cannot read F start"):
        t.segments()


@pytest.mark.gui
def test_power_sweep_run_from_the_tab(qtbot, window, tmp_path):
    z = panel_ready(qtbot, window)
    t = z.routes[1].table
    t.item(0, t.P_STOP).setText("-20")
    t.item(0, t.P_STEP).setText("5")
    z.power_sweep_check.setChecked(True)
    z.operator_edit.setText("test operator")
    qtbot.mouseClick(z.start_button, Qt.LeftButton)
    qtbot.waitUntil(lambda: not z.is_running, timeout=20_000)
    files = list((tmp_path / "UHF_data" / "Sweep1_Data" / "Option01").glob("*.csv"))
    assert len(files) == 1
    meta, header, _ = read_csv(files[0])
    assert len(header) == 15 and meta["Data taken by"] == "test operator"
    assert t.item(0, t.STATUS).text() == "Completed"  # not reset when the table unlocks
    assert z.routes[1].progress.value() == 100
    assert "Run finished (Sweep 1: complete)" in z.log_view.toPlainText()
    assert "power sweep" in z.plot_title.text()
    assert len(z.amp_plot.listDataItems()) == 3
    assert z.save_csv_button.isEnabled()
    png = z.save_png()
    assert png.exists() and png.suffix == ".png"
    # Zurich messages stay out of the VNA tab's message panel
    assert "Sweep1" not in window.log_view.toPlainText()


@pytest.mark.gui
def test_stop_repeat_run(qtbot, window, tmp_path):
    z = panel_ready(qtbot, window)
    z.set_mode("repeat")
    qtbot.mouseClick(z.start_button, Qt.LeftButton)
    assert z.is_running and not z.start_button.isEnabled()
    assert not z.routes[1].output_combo.isEnabled()
    qtbot.waitUntil(lambda: len(list((tmp_path / "UHF_data").rglob("*.csv"))) >= 2,
                    timeout=20_000)
    qtbot.mouseClick(z.stop_button, Qt.LeftButton)
    qtbot.waitUntil(lambda: not z.is_running, timeout=20_000)
    assert "Sweep 1: stopped" in z.log_view.toPlainText()
    assert z.start_button.isEnabled() and z.routes[1].output_combo.isEnabled()


@pytest.mark.gui
def test_invalid_table_is_reported(qtbot, window, warnings):
    z = panel_ready(qtbot, window)
    t = z.routes[1].table
    t.item(0, t.POINTS).setText("1")
    qtbot.mouseClick(z.start_button, Qt.LeftButton)
    assert not z.is_running
    assert warnings and "at least 2 points" in warnings[-1][1]


@pytest.mark.gui
def test_two_routes_from_the_tab(qtbot, window, tmp_path):
    z = panel_ready(qtbot, window)
    z.routes[2].enable_check.setChecked(True)
    assert z.route_tabs.tabText(1) == "Sweep 2"
    z.routes[2].gap_box.setValue(0)
    t2 = z.routes[2].table
    t2.item(0, t2.F_START).setText("5.15")
    t2.item(0, t2.F_STOP).setText("5.25")
    qtbot.mouseClick(z.start_button, Qt.LeftButton)
    qtbot.waitUntil(lambda: not z.is_running, timeout=20_000)
    assert len(list((tmp_path / "UHF_data" / "Sweep2_Data").glob("*.csv"))) == 1
    z.route_tabs.setCurrentIndex(1)
    assert z.showing_label.text() == "Showing Sweep 2"
    assert z.routes[2].state_labels["Demod"].text() == "Demod 8"


@pytest.mark.gui
def test_zurich_settings_survive_restart(qtbot, tmp_path, warnings):
    ini = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    w = MainWindow(simulate=True, data_dir=tmp_path / "VNA_data", monitor_temperatures=False,
                   settings=ini)
    qtbot.addWidget(w)
    z = w.zurich_panel
    z.set_mode("kinetics")
    z.dwell_box.setValue(120)
    z.power_sweep_check.setChecked(True)
    z.file_text_edit.setText("run7")
    z.routes[2].enable_check.setChecked(True)
    z.routes[2].demod_combo.setCurrentText("6")
    z.routes[1].power_mode_combo.setCurrentText("List")
    t = z.routes[1].table
    t.item(2, t.USE).setCheckState(Qt.Checked)
    t.item(2, t.F_START).setText("250 kHz")
    t.item(2, t.F_STOP).setText("300 kHz")
    t.item(2, t.P_LIST).setText("-40, -20")
    w.close()

    w2 = MainWindow(simulate=True, data_dir=tmp_path / "VNA_data", monitor_temperatures=False,
                    settings=QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat))
    qtbot.addWidget(w2)
    z2 = w2.zurich_panel
    assert z2.mode() == "kinetics" and z2.dwell_box.value() == 120
    assert z2.power_sweep_check.isChecked() and z2.file_text_edit.text() == "run7"
    assert z2.routes[2].enabled and z2.routes[2].route().demod == 6
    seg = z2.routes[1].table.segment(2)
    assert seg.enabled and seg.start_hz == 250e3 and seg.power_list == "-40, -20"
    assert z2.routes[1].table.isColumnHidden(z2.routes[1].table.P_START)
    w2.shutdown()


@pytest.mark.gui
@pytest.mark.skipif(importlib.util.find_spec("zhinst") is not None,
                    reason="zhinst installed: would try to reach a real LabOne server")
def test_missing_zhinst_explains_install(qtbot, window):
    z = window.zurich_panel
    z.simulate_check.setChecked(False)
    qtbot.mouseClick(z.connect_button, Qt.LeftButton)
    assert not z.is_connected
    assert "vna.bat zurich-setup" in z.log_view.toPlainText()
