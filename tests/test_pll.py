"""Zurich UHF PID/PLL recording: rates, PID read/apply, the rolling CSV recorder and the tab."""

from __future__ import annotations

import csv
import math
import threading
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

from vna_ra.zurich.driver import ZurichUHF
from vna_ra.zurich.pll import (CSV_COLUMNS, PID_FIELDS, PllRecorder, RecordConfig,
                               RecorderEvents, RollingCsv, apply_pid, bw_to_tc, format_rate,
                               format_si, is_supported_rate, nearest_rate, parse_si, pid_changes,
                               read_pid, set_demod_rate, supported_rates, tc_to_bw)
from vna_ra.zurich.simulator import SimulatedLabOne

from .conftest import FakeClock

R_13 = 1.8e9 / 2 ** 27  # 13.41 Sa/s
R_1717 = 1.8e9 / 2 ** 20  # 1.717 kSa/s


# ------------------------------------------------------------------ helpers
def read_part(path: Path) -> tuple[dict[str, str], list[str], list[list[str]]]:
    meta, header, rows = {}, None, []
    with Path(path).open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row:
                continue
            if header is None and row[0].startswith("# "):
                if row[0] != "# Metadata":
                    meta[row[0][2:]] = row[1] if len(row) > 1 else ""
                continue
            if header is None:
                header = row
                continue
            rows.append(row)
    return meta, header, rows


def column(rows, header, name) -> np.ndarray:
    i = header.index(name)
    return np.array([float(r[i]) if r[i] else math.nan for r in rows])


class Events(RecorderEvents):
    def __init__(self):
        self.logs, self.files, self.data = [], [], []
        self.finished = threading.Event()
        self.outcome = None

    def on_log(self, message):
        self.logs.append(message)

    def on_file(self, path):
        self.files.append(Path(path))

    def on_data(self, t, f, a):
        self.data.append((t, f, a))

    def on_finished(self, outcome, message):
        self.outcome = (outcome, message)
        self.finished.set()


@pytest.fixture
def fclock():
    return FakeClock(start=5000.0)


@pytest.fixture
def lab(fclock):
    """Simulated LabOne whose polls advance the fake clock instead of sleeping."""
    sim = SimulatedLabOne(clock=fclock, sleep=fclock.advance, seed=1)
    for node in ("enable",):  # PID 1 on: a PLL on Demod 4 / Osc 1
        sim.nodes[sim.path(f"pids/0/{node}")] = 1
    return sim


def driver_for(sim) -> ZurichUHF:
    d = ZurichUHF(core=sim)
    d.connect("DEV2000")
    return d


def record(sim, fclock, tmp_path, *, events=None, disk_free_gb=500.0, wall=None, **kw):
    cfg = RecordConfig(data_dir=tmp_path, reconnect_delays_s=(0.0,), **kw)
    events = events or Events()
    Usage = namedtuple("Usage", "total used free")
    rec = PllRecorder(lambda: driver_for(sim), cfg, events, clock=fclock,
                      wallclock=wall or (lambda: 1.7e9 + fclock()),
                      disk_usage=lambda _p: Usage(0, 0, disk_free_gb * 1e9))
    rec.start()
    assert rec.join(60), "recorder did not finish"
    return rec, events


def parts(rec) -> list[Path]:
    return sorted(rec.folder.glob("*_part*.csv"))


# ------------------------------------------------------------------ rates and numbers
def test_supported_rates_are_clockbase_over_powers_of_two():
    rates = supported_rates()
    assert rates == sorted(rates)
    assert any(math.isclose(r, 13.41104507446289) for r in rates)  # as read from DEV2576
    assert any(math.isclose(r, R_1717) for r in rates)
    assert math.isclose(rates[0], 1.8e9 / 2 ** 32) and math.isclose(rates[-1], 1.8e9 / 2 ** 14)
    assert all(math.isclose(b / a, 2) for a, b in zip(rates, rates[1:]))


@pytest.mark.parametrize("typed, ok", [("13.41", True), ("13.411", True), ("1.717k", True),
                                       ("1717", True), ("858.3", True), ("109.9k", True),
                                       ("1000", False), ("13", False), ("20", False)])
def test_typed_rates_are_checked(typed, ok):
    assert is_supported_rate(parse_si(typed)) is ok


def test_nearest_rate_snaps_on_a_log_scale():
    assert math.isclose(nearest_rate(1000), 1.8e9 / 2 ** 21)  # 858.3, not 1717
    assert math.isclose(nearest_rate(1300), R_1717)
    assert math.isclose(nearest_rate(13), R_13)
    assert math.isclose(nearest_rate(1e9), 1.8e9 / 2 ** 14)  # clamped to the list
    with pytest.raises(ValueError):
        nearest_rate(0)


def test_si_numbers_like_labone():
    assert format_si(R_13) == "13.41" and format_si(R_1717) == "1.717k"
    assert format_si(64.10601568e6, 10) == "64.10601568M"
    assert format_si(0.4996) == "499.6m" and format_si(-25e3) == "-25k"
    assert format_si(999.96) == "1k"
    assert format_rate(R_13) == "13.41 Sa/s"
    assert parse_si("499.6m") == pytest.approx(0.4996)
    assert parse_si("64.10601568M") == pytest.approx(64.10601568e6)
    assert parse_si("64.1 MHz") == pytest.approx(64.1e6)
    assert parse_si(" -1.2e-3 ") == pytest.approx(-1.2e-3)
    assert parse_si("13.41 Sa/s") == pytest.approx(13.41)
    assert parse_si("5 Hz") == 5 and parse_si("2 ms") == pytest.approx(2e-3)
    with pytest.raises(ValueError):
        parse_si("abc")


def test_filter_bandwidth_matches_labone():
    # LabOne shows 499.6m Hz for the 4th-order filter with tc = 0.1385752 s (DEV2576).
    assert tc_to_bw(0.1385752409696579, 4) == pytest.approx(0.4996, abs=1e-4)
    assert bw_to_tc(tc_to_bw(0.02, 3), 3) == pytest.approx(0.02)


# ------------------------------------------------------------------ PID settings
def test_read_and_apply_pid_writes_only_changes_enable_last(lab):
    d = driver_for(lab)
    current = read_pid(d, 0)
    assert set(current) == {f.node for f in PID_FIELDS}
    assert current["mode"] == 1 and current["inputchannel"] == 3
    wanted = dict(current, p=-25.0, i=-350.0, enable=0, setpoint=114.6016)
    assert {f.node for f, *_ in pid_changes(current, wanted)} == {"p", "i", "enable", "setpoint"}
    assert pid_changes(current, dict(current)) == []  # read back unchanged: nothing to write
    lab.writes.clear()
    report = apply_pid(d, 0, wanted, current)
    written = [p.rsplit("/pids/0/", 1)[1] for p, _ in lab.writes]
    assert sorted(written) == ["enable", "i", "p", "setpoint"] and written[-1] == "enable"
    assert report.readback["p"] == -25.0 and report.adjusted == []


def test_set_demod_rate_reports_what_the_device_took(lab):
    d = driver_for(lab)
    assert set_demod_rate(d, 3, 13.41) == pytest.approx(R_13)
    assert set_demod_rate(d, 3, 1000) == pytest.approx(1.8e9 / 2 ** 21)


# ------------------------------------------------------------------ rolling CSV
def test_rolling_csv_splits_by_rows_and_time(tmp_path):
    seen = []
    w = RollingCsv(tmp_path, "run", max_rows=4, max_span_s=10.0,
                   header_fn=lambda part, reason, prev: seen.append((part, reason, prev)) or
                   [("Part", part)],
                   columns=[("Time_s", "%.1f"), ("V", "%d")])
    w.write({"Time_s": [0, 1, 2, 3, 4, 5], "V": [0, 1, 2, 3, 4, 5]})
    w.write({"Time_s": [6, 20, 21], "V": [6, 7, 8]})
    w.close()
    files = sorted(tmp_path.glob("run_part*.csv"))
    assert [f.name for f in files] == ["run_part00001.csv", "run_part00002.csv",
                                       "run_part00003.csv"]
    rows = [read_part(f)[2] for f in files]
    assert rows == [[["0.0", "0"], ["1.0", "1"], ["2.0", "2"], ["3.0", "3"]],
                    [["4.0", "4"], ["5.0", "5"], ["6.0", "6"]],
                    [["20.0", "7"], ["21.0", "8"]]]
    assert [s[1] for s in seen] == ["run started", "row limit", "time limit"]
    assert seen[2][2] == "run_part00002.csv"
    assert w.rows_total == 9 and read_part(files[0])[0]["Part"] == "1"


# ------------------------------------------------------------------ recorder
def test_recording_columns_rate_and_metadata(lab, fclock, tmp_path):
    rec, ev = record(lab, fclock, tmp_path, rate=13.41, duration_s=60, operator="W. Ward")
    assert ev.outcome == ("complete", "")
    assert lab.nodes[lab.path("demods/3/rate")] == pytest.approx(R_13)
    files = parts(rec)
    assert len(files) == 1
    meta, header, rows = read_part(files[0])
    assert header == [name for name, _ in CSV_COLUMNS]
    assert header[:5] == ["Time_s", "Frequency_Hz", "Amplitude_R_Vrms", "C5_Temperature_K",
                          "C6_Temperature_K"]
    assert {r[3] for r in rows} == {r[4] for r in rows} == {"NaN"}  # Bluefors logging off
    t = column(rows, header, "Time_s")
    assert t[0] == 0 and np.diff(t) == pytest.approx(1 / R_13, abs=2e-9)
    assert len(rows) == pytest.approx(60 * R_13, abs=8)
    f = column(rows, header, "Frequency_Hz")
    assert np.all(np.abs(f - 5.2e6) < 5)  # PLL around its center
    assert column(rows, header, "Shift_Hz") == pytest.approx(f - 5.2e6)
    x, y = column(rows, header, "X_Vrms"), column(rows, header, "Y_Vrms")
    assert column(rows, header, "Amplitude_R_Vrms") == pytest.approx(np.hypot(x, y), rel=1e-8)
    assert column(rows, header, "Theta_deg") == pytest.approx(np.degrees(np.arctan2(y, x)),
                                                              abs=1e-5)
    assert set(column(rows, header, "Missing_before")) == {0}
    assert set(r[header.index("PLL_locked")] for r in rows) == {"1"}
    ticks = column(rows, header, "Timestamp_ticks")
    assert np.diff(ticks) == pytest.approx(2 ** 27)
    unix = column(rows, header, "Unix_time_s")
    assert np.diff(unix) == pytest.approx(np.diff(t), abs=2e-6)
    assert meta["Demod rate Sa/s"] == f"{R_13:.12g}" and meta["Data demodulator"] == "4"
    assert meta["PID Mode"] == "PLL" and meta["PID Input"] == "Demod Θ"
    assert meta["PID Input channel"] == "4" and meta["Data taken by"] == "W. Ward"
    assert meta["File started because"] == "run started"
    assert (rec.folder / f"{rec.stem}_log.txt").is_file()
    assert ev.data and ev.files == files


def test_rollover_keeps_time_continuous(lab, fclock, tmp_path):
    rec, ev = record(lab, fclock, tmp_path, rate=R_1717, duration_s=20, rollover_rows=10_000,
                     rollover_s=4.0)
    files = parts(rec)
    assert len(files) == 5
    times = []
    for i, f in enumerate(files, start=1):
        meta, header, rows = read_part(f)
        assert header[0] == "Time_s" and meta["Part"] == str(i)
        t = column(rows, header, "Time_s")
        assert t[-1] - t[0] < 4.0
        times.append(t)
    all_t = np.concatenate(times)
    assert np.allclose(np.diff(all_t), 1 / R_1717)  # nothing lost or repeated at a roll
    assert rec.stats()["rows_total"] == all_t.size


def test_rollover_by_rows(lab, fclock, tmp_path):
    rec, _ = record(lab, fclock, tmp_path, rate=R_1717, duration_s=3, rollover_rows=1000)
    sizes = [len(read_part(f)[2]) for f in parts(rec)]
    assert all(s == 1000 for s in sizes[:-1]) and sum(sizes) == rec.stats()["rows_total"]
    assert read_part(parts(rec)[1])[0]["File started because"] == "row limit"


def test_gaps_are_counted_and_marked(lab, fclock, tmp_path):
    ev = Events()
    original = ev.on_data

    def drop_once(t, f, a):
        original(t, f, a)
        if len(ev.data) == 3:
            lab.drop_samples = 7
    ev.on_data = drop_once
    rec, _ = record(lab, fclock, tmp_path, events=ev, rate=R_1717, duration_s=5)
    meta, header, rows = read_part(parts(rec)[0])
    missing = column(rows, header, "Missing_before")
    assert missing.sum() == 7 and np.count_nonzero(missing) == 1
    assert rec.missing_total == 7 and rec.gap_events == 1
    assert any("7 sample(s) missing" in m for m in ev.logs)


def test_lost_connection_reconnects_in_a_new_file(lab, fclock, tmp_path):
    ev = Events()
    original = ev.on_data

    def fail_once(t, f, a):
        original(t, f, a)
        if len(ev.data) == 2:
            lab.poll_failures = 2
    ev.on_data = fail_once
    rec, _ = record(lab, fclock, tmp_path, events=ev, rate=R_13, duration_s=30)
    assert ev.outcome[0] == "complete" and rec.reconnects == 2  # failed again once reconnected
    files = parts(rec)
    assert len(files) == 2
    assert read_part(files[1])[0]["File started because"] == "reconnected after a lost connection"
    t = np.concatenate([column(read_part(f)[2], read_part(f)[1], "Time_s") for f in files])
    assert np.all(np.diff(t) > 0)


def test_rate_changed_in_labone_starts_a_new_file(lab, fclock, tmp_path):
    ev = Events()
    original = ev.on_data

    def change(t, f, a):
        original(t, f, a)
        if len(ev.data) == 4:
            lab.nodes[lab.path("demods/3/rate")] = R_1717 / 2
    ev.on_data = change
    rec, _ = record(lab, fclock, tmp_path, events=ev, rate=R_1717, duration_s=5)
    files = parts(rec)
    assert len(files) == 2
    meta, header, rows = read_part(files[1])
    assert meta["File started because"] == "demodulator rate changed"
    assert float(meta["Demod rate Sa/s"]) == pytest.approx(R_1717 / 2)
    assert np.diff(column(rows, header, "Time_s")) == pytest.approx(2 / R_1717)
    assert rec.missing_total == 0


def test_requested_roll_and_unlock_are_logged(lab, fclock, tmp_path):
    ev = Events()
    original = ev.on_data
    holder = {}

    def act(t, f, a):
        original(t, f, a)
        if len(ev.data) == 3:
            holder["rec"].request_roll("PID settings applied")
            lab.nodes[lab.path("pids/0/enable")] = 0  # loses lock
    ev.on_data = act
    cfg = RecordConfig(data_dir=tmp_path, rate=R_13, duration_s=20, reconnect_delays_s=(0.0,))
    rec = PllRecorder(lambda: driver_for(lab), cfg, ev, clock=fclock, wallclock=lambda: 0.0)
    holder["rec"] = rec
    rec.start()
    assert rec.join(60)
    files = parts(rec)
    assert len(files) == 2
    meta, header, rows = read_part(files[1])
    assert meta["File started because"] == "PID settings applied"
    assert meta["PID Enable"] == "Off"
    assert "PLL lost lock!" in ev.logs and rec.unlock_events == 1
    assert "0" in {r[header.index("PLL_locked")] for r in rows}


def test_demod_off_is_refused(lab, fclock, tmp_path):
    lab.nodes[lab.path("demods/3/enable")] = 0
    rec, ev = record(lab, fclock, tmp_path, duration_s=5)
    assert ev.outcome[0] == "error" and "Demod 4 is off" in ev.outcome[1]
    assert parts(rec) == []


def test_low_disk_stops_the_run(lab, fclock, tmp_path):
    rec, ev = record(lab, fclock, tmp_path, duration_s=5, disk_free_gb=0.5)
    assert ev.outcome[0] == "error" and "GB free" in ev.outcome[1]


def test_invalid_rate_is_refused():
    with pytest.raises(ValueError, match="nearest is 858.3 Sa/s"):
        RecordConfig(rate=1000).validate()


def test_temperatures_logged(lab, fclock, tmp_path):
    from vna_ra.data import ChannelReading

    class Fridge:
        base_url = "http://fridge"
        channels = (("c1", 1), ("c5", 5), ("c6", 6))
        c6 = iter([0.012, 0.0135])

        def read_all(self):
            return [ChannelReading(1, "c1", 3.1), ChannelReading(5, "c5", math.nan),
                    ChannelReading(6, "c6", next(self.c6, 0.0135))]

    cfg = RecordConfig(data_dir=tmp_path, rate=R_13, duration_s=12, reconnect_delays_s=(0.0,),
                       temperature_interval_s=3600)  # the thread does not read again
    ev = Events()
    rec = PllRecorder(lambda: driver_for(lab), cfg, ev, bluefors=Fridge(), clock=fclock)
    original = ev.on_data

    def second_reading(t, f, a):  # what the temperature thread does every interval
        original(t, f, a)
        if len(ev.data) == 10:
            rec._read_temperatures()
    ev.on_data = second_reading
    rec.start()
    assert rec.join(60)
    meta, header, rows = read_part(parts(rec)[0])
    assert meta["C6 Temperature_K"] == "0.012" and meta["Bluefors logging"] == "True"
    i5, i6 = header.index("C5_Temperature_K"), header.index("C6_Temperature_K")
    assert (i5, i6) == (3, 4)
    assert {r[i5] for r in rows} == {"NaN"}  # unreadable channel
    c6 = [r[i6] for r in rows]
    assert c6[0] == "0.012" and c6[-1] == "0.0135"  # latest reading, held between reads
    assert c6.index("0.0135") > 10
    with rec.temperature_path.open(encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0][-3:] == ["C1_Temperature_K", "C5_Temperature_K", "C6_Temperature_K"]
    assert [r[-1] for r in rows[1:]] == ["0.012", "0.0135"]


def test_csv_keeps_up_at_1_7k(lab, fclock, tmp_path):
    """Writing an hour at 1.717 kSa/s must take far less than an hour."""
    import time
    t0 = time.perf_counter()
    rec, _ = record(lab, fclock, tmp_path, rate=R_1717, duration_s=120)
    spent = time.perf_counter() - t0
    assert rec.stats()["rows_total"] == pytest.approx(120 * R_1717, rel=0.01)
    assert spent < 30, f"{spent:.1f} s to write 2 minutes of data"


# ------------------------------------------------------------------ the tab
from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtWidgets import QMessageBox  # noqa: E402


@pytest.fixture
def warnings(monkeypatch):
    calls = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: calls.append(a[1:3]))
    return calls


@pytest.fixture
def panel(qtbot, tmp_path, warnings):
    from vna_ra.gui.pll_panel import PllPanel
    sim = SimulatedLabOne(seed=2)
    sim.nodes[sim.path("pids/0/enable")] = 1
    p = PllPanel(simulate=True, data_dir=tmp_path / "pll", core_factory=lambda _s: sim)
    p.bluefors_check.setChecked(False)
    p.sim = sim
    qtbot.addWidget(p)
    p.show()
    yield p
    p.shutdown(10)


@pytest.mark.gui
def test_connect_reads_pid_and_rate(panel, qtbot):
    qtbot.mouseClick(panel.connect_button, Qt.LeftButton)
    assert panel.is_connected
    assert panel.pid_widgets["mode"].currentText() == "PLL"
    assert panel.pid_widgets["inputchannel"].value() == 4
    assert panel.demod_combo.currentText() == "4"  # follows the PID input
    assert panel.rate_combo.rate() == pytest.approx(R_1717)  # the device rate
    assert panel.pid_widgets["demod/timeconstant"].text() == "499.6m"  # shown as BW, like LabOne
    assert panel.pid_widgets["center"].text() == "5.2M"
    assert panel.changes() == [] and panel.apply_button.text() == "Apply to LabOne"
    panel.update_indicators()
    assert panel.locked_lamp.is_on() and panel.locked_lamp.text() == "PLL locked"


@pytest.mark.gui
def test_typed_rate_snaps_to_the_list(panel, qtbot):
    panel.rate_combo.setEditText("13.41")
    assert panel.rate_combo.check_typed()
    assert panel.rate_combo.rate() == pytest.approx(R_13) and panel.rate_combo.note.text() == ""
    assert "13.41 Sa/s" == panel.rate_combo.currentText()
    panel.rate_combo.setEditText("1000")
    assert not panel.rate_combo.check_typed()
    assert panel.rate_combo.currentText() == "858.3 Sa/s"
    assert "cannot stream at 1k Sa/s" in panel.rate_combo.note.text()
    assert "Nearest: 858.3 Sa/s" in panel.rate_combo.note.text()
    qtbot.waitUntil(lambda: panel.rate_combo.view().isVisible(), timeout=2000)
    panel.rate_combo.hidePopup()
    assert "MB/h" in panel.estimate_label.text()


@pytest.mark.gui
def test_apply_writes_only_edits_after_confirmation(panel, qtbot, monkeypatch):
    qtbot.mouseClick(panel.connect_button, Qt.LeftButton)
    sim = panel.sim
    panel.pid_widgets["p"].setText("-25")
    panel.pid_widgets["i"].setText("-350")
    panel.pid_widgets["demod/timeconstant"].setText("5k")  # bandwidth, Hz
    assert {f.node for f, *_ in panel.changes()} == {"p", "i", "demod/timeconstant"}
    assert panel.apply_button.text() == "Apply to LabOne (3)"
    asked = []
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or QMessageBox.No)
    assert not panel.apply_to_labone()
    assert sim.nodes[sim.path("pids/0/p")] != -25
    monkeypatch.setattr(QMessageBox, "question",
                        lambda *a, **k: asked.append(a[2]) or QMessageBox.Yes)
    panel.rate_combo.setEditText("13.41")
    sim.writes.clear()
    assert panel.apply_to_labone()
    assert "P: -1.20345985889 → -25" in asked[-1] and "rate: 1.717k Sa/s → 13.41 Sa/s" in asked[-1]
    written = {p.split("/dev2000/")[1] for p, _ in sim.writes}
    assert written == {"pids/0/p", "pids/0/i", "pids/0/demod/timeconstant", "demods/3/rate"}
    assert sim.nodes[sim.path("pids/0/demod/timeconstant")] == pytest.approx(bw_to_tc(5e3, 4))
    assert panel.changes() == [] and panel.pid_widgets["demod/timeconstant"].text() == "5k"
    assert sim.nodes[sim.path("demods/3/rate")] == pytest.approx(R_13)


@pytest.mark.gui
def test_record_from_the_tab(panel, qtbot, tmp_path):
    qtbot.mouseClick(panel.connect_button, Qt.LeftButton)
    panel.rate_combo.setEditText("1.717k")
    panel.rollover_rows_box.setValue(1000)  # ≈ 0.6 s per file
    qtbot.mouseClick(panel.start_button, Qt.LeftButton)
    assert panel.is_running and not panel.start_button.isEnabled()
    qtbot.waitUntil(lambda: panel.recorder is not None and panel.recorder.writer is not None
                    and len(panel.recorder.writer.paths) >= 2, timeout=10_000)
    qtbot.mouseClick(panel.new_file_button, Qt.LeftButton)
    qtbot.mouseClick(panel.stop_button, Qt.LeftButton)
    qtbot.waitUntil(lambda: not panel.is_running, timeout=10_000)
    assert panel.stat_labels["Status"].text() == "Stopped"
    run = next((tmp_path / "pll").glob("PLL_*"))
    files = sorted(run.glob("*_part*.csv"))
    assert len(files) >= 2
    meta, header, rows = read_part(files[0])
    assert header[:3] == ["Time_s", "Frequency_Hz", "Amplitude_R_Vrms"] and rows
    t = np.concatenate([column(read_part(f)[2], header, "Time_s") for f in files])
    assert np.allclose(np.diff(t), 1 / R_1717)
    assert panel._t.size > 0 and panel.plot_title.text() != "No data yet"
    assert int(panel.stat_labels["Samples"].text().replace(",", "")) == t.size


@pytest.mark.gui
def test_state_is_remembered(panel, tmp_path):
    from vna_ra.gui.pll_panel import PllPanel
    panel.rate_combo.set_rate(R_13)
    panel.rollover_box.setValue(6)
    panel.stop_after_check.setChecked(True)
    panel.stop_after_box.setValue(31)
    panel.operator_edit.setText("WW")
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    panel.save_state(settings)
    p2 = PllPanel(simulate=True, data_dir=tmp_path / "other")
    p2.restore_state(settings)
    assert p2.rate_combo.rate() == pytest.approx(R_13) and p2.rollover_box.value() == 6
    assert p2.stop_after_check.isChecked() and p2.stop_after_box.value() == 31
    assert p2.operator_edit.text() == "WW"
    assert p2.record_config().duration_s == 31 * 86400
    p2.shutdown()


@pytest.mark.gui
def test_main_window_has_the_tab(qtbot, tmp_path, warnings):
    from vna_ra.gui.main_window import MainWindow
    w = MainWindow(simulate=True, data_dir=tmp_path / "VNA_data", monitor_temperatures=False)
    qtbot.addWidget(w)
    assert w.instrument_tabs.tabText(2) == "Zurich UHF  ·  PID/PLL"
    assert w.pll_panel.data_dir_edit.text() == str(tmp_path / "UHF_PLL_data")
    w.shutdown(timeout_ms=5000)


# ------------------------------------------------------------------ disks
from vna_ra.disks import Disk, disk_for_path, find_disk, list_disks, move_to_disk  # noqa: E402
from vna_ra.zurich.pll import WriteError  # noqa: E402

SYSTEM = Disk("C:\\", "Windows", "fixed", "NVMe", "SKHynix", "EE591943", 512e9, 281e9, True)
PASSPORT = Disk("E:\\", "My Passport", "fixed", "USB", "WD My Passport", "1A2B3C4D", 2e12, 1.6e12)


def test_disk_descriptions_and_lookup():
    assert PASSPORT.external and not SYSTEM.external  # a USB hard disk reports as "fixed"
    assert Disk("F:\\", kind="removable").external
    assert PASSPORT.describe() == "E:  My Passport  ·  external USB  ·  1.6 TB free of 2 TB"
    assert "system disk" in SYSTEM.describe()
    disks = [PASSPORT, SYSTEM]
    assert disk_for_path(r"e:\data\run", disks) is PASSPORT
    assert disk_for_path(r"\\server\share", disks) is None
    assert find_disk("1A2B3C4D", disks) is PASSPORT and find_disk("", disks) is None
    moved = Disk("G:\\", "My Passport", serial="1A2B3C4D")
    assert move_to_disk(r"E:\lab\UHF_PLL_data", moved) == r"G:\lab\UHF_PLL_data"


def test_this_pcs_disks_are_listed():
    disks = list_disks()
    assert disks and any(d.system for d in disks)
    assert all(d.root.endswith("\\") or d.root == "/" for d in disks)


class BrokenFile:
    """A file on a disk that was just unplugged."""

    def write(self, _text):
        raise OSError(19, "The device is not ready")

    flush = write

    def close(self):
        raise OSError(19, "The device is not ready")

    def fileno(self):
        raise OSError(19, "The device is not ready")


def test_write_error_says_how_much_was_written(tmp_path):
    w = RollingCsv(tmp_path, "run", max_rows=2, max_span_s=100,
                   header_fn=lambda *a: [], columns=[("Time_s", "%.1f")])
    w.write({"Time_s": [0.0]})
    w._fh = BrokenFile()
    with pytest.raises(WriteError) as info:
        w.write({"Time_s": [1.0, 2.0, 3.0]})
    assert info.value.done == 0
    w.set_folder(tmp_path / "other", "fallback")
    w.write({"Time_s": [1.0, 2.0, 3.0]})
    w.close()
    assert [len(read_part(f)[2]) for f in sorted((tmp_path / "other").glob("*.csv"))] == [2, 1]


def unplug_after(ev, n, holder):
    original = ev.on_data

    def act(t, f, a):
        original(t, f, a)
        if len(ev.data) == n:
            holder["rec"].writer._fh = BrokenFile()
    ev.on_data = act


def test_unplugged_disk_continues_in_the_fallback_folder(lab, fclock, tmp_path):
    ev, holder = Events(), {}
    folders = []
    ev.on_folder = folders.append
    unplug_after(ev, 3, holder)
    cfg = RecordConfig(data_dir=tmp_path / "external", rate=R_1717, duration_s=5,
                       fallback_dir=tmp_path / "internal", reconnect_delays_s=(0.0,))
    rec = PllRecorder(lambda: driver_for(lab), cfg, ev, clock=fclock)
    holder["rec"] = rec
    first_folder = rec.folder
    rec.start()
    assert rec.join(60)
    assert ev.outcome == ("complete", "") and rec.on_fallback
    assert rec.folder == tmp_path / "internal" / first_folder.name and folders == [rec.folder]
    old, new = sorted(first_folder.glob("*_part*.csv")), sorted(rec.folder.glob("*_part*.csv"))
    assert len(old) == 1 and len(new) == 1
    meta, header, rows = read_part(new[0])
    assert "continued in the fallback folder" in meta["File started because"]
    assert meta["Part"] == "2"
    t = np.concatenate([column(read_part(f)[2], header, "Time_s") for f in old + new])
    assert np.allclose(np.diff(t), 1 / R_1717)  # nothing lost at the switch
    assert t.size == rec.stats()["rows_total"]
    log_text = (rec.folder / f"{rec.stem}_log.txt").read_text(encoding="utf-8")
    assert "continuing in" in log_text


def test_unplugged_disk_without_fallback_stops(lab, fclock, tmp_path):
    ev, holder = Events(), {}
    unplug_after(ev, 3, holder)
    cfg = RecordConfig(data_dir=tmp_path, rate=R_1717, duration_s=5, reconnect_delays_s=(0.0,))
    rec = PllRecorder(lambda: driver_for(lab), cfg, ev, clock=fclock)
    holder["rec"] = rec
    rec.start()
    assert rec.join(60)
    assert ev.outcome[0] == "error" and "Cannot write to" in ev.outcome[1]


@pytest.fixture
def disk_panel(qtbot, tmp_path, warnings):
    from vna_ra.gui.pll_panel import PllPanel
    attached = {"disks": [SYSTEM, PASSPORT]}
    p = PllPanel(simulate=True, data_dir=r"C:\lab\UHF_PLL_data",
                 disk_lister=lambda: list(attached["disks"]))
    p.attached = attached
    qtbot.addWidget(p)
    yield p
    p.shutdown()


@pytest.mark.gui
def test_choose_an_external_disk(disk_panel, tmp_path):
    p = disk_panel
    assert p.disk_combo.itemText(0).startswith("E:  My Passport  ·  external USB")
    assert p.disk_combo.currentText().startswith("C:")  # where the save folder is
    p.disk_combo.setCurrentIndex(0)
    p.choose_disk()
    assert p.data_dir_edit.text() == r"E:\UHF_PLL_data"
    assert "1.6 TB free on E:" in p.disk_label.text() and "days at" in p.disk_label.text()
    assert p.fallback_check.isChecked() and p.fallback_edit.text() == r"C:\lab\UHF_PLL_data"
    assert p.record_config().fallback_dir == Path(r"C:\lab\UHF_PLL_data")
    assert p.get_state()["disk_serial"] == "1A2B3C4D"


@pytest.mark.gui
def test_disk_back_under_another_letter(disk_panel, qtbot):
    from vna_ra.gui.pll_panel import PllPanel
    state = dict(disk_panel.get_state(), data_dir=r"E:\runs\pll", disk_serial="1A2B3C4D")
    relettered = Disk("G:\\", "My Passport", "fixed", "USB", "WD", "1A2B3C4D", 2e12, 1e12)
    p = PllPanel(simulate=True, data_dir="x", disk_lister=lambda: [SYSTEM, relettered])
    qtbot.addWidget(p)
    p.apply_state(state)
    assert p.data_dir_edit.text() == r"G:\runs\pll"
    assert "is now G:" in p.log_view.toPlainText()
    # unplugged: the list says so and Start is refused
    p2 = PllPanel(simulate=True, data_dir="x", disk_lister=lambda: [SYSTEM])
    qtbot.addWidget(p2)
    p2.apply_state(state)
    assert "not connected" in p2.disk_combo.currentText()
    assert "not on a connected disk" in p2.disk_label.text()
    p.shutdown()
    p2.shutdown()


@pytest.mark.gui
def test_start_refused_when_the_disk_is_missing(panel, qtbot, warnings):
    import string
    free = next(c for c in reversed(string.ascii_uppercase) if not Path(f"{c}:\\").exists())
    qtbot.mouseClick(panel.connect_button, Qt.LeftButton)
    panel.data_dir_edit.setText(f"{free}:\\UHF_PLL_data")
    qtbot.mouseClick(panel.start_button, Qt.LeftButton)
    assert not panel.is_running
    assert warnings and warnings[-1][0] == "Cannot write to the save folder"
