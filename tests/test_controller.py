from __future__ import annotations

import math

import pytest

from vna_ra.controller import (ControllerListener, State, SweepController, SweepSettings,
                               format_hms, plan_windows)
from vna_ra.data import ChannelReading, read_trace_csv
from vna_ra.instrument import ZNB
from vna_ra.simulator import SimulatedZNB


class Recorder(ControllerListener):
    def __init__(self):
        self.states: list[State] = []
        self.statuses = []
        self.messages: list[list[str]] = []
        self.saved = []
        self.finished: list[tuple[bool, str]] = []
        self.errors: list[str] = []
        self.sweeping: list[bool] = []
        self.saving: list[bool] = []

    def on_state(self, state):
        self.states.append(state)

    def on_status(self, status):
        self.statuses.append(status)

    def on_message(self, lines):
        self.messages.append(lines)

    def on_sweeping(self, active):
        self.sweeping.append(active)

    def on_saving(self, active):
        self.saving.append(active)

    def on_sweep_saved(self, result):
        self.saved.append(result)

    def on_finished(self, completed, reason):
        self.finished.append((completed, reason))

    def on_error(self, message):
        self.errors.append(message)


class FakeBluefors:
    def read_all(self):
        return [ChannelReading(1, "c1", 0.015, 1200.0, -1.0)]


def run_to_end(ctrl: SweepController, clock, dt: float = 0.25, max_ticks: int = 10_000):
    ctrl.start()
    for _ in range(max_ticks):
        if not ctrl.is_running:
            return
        ctrl.tick()
        clock.advance(dt)
    raise AssertionError("controller did not finish")


def make(vna, tmp_path, clock, wallclock, **kw):
    defaults = dict(start_hz=60e6, stop_hz=67e6, points=11, rbw_hz=100)
    defaults.update(kw)
    rec = Recorder()
    ctrl = SweepController(vna, SweepSettings(**defaults), tmp_path / "data",
                           listener=rec, clock=clock, wallclock=wallclock,
                           bluefors=FakeBluefors())
    return ctrl, rec


# ------------------------------------------------------------------ helpers
@pytest.mark.parametrize("start, stop, window, expected", [
    (60e6, 67e6, 7e6, [(60e6, 67e6)]),
    (60e6, 67e6, 10e6, [(60e6, 67e6)]),
    (60e6, 67e6, 3e6, [(60e6, 63e6), (63e6, 66e6), (66e6, 67e6)]),
    (0.0, 1.0, 0.1, [(round(k * 0.1, 10), round((k + 1) * 0.1, 10)) for k in range(10)]),
])
def test_plan_windows(start, stop, window, expected):
    got = plan_windows(start, stop, window)
    assert len(got) == len(expected)
    for (a, b), (ea, eb) in zip(got, expected):
        assert a == pytest.approx(ea) and b == pytest.approx(eb)
    assert got[-1][1] == stop
    for (_, b), (a, _) in zip(got, got[1:]):
        assert a == pytest.approx(b)  # contiguous


def test_plan_windows_rejects_bad_window():
    with pytest.raises(ValueError):
        plan_windows(0, 1, 0)


@pytest.mark.parametrize("seconds, text", [
    (0, "00:00:00"), (59.9, "00:00:59"), (3661, "01:01:01"), (90000, "25:00:00"), (-5, "00:00:00")])
def test_format_hms(seconds, text):
    assert format_hms(seconds) == text


@pytest.mark.parametrize("kw, msg", [
    (dict(start_hz=67e6, stop_hz=60e6), "greater"),
    (dict(start_hz=60e6, stop_hz=60e6), "greater"),
    (dict(points=0), "points"),
    (dict(split_sweep=True, window_hz=0), "Window"),
    (dict(split_sweep=True, window_hz=None), "Window"),
    (dict(runtime_hr=0), "Runtime"),
    (dict(start_hz=math.nan), "finite"),
])
def test_settings_validation(kw, msg):
    base = dict(start_hz=60e6, stop_hz=67e6, points=11, runtime_hr=1.0)
    base.update(kw)
    with pytest.raises(ValueError, match=msg):
        SweepSettings(**base).validate()


def test_runtime_is_ignored_in_split_mode():
    s = SweepSettings(60e6, 67e6, 11, runtime_hr=0, split_sweep=True, window_hz=1e6)
    s.validate()
    assert s.runtime_s == math.inf


# ------------------------------------------------------------------ split sweep
def test_split_sweep_saves_one_file_per_window(vna, sim, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=3e6)
    run_to_end(ctrl, clock)

    assert ctrl.state is State.STOPPED and ctrl.completed
    assert rec.finished == [(True, "Finished all sweep windows")]
    assert [(r.start_hz, r.stop_hz) for r in rec.saved] == \
        [(60e6, 63e6), (63e6, 66e6), (66e6, 67e6)]
    assert [r.sweep_index for r in rec.saved] == [1, 2, 3]

    files = sorted((tmp_path / "data").glob("*.csv"))
    assert [f.name.split("_sweep")[1] for f in files] == [
        "0001_60000000Hz_to_63000000Hz.csv",
        "0002_63000000Hz_to_66000000Hz.csv",
        "0003_66000000Hz_to_67000000Hz.csv",
    ]
    loaded = read_trace_csv(files[1])
    assert loaded.header["Split Sweep"] == "true"
    assert loaded.header["Window Hz"] == "3000000"
    assert loaded.header["Sweep Start Hz"] == "63000000"
    assert loaded.header["C1 Temperature_K"] == "0.015"
    assert len(loaded.freq_hz) == 11
    assert loaded.freq_hz[0] == 63e6 and loaded.freq_hz[-1] == 66e6

    # The instrument was configured for each window.
    assert "SENS2:FREQ:STAR 63000000" in sim.log
    assert "SENS2:FREQ:STOP 67000000" in sim.log

    # Progress: windows remaining count down, 100% on completion.
    assert rec.statuses[0].remaining_text == "3 windows"
    assert rec.statuses[-1].remaining_text == "0 windows"
    assert rec.statuses[-1].percent == 100
    assert all(s.percent <= 99 for s in rec.statuses[:-1])
    assert [r.total_mb for r in rec.saved] == sorted(r.total_mb for r in rec.saved)


def test_split_sweep_messages(vna, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=7e6)
    run_to_end(ctrl, clock)
    assert rec.messages == [["Sweep 1", "Window start: 60.000000 MHz",
                             "Window stop: 67.000000 MHz", "Window size: 7.000000 MHz",
                             "Sweep time: 0.11 s", "Measuring: S21"]]


# ------------------------------------------------------------------ timed mode
def test_timed_run_repeats_until_runtime(vna, tmp_path, clock, wallclock):
    # 11 pts / 100 Hz = 0.11 s sweep; with 0.25 s per tick (START, WAIT, READ_SAVE) one
    # sweep cycle takes 0.75 s of fake time, so a 10 s runtime gives 14 sweeps.
    ctrl, rec = make(vna, tmp_path, clock, wallclock, runtime_hr=10 / 3600)
    run_to_end(ctrl, clock)
    assert ctrl.completed
    assert rec.finished[0][1].startswith("Runtime finished")
    n = len(rec.saved)
    assert n == 14
    assert len(list((tmp_path / "data").glob("*.csv"))) == n
    assert all((r.start_hz, r.stop_hz) == (60e6, 67e6) for r in rec.saved)
    assert rec.messages[0] == ["Sweep 1", "Start: 60.000000 MHz", "Stop: 67.000000 MHz",
                               "Sweep time: 0.11 s", "Measuring: S21"]
    assert rec.statuses[-1].percent == 100
    assert ctrl.elapsed_s >= 10
    hist = ctrl.history
    assert [h for h, _ in hist] == sorted(h for h, _ in hist)


def test_status_in_timed_mode(vna, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, runtime_hr=1.0)
    ctrl.start()
    clock.advance(1800)
    st = ctrl.status()
    assert st.elapsed_text == "00:30:00"
    assert st.remaining_text == "00:30:00"
    assert st.percent == 50


def test_power_is_sent_only_when_set(vna, sim, tmp_path, clock, wallclock):
    ctrl, _ = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=7e6)
    run_to_end(ctrl, clock)
    assert not any(c.startswith("SOUR") for c in sim.log)

    ctrl, _ = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=7e6,
                   power_dbm=-30)
    run_to_end(ctrl, clock)
    assert "SOUR2:POW -30" in sim.log


def test_rbw_none_is_not_sent(vna, sim, tmp_path, clock, wallclock):
    ctrl, _ = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=7e6, rbw_hz=None)
    run_to_end(ctrl, clock)
    assert not any("BAND" in c for c in sim.log)


# ------------------------------------------------------------------ stop / errors
def test_user_stop_mid_run(vna, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=1e6)
    ctrl.start()
    ctrl.tick()  # START_SWEEP -> WAIT_SWEEP_DONE
    assert ctrl.state is State.WAIT_SWEEP_DONE
    ctrl.stop()
    assert ctrl.state is State.STOPPED and not ctrl.completed
    assert rec.finished == [(False, "Stopped by user")]
    assert rec.sweeping[-1] is False and rec.saving[-1] is False
    assert rec.statuses[-1].percent < 100
    assert ctrl.tick() is State.STOPPED  # ticking a stopped controller is a no-op
    elapsed = ctrl.elapsed_s
    clock.advance(100)
    assert ctrl.elapsed_s == elapsed  # elapsed time is frozen after stop


def test_instrument_error_stops_run(sim, tmp_path, clock, wallclock):
    vna = ZNB(sim)
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=1e6)
    ctrl.start()
    ctrl.tick()
    sim.close()  # simulate a lost USB connection
    clock.advance(5)
    ctrl.tick()
    assert ctrl.state is State.STOPPED and not ctrl.completed
    assert rec.errors and "ConnectionError" in rec.errors[0]
    assert rec.finished[0][1].startswith("Error:")


def test_save_error_turns_saving_lamp_off(vna, tmp_path, clock, wallclock, monkeypatch):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=7e6)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("vna_ra.controller.write_trace_csv", boom)
    run_to_end(ctrl, clock)
    assert not ctrl.completed
    assert "disk full" in rec.errors[0]
    assert rec.saving == [True, False, False]


def test_without_bluefors_header_has_nan(vna, tmp_path, clock, wallclock):
    rec = Recorder()
    ctrl = SweepController(vna, SweepSettings(60e6, 67e6, 11, split_sweep=True, window_hz=7e6),
                           tmp_path, listener=rec, clock=clock, wallclock=wallclock)
    run_to_end(ctrl, clock)
    header = read_trace_csv(rec.saved[0].path).header
    assert header["C1 Temperature_K"] == "NaN"
    assert header["C6 Reactance_Ohm"] == "NaN"


def test_data_dir_is_created(vna, tmp_path, clock, wallclock):
    target = tmp_path / "a" / "b" / "VNA_data"
    ctrl = SweepController(vna, SweepSettings(60e6, 67e6, 11, split_sweep=True, window_hz=7e6),
                           target, clock=clock, wallclock=wallclock)
    run_to_end(ctrl, clock)
    assert len(list(target.glob("*.csv"))) == 1


def test_invalid_settings_rejected_at_construction(vna, tmp_path):
    with pytest.raises(ValueError):
        SweepController(vna, SweepSettings(67e6, 60e6, 11), tmp_path)


# ------------------------------------------------------------------ S-parameter selection
def test_four_s_params_per_sweep(vna, sim, tmp_path, clock, wallclock):
    params = ("S21", "S11", "S31", "S44")
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=3.5e6,
                     s_params=params)
    run_to_end(ctrl, clock)
    assert ctrl.completed and len(rec.saved) == 2
    assert ctrl.traces == {"S21": "Trc1", "S11": "VNARA_Ch2_S11",
                           "S31": "VNARA_Ch2_S31", "S44": "VNARA_Ch2_S44"}
    # Traces are created once per run, not once per sweep.
    assert sum(c.startswith("CALC2:PAR:SDEF") for c in sim.log) == 3
    for saved in rec.saved:
        assert saved.data.params == list(params)
        loaded = read_trace_csv(saved.path)
        assert loaded.params == list(params)
        assert loaded.header["S-Parameters"] == "S21,S11,S31,S44"
        assert len(loaded.freq_hz) == 11
    assert rec.messages[0][-1] == "Measuring: S21, S11, S31, S44"


def test_second_run_reuses_created_traces(vna, sim, tmp_path, clock, wallclock):
    for _ in range(2):
        ctrl, _ = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=7e6,
                       s_params=("S12",))
        run_to_end(ctrl, clock)
    assert sum(c.startswith("CALC2:PAR:SDEF") for c in sim.log) == 1


def test_param_beyond_port_count_stops_run(clock, tmp_path, wallclock):
    sim = SimulatedZNB(max_sweep_time_s=0, seed=0, clock=clock, ports=2)
    vna = ZNB(sim)
    vna.port_count()
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=7e6,
                     s_params=("S21", "S31"))
    run_to_end(ctrl, clock)
    assert not ctrl.completed
    assert rec.errors and "S31" in rec.errors[0]
    assert rec.saved == []


@pytest.mark.parametrize("params, msg", [
    ((), "at least one"),
    (("S11", "S12", "S13", "S14", "S21"), "at most 4"),
    (("S21", "s21"), "once"),
    (("S55",), "Invalid"),
])
def test_s_param_validation(params, msg):
    with pytest.raises(ValueError, match=msg):
        SweepSettings(60e6, 67e6, 11, s_params=params).validate()


def test_front_panel_sweep_count_is_reset_to_one(sim, vna, tmp_path, clock, wallclock):
    # Regression: the ZNB was left at SWE:COUN 10, so one trigger ran 10 sweeps
    # (~9 min at 10000 points) before *OPC and nothing was saved meanwhile.
    sim.sweep_count = 10
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=7e6)
    ctrl.start()
    ctrl.tick()  # START_SWEEP
    assert sim.sweep_count == 1
    clock.advance(0.2)  # longer than one 0.11 s sweep, far shorter than ten
    ctrl.tick()
    assert ctrl.state is State.READ_SAVE


# ------------------------------------------------------------------ infinity mode
def test_infinite_validates_without_runtime():
    SweepSettings(60e6, 67e6, 11, runtime_hr=0, infinite=True).validate()
    assert SweepSettings(60e6, 67e6, 11, runtime_hr=0.5, infinite=True).runtime_s == math.inf


def test_infinite_timed_run_ignores_runtime_until_stopped(vna, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, runtime_hr=1 / 3600, infinite=True)
    ctrl.start()
    for _ in range(400):  # 100 s of fake time, far past the 1 s runtime
        ctrl.tick()
        clock.advance(0.25)
    assert ctrl.is_running
    assert len(rec.saved) > 50
    st = ctrl.status()
    assert st.remaining_text == "∞" and st.indeterminate and st.percent == 0
    ctrl.stop()
    assert not ctrl.is_running and not ctrl.completed
    assert not ctrl.status().indeterminate


def test_infinite_split_cycles_windows(vna, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=3.5e6,
                     infinite=True)
    ctrl.start()
    for _ in range(200):
        ctrl.tick()
        clock.advance(0.25)
    assert ctrl.is_running
    windows = [(r.start_hz, r.stop_hz) for r in rec.saved]
    assert len(windows) >= 6
    assert windows[:4] == [(60e6, 63.5e6), (63.5e6, 67e6)] * 2
    assert ctrl._run.passes >= 2


# ------------------------------------------------------------------ run metadata file
def run_logs(tmp_path):
    return sorted((tmp_path / "data").glob("ZNB_run_*_metadata.txt"))


def test_one_run_file_lists_every_sweep(vna, tmp_path, clock, wallclock):
    from vna_ra.data import read_run_log
    ctrl, rec = make(vna, tmp_path, clock, wallclock, runtime_hr=3 / 3600, power_dbm=-20)
    run_to_end(ctrl, clock)
    [path] = run_logs(tmp_path)
    info, rows = read_run_log(path)
    assert info["Run ID"] == ctrl.run_id
    assert info["Instrument"].startswith("Rohde-Schwarz")
    assert info["Points"] == "11" and info["RBW Hz"] == "100"
    assert info["Source Power dBm"] == "-20"
    assert info["S-Parameters"] == "S21" and info["Infinity Mode"] == "false"
    assert info["Runtime hr"] == f"{3 / 3600:.12g}"
    assert info["Completed"] == "true" and info["End Reason"].startswith("Runtime finished")
    assert int(info["Sweeps Saved"]) == len(rec.saved) == len(rows) > 1
    assert [int(r["Sweep_Index"]) for r in rows] == list(range(1, len(rows) + 1))
    assert [r["File"] for r in rows] == [s.path.name for s in rec.saved]
    assert all(r["C1_Temperature_K"] == "0.015" for r in rows)
    # every sweep CSV points back at its run
    assert all(read_trace_csv(s.path).header["Run ID"] == ctrl.run_id for s in rec.saved)


def test_each_start_gets_its_own_run_file(vna, tmp_path, clock, wallclock):
    for _ in range(2):
        ctrl, _rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=7e6)
        run_to_end(ctrl, clock)
    assert len(run_logs(tmp_path)) == 2


def test_stopped_infinite_run_records_reason(vna, tmp_path, clock, wallclock):
    from vna_ra.data import read_run_log
    ctrl, rec = make(vna, tmp_path, clock, wallclock, infinite=True)
    ctrl.start()
    for _ in range(20):
        ctrl.tick()
        clock.advance(0.25)
    ctrl.stop()
    info, rows = read_run_log(run_logs(tmp_path)[0])
    assert info["Infinity Mode"] == "true" and info["Runtime hr"] == "until stopped"
    assert info["End Reason"] == "Stopped by user" and info["Completed"] == "false"
    assert len(rows) == len(rec.saved) > 0


def test_run_file_survives_error(vna, sim, tmp_path, clock, wallclock):
    from vna_ra.data import read_run_log
    ctrl, rec = make(vna, tmp_path, clock, wallclock, runtime_hr=1)
    ctrl.start()
    for _ in range(8):
        ctrl.tick()
        clock.advance(0.25)
    sim.close()  # instrument vanishes mid-run
    for _ in range(4):
        ctrl.tick()
        clock.advance(0.25)
    assert not ctrl.is_running
    info, rows = read_run_log(run_logs(tmp_path)[0])
    assert info["End Reason"].startswith("Error") and len(rows) == len(rec.saved)


# ------------------------------------------------------------------ progress during a sweep
def test_single_sweep_progress_moves_while_sweeping(vna, tmp_path, clock, wallclock):
    """A one-sweep run used to sit at 0 % until the sweep was saved."""
    ctrl, rec = make(vna, tmp_path, clock, wallclock, single=True, points=1001)
    ctrl.start()
    ctrl.tick()  # START_SWEEP -> WAIT_SWEEP_DONE; the simulated sweep takes 1 s
    assert ctrl.state is State.WAIT_SWEEP_DONE
    assert ctrl.status().percent == 0
    clock.advance(0.5)
    assert ctrl.status().percent == 50
    clock.advance(5)  # sweep overran its expected time: held below 100 until saved
    assert ctrl.status().percent == 99
    run_to_end(ctrl, clock)
    assert ctrl.status().percent == 100


def test_split_sweep_progress_counts_the_window_under_way(vna, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, split_sweep=True, window_hz=3.5e6,
                     points=1001)
    ctrl.start()
    ctrl.tick()
    clock.advance(1.0)
    ctrl.tick()  # sweep done -> READ_SAVE
    ctrl.tick()  # saved window 1 -> START_SWEEP
    ctrl.tick()  # window 2 under way
    assert ctrl.state is State.WAIT_SWEEP_DONE
    clock.advance(0.5)
    assert ctrl.status().percent == 75
