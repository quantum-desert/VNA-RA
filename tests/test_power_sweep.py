"""Power-sweep mode: step the source power and sweep the span (or each window) per level."""

from __future__ import annotations

import re

import pytest

from vna_ra.controller import (SweepController, SweepSettings, count_power_levels,
                               plan_power_levels)
from vna_ra.data import (SweepMetadata, header_lines, make_filename, read_run_log,
                         read_trace_csv)

from .test_controller import FakeBluefors, Recorder, run_to_end

POWER = re.compile(r"SOUR2:POW (\S+)$")


def make(vna, tmp_path, clock, wallclock, **kw):
    settings = dict(start_hz=60e6, stop_hz=67e6, points=11, rbw_hz=100, power_sweep=True,
                    power_start_dbm=-40, power_stop_dbm=-30, power_step_dbm=5)
    settings.update(kw)
    rec = Recorder()
    ctrl = SweepController(vna, SweepSettings(**settings), tmp_path / "data", listener=rec,
                           clock=clock, wallclock=wallclock, bluefors=FakeBluefors())
    return ctrl, rec


def powers_sent(sim) -> list[float]:
    return [float(m.group(1)) for c in sim.log if (m := POWER.match(c))]


def csvs(tmp_path):
    return sorted((tmp_path / "data").glob("ZNB_trace_*.csv"))


# ------------------------------------------------------------------ level planning
@pytest.mark.parametrize("start, stop, step, expected", [
    (-40, -30, 5, [-40, -35, -30]),
    (-40, -30, -5, [-40, -35, -30]),          # sign of the step doesn't matter
    (-10, -25, 5, [-10, -15, -20, -25]),      # sweeping down
    (-30, 0, 7, [-30, -23, -16, -9, -2]),     # stop not on the grid: last level short of it
    (-20, -20, 1, [-20]),                     # one level
    (-10, -9, 0.1, [round(-10 + 0.1 * k, 9) for k in range(11)]),  # no float drift
])
def test_plan_power_levels(start, stop, step, expected):
    levels = plan_power_levels(start, stop, step)
    assert levels == pytest.approx(expected)
    assert count_power_levels(start, stop, step) == len(levels)


def test_plan_power_levels_rejects_zero_step():
    with pytest.raises(ValueError):
        plan_power_levels(-40, -30, 0)


@pytest.mark.parametrize("kw, message", [
    (dict(power_step_dbm=0), "step"),
    (dict(power_start_dbm=-200), "between"),
    (dict(power_stop_dbm=40), "between"),
    (dict(power_start_dbm=float("nan")), "finite"),
    (dict(sweeps_per_power=0), "Sweeps per power"),
    (dict(power_start_dbm=-150, power_stop_dbm=30, power_step_dbm=0.01), "levels"),
])
def test_invalid_power_sweep_settings(kw, message):
    s = SweepSettings(start_hz=60e6, stop_hz=67e6, points=11, power_sweep=True, **kw)
    with pytest.raises(ValueError, match=message):
        s.validate()


def test_power_sweep_ignores_runtime():
    s = SweepSettings(start_hz=60e6, stop_hz=67e6, points=11, runtime_hr=0, power_sweep=True)
    s.validate()  # a zero runtime is fine: it isn't used
    assert s.runtime_s == float("inf")
    assert s.power_levels == [-40, -35, -30, -25, -20, -15, -10]  # config defaults
    assert SweepSettings(start_hz=1, stop_hz=2, points=1).power_levels == []


def test_power_settings_ignored_in_fixed_mode():
    s = SweepSettings(start_hz=60e6, stop_hz=67e6, points=11, power_step_dbm=0)
    s.validate()  # power-sweep fields are only checked in power-sweep mode


# ------------------------------------------------------------------ files
def test_filename_gets_power_suffix_only_when_given(wallclock):
    ts = wallclock()
    plain = make_filename(ts, 3, 60e6, 67e6)
    assert plain.endswith("_sweep0003_60000000Hz_to_67000000Hz.csv")
    assert make_filename(ts, 3, 60e6, 67e6, -12.5) == plain[:-4] + "_-12.5dBm.csv"
    assert make_filename(ts, 3, 60e6, 67e6, 5.0).endswith("Hz_5dBm.csv")


def test_header_lists_power(wallclock):
    meta = SweepMetadata(wallclock(), 1, 60e6, 67e6, power_dbm=-35.0, power_step=(2, 3))
    lines = header_lines(meta, ["S21"])
    assert "Source Power dBm: -35" in lines
    assert "Power Sweep: true" in lines and "Power Step: 2 of 3" in lines
    plain = header_lines(SweepMetadata(wallclock(), 1, 60e6, 67e6), ["S21"])
    assert not any("Power" in line for line in plain)


# ------------------------------------------------------------------ controller
def test_power_sweep_steps_through_levels(vna, sim, tmp_path, clock, wallclock):
    sim.power_dbm = -12.0  # whatever the instrument was set to before the run
    ctrl, rec = make(vna, tmp_path, clock, wallclock)
    run_to_end(ctrl, clock)

    assert rec.finished == [(True, "Finished all power levels")]
    assert not rec.errors
    assert [r.power_dbm for r in rec.saved] == [-40, -35, -30]
    assert [r.power_step for r in rec.saved] == [(1, 3), (2, 3), (3, 3)]
    # each level is set before its sweep is triggered, then the old power comes back
    assert powers_sent(sim) == [-40, -35, -30, -12]
    assert sim.power_dbm == -12.0
    for level, cmd_power in zip((-40, -35, -30), powers_sent(sim)):
        assert cmd_power == level
    sweeps = [i for i, c in enumerate(sim.log) if c.startswith("INIT2:IMM")]
    sets = [i for i, c in enumerate(sim.log) if POWER.match(c)]
    assert all(s < t for s, t in zip(sets, sweeps))

    files = csvs(tmp_path)
    assert [f.name.rsplit("_", 1)[1] for f in files] == ["-40dBm.csv", "-35dBm.csv",
                                                         "-30dBm.csv"]
    loaded = read_trace_csv(files[1])
    assert loaded.header["Source Power dBm"] == "-35"
    assert loaded.header["Power Step"] == "2 of 3"
    assert loaded.params == ["S21"]


def test_power_sweep_with_split_windows_and_repeats(vna, sim, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, power_stop_dbm=-35, split_sweep=True,
                     window_hz=3e6, sweeps_per_power=2, s_params=("S21", "S11"))
    run_to_end(ctrl, clock)
    # every level: all three windows, twice; then the next level
    got = [(r.power_dbm, r.start_hz) for r in rec.saved]
    one_level = [60e6, 63e6, 66e6] * 2
    assert got == [(-40, f) for f in one_level] + [(-35, f) for f in one_level]
    assert [r.sweep_index for r in rec.saved] == list(range(1, 13))
    assert rec.statuses[-1].remaining_text == "0 sweeps"
    assert rec.statuses[-1].percent == 100
    assert read_trace_csv(csvs(tmp_path)[0]).params == ["S21", "S11"]


def test_progress_counts_sweeps(vna, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock)
    ctrl.start()
    assert ctrl.status().remaining_text == "3 sweeps"
    while len(rec.saved) < 1:
        ctrl.tick()
        clock.advance(0.25)
    st = ctrl.status()
    assert st.remaining_text == "2 sweeps" and st.percent == 33
    ctrl.stop()


def test_messages_show_the_power_level(vna, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock)
    run_to_end(ctrl, clock)
    first = [m for m in rec.messages if m and m[0] == "Sweep 1"][0]
    assert "Power: -40 dBm (level 1 of 3)" in first


def test_stop_mid_power_sweep_restores_power(vna, sim, tmp_path, clock, wallclock):
    sim.power_dbm = -7.0
    ctrl, rec = make(vna, tmp_path, clock, wallclock, power_stop_dbm=0)
    ctrl.start()
    while len(rec.saved) < 2:
        ctrl.tick()
        clock.advance(0.25)
    ctrl.stop()
    assert rec.finished == [(False, "Stopped by user")]
    assert len(csvs(tmp_path)) == 2
    assert powers_sent(sim)[-1] == -7.0 and sim.power_dbm == -7.0


def test_error_mid_power_sweep_still_restores_power(vna, sim, tmp_path, clock, wallclock):
    sim.power_dbm = -7.0
    ctrl, rec = make(vna, tmp_path, clock, wallclock)

    def broken(_traces):
        raise OSError("transfer failed")

    vna.read_sweep = broken
    run_to_end(ctrl, clock)
    assert rec.errors and not rec.finished[0][0]
    assert sim.power_dbm == -7.0


def test_infinite_power_sweep_repeats_levels(vna, sim, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, infinite=True)
    ctrl.start()
    while len(rec.saved) < 7:
        ctrl.tick()
        clock.advance(0.25)
    assert ctrl.is_running
    assert [r.power_dbm for r in rec.saved] == [-40, -35, -30, -40, -35, -30, -40]
    assert ctrl._run.passes == 2
    assert ctrl.status().indeterminate
    ctrl.stop()
    assert rec.finished == [(False, "Stopped by user")]


def test_run_log_records_power_sweep(vna, sim, tmp_path, clock, wallclock):
    sim.power_dbm = -12.0
    ctrl, _ = make(vna, tmp_path, clock, wallclock, power_stop_dbm=-31)
    run_to_end(ctrl, clock)
    [path] = sorted((tmp_path / "data").glob("ZNB_run_*_metadata.txt"))
    info, rows = read_run_log(path)
    assert info["Power Sweep"] == "true"
    assert info["Power Levels dBm"] == "-40,-35"
    assert info["Power Stop dBm"] == "-35"  # the last level actually reached
    assert info["Power Before Run dBm"] == "-12"
    assert info["Source Power dBm"].startswith("swept")
    assert info["Runtime hr"] == "n/a (power sweep)"
    assert [r["Power_dBm"] for r in rows] == ["-40", "-35"]


def test_fixed_power_run_log_has_power_column(vna, tmp_path, clock, wallclock):
    ctrl, _ = make(vna, tmp_path, clock, wallclock, power_sweep=False, split_sweep=True,
                   window_hz=7e6, power_dbm=-20)
    run_to_end(ctrl, clock)
    [path] = sorted((tmp_path / "data").glob("ZNB_run_*_metadata.txt"))
    info, rows = read_run_log(path)
    assert info["Power Sweep"] == "false"
    assert [r["Power_dBm"] for r in rows] == ["-20"]
    # fixed-power files keep the MATLAB name and record the power in the header
    [f] = csvs(tmp_path)
    assert f.name.endswith("Hz.csv")
    assert read_trace_csv(f).header["Source Power dBm"] == "-20"


def test_fixed_then_power_then_fixed(vna, sim, tmp_path, clock, wallclock):
    """Stop a normal run, do a power sweep, then go back to normal mode on the same VNA."""
    sim.power_dbm = -15.0
    fixed = dict(power_sweep=False, runtime_hr=1.0)
    ctrl, rec = make(vna, tmp_path, clock, wallclock, **fixed)
    ctrl.start()
    while len(rec.saved) < 2:
        ctrl.tick()
        clock.advance(0.25)
    ctrl.stop()
    assert powers_sent(sim) == []  # power left alone in normal mode

    ctrl, rec = make(vna, tmp_path, clock, wallclock)
    run_to_end(ctrl, clock)
    assert [r.power_dbm for r in rec.saved] == [-40, -35, -30]
    assert sim.power_dbm == -15.0

    n_before = len(sim.log)
    ctrl, rec = make(vna, tmp_path, clock, wallclock, **fixed)
    ctrl.start()
    while len(rec.saved) < 2:
        ctrl.tick()
        clock.advance(0.25)
    ctrl.stop()
    assert not any(POWER.match(c) for c in sim.log[n_before:])
    assert sim.power_dbm == -15.0
    assert all(r.power_step is None for r in rec.saved)


def test_unreadable_power_is_not_restored(vna, sim, tmp_path, clock, wallclock, monkeypatch):
    monkeypatch.setattr(vna, "power_dbm", lambda: None)
    ctrl, rec = make(vna, tmp_path, clock, wallclock)
    run_to_end(ctrl, clock)
    assert powers_sent(sim) == [-40, -35, -30]  # nothing sent back at the end
    [path] = sorted((tmp_path / "data").glob("ZNB_run_*_metadata.txt"))
    assert read_run_log(path)[0]["Power Before Run dBm"].startswith("unknown")


# ------------------------------------------------------------------ single sweep
def test_single_sweep_takes_one_sweep(vna, sim, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, power_sweep=False, single=True,
                     runtime_hr=0, power_dbm=-25)
    run_to_end(ctrl, clock)
    assert rec.finished == [(True, "Single sweep finished")]
    assert len(rec.saved) == 1 and rec.saved[0].power_dbm == -25
    assert powers_sent(sim) == [-25]
    assert rec.statuses[-1].remaining_text == "0 sweeps" and rec.statuses[-1].percent == 100
    [f] = csvs(tmp_path)
    assert f.name.endswith("_60000000Hz_to_67000000Hz.csv")
    [path] = sorted((tmp_path / "data").glob("ZNB_run_*_metadata.txt"))
    info, _ = read_run_log(path)
    assert info["Single Sweep"] == "true" and info["Runtime hr"] == "n/a (single sweep)"


def test_single_sweep_ignores_infinity_and_covers_split_windows(vna, tmp_path, clock, wallclock):
    ctrl, rec = make(vna, tmp_path, clock, wallclock, power_sweep=False, single=True,
                     infinite=True, split_sweep=True, window_hz=3e6)
    run_to_end(ctrl, clock)
    assert [r.start_hz for r in rec.saved] == [60e6, 63e6, 66e6]
    assert rec.finished == [(True, "Single sweep finished")]
    assert not any(st.indeterminate for st in rec.statuses)
