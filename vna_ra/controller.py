"""Sweep acquisition state machine.

A Python port of the MATLAB ``fsmTick`` timer callback. The controller is
GUI-agnostic: it is driven by repeated calls to :meth:`SweepController.tick`
and reports progress to a :class:`ControllerListener`.

States::

    IDLE -> START_SWEEP -> WAIT_SWEEP_DONE -> READ_SAVE -+-> START_SWEEP ...
                                                         +-> STOPPED

Two run modes exist:

* **Timed** (``split_sweep=False``): the full span is swept repeatedly until the
  runtime has elapsed.
* **Split sweep** (``split_sweep=True``): the span is cut into windows of
  ``window_hz`` which are each swept once; the runtime is ignored.

Either mode can run at a fixed source power (``power_dbm``, or the instrument's
own setting) or as a **power sweep** (``power_sweep=True``): the power is
stepped from ``power_start_dbm`` to ``power_stop_dbm``, and at every level the
span (or every split window) is swept ``sweeps_per_power`` times. A power sweep
ignores the runtime, and when it ends the instrument gets back the source power
it had before the run.

``single=True`` takes one sweep of the span (one pass over the split windows) and
stops, whatever the runtime and infinity mode say.

With ``infinite=True`` ("infinity mode") the run never ends on its own: the
runtime is ignored, and split windows / power levels are cycled through again
and again. Only :meth:`SweepController.stop` (or an error) ends it.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Callable

from . import __version__, config
from .bluefors import CHANNELS, BlueforsClient, nan_readings
from .data import (RunLog, SweepData, SweepMetadata, file_stamp, format_dbm, make_filename,
                   make_run_filename, normalize_s_param, write_trace_csv)
from .instrument import ZNB

log = logging.getLogger(__name__)


class State(str, Enum):
    IDLE = "IDLE"
    START_SWEEP = "START_SWEEP"
    WAIT_SWEEP_DONE = "WAIT_SWEEP_DONE"
    READ_SAVE = "READ_SAVE"
    STOPPED = "STOPPED"


ACTIVE_STATES = {State.START_SWEEP, State.WAIT_SWEEP_DONE, State.READ_SAVE}

#: Maximum number of S-parameters per run (one plot panel each).
MAX_S_PARAMS = 4


# --------------------------------------------------------------------------- settings
@dataclass
class SweepSettings:
    start_hz: float
    stop_hz: float
    points: int
    rbw_hz: float | None = None
    runtime_hr: float = 1.0
    split_sweep: bool = False
    #: Infinity mode: sweep until stopped (runtime ignored, split windows repeat).
    infinite: bool = False
    window_hz: float | None = None
    #: Source power. ``None`` leaves the instrument setting untouched (as the MATLAB app did).
    power_dbm: float | None = None
    #: S-parameters measured in every sweep (1 to :data:`MAX_S_PARAMS`).
    s_params: tuple[str, ...] = ("S21",)
    #: Power sweep: step the source power from start to stop (up or down) by ``|step|``.
    #: ``power_dbm`` and the runtime are then ignored.
    power_sweep: bool = False
    power_start_dbm: float = config.DEFAULT_POWER_START_DBM
    power_stop_dbm: float = config.DEFAULT_POWER_STOP_DBM
    power_step_dbm: float = config.DEFAULT_POWER_STEP_DBM
    #: Full sweeps (of all split windows) at each power level.
    sweeps_per_power: int = config.DEFAULT_SWEEPS_PER_POWER
    #: Single sweep: one sweep of the span (one pass over the split windows), then stop.
    #: The runtime and infinity mode are ignored.
    single: bool = False

    @property
    def repeats_forever(self) -> bool:
        """Infinity mode in effect (a single sweep always ends)."""
        return self.infinite and not self.single

    def validate(self) -> None:
        if not (math.isfinite(self.start_hz) and math.isfinite(self.stop_hz)):
            raise ValueError("Sweep start and stop must be finite numbers.")
        if self.stop_hz <= self.start_hz:
            raise ValueError("Sweep stop must be greater than sweep start.")
        if round(self.points) < 1:
            raise ValueError("Number of points must be at least 1.")
        if not self.s_params:
            raise ValueError("Select at least one S-parameter.")
        if len(self.s_params) > MAX_S_PARAMS:
            raise ValueError(f"Select at most {MAX_S_PARAMS} S-parameters.")
        normalized = [normalize_s_param(x) for x in self.s_params]
        if len(set(normalized)) != len(normalized):
            raise ValueError("Each S-parameter can only be selected once.")
        if self.split_sweep:
            if self.window_hz is None or not self.window_hz > 0:
                raise ValueError("Window must be positive.")
        elif (not self.infinite and not self.power_sweep and not self.single
              and not self.runtime_hr > 0):
            raise ValueError("Runtime must be positive.")
        if self.power_sweep:
            self._validate_power_sweep()

    def _validate_power_sweep(self) -> None:
        lo, hi = config.POWER_MIN_DBM, config.POWER_MAX_DBM
        start, stop, step = self.power_start_dbm, self.power_stop_dbm, self.power_step_dbm
        if not all(math.isfinite(v) for v in (start, stop, step)):
            raise ValueError("Power start, stop and step must be finite numbers.")
        if not (lo <= start <= hi and lo <= stop <= hi):
            raise ValueError(f"Power start and stop must be between {lo:g} and {hi:g} dBm.")
        if not abs(step) > 0:
            raise ValueError("Power step must not be zero.")
        if round(self.sweeps_per_power) < 1:
            raise ValueError("Sweeps per power level must be at least 1.")
        n = count_power_levels(start, stop, step)
        if n > config.MAX_POWER_LEVELS:
            raise ValueError(f"The power sweep has {n} levels (at most "
                             f"{config.MAX_POWER_LEVELS}). Check the step.")

    @property
    def power_levels(self) -> list[float]:
        """Source power of each level of a power sweep (``[]`` when not a power sweep)."""
        if not self.power_sweep:
            return []
        return plan_power_levels(self.power_start_dbm, self.power_stop_dbm, self.power_step_dbm)

    @property
    def runtime_s(self) -> float:
        if self.split_sweep or self.infinite or self.power_sweep or self.single:
            return math.inf
        return 3600.0 * self.runtime_hr


def plan_windows(start_hz: float, stop_hz: float, window_hz: float) -> list[tuple[float, float]]:
    """Split ``[start, stop]`` into consecutive windows of at most ``window_hz``.

    Boundaries are computed from the window index (no accumulated rounding error)
    and a relative tolerance avoids a sliver window caused by float noise.
    """
    if window_hz <= 0:
        raise ValueError("window_hz must be positive")
    span = stop_hz - start_hz
    n = max(1, math.ceil(span / window_hz - 1e-9))
    edges = [start_hz + k * window_hz for k in range(n)] + [stop_hz]
    return [(edges[k], min(edges[k + 1], stop_hz)) for k in range(n)]


def count_power_levels(start_dbm: float, stop_dbm: float, step_dbm: float) -> int:
    """Number of levels :func:`plan_power_levels` returns."""
    step = abs(step_dbm)
    if not step > 0:
        raise ValueError("power step must not be zero")
    return int(math.floor(abs(stop_dbm - start_dbm) / step + 1e-9)) + 1


def plan_power_levels(start_dbm: float, stop_dbm: float, step_dbm: float) -> list[float]:
    """Power levels from ``start`` towards ``stop`` in steps of ``|step|``.

    The direction comes from start/stop (a sweep can go down), so the sign of the
    step doesn't matter. ``stop`` is the last level when the steps land on it;
    otherwise the last level is the final one short of it (like MATLAB's
    ``start:step:stop``). Levels are computed from their index (no accumulated
    rounding) and rounded to 1 nano-dB.
    """
    n = count_power_levels(start_dbm, stop_dbm, step_dbm)
    sign = 1.0 if stop_dbm >= start_dbm else -1.0
    step = abs(step_dbm)
    return [round(start_dbm + sign * k * step, 9) for k in range(n)]


def format_hms(seconds: float) -> str:
    """``hh:mm:ss`` with unbounded hours (like MATLAB ``duration`` formatting)."""
    s = max(0, int(math.floor(seconds)))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def format_duration(seconds: float) -> str:
    """Short human duration: ``"0.85 s"``, ``"54.3 s"``, ``"3.2 min"``."""
    if seconds < 10:
        return f"{seconds:.2f} s"
    if seconds < 120:
        return f"{seconds:.1f} s"
    return f"{seconds / 60:.1f} min"


# --------------------------------------------------------------------------- reporting
@dataclass
class RunStatus:
    state: State
    elapsed_s: float
    elapsed_text: str
    remaining_text: str
    percent: int
    sweep_index: int
    #: No end in sight (infinity mode): show a busy indicator instead of a percentage.
    indeterminate: bool = False


@dataclass
class SavedSweep:
    path: Path
    data: SweepData
    sweep_index: int
    start_hz: float
    stop_hz: float
    elapsed_hr: float
    file_mb: float
    total_mb: float
    #: Source power sent for this sweep (``None``: instrument setting unchanged).
    power_dbm: float | None = None
    #: Power sweep: ``(level number, number of levels)``, 1-based.
    power_step: tuple[int, int] | None = None


class ControllerListener:
    """Receives controller events. All methods are optional no-ops."""

    def on_state(self, state: State) -> None: ...
    def on_status(self, status: RunStatus) -> None: ...
    def on_message(self, lines: list[str]) -> None: ...
    def on_sweeping(self, active: bool) -> None: ...
    def on_saving(self, active: bool) -> None: ...
    def on_sweep_saved(self, result: SavedSweep) -> None: ...
    def on_finished(self, completed: bool, reason: str) -> None: ...
    def on_error(self, message: str) -> None: ...


# --------------------------------------------------------------------------- controller
@dataclass(frozen=True)
class _Step:
    """One sweep of the run's schedule."""

    start_hz: float
    stop_hz: float
    power_dbm: float | None = None
    #: Power sweep: ``(level number, number of levels)``, 1-based.
    level: tuple[int, int] | None = None


@dataclass
class _Run:
    #: The schedule. A timed run repeats its single step until the runtime is over;
    #: split-sweep and power-sweep runs go through the steps once (forever in infinity mode).
    steps: list[_Step]
    t0: float
    t_end: float | None = None
    step_idx: int = 0
    #: Completed passes over all steps (infinity mode with split or power sweep).
    passes: int = 0
    sweep_index: int = 0
    completed_sweeps: int = 0
    #: Start (clock) and expected length (instrument sweep time) of the current sweep.
    sweep_t0: float | None = None
    sweep_s: float | None = None
    total_mb: float = 0.0
    history: list[tuple[float, float]] = field(default_factory=list)  # (hours, cumulative MB)


class SweepController:
    def __init__(self, vna: ZNB, settings: SweepSettings, data_dir: Path | str, *,
                 bluefors: BlueforsClient | None = None,
                 listener: ControllerListener | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 wallclock: Callable[[], datetime] = datetime.now):
        settings.validate()
        self.vna = vna
        self.settings = settings
        self.data_dir = Path(data_dir)
        self.bluefors = bluefors
        self.listener = listener or ControllerListener()
        self.clock = clock
        self.wallclock = wallclock
        self.state = State.IDLE
        self.finish_reason = ""
        self.completed = False
        self._run: _Run | None = None
        #: ID and metadata file of the current run (one file per Start -> Stop).
        self.run_id = ""
        self.run_log: RunLog | None = None
        #: ``{param: trace name}`` on the analyzer, set up on the first sweep.
        self.traces: dict[str, str] | None = None
        #: Power sweep: the instrument's source power before the run, set back at the end.
        self._power_before: float | None = None

    # ------------------------------------------------------------------ properties
    @property
    def is_running(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def elapsed_s(self) -> float:
        if self._run is None:
            return 0.0
        end = self._run.t_end if self._run.t_end is not None else self.clock()
        return end - self._run.t0

    @property
    def sweep_index(self) -> int:
        return 0 if self._run is None else self._run.sweep_index

    @property
    def stepped(self) -> bool:
        """The run goes through a list of windows and/or power levels (no runtime)."""
        s = self.settings
        return s.split_sweep or s.power_sweep or s.single

    @property
    def total_steps(self) -> int:
        """Sweeps in one pass of a split / power sweep (0 for a timed run)."""
        return len(self._run.steps) if self._run and self.stepped else 0

    @property
    def current_step(self) -> _Step:
        assert self._run is not None
        return self._run.steps[min(self._run.step_idx, len(self._run.steps) - 1)]

    @property
    def current_window(self) -> tuple[float, float]:
        step = self.current_step
        return step.start_hz, step.stop_hz

    @property
    def history(self) -> list[tuple[float, float]]:
        return [] if self._run is None else list(self._run.history)

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        s = self.settings
        if s.split_sweep:
            windows = plan_windows(s.start_hz, s.stop_hz, s.window_hz)  # type: ignore[arg-type]
        else:
            windows = [(s.start_hz, s.stop_hz)]
        levels = s.power_levels
        if levels:
            repeats = max(1, round(s.sweeps_per_power))
            steps = [_Step(a, b, p, (i + 1, len(levels)))
                     for i, p in enumerate(levels) for _ in range(repeats) for a, b in windows]
            self._power_before = self.vna.power_dbm()
        else:
            steps = [_Step(a, b, s.power_dbm) for a, b in windows]
            self._power_before = None
        self.data_dir.mkdir(parents=True, exist_ok=True)
        started = self.wallclock()
        self.run_id = file_stamp(started)
        self.run_log = RunLog(self.data_dir / make_run_filename(self.run_id),
                              [ch for _dev, ch in getattr(self.bluefors, "channels", CHANNELS)])
        self.run_log.start(self._run_info(started))
        self._run = _Run(steps=steps, t0=self.clock())
        self._run_started = started
        self.traces = None
        self.completed = False
        self.finish_reason = ""
        log.info("Run started: %s", s)
        log.info("Run metadata: %s", self.run_log.path)
        self._set_state(State.START_SWEEP)
        self._emit_status()

    def stop(self, reason: str = "Stopped by user") -> None:
        if self.is_running:
            self._finish(completed=False, reason=reason)
            self._emit_status()

    def tick(self) -> State:
        """Advance the state machine by one step."""
        if not self.is_running:
            return self.state
        try:
            if self.state is State.START_SWEEP:
                self._start_sweep()
            elif self.state is State.WAIT_SWEEP_DONE:
                self._wait_sweep_done()
            elif self.state is State.READ_SAVE:
                self._read_save()
        except Exception as exc:  # report, then stop safely (as MATLAB did)
            log.exception("Error in state %s", self.state.value)
            self.listener.on_error(f"{type(exc).__name__} in {self.state.value}: {exc}")
            self._finish(completed=False, reason=f"Error: {exc}")
        self._emit_status()
        return self.state

    # ------------------------------------------------------------------ states
    def _runtime_over(self) -> bool:
        return not self.stepped and self.elapsed_s >= self.settings.runtime_s

    def _all_done_reason(self) -> str:
        s = self.settings
        if s.power_sweep:
            return "Finished all power levels"
        if s.single:
            return "Single sweep finished"
        return "Finished all sweep windows"

    def _start_sweep(self) -> None:
        run = self._run
        assert run is not None
        if self._runtime_over():
            self._finish(True, "Runtime finished")
            return
        if run.step_idx >= len(run.steps):
            self._finish(True, self._all_done_reason())
            return

        s = self.settings
        if self.traces is None:
            self.traces = self.vna.prepare_traces([normalize_s_param(x) for x in s.s_params])
        step = self.current_step
        start_hz, stop_hz = step.start_hz, step.stop_hz
        run.sweep_index += 1
        if s.split_sweep:
            lines = [f"Sweep {run.sweep_index}",
                     f"Window start: {start_hz / 1e6:.6f} MHz",
                     f"Window stop: {stop_hz / 1e6:.6f} MHz",
                     f"Window size: {s.window_hz / 1e6:.6f} MHz"]  # type: ignore[operator]
        else:
            lines = [f"Sweep {run.sweep_index}",
                     f"Start: {start_hz / 1e6:.6f} MHz",
                     f"Stop: {stop_hz / 1e6:.6f} MHz"]
        if step.level is not None:
            lines.insert(1, f"Power: {format_dbm(step.power_dbm)} dBm "  # type: ignore[arg-type]
                            f"(level {step.level[0]} of {step.level[1]})")
        elif step.power_dbm is not None:
            lines.append(f"Power: {format_dbm(step.power_dbm)} dBm")
        self.vna.configure_sweep(start_hz, stop_hz, max(1, round(s.points)), s.rbw_hz)
        if step.power_dbm is not None:
            self.vna.set_power(step.power_dbm)
        sweep_s = self.vna.sweep_time_s()
        if sweep_s is not None:
            lines.append("Sweep time: " + format_duration(sweep_s))
        lines.append("Measuring: " + ", ".join(self.traces))
        self.listener.on_message(lines)
        self.vna.start_single_sweep()
        run.sweep_t0, run.sweep_s = self.clock(), sweep_s
        self.listener.on_sweeping(True)
        self._set_state(State.WAIT_SWEEP_DONE)

    def _wait_sweep_done(self) -> None:
        if self.vna.sweep_complete():
            self.listener.on_sweeping(False)
            self._set_state(State.READ_SAVE)

    def _read_save(self) -> None:
        run = self._run
        assert run is not None
        s = self.settings
        step = self.current_step
        start_hz, stop_hz = step.start_hz, step.stop_hz

        self.listener.on_saving(True)
        try:
            timestamp = self.wallclock()
            readings = self.bluefors.read_all() if self.bluefors else nan_readings()
            assert self.traces is not None
            data = self.vna.read_sweep(self.traces)
            meta = SweepMetadata(
                timestamp=timestamp, sweep_index=run.sweep_index,
                start_hz=start_hz, stop_hz=stop_hz, split_sweep=s.split_sweep,
                overall_start_hz=s.start_hz, overall_stop_hz=s.stop_hz,
                window_hz=s.window_hz if s.window_hz is not None else math.nan,
                readings=readings, run_id=self.run_id,
                power_dbm=step.power_dbm, power_step=step.level,
            )
            path = self.data_dir / make_filename(
                timestamp, run.sweep_index, start_hz, stop_hz,
                step.power_dbm if step.level is not None else None)
            write_trace_csv(path, data, meta)
            size = path.stat().st_size
            self.run_log.add_sweep(meta, path, size, self.elapsed_s)
        finally:
            self.listener.on_saving(False)

        file_mb = size / 1e6
        run.total_mb += file_mb
        run.completed_sweeps += 1
        hours = self.elapsed_s / 3600.0
        run.history.append((hours, run.total_mb))
        log.info("Saved %s (%.3f MB)", path, file_mb)
        self.listener.on_sweep_saved(SavedSweep(
            path=path, data=data, sweep_index=run.sweep_index, start_hz=start_hz,
            stop_hz=stop_hz, elapsed_hr=hours, file_mb=file_mb, total_mb=run.total_mb,
            power_dbm=step.power_dbm, power_step=step.level))

        if self._runtime_over():
            self._finish(True, "Runtime finished (saved final sweep)")
            return
        if self.stepped:
            run.step_idx += 1
            if run.step_idx >= len(run.steps):
                if not s.repeats_forever:
                    self._finish(True, self._all_done_reason())
                    return
                run.step_idx = 0
                run.passes += 1
                log.info("Infinity mode: pass %d over all %s done, starting again", run.passes,
                         "power levels" if s.power_sweep else "windows")
        self._set_state(State.START_SWEEP)

    # ------------------------------------------------------------------ helpers
    def _set_state(self, state: State) -> None:
        if state is not self.state:
            log.debug("State %s -> %s", self.state.value, state.value)
            self.state = state
            self.listener.on_state(state)

    def _finish(self, completed: bool, reason: str) -> None:
        if self._run is not None:
            self._run.t_end = self.clock()
        self.completed = completed
        self.finish_reason = reason
        log.info("Run finished: %s", reason)
        self._restore_power()
        self._write_run_summary()
        self._set_state(State.STOPPED)
        self.listener.on_sweeping(False)
        self.listener.on_saving(False)
        self.listener.on_finished(completed, reason)

    def _restore_power(self) -> None:
        """After a power sweep, give the instrument back the power it had before the run."""
        power, self._power_before = self._power_before, None
        if power is None:
            return
        try:
            self.vna.set_power(power)
            log.info("Source power set back to %s dBm", format_dbm(power))
        except Exception as exc:  # the run is over anyway; just report it
            log.error("Could not set the source power back to %s dBm: %s", format_dbm(power), exc)

    def _power_info(self) -> list[tuple[str, object]]:
        s = self.settings
        if not s.power_sweep:
            return [("Power Sweep", False)]
        levels = s.power_levels
        return [
            ("Power Sweep", True),
            ("Power Start dBm", float(s.power_start_dbm)),
            ("Power Stop dBm", float(levels[-1])),
            ("Power Step dBm", abs(float(s.power_step_dbm))),
            ("Power Levels", len(levels)),
            ("Power Levels dBm", ",".join(format_dbm(p) for p in levels)),
            ("Sweeps Per Power", max(1, round(s.sweeps_per_power))),
            ("Power Before Run dBm", float(self._power_before)
             if self._power_before is not None else "unknown (not restored)"),
        ]

    def _run_info(self, started: datetime) -> list[tuple[str, object]]:
        """Header of the run metadata file: what was measured, how and with what."""
        s, vna = self.settings, self.vna
        try:
            idn = vna.identify()
        except Exception as exc:  # metadata must never stop a run
            idn = f"unknown ({exc})"
        transport = getattr(vna, "transport", None)
        mode = getattr(vna, "completion_mode", "")
        inst = "instrument setting (not changed)"
        return [
            ("Run ID", self.run_id),
            ("App Version", __version__),
            ("Run Started", started),
            ("Instrument", idn),
            ("VISA Resource", getattr(transport, "resource_name", type(transport).__name__)),
            ("VNA Channel", getattr(vna, "channel", "")),
            ("VNA Ports", getattr(vna, "ports", None) or "unknown"),
            ("Sweep Done Check", getattr(mode, "value", mode)),
            ("Sweep Start Hz", float(s.start_hz)),
            ("Sweep Stop Hz", float(s.stop_hz)),
            ("Points", max(1, round(s.points))),
            ("RBW Hz", float(s.rbw_hz) if s.rbw_hz else inst),
            ("Source Power dBm", "swept (see Power Levels dBm)" if s.power_sweep
             else float(s.power_dbm) if s.power_dbm is not None else inst),
            *self._power_info(),
            ("Sweeps Per Trigger", 1),
            ("S-Parameters", ",".join(normalize_s_param(x) for x in s.s_params)),
            ("Single Sweep", s.single),
            ("Infinity Mode", s.repeats_forever),
            ("Runtime hr", "until stopped" if s.repeats_forever
             else "n/a (power sweep)" if s.power_sweep
             else "n/a (single sweep)" if s.single
             else "n/a (split sweep)" if s.split_sweep else float(s.runtime_hr)),
            ("Split Sweep", s.split_sweep),
            ("Window Hz", float(s.window_hz) if s.split_sweep and s.window_hz else "n/a"),
            ("Data Folder", self.data_dir.resolve()),
            ("Bluefors Logging", self.bluefors is not None),
            ("Bluefors URL", getattr(self.bluefors, "base_url", "n/a")),
        ]

    def _write_run_summary(self) -> None:
        run, run_log = self._run, getattr(self, "run_log", None)
        if run is None or run_log is None:
            return
        try:
            run_log.finish([
                ("Run Ended", self.wallclock()),
                ("Duration", format_hms(self.elapsed_s)),
                ("Duration s", round(self.elapsed_s, 3)),
                ("End Reason", self.finish_reason),
                ("Completed", self.completed),
                ("Sweeps Saved", run.completed_sweeps),
                ("Total Data MB", round(run.total_mb, 6)),
            ])
        except Exception as exc:
            log.error("Could not write the run summary to %s: %s", run_log.path, exc)

    def status(self) -> RunStatus:
        run = self._run
        elapsed = self.elapsed_s
        s = self.settings
        if run is None:
            remaining, raw = "", 0.0
        elif s.repeats_forever:
            remaining, raw = "∞", 0.0
        elif self.stepped:
            total = len(run.steps)
            unit = "windows" if s.split_sweep and not s.power_sweep else "sweeps"
            remaining = f"{max(0, total - run.completed_sweeps)} {unit}"
            raw = 100.0 * (run.completed_sweeps + self._sweep_fraction(run)) / total
        else:
            remaining = format_hms(max(0.0, s.runtime_s - elapsed))
            raw = 100.0 * elapsed / s.runtime_s
        if self.completed:
            percent = 100
        else:
            percent = int(min(99, math.floor(raw)))
        return RunStatus(state=self.state, elapsed_s=elapsed, elapsed_text=format_hms(elapsed),
                         remaining_text=remaining, percent=percent, sweep_index=self.sweep_index,
                         indeterminate=s.repeats_forever and self.is_running)

    def _sweep_fraction(self, run: _Run) -> float:
        """How far the sweep under way is (0..0.99), from the instrument's sweep time.

        Without it a single sweep (or each window / power level) would sit at the same
        percentage until it is saved. The last 1 % is left for reading and saving.
        """
        if self.state is State.READ_SAVE:
            return 0.99
        if self.state is not State.WAIT_SWEEP_DONE or run.sweep_t0 is None:
            return 0.0
        if not run.sweep_s or run.sweep_s <= 0:
            return 0.0
        return min(0.99, max(0.0, (self.clock() - run.sweep_t0) / run.sweep_s))

    def _emit_status(self) -> None:
        self.listener.on_status(self.status())
