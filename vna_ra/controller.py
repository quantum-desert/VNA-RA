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

With ``infinite=True`` ("infinity mode") the run never ends on its own: the
runtime is ignored, and in split-sweep mode the windows are cycled through
again and again. Only :meth:`SweepController.stop` (or an error) ends it.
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

from . import __version__
from .bluefors import CHANNELS, BlueforsClient, nan_readings
from .data import (RunLog, SweepData, SweepMetadata, file_stamp, make_filename,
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
        elif not self.infinite and not self.runtime_hr > 0:
            raise ValueError("Runtime must be positive.")

    @property
    def runtime_s(self) -> float:
        return math.inf if self.split_sweep or self.infinite else 3600.0 * self.runtime_hr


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
@dataclass
class _Run:
    windows: list[tuple[float, float]]
    t0: float
    t_end: float | None = None
    window_idx: int = 0
    #: Completed passes over all windows (infinity mode with split sweep).
    passes: int = 0
    sweep_index: int = 0
    completed_sweeps: int = 0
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
    def total_windows(self) -> int:
        return len(self._run.windows) if self._run and self.settings.split_sweep else 0

    @property
    def current_window(self) -> tuple[float, float]:
        assert self._run is not None
        return self._run.windows[min(self._run.window_idx, len(self._run.windows) - 1)]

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
        self.data_dir.mkdir(parents=True, exist_ok=True)
        started = self.wallclock()
        self.run_id = file_stamp(started)
        self.run_log = RunLog(self.data_dir / make_run_filename(self.run_id),
                              [ch for _dev, ch in getattr(self.bluefors, "channels", CHANNELS)])
        self.run_log.start(self._run_info(started))
        self._run = _Run(windows=windows, t0=self.clock())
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
        return not self.settings.split_sweep and self.elapsed_s >= self.settings.runtime_s

    def _start_sweep(self) -> None:
        run = self._run
        assert run is not None
        if self._runtime_over():
            self._finish(True, "Runtime finished")
            return
        if run.window_idx >= len(run.windows):
            self._finish(True, "Finished all sweep windows")
            return

        s = self.settings
        if self.traces is None:
            self.traces = self.vna.prepare_traces([normalize_s_param(x) for x in s.s_params])
        start_hz, stop_hz = self.current_window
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
        self.vna.configure_sweep(start_hz, stop_hz, max(1, round(s.points)), s.rbw_hz)
        if s.power_dbm is not None:
            self.vna.set_power(s.power_dbm)
        sweep_s = self.vna.sweep_time_s()
        if sweep_s is not None:
            lines.append("Sweep time: " + format_duration(sweep_s))
        lines.append("Measuring: " + ", ".join(self.traces))
        self.listener.on_message(lines)
        self.vna.start_single_sweep()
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
        start_hz, stop_hz = self.current_window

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
            )
            path = self.data_dir / make_filename(timestamp, run.sweep_index, start_hz, stop_hz)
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
            stop_hz=stop_hz, elapsed_hr=hours, file_mb=file_mb, total_mb=run.total_mb))

        if self._runtime_over():
            self._finish(True, "Runtime finished (saved final sweep)")
            return
        if s.split_sweep:
            run.window_idx += 1
            if run.window_idx >= len(run.windows):
                if not s.infinite:
                    self._finish(True, "Finished all sweep windows")
                    return
                run.window_idx = 0
                run.passes += 1
                log.info("Infinity mode: pass %d over all windows done, starting again",
                         run.passes)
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
        self._write_run_summary()
        self._set_state(State.STOPPED)
        self.listener.on_sweeping(False)
        self.listener.on_saving(False)
        self.listener.on_finished(completed, reason)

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
            ("Source Power dBm", float(s.power_dbm) if s.power_dbm is not None else inst),
            ("Sweeps Per Trigger", 1),
            ("S-Parameters", ",".join(normalize_s_param(x) for x in s.s_params)),
            ("Infinity Mode", s.infinite),
            ("Runtime hr", "until stopped" if s.infinite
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
        elif s.infinite:
            remaining, raw = "∞", 0.0
        elif s.split_sweep:
            total = len(run.windows)
            remaining = f"{max(0, total - run.completed_sweeps)} windows"
            raw = 100.0 * run.completed_sweeps / total
        else:
            remaining = format_hms(max(0.0, s.runtime_s - elapsed))
            raw = 100.0 * elapsed / s.runtime_s
        if self.completed:
            percent = 100
        else:
            percent = int(min(99, math.floor(raw)))
        return RunStatus(state=self.state, elapsed_s=elapsed, elapsed_text=format_hms(elapsed),
                         remaining_text=remaining, percent=percent, sweep_index=self.sweep_index,
                         indeterminate=s.infinite and self.is_running)

    def _emit_status(self) -> None:
        self.listener.on_status(self.status())
