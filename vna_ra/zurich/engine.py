"""Segmented frequency / power sweeps on a Zurich UHF (GUI-agnostic).

A port of the run logic of ``main_zurich_uhf_power_sweep_Kinetics_segmented_v4``:

* A **route** (Sweep 1 / Sweep 2) is one output, input, demodulator and oscillator.
  Up to two routes run at the same time, each on its own LabOne session.
* Each route has a table of **segments** (options): a frequency span, a number of
  points, and a power or a list of powers. Enabled segments run top to bottom.
  For every (segment, power) the output amplitude is written and the LabOne
  sweeper module measures the span (forward, backward, or both).
* **Modes**: ``single`` (one pass over the segments), ``repeat`` (passes back to
  back until Stop) and ``kinetics`` (fixed-length dwell cycles: initial wait, then
  one pass or repeated passes until the dwell ends; a sweep still running at the
  end of the dwell is cut short and kept as ``incomplete``).

Differences from the original: the instrument's output amplitude is set back
after the run (``restore_amplitude``), amplitudes above :data:`MAX_VPK` are
refused, a single scan is saved to CSV too, and power-step lists don't drift.
"""

from __future__ import annotations

import csv
import logging
import math
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from ..bluefors import CHANNELS as BLUEFORS_CHANNELS
from ..bluefors import BlueforsClient, nan_readings
from ..data import ChannelReading
from .units import (FREQ_UNITS, POWER_UNITS, format_short, make_power_values, parse_power_list,
                    power_text, power_to_vpk, sanitize_filename, unique_file_path)

log = logging.getLogger(__name__)

SEGMENT_COUNT = 20
#: Largest output amplitude the app will write (UHF signal output range is 1.5 V).
MAX_VPK = 1.5
DIRECTIONS = ("Forward", "Backward", "Bidirectional")
DIRECTION_CODE = {"Forward": "F", "Backward": "R", "Bidirectional": "B"}
POINT_TYPES = {"Linear": 0, "Logarithmic": 1}
MODES = ("single", "repeat", "kinetics")
SETTINGS_NOTE = ("This app sets the LabOne Sweeper Module frequency range and the signal-output "
                 "amplitude. The sweeper steps the oscillator frequency and, with bandwidth "
                 "control Auto, the demodulator time constant. Output ON/OFF, ranges and "
                 "filters are otherwise left to LabOne.")


class UserStopped(Exception):
    """The user pressed Stop."""


# --------------------------------------------------------------------------- configuration
@dataclass
class Segment:
    """One row of the segment table, as entered."""

    option: int
    enabled: bool = False
    start_hz: float | None = None
    stop_hz: float | None = None
    points: int | None = 201
    power_start: float | None = -30.0
    power_stop: float | None = -10.0
    power_step: float | None = 1.0
    power_list: str = "-30, -20, -10"


@dataclass
class Route:
    """1-based, as shown in the GUI."""

    output: int = 1
    input: int = 1
    demod: int = 4
    osc: int = 1

    def zero_based(self) -> dict[str, int]:
        return {"output_index": self.output - 1, "input_index": self.input - 1,
                "demod_index": self.demod - 1, "oscillator_index": self.osc - 1}

    def describe(self) -> str:
        return f"Output {self.output}, Input {self.input}, Demod {self.demod}, Osc {self.osc}"


@dataclass
class ChannelConfig:
    """Everything one route (Sweep 1 / Sweep 2) needs for a run."""

    index: int = 1
    route: Route = field(default_factory=Route)
    segments: list[Segment] = field(default_factory=list)
    freq_unit: str = "MHz"
    point_type: str = "Linear"
    direction: str = "Forward"
    gap_s: float = 1.0
    power_unit: str = "dBm"
    power_mode: str = "Step"  # "Step" or "List"
    #: Optional, as in the original's per-route "Data Output": a folder for this route
    #: (blank = ``<data_dir>/Sweep<n>_Data``) and text added to its file names.
    folder: str = ""
    file_text: str = ""

    @property
    def label(self) -> str:
        return f"Sweep {self.index}"

    def data_folder(self, data_dir) -> Path:
        if self.folder.strip():
            return Path(self.folder.strip())
        return Path(data_dir) / f"Sweep{self.index}_Data"


@dataclass
class RunConfig:
    """Settings shared by both routes."""

    mode: str = "single"
    power_sweep: bool = False
    dwell_s: float = 200.0
    wait_s: float = 30.0
    repeat_spectra: bool = False
    cycle_limit: int | None = None
    save_csv: bool = True
    log_with_data: bool = True
    live_graph: bool = False
    restore_amplitude: bool = True
    #: Original "Plots during sweep": one PNG per segment and power step (drawn by the GUI).
    save_png: bool = False
    #: Amplitude axis of those PNGs, recorded in the metadata ("Linear", "Log" or "dB").
    amp_mode: str = "Linear"
    data_dir: Path = Path("UHF_data")
    file_text: str = ""
    operator: str = ""
    host: str = "localhost"
    port: int = 8004

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Unknown mode {self.mode!r}")
        if self.mode == "kinetics":
            if not self.dwell_s > 0:
                raise ValueError("Dwell must be greater than 0 s.")
            if self.wait_s < 0:
                raise ValueError("Wait cannot be negative.")
            if self.cycle_limit is not None and self.cycle_limit < 1:
                raise ValueError("Cycle limit must be at least 1.")


@dataclass
class SegmentPlan:
    """A validated, enabled segment: what will actually be measured."""

    option: int
    start_hz: float
    stop_hz: float
    points: int
    power_values: list[float]
    power_unit: str
    power_mode: str

    @property
    def power_vpk(self) -> list[float]:
        return [power_to_vpk(p, self.power_unit) for p in self.power_values]


def plan_segments(ch: ChannelConfig, power_sweep: bool) -> list[SegmentPlan]:
    """Validate the enabled rows of ``ch`` (raises ``ValueError`` naming the option)."""
    if ch.power_unit not in POWER_UNITS:
        raise ValueError(f"Power unit must be one of {', '.join(POWER_UNITS)}.")
    if ch.power_mode not in ("Step", "List"):
        raise ValueError("Power mode must be Step or List.")
    if ch.direction not in DIRECTIONS:
        raise ValueError(f"Direction must be one of {', '.join(DIRECTIONS)}.")
    if ch.point_type not in POINT_TYPES:
        raise ValueError("Sweep type must be Linear or Logarithmic.")
    if not ch.gap_s >= 0:
        raise ValueError("Gap time cannot be negative.")
    plans = []
    for seg in ch.segments:
        if not seg.enabled:
            continue
        n = seg.option
        try:
            if seg.start_hz is None or seg.stop_hz is None or seg.points is None:
                raise ValueError("start, stop and points are required")
            start, stop, points = float(seg.start_hz), float(seg.stop_hz), int(seg.points)
            if not (math.isfinite(start) and math.isfinite(stop)):
                raise ValueError("frequencies must be finite")
            if ch.power_mode == "List":
                entered = parse_power_list(seg.power_list)
            elif power_sweep:
                if None in (seg.power_start, seg.power_stop, seg.power_step):
                    raise ValueError("P start, P stop and P step are required for a power sweep")
                entered = make_power_values(seg.power_start, seg.power_stop, seg.power_step)
            else:
                if seg.power_start is None:
                    raise ValueError("P start is required")
                entered = [float(seg.power_start)]
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Option {n}: invalid frequency, points, or power value. "
                             f"Details: {exc}") from None
        if points < 2:
            raise ValueError(f"Option {n}: at least 2 points are needed.")
        if start <= 0 or stop <= 0:
            raise ValueError(f"Option {n}: frequencies must be positive.")
        if start == stop:
            raise ValueError(f"Option {n}: start and stop are the same.")
        if ch.point_type == "Logarithmic" and min(start, stop) <= 0:
            raise ValueError(f"Option {n}: a logarithmic sweep needs positive frequencies.")
        values = entered if power_sweep else entered[:1]
        for v in values:
            if ch.power_unit != "dBm" and v < 0:
                raise ValueError(f"Option {n}: voltage power values cannot be negative.")
            vpk = power_to_vpk(v, ch.power_unit)
            if vpk > MAX_VPK * (1 + 1e-9):
                raise ValueError(f"Option {n}: {power_text(v, ch.power_unit)} is "
                                 f"{vpk:.4g} Vpk, above the {MAX_VPK:g} Vpk output limit.")
        plans.append(SegmentPlan(n, start, stop, points, list(values), ch.power_unit,
                                 ch.power_mode))
    if not plans:
        raise ValueError(f"{ch.label}: enable at least one segment.")
    return plans


def route_collisions(channels: Sequence[ChannelConfig],
                     data_dir=None) -> tuple[list[str], list[str]]:
    """``(errors, warnings)`` for two routes sharing hardware (or a data folder)."""
    errors, warnings = [], []
    if len(channels) < 2:
        return errors, warnings
    a, b = channels[0].route, channels[1].route
    for name, x, y in (("output", a.output, b.output), ("demodulator", a.demod, b.demod),
                       ("oscillator", a.osc, b.osc)):
        if x == y:
            errors.append(f"Sweep 1 and Sweep 2 use the same {name} ({x}).")
    if a.input == b.input:
        warnings.append(f"Sweep 1 and Sweep 2 use the same input ({a.input}).")
    if data_dir is not None:
        try:
            same = (channels[0].data_folder(data_dir).resolve()
                    == channels[1].data_folder(data_dir).resolve())
        except OSError:
            same = False
        if same:
            warnings.append("Sweep 1 and Sweep 2 use the same data folder.")
    return errors, warnings


def sweeper_config(plan: SegmentPlan, ch: ChannelConfig, scan: int) -> dict:
    """LabOne sweeper settings for one segment (same values as the original app)."""
    return {"start": float(plan.start_hz), "stop": float(plan.stop_hz),
            "samplecount": int(plan.points), "xmapping": POINT_TYPES[ch.point_type],
            "scan": scan, "bandwidthcontrol": 2, "bandwidthoverlap": 0,
            "settling/time": 0, "settling/inaccuracy": 0.001,
            "averaging/tc": 10, "averaging/sample": 10}


# --------------------------------------------------------------------------- results
@dataclass
class PowerTrace:
    """One (segment, power) measurement: forward and/or backward sweep."""

    option: int
    power_index: int
    power_count: int
    power_value: float
    power_unit: str
    power_vpk: float
    freq_hz: np.ndarray
    fwd_amp: np.ndarray | None = None
    fwd_phase: np.ndarray | None = None
    bwd_amp: np.ndarray | None = None
    bwd_phase: np.ndarray | None = None
    incomplete: bool = False

    @property
    def power_label(self) -> str:
        return power_text(self.power_value, self.power_unit)


@dataclass
class GroupResult:
    """One pass over the enabled segments of a route."""

    channel: int
    label: str
    timestamp: str  # YYYYmmdd-HHMMSS, used in file names
    plans: list[SegmentPlan]
    traces: dict[int, list[PowerTrace]]
    power_sweep: bool
    direction: str
    power_unit: str
    freq_unit: str = "MHz"
    incomplete: bool = False
    preview: bool = False
    settings: dict = field(default_factory=dict)
    extra: list[tuple[str, object]] = field(default_factory=list)
    #: Bluefors values read when the pass ended (``None`` until read).
    readings: list[ChannelReading] | None = None
    readings_at: datetime | None = None

    def has_data(self) -> bool:
        return any(t.freq_hz.size for ts in self.traces.values() for t in ts)

    def option_complete(self, plan: SegmentPlan) -> bool:
        ts = self.traces.get(plan.option, [])
        return len(ts) == len(plan.power_values) and not any(t.incomplete for t in ts)


def _arr(values) -> np.ndarray:
    return np.asarray(list(values or []), dtype=float)


def align_to(freq: np.ndarray, other_freq: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values`` (measured at ``other_freq``) on the axis ``freq``: same, reversed or nearest."""
    if values.size == 0:
        return np.full(freq.shape, np.nan)
    if other_freq.shape == freq.shape and np.allclose(other_freq, freq, rtol=1e-12, atol=0):
        return values
    if other_freq.shape == freq.shape and np.allclose(other_freq[::-1], freq, rtol=1e-12, atol=0):
        return values[::-1]
    order = np.argsort(other_freq)
    of, ov = other_freq[order], values[order]
    idx = np.clip(np.searchsorted(of, freq), 1, max(1, of.size - 1))
    left, right = of[idx - 1], of[np.minimum(idx, of.size - 1)]
    pick = np.where(np.abs(freq - left) <= np.abs(right - freq), idx - 1, np.minimum(idx, of.size - 1))
    out = ov[pick].astype(float)
    tol = 1e-9 * np.maximum(np.abs(freq), 1.0)
    out[np.abs(of[pick] - freq) > tol] = np.nan
    return out


def directional_trace(plan: SegmentPlan, power_index: int, fwd: dict | None,
                      bwd: dict | None, incomplete: bool = False) -> PowerTrace:
    """Combine the driver's forward/backward sweeper traces for one power point."""
    def parts(trace):
        if not trace:
            return _arr([]), _arr([]), _arr([])
        x, r, p = _arr(trace.get("x")), _arr(trace.get("amplitude_r")), _arr(trace.get("phase_deg"))
        n = min(x.size, r.size, p.size)
        return x[:n], r[:n], p[:n]

    fx, fr, fp = parts(fwd)
    bx, br, bp = parts(bwd)
    freq = fx if fx.size else bx
    value = plan.power_values[power_index - 1]
    t = PowerTrace(plan.option, power_index, len(plan.power_values), value, plan.power_unit,
                   power_to_vpk(value, plan.power_unit), freq, incomplete=incomplete)
    if fx.size:
        t.fwd_amp, t.fwd_phase = fr, fp
    if bx.size:
        t.bwd_amp, t.bwd_phase = align_to(freq, bx, br), align_to(freq, bx, bp)
    return t


# --------------------------------------------------------------------------- CSV output
def csv_value(v: object) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, (int, float, np.floating, np.integer)):
        f = float(v)
        return "" if math.isnan(f) else f"{f:.12g}"
    return str(v)


def _escape(text: str) -> str:
    return f'"{text.replace(chr(34), chr(34) * 2)}"' if any(c in text for c in ',"\n\r') else text


def temperature_value(v: float | None) -> str:
    """Bluefors value for a CSV: ``NaN`` when it could not be read (as in the ZNB files)."""
    if v is None or not math.isfinite(float(v)):
        return "NaN"
    return f"{float(v):.12g}"


def bluefors_metadata(readings: Sequence[ChannelReading] | None, logging_on: bool,
                      url: str, read_at: datetime | None) -> list[tuple[str, object]]:
    """``Bluefors ...`` and ``C<n> Temperature_K / Resistance_Ohm / Reactance_Ohm`` rows."""
    meta: list[tuple[str, object]] = [("Bluefors logging", logging_on),
                                      ("Bluefors URL", url if logging_on else "n/a")]
    if read_at is not None:
        meta.append(("Bluefors read at", read_at.strftime("%Y-%m-%d %H:%M:%S")))
    for r in readings or nan_readings():
        meta += [(f"C{r.channel} Temperature_K", temperature_value(r.temperature_k)),
                 (f"C{r.channel} Resistance_Ohm", temperature_value(r.resistance_ohm)),
                 (f"C{r.channel} Reactance_Ohm", temperature_value(r.reactance_ohm))]
    return meta


def write_csv_with_metadata(path: Path, metadata: Iterable[tuple[str, object]],
                            headers: Sequence[str], columns: Sequence[np.ndarray]) -> Path:
    """The original app's layout: ``# Metadata``, ``# key,value`` rows, blank, header, data."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = max((len(c) for c in columns), default=0)
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write("# Metadata\r\n")
        for key, value in metadata:
            fh.write(f"# {_escape(str(key))},{_escape(csv_value(value))}\r\n")
        fh.write("\r\n")
        fh.write(",".join(_escape(h) for h in headers) + "\r\n")
        for i in range(rows):
            fh.write(",".join(csv_value(c[i]) if i < len(c) else "" for c in columns) + "\r\n")
    return path


def _trace_columns(prefix: str, t: PowerTrace | None, n: int) -> tuple[list[str], list]:
    names = [f"{prefix}_Frequency_Hz", f"{prefix}_Forward_Amplitude_R",
             f"{prefix}_Forward_Phase_deg", f"{prefix}_Backward_Amplitude_R",
             f"{prefix}_Backward_Phase_deg"]
    if t is None:
        return names, [np.array([])] * 5
    blank = np.full(t.freq_hz.shape, np.nan)
    cols = [t.freq_hz,
            t.fwd_amp if t.fwd_amp is not None else blank,
            t.fwd_phase if t.fwd_phase is not None else blank,
            t.bwd_amp if t.bwd_amp is not None else blank,
            t.bwd_phase if t.bwd_phase is not None else blank]
    return names, cols


def group_columns(result: GroupResult) -> tuple[list[str], list]:
    """All options in one table, one (last-power) trace each: ``Option{n}_...``."""
    headers, cols = [], []
    for plan in result.plans:
        ts = result.traces.get(plan.option) or []
        h, c = _trace_columns(f"Option{plan.option}", ts[-1] if ts else None, 0)
        headers += h
        cols += c
    return headers, cols


def option_columns(result: GroupResult, plan: SegmentPlan) -> tuple[list[str], list]:
    """Power-sweep layout for one option: ``Option01_P001_-30dBm_...`` per power."""
    headers, cols = [], []
    for t in result.traces.get(plan.option, []):
        prefix = (f"Option{plan.option:02d}_P{t.power_index:03d}_"
                  f"{sanitize_filename(t.power_label)}")
        h, c = _trace_columns(prefix, t, 0)
        headers += h
        cols += c
    return headers, cols


# --------------------------------------------------------------------------- deadline
class DeadlineStopEvent:
    """Looks like a ``threading.Event`` that is set by the user *or* when the deadline passes."""

    def __init__(self, user_event: threading.Event, deadline: float,
                 clock: Callable[[], float] = time.monotonic):
        self.user_event = user_event
        self.deadline = deadline
        self.clock = clock
        self.deadline_reached = False

    def is_set(self) -> bool:
        if self.user_event.is_set():
            return True
        if self.clock() >= self.deadline:
            self.deadline_reached = True
            return True
        return False

    def wait(self, timeout: float | None = None) -> bool:
        remaining = self.deadline - self.clock()
        limit = remaining if timeout is None else min(timeout, remaining)
        if limit > 0 and self.user_event.wait(limit):
            return True
        return self.is_set()

    def set(self) -> None:
        self.user_event.set()


# --------------------------------------------------------------------------- events
class RunEvents:
    """Callbacks from the run threads. All optional; called from worker threads."""

    def on_log(self, channel: int, message: str) -> None: ...
    def on_status(self, channel: int, option: int, status: str) -> None: ...
    def on_progress(self, channel: int, percent: float | None, text: str) -> None: ...
    def on_trace(self, channel: int, result: GroupResult) -> None: ...
    def on_saved(self, channel: int, path: Path) -> None: ...
    def on_settings(self, channel: int, settings: dict) -> None: ...
    def on_finished(self, outcomes: dict[int, str]) -> None: ...
    def on_segment_plot(self, channel: int, path: Path, plot: "SegmentPlot") -> None: ...


def result_from_sweeper_trace(channel: ChannelConfig, trace: dict, timestamp: str,
                              label: str = "Read Trace") -> GroupResult:
    """The driver's last sweeper trace (``ZurichUHF.last_sweeper_trace``) as a one-trace
    result, like the original's *Read Trace*. It is also what a sweep stopped part-way
    leaves behind, so it can be looked at and saved."""
    settings = dict(trace.get("settings") or {})
    x = _arr(trace.get("x"))
    vpk = settings.get("amplitude_vpk")
    vpk = float(vpk) if vpk is not None else math.nan
    backward = int(trace.get("scan_mode") or 0) == 3
    plan = SegmentPlan(1, float(x.min()) if x.size else math.nan,
                       float(x.max()) if x.size else math.nan, int(x.size), [vpk], "Vpk", "Step")
    fwd, bwd = (None, trace) if backward else (trace, None)
    t = directional_trace(plan, 1, fwd, bwd)
    direction = "Backward" if backward else "Forward"
    return GroupResult(channel.index, label, timestamp, [plan], {1: [t]}, False, direction,
                       "Vpk", channel.freq_unit, settings=settings,
                       extra=[("Read from", "last LabOne sweeper trace of this session")])


@dataclass
class SegmentPlot:
    """One segment at one power, to be drawn and saved (original "Plots during sweep").

    The GUI draws it; the engine only chooses the file name and the title.
    """

    title: str
    trace: PowerTrace
    freq_unit: str
    amp_mode: str = "Linear"


# --------------------------------------------------------------------------- one route
class ChannelRunner:
    """Runs one route through the selected mode on its own driver (LabOne session)."""

    def __init__(self, driver, channel: ChannelConfig, run: RunConfig,
                 stop_event: threading.Event, events: RunEvents, run_id: str = "",
                 clock: Callable[[], float] = time.monotonic,
                 wallclock: Callable[[], datetime] = datetime.now,
                 bluefors: BlueforsClient | None = None):
        """``bluefors``: read the fridge temperatures for every saved pass (``None`` = off)."""
        self.driver = driver
        self.ch = channel
        self.run = run
        self.stop_event = stop_event
        self.events = events
        self.run_id = run_id
        self.clock = clock
        self.wallclock = wallclock
        self.bluefors = bluefors
        self.settings: dict = {}
        self.last_result: GroupResult | None = None
        self.log_lines: list[str] = []
        self._amplitude_before: float | None = None
        self._t0: float | None = None
        self._reserved_png: set[Path] = set()
        #: (percent at the start of the current power step, percent one step is worth)
        self._step_span: tuple[float, float] = (0.0, 100.0)
        self.saved: list[Path] = []

    # ------------------------------------------------------------------ helpers
    def log(self, message: str) -> None:
        line = f"[{self.wallclock():%H:%M:%S}] [Sweep{self.ch.index}] {message}"
        self.log_lines.append(line)
        log.info("[Sweep%d] %s", self.ch.index, message)
        self.events.on_log(self.ch.index, message)

    def status(self, option: int, status: str) -> None:
        self.events.on_status(self.ch.index, option, status)

    def progress(self, percent: float | None, text: str) -> None:
        self.events.on_progress(self.ch.index, percent, text)

    def _log_driver_errors(self) -> None:
        for msg in self.driver.check_errors():
            self.log(f"Zurich API warning: {msg}")

    @property
    def folder(self) -> Path:
        return self.ch.data_folder(self.run.data_dir)

    @property
    def bluefors_channels(self) -> list[int]:
        return [c for _dev, c in getattr(self.bluefors, "channels", BLUEFORS_CHANNELS)]

    @property
    def temperature_log_path(self) -> Path:
        """One per route and run, in the save folder (the Sweep folders hold only sweeps):
        every saved file with the fridge temperatures."""
        return Path(self.run.data_dir) / f"{self.run_id}_Sweep{self.ch.index}_temperatures.csv"

    def read_temperatures(self, result: GroupResult) -> None:
        """Store the Bluefors values in ``result`` (once; NaN when logging is off)."""
        if result.readings is not None:
            return
        result.readings_at = self.wallclock()
        if self.bluefors is None:
            result.readings = nan_readings()
            return
        try:
            result.readings = self.bluefors.read_all()
        except Exception as exc:  # the client already turns most failures into NaN
            self.log(f"Bluefors read failed: {exc}")
            result.readings = nan_readings(self.bluefors.channels)

    def _append_temperature_log(self, result: GroupResult, paths: Sequence[Path]) -> None:
        if self.bluefors is None or not paths:
            return
        path = self.temperature_log_path
        root = Path(self.run.data_dir)
        channels = self.bluefors_channels
        temps = {r.channel: r.temperature_k for r in result.readings or []}
        elapsed = self.clock() - self._t0 if self._t0 is not None else math.nan
        when = result.readings_at or self.wallclock()
        rows = [[when.strftime("%Y-%m-%d %H:%M:%S"), f"{elapsed:.3f}",
                 p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p),
                 result.incomplete,
                 *(temperature_value(temps.get(c, math.nan)) for c in channels)]
                for p in paths]
        new = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["Measured_At", "Elapsed_s", "File", "Incomplete",
                            *(f"C{c}_Temperature_K" for c in channels)])
            w.writerows(rows)

    # ------------------------------------------------------------------ preflight
    def preflight(self) -> dict:
        """Check the route against LabOne; returns the LabOne settings (raises on problems)."""
        if not getattr(self.driver, "connected", False):
            raise RuntimeError("Zurich UHF is not connected.")
        r = self.ch.route
        route = self.driver.set_channel_route(**r.zero_based())
        settings = self.driver.read_labone_settings(route)
        problems = []
        if settings.get("detected_input_index") not in (None, route["input_index"]):
            problems.append(f"Demod {r.demod} reads {settings['detected_input_label']}, "
                            f"not Input {r.input}")
        if settings.get("detected_oscillator_index") != route["oscillator_index"]:
            problems.append(f"Demod {r.demod} uses {settings['detected_oscillator_label']}, "
                            f"not Osc {r.osc}")
        if settings.get("demod_enabled") is False:
            problems.append(f"Demod {r.demod} is disabled")
        if not settings.get("amplitude_path"):
            problems.append("no signal-output amplitude node found")
        if problems:
            raise RuntimeError("; ".join(problems) + ". Correct the routing in LabOne or the GUI.")
        if settings.get("output_on") is False:
            self.log(f"Warning: Output {r.output} is OFF in LabOne.")
        if settings.get("input_on") is False:
            self.log(f"Warning: Input {r.input} is OFF in LabOne.")
        if settings.get("amplitude_enabled") is False:
            self.log(f"Warning: amplitude enable for Demod {r.demod} is OFF on Output {r.output}.")
        self.settings = settings
        self.events.on_settings(self.ch.index, settings)
        return settings

    # ------------------------------------------------------------------ run
    def execute(self) -> str:
        """Run the configured mode. Returns ``complete``, ``stopped`` or raises."""
        self.run.validate()
        plan_segments(self.ch, self.run.power_sweep)  # fail early with a clear message
        self._amplitude_before = self.settings.get("amplitude_vpk") if self.settings else None
        self._t0 = self.clock()
        try:
            if self.run.mode == "single":
                self._single()
            elif self.run.mode == "repeat":
                self._repeat()
            else:
                self._kinetics()
        except UserStopped:
            self.log("Stopped by user.")
            return "stopped"
        except Exception:
            self._save_error_partial()
            raise
        finally:
            self._restore_amplitude()
            self._log_driver_errors()
        return "stopped" if self.stop_event.is_set() else "complete"

    def _restore_amplitude(self) -> None:
        vpk = self._amplitude_before
        if not self.run.restore_amplitude or vpk is None or not self.settings.get("amplitude_path"):
            return
        try:
            self.driver.set_output_amplitude_vpk(vpk, self.settings)
            self.log(f"Output amplitude set back to {vpk:.6g} Vpk.")
        except Exception as exc:
            self.log(f"Could not set the output amplitude back to {vpk:.6g} Vpk: {exc}")

    def _single(self) -> None:
        result = self.scan_group("Single Scan", self.stop_event, image_parts=["single"])
        self._save(result, ["single"])

    def _repeat(self) -> None:
        group = 1
        while not self.stop_event.is_set():
            gid = f"{group:04d}"
            result = self.scan_group("Continuous Scan", self.stop_event, group_id=gid,
                                     image_parts=["continuous", gid])
            result.extra.append(("Continuous scan index", group))
            self._save(result, ["continuous", gid])
            group += 1

    def _kinetics(self) -> None:
        r = self.run
        if r.wait_s >= r.dwell_s:
            self.log(f"Warning: wait ({r.wait_s:g} s) is not shorter than the dwell "
                     f"({r.dwell_s:g} s); cycles will be skipped.")
        cycle = 1
        while not self.stop_event.is_set():
            if r.cycle_limit is not None and cycle > r.cycle_limit:
                self.progress(100, f"Cycle limit complete ({r.cycle_limit})")
                return
            cid = f"{cycle:04d}"
            deadline = self.clock() + r.dwell_s
            self.progress(0, f"Cycle {cid}: initial wait")
            if r.wait_s > 0:
                waiter = DeadlineStopEvent(self.stop_event, deadline, self.clock)
                if waiter.wait(r.wait_s):
                    if self.stop_event.is_set():
                        raise UserStopped
                    self.log(f"Cycle {cid}: dwell ended during the initial wait; skipped.")
                    cycle += 1
                    continue
            spectrum = 1
            while True:
                sid = f"{spectrum:03d}" if r.repeat_spectra else None
                t0 = self.clock()
                event = DeadlineStopEvent(self.stop_event, deadline, self.clock)
                result = self.scan_group("Continuous Sweep", event, group_id=cid,
                                         image_parts=[cid] + ([sid] if sid else []))
                result.extra += [
                    ("Continuous sweep index", cycle),
                    ("Continuous spectra index", spectrum if r.repeat_spectra else ""),
                    ("Continuous dwell s", r.dwell_s), ("Continuous wait s", r.wait_s),
                    ("Continuous repeat spectra", r.repeat_spectra),
                    ("Continuous incomplete", result.incomplete),
                    ("Continuous sweep duration s", round(self.clock() - t0, 6)),
                ]
                if result.has_data():
                    parts = [cid] + ([sid] if sid else []) + (["incomplete"] if result.incomplete
                                                               else [])
                    self._save(result, parts)
                if result.incomplete or not r.repeat_spectra or event.is_set():
                    break
                spectrum += 1
            if self.stop_event.is_set():
                raise UserStopped
            remaining = deadline - self.clock()
            if remaining > 0:
                self.progress(100, f"Cycle {cid}: waiting {remaining:.1f} s for the dwell to end")
                if self.stop_event.wait(remaining):
                    raise UserStopped
            cycle += 1

    # ------------------------------------------------------------------ one pass
    def scan_group(self, label: str, stop_event, group_id: str = "",
                   image_parts: Sequence[str] = ()) -> GroupResult:
        """Measure every enabled segment at each of its powers (re-reads nothing: uses ``ch``)."""
        plans = plan_segments(self.ch, self.run.power_sweep)
        stamp = self.wallclock().strftime("%Y%m%d-%H%M%S")
        result = GroupResult(self.ch.index, label, stamp, plans, {p.option: [] for p in plans},
                             self.run.power_sweep, self.ch.direction, self.ch.power_unit,
                             self.ch.freq_unit, settings=dict(self.settings))
        self.last_result = result
        for p in self.ch.segments:
            self.status(p.option, "Awaiting" if p.enabled else "Disabled")
        settings = self.driver.read_labone_settings(self.ch.route.zero_based())
        if not settings.get("amplitude_path"):
            raise RuntimeError("No signal-output amplitude node in the current LabOne setup.")
        total = sum(len(p.power_values) for p in plans)
        done = 0
        deadline = isinstance(stop_event, DeadlineStopEvent)
        for pos, plan in enumerate(plans):
            self.status(plan.option, "Running")
            for i, value in enumerate(plan.power_values, start=1):
                if stop_event.is_set():
                    if deadline and not self.stop_event.is_set():
                        result.incomplete = True
                        self.status(plan.option, "Incomplete")
                        return self._finish_group(result)
                    self.status(plan.option, "Stopped")
                    raise UserStopped
                vpk = power_to_vpk(value, plan.power_unit)
                self.driver.set_output_amplitude_vpk(vpk, settings)
                settings["amplitude_vpk"] = vpk
                text = (f"Option {plan.option} ({pos + 1}/{len(plans)}), power {i}/"
                        f"{len(plan.power_values)}: {power_text(value, plan.power_unit)}")
                self.progress(100.0 * done / total, text)
                self._step_span = (100.0 * done / total, 100.0 / total)
                try:
                    trace = self._measure(plan, i, stop_event, result)
                except UserStopped:
                    self.status(plan.option, "Stopped")
                    raise
                result.traces[plan.option].append(trace)
                self._queue_segment_png(result, trace, image_parts)
                done += 1
                if trace.incomplete:
                    result.incomplete = True
                    self.status(plan.option, "Incomplete")
                    return self._finish_group(result)
                self.events.on_trace(self.ch.index, result)
            self.status(plan.option, "Completed")
            if pos < len(plans) - 1 and self.ch.gap_s > 0:
                self.progress(100.0 * done / total,
                              f"Gap {self.ch.gap_s:g} s: Option {plans[pos + 1].option} awaiting")
                if stop_event.wait(self.ch.gap_s):
                    if deadline and not self.stop_event.is_set():
                        result.incomplete = True
                        return self._finish_group(result)
                    self.status(plans[pos + 1].option, "Stopped")
                    raise UserStopped
        self.progress(100, "Frequency/power group complete")
        return self._finish_group(result)

    def _finish_group(self, result: GroupResult) -> GroupResult:
        if result.incomplete:
            self.progress(None, "Dwell ended: partial frequency/power group")
        result.settings = dict(self.settings)
        self.events.on_trace(self.ch.index, result)
        return result

    def _measure(self, plan: SegmentPlan, power_index: int, stop_event,
                 result: GroupResult) -> PowerTrace:
        """Forward, backward or both sweeper runs at the current amplitude."""
        scans = {"Forward": [0], "Backward": [3], "Bidirectional": [0, 3]}[self.ch.direction]
        done: dict[int, dict] = {}
        deadline = isinstance(stop_event, DeadlineStopEvent)
        want_partial = self.run.live_graph or deadline
        latest: dict[int, dict] = {}

        def live(scan: int):
            def update(trace: dict) -> None:
                latest[scan] = trace
                if self.run.live_graph:
                    preview = replace(result, traces={k: list(v) for k, v in result.traces.items()},
                                      preview=True)
                    preview.traces[plan.option].append(directional_trace(
                        plan, power_index, done.get(0) or latest.get(0),
                        done.get(3) or latest.get(3), incomplete=True))
                    self.events.on_trace(self.ch.index, preview)
            return update

        for k, scan in enumerate(scans):
            if stop_event.is_set():
                break
            self.driver.last_sweeper_trace = None

            def sweeper_progress(text: str, fraction: float | None = None,
                                 k: int = k, n: int = len(scans)) -> None:
                self._sweeper_progress(text, fraction, k, n)

            try:
                done[scan] = self.driver.run_sweeper_trace(
                    stop_event=stop_event, progress_callback=sweeper_progress,
                    trace_callback=live(scan) if want_partial else None,
                    sweeper_config=sweeper_config(plan, self.ch, scan),
                    live_read_interval_s=0.25 if want_partial else 1.0,
                    channel_route=self.ch.route.zero_based())
            except RuntimeError:
                if not (deadline and stop_event.is_set() and not self.stop_event.is_set()):
                    if self.stop_event.is_set():
                        raise UserStopped from None
                    raise
                partial = latest.get(scan) or self.driver.last_sweeper_trace
                if partial:
                    done[scan] = partial
                return directional_trace(plan, power_index, done.get(0), done.get(3),
                                         incomplete=True)
            for warning in self._count_warnings(plan, done[scan], scan):
                self.log(warning)
        if self.stop_event.is_set() and len(done) < len(scans):
            raise UserStopped
        incomplete = len(done) < len(scans)
        return directional_trace(plan, power_index, done.get(0), done.get(3), incomplete)

    @staticmethod
    def _count_warnings(plan: SegmentPlan, trace: dict, scan: int) -> list[str]:
        n = len(trace.get("x") or [])
        if n != plan.points:
            name = "forward" if scan == 0 else "backward"
            return [f"Option {plan.option}: {name} sweep returned {n} points, expected "
                    f"{plan.points}."]
        return []

    def _sweeper_progress(self, text: str, fraction: float | None = None,
                          scan_pos: int = 0, scans: int = 1) -> None:
        """Sweeper text, and the bar moved by the fraction of the scan under way
        (``scan_pos`` of ``scans`` for a bidirectional sweep)."""
        if fraction is None:
            self.progress(None, text)
            return
        base, span = self._step_span
        self.progress(base + span * (scan_pos + fraction) / scans, text)

    # ------------------------------------------------------------------ files
    def base_name(self, result: GroupResult) -> str:
        if result.power_sweep:
            ptext = "PowerSweep"
        else:
            firsts = {(p.power_values[0], p.power_unit) for p in result.plans}
            ptext = power_text(*next(iter(firsts))) if len(firsts) == 1 else "SegmentStartPowers"
        parts = [result.timestamp, f"Sweep{self.ch.index}", DIRECTION_CODE[result.direction],
                 ptext, self.run.file_text, self.ch.file_text]
        return "_".join(sanitize_filename(p) for p in parts if str(p).strip())

    def segment_png_path(self, result: GroupResult, trace: PowerTrace,
                         image_parts: Sequence[str] = ()) -> Path:
        """The original's naming, in the route's folder::

            <stamp>_Sweep<n>_<F|R|B>_<power>_<text>_<mode parts>_power<NNNN>_option<n>[_incomplete].png
        """
        parts = [result.timestamp, f"Sweep{self.ch.index}", DIRECTION_CODE[result.direction],
                 power_text(trace.power_value, trace.power_unit), self.run.file_text,
                 self.ch.file_text]
        base = "_".join(sanitize_filename(p) for p in parts if str(p).strip())
        suffix = [*image_parts, f"power{trace.power_index:04d}", f"option{trace.option}"]
        if trace.incomplete:
            suffix.append("incomplete")
        stem = f"{base}_" + "_".join(sanitize_filename(p) for p in suffix if str(p))
        path = unique_file_path(self.folder / f"{stem}.png")
        k = 1
        while path in self._reserved_png:  # the GUI writes it later: not on disk yet
            path = self.folder / f"{stem}_{k:03d}.png"
            k += 1
        self._reserved_png.add(path)
        return path

    def plot_title(self, trace: PowerTrace) -> str:
        """``12/07/2026 10:15:00 | Data taken by ... | Sweep 1, -30dBm`` (the original's header)."""
        parts = [self.wallclock().strftime("%m/%d/%Y %H:%M:%S")]
        if self.run.operator:
            parts.append(f"Data taken by {self.run.operator}")
        parts.append(f"{self.ch.label}, {trace.power_label}, Option {trace.option}"
                     + (" (incomplete)" if trace.incomplete else ""))
        return " | ".join(parts)

    def _queue_segment_png(self, result: GroupResult, trace: PowerTrace,
                           image_parts: Sequence[str]) -> None:
        if not self.run.save_png or result.preview or not trace.freq_hz.size:
            return
        try:
            path = self.segment_png_path(result, trace, image_parts)
            self.events.on_segment_plot(self.ch.index, path, SegmentPlot(
                self.plot_title(trace), trace, result.freq_unit, self.run.amp_mode))
        except Exception as exc:  # a plot must never stop the measurement
            self.log(f"Option {trace.option} plot not saved: {exc}")

    def metadata(self, result: GroupResult) -> list[tuple[str, object]]:
        s, r, ch = result.settings or self.settings, self.run, self.ch
        meta: list[tuple[str, object]] = [
            ("Date/time", self.wallclock().strftime("%Y-%m-%d %H:%M:%S")),
            ("Module", result.label),
            ("Device", s.get("device", getattr(self.driver, "device", ""))),
            ("Output", s.get("output_label", "")),
            ("Output ON", s.get("output_on", "")),
            ("Amplitude node", s.get("amplitude_path", "")),
            ("Demodulator", s.get("demod_label", "")),
            ("Oscillator", s.get("oscillator_label", "")),
            ("Current oscillator frequency Hz", s.get("frequency_hz")),
            ("Current data rate Sa/s", s.get("data_rate_hz")),
            ("LabOne host", r.host),
            ("LabOne port", r.port),
            ("Measurement channel", ch.label),
            ("Common run ID", self.run_id),
            ("Selected signal output", ch.route.output),
            ("Selected signal input", ch.route.input),
            ("Selected demodulator", ch.route.demod),
            ("Selected oscillator", ch.route.osc),
            ("Channel data folder", self.folder),
            ("Run mode", r.mode),
            ("Power sweep enabled", r.power_sweep),
            ("Power sweep unit", ch.power_unit),
            ("Power entry mode", ch.power_mode),
            ("Frequency unit", ch.freq_unit),
            ("Segment gap s", ch.gap_s),
            ("Sweep point type", ch.point_type),
            ("Sweep direction", ch.direction),
            ("Restore amplitude after run", r.restore_amplitude),
            ("Amplitude before run Vpk", self._amplitude_before),
        ]
        if r.mode == "kinetics":
            meta += [("Continuous cycle limit enabled", r.cycle_limit is not None),
                     ("Continuous dwell cycle limit", r.cycle_limit or "")]
        if r.operator:
            meta.append(("Data taken by", r.operator))
        meta.append(("Settings note", SETTINGS_NOTE))
        meta.append(("Incomplete", result.incomplete))
        meta += bluefors_metadata(result.readings, self.bluefors is not None,
                                  getattr(self.bluefors, "base_url", ""), result.readings_at)
        meta.append(("Enabled segment options", ",".join(str(p.option) for p in result.plans)))
        for p in result.plans:
            meta += [(f"Option {p.option} start Hz", p.start_hz),
                     (f"Option {p.option} stop Hz", p.stop_hz),
                     (f"Option {p.option} points", p.points),
                     (f"Option {p.option} power unit", p.power_unit),
                     (f"Option {p.option} power entry mode", p.power_mode),
                     (f"Option {p.option} power values",
                      ",".join(format_short(v) for v in p.power_values))]
        meta += self._original_metadata(result)
        return meta + list(result.extra)

    def _original_metadata(self, result: GroupResult) -> list[tuple[str, object]]:
        """Rows the stand-alone app wrote that the rows above don't already cover: the plot
        and route options, and every segment row as entered (all 20, enabled or not)."""
        r, ch = self.run, self.ch
        meta: list[tuple[str, object]] = [
            ("Output state note", "Output ON/OFF is controlled only from LabOne software."),
            ("Live graph during sweep", r.live_graph),
            ("Save plots during sweep", r.save_png),
            ("Plot amplitude Y mode", r.amp_mode),
        ]
        if ch.file_text:
            meta.append(("Route file text", ch.file_text))
        planned = {p.option for p in result.plans}
        scale = FREQ_UNITS.get(ch.freq_unit, 1.0)
        unit, pu = ch.freq_unit, ch.power_unit
        for seg in ch.segments:
            n = seg.option
            meta += [
                (f"Option {n} enabled", bool(seg.enabled)),
                (f"Option {n} start {unit}",
                 "" if seg.start_hz is None else format_short(seg.start_hz / scale)),
                (f"Option {n} stop {unit}",
                 "" if seg.stop_hz is None else format_short(seg.stop_hz / scale)),
            ]
            if n not in planned:  # already written above for the measured options
                meta.append((f"Option {n} points", "" if seg.points is None else seg.points))
            meta += [(f"Option {n} P Start {pu}", seg.power_start),
                     (f"Option {n} P Stop {pu}", seg.power_stop),
                     (f"Option {n} P Step {pu}", seg.power_step),
                     (f"Option {n} P List {pu}", seg.power_list)]
        return meta

    def save_result(self, result: GroupResult, suffix_parts: Sequence[str] = (),
                    folder: Path | None = None) -> list[Path]:
        """Write ``result`` as CSV (one file, or one per option for power sweeps)."""
        folder = Path(folder) if folder else self.folder
        stem = "_".join([self.base_name(result), *[sanitize_filename(s) for s in suffix_parts]])
        meta = self.metadata(result)
        paths = []
        if result.power_sweep:
            for plan in result.plans:
                if not result.traces.get(plan.option):
                    continue
                sub = folder / f"Option{plan.option:02d}"
                path = unique_file_path(sub / f"{stem}_Option{plan.option:02d}.csv")
                headers, cols = option_columns(result, plan)
                extra = [("Saved option", plan.option),
                         ("Saved option power trace count", len(result.traces[plan.option])),
                         ("Saved option folder", sub)]
                paths.append(write_csv_with_metadata(path, meta + extra, headers, cols))
        else:
            path = unique_file_path(folder / f"{stem}.csv")
            headers, cols = group_columns(result)
            paths.append(write_csv_with_metadata(path, meta, headers, cols))
        for path in paths:
            if self.run.log_with_data:
                path.with_name(f"{path.stem}_log.txt").write_text(
                    "\n".join(self.log_lines) + "\n", encoding="utf-8")
            self.saved.append(path)
            self.log(f"Saved {path}")
            self.events.on_saved(self.ch.index, path)
        return paths

    def _save(self, result: GroupResult, suffix_parts: Sequence[str]) -> None:
        if self.run.save_csv and result.has_data():
            self.read_temperatures(result)
            paths = self.save_result(result, suffix_parts)
            self._append_temperature_log(result, paths)

    def _save_error_partial(self) -> None:
        result = self.last_result
        if not (self.run.save_csv and result is not None and result.has_data()):
            return
        try:
            result.extra.append(("Saved after channel error", True))
            self.read_temperatures(result)
            paths = self.save_result(result, ["error_partial"])
            self._append_temperature_log(result, paths)
        except Exception as exc:
            self.log(f"Could not save the partial data: {exc}")


# --------------------------------------------------------------------------- both routes
class ZurichRun:
    """Runs one or two routes in parallel threads; ``on_finished`` reports each outcome."""

    def __init__(self, drivers: dict[int, object], channels: Sequence[ChannelConfig],
                 run: RunConfig, events: RunEvents,
                 clock: Callable[[], float] = time.monotonic,
                 wallclock: Callable[[], datetime] = datetime.now,
                 bluefors_factory: Callable[[], BlueforsClient] | None = None):
        """``bluefors_factory``: makes one Bluefors client per route (``None`` = no logging)."""
        run.validate()
        errors, self.warnings = route_collisions(channels, run.data_dir)
        if errors:
            raise ValueError(" ".join(errors))
        for ch in channels:
            plan_segments(ch, run.power_sweep)
        self.stop_event = threading.Event()
        self.run_id = wallclock().strftime("%Y%m%d-%H%M%S")
        self.events = events
        self.runners = {ch.index: ChannelRunner(
            drivers[ch.index], ch, run, self.stop_event, events, self.run_id, clock, wallclock,
            bluefors=bluefors_factory() if bluefors_factory else None) for ch in channels}
        self.outcomes: dict[int, str] = {}
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._coordinate, name="zurich-run", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: float | None = None) -> bool:
        if self._thread is not None:
            self._thread.join(timeout)
        return not self.is_alive()

    def _coordinate(self) -> None:
        for w in self.warnings:
            for idx in self.runners:
                self.events.on_log(idx, f"Warning: {w}")
                break
        threads = []
        for idx, runner in self.runners.items():
            try:
                runner.preflight()
                runner.log(f"Route verified: {runner.ch.route.describe()}")
            except Exception as exc:
                self.outcomes[idx] = "error"
                runner.log(f"Preflight error: {exc}")
                self.events.on_progress(idx, None, "Preflight error")
                continue
            t = threading.Thread(target=self._run_channel, args=(idx, runner),
                                 name=f"zurich-sweep{idx}", daemon=True)
            threads.append(t)
            t.start()
        for t in threads:
            t.join()
        self.events.on_finished(dict(self.outcomes))

    def _run_channel(self, idx: int, runner: ChannelRunner) -> None:
        try:
            self.outcomes[idx] = runner.execute()
        except Exception as exc:
            log.exception("Sweep %d failed", idx)
            self.outcomes[idx] = "error"
            runner.log(f"Error: {exc}")
            self.events.on_progress(idx, None, "Channel error")
