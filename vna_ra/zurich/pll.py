"""Long PID/PLL recordings on a Zurich UHF (GUI-agnostic).

The PID/PLL loop is set up in LabOne (or from the app), then the demodulator that
feeds it is streamed to CSV for as long as needed (days to weeks):

* **Rates.** The UHF streams a demodulator at ``clockbase / 2**k`` samples per second
  (1.8 GHz / 2**27 = 13.41 Sa/s, 1.8 GHz / 2**20 = 1.717 kSa/s, ...). :func:`supported_rates`
  lists them, :func:`nearest_rate` snaps a typed value to the closest one.
* **PID/PLL settings.** :func:`read_pid` reads every setting of one PID (the LabOne
  PID/PLL tab), :func:`apply_pid` writes only what differs, the enable switch last,
  and reads it back to report anything the device adjusted.
* **Recording.** :class:`PllRecorder` subscribes to ``demods/<n>/sample`` on its own
  LabOne session and appends every sample to CSV files, flushed after every poll. A
  new file is started when the current one reaches its time span or row count, when the
  demodulator rate changes, after a reconnection and on request (e.g. after new PID
  settings). Lost samples are counted from the instrument timestamps, a lost
  connection is retried until Stop, and the run stops before the disk fills up.

Columns of every file: ``Time_s, Frequency_Hz, Amplitude_R_Vrms`` and then the rest of
the demodulator sample (see :data:`CSV_COLUMNS`).
"""

from __future__ import annotations

import csv
import itertools
import logging
import math
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .. import __version__
from ..bluefors import CHANNELS as BLUEFORS_CHANNELS
from ..bluefors import BlueforsClient, nan_readings
from .engine import _escape, bluefors_metadata, csv_value, temperature_value
from .units import sanitize_filename

log = logging.getLogger(__name__)

# =========================================================================== rates
#: UHF clock base (``/dev/clockbase``); timestamps count in these ticks.
CLOCKBASE_HZ = 1.8e9
#: Rates offered: clockbase / 2**k for k in this range, i.e. 109.9 kSa/s down to 0.42 Sa/s.
#: The UHF can stream faster (up to 14 MSa/s, k = 7), but not to a CSV file over USB.
RATE_EXPONENTS = range(14, 33)
#: A typed rate within this fraction of a supported one is taken as that rate
#: (LabOne shows 4 digits: "13.41" is 1.8 GHz / 2**27 = 13.411045...).
RATE_TOLERANCE = 2e-3
#: Above this, writing CSV may not keep up on a slow disk (a warning only).
HIGH_RATE = 15e3
#: Rough size of one CSV row, for the disk-space estimate.
BYTES_PER_ROW = 215
#: Bluefors channels written on every row, after the amplitude (latest reading held).
ROW_TEMPERATURE_CHANNELS = (5, 6)


def supported_rates(clockbase: float = CLOCKBASE_HZ) -> list[float]:
    """Demodulator rates the UHF can stream, lowest first."""
    return [clockbase / 2 ** k for k in reversed(RATE_EXPONENTS)]


def nearest_rate(value: float, clockbase: float = CLOCKBASE_HZ) -> float:
    """The supported rate closest to ``value`` (on a log scale, as each is half the next)."""
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError("The rate must be a positive number.")
    k = round(math.log2(clockbase / value))
    k = min(max(k, RATE_EXPONENTS.start), RATE_EXPONENTS.stop - 1)
    return clockbase / 2 ** k


def is_supported_rate(value: float, clockbase: float = CLOCKBASE_HZ) -> bool:
    try:
        r = nearest_rate(value, clockbase)
    except ValueError:
        return False
    return abs(float(value) - r) <= RATE_TOLERANCE * r


# =========================================================================== numbers
_SI_PREFIXES = (("G", 1e9), ("M", 1e6), ("k", 1e3), ("", 1.0), ("m", 1e-3), ("u", 1e-6),
                ("n", 1e-9))
_SI_SCALE = {"G": 1e9, "M": 1e6, "k": 1e3, "K": 1e3, "": 1.0, "m": 1e-3, "u": 1e-6,
             "µ": 1e-6, "μ": 1e-6, "n": 1e-9}


def format_si(value: float | None, digits: int = 4) -> str:
    """LabOne style: ``13.41``, ``1.717k``, ``64.10601568M`` (``digits`` significant)."""
    if value is None:
        return ""
    v = float(value)
    if not math.isfinite(v):
        return str(v)
    if v == 0:
        return "0"
    a = abs(v)
    for prefix, scale in _SI_PREFIXES:
        if a >= scale or prefix == "n":
            text = f"{v / scale:.{digits}g}"
            if abs(float(text)) >= 1000 and prefix != "G":  # 999.96 -> 1000: next prefix up
                up = _SI_PREFIXES[_SI_PREFIXES.index((prefix, scale)) - 1]
                return f"{v / up[1]:.{digits}g}{up[0]}"
            return text + prefix
    return f"{v:.{digits}g}"


def parse_si(text: str) -> float:
    """``"499.6m"``, ``"64.106 MHz"``, ``"1.717k"``, ``"1e3"``, ``"13.41 Sa/s"`` -> float.

    The prefix is case-sensitive (``m`` milli, ``M`` mega); a trailing unit is ignored.
    """
    import re
    t = str(text).strip().replace("−", "-")
    m = re.match(r"^([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*([GMkKmuµμn]?)"
                 r"\s*(?:[A-Za-z°/]*)$", t)
    if not m:
        raise ValueError(f"Cannot read the number {text!r}.")
    prefix = m.group(2)
    # "5 Hz" / "3 s": a letter that is not a prefix belongs to the unit; "1 m" is milli.
    value = float(m.group(1)) * _SI_SCALE[prefix]
    if not math.isfinite(value):
        raise ValueError(f"{text!r} is not a finite number.")
    return value


def format_rate(rate: float) -> str:
    return f"{format_si(rate, 4)} Sa/s"


# =========================================================================== PID settings
@dataclass(frozen=True)
class PidField:
    """One setting of ``/dev/pids/<n>/...`` as LabOne's PID/PLL tab shows it."""

    node: str
    label: str
    kind: str  # "float", "int", "bool" or "enum"
    options: tuple[tuple[int, str], ...] = ()
    one_based: bool = False  # a channel number LabOne shows from 1
    tip: str = ""

    def text(self, value) -> str:
        """Value as shown to the user (enum names, 1-based channels)."""
        if value is None:
            return ""
        if self.kind == "enum":
            return dict(self.options).get(int(value), str(value))
        if self.kind == "bool":
            return "On" if int(value) else "Off"
        if self.kind == "int":
            return str(int(value) + (1 if self.one_based else 0))
        return f"{float(value):.12g}"


PID_MODES = ((0, "PID"), (1, "PLL"), (2, "ExtRef"))
PID_AUTOMODES = ((0, "Off"), (1, "PID coefficients"), (2, "Coefficients + filter, low BW"),
                 (3, "Coefficients + filter, high BW"))
PID_INPUTS = ((0, "Demod X"), (1, "Demod Y"), (2, "Demod R"), (3, "Demod Θ"), (4, "Aux In"),
              (5, "Aux Out"), (6, "AU Cartesian"), (7, "AU Polar"))
PID_OUTPUTS = ((0, "Output 1 amplitude"), (1, "Output 2 amplitude"), (2, "Oscillator frequency"),
               (3, "Demod phase"), (5, "Aux Out offset"), (7, "Signal Out offset"))
FILTER_ORDERS = tuple((n, str(n)) for n in range(1, 9))
#: Input / output selections that pick a demodulator / an oscillator.
DEMOD_INPUTS = (0, 1, 2, 3)
OUTPUT_OSC_FREQUENCY = 2

PID_FIELDS: tuple[PidField, ...] = (
    PidField("enable", "Enable", "bool"),
    PidField("mode", "Mode", "enum", PID_MODES),
    PidField("pll/automode", "Auto mode", "enum", PID_AUTOMODES,
             tip="LabOne adapts the coefficients (and filter) itself when on"),
    PidField("input", "Input", "enum", PID_INPUTS),
    PidField("inputchannel", "Input channel", "int", one_based=True,
             tip="Demodulator (or Aux) number, from 1"),
    PidField("setpoint", "Setpoint", "float", tip="deg for Demod Θ, V for X / Y / R"),
    PidField("phaseunwrap", "Phase unwrap", "bool"),
    PidField("demod/timeconstant", "Filter time constant", "float",
             tip="Time constant of the input demodulator's low-pass filter (s)"),
    PidField("demod/order", "Filter order", "enum", FILTER_ORDERS),
    PidField("demod/harmonic", "Harmonic", "int"),
    PidField("output", "Output", "enum", PID_OUTPUTS),
    PidField("outputchannel", "Output channel", "int", one_based=True,
             tip="Oscillator (or output) number, from 1"),
    PidField("center", "Center", "float", tip="Hz for an oscillator frequency"),
    PidField("limitlower", "Lower limit", "float", tip="Relative to Center"),
    PidField("limitupper", "Upper limit", "float", tip="Relative to Center"),
    PidField("p", "P", "float"),
    PidField("i", "I", "float"),
    PidField("d", "D", "float"),
    PidField("dlimittimeconstant", "D limit time constant", "float",
             tip="Low-pass on the D term, as a time constant (s); 0 = off"),
    PidField("rate", "PID rate", "float", tip="Loop update rate (Hz)"),
    PidField("keepint", "Keep integral", "bool",
             tip="Keep the integral error when the PID is switched off and on"),
    PidField("stream/rate", "Stream max rate", "float",
             tip="Rate of the PID data streamed to LabOne's plots (Sa/s)"),
)
FIELD_BY_NODE = {f.node: f for f in PID_FIELDS}
#: Read-only values of the running PID (LabOne's "PID Indicators").
PID_INDICATORS = ("error", "shift", "value", "pll/locked", "stream/effectiverate")


def filter_factor(order: int) -> float:
    """``2π·f3dB·τ`` of an ``order``-th order low-pass (LabOne's BW ↔ time constant)."""
    n = int(order)
    return math.sqrt(2 ** (1 / n) - 1) if n > 0 else 1.0


def tc_to_bw(tc: float, order: int) -> float:
    return filter_factor(order) / (2 * math.pi * tc) if tc > 0 else math.inf


def bw_to_tc(bw: float, order: int) -> float:
    return filter_factor(order) / (2 * math.pi * bw) if bw > 0 else math.inf


def _read_value(driver, path: str, kind: str):
    if kind == "float":
        return driver.get_double(path)
    return driver.get_int(path)


def read_pid(driver, pid: int) -> dict[str, float | int | None]:
    """Every :data:`PID_FIELDS` setting of PID ``pid`` (0-based); ``None`` if a node is missing."""
    out: dict[str, float | int | None] = {}
    for f in PID_FIELDS:
        try:
            out[f.node] = _read_value(driver, driver.node(f"pids/{pid}/{f.node}"), f.kind)
        except Exception:
            out[f.node] = None
    return out


def read_pid_indicators(driver, pid: int) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for node in PID_INDICATORS:
        try:
            out[node] = driver.get_double(driver.node(f"pids/{pid}/{node}"))
        except Exception:
            out[node] = None
    return out


def _differs(a, b, rel: float) -> bool:
    if a is None or b is None:
        return a is not b
    a, b = float(a), float(b)
    return abs(a - b) > rel * max(abs(a), abs(b), 1e-300)


def pid_changes(current: dict, wanted: dict) -> list[tuple[PidField, object, object]]:
    """``(field, device value, wanted value)`` for each setting that would change.

    Floats are compared to 1 part in 10⁶, so values read from LabOne and written back
    unchanged are not rewritten (the device stores single-precision numbers)."""
    changes = []
    for f in PID_FIELDS:
        if f.node not in wanted or wanted[f.node] is None:
            continue
        new, old = wanted[f.node], current.get(f.node)
        if f.kind == "float":
            if _differs(old, new, 1e-6):
                changes.append((f, old, float(new)))
        elif old is None or int(old) != int(new):
            changes.append((f, old, int(new)))
    return changes


@dataclass
class ApplyReport:
    changes: list[tuple[PidField, object, object]]
    readback: dict
    #: ``(field, asked, got)`` where the device kept a different value than written.
    adjusted: list[tuple[PidField, object, object]]


def apply_pid(driver, pid: int, wanted: dict, current: dict | None = None) -> ApplyReport:
    """Write the settings in ``wanted`` that differ from the device, ``enable`` last."""
    current = read_pid(driver, pid) if current is None else current
    changes = pid_changes(current, wanted)
    ordered = ([c for c in changes if c[0].node != "enable"]
               + [c for c in changes if c[0].node == "enable"])
    for f, _old, new in ordered:
        path = driver.node(f"pids/{pid}/{f.node}")
        if f.kind == "float":
            driver.set_double(path, new)
        else:
            driver.set_int(path, new)
    if changes:
        driver.sync()
    readback = read_pid(driver, pid)
    adjusted = [(f, new, readback.get(f.node)) for f, _old, new in changes
                if _differs(readback.get(f.node), new, 1e-4)]
    return ApplyReport(changes, readback, adjusted)


def set_demod_rate(driver, demod: int, rate: float) -> float:
    """Write the streaming rate of demodulator ``demod`` (0-based); returns what the device took."""
    path = driver.node(f"demods/{demod}/rate")
    driver.set_double(path, float(rate))
    driver.sync()
    return driver.get_double(path)


def read_clockbase(driver) -> float:
    try:
        cb = driver.get_double(driver.node("clockbase"))
        return cb if cb > 0 else CLOCKBASE_HZ
    except Exception:
        return CLOCKBASE_HZ


DEMOD_NODES = (("enable", "int"), ("rate", "float"), ("oscselect", "int"), ("adcselect", "int"),
               ("timeconstant", "float"), ("order", "int"), ("harmonic", "int"),
               ("sinc", "int"), ("trigger", "int"), ("phaseshift", "float"))


def read_demod(driver, demod: int) -> dict:
    """The streaming demodulator's settings and its oscillator frequency."""
    out: dict = {}
    for node, kind in DEMOD_NODES:
        try:
            out[node] = _read_value(driver, driver.node(f"demods/{demod}/{node}"), kind)
        except Exception:
            out[node] = None
    osc = out.get("oscselect") or 0
    try:
        out["osc_freq"] = driver.get_double(driver.node(f"oscs/{osc}/freq"))
    except Exception:
        out["osc_freq"] = None
    return out


# =========================================================================== CSV
#: ``(header, printf format)``: the first three are time, frequency and amplitude.
CSV_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Time_s", "%.9f"),
    ("Frequency_Hz", "%.6f"),
    ("Amplitude_R_Vrms", "%.10g"),
    ("C5_Temperature_K", "%s"),
    ("C6_Temperature_K", "%s"),
    ("Theta_deg", "%.8g"),
    ("X_Vrms", "%.10g"),
    ("Y_Vrms", "%.10g"),
    ("Shift_Hz", "%.6f"),
    ("AuxIn1_V", "%.8g"),
    ("AuxIn2_V", "%.8g"),
    ("DIO", "%d"),
    ("Trigger", "%d"),
    ("Osc_Phase_rad", "%.8g"),
    ("Timestamp_ticks", "%d"),
    ("Unix_time_s", "%.6f"),
    ("Missing_before", "%d"),
    ("PLL_locked", "%s"),
)
COLUMN_NOTE = (
    "Time_s: seconds since the first sample of the run, from the instrument clock "
    "(continues across files). Frequency_Hz: demodulator (oscillator) frequency, which the "
    "PLL controls. Amplitude_R_Vrms = sqrt(X^2+Y^2). C5_Temperature_K, C6_Temperature_K: "
    "Bluefors channels 5 and 6, the latest reading (taken every Bluefors interval, so the "
    "value repeats between readings; NaN if logging is off or the read failed). Theta_deg = atan2(Y, X), the phase the "
    "PLL locks. Shift_Hz = Frequency_Hz - PID center (blank if the PID does not drive this "
    "demodulator's oscillator). Osc_Phase_rad: the sample's oscillator phase, not the "
    "demodulated phase. Timestamp_ticks: instrument clock ticks (clock base). Unix_time_s: "
    "PC time of the sample. Missing_before: samples lost just before this row. PLL_locked: "
    "lock state, read about once a second (blank if the PID is not in PLL mode).")


class WriteError(OSError):
    """Writing to the data folder failed (disk unplugged, full ...) after ``done`` rows of
    the block were safely written."""

    def __init__(self, done: int, cause: Exception):
        super().__init__(str(cause))
        self.done = done
        self.cause = cause


class RollingCsv:
    """Appends rows to ``<stem>_part00001.csv``, ``_part00002`` ... in ``folder``.

    A file gets its metadata (from ``header_fn``) and column header when it is opened,
    which happens lazily on the first row after a roll. It is flushed after every
    :meth:`write` and fsync'ed every ``fsync_s`` seconds. A new file is started when the
    current one holds ``max_rows`` rows or spans ``max_span_s`` seconds of ``Time_s``.
    """

    def __init__(self, folder: Path, stem: str, *, max_rows: int, max_span_s: float,
                 header_fn: Callable[[int, str, str], list[tuple[str, object]]],
                 columns: Sequence[tuple[str, str]] = CSV_COLUMNS, fsync_s: float = 10.0,
                 clock: Callable[[], float] = time.monotonic):
        if max_rows < 1 or not max_span_s > 0:
            raise ValueError("A file must hold at least one row and span more than 0 s.")
        self.folder = Path(folder)
        self.stem = stem
        self.max_rows = int(max_rows)
        self.max_span_s = float(max_span_s)
        self.header_fn = header_fn
        self.columns = list(columns)
        self.fsync_s = fsync_s
        self.clock = clock
        self.part = 0
        self.path: Path | None = None
        self.paths: list[Path] = []
        self.rows_in_file = 0
        self.rows_total = 0
        self.bytes_total = 0
        self._fh = None
        self._file_t0: float | None = None
        self._next_reason = "run started"
        self._last_fsync = clock()
        self.on_open: Callable[[Path], None] | None = None

    @property
    def names(self) -> list[str]:
        return [name for name, _ in self.columns]

    def roll(self, reason: str) -> None:
        """Close the current file; the next row starts a new one (``reason`` goes in it)."""
        self._close_file()
        self._next_reason = reason

    def set_folder(self, folder: Path, reason: str) -> None:
        """Continue in ``folder`` (the old one is given up without flushing: it failed)."""
        self._abandon()
        self.folder = Path(folder)
        self._next_reason = reason

    def _abandon(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except (OSError, ValueError):
                pass
            self._fh = None

    def _open(self) -> None:
        self._close_file()
        previous = self.paths[-1].name if self.paths else ""
        part = self.part + 1
        path = self.folder / f"{self.stem}_part{part:05d}.csv"
        meta = self.header_fn(part, self._next_reason, previous)
        lines = ["# Metadata"]
        lines += [f"# {_escape(str(k))},{_escape(csv_value(v))}" for k, v in meta]
        lines += ["", ",".join(self.names), ""]
        text = "\r\n".join(lines)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("w", encoding="utf-8", newline="")
        self._fh.write(text)
        self._fh.flush()
        self.part, self.path = part, path
        self.bytes_total += len(text)
        self.paths.append(self.path)
        self.rows_in_file = 0
        self._file_t0 = None
        self._next_reason = "previous file full"
        if self.on_open:
            self.on_open(self.path)

    def write(self, columns: dict[str, Sequence], fmts: dict[str, str] | None = None) -> None:
        """Append rows; ``columns`` maps every column name to a sequence (``Time_s`` sorted)."""
        fmts = dict(self.columns) | (fmts or {})
        times = np.asarray(columns["Time_s"], dtype=float)
        n = times.size
        line = ",".join(fmts[name] for name in self.names) + "\r\n"
        lists = [list(columns[name]) for name in self.names]
        i = 0
        while i < n:
            if self._fh is None:
                try:
                    self._open()
                except OSError as exc:
                    self._abandon()
                    raise WriteError(i, exc) from exc
            t0 = self._file_t0 if self._file_t0 is not None else times[i]
            end_by_time = i + int(np.searchsorted(times[i:], t0 + self.max_span_s, side="left"))
            end_by_rows = i + self.max_rows - self.rows_in_file
            j = min(n, end_by_time, end_by_rows)
            if j <= i:  # this file is full
                self.roll("row limit" if end_by_rows <= i else "time limit")
                continue
            text = "".join(line % row for row in zip(*(c[i:j] for c in lists)))
            try:
                self._fh.write(text)
                self._fh.flush()  # only rows that reached the disk count as written
            except (OSError, ValueError) as exc:
                self._abandon()
                raise WriteError(i, exc if isinstance(exc, OSError) else OSError(str(exc)))
            self.bytes_total += len(text)
            self.rows_in_file += j - i
            self.rows_total += j - i
            if self._file_t0 is None:
                self._file_t0 = float(times[i])
            i = j
        if self._fh is not None:
            if self.clock() - self._last_fsync >= self.fsync_s:
                self._fsync()

    def _fsync(self) -> None:
        import os
        try:
            os.fsync(self._fh.fileno())
        except (OSError, ValueError):
            pass
        self._last_fsync = self.clock()

    def _close_file(self) -> None:
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fsync()
            except (OSError, ValueError) as exc:
                log.warning("Could not close %s cleanly: %s", self.path, exc)
            finally:
                self._abandon()

    def close(self) -> None:
        self._close_file()


# =========================================================================== recording
@dataclass
class RecordConfig:
    """What to record and how to split it into files."""

    demod: int = 3  # 0-based: Demod 4
    pid: int | None = 0  # 0-based PID whose settings go in the metadata (None: none)
    rate: float | None = None  # write this demodulator rate at the start (None: keep)
    data_dir: Path = Path("UHF_PLL_data")
    file_text: str = ""
    operator: str = ""
    rollover_s: float = 3600.0
    rollover_rows: int = 1_000_000
    duration_s: float | None = None  # stop after this long (None: until Stop)
    poll_s: float = 0.5
    min_free_gb: float = 2.0
    temperature_interval_s: float = 60.0
    reconnect_delays_s: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0, 30.0, 60.0)
    plot_points_per_poll: int = 200
    #: Where to continue if the data folder stops taking data (external disk unplugged or
    #: failing): the run folder is recreated here. ``None``: the run stops instead.
    fallback_dir: Path | None = None
    host: str = "localhost"
    port: int = 8004

    def validate(self) -> None:
        if not 0 <= self.demod < 8:
            raise ValueError("The demodulator must be 1 to 8.")
        if self.rate is not None and not is_supported_rate(self.rate):
            raise ValueError(f"{format_rate(self.rate)} is not a rate the UHF supports; "
                             f"the nearest is {format_rate(nearest_rate(self.rate))}.")
        if not self.rollover_s > 0:
            raise ValueError("The file length must be more than 0.")
        if self.rollover_rows < 1000:
            raise ValueError("A file must be allowed at least 1000 rows.")
        if self.duration_s is not None and not self.duration_s > 0:
            raise ValueError("The duration must be more than 0.")
        if not 0.05 <= self.poll_s <= 5:
            raise ValueError("The poll interval must be 0.05 to 5 s.")


class RecorderEvents:
    """Callbacks from the recording thread (all optional)."""

    def on_log(self, message: str) -> None: ...
    def on_stats(self, stats: dict) -> None: ...
    def on_data(self, t: np.ndarray, freq: np.ndarray, amp: np.ndarray) -> None: ...
    def on_file(self, path: Path) -> None: ...
    def on_folder(self, folder: Path) -> None: ...
    def on_finished(self, outcome: str, message: str) -> None: ...


class _Stopped(Exception):
    pass


class PllRecorder:
    """Streams one demodulator to rolling CSV files in a background thread.

    ``connect()`` returns a connected :class:`~vna_ra.zurich.driver.ZurichUHF`. It is
    called at the start and again after a lost connection, so the recorder has a LabOne
    session of its own and the GUI can keep reading and writing settings on another.
    """

    def __init__(self, connect: Callable[[], object], config: RecordConfig,
                 events: RecorderEvents | None = None,
                 bluefors: BlueforsClient | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 wallclock: Callable[[], float] = time.time,
                 now: Callable[[], datetime] = datetime.now,
                 disk_usage: Callable[[Path], object] = shutil.disk_usage):
        config.validate()
        self.connect = connect
        self.cfg = config
        self.events = events or RecorderEvents()
        self.bluefors = bluefors
        self.clock = clock
        self.wallclock = wallclock
        self.now = now
        self.disk_usage = disk_usage
        self.started_at = now()
        self.run_id = self.started_at.strftime("%Y%m%d-%H%M%S")
        name = "_".join(p for p in ("PLL", self.run_id, sanitize_filename(config.file_text)) if p)
        self.folder = Path(config.data_dir) / name
        self.stem = "_".join(p for p in (self.run_id, f"PLL_Demod{config.demod + 1}",
                                         sanitize_filename(config.file_text)) if p)
        self.stop_event = threading.Event()
        self.driver = None
        self.writer: RollingCsv | None = None
        self.outcome: str | None = None
        self._thread: threading.Thread | None = None
        self._temp_thread: threading.Thread | None = None
        self._roll_request: str | None = None
        self._lock = threading.Lock()
        self._log_fh = None
        # stream state
        self.clockbase = CLOCKBASE_HZ
        self.rate: float | None = None
        self.dt_ticks: int | None = None
        self.sample_path = ""
        self.demod_info: dict = {}
        self.pid_info: dict = {}
        self.pid_indicators: dict = {}
        self.last_ts: int | None = None
        self._t_anchor: int | None = None
        self._time_offset = 0.0
        self._wall0: float | None = None
        self._t_start: float | None = None
        self._last_time_s: float | None = None
        # counters
        self.missing_total = 0
        self.gap_events = 0
        self.loss_flags = 0
        self.reconnects = 0
        self.locked: bool | None = None
        self.unlocked_s = 0.0
        self.unlock_events = 0
        self.disk_free_gb: float | None = None
        self._disk_warned = False
        self.on_fallback = False
        self.last_freq = math.nan
        self.last_r = math.nan
        self.readings = None
        self.readings_at: datetime | None = None

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="zurich-pll-record", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def request_roll(self, reason: str) -> None:
        """Start a new file at the next poll (e.g. after the PID settings were changed)."""
        self._roll_request = reason

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: float | None = None) -> bool:
        if self._thread is not None:
            self._thread.join(timeout)
        return not self.is_alive()

    # ------------------------------------------------------------------ helpers
    def log(self, message: str) -> None:
        log.info("[PLL] %s", message)
        if self._log_fh is not None:
            try:
                self._log_fh.write(f"{self.now():%Y-%m-%d %H:%M:%S}  {message}\n")
                self._log_fh.flush()
            except (OSError, ValueError):
                pass
        self.events.on_log(message)

    @property
    def shift_applies(self) -> bool:
        p = self.pid_info
        return (bool(p) and p.get("output") == OUTPUT_OSC_FREQUENCY
                and p.get("outputchannel") == self.demod_info.get("oscselect")
                and p.get("center") is not None)

    @property
    def is_pll(self) -> bool:
        return bool(self.pid_info) and self.pid_info.get("mode") == 1

    def stats(self) -> dict:
        w = self.writer
        elapsed = self.clock() - self._t_start if self._t_start is not None else 0.0
        rows = w.rows_total if w else 0
        span = self._last_time_s or 0.0
        return {
            "elapsed_s": elapsed, "rows_total": rows,
            "rows_in_file": w.rows_in_file if w else 0, "part": w.part if w else 0,
            "file": str(w.path) if w and w.path else "", "files": len(w.paths) if w else 0,
            "bytes_total": w.bytes_total if w else 0,
            "effective_rate": rows / span if span > 0 else math.nan, "rate": self.rate,
            "missing_total": self.missing_total, "gap_events": self.gap_events,
            "loss_flags": self.loss_flags, "reconnects": self.reconnects,
            "locked": self.locked, "unlocked_s": self.unlocked_s,
            "unlock_events": self.unlock_events, "disk_free_gb": self.disk_free_gb,
            "last_freq": self.last_freq, "last_r": self.last_r, "folder": str(self.folder),
            "on_fallback": self.on_fallback,
        }

    # ------------------------------------------------------------------ thread
    def _run(self) -> None:
        message = ""
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            self._log_fh = (self.folder / f"{self.stem}_log.txt").open("a", encoding="utf-8")
            self.log(f"Recording to {self.folder}")
            self.driver = self.connect()
            self._prepare()
            self.writer = RollingCsv(self.folder, self.stem, max_rows=self.cfg.rollover_rows,
                                     max_span_s=self.cfg.rollover_s, header_fn=self._metadata,
                                     clock=self.clock)
            self.writer.on_open = self._on_file
            if self.bluefors is not None:
                self._temp_thread = threading.Thread(target=self._temperature_loop,
                                                     name="zurich-pll-temps", daemon=True)
                self._temp_thread.start()
            self._subscribe()
            self._t_start = self.clock()
            self.outcome = self._loop()
        except _Stopped:
            self.outcome = "stopped"
        except Exception as exc:
            log.exception("PLL recording failed")
            self.outcome = "error"
            message = str(exc)
            self.log(f"Error: {exc}")
        finally:
            self._finish(message)

    def _finish(self, message: str) -> None:
        self.stop_event.set()
        try:
            if self.driver is not None and self.sample_path:
                self.driver.unsubscribe(self.sample_path)
        except Exception:
            pass
        if self.writer is not None:
            try:
                self.writer.close()
            except OSError as exc:
                self.log(f"Could not close {self.writer.path}: {exc}")
        if self._temp_thread is not None:
            self._temp_thread.join(5)
        s = self.stats()
        self.log(f"Recording {self.outcome}: {s['rows_total']} samples in {s['files']} file(s), "
                 f"{s['missing_total']} missing in {s['gap_events']} gap(s), "
                 f"{s['reconnects']} reconnection(s).")
        self.events.on_stats(s)
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None
        self.events.on_finished(self.outcome or "error", message)

    def _prepare(self) -> None:
        d, dm = self.driver, self.cfg.demod
        self.clockbase = read_clockbase(d)
        info = read_demod(d, dm)
        if info.get("enable") == 0:
            raise RuntimeError(f"Demod {dm + 1} is off in LabOne, so it streams nothing. Turn "
                               f"its data transfer on (Lock-in tab, En) first.")
        if self.cfg.rate is not None and _differs(info.get("rate"), self.cfg.rate, RATE_TOLERANCE):
            got = set_demod_rate(d, dm, self.cfg.rate)
            self.log(f"Demod {dm + 1} rate set to {format_rate(got)}.")
        self._read_settings()
        if not self.rate:
            raise RuntimeError(f"Could not read the rate of Demod {dm + 1}.")
        if self.is_pll and self.pid_indicators.get("pll/locked") is not None:
            self.locked = bool(self.pid_indicators["pll/locked"])
            self.log(f"PLL {'locked' if self.locked else 'NOT locked'} at the start.")
        self.sample_path = d.node(f"demods/{dm}/sample").lower()
        if (self.demod_info.get("trigger") or 0) != 0:
            self.log("Warning: the demodulator is in a triggered mode; samples arrive only when "
                     "triggered and the pauses are counted as missing samples.")
        if self.rate and self.rate > HIGH_RATE:
            self.log(f"Warning: {format_rate(self.rate)} is a lot of CSV; check the disk keeps up.")
        p = self.pid_info
        if p and p.get("input") in DEMOD_INPUTS and p.get("inputchannel") != dm:
            self.log(f"Note: PID {self.cfg.pid + 1} reads Demod {p['inputchannel'] + 1}, "
                     f"but Demod {dm + 1} is recorded.")
        if p and not p.get("enable"):
            self.log(f"Note: PID {self.cfg.pid + 1} is off.")
        per_hour = (self.rate or 0) * 3600 * BYTES_PER_ROW / 1e6
        self.log(f"Demod {dm + 1} at {format_rate(self.rate or 0)} (about {per_hour:.3g} MB/h); "
                 f"a new file every {self.cfg.rollover_s / 3600:g} h or "
                 f"{self.cfg.rollover_rows} rows.")
        if self.bluefors is not None:
            self._read_temperatures()
        else:
            self.log("Bluefors logging is off: the C5/C6 temperature columns will be NaN.")
        self._check_disk(force=True)

    def _read_settings(self) -> None:
        """Re-read the demodulator and PID (at the start and for every new file)."""
        d = self.driver
        self.demod_info = read_demod(d, self.cfg.demod)
        rate = self.demod_info.get("rate")
        if rate:
            self.rate = float(rate)
            self.dt_ticks = max(1, round(self.clockbase / self.rate))
        if self.cfg.pid is not None:
            self.pid_info = read_pid(d, self.cfg.pid)
            self.pid_indicators = read_pid_indicators(d, self.cfg.pid)

    def _subscribe(self) -> None:
        self.driver.subscribe(self.sample_path)
        self.driver.sync()

    def _loop(self) -> str:
        cfg = self.cfg
        next_check = self.clock()
        timeout_ms = int(max(500, cfg.poll_s * 2000))
        while not self.stop_event.is_set():
            try:
                data = self.driver.poll(cfg.poll_s, timeout_ms)
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                self._reconnect(exc)
                continue
            block = None
            for key, value in (data or {}).items():
                if str(key).lower() == self.sample_path:
                    block = value
            if block:
                self._handle_block(block)
            if self._roll_request and self.writer is not None:
                reason, self._roll_request = self._roll_request, None
                self.writer.roll(reason)
                self.log(f"New file: {reason}.")
            now = self.clock()
            if now >= next_check:
                next_check = now + 1.0
                self._periodic()
                if self.outcome == "disk full":
                    return "disk full"
            if cfg.duration_s is not None and self.clock() - self._t_start >= cfg.duration_s:
                self.log(f"Duration of {cfg.duration_s / 3600:g} h reached.")
                return "complete"
        return "stopped"

    # ------------------------------------------------------------------ data
    def _handle_block(self, block: dict) -> None:
        ts = np.asarray(block.get("timestamp", []), dtype=np.int64)
        n = ts.size
        if n == 0:
            return
        flags = block.get("time") or {}
        if isinstance(flags, dict) and (flags.get("dataloss") or flags.get("blockloss")):
            self.loss_flags += 1
            self.log("LabOne reports lost data in this block (dataloss/blockloss); the "
                     "connection to the PC is not keeping up.")
        cb = self.clockbase
        if self._t_anchor is None:
            self._t_anchor = int(ts[0])
            self._wall0 = self.wallclock() - (int(ts[-1]) - int(ts[0])) / cb
            prev = None
        else:
            prev = self.last_ts
            if prev is not None and int(ts[0]) <= prev:
                # The instrument clock restarted (device rebooted): carry on from PC time.
                self._time_offset = self.wallclock() - self._wall0
                self._t_anchor = int(ts[0])
                prev = None
                self.log("The instrument timestamps restarted; Time_s continues from the PC "
                         "clock.")
                if self.writer:
                    self.writer.roll("instrument clock restarted")
        diffs = np.diff(ts, prepend=ts[0] if prev is None else prev)
        rate_changed = bool(isinstance(flags, dict) and flags.get("ratechange"))
        if n > 2:
            med = float(np.median(diffs[1:]))
            if med > 0 and abs(med - self.dt_ticks) > 0.01 * self.dt_ticks:
                rate_changed = True
        if rate_changed:
            self._on_rate_change(diffs)
            diffs[0] = self.dt_ticks
        dt = self.dt_ticks
        missing = np.where(diffs > 1.5 * dt, np.rint(diffs / dt) - 1, 0).astype(np.int64)
        lost = int(missing.sum())
        if lost:
            self.missing_total += lost
            events = int(np.count_nonzero(missing))
            self.gap_events += events
            where = (int(ts[int(np.argmax(missing))]) - self._t_anchor) / cb + self._time_offset
            self.log(f"{lost} sample(s) missing in {events} gap(s) (near Time_s = {where:.3f}).")
        time_s = self._time_offset + (ts - self._t_anchor) / cb
        x = np.asarray(block.get("x", np.full(n, np.nan)), dtype=float)
        y = np.asarray(block.get("y", np.full(n, np.nan)), dtype=float)
        freq = np.asarray(block.get("frequency", np.full(n, np.nan)), dtype=float)
        r = np.hypot(x, y)
        zeros = np.zeros(n, dtype=np.int64)
        cols = {
            "Time_s": time_s, "Frequency_Hz": freq, "Amplitude_R_Vrms": r,
            "Theta_deg": np.degrees(np.arctan2(y, x)), "X_Vrms": x, "Y_Vrms": y,
            "AuxIn1_V": np.asarray(block.get("auxin0", np.full(n, np.nan)), dtype=float),
            "AuxIn2_V": np.asarray(block.get("auxin1", np.full(n, np.nan)), dtype=float),
            "DIO": np.asarray(block.get("dio", zeros), dtype=np.int64),
            "Trigger": np.asarray(block.get("trigger", zeros), dtype=np.int64),
            "Osc_Phase_rad": np.asarray(block.get("phase", np.full(n, np.nan)), dtype=float),
            "Timestamp_ticks": ts, "Unix_time_s": self._wall0 + time_s,
            "Missing_before": missing,
            "PLL_locked": [("1" if self.locked else "0") if self.is_pll and self.locked is not None
                           else ""] * n,
        }
        with self._lock:
            temps = {rd.channel: rd.temperature_k for rd in self.readings or []}
        for ch in ROW_TEMPERATURE_CHANNELS:
            cols[f"C{ch}_Temperature_K"] = [temperature_value(temps.get(ch))] * n
        fmts = {}
        if self.shift_applies:
            cols["Shift_Hz"] = freq - float(self.pid_info["center"])
        else:
            cols["Shift_Hz"], fmts["Shift_Hz"] = [""] * n, "%s"
        self._write(cols, fmts)
        self.last_ts = int(ts[-1])
        self._last_time_s = float(time_s[-1])
        self.last_freq, self.last_r = float(freq[-1]), float(r[-1])
        step = max(1, math.ceil(n / max(1, self.cfg.plot_points_per_poll)))
        self.events.on_data(time_s[::step].copy(), freq[::step].copy(), r[::step].copy())

    def _write(self, cols: dict, fmts: dict) -> None:
        try:
            self.writer.write(cols, fmts)
        except WriteError as exc:
            self._switch_to_fallback(exc)
            self.writer.write({k: v[exc.done:] for k, v in cols.items()}, fmts)

    def _switch_to_fallback(self, exc: WriteError) -> None:
        """The data disk failed: carry on in the fallback folder (once)."""
        fallback = self.cfg.fallback_dir
        if fallback is None or self.on_fallback:
            raise RuntimeError(f"Cannot write to {self.folder}: {exc.cause}") from exc
        old = self.folder
        new = Path(fallback) / old.name
        self.on_fallback = True
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except (OSError, ValueError):
                pass
            self._log_fh = None
        new.mkdir(parents=True, exist_ok=True)
        self.folder = new
        self._log_fh = (new / f"{self.stem}_log.txt").open("a", encoding="utf-8")
        self.writer.set_folder(new, f"could not write to {old}: continued in the fallback folder")
        self._disk_checked = -1e9
        self.log(f"Could not write to {old} ({exc.cause}). The data disk was unplugged, is "
                 f"full or failing: continuing in {new}. Files written before are still on "
                 f"the other disk.")
        self.events.on_folder(new)

    def _on_rate_change(self, diffs: np.ndarray) -> None:
        old = self.rate
        try:
            self.rate = float(self.driver.get_double(self.driver.node(
                f"demods/{self.cfg.demod}/rate")))
            self.dt_ticks = max(1, round(self.clockbase / self.rate))
        except Exception:
            med = float(np.median(diffs[1:])) if diffs.size > 2 else float(self.dt_ticks)
            self.dt_ticks = max(1, round(med))
            self.rate = self.clockbase / self.dt_ticks
        self.log(f"Demod rate changed in LabOne: {format_rate(old or 0)} -> "
                 f"{format_rate(self.rate)}; starting a new file.")
        if self.writer:
            self.writer.roll("demodulator rate changed")

    def _metadata(self, part: int, reason: str, previous: str) -> list[tuple[str, object]]:
        if part > 1:
            try:
                self._read_settings()
            except Exception as exc:
                self.log(f"Could not re-read the settings for the new file: {exc}")
        d, dm, p, ind = self.demod_info, self.cfg.demod, self.pid_info, self.pid_indicators
        order = d.get("order") or 0
        tc = d.get("timeconstant")
        meta: list[tuple[str, object]] = [
            ("Date/time", self.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("Module", "PID/PLL recording (demodulator stream)"),
            ("Run ID", self.run_id),
            ("Run started", self.started_at.strftime("%Y-%m-%d %H:%M:%S")),
            ("Part", part), ("File started because", reason), ("Previous file", previous),
            ("Device", getattr(self.driver, "device", "")),
            ("LabOne host", self.cfg.host), ("LabOne port", self.cfg.port),
            ("Data demodulator", dm + 1),
            ("Demod rate Sa/s", self.rate),
            ("Requested rate Sa/s", self.cfg.rate if self.cfg.rate is not None else "unchanged"),
            ("Clock base Hz", self.clockbase), ("Sample interval ticks", self.dt_ticks),
            ("Demod oscillator", "" if d.get("oscselect") is None else d["oscselect"] + 1),
            ("Demod input (adcselect)", d.get("adcselect")),
            ("Demod time constant s", tc), ("Demod filter order", order or ""),
            ("Demod filter BW 3dB Hz", tc_to_bw(tc, order) if tc and order else ""),
            ("Demod harmonic", d.get("harmonic")), ("Demod sinc", d.get("sinc")),
            ("Demod trigger mode", d.get("trigger")),
            ("Oscillator frequency at file start Hz", d.get("osc_freq")),
        ]
        if p:
            meta.append(("PID", self.cfg.pid + 1))
            for f in PID_FIELDS:
                meta.append((f"PID {f.label}", f.text(p.get(f.node))))
            if p.get("demod/timeconstant") and p.get("demod/order"):
                meta.append(("PID Filter BW 3dB Hz",
                             tc_to_bw(p["demod/timeconstant"], p["demod/order"])))
            meta += [("PID locked at file start", ind.get("pll/locked")),
                     ("PID error at file start", ind.get("error")),
                     ("PID shift at file start", ind.get("shift")),
                     ("PID value at file start", ind.get("value"))]
        meta += [
            ("Shift_Hz reference (PID center) Hz",
             p.get("center") if self.shift_applies else "n/a"),
            ("New file every s", self.cfg.rollover_s), ("New file every rows", self.cfg.rollover_rows),
            ("Run duration limit s", self.cfg.duration_s or "until Stop"),
            ("Samples before this file", self.writer.rows_total if self.writer else 0),
            ("Missing samples before this file", self.missing_total),
            ("Reconnections before this file", self.reconnects),
        ]
        if self.cfg.operator:
            meta.append(("Data taken by", self.cfg.operator))
        meta += bluefors_metadata(self.readings, self.bluefors is not None,
                                  getattr(self.bluefors, "base_url", ""), self.readings_at)
        meta += [("Columns", COLUMN_NOTE), ("App version", __version__)]
        return meta

    def _on_file(self, path: Path) -> None:
        self.log(f"Writing {path.name}")
        self.events.on_file(path)

    # ------------------------------------------------------------------ housekeeping
    def _periodic(self) -> None:
        d = self.driver
        now = self.clock()
        since = now - getattr(self, "_last_periodic", now)
        self._last_periodic = now
        if self.is_pll and self.cfg.pid is not None:
            try:
                locked = bool(d.get_int(d.node(f"pids/{self.cfg.pid}/pll/locked")))
            except Exception:
                locked = None
            if locked is not None:
                if self.locked is not None and locked != self.locked:
                    self.log("PLL locked." if locked else "PLL lost lock!")
                    if not locked:
                        self.unlock_events += 1
                if self.locked is False:
                    self.unlocked_s += since
                self.locked = locked
        self._check_disk()
        self.events.on_stats(self.stats())

    def _check_disk(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - getattr(self, "_disk_checked", -1e9) < 30:
            return
        self._disk_checked = now
        try:
            free = self.disk_usage(self.folder).free / 1e9
        except OSError:
            return
        self.disk_free_gb = free
        if free < self.cfg.min_free_gb:
            self.log(f"Only {free:.2f} GB free on the data disk (limit "
                     f"{self.cfg.min_free_gb:g} GB): stopping.")
            if force:
                raise RuntimeError(f"Only {free:.2f} GB free on the data disk.")
            self.outcome = "disk full"
        elif free < 2 * self.cfg.min_free_gb and not self._disk_warned:
            self._disk_warned = True
            self.log(f"Warning: only {free:.2f} GB free on the data disk.")
        hours_left = free * 1e9 / max(1.0, (self.rate or 0) * BYTES_PER_ROW) / 3600
        if force:
            self.log(f"{free:.1f} GB free: room for about {hours_left / 24:.3g} days of data.")

    def _reconnect(self, exc: Exception) -> None:
        self.reconnects += 1
        self.log(f"Connection problem: {exc}. Reconnecting...")
        try:
            self.driver.disconnect()
        except Exception:
            pass
        delays = itertools.chain(self.cfg.reconnect_delays_s,
                                 itertools.repeat(self.cfg.reconnect_delays_s[-1]
                                                  if self.cfg.reconnect_delays_s else 1.0))
        for attempt, delay in enumerate(delays, start=1):
            if self.stop_event.wait(delay):
                raise _Stopped
            try:
                self.driver = self.connect()
                self._read_settings()
                self._subscribe()
            except Exception as again:
                if attempt <= 5 or attempt % 10 == 0:
                    self.log(f"Reconnect attempt {attempt} failed: {again}")
                continue
            self.log(f"Reconnected (attempt {attempt}); continuing in a new file.")
            if self.writer:
                self.writer.roll("reconnected after a lost connection")
            return

    # ------------------------------------------------------------------ temperatures
    @property
    def temperature_path(self) -> Path:
        return self.folder / f"{self.stem}_temperatures.csv"

    def _read_temperatures(self) -> None:
        try:
            readings = self.bluefors.read_all()
        except Exception as exc:
            self.log(f"Bluefors read failed: {exc}")
            readings = nan_readings(getattr(self.bluefors, "channels", BLUEFORS_CHANNELS))
        with self._lock:
            self.readings, self.readings_at = readings, self.now()
        path = self.temperature_path
        new = not path.exists()
        wall = self.wallclock()
        elapsed = wall - self._wall0 + self._time_offset if self._wall0 is not None else math.nan
        try:
            with path.open("a", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["Measured_At", "Unix_time_s", "Time_s",
                                *(f"C{r.channel}_Temperature_K" for r in readings)])
                w.writerow([self.readings_at.strftime("%Y-%m-%d %H:%M:%S"), f"{wall:.3f}",
                            f"{elapsed:.3f}",
                            *(temperature_value(r.temperature_k) for r in readings)])
        except OSError as exc:
            self.log(f"Could not write {path.name}: {exc}")

    def _temperature_loop(self) -> None:
        while not self.stop_event.wait(max(1.0, self.cfg.temperature_interval_s)):
            self._read_temperatures()


@dataclass
class RecordingPlan:
    """What the GUI shows before a run: the size of the data."""

    rate: float
    rows_per_file: int
    seconds_per_file: float
    mb_per_hour: float = field(init=False)
    gb_per_day: float = field(init=False)

    def __post_init__(self) -> None:
        self.mb_per_hour = self.rate * 3600 * BYTES_PER_ROW / 1e6
        self.gb_per_day = self.mb_per_hour * 24 / 1e3

    @property
    def file_seconds(self) -> float:
        """How long one file actually covers (whichever limit comes first)."""
        return min(self.seconds_per_file, self.rows_per_file / self.rate if self.rate else math.inf)
