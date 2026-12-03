"""Trace data handling: SCPI ASCII parsing, derived quantities and CSV files.

One CSV file is written per sweep. It holds every selected S-parameter, all
sharing the channel's frequency axis::

    Measurement Timestamp: 01-Dec-2026 10:43:12
    Sweep Index: 1
    Sweep Start Hz: 60000000
    Sweep Stop Hz: 67000000
    Split Sweep: false
    S-Parameters: S21,S11

    Bluefors Channel Data:

    C1 Temperature_K: 0.0123
    C1 Resistance_Ohm: ...
    C1 Reactance_Ohm: ...

    ...
    Frequency_Hz,S21_Real,S21_Imag,S21_Magnitude_dB,S21_Phase_deg,S11_Real,...
    6.000000000000e+07,...

:func:`read_trace_csv` also reads the older single-trace layout
(``Frequency_Hz,Real,Imag,Magnitude_dB,Phase_deg``) written by the MATLAB app;
such files are reported as containing ``S21``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

#: Per-parameter quantities written to the CSV, in column order.
QUANTITIES = ("Real", "Imag", "Magnitude_dB", "Phase_deg")
#: Column header of the legacy (MATLAB) single-trace layout.
LEGACY_COLUMNS = ("Frequency_Hz", *QUANTITIES)
#: Parameter assumed for legacy files (the MATLAB app always measured S21).
LEGACY_PARAM = "S21"

MAX_PORTS = 4
S_PARAM_RE = re.compile(r"^S([1-9])([1-9])$")
#: All selectable parameters, row-major: S11, S12, ..., S44.
ALL_S_PARAMS = tuple(f"S{i}{j}" for i in range(1, MAX_PORTS + 1) for j in range(1, MAX_PORTS + 1))


def normalize_s_param(name: str) -> str:
    """Return the canonical ``Sij`` spelling; raises ``ValueError`` if invalid."""
    p = name.strip().upper()
    if p not in ALL_S_PARAMS:
        raise ValueError(f"Invalid S-parameter {name!r} (expected S11 ... S{MAX_PORTS}{MAX_PORTS})")
    return p


def s_param_ports(name: str) -> tuple[int, int]:
    """``"S21"`` -> ``(2, 1)`` (receive port, drive port)."""
    m = S_PARAM_RE.match(normalize_s_param(name))
    assert m
    return int(m.group(1)), int(m.group(2))


# --------------------------------------------------------------------------- parsing
def parse_ascii_values(text: str) -> np.ndarray:
    """Parse a comma/whitespace separated SCPI ASCII response into floats."""
    text = text.strip()
    if not text:
        return np.empty(0, dtype=float)
    return np.array(text.replace(",", " ").split(), dtype=float)


def _mag_db(s: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return 20.0 * np.log10(np.abs(s))


@dataclass
class TraceData:
    """One complex S-parameter trace."""

    freq_hz: np.ndarray
    s: np.ndarray  # complex

    @classmethod
    def from_interleaved(cls, freq_hz: Sequence[float], re_im: Sequence[float]) -> "TraceData":
        """Build from a stimulus axis and Re/Im interleaved data (``CALC:DATA? SDAT``)."""
        f = np.asarray(freq_hz, dtype=float)
        y = np.asarray(re_im, dtype=float)
        s = y[0::2][: len(y) // 2] + 1j * y[1::2]
        n = min(len(f), len(s))  # match lengths, just in case
        return cls(freq_hz=f[:n], s=s[:n])

    def __len__(self) -> int:
        return len(self.freq_hz)

    @property
    def real(self) -> np.ndarray:
        return self.s.real

    @property
    def imag(self) -> np.ndarray:
        return self.s.imag

    @property
    def mag_db(self) -> np.ndarray:
        return _mag_db(self.s)

    @property
    def phase_deg(self) -> np.ndarray:
        return np.degrees(np.angle(self.s))


@dataclass
class SweepData:
    """Several S-parameters measured in one sweep on a common frequency axis."""

    freq_hz: np.ndarray
    s: dict[str, np.ndarray]  # "S21" -> complex array, in display order

    @classmethod
    def from_traces(cls, traces: dict[str, TraceData]) -> "SweepData":
        if not traces:
            raise ValueError("No traces")
        freq = next(iter(traces.values())).freq_hz
        n = min(len(t) for t in traces.values())
        return cls(freq_hz=freq[:n], s={p: t.s[:n] for p, t in traces.items()})

    @property
    def params(self) -> list[str]:
        return list(self.s)

    def __len__(self) -> int:
        return len(self.freq_hz)

    def trace(self, param: str) -> TraceData:
        return TraceData(self.freq_hz, self.s[param])


# --------------------------------------------------------------------------- metadata
@dataclass
class ChannelReading:
    """Bluefors temperature-controller values for one channel."""

    channel: int
    device: str
    temperature_k: float = math.nan
    resistance_ohm: float = math.nan
    reactance_ohm: float = math.nan


@dataclass
class SweepMetadata:
    timestamp: datetime
    sweep_index: int
    start_hz: float
    stop_hz: float
    split_sweep: bool = False
    overall_start_hz: float = math.nan
    overall_stop_hz: float = math.nan
    window_hz: float = math.nan
    readings: list[ChannelReading] = field(default_factory=list)
    #: Identifies the run (Start -> Stop) this sweep belongs to; see :class:`RunLog`.
    run_id: str = ""
    #: Source power sent for this sweep; ``None`` = instrument setting left unchanged.
    power_dbm: float | None = None
    #: Power-sweep run: ``(level number, number of levels)``, 1-based; ``None`` otherwise.
    power_step: tuple[int, int] | None = None


# --------------------------------------------------------------------------- formatting
def _special(x: float) -> str | None:
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    return None


def fmt_g(x: float, digits: int = 12) -> str:
    """MATLAB-compatible ``%.<digits>g`` (NaN/Inf spelled like MATLAB)."""
    return _special(float(x)) or f"{x:.{digits}g}"


def fmt_e(x: float, digits: int = 12) -> str:
    return _special(float(x)) or f"{x:.{digits}e}"


def fmt_f(x: float, digits: int = 6) -> str:
    return _special(float(x)) or f"{x:.{digits}f}"


def matlab_timestamp(ts: datetime) -> str:
    """Default MATLAB datetime display format, e.g. ``01-Dec-2026 10:43:12``."""
    return ts.strftime("%d-%b-%Y %H:%M:%S")


def file_stamp(ts: datetime) -> str:
    """``yyyymmdd_HHMMSS_FFF``, used in file names and as the run ID."""
    return ts.strftime("%Y%m%d_%H%M%S_") + f"{ts.microsecond // 1000:03d}"


def format_dbm(dbm: float) -> str:
    """Power for file names and messages: ``-30``, ``-12.5``, ``5``."""
    return f"{round(float(dbm), 6):g}"


def make_filename(ts: datetime, sweep_index: int, start_hz: float, stop_hz: float,
                  power_dbm: float | None = None) -> str:
    """``ZNB_trace_<yyyymmdd_HHMMSS_FFF>_sweep<NNNN>_<start>Hz_to_<stop>Hz[_<power>dBm].csv``.

    The power suffix is only added for power sweeps; plain runs keep the MATLAB pattern.
    """
    stamp = file_stamp(ts)
    power = "" if power_dbm is None else f"_{format_dbm(power_dbm)}dBm"
    return (f"ZNB_trace_{stamp}_sweep{sweep_index:04d}_{start_hz:.0f}Hz_to_{stop_hz:.0f}Hz"
            f"{power}.csv")


def make_run_filename(run_id: str) -> str:
    """``ZNB_run_<run id>_metadata.txt``."""
    return f"ZNB_run_{run_id}_metadata.txt"


def data_columns(params: Iterable[str]) -> list[str]:
    cols = ["Frequency_Hz"]
    for p in params:
        cols += [f"{p}_{q}" for q in QUANTITIES]
    return cols


# --------------------------------------------------------------------------- CSV I/O
def header_lines(meta: SweepMetadata, params: Sequence[str]) -> list[str]:
    lines = [f"Measurement Timestamp: {matlab_timestamp(meta.timestamp)}"]
    if meta.run_id:
        lines.append(f"Run ID: {meta.run_id}")
    lines += [
        f"Sweep Index: {meta.sweep_index}",
        f"Sweep Start Hz: {fmt_g(meta.start_hz)}",
        f"Sweep Stop Hz: {fmt_g(meta.stop_hz)}",
    ]
    if meta.split_sweep:
        lines += [
            "Split Sweep: true",
            f"Overall Start Hz: {fmt_g(meta.overall_start_hz)}",
            f"Overall Stop Hz: {fmt_g(meta.overall_stop_hz)}",
            f"Window Hz: {fmt_g(meta.window_hz)}",
        ]
    else:
        lines.append("Split Sweep: false")
    if meta.power_dbm is not None:
        lines.append(f"Source Power dBm: {fmt_g(meta.power_dbm)}")
    if meta.power_step is not None:
        lines += ["Power Sweep: true",
                  f"Power Step: {meta.power_step[0]} of {meta.power_step[1]}"]
    lines.append(f"S-Parameters: {','.join(params)}")
    lines += ["", "Bluefors Channel Data:", ""]
    for r in meta.readings:
        lines += [
            f"C{r.channel} Temperature_K: {fmt_g(r.temperature_k)}",
            f"C{r.channel} Resistance_Ohm: {fmt_g(r.resistance_ohm)}",
            f"C{r.channel} Reactance_Ohm: {fmt_g(r.reactance_ohm)}",
            "",
        ]
    lines.append(",".join(data_columns(params)))
    return lines


def write_trace_csv(path: Path | str, data: SweepData | TraceData, meta: SweepMetadata) -> Path:
    """Write one sweep (all its S-parameters) with the metadata header; returns the path.

    A bare :class:`TraceData` is written as ``S21``.
    """
    if isinstance(data, TraceData):
        data = SweepData(data.freq_hz, {LEGACY_PARAM: data.s})
    path = Path(path)
    cols = [data.freq_hz]
    row_fmt = ["%.12e"]
    for s in data.s.values():
        cols += [s.real, s.imag, _mag_db(s), np.degrees(np.angle(s))]
        row_fmt += ["%.12e", "%.12e", "%.6f", "%.6f"]
    table = np.column_stack(cols) if len(data) else np.empty((0, len(cols)))
    finite = np.isfinite(table).all(axis=1)
    fmt = ",".join(row_fmt)
    slow = [fmt_e if f.endswith("e") else fmt_f for f in row_fmt]

    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(header_lines(meta, data.params)))
        fh.write("\n")
        for row, ok in zip(table.tolist(), finite.tolist()):
            if ok:
                fh.write(fmt % tuple(row))
            else:  # NaN/Inf spelled like MATLAB
                fh.write(",".join(f(v) for f, v in zip(slow, row)))
            fh.write("\n")
    return path


@dataclass
class LoadedSweep:
    header: dict[str, str]
    data: SweepData

    @property
    def params(self) -> list[str]:
        return self.data.params

    @property
    def freq_hz(self) -> np.ndarray:
        return self.data.freq_hz

    def trace(self, param: str) -> TraceData:
        return self.data.trace(param)


def read_trace_csv(path: Path | str) -> LoadedSweep:
    """Read a CSV written by :func:`write_trace_csv` or by the MATLAB app."""
    path = Path(path)
    header: dict[str, str] = {}
    columns: list[str] | None = None
    skip = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            skip += 1
            stripped = line.strip()
            if stripped.startswith("Frequency_Hz,"):
                columns = stripped.split(",")
                break
            if ":" in stripped:
                key, _, value = stripped.partition(":")
                header[key.strip()] = value.strip()
    if columns is None:
        raise ValueError(f"{path}: no data header line found")

    table = np.loadtxt(path, delimiter=",", skiprows=skip, ndmin=2)
    if table.size == 0:
        table = np.empty((0, len(columns)))
    if table.shape[1] != len(columns):
        raise ValueError(f"{path}: {table.shape[1]} data columns but {len(columns)} headers")
    col = {name: table[:, i] for i, name in enumerate(columns)}

    if tuple(columns) == LEGACY_COLUMNS:
        s = {LEGACY_PARAM: col["Real"] + 1j * col["Imag"]}
    else:
        params = [c[: -len("_Real")] for c in columns if c.endswith("_Real")]
        s = {p: col[f"{p}_Real"] + 1j * col[f"{p}_Imag"] for p in params}
    return LoadedSweep(header, SweepData(col["Frequency_Hz"], s))


# --------------------------------------------------------------------------- run metadata
class RunLog:
    """One metadata file per run (Start -> Stop), shared by all of its sweeps.

    Layout (``Key: value`` lines like the sweep CSV headers)::

        VNA-RA Run Metadata
        Run ID: 20261201_160102_517
        ...run settings and instrument...

        Sweeps:
        Sweep_Index,Timestamp,Elapsed_s,Start_Hz,Stop_Hz,File,Size_Bytes,C1_Temperature_K,...
        1,01-Dec-2026 16:01:58,55.912,60000000,70000000,ZNB_trace_..._sweep0001_....csv,812345,...

        Run Ended: 01-Dec-2026 18:30:00
        End Reason: Stopped by user
        ...

    The file is only ever appended to: the header when the run starts, one row
    per saved sweep, and the summary when it ends. A crash therefore still
    leaves everything up to the last saved sweep (just without the summary).
    """

    SWEEP_COLUMNS = ("Sweep_Index", "Timestamp", "Elapsed_s", "Start_Hz", "Stop_Hz", "File",
                     "Size_Bytes", "Power_dBm")

    def __init__(self, path: Path | str, channels: Sequence[int]):
        self.path = Path(path)
        self.channels = list(channels)

    def _append(self, lines: Iterable[str]) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write("".join(f"{line}\n" for line in lines))

    def start(self, info: Sequence[tuple[str, object]]) -> None:
        cols = [*self.SWEEP_COLUMNS, *(f"C{c}_Temperature_K" for c in self.channels)]
        self._append(["VNA-RA Run Metadata", *(f"{k}: {_meta_value(v)}" for k, v in info),
                      "", "Sweeps:", ",".join(cols)])

    def add_sweep(self, meta: SweepMetadata, file: Path, size_bytes: int, elapsed_s: float) -> None:
        temps = {r.channel: r.temperature_k for r in meta.readings}
        row = [str(meta.sweep_index), matlab_timestamp(meta.timestamp), f"{elapsed_s:.3f}",
               fmt_g(meta.start_hz), fmt_g(meta.stop_hz), Path(file).name, str(size_bytes),
               "" if meta.power_dbm is None else fmt_g(meta.power_dbm),
               *(fmt_g(temps.get(c, math.nan)) for c in self.channels)]
        self._append([",".join(row)])

    def finish(self, info: Sequence[tuple[str, object]]) -> None:
        self._append(["", *(f"{k}: {_meta_value(v)}" for k, v in info)])


def _meta_value(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return fmt_g(v)
    if isinstance(v, datetime):
        return matlab_timestamp(v)
    return str(v)


def read_run_log(path: Path | str) -> tuple[dict[str, str], list[dict[str, str]]]:
    """``(key/value info from header and summary, sweep rows)`` of a :class:`RunLog` file."""
    info: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    cols: list[str] | None = None
    in_table = False
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line == "Sweeps:":
            in_table = True
            continue
        if in_table:
            if not line.strip():
                in_table = False
            elif cols is None:
                cols = line.split(",")
            else:
                rows.append(dict(zip(cols, line.split(","))))
            continue
        if ":" in line:
            key, _, value = line.partition(":")
            info[key.strip()] = value.strip()
    return info, rows
