"""SCPI driver for the Rohde & Schwarz ZNB vector network analyzer.

The driver talks to a *transport* (anything with ``write``/``query``/``timeout_s``/
``close``), so the same code runs against real hardware through PyVISA or against
:class:`vna_ra.simulator.SimulatedZNB`.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from enum import Enum
from typing import Iterator, Protocol

from . import config
from .data import SweepData, TraceData, normalize_s_param, parse_ascii_values, s_param_ports

log = logging.getLogger(__name__)


class TransportTimeout(TimeoutError):
    """Raised by a transport when a read does not complete within its timeout."""


class Transport(Protocol):
    timeout_s: float

    def write(self, command: str) -> None: ...

    def query(self, command: str) -> str: ...

    def close(self) -> None: ...


# --------------------------------------------------------------------------- PyVISA
def open_resource_manager(backend: str | None = None):
    """Open a PyVISA resource manager.

    Uses the system VISA library (NI-VISA / R&S VISA / Keysight) when available
    and falls back to the pure-Python ``@py`` backend otherwise.
    """
    import pyvisa

    if backend:
        return pyvisa.ResourceManager(backend)
    try:
        return pyvisa.ResourceManager()
    except (OSError, ValueError) as exc:
        log.warning("System VISA library not found (%s); using pyvisa-py backend", exc)
        return pyvisa.ResourceManager("@py")


def list_resources(backend: str | None = None) -> list[str]:
    rm = open_resource_manager(backend)
    try:
        return list(rm.list_resources())
    finally:
        rm.close()


class PyVisaTransport:
    """Transport backed by a PyVISA message-based resource."""

    def __init__(self, resource_name: str, timeout_s: float = config.DEFAULT_IO_TIMEOUT_S,
                 backend: str | None = None):
        import pyvisa

        self._visa_error = pyvisa.errors.VisaIOError
        self._timeout_code = pyvisa.constants.StatusCode.error_timeout
        self._rm = open_resource_manager(backend)
        try:
            self._res = self._rm.open_resource(resource_name)
        except Exception:
            self._rm.close()
            raise
        self._res.read_termination = "\n"
        self._res.write_termination = "\n"
        self._res.chunk_size = 1024 * 1024  # large ASCII traces
        self.timeout_s = timeout_s
        self.resource_name = resource_name

    @property
    def timeout_s(self) -> float:
        return self._res.timeout / 1000.0

    @timeout_s.setter
    def timeout_s(self, value: float) -> None:
        self._res.timeout = int(value * 1000)

    def write(self, command: str) -> None:
        log.debug("-> %s", command)
        self._res.write(command)

    def query(self, command: str) -> str:
        log.debug("-> %s", command)
        try:
            resp = self._res.query(command)
        except self._visa_error as exc:
            if exc.error_code == self._timeout_code:
                raise TransportTimeout(f"Timeout waiting for reply to {command!r}") from exc
            raise
        log.debug("<- %s", resp[:120])
        return resp

    def close(self) -> None:
        try:
            self._res.close()
        finally:
            self._rm.close()


# --------------------------------------------------------------------------- driver
class CompletionMode(str, Enum):
    """How the driver detects that a single sweep has finished."""

    #: Send ``INIT;*OPC`` then poll ``*ESR?`` for the OPC bit (non-blocking, recommended).
    ESR = "esr"
    #: Poll ``*OPC?`` with a short timeout, as the original MATLAB app did.
    OPC_QUERY = "opc_query"


class ZNB:
    """High-level driver for the subset of ZNB functionality the logger needs."""

    def __init__(self, transport: Transport, channel: int = config.DEFAULT_CHANNEL,
                 completion_mode: CompletionMode | str = CompletionMode.ESR,
                 probe_timeout_s: float = config.PROBE_TIMEOUT_S,
                 data_timeout_s: float = config.DATA_TIMEOUT_S):
        self.transport = transport
        self.channel = channel
        self.completion_mode = CompletionMode(completion_mode)
        self.probe_timeout_s = probe_timeout_s
        self.data_timeout_s = data_timeout_s
        #: Number of test ports, once :meth:`port_count` has succeeded.
        self.ports: int | None = None

    # -- helpers -------------------------------------------------------------
    @contextmanager
    def _timeout(self, seconds: float) -> Iterator[None]:
        old = self.transport.timeout_s
        self.transport.timeout_s = seconds
        try:
            yield
        finally:
            self.transport.timeout_s = old

    def write(self, command: str) -> None:
        self.transport.write(command)

    def query(self, command: str) -> str:
        return self.transport.query(command).strip()

    # -- API -----------------------------------------------------------------
    def identify(self) -> str:
        return self.query("*IDN?")

    def port_count(self) -> int | None:
        """Number of test ports (``INST:PORT:COUN?``), or ``None`` if it can't be read."""
        try:
            with self._timeout(min(2.0, self.transport.timeout_s)):
                self.ports = int(float(self.query("INST:PORT:COUN?")))
        except Exception as exc:
            log.warning("Could not read the port count: %s", exc)
            self.ports = None
        return self.ports

    def trace_catalog(self) -> dict[str, str]:
        """Traces of the channel: ``{trace name: measured parameter}``."""
        raw = self.query(f"CALC{self.channel}:PAR:CAT?").strip().strip("'\"")
        items = [x.strip() for x in raw.split(",") if x.strip()]
        return {items[i]: items[i + 1].upper() for i in range(0, len(items) - 1, 2)}

    def trace_name(self, param: str) -> str:
        return f"VNARA_Ch{self.channel}_{param}"

    def prepare_traces(self, params: list[str]) -> dict[str, str]:
        """Make sure the channel measures every parameter in ``params``.

        Existing traces that already measure a parameter are reused; otherwise a
        trace named ``VNARA_Ch<ch>_<Sij>`` is created (``CALC:PAR:SDEF``). Returns
        ``{param: trace name}`` in the order given.
        """
        params = [normalize_s_param(p) for p in params]
        for p in params:
            if self.ports is not None and max(s_param_ports(p)) > self.ports:
                raise ValueError(f"{p} needs {max(s_param_ports(p))} ports; "
                                 f"the analyzer has {self.ports}")
        catalog = self.trace_catalog()
        by_param: dict[str, str] = {}
        for name, measured in catalog.items():
            by_param.setdefault(measured, name)
        existing = {name.upper() for name in catalog}

        traces: dict[str, str] = {}
        for p in params:
            name = by_param.get(p)
            if name is None:
                name = self.trace_name(p)
                if name.upper() in existing:  # our trace, now measuring something else
                    self.write(f"CALC{self.channel}:PAR:MEAS '{name}','{p}'")
                else:
                    self.write(f"CALC{self.channel}:PAR:SDEF '{name}','{p}'")
                log.info("Measuring %s on trace %s", p, name)
            traces[p] = name
        return traces

    def configure_sweep(self, start_hz: float, stop_hz: float, points: int,
                        rbw_hz: float | None = None) -> None:
        ch = self.channel
        # %.12g keeps full precision (MATLAB's %g truncated to 6 significant digits).
        self.write(f"SENS{ch}:FREQ:STAR {start_hz:.12g}")
        self.write(f"SENS{ch}:FREQ:STOP {stop_hz:.12g}")
        self.write(f"SENS{ch}:SWE:POIN {int(points)}")
        if rbw_hz is not None and rbw_hz == rbw_hz and rbw_hz > 0:  # skip None/NaN/<=0
            self.write(f"SENS{ch}:BAND {rbw_hz:.12g}")
        # A single-sweep trigger runs SWE:COUN sweeps before *OPC completes. If the
        # front panel left this at e.g. 10, every "sweep" took 10x as long.
        self.write(f"SENS{ch}:SWE:COUN 1")

    def sweep_time_s(self) -> float | None:
        """The analyzer's estimate of one sweep's duration (s), or ``None`` if unavailable."""
        try:
            return float(self.query(f"SENS{self.channel}:SWE:TIME?"))
        except Exception as exc:
            log.debug("Could not read the sweep time: %s", exc)
            return None

    def set_power(self, dbm: float) -> None:
        self.write(f"SOUR{self.channel}:POW {dbm:.12g}")

    def power_dbm(self) -> float | None:
        """The channel's current source power (dBm), or ``None`` if it can't be read."""
        try:
            return float(self.query(f"SOUR{self.channel}:POW?"))
        except Exception as exc:
            log.debug("Could not read the source power: %s", exc)
            return None

    def start_single_sweep(self) -> None:
        ch = self.channel
        if self.completion_mode is CompletionMode.ESR:
            self.write("*CLS")
            self.write(f"INIT{ch}:CONT OFF")
            self.write(f"INIT{ch}:IMM;*OPC")
        else:
            self.write(f"INIT{ch}:CONT OFF")
            self.write(f"INIT{ch}:IMM")

    def sweep_complete(self) -> bool:
        """Non-blocking (or briefly blocking) check whether the triggered sweep is done."""
        if self.completion_mode is CompletionMode.ESR:
            return bool(int(float(self.query("*ESR?"))) & 1)
        with self._timeout(self.probe_timeout_s):
            try:
                return self.query("*OPC?") == "1"
            except TransportTimeout:
                return False

    def read_sweep(self, traces: dict[str, str]) -> SweepData:
        """Read every trace in ``{param: trace name}`` (from :meth:`prepare_traces`)."""
        ch = self.channel
        out: dict[str, TraceData] = {}
        freq = None
        with self._timeout(self.data_timeout_s):
            self.write("FORM:DATA ASC")
            for param, name in traces.items():
                self.write(f"CALC{ch}:PAR:SEL '{name}'")
                if freq is None:  # all traces of a channel share the stimulus axis
                    freq = parse_ascii_values(self.query(f"CALC{ch}:DATA:STIM?"))
                data = parse_ascii_values(self.query(f"CALC{ch}:DATA? SDAT"))
                out[param] = TraceData.from_interleaved(freq, data)
        return SweepData.from_traces(out)

    def read_trace(self) -> TraceData:
        """Read the stimulus axis and complex data of the channel's active trace."""
        ch = self.channel
        with self._timeout(self.data_timeout_s):
            self.write("FORM:DATA ASC")
            freq = parse_ascii_values(self.query(f"CALC{ch}:DATA:STIM?"))
            data = parse_ascii_values(self.query(f"CALC{ch}:DATA? SDAT"))
        return TraceData.from_interleaved(freq, data)

    def close(self) -> None:
        self.transport.close()
