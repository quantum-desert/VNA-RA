"""In-process simulator of the ZNB SCPI subset used by :class:`vna_ra.instrument.ZNB`.

Useful for demos without hardware (``vna.bat sim``) and for the test-suite.
"""

from __future__ import annotations

import re
import time
from typing import Callable

import numpy as np

from .instrument import TransportTimeout

_NUM = r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"


class SimulatedZNB:
    """A fake ZNB20 that implements the :class:`~vna_ra.instrument.Transport` protocol.

    Sweeps take ``min(points / bandwidth, max_sweep_time_s)`` seconds of (injectable)
    clock time. Unknown commands raise :class:`ValueError` so typos surface in tests.
    """

    IDN = "Rohde-Schwarz,ZNB20-4Port,1311601062102106,3.45 (SIMULATED)"

    def __init__(self, max_sweep_time_s: float = 2.0, seed: int | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 resonances_mhz: tuple[float, ...] = (61.3, 63.7, 65.2), ports: int = 4):
        self.max_sweep_time_s = max_sweep_time_s
        self.clock = clock
        self.rng = np.random.default_rng(seed)
        self.resonances_hz = tuple(f * 1e6 for f in resonances_mhz)
        self.timeout_s = 20.0
        self.closed = False
        self.ports = ports
        #: Traces of the channel: name -> measured parameter (like a fresh ZNB setup).
        self.traces: dict[str, str] = {"Trc1": "S21"}
        self.active_trace = "Trc1"

        self.start_hz = 60e6
        self.stop_hz = 67e6
        self.points = 201
        self.bandwidth_hz = 1000.0
        self.power_dbm = -10.0
        #: Sweeps run per single-sweep trigger (``SENS:SWE:COUN``).
        self.sweep_count = 1
        self.continuous = True
        self.data_format = "ASC"

        self._sweep_end: float | None = None
        self._opc_pending = False
        self._esr = 0

        #: Every command written or queried, in order (handy for assertions).
        self.log: list[str] = []

    # ------------------------------------------------------------------ helpers
    @property
    def sweep_time_s(self) -> float:
        bw = self.bandwidth_hz if self.bandwidth_hz > 0 else 1.0
        return min(self.points / bw, self.max_sweep_time_s)

    @property
    def sweep_done(self) -> bool:
        return self._sweep_end is None or self.clock() >= self._sweep_end

    def frequencies(self) -> np.ndarray:
        return np.linspace(self.start_hz, self.stop_hz, self.points)

    def s21(self) -> np.ndarray:
        return self.s_param("S21")

    def s_param(self, name: str) -> np.ndarray:
        """Simulated response of ``Sij``.

        Transmission (i != j): notch-type resonators on a baseline that drops 3 dB
        per extra port of separation. Reflection (i == j): near-total reflection
        with shallow absorption dips. Each parameter gets its own cable delay.
        """
        i, j = int(name[1]), int(name[2])
        f = self.frequencies()
        if i == j:
            s = np.full(f.shape, 0.89 + 0j)  # about -1 dB
            depth = 0.3
        else:
            s = np.full(f.shape, 0.1 * 10 ** (-3 * (abs(i - j) - 1) / 20) + 0j)
            depth = 1.0
        for k, f0 in enumerate(self.resonances_hz):
            q, qc = 2e4 * (k + 1), 4e4 * (k + 1)
            s *= 1 - depth * (q / qc) / (1 + 2j * q * (f - f0) / f0)
        s *= np.exp(-2j * np.pi * f * (40e-9 + 5e-9 * (i + j)))
        noise = 1e-4 * (self.rng.standard_normal(f.shape) + 1j * self.rng.standard_normal(f.shape))
        return s + noise

    def _find_trace(self, name: str) -> str | None:
        return next((t for t in self.traces if t.upper() == name.upper()), None)

    def _check_param(self, param: str) -> str:
        param = param.upper()
        m = re.fullmatch(r"S([1-9])([1-9])", param)
        if not m or max(int(m.group(1)), int(m.group(2))) > self.ports:
            raise ValueError(f"Simulator: parameter {param!r} not available on {self.ports} ports")
        return param

    # ------------------------------------------------------------------ transport API
    def write(self, command: str) -> None:
        self._check_open()
        for part in filter(None, (p.strip() for p in command.split(";"))):
            self.log.append(part)
            self._handle_write(part)

    def query(self, command: str) -> str:
        self._check_open()
        command = command.strip()
        self.log.append(command)
        return self._handle_query(command) + "\n"

    def close(self) -> None:
        self.closed = True

    def _check_open(self) -> None:
        if self.closed:
            raise ConnectionError("Simulated instrument is closed")

    # ------------------------------------------------------------------ command handling
    def _handle_write(self, cmd: str) -> None:
        u = cmd.upper()
        if m := re.fullmatch(r"SENS\d*:FREQ:STAR\s+" + _NUM, u):
            self.start_hz = float(m.group(1))
        elif m := re.fullmatch(r"SENS\d*:FREQ:STOP\s+" + _NUM, u):
            self.stop_hz = float(m.group(1))
        elif m := re.fullmatch(r"SENS\d*:SWE:POIN\s+" + _NUM, u):
            self.points = int(float(m.group(1)))
        elif m := re.fullmatch(r"SENS\d*:BAND\s+" + _NUM, u):
            self.bandwidth_hz = float(m.group(1))
        elif m := re.fullmatch(r"SENS\d*:SWE:COUN\s+" + _NUM, u):
            self.sweep_count = max(1, int(float(m.group(1))))
        elif m := re.fullmatch(r"SOUR\d*:POW\s+" + _NUM, u):
            self.power_dbm = float(m.group(1))
        elif m := re.fullmatch(r"INIT\d*:CONT\s+(ON|OFF|1|0)", u):
            self.continuous = m.group(1) in ("ON", "1")
        elif re.fullmatch(r"INIT\d*(:IMM)?", u):
            self._sweep_end = self.clock() + self.sweep_time_s * self.sweep_count
        elif u == "*OPC":
            self._opc_pending = True
        elif u == "*CLS":
            self._esr = 0
            self._opc_pending = False
        elif m := re.fullmatch(r"CALC\d*:PAR(?:AMETER)?:SDEF\s+'([^']+)'\s*,\s*'([^']+)'", cmd, re.I):
            if self._find_trace(m.group(1)):
                raise ValueError(f"Simulator: trace {m.group(1)!r} already exists")
            self.traces[m.group(1)] = self._check_param(m.group(2))
        elif m := re.fullmatch(r"CALC\d*:PAR(?:AMETER)?:MEAS\s+'([^']+)'\s*,\s*'([^']+)'", cmd, re.I):
            name = self._find_trace(m.group(1))
            if name is None:
                raise ValueError(f"Simulator: no trace {m.group(1)!r}")
            self.traces[name] = self._check_param(m.group(2))
        elif m := re.fullmatch(r"CALC\d*:PAR(?:AMETER)?:SEL\s+'([^']+)'", cmd, re.I):
            name = self._find_trace(m.group(1))
            if name is None:
                raise ValueError(f"Simulator: no trace {m.group(1)!r}")
            self.active_trace = name
        elif m := re.fullmatch(r"CALC\d*:PAR(?:AMETER)?:DEL\s+'([^']+)'", cmd, re.I):
            name = self._find_trace(m.group(1))
            if name is not None:
                del self.traces[name]
        elif re.fullmatch(r"FORM(?::DATA)?\s+ASC\w*", u):
            self.data_format = "ASC"
        else:
            raise ValueError(f"Simulator: unsupported command {cmd!r}")

    def _handle_query(self, cmd: str) -> str:
        u = cmd.upper()
        if u == "*IDN?":
            return self.IDN
        if re.fullmatch(r"INST(?:RUMENT)?:PORT:COUN(?:T)?\?", u):
            return str(self.ports)
        if re.fullmatch(r"CALC\d*:PAR(?:AMETER)?:CAT(?:ALOG)?\?", u):
            return "'" + ",".join(f"{n},{p}" for n, p in self.traces.items()) + "'"
        if re.fullmatch(r"SENS\d*:SWE:TIME\?", u):
            return f"{self.sweep_time_s:.6g}"
        if re.fullmatch(r"SOUR\d*:POW(?:ER)?\?", u):
            return f"{self.power_dbm:.6g}"
        if u == "*OPC?":
            if not self.sweep_done:
                raise TransportTimeout("Simulated *OPC? timeout (sweep still running)")
            return "1"
        if u == "*ESR?":
            if self._opc_pending and self.sweep_done:
                self._esr |= 1
                self._opc_pending = False
            value, self._esr = self._esr, 0
            return str(value)
        if re.fullmatch(r"CALC\d*:DATA:STIM\?", u):
            return ",".join(f"{v:.12g}" for v in self.frequencies())
        if re.fullmatch(r"CALC\d*:DATA\?\s+SDAT", u):
            s = self.s_param(self.traces[self.active_trace])
            inter = np.empty(2 * len(s))
            inter[0::2], inter[1::2] = s.real, s.imag
            return ",".join(f"{v:.12g}" for v in inter)
        raise ValueError(f"Simulator: unsupported query {cmd!r}")


class SimulatedBluefors:
    """Stand-in for the Bluefors web API; use as ``BlueforsClient(fetch_json=...)``.

    Temperatures drift slowly around typical dilution-fridge values.
    """

    BASE_K = {"c1": 45.0, "c2": 3.2, "c5": 0.85, "c6": 0.012}
    CHANNEL_DEVICE = {1: "c1", 2: "c2", 5: "c5", 6: "c6"}

    def __init__(self, clock: Callable[[], float] = time.time, seed: int | None = None):
        self.clock = clock
        self.rng = np.random.default_rng(seed)

    def temperature(self, device: str) -> float:
        base = self.BASE_K[device]
        t = self.clock()
        drift = 0.05 * np.sin(2 * np.pi * t / 1800) + 0.01 * self.rng.standard_normal()
        return float(base * (1 + drift))

    def resistance(self, t: float) -> float:
        return 1000.0 / max(t, 1e-3) ** 0.3

    def __call__(self, url: str, timeout: float, body: dict | None = None) -> dict:
        if body is not None:  # temperature-controller REST API
            if not url.endswith("/channel/historical-data"):
                raise ValueError(f"SimulatedBluefors: unknown endpoint {url!r}")
            ch = body["channel_nr"]
            t = self.temperature(self.CHANNEL_DEVICE.get(ch, "c1"))
            point = {"timestamp": self.clock(), "temperature": t,
                     "resistance": self.resistance(t), "reactance": -0.01 * t}
            return {"channel_nr": ch, "status": "OK",
                    "measurements": {f: [point[f]] for f in body["fields"]}}
        key = url.split("/values/", 1)[-1]
        if m := re.search(r"device\.(c\d)/temperature$", key):
            value = self.temperature(m.group(1))
        elif m := re.search(r"channel_(\d)\.(resistance|reactance)$", key):
            t = self.temperature(self.CHANNEL_DEVICE.get(int(m.group(1)), "c1"))
            value = self.resistance(t) if m.group(2) == "resistance" else -0.01 * t
        else:
            raise ValueError(f"SimulatedBluefors: unknown key {key!r}")
        return {"data": {key.replace("/", "."): {"content": {"latest_value": {"value": str(value)}}}}}
