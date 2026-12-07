"""In-process stand-in for ``zhinst.core`` and a UHF lock-in.

``SimulatedLabOne()`` is passed to :class:`~vna_ra.zurich.driver.ZurichUHF` as
``core``. It answers the calls the driver makes (discovery, node get/set,
``getSample`` and the sweeper module) from a small node tree, and models the
demodulator response of a resonator whose frequency shifts down with drive
amplitude (kinetic inductance), so power sweeps look like the real thing.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np

DEVICE = "DEV2000"


class SimulatedLabOne:
    """Stand-in for the ``zhinst.core`` module: ``ziDiscovery`` and ``ziDAQServer``."""

    def __init__(self, device: str = DEVICE, *, f0_hz: float = 5.2e6, q_loaded: float = 2e4,
                 shift_hz_per_v2: float = 4e4, noise: float = 2e-4, seed: int = 0,
                 sweep_duration_s: float = 0.0, clock: Callable[[], float] = time.monotonic,
                 fail_connect: bool = False):
        self.device = device.upper()
        self.f0_hz = f0_hz
        self.q_loaded = q_loaded
        self.shift_hz_per_v2 = shift_hz_per_v2
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.sweep_duration_s = sweep_duration_s
        self.clock = clock
        self.fail_connect = fail_connect
        d = f"/{self.device.lower()}"
        self.nodes: dict[str, Any] = {
            f"{d}/features/devtype": "UHFLI",
            f"{d}/features/serial": self.device.lower(),
            f"{d}/features/options": "AWG\nDIG",
            f"{d}/oscs/0/freq": f0_hz,
            f"{d}/oscs/1/freq": f0_hz,
        }
        # Routed like the app's defaults: Demod 4 <- Input 1 / Osc 1 -> Output 1, and
        # Demod 8 <- Input 2 / Osc 2 -> Output 2.
        routes = {3: (0, 0, 0), 7: (1, 1, 1)}  # demod: (input, osc, output)
        for i in range(8):
            adc, osc, out_on = routes.get(i, (0, 0, None))
            self.nodes[f"{d}/demods/{i}/enable"] = 1 if i in routes else 0
            self.nodes[f"{d}/demods/{i}/oscselect"] = osc
            self.nodes[f"{d}/demods/{i}/adcselect"] = adc
            self.nodes[f"{d}/demods/{i}/rate"] = 1717.0
            self.nodes[f"{d}/demods/{i}/timeconstant"] = 1e-3
            for out in range(2):
                self.nodes[f"{d}/sigouts/{out}/amplitudes/{i}"] = 0.1 if out == out_on else 0.0
                self.nodes[f"{d}/sigouts/{out}/enables/{i}"] = 1 if out == out_on else 0
        for k in range(2):
            self.nodes[f"{d}/sigouts/{k}/on"] = 1
            self.nodes[f"{d}/sigins/{k}/on"] = 1
            self.nodes[f"{d}/sigouts/{k}/range"] = 1.5
        #: Every ``setDouble``/``setInt`` call, in order: ``(path, value)``.
        self.writes: list[tuple[str, Any]] = []
        self.connected_device: str | None = None
        self.sweepers: list[SimulatedSweeper] = []

    # -- zhinst.core API ----------------------------------------------------------
    def ziDiscovery(self) -> "SimulatedDiscovery":  # noqa: N802 (zhinst naming)
        return SimulatedDiscovery(self)

    def ziDAQServer(self, host: str, port: int, api_level: int,  # noqa: N802
                    allow_version_mismatch: bool = False) -> "SimulatedDAQServer":
        if self.fail_connect:
            raise RuntimeError(f"Unable to connect to data server at {host}:{port}")
        return SimulatedDAQServer(self)

    # -- model ------------------------------------------------------------------
    def path(self, rel: str) -> str:
        return f"/{self.device.lower()}/{rel}"

    def drive_vpk(self, demod: int = 0) -> float:
        """Drive amplitude of ``demod``: the largest of its amplitudes on the two outputs."""
        return max(float(self.nodes[self.path(f"sigouts/{out}/amplitudes/{demod}")])
                   for out in range(2))

    def response(self, freq_hz: np.ndarray, amplitude_vpk: float) -> np.ndarray:
        """Complex demodulator signal (V) of a notch-type resonator."""
        f0 = self.f0_hz - self.shift_hz_per_v2 * amplitude_vpk ** 2
        x = (freq_hz - f0) / f0
        s21 = 1 - 0.8 / (1 + 2j * self.q_loaded * x)
        n = self.noise * amplitude_vpk
        noise = self.rng.normal(0, n, freq_hz.shape) + 1j * self.rng.normal(0, n, freq_hz.shape)
        return amplitude_vpk / math.sqrt(2) * s21 + noise


class SimulatedDiscovery:
    def __init__(self, sim: SimulatedLabOne):
        self.sim = sim

    def findAll(self) -> list[str]:  # noqa: N802
        return [self.sim.device.lower()]

    def get(self, device: str) -> dict[str, Any]:
        if device.upper() != self.sim.device:
            raise RuntimeError(f"Device {device} not found")
        return {"deviceid": self.sim.device, "devicetype": "UHFLI",
                "interfaces": ["USB", "1GbE"], "serveraddress": "localhost", "serverport": 8004}


class SimulatedDAQServer:
    def __init__(self, sim: SimulatedLabOne):
        self.sim = sim

    def connectDevice(self, device: str, interface: str) -> None:  # noqa: N802
        if device.upper() != self.sim.device:
            raise RuntimeError(f"Device {device} not found")
        self.sim.connected_device = device.upper()

    def disconnect(self) -> None:
        self.sim.connected_device = None

    def _get(self, path: str) -> Any:
        key = path.lower()
        if key not in self.sim.nodes:
            raise RuntimeError(f"Path {path} not found")
        return self.sim.nodes[key]

    def getString(self, path: str) -> str:  # noqa: N802
        return str(self._get(path))

    def getDouble(self, path: str) -> float:  # noqa: N802
        return float(self._get(path))

    def getInt(self, path: str) -> int:  # noqa: N802
        return int(self._get(path))

    def setDouble(self, path: str, value: float) -> None:  # noqa: N802
        self._get(path)  # must exist
        self.sim.nodes[path.lower()] = float(value)
        self.sim.writes.append((path.lower(), float(value)))

    def setInt(self, path: str, value: int) -> None:  # noqa: N802
        self._get(path)
        self.sim.nodes[path.lower()] = int(value)
        self.sim.writes.append((path.lower(), int(value)))

    def listNodes(self, path: str, absolute: bool = True, **_kw) -> list[str]:  # noqa: N802
        key = path.lower().rstrip("/")
        if key.endswith("/*"):
            base = key[:-2] + "/"
            return sorted(n for n in self.sim.nodes if n.startswith(base))
        if key in self.sim.nodes:
            return [key]
        return sorted(n for n in self.sim.nodes if n.startswith(key + "/"))

    def getSample(self, path: str) -> dict[str, np.ndarray]:  # noqa: N802
        demod = int(path.lower().split("/demods/")[1].split("/")[0])
        osc = int(self.sim.nodes[self.sim.path(f"demods/{demod}/oscselect")])
        f = float(self.sim.nodes[self.sim.path(f"oscs/{osc}/freq")])
        z = self.sim.response(np.array([f]), self.sim.drive_vpk(demod))[0]
        return {"x": np.array([z.real]), "y": np.array([z.imag]), "frequency": np.array([f]),
                "timestamp": np.array([int(self.sim.clock() * 1.8e9)])}

    def sweep(self) -> "SimulatedSweeper":
        sweeper = SimulatedSweeper(self.sim)
        self.sim.sweepers.append(sweeper)
        return sweeper


class SimulatedSweeper:
    """The LabOne sweeper module: frequency sweep of the subscribed demodulator."""

    def __init__(self, sim: SimulatedLabOne):
        self.sim = sim
        self.params: dict[str, Any] = {"start": 1e6, "stop": 10e6, "samplecount": 100,
                                       "xmapping": 0, "scan": 0, "gridnode": "",
                                       "loopcount": 1, "bandwidthcontrol": 2}
        self.subscribed: list[str] = []
        self._t_start: float | None = None
        self._result: dict | None = None
        self.finished_early = False

    def set(self, key: str, value: Any) -> None:
        self.params[key.split("/sweep/")[-1].lstrip("/")] = value

    def get(self, key: str) -> dict[str, Any]:
        k = key.split("/sweep/")[-1].lstrip("/")
        if k == "remainingtime":
            return {k: [self._remaining()]}
        return {k: [self.params.get(k)]}

    def subscribe(self, path: str) -> None:
        self.subscribed.append(path.lower())

    def unsubscribe(self, path: str) -> None:
        if path.lower() in self.subscribed:
            self.subscribed.remove(path.lower())

    def execute(self) -> None:
        self._t_start = self.sim.clock()
        self._result = None

    def _remaining(self) -> float:
        if self._t_start is None:
            return math.nan
        return max(0.0, self.sim.sweep_duration_s - (self.sim.clock() - self._t_start))

    def finished(self) -> bool:
        return self._t_start is not None and self._remaining() <= 0

    def finish(self) -> None:
        if self._t_start is not None and not self.finished():
            self.finished_early = True
        self._t_start = None

    def clear(self) -> None:
        self.subscribed.clear()

    def progress(self) -> np.ndarray:
        if self._t_start is None or self.sim.sweep_duration_s <= 0:
            return np.array([1.0 if self.finished() else 0.0])
        return np.array([1.0 - self._remaining() / self.sim.sweep_duration_s])

    def read(self, flat: bool = False) -> dict:
        if self._result is None:
            start, stop = float(self.params["start"]), float(self.params["stop"])
            n = max(1, int(self.params["samplecount"]))
            if int(self.params.get("xmapping", 0)) == 1 and start > 0 and stop > 0:
                grid = np.geomspace(start, stop, n)
            else:
                grid = np.linspace(start, stop, n)
            demod = 0
            if self.subscribed:
                demod = int(self.subscribed[0].split("/demods/")[1].split("/")[0])
            z = self.sim.response(grid, self.sim.drive_vpk(demod))
            record = {"grid": grid, "frequency": grid.copy(), "x": z.real, "y": z.imag,
                      "r": np.abs(z), "phase": np.angle(z)}
            self._result = {path: [[record]] for path in self.subscribed}
        return self._result
