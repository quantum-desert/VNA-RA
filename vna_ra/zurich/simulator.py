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
CLOCKBASE = 1.8e9


class SimulatedLabOne:
    """Stand-in for the ``zhinst.core`` module: ``ziDiscovery`` and ``ziDAQServer``."""

    def __init__(self, device: str = DEVICE, *, f0_hz: float = 5.2e6, q_loaded: float = 2e4,
                 shift_hz_per_v2: float = 4e4, noise: float = 2e-4, seed: int = 0,
                 sweep_duration_s: float = 0.0, clock: Callable[[], float] = time.monotonic,
                 fail_connect: bool = False, sleep: Callable[[float], None] = time.sleep):
        self.device = device.upper()
        self.f0_hz = f0_hz
        self.q_loaded = q_loaded
        self.shift_hz_per_v2 = shift_hz_per_v2
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.sweep_duration_s = sweep_duration_s
        self.clock = clock
        self.fail_connect = fail_connect
        #: ``poll(t)`` waits ``sleep(t)`` (tests pass a fake clock's ``advance``).
        self.sleep = sleep
        #: Fault injection for the streaming tests: the next ``poll_failures`` polls raise,
        #: and ``drop_samples`` samples are left out of the next poll (a gap).
        self.poll_failures = 0
        self.drop_samples = 0
        #: PLL frequency noise and slow drift (Hz) while a PID locks an oscillator.
        self.pll_noise_hz = 0.02
        self.pll_drift_hz = 0.5
        d = f"/{self.device.lower()}"
        self.nodes: dict[str, Any] = {
            f"{d}/features/devtype": "UHFLI",
            f"{d}/features/serial": self.device.lower(),
            f"{d}/features/options": "AWG\nDIG",
            f"{d}/oscs/0/freq": f0_hz,
            f"{d}/oscs/1/freq": f0_hz,
            f"{d}/clockbase": CLOCKBASE,
        }
        # Routed like the app's defaults: Demod 4 <- Input 1 / Osc 1 -> Output 1, and
        # Demod 8 <- Input 2 / Osc 2 -> Output 2.
        routes = {3: (0, 0, 0), 7: (1, 1, 1)}  # demod: (input, osc, output)
        for i in range(8):
            adc, osc, out_on = routes.get(i, (0, 0, None))
            self.nodes[f"{d}/demods/{i}/enable"] = 1 if i in routes else 0
            self.nodes[f"{d}/demods/{i}/oscselect"] = osc
            self.nodes[f"{d}/demods/{i}/adcselect"] = adc
            self.nodes[f"{d}/demods/{i}/rate"] = CLOCKBASE / 2 ** 20  # 1.717 kSa/s
            self.nodes[f"{d}/demods/{i}/timeconstant"] = 1e-3
            for node, value in (("order", 4), ("harmonic", 1), ("sinc", 0), ("trigger", 0),
                                ("phaseshift", 0.0)):
                self.nodes[f"{d}/demods/{i}/{node}"] = value
            for out in range(2):
                self.nodes[f"{d}/sigouts/{out}/amplitudes/{i}"] = 0.1 if out == out_on else 0.0
                self.nodes[f"{d}/sigouts/{out}/enables/{i}"] = 1 if out == out_on else 0
        for k in range(2):
            self.nodes[f"{d}/sigouts/{k}/on"] = 1
            self.nodes[f"{d}/sigins/{k}/on"] = 1
            self.nodes[f"{d}/sigouts/{k}/range"] = 1.5
        # PID/PLL 1-4, set up like a PLL on Demod 4 / Osc 1 (switched off).
        for n in range(4):
            for node, value in (
                    ("enable", 0), ("mode", 1), ("pll/automode", 0), ("input", 3),
                    ("inputchannel", 3), ("setpoint", 0.0), ("phaseunwrap", 0),
                    ("demod/timeconstant", 0.1385752409696579), ("demod/order", 4),
                    ("demod/harmonic", 1), ("demod/adcselect", 0), ("output", 2),
                    ("outputchannel", 0), ("center", f0_hz), ("limitlower", -25e3),
                    ("limitupper", 25e3), ("p", -1.2034598588943481), ("i", -2.72074818611145),
                    ("d", 0.0), ("dlimittimeconstant", 0.0), ("rate", 109863.28125),
                    ("keepint", 0), ("stream/rate", 1000.0),
                    ("stream/effectiverate", 858.306884765625)):
                self.nodes[f"{d}/pids/{n}/{node}"] = value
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

    def pid_locking(self, osc: int) -> int | None:
        """The PID (0-based) that runs as a PLL on oscillator ``osc``, if any."""
        for n in range(4):
            def v(node):
                return self.nodes[self.path(f"pids/{n}/{node}")]
            if v("enable") and v("mode") == 1 and v("output") == 2 and v("outputchannel") == osc:
                return n
        return None

    def osc_frequency(self, osc: int, t: np.ndarray) -> np.ndarray:
        """Oscillator frequency at times ``t`` (s): the PID center plus drift and noise
        while a PLL holds it, else the oscillator setting."""
        pid = self.pid_locking(osc)
        if pid is None:
            return np.full(t.shape, float(self.nodes[self.path(f"oscs/{osc}/freq")]))
        center = float(self.nodes[self.path(f"pids/{pid}/center")])
        return (center + self.pll_drift_hz * np.sin(2 * np.pi * t / 600.0)
                + self.rng.normal(0, self.pll_noise_hz, t.shape))

    def dynamic(self, key: str):
        """Read-only PID indicators, computed when read (``None``: an ordinary node)."""
        if "/pids/" not in key:
            return None
        rest = key.split("/pids/")[1]
        n, node = int(rest.split("/")[0]), rest.split("/", 1)[1]
        if node not in ("pll/locked", "error", "shift", "value"):
            return None
        def v(name):
            return self.nodes[self.path(f"pids/{n}/{name}")]
        on = bool(v("enable"))
        center = float(v("center"))
        value = (float(self.osc_frequency(int(v("outputchannel")), np.array([self.clock()]))[0])
                 if on else center)
        return {"pll/locked": int(on and v("mode") == 1),
                "error": float(self.rng.normal(0, 0.5)) if on else 0.0,
                "shift": value - center, "value": value}[node]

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
        #: Subscribed demodulator sample nodes -> the tick of the next sample to stream.
        self._next_tick: dict[str, int | None] = {}

    def connectDevice(self, device: str, interface: str) -> None:  # noqa: N802
        if device.upper() != self.sim.device:
            raise RuntimeError(f"Device {device} not found")
        self.sim.connected_device = device.upper()

    def disconnect(self) -> None:
        self.sim.connected_device = None

    def _get(self, path: str) -> Any:
        key = path.lower()
        dynamic = self.sim.dynamic(key)
        if dynamic is not None:
            return dynamic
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
        if "/demods/" in path.lower() and path.lower().endswith("/rate"):
            # Like the UHF: the nearest clockbase / 2**k.
            k = min(max(round(math.log2(CLOCKBASE / float(value))), 7), 32)
            value = CLOCKBASE / 2 ** k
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

    def sync(self) -> None:
        pass

    def subscribe(self, path: str) -> None:
        key = path.lower()
        self._get(key.rsplit("/", 1)[0] + "/rate")  # a demodulator sample node
        self._next_tick[key] = None

    def unsubscribe(self, path: str) -> None:
        if path in ("*", "/*"):
            self._next_tick.clear()
        self._next_tick.pop(path.lower(), None)

    def poll(self, recording_time: float, timeout_ms: int, flags: int = 0,  # noqa: ARG002
             flat: bool = False) -> dict:
        """The demodulator samples (at the demodulator rate) since the last poll."""
        if self.sim.poll_failures > 0:
            self.sim.poll_failures -= 1
            raise RuntimeError("simulated loss of the data-server connection")
        self.sim.sleep(recording_time)
        now_tick = int(self.sim.clock() * CLOCKBASE)
        out = {}
        for key in list(self._next_tick):
            demod = int(key.split("/demods/")[1].split("/")[0])
            dt = round(CLOCKBASE / float(self.sim.nodes[self.sim.path(f"demods/{demod}/rate")]))
            start = self._next_tick[key]
            if start is None:
                start = (now_tick // dt) * dt  # first sample at subscription
            n = max(0, (now_tick - start) // dt + 1)
            n = min(n, 2_000_000)
            ticks = start + dt * np.arange(n, dtype=np.int64)
            self._next_tick[key] = int(start + dt * n)
            if self.sim.drop_samples and n:
                k = min(self.sim.drop_samples, n - 1)
                ticks = np.concatenate([ticks[:1], ticks[1 + k:]])
                self.sim.drop_samples = 0
            if not ticks.size:
                continue
            osc = int(self.sim.nodes[self.sim.path(f"demods/{demod}/oscselect")])
            t = ticks / CLOCKBASE
            f = self.sim.osc_frequency(osc, t)
            z = self.sim.response(f, max(self.sim.drive_vpk(demod), 1e-3))
            sample = {"timestamp": ticks.astype(np.uint64), "x": z.real, "y": z.imag,
                      "frequency": f, "phase": np.mod(2 * np.pi * f * t, 2 * np.pi),
                      "dio": np.zeros(ticks.size, np.uint32),
                      "trigger": np.zeros(ticks.size, np.uint32),
                      "auxin0": np.zeros(ticks.size), "auxin1": np.zeros(ticks.size),
                      "time": {"trigger": 0, "dataloss": False, "blockloss": False,
                               "ratechange": False, "invalidtimestamp": False, "mindelta": 0}}
            out[key] = sample if flat else {"sample": sample}
        return out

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
