"""Zurich Instruments UHF lock-in driver (LabOne ``zhinst.core`` API).

Taken from ``driver_zurich_uhf_power_sweep_Kinetics_segmented_v4.py``. The only
change: ``ZurichUHF(core=...)`` accepts a stand-in for ``zhinst.core`` (the
simulator in :mod:`vna_ra.zurich.simulator`), so the app and the tests run
without LabOne installed.
"""

import math
import time
from importlib import metadata


class ZurichUHF:
    """LabOne API wrapper with an explicit, independently selectable UHF route.

    The GUI intentionally leaves frequency, output ON/OFF, filters, ranges,
    and other lock-in settings under LabOne software control. Python only
    connects through the LabOne data server, reads the active state, writes the
    selected signal-output amplitude during a power sweep, and reads demodulator
    samples.
    """

    INSTALL_NOTE = (
        "Requires Zurich Instruments LabOne and the Python package 'zhinst'. "
        "Install with: pip install zhinst"
    )

    def __init__(self, core=None):
        #: Injected ``zhinst.core`` stand-in (``None``: import the real one on connect).
        self._core_override = core
        self.core = None
        self.discovery = None
        self.daq = None
        self.connected = False
        self.device = ""
        self.host = "localhost"
        self.port = 8004
        self.api_level = 6
        self.interface = "USB"
        self.properties = {}
        self._recent_errors = []
        self.last_sweeper_trace = None
        self.channel_route = {}

    @staticmethod
    def zhinst_package_version():
        # zhinst-core is what the app needs; the "zhinst" meta-package is optional.
        for name in ("zhinst-core", "zhinst"):
            try:
                return metadata.version(name)
            except Exception:
                pass
        return "not installed or not visible to this Python"

    @classmethod
    def _load_core(cls):
        try:
            import zhinst.core as core
        except Exception as exc:
            raise RuntimeError(f"{cls.INSTALL_NOTE}. Import error: {exc}")
        return core

    @classmethod
    def discover_devices(cls, core=None):
        core = core or cls._load_core()
        discovery = core.ziDiscovery()
        devices = []
        for dev in discovery.findAll():
            item = {"id": str(dev).upper(), "label": str(dev).upper(), "properties": {}}
            try:
                props = discovery.get(dev)
                item["properties"] = props
                dev_type = cls._property_first(props, "devicetype", "devtype", "device_type", "type")
                interface = cls._best_interface_from_properties(props)
                suffix = " ".join(part for part in [dev_type, interface] if part)
                if suffix:
                    item["label"] = f"{item['id']} ({suffix})"
            except Exception:
                pass
            devices.append(item)
        return devices

    @staticmethod
    def _property_first(props, *keys):
        if not isinstance(props, dict):
            return ""
        lowered = {str(key).lower(): value for key, value in props.items()}
        for key in keys:
            value = lowered.get(key.lower())
            if value not in (None, ""):
                return str(value)
        return ""

    @staticmethod
    def _best_interface_from_properties(props):
        if not isinstance(props, dict):
            return ""
        interfaces = props.get("interfaces") or props.get("availableinterfaces") or props.get("availableInterfaces")
        if isinstance(interfaces, dict):
            for preferred in ("USB", "1GbE", "PCIe"):
                for name, info in interfaces.items():
                    if str(name).lower() == preferred.lower():
                        if not isinstance(info, dict) or info.get("available", True):
                            return preferred
            for name in interfaces:
                return str(name)
        if isinstance(interfaces, (list, tuple)):
            for preferred in ("USB", "1GbE", "PCIe"):
                if any(str(name).lower() == preferred.lower() for name in interfaces):
                    return preferred
            if interfaces:
                return str(interfaces[0])
        return ""

    @staticmethod
    def label_to_device_id(label):
        text = str(label or "").strip()
        if not text:
            return ""
        return text.split()[0].strip().upper()

    def connect(self, device_id="", host="localhost", port=8004, api_level=6,
                interface="Auto", allow_version_mismatch=True):
        self.core = self._core_override or self._load_core()
        self.host = str(host or "localhost").strip()
        self.port = int(port)
        self.api_level = int(api_level)
        self.interface = str(interface or "Auto").strip()
        try:
            self.daq = self.core.ziDAQServer(
                self.host, self.port, self.api_level,
                allow_version_mismatch=bool(allow_version_mismatch),
            )
        except TypeError:
            self.daq = self.core.ziDAQServer(self.host, self.port, self.api_level)
        except Exception as exc:
            self.connected = False
            raise RuntimeError(f"LabOne data-server connection failed: {exc}")

        device = self.label_to_device_id(device_id) or self._autodetect_device_id()
        if not device:
            self.connected = False
            raise RuntimeError("No Zurich device was found by LabOne discovery.")

        self.discovery = self.core.ziDiscovery()
        try:
            self.properties = self.discovery.get(device)
        except Exception:
            self.properties = {}

        last_error = None
        for candidate in self._interface_order(self.interface, self.properties):
            try:
                self.daq.connectDevice(device, candidate)
                self.device = device.upper()
                self.interface = candidate
                self.connected = True
                return self.idn()
            except Exception as exc:
                last_error = exc
        self.connected = False
        self.device = ""
        raise RuntimeError(f"Could not connect {device}: {last_error}")

    def _autodetect_device_id(self):
        discovery = self.core.ziDiscovery()
        devices = [str(dev).upper() for dev in discovery.findAll()]
        if not devices:
            return ""
        for dev in devices:
            try:
                props = discovery.get(dev)
                dev_type = self._property_first(props, "devicetype", "devtype", "type")
                if "UHF" in dev_type.upper():
                    return dev
            except Exception:
                pass
        return devices[0]

    def _interface_order(self, requested, props):
        requested = str(requested or "Auto").strip()
        discovered = self._best_interface_from_properties(props)
        order = []
        if requested and requested.lower() != "auto":
            order.append(requested)
        if discovered:
            order.append(discovered)
        order.extend(["USB", "1GbE", "PCIe"])
        clean = []
        for item in order:
            if item and item not in clean:
                clean.append(item)
        return clean

    def disconnect(self):
        if self.daq is not None:
            try:
                self.daq.disconnect()
            except Exception:
                pass
        self.daq = None
        self.connected = False
        self.device = ""

    def _require_connection(self):
        if not self.connected or self.daq is None or not self.device:
            raise RuntimeError("Zurich UHF is not connected.")

    def _node(self, path):
        self._require_connection()
        return f"/{self.device}/{path.strip('/')}"

    def idn(self):
        self._require_connection()
        parts = []
        for label, node in (
            ("Type", "features/devtype"),
            ("Serial", "features/serial"),
            ("Options", "features/options"),
        ):
            value = self._get_string_optional(self._node(node))
            if value:
                parts.append(f"{label}: {value}")
        return "; ".join(parts) if parts else self.device

    def _record_error(self, message):
        self._recent_errors.append(str(message))

    def check_errors(self):
        errors = list(self._recent_errors)
        self._recent_errors.clear()
        return errors

    def _get_string_optional(self, path):
        try:
            return str(self.daq.getString(path)).strip()
        except Exception:
            return ""

    def get_double(self, path):
        self._require_connection()
        return float(self.daq.getDouble(path))

    def get_int(self, path):
        self._require_connection()
        return int(self.daq.getInt(path))

    def set_double(self, path, value):
        self._require_connection()
        self.daq.setDouble(path, float(value))

    def set_int(self, path, value):
        self._require_connection()
        self.daq.setInt(path, int(value))

    def get_string(self, path):
        self._require_connection()
        return str(self.daq.getString(path)).strip()

    def node(self, path):
        """Absolute node path on the connected device: ``node("demods/3/rate")``."""
        return self._node(path)

    def sync(self):
        """Wait until every setting written so far has reached the device."""
        self._require_connection()
        try:
            self.daq.sync()
        except AttributeError:
            pass

    def subscribe(self, path):
        self._require_connection()
        self.daq.subscribe(path)

    def unsubscribe(self, path):
        if self.daq is not None:
            self.daq.unsubscribe(path)

    def poll(self, recording_time_s, timeout_ms):
        """Everything streamed by the subscribed nodes since the last poll, keyed by the
        lower-case node path (``flat`` dictionary)."""
        self._require_connection()
        return self.daq.poll(float(recording_time_s), int(timeout_ms), 0, True)

    def node_exists(self, path):
        self._require_connection()
        try:
            return bool(self.daq.listNodes(path, absolute=True))
        except TypeError:
            try:
                return bool(self.daq.listNodes(path))
            except Exception:
                return False
        except Exception:
            return False

    def list_node_paths(self, path):
        self._require_connection()
        queries = [path, f"{path.rstrip('/')}/*"]
        for query in queries:
            try:
                nodes = self.daq.listNodes(query, absolute=True)
                if nodes:
                    return [str(node) for node in nodes]
            except TypeError:
                try:
                    nodes = self.daq.listNodes(query)
                    if nodes:
                        return [str(node) for node in nodes]
                except Exception:
                    pass
            except Exception:
                pass
        return []

    # ==================================================================
    # LabOne state detection
    # ==================================================================

    def set_channel_route(self, output_index, input_index, demod_index, oscillator_index):
        route = {
            "output_index": int(output_index),
            "input_index": int(input_index),
            "demod_index": int(demod_index),
            "oscillator_index": int(oscillator_index),
        }
        if route["output_index"] not in range(2):
            raise ValueError("Signal output must be 1 or 2.")
        if route["input_index"] not in range(2):
            raise ValueError("Signal input must be 1 or 2.")
        if route["demod_index"] not in range(8):
            raise ValueError("Demodulator must be between 1 and 8.")
        if route["oscillator_index"] not in range(2):
            raise ValueError("Oscillator must be 1 or 2.")
        self.channel_route = route
        return dict(route)

    def read_labone_settings(self, channel_route=None):
        self._require_connection()
        route = dict(self.channel_route)
        route.update(channel_route or {})
        demod_index = int(route.get("demod_index", self._active_demod_index()))
        detected_osc_index = self._safe_int(self._node(f"demods/{demod_index}/oscselect"), 0)
        osc_index = int(route.get("oscillator_index", detected_osc_index))
        detected_input_index = self._safe_int(self._node(f"demods/{demod_index}/adcselect"), None)
        input_index = int(route.get("input_index", detected_input_index if detected_input_index is not None else 0))
        output_index = int(route.get("output_index", self._active_output_index(demod_index, osc_index)))
        amplitude_path = self._amplitude_path(output_index, demod_index, osc_index)
        amplitude_vpk = self._safe_double_path(amplitude_path) if amplitude_path else None
        frequency_hz = self._safe_double(self._node(f"oscs/{osc_index}/freq"))
        data_rate_hz = self._safe_double(self._node(f"demods/{demod_index}/rate"))
        output_on = self._safe_int(self._node(f"sigouts/{output_index}/on"), None)
        input_on = self._safe_int(self._node(f"sigins/{input_index}/on"), None)
        demod_enabled = self._safe_int(self._node(f"demods/{demod_index}/enable"), None)
        amplitude_enable_path = self._node(f"sigouts/{output_index}/enables/{demod_index}")
        amplitude_enabled = (
            self._safe_int(amplitude_enable_path, None)
            if self.node_exists(amplitude_enable_path)
            else None
        )

        settings = {
            "device": self.device,
            "demod_index": demod_index,
            "demod_label": f"Demod {demod_index + 1}",
            "demod_enabled": "" if demod_enabled is None else bool(demod_enabled),
            "oscillator_index": osc_index,
            "oscillator_label": f"Osc {osc_index + 1}",
            "detected_oscillator_index": detected_osc_index,
            "detected_oscillator_label": f"Osc {detected_osc_index + 1}",
            "input_index": input_index,
            "input_label": f"Input {input_index + 1}",
            "detected_input_index": detected_input_index,
            "detected_input_label": (
                "" if detected_input_index is None else f"Input {detected_input_index + 1}"
            ),
            "input_on": "" if input_on is None else bool(input_on),
            "output_index": output_index,
            "output_label": f"Output {output_index + 1}",
            "output_on": "" if output_on is None else bool(output_on),
            "amplitude_enabled": "" if amplitude_enabled is None else bool(amplitude_enabled),
            "amplitude_enable_path": amplitude_enable_path,
            "frequency_hz": frequency_hz,
            "data_rate_hz": data_rate_hz,
            "amplitude_path": amplitude_path,
            "amplitude_vpk": amplitude_vpk,
        }
        return settings

    def _active_demod_index(self):
        enabled = []
        for index in range(8):
            path = self._node(f"demods/{index}/enable")
            if self.node_exists(path):
                try:
                    if self.get_int(path):
                        enabled.append(index)
                except Exception:
                    pass
        if enabled:
            return enabled[0]
        for index in range(8):
            if self.node_exists(self._node(f"demods/{index}/sample")):
                return index
        return 0

    def _active_output_index(self, demod_index, osc_index):
        on_outputs = []
        for index in range(2):
            on_path = self._node(f"sigouts/{index}/on")
            if self.node_exists(on_path):
                try:
                    if self.get_int(on_path):
                        on_outputs.append(index)
                except Exception:
                    pass
        if on_outputs:
            return on_outputs[0]
        for index in range(2):
            if self._amplitude_path(index, demod_index, osc_index):
                return index
        return 0

    def _amplitude_path(self, output_index, demod_index, osc_index=None):
        candidates = [self._node(f"sigouts/{output_index}/amplitudes/{demod_index}")]
        if osc_index is not None and int(osc_index) != int(demod_index):
            candidates.append(self._node(f"sigouts/{output_index}/amplitudes/{osc_index}"))
        for preferred in candidates:
            if self.node_exists(preferred):
                return preferred
        base = self._node(f"sigouts/{output_index}/amplitudes")
        paths = [path for path in self.list_node_paths(base) if "/amplitudes/" in path.lower()]
        if paths:
            return sorted(paths)[0]
        return ""

    def _safe_int(self, path, default):
        try:
            return self.get_int(path)
        except Exception:
            return default

    def _safe_double(self, path):
        try:
            return self.get_double(path)
        except Exception:
            return None

    def _safe_double_path(self, path):
        if not path:
            return None
        try:
            return self.get_double(path)
        except Exception:
            return None

    # ==================================================================
    # Power and sample IO
    # ==================================================================

    def set_output_amplitude_vpk(self, amplitude_vpk, settings=None):
        self._require_connection()
        settings = settings or self.read_labone_settings()
        path = settings.get("amplitude_path")
        if not path:
            raise RuntimeError("No signal-output amplitude node was found in the current LabOne configuration.")
        self.set_double(path, float(amplitude_vpk))
        return path

    def read_demod_sample(self, demod_index=None):
        self._require_connection()
        if demod_index is None:
            demod_index = self._active_demod_index()
        path = self._node(f"demods/{int(demod_index)}/sample")
        sample = self.daq.getSample(path)
        x = self._first_value(sample, "x", 0.0)
        y = self._first_value(sample, "y", 0.0)
        frequency = self._first_value(sample, "frequency", math.nan)
        timestamp = self._first_value(sample, "timestamp", math.nan)
        return {
            "x": x,
            "y": y,
            "r": math.sqrt(x * x + y * y),
            "phase_deg": math.degrees(math.atan2(y, x)),
            "frequency_hz": frequency,
            "timestamp": timestamp,
        }

    # ==================================================================
    # Sweeper trace acquisition
    # ==================================================================

    def run_sweeper_trace(self, stop_event=None, progress_callback=None, trace_callback=None,
                          sweeper_config=None, timeout_s=1800, live_read_interval_s=1.0,
                          channel_route=None):
        self._require_connection()
        settings = self.read_labone_settings(channel_route)
        sweeper_config = dict(sweeper_config or {})
        demod_index = int(settings.get("demod_index", 0))
        sample_path = self._node(f"demods/{demod_index}/sample")
        sweeper = self.daq.sweep()
        latest_trace = None
        try:
            self._configure_sweeper_module(sweeper, settings, sweeper_config)
            sweeper.subscribe(sample_path)
            sweeper.execute()
            start = time.monotonic()
            last_progress = 0.0
            last_read = 0.0
            while not sweeper.finished():
                if stop_event is not None and stop_event.is_set():
                    latest_trace = self._read_sweeper_partial(
                        sweeper, sample_path, settings, trace_callback
                    ) or latest_trace
                    sweeper.finish()
                    if latest_trace:
                        self.last_sweeper_trace = latest_trace
                    raise RuntimeError("LabOne sweeper stopped by user.")
                if time.monotonic() - start > timeout_s:
                    sweeper.finish()
                    raise RuntimeError(f"LabOne sweeper timed out after {timeout_s:g} s.")
                now = time.monotonic()
                if progress_callback and now - last_progress > 1.0:
                    last_progress = now
                    text = "LabOne sweeper running"
                    remaining = self._module_get_value(sweeper, "remainingtime")
                    if remaining is not None:
                        try:
                            value = float(remaining)
                            if not math.isnan(value):
                                text = f"LabOne sweeper remaining: {value:.1f} s"
                        except Exception:
                            pass
                    # VNA-RA: also pass the module's progress (0..1) so the bar moves
                    # during a sweep, not only between sweeps.
                    progress_callback(text, self._sweeper_fraction(sweeper))
                if trace_callback is not None and now - last_read > live_read_interval_s:
                    last_read = now
                    latest_trace = self._read_sweeper_partial(
                        sweeper, sample_path, settings, trace_callback
                    ) or latest_trace
                time.sleep(0.1)
            if trace_callback is not None:
                latest_trace = self._read_sweeper_partial(
                    sweeper, sample_path, settings, trace_callback
                ) or latest_trace
            try:
                data = sweeper.read()
                trace = self._parse_sweeper_data(data, sample_path, settings)
            except Exception:
                if latest_trace:
                    trace = latest_trace
                else:
                    raise
            self.last_sweeper_trace = trace
            return trace
        finally:
            try:
                sweeper.unsubscribe(sample_path)
            except Exception:
                pass
            try:
                sweeper.finish()
            except Exception:
                pass
            try:
                sweeper.clear()
            except Exception:
                pass

    def read_last_sweeper_trace(self):
        if self.last_sweeper_trace is None:
            raise RuntimeError(
                "No sweeper trace is available in this Python session. Run Single Scan in this GUI first; "
                "LabOne UI traces are not shared with this module instance."
            )
        return dict(self.last_sweeper_trace)

    def _read_sweeper_partial(self, sweeper, sample_path, settings, trace_callback):
        try:
            data = sweeper.read()
        except Exception as exc:
            self._record_error(f"Intermediate LabOne sweeper read failed: {exc}")
            return None
        if data is None:
            return None
        if isinstance(data, (dict, list, tuple)) and not data:
            return None
        try:
            trace = self._parse_sweeper_data(data, sample_path, settings)
        except Exception:
            return None
        self.last_sweeper_trace = trace
        if trace_callback is not None:
            try:
                trace_callback(dict(trace))
            except Exception as exc:
                self._record_error(f"Live trace callback failed: {exc}")
        return trace

    def _configure_sweeper_module(self, sweeper, settings, config):
        sweeper.set("device", self.device)
        self._try_module_set(sweeper, "clearhistory", 1)
        self._try_module_set(sweeper, "loopcount", int(config.get("loopcount", 1)))
        self._try_module_set(sweeper, "bandwidthcontrol", int(config.get("bandwidthcontrol", 0)))
        if "bandwidthoverlap" in config:
            self._try_module_set(sweeper, "bandwidthoverlap", int(config["bandwidthoverlap"]))

        osc_index = int(settings.get("oscillator_index", 0))
        gridnode = config.get("gridnode") or self._node(f"oscs/{osc_index}/freq")
        self._try_module_set(sweeper, "gridnode", gridnode)

        for key in ("start", "stop"):
            if key in config and config[key] not in (None, ""):
                self._try_module_set(sweeper, key, float(config[key]))
        if "samplecount" in config and config["samplecount"] not in (None, ""):
            self._try_module_set(sweeper, "samplecount", int(config["samplecount"]))
        if "xmapping" in config and config["xmapping"] not in (None, ""):
            self._try_module_set(sweeper, "xmapping", int(config["xmapping"]))
        if "scan" in config and config["scan"] not in (None, ""):
            self._try_module_set(sweeper, "scan", int(config["scan"]))
        for key in ("settling/time", "settling/inaccuracy", "averaging/tc", "averaging/sample"):
            if key in config and config[key] not in (None, ""):
                self._try_module_set(sweeper, key, float(config[key]))

        settings["sweeper_gridnode"] = self._module_get_value(sweeper, "gridnode") or gridnode
        settings["sweeper_start"] = self._module_get_value(sweeper, "start")
        settings["sweeper_stop"] = self._module_get_value(sweeper, "stop")
        settings["sweeper_samplecount"] = self._module_get_value(sweeper, "samplecount")
        settings["sweeper_xmapping"] = self._module_get_value(sweeper, "xmapping")
        settings["sweeper_scan"] = self._module_get_value(sweeper, "scan")

    def _try_module_set(self, module, key, value):
        try:
            module.set(key, value)
            return True
        except Exception as exc:
            self._record_error(f"Could not set LabOne sweeper {key}: {exc}")
            return False

    def _ensure_sweeper_gridnode(self, sweeper, settings):
        gridnode = self._module_get_value(sweeper, "gridnode")
        if gridnode:
            return
        osc_index = int(settings.get("oscillator_index", 0))
        try:
            sweeper.set("gridnode", self._node(f"oscs/{osc_index}/freq"))
            self._record_error("LabOne sweeper gridnode was empty; using current oscillator frequency as gridnode.")
        except Exception as exc:
            self._record_error(f"Could not set sweeper gridnode fallback: {exc}")

    def _module_get_value(self, module, key):
        try:
            return self._module_value(module.get(key))
        except Exception:
            return None

    @classmethod
    def _sweeper_fraction(cls, sweeper):
        """The sweeper module's ``progress()`` as 0..1, or ``None`` if unavailable."""
        try:
            value = float(cls._module_value(sweeper.progress()))
        except Exception:
            return None
        return min(1.0, max(0.0, value)) if math.isfinite(value) else None

    @classmethod
    def _module_value(cls, value):
        if isinstance(value, dict):
            if len(value) == 1:
                return cls._module_value(next(iter(value.values())))
            for item in value.values():
                result = cls._module_value(item)
                if result is not None:
                    return result
            return None
        if isinstance(value, (list, tuple)):
            if not value:
                return None
            return cls._module_value(value[0])
        try:
            if hasattr(value, "size") and value.size:
                return cls._module_value(value.flat[0])
        except Exception:
            pass
        if isinstance(value, bytes):
            try:
                return value.decode()
            except Exception:
                return value
        return value

    def _parse_sweeper_data(self, data, sample_path, settings):
        records = self._find_sweeper_records(data, sample_path)
        if not records:
            raise RuntimeError("LabOne sweeper returned no demodulator trace data.")
        frequency = []
        grid = []
        x_component = []
        y_component = []
        r_values = []
        phase_values = []
        for record in records:
            frequency.extend(self._vector(record.get("frequency")))
            grid.extend(self._vector(record.get("grid")))
            x_component.extend(self._vector(record.get("x")))
            y_component.extend(self._vector(record.get("y")))
            r_values.extend(self._vector(record.get("r")))
            phase_values.extend(self._vector(record.get("phase")))

        if not r_values and x_component and y_component:
            r_values = [math.sqrt(x * x + y * y) for x, y in zip(x_component, y_component)]
        if not phase_values and x_component and y_component:
            phase_values = [math.degrees(math.atan2(y, x)) for x, y in zip(x_component, y_component)]
        elif phase_values and max((abs(v) for v in phase_values), default=0.0) <= 2.0 * math.pi + 0.01:
            phase_values = [math.degrees(v) for v in phase_values]

        x_axis = frequency or grid or list(range(1, len(r_values) + 1))
        if not x_component:
            x_component = [math.nan] * len(x_axis)
        if not y_component:
            y_component = [math.nan] * len(x_axis)
        if not r_values:
            raise RuntimeError("LabOne sweeper trace did not include amplitude data.")
        if not phase_values:
            phase_values = [math.nan] * len(r_values)

        scan_mode = self._safe_int_value(settings.get("sweeper_scan"), None)
        samplecount = self._safe_int_value(settings.get("sweeper_samplecount"), None)
        n = min(len(x_axis), len(r_values), len(phase_values), len(x_component), len(y_component))
        cleaned = []
        for row in zip(
            x_axis[:n],
            r_values[:n],
            phase_values[:n],
            x_component[:n],
            y_component[:n],
        ):
            x_value, r_value, phase_value, x_raw, y_raw = row
            if self._is_finite_number(x_value) and self._is_finite_number(r_value):
                cleaned.append(row)
        if cleaned:
            if samplecount and len(cleaned) > samplecount:
                cleaned = cleaned[-int(samplecount):]
            x_axis, r_values, phase_values, x_component, y_component = map(list, zip(*cleaned))
            n = len(cleaned)
        else:
            raise RuntimeError("LabOne sweeper trace did not include valid finite frequency/amplitude rows.")
        x_label = "Frequency (Hz)" if frequency else "Sweep X"
        x_header = "Frequency_Hz" if frequency else "Sweep_X"
        return {
            "kind": "sweeper",
            "label": "LabOne Sweeper Trace",
            "x": x_axis[:n],
            "x_label": x_label,
            "x_header": x_header,
            "amplitude_r": r_values[:n],
            "phase_deg": phase_values[:n],
            "x_component": x_component[:n],
            "y_component": y_component[:n],
            "settings": dict(settings),
            "scan_mode": scan_mode,
            "samplecount": samplecount,
        }

    @staticmethod
    def _is_finite_number(value):
        try:
            return math.isfinite(float(value))
        except Exception:
            return False

    @staticmethod
    def _safe_int_value(value, default):
        try:
            return int(float(value))
        except Exception:
            return default

    def _find_sweeper_records(self, data, sample_path):
        records = self._find_records_for_sample_path(data, sample_path)
        if records:
            return records
        return self._records_from_value(data)

    def _find_records_for_sample_path(self, data, sample_path):
        sample_key = sample_path.lower()
        records = []
        if isinstance(data, dict):
            for key, value in data.items():
                key_text = str(key).lower()
                if key_text == sample_key or key_text.endswith(sample_key):
                    records.extend(self._records_from_value(value))
            for value in data.values():
                records.extend(self._find_records_for_sample_path(value, sample_path))
        elif isinstance(data, (list, tuple)):
            for value in data:
                records.extend(self._find_records_for_sample_path(value, sample_path))
        return records

    def _records_from_value(self, value):
        if isinstance(value, dict):
            if ("x" in value and "y" in value) or "r" in value or "frequency" in value:
                return [value]
            records = []
            for item in value.values():
                records.extend(self._records_from_value(item))
            return records
        if isinstance(value, (list, tuple)):
            records = []
            for item in value:
                records.extend(self._records_from_value(item))
            return records
        return []

    @staticmethod
    def _vector(value):
        if value is None:
            return []
        if hasattr(value, "tolist"):
            try:
                value = value.tolist()
            except Exception:
                pass
        if isinstance(value, (list, tuple)):
            if len(value) == 1 and isinstance(value[0], (list, tuple)):
                return ZurichUHF._vector(value[0])
            result = []
            for item in value:
                if hasattr(item, "tolist"):
                    try:
                        item = item.tolist()
                    except Exception:
                        pass
                if isinstance(item, (list, tuple)):
                    result.extend(ZurichUHF._vector(item))
                else:
                    try:
                        result.append(float(item))
                    except Exception:
                        pass
            return result
        try:
            return [float(value)]
        except Exception:
            return []

    @staticmethod
    def _first_value(sample, key, default):
        if key not in sample:
            return default
        value = sample[key]
        try:
            return float(value[0])
        except Exception:
            try:
                return float(value)
            except Exception:
                return default
