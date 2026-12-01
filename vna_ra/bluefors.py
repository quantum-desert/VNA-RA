"""Client for Bluefors temperature readings.

Reads temperature, resistance and reactance for channels 1, 2, 5 and 6. Each
value that cannot be read is recorded as NaN instead of aborting the sweep.

Two back ends are supported, chosen from the URL:

* **Temperature controller REST API** (default), e.g. ``http://169.254.253.20:5001``.
  This is the API built into the Bluefors temperature controller (BFTC) itself.
  Each channel is read with one ``POST /channel/historical-data`` request and
  the most recent measurement is used.
* **Bluefors control-software values API**: any URL containing ``/values``, e.g.
  ``http://127.0.0.1:49099/values/``. This is what the MATLAB app used. It only
  works while the Bluefors control software is running on that machine.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable

from . import config
from .data import ChannelReading

log = logging.getLogger(__name__)

#: (device label, channel number) pairs read by the logger.
CHANNELS: tuple[tuple[str, int], ...] = (("c1", 1), ("c2", 2), ("c5", 5), ("c6", 6))

#: ``fetch_json(url, timeout)`` does a GET; ``fetch_json(url, timeout, body)`` POSTs
#: ``body`` as JSON. Both return the decoded JSON response.
FetchJson = Callable[..., Any]

QUANTITIES = ("temperature", "resistance", "reactance")


def _http_get_json(url: str, timeout: float, body: Any = None) -> Any:
    if body is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (local URL)
        return json.loads(resp.read().decode("utf-8"))


def _sanitize(key: str) -> str:
    return re.sub(r"[^0-9A-Za-z]", "_", key)


def _iso_utc(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def is_values_api(base_url: str) -> bool:
    """True for the control-software ``/values/`` API, False for the controller REST API."""
    return "/values" in base_url


def extract_latest_value(payload: Any, key: str) -> float:
    """Pull ``data[<key>].content.latest_value.value`` out of a ``/values/`` response.

    The key is matched after replacing non-alphanumerics by ``_`` (which is what
    MATLAB's ``webread`` did), so ``a.b/c`` and ``a_b_c`` both match.
    """
    data = payload["data"]
    wanted = _sanitize(key)
    entry = next((v for k, v in data.items() if _sanitize(k) == wanted), None)
    if entry is None:
        if len(data) != 1:
            raise KeyError(f"{key!r} not found in response (keys: {list(data)})")
        entry = next(iter(data.values()))
    return float(entry["content"]["latest_value"]["value"])


def extract_latest_measurement(payload: Any, quantities: tuple[str, ...]) -> dict[str, float]:
    """Latest value of each quantity from a controller ``/channel/historical-data`` response.

    Raises if the response reports an error or holds no measurements. A ``null``
    value (e.g. temperature when the resistance is outside the sensor's
    calibration curve, as for the MXC RuOx at room temperature) becomes NaN.
    """
    status = payload.get("status", "OK")
    if status != "OK":
        raise ValueError(f"controller status {status!r}")
    meas = payload["measurements"]
    stamps = meas.get("timestamp") or []
    if not stamps:
        raise ValueError("no recent measurements (is the channel active?)")
    i = max(range(len(stamps)), key=lambda k: stamps[k])
    return {q: math.nan if meas[q][i] is None else float(meas[q][i]) for q in quantities}


class BlueforsClient:
    def __init__(self, base_url: str = config.BLUEFORS_BASE_URL,
                 timeout_s: float = config.BLUEFORS_TIMEOUT_S,
                 fetch_json: FetchJson = _http_get_json,
                 channels: tuple[tuple[str, int], ...] = CHANNELS,
                 lookback_s: float = config.BLUEFORS_LOOKBACK_S,
                 clock: Callable[[], float] = time.time):
        self.values_api = is_values_api(base_url)
        if self.values_api:
            self.base_url = base_url if base_url.endswith("/") else base_url + "/"
        else:
            self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.fetch_json = fetch_json
        self.channels = channels
        self.lookback_s = lookback_s
        self.clock = clock
        self._unreachable = False

    def keys_for(self, device: str, channel: int) -> dict[str, str]:
        """``/values/`` API keys for one channel."""
        return {
            "temperature": f"mapper.heater_mappings_bftc.device.{device}/temperature",
            "resistance": f"driver.bftc.data.channels.channel_{channel}.resistance",
            "reactance": f"driver.bftc.data.channels.channel_{channel}.reactance",
        }

    def _mark_reachable(self) -> None:
        if self._unreachable:
            log.info("Bluefors server reachable again")
            self._unreachable = False

    def _mark_unreachable(self, exc: Exception) -> None:
        if not self._unreachable:
            log.warning("Bluefors server %s unreachable (%s); values recorded as NaN",
                        self.base_url, exc)
        self._unreachable = True

    def _read_channels(self, quantities: tuple[str, ...]) -> list[dict[str, float]]:
        """Read ``quantities`` for every channel; one dict per channel.

        If the server is unreachable the remaining reads are skipped (NaN). That
        is logged once, not on every poll, until the server answers again.
        """
        if self.values_api:
            return self._read_values_api(quantities)
        return self._read_controller(quantities)

    def _read_controller(self, quantities: tuple[str, ...]) -> list[dict[str, float]]:
        url = self.base_url + "/channel/historical-data"
        now = self.clock()
        # The window extends into the future too, so a controller clock that runs
        # ahead of this PC's still returns the newest point.
        start, stop = _iso_utc(now - self.lookback_s), _iso_utc(now + self.lookback_s)
        out = []
        reachable = True
        for _device, channel in self.channels:
            values = {q: math.nan for q in quantities}
            if reachable:
                body = {"channel_nr": channel, "start_time": start, "stop_time": stop,
                        "fields": ["timestamp", *quantities]}
                try:
                    payload = self.fetch_json(url, self.timeout_s, body)
                    self._mark_reachable()
                    values = extract_latest_measurement(payload, quantities)
                except OSError as exc:  # connection refused, timeout, DNS...
                    self._mark_unreachable(exc)
                    reachable = False
                except Exception as exc:  # bad JSON, missing fields, no data
                    log.warning("Bluefors read error for channel %d: %s", channel, exc)
            out.append(values)
        return out

    def _read_values_api(self, quantities: tuple[str, ...]) -> list[dict[str, float]]:
        out = []
        reachable = True
        for device, channel in self.channels:
            keys = self.keys_for(device, channel)
            values: dict[str, float] = {}
            for name in quantities:
                values[name] = math.nan
                if not reachable:
                    continue
                key = keys[name]
                try:
                    payload = self.fetch_json(self.base_url + key, self.timeout_s)
                    values[name] = extract_latest_value(payload, key)
                    self._mark_reachable()
                except OSError as exc:  # connection refused, timeout, DNS...
                    self._mark_unreachable(exc)
                    reachable = False
                except Exception as exc:  # bad JSON, missing keys, non-numeric value
                    log.warning("Bluefors read error for %s: %s", key, exc)
            out.append(values)
        return out

    def read_all(self) -> list[ChannelReading]:
        """Temperature, resistance and reactance of every channel (for the CSV header)."""
        rows = self._read_channels(QUANTITIES)
        return [
            ChannelReading(channel=channel, device=device, temperature_k=v["temperature"],
                           resistance_ohm=v["resistance"], reactance_ohm=v["reactance"])
            for (device, channel), v in zip(self.channels, rows)
        ]

    def read_temperatures(self) -> dict[int, float]:
        """``{channel: temperature in K}`` (NaN where unavailable)."""
        rows = self._read_channels(("temperature",))
        return {channel: v["temperature"] for (_, channel), v in zip(self.channels, rows)}


def nan_readings(channels: tuple[tuple[str, int], ...] = CHANNELS) -> list[ChannelReading]:
    """Readings with every value NaN (used when Bluefors logging is disabled)."""
    return [ChannelReading(channel=ch, device=dev) for dev, ch in channels]
