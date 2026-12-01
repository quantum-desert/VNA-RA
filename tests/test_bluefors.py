from __future__ import annotations

import math
import urllib.error

import pytest

from vna_ra.bluefors import (BlueforsClient, extract_latest_measurement, extract_latest_value,
                             nan_readings)
from vna_ra.simulator import SimulatedBluefors

VALUES_URL = "http://127.0.0.1:49099/values/"
TC_URL = "http://tc:5001"


def payload(key: str, value) -> dict:
    return {"data": {key: {"content": {"latest_value": {"value": value}}}}}


class FakeServer:
    """Answers like the Bluefors API; values are derived from the URL."""

    def __init__(self, fail: set[str] | None = None):
        self.fail = fail or set()
        self.urls: list[str] = []

    def __call__(self, url: str, timeout: float):
        self.urls.append(url)
        key = url.split("/values/", 1)[1]
        if any(f in key for f in self.fail):
            raise ValueError("bad response")
        if key.endswith("/temperature"):
            value = "0.0" + key.split(".device.c")[1][0]  # c1 -> "0.01"
        elif key.endswith(".resistance"):
            value = "1000"
        else:
            value = "-2.5"
        return payload(key.replace("/", "."), value)  # server uses dots in keys


def test_extract_matches_sanitized_keys():
    p = payload("mapper.heater_mappings_bftc.device.c1.temperature", "0.012")
    assert extract_latest_value(p, "mapper.heater_mappings_bftc.device.c1/temperature") == 0.012


def test_extract_falls_back_to_single_entry():
    assert extract_latest_value(payload("something_else", 3), "x.y") == 3.0


def test_extract_missing_key_with_multiple_entries():
    p = {"data": {"a": {}, "b": {}}}
    with pytest.raises(KeyError):
        extract_latest_value(p, "c")


def test_read_all_builds_expected_urls_and_values():
    server = FakeServer()
    readings = BlueforsClient("http://host:1/values", fetch_json=server).read_all()
    assert [r.channel for r in readings] == [1, 2, 5, 6]
    assert [r.temperature_k for r in readings] == [0.01, 0.02, 0.05, 0.06]
    assert all(r.resistance_ohm == 1000 and r.reactance_ohm == -2.5 for r in readings)
    assert server.urls[:3] == [
        "http://host:1/values/mapper.heater_mappings_bftc.device.c1/temperature",
        "http://host:1/values/driver.bftc.data.channels.channel_1.resistance",
        "http://host:1/values/driver.bftc.data.channels.channel_1.reactance",
    ]
    assert len(server.urls) == 12


def test_bad_value_only_affects_that_value():
    server = FakeServer(fail={"channel_5.reactance"})
    readings = BlueforsClient(VALUES_URL, fetch_json=server).read_all()
    c5 = readings[2]
    assert math.isnan(c5.reactance_ohm)
    assert c5.resistance_ohm == 1000 and c5.temperature_k == 0.05
    assert len(server.urls) == 12


def test_unreachable_server_short_circuits():
    calls = []

    def refuse(url, timeout):
        calls.append(url)
        raise urllib.error.URLError("connection refused")

    readings = BlueforsClient(VALUES_URL, fetch_json=refuse).read_all()
    assert len(calls) == 1
    assert len(readings) == 4
    assert all(math.isnan(v) for r in readings
               for v in (r.temperature_k, r.resistance_ohm, r.reactance_ohm))


def test_nan_readings():
    readings = nan_readings()
    assert [r.channel for r in readings] == [1, 2, 5, 6]
    assert all(math.isnan(r.temperature_k) for r in readings)


def test_read_temperatures_only_fetches_temperatures():
    server = FakeServer()
    temps = BlueforsClient(VALUES_URL, fetch_json=server).read_temperatures()
    assert temps == {1: 0.01, 2: 0.02, 5: 0.05, 6: 0.06}
    assert len(server.urls) == 4
    assert all(u.endswith("/temperature") for u in server.urls)


def test_unreachable_warning_logged_once(caplog):
    def refuse(url, timeout):
        raise urllib.error.URLError("connection refused")

    client = BlueforsClient(VALUES_URL, fetch_json=refuse)
    with caplog.at_level("WARNING", logger="vna_ra.bluefors"):
        for _ in range(3):
            assert all(math.isnan(t) for t in client.read_temperatures().values())
    assert sum("unreachable" in r.message for r in caplog.records) == 1


# --- temperature-controller REST API ----------------------------------------

def tc_payload(ch: int, points: list[tuple[float, float]]) -> dict:
    """``points`` are (timestamp, temperature) pairs."""
    return {"channel_nr": ch, "status": "OK", "measurements": {
        "timestamp": [p[0] for p in points],
        "temperature": [p[1] for p in points],
        "resistance": [1000.0 + p[1] for p in points],
        "reactance": [-2.5] * len(points)}}


class FakeController:
    def __init__(self, fail_channels: set[int] | None = None):
        self.fail_channels = fail_channels or set()
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, timeout: float, body: dict | None = None):
        assert body is not None, "controller API must POST"
        self.calls.append((url, body))
        ch = body["channel_nr"]
        if ch in self.fail_channels:
            return {"channel_nr": ch, "status": "OK",
                    "measurements": {f: [] for f in body["fields"]}}
        # newest point deliberately not last
        return tc_payload(ch, [(100.0, 9.0), (300.0, ch / 100), (200.0, 8.0)])


def test_controller_reads_latest_point_per_channel():
    server = FakeController()
    client = BlueforsClient(TC_URL + "/", fetch_json=server, clock=lambda: 1_000_000.0,
                            lookback_s=60)
    readings = client.read_all()
    assert [r.temperature_k for r in readings] == [0.01, 0.02, 0.05, 0.06]
    assert [r.resistance_ohm for r in readings] == [1000.01, 1000.02, 1000.05, 1000.06]
    assert all(r.reactance_ohm == -2.5 for r in readings)
    assert len(server.calls) == 4
    url, body = server.calls[0]
    assert url == "http://tc:5001/channel/historical-data"
    assert body == {"channel_nr": 1, "start_time": "1970-01-12T13:45:40Z",
                    "stop_time": "1970-01-12T13:47:40Z",
                    "fields": ["timestamp", "temperature", "resistance", "reactance"]}


def test_controller_read_temperatures():
    temps = BlueforsClient(TC_URL, fetch_json=FakeController()).read_temperatures()
    assert temps == {1: 0.01, 2: 0.02, 5: 0.05, 6: 0.06}


def test_controller_empty_channel_is_nan_only_for_that_channel():
    readings = BlueforsClient(TC_URL, fetch_json=FakeController(fail_channels={5})).read_all()
    assert math.isnan(readings[2].temperature_k) and math.isnan(readings[2].resistance_ohm)
    assert readings[3].temperature_k == 0.06


def test_controller_unreachable_short_circuits():
    calls = []

    def refuse(url, timeout, body=None):
        calls.append(url)
        raise urllib.error.URLError("timed out")

    readings = BlueforsClient(TC_URL, fetch_json=refuse).read_all()
    assert len(calls) == 1
    assert all(math.isnan(r.temperature_k) for r in readings)


def test_extract_latest_measurement_null_is_nan_for_that_quantity():
    payload = {"status": "OK", "measurements": {
        "timestamp": [1.0], "temperature": [None], "resistance": [1089.0], "reactance": [1.6e5]}}
    v = extract_latest_measurement(payload, ("temperature", "resistance", "reactance"))
    assert math.isnan(v["temperature"])
    assert v["resistance"] == 1089.0 and v["reactance"] == 1.6e5


def test_extract_latest_measurement_rejects_error_status():
    with pytest.raises(ValueError):
        extract_latest_measurement({"status": "ERROR", "measurements": {}}, ("temperature",))


def test_simulator_serves_both_apis():
    for url in (TC_URL, VALUES_URL):
        readings = BlueforsClient(url, fetch_json=SimulatedBluefors(seed=0)).read_all()
        assert all(not math.isnan(v) for r in readings
                   for v in (r.temperature_k, r.resistance_ohm, r.reactance_ohm)), url
