from __future__ import annotations

import numpy as np
import pytest

from vna_ra.instrument import CompletionMode, TransportTimeout, ZNB
from vna_ra.simulator import SimulatedZNB


class RecordingTransport:
    """Minimal scripted transport: records writes, answers queries from a dict."""

    def __init__(self, replies: dict[str, list[str] | str] | None = None):
        self.replies = replies or {}
        self.timeout_s = 20.0
        self.log: list[tuple[str, str, float]] = []
        self.closed = False

    def write(self, command: str) -> None:
        self.log.append(("w", command, self.timeout_s))

    def query(self, command: str) -> str:
        self.log.append(("q", command, self.timeout_s))
        reply = self.replies[command]
        if isinstance(reply, list):
            reply = reply.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def close(self) -> None:
        self.closed = True

    @property
    def writes(self) -> list[str]:
        return [c for kind, c, _ in self.log if kind == "w"]


def test_identify_strips_whitespace():
    t = RecordingTransport({"*IDN?": "R&S,ZNB20,123,1.0\n"})
    assert ZNB(t).identify() == "R&S,ZNB20,123,1.0"


def test_configure_sweep_commands_full_precision():
    t = RecordingTransport()
    ZNB(t, channel=2).configure_sweep(61_234_567.5, 67e6, 100000.0, 200)
    assert t.writes == [
        "SENS2:FREQ:STAR 61234567.5",  # MATLAB's %g would have sent 6.12346e+07
        "SENS2:FREQ:STOP 67000000",
        "SENS2:SWE:POIN 100000",
        "SENS2:BAND 200",
        "SENS2:SWE:COUN 1",  # one trigger = one sweep, whatever the front panel says
    ]


@pytest.mark.parametrize("rbw", [None, 0, -5, float("nan")])
def test_configure_sweep_skips_invalid_bandwidth(rbw):
    t = RecordingTransport()
    ZNB(t).configure_sweep(1e6, 2e6, 11, rbw)
    assert not any("BAND" in c for c in t.writes)


def test_set_power():
    t = RecordingTransport()
    ZNB(t, channel=2).set_power(-30)
    assert t.writes == ["SOUR2:POW -30"]


def test_esr_mode_trigger_and_poll():
    t = RecordingTransport({"*ESR?": ["0", "0", "1"]})
    vna = ZNB(t, completion_mode="esr")
    vna.start_single_sweep()
    assert t.writes == ["*CLS", "INIT2:CONT OFF", "INIT2:IMM;*OPC"]
    assert [vna.sweep_complete() for _ in range(3)] == [False, False, True]


def test_esr_mode_ignores_other_bits():
    t = RecordingTransport({"*ESR?": ["32", "33"]})  # 32 = command error bit
    vna = ZNB(t)
    assert vna.sweep_complete() is False
    assert vna.sweep_complete() is True


def test_opc_mode_uses_probe_timeout_and_restores_it():
    t = RecordingTransport({"*OPC?": [TransportTimeout("busy"), "1\n"]})
    vna = ZNB(t, completion_mode=CompletionMode.OPC_QUERY, probe_timeout_s=1.0)
    vna.start_single_sweep()
    assert t.writes == ["INIT2:CONT OFF", "INIT2:IMM"]
    assert vna.sweep_complete() is False
    assert vna.sweep_complete() is True
    assert [timeout for kind, c, timeout in t.log if c == "*OPC?"] == [1.0, 1.0]
    assert t.timeout_s == 20.0


def test_read_trace_uses_data_timeout_and_parses():
    t = RecordingTransport({
        "CALC2:DATA:STIM?": "1e6,2e6\n",
        "CALC2:DATA? SDAT": "0.1,0,0,0.1\n",
    })
    trace = ZNB(t, data_timeout_s=60).read_trace()
    assert t.log[0] == ("w", "FORM:DATA ASC", 60)
    assert all(timeout == 60 for _, _, timeout in t.log)
    assert t.timeout_s == 20.0
    np.testing.assert_allclose(trace.freq_hz, [1e6, 2e6])
    np.testing.assert_allclose(trace.s, [0.1, 0.1j])


def test_timeout_restored_after_error():
    t = RecordingTransport({"CALC2:DATA:STIM?": RuntimeError("bus error")})
    with pytest.raises(RuntimeError):
        ZNB(t).read_trace()
    assert t.timeout_s == 20.0


def test_close():
    t = RecordingTransport()
    ZNB(t).close()
    assert t.closed


# ---------------------------------------------------------------- against the simulator
@pytest.mark.parametrize("mode", list(CompletionMode))
def test_full_sweep_against_simulator(mode, clock):
    sim = SimulatedZNB(max_sweep_time_s=1.0, seed=0, clock=clock)
    vna = ZNB(sim, completion_mode=mode)
    vna.configure_sweep(60e6, 61e6, 101, 50)  # 101 pts / 50 Hz -> capped at 1 s
    vna.start_single_sweep()
    assert vna.sweep_complete() is False
    clock.advance(0.5)
    assert vna.sweep_complete() is False
    clock.advance(0.6)
    assert vna.sweep_complete() is True
    trace = vna.read_trace()
    assert len(trace) == 101
    assert trace.freq_hz[0] == 60e6 and trace.freq_hz[-1] == 61e6
    assert np.all(np.isfinite(trace.mag_db))


# ---------------------------------------------------------------- multi-trace support
def test_port_count():
    t = RecordingTransport({"INST:PORT:COUN?": "4\n"})
    vna = ZNB(t)
    assert vna.port_count() == 4 and vna.ports == 4
    assert t.timeout_s == 20.0


def test_port_count_failure_returns_none():
    t = RecordingTransport({"INST:PORT:COUN?": TransportTimeout("no answer")})
    assert ZNB(t).port_count() is None


def test_trace_catalog_parsing():
    t = RecordingTransport({"CALC2:PAR:CAT?": "'Trc1,S21,Trc2,s11'\n"})
    assert ZNB(t).trace_catalog() == {"Trc1": "S21", "Trc2": "S11"}


def test_trace_catalog_empty():
    t = RecordingTransport({"CALC2:PAR:CAT?": "''\n"})
    assert ZNB(t).trace_catalog() == {}


def test_prepare_traces_reuses_and_creates():
    t = RecordingTransport({"CALC2:PAR:CAT?": "'Trc1,S21,VNARA_Ch2_S31,S41'"})
    traces = ZNB(t).prepare_traces(["s11", "S21", "S31"])
    assert traces == {"S11": "VNARA_Ch2_S11", "S21": "Trc1", "S31": "VNARA_Ch2_S31"}
    assert t.writes == [
        "CALC2:PAR:SDEF 'VNARA_Ch2_S11','S11'",
        "CALC2:PAR:MEAS 'VNARA_Ch2_S31','S31'",  # our old trace re-pointed, not duplicated
    ]


def test_prepare_traces_checks_port_count():
    t = RecordingTransport({"CALC2:PAR:CAT?": "'Trc1,S21'"})
    vna = ZNB(t)
    vna.ports = 2
    with pytest.raises(ValueError, match="2"):
        vna.prepare_traces(["S31"])
    assert t.writes == []


def test_read_sweep_selects_each_trace():
    t = RecordingTransport({
        "CALC2:DATA:STIM?": "1e6,2e6",
        "CALC2:DATA? SDAT": ["1,0,0,1", "0.5,0,0,0.5"],
    })
    data = ZNB(t).read_sweep({"S21": "Trc1", "S11": "VNARA_Ch2_S11"})
    assert t.writes == ["FORM:DATA ASC", "CALC2:PAR:SEL 'Trc1'", "CALC2:PAR:SEL 'VNARA_Ch2_S11'"]
    assert [c for k, c, _ in t.log if k == "q"].count("CALC2:DATA:STIM?") == 1
    assert data.params == ["S21", "S11"]
    np.testing.assert_allclose(data.s["S21"], [1, 1j])
    np.testing.assert_allclose(data.s["S11"], [0.5, 0.5j])
    assert t.timeout_s == 20.0


def test_all_16_params_against_simulator(clock):
    from vna_ra.data import ALL_S_PARAMS

    sim = SimulatedZNB(max_sweep_time_s=0, seed=0, clock=clock)
    vna = ZNB(sim)
    assert vna.port_count() == 4
    vna.configure_sweep(60e6, 67e6, 21)
    traces = vna.prepare_traces(list(ALL_S_PARAMS))
    data = vna.read_sweep(traces)
    assert data.params == list(ALL_S_PARAMS)
    assert all(len(v) == 21 for v in data.s.values())
    # Reflection near 0 dB, transmission near -20 dB in the simulator.
    assert data.trace("S11").mag_db.max() > -3
    assert data.trace("S21").mag_db.max() < -15
