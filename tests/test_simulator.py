from __future__ import annotations

import numpy as np
import pytest

from vna_ra.data import parse_ascii_values
from vna_ra.instrument import TransportTimeout
from vna_ra.simulator import SimulatedZNB


def test_settings_are_applied(sim):
    sim.write("SENS2:FREQ:STAR 1e6")
    sim.write("sens2:freq:stop 2E6")
    sim.write("SENS2:SWE:POIN 11")
    sim.write("SENS2:BAND 1000")
    sim.write("SOUR2:POW -30")
    sim.write("INIT2:CONT OFF")
    assert (sim.start_hz, sim.stop_hz, sim.points, sim.bandwidth_hz, sim.power_dbm) == \
        (1e6, 2e6, 11, 1000, -30)
    assert sim.continuous is False


def test_compound_commands_are_split(sim):
    sim.write("INIT2:IMM;*OPC")
    assert sim.log[-2:] == ["INIT2:IMM", "*OPC"]


def test_sweep_timing_and_opc_query(sim, clock):
    sim.write("SENS2:SWE:POIN 100")
    sim.write("SENS2:BAND 200")  # 0.5 s
    sim.write("INIT2:IMM")
    with pytest.raises(TransportTimeout):
        sim.query("*OPC?")
    clock.advance(0.5)
    assert sim.query("*OPC?").strip() == "1"


def test_esr_reports_opc_once(sim, clock):
    sim.write("*CLS")
    sim.write("INIT2:IMM;*OPC")
    assert sim.query("*ESR?").strip() == "0"
    clock.advance(10)
    assert sim.query("*ESR?").strip() == "1"
    assert sim.query("*ESR?").strip() == "0"  # reading clears the register


def test_trace_data_shapes(sim):
    sim.write("SENS2:SWE:POIN 51")
    f = parse_ascii_values(sim.query("CALC2:DATA:STIM?"))
    y = parse_ascii_values(sim.query("CALC2:DATA? SDAT"))
    assert f.shape == (51,) and y.shape == (102,)


def test_resonances_show_up_as_dips():
    sim = SimulatedZNB(seed=0, resonances_mhz=(63.5,))
    sim.write("SENS2:FREQ:STAR 63e6")
    sim.write("SENS2:FREQ:STOP 64e6")
    sim.write("SENS2:SWE:POIN 1001")
    f = sim.frequencies()
    mag = np.abs(sim.s21())
    assert abs(f[np.argmin(mag)] - 63.5e6) < 5e3


def test_unknown_command_raises(sim):
    with pytest.raises(ValueError):
        sim.write("SYST:FOO 1")
    with pytest.raises(ValueError):
        sim.query("SYST:FOO?")


def test_closed_instrument_raises(sim):
    sim.close()
    with pytest.raises(ConnectionError):
        sim.query("*IDN?")


def test_trace_catalog_and_definition(sim):
    assert sim.query("CALC2:PAR:CAT?").strip() == "'Trc1,S21'"
    sim.write("CALC2:PAR:SDEF 'Foo','s31'")
    assert sim.query("CALC2:PAR:CAT?").strip() == "'Trc1,S21,Foo,S31'"
    sim.write("CALC2:PAR:MEAS 'foo','S44'")
    assert sim.traces["Foo"] == "S44"
    sim.write("CALC2:PAR:SEL 'FOO'")
    assert sim.active_trace == "Foo"
    sim.write("CALC2:PAR:DEL 'Foo'")
    assert "Foo" not in sim.traces


def test_trace_errors(sim):
    with pytest.raises(ValueError):
        sim.write("CALC2:PAR:SDEF 'Trc1','S11'")  # duplicate name
    with pytest.raises(ValueError):
        sim.write("CALC2:PAR:SEL 'Nope'")


def test_port_limit():
    sim = SimulatedZNB(ports=2)
    assert sim.query("INST:PORT:COUN?").strip() == "2"
    with pytest.raises(ValueError):
        sim.write("CALC2:PAR:SDEF 'X','S31'")


def test_selected_trace_determines_data(sim):
    sim.write("SENS2:SWE:POIN 11")
    sim.write("CALC2:PAR:SDEF 'R','S11'")
    sim.write("CALC2:PAR:SEL 'R'")
    y = parse_ascii_values(sim.query("CALC2:DATA? SDAT"))
    mag = np.abs(y[0::2] + 1j * y[1::2])
    assert mag.max() > 0.7  # reflection, not the -20 dB transmission baseline


def test_simulated_bluefors():
    from vna_ra.bluefors import BlueforsClient
    from vna_ra.simulator import SimulatedBluefors

    client = BlueforsClient(fetch_json=SimulatedBluefors(clock=lambda: 0.0, seed=0))
    temps = client.read_temperatures()
    assert set(temps) == {1, 2, 5, 6}
    assert 40 < temps[1] < 50 and 0.01 < temps[6] < 0.015
    readings = client.read_all()
    assert all(r.resistance_ohm > 0 for r in readings)
