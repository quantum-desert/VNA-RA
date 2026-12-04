"""Number-entry widgets: auto-scaling frequency units and scientific-notation counts."""

from __future__ import annotations

import pytest

pytest.importorskip("pytestqt")

from PySide6.QtCore import Qt  # noqa: E402

from vna_ra.gui.widgets import (CountBox, FrequencyBox, format_frequency,  # noqa: E402
                                frequency_unit, parse_frequency)

pytestmark = pytest.mark.gui


def type_into(qtbot, box, text):
    box.lineEdit().selectAll()
    qtbot.keyClicks(box, text)
    qtbot.keyClick(box, Qt.Key_Return)
    return box.text()


@pytest.mark.parametrize("hz, expected", [
    (60e6, "60 MHz"), (500e3, "500 kHz"), (1.5e9, "1.5 GHz"), (999.5, "999.5 Hz"),
    (0.25, "0.25 Hz"), (2.5e12, "2500 GHz"), (61.234567e6, "61.234567 MHz"),
    (1e6, "1 MHz"), (0.0, "0 MHz"), (499.99999999997e3, "500 kHz"),
])
def test_format_frequency(hz, expected):
    assert format_frequency(hz) == expected


@pytest.mark.parametrize("text, unit, hz", [
    ("60", "MHz", 60e6), ("500 kHz", "MHz", 500e3), ("7k", "MHz", 7e3), ("2G", "Hz", 2e9),
    ("1.2e9 Hz", "MHz", 1.2e9), (" 3.5 mhz ", "Hz", 3.5e6), ("1e3", "kHz", 1e6),
])
def test_parse_frequency(text, unit, hz):
    assert parse_frequency(text, unit) == pytest.approx(hz)


@pytest.mark.parametrize("text", ["", "abc", "5 THz", "1..2"])
def test_parse_frequency_rejects(text):
    with pytest.raises(ValueError):
        parse_frequency(text)


def test_frequency_unit_bounds():
    assert frequency_unit(1e3)[0] == "kHz"
    assert frequency_unit(999.999)[0] == "Hz"
    assert frequency_unit(-5e6)[0] == "MHz"
    assert frequency_unit(0, "kHz")[0] == "kHz"


def test_frequency_box_rescales_unit(qtbot):
    box = FrequencyBox(60.0, 0, 1e5, "MHz")
    qtbot.addWidget(box)
    box.show()
    assert box.text() == "60 MHz"
    assert type_into(qtbot, box, "0.5") == "500 kHz" and box.value() == 0.5
    # a bare number is read in the unit on screen (kHz now)
    assert type_into(qtbot, box, "250") == "250 kHz" and box.value() == 0.25
    assert type_into(qtbot, box, "1500") == "1.5 MHz"
    assert type_into(qtbot, box, "2.5e3") == "2.5 GHz" and box.value() == 2500
    assert type_into(qtbot, box, "61.5 MHz") == "61.5 MHz" and box.value_hz() == 61.5e6


def test_frequency_box_rejects_and_clamps(qtbot):
    box = FrequencyBox(60.0, 0, 1e5, "MHz")
    qtbot.addWidget(box)
    box.show()
    type_into(qtbot, box, "abc")  # letters that can't form a frequency are refused
    assert box.value() == 60
    assert type_into(qtbot, box, "200000") == "100 GHz"  # clamped to the maximum


def test_frequency_box_base_hz(qtbot):
    box = FrequencyBox(200, 0, 1e7, "Hz")
    qtbot.addWidget(box)
    box.show()
    assert box.text() == "200 Hz"
    assert type_into(qtbot, box, "1500") == "1.5 kHz" and box.value() == 1500
    box.set_value_hz(10e3)
    assert box.text() == "10 kHz" and box.value() == 10e3


def test_frequency_box_set_value_keeps_precision(qtbot):
    box = FrequencyBox(0, 0, 1e5, "MHz")
    qtbot.addWidget(box)
    box.setValue(61.234567891)
    assert box.value_hz() == pytest.approx(61_234_567.891, abs=1e-3)


@pytest.mark.parametrize("text, value", [("1e5", 100000), ("2.5E4", 25000), ("51", 51),
                                         ("1.2e3", 1200)])
def test_count_box_scientific_notation(qtbot, text, value):
    box = CountBox(100, 1, 1_000_001)
    qtbot.addWidget(box)
    box.show()
    assert type_into(qtbot, box, text) == str(value)
    assert box.value() == value


def test_count_box_clamps(qtbot):
    box = CountBox(100, 1, 1_000_001)
    qtbot.addWidget(box)
    box.show()
    assert type_into(qtbot, box, "3e6") == "1000001"
