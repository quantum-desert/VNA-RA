from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from vna_ra.data import (ALL_S_PARAMS, ChannelReading, SweepData, SweepMetadata, TraceData,
                         data_columns, fmt_e, fmt_g, make_filename, matlab_timestamp,
                         normalize_s_param, parse_ascii_values, read_trace_csv, s_param_ports,
                         write_trace_csv)

TS = datetime(2026, 12, 1, 9, 5, 7, 42000)


class TestParsing:
    def test_comma_separated(self):
        np.testing.assert_allclose(parse_ascii_values("1,2.5,-3e6\n"), [1, 2.5, -3e6])

    def test_whitespace_and_commas(self):
        np.testing.assert_allclose(parse_ascii_values(" 1, 2  3 "), [1, 2, 3])

    def test_empty(self):
        assert parse_ascii_values("  \n").size == 0

    def test_garbage_raises(self):
        with pytest.raises(ValueError):
            parse_ascii_values("1,abc")


class TestTraceData:
    def test_interleaved_to_complex(self):
        t = TraceData.from_interleaved([1e6, 2e6], [1, 2, 3, 4])
        np.testing.assert_allclose(t.s, [1 + 2j, 3 + 4j])
        assert len(t) == 2

    def test_lengths_are_matched(self):
        t = TraceData.from_interleaved([1, 2, 3], [1, 0, 0, 1])  # 3 freqs, 2 points
        assert len(t) == 2 and len(t.s) == 2
        t = TraceData.from_interleaved([1], [1, 0, 0, 1, 5])  # odd-length data
        assert len(t) == 1

    def test_derived_quantities(self):
        t = TraceData.from_interleaved([1, 2, 3], [0.1, 0, 0, 1, -1, 0])
        np.testing.assert_allclose(t.mag_db, [-20, 0, 0], atol=1e-12)
        np.testing.assert_allclose(t.phase_deg, [0, 90, 180], atol=1e-12)
        np.testing.assert_allclose(t.real, [0.1, 0, -1])
        np.testing.assert_allclose(t.imag, [0, 1, 0])

    def test_zero_magnitude_is_minus_inf(self):
        t = TraceData.from_interleaved([1], [0, 0])
        assert t.mag_db[0] == -math.inf


class TestFormatting:
    def test_filename_matches_matlab_pattern(self):
        assert make_filename(TS, 3, 60e6, 67e6) == \
            "ZNB_trace_20261201_090507_042_sweep0003_60000000Hz_to_67000000Hz.csv"

    def test_filename_rounds_frequencies(self):
        assert make_filename(TS, 1, 60_000_000.4, 60_999_999.6).endswith(
            "_60000000Hz_to_61000000Hz.csv")

    def test_matlab_timestamp(self):
        assert matlab_timestamp(TS) == "01-Dec-2026 09:05:07"

    @pytest.mark.parametrize("value, expected", [
        (60e6, "60000000"), (0.0123, "0.0123"), (math.nan, "NaN"),
        (math.inf, "Inf"), (-math.inf, "-Inf"), (61234567.89, "61234567.89")])
    def test_fmt_g(self, value, expected):
        assert fmt_g(value) == expected

    def test_fmt_e(self):
        assert fmt_e(6e7) == "6.000000000000e+07"
        assert fmt_e(math.nan) == "NaN"


class TestSParams:
    def test_all_params(self):
        assert len(ALL_S_PARAMS) == 16
        assert ALL_S_PARAMS[:5] == ("S11", "S12", "S13", "S14", "S21")

    @pytest.mark.parametrize("raw, norm", [("s21", "S21"), (" S44 ", "S44")])
    def test_normalize(self, raw, norm):
        assert normalize_s_param(raw) == norm

    @pytest.mark.parametrize("bad", ["S51", "S0", "S123", "T21", ""])
    def test_normalize_rejects(self, bad):
        with pytest.raises(ValueError):
            normalize_s_param(bad)

    def test_ports(self):
        assert s_param_ports("S31") == (3, 1)


class TestSweepData:
    def test_from_traces_truncates_to_shortest(self):
        a = TraceData(np.arange(3.0), np.ones(3, complex))
        b = TraceData(np.arange(2.0), np.ones(2, complex))
        d = SweepData.from_traces({"S21": a, "S11": b})
        assert d.params == ["S21", "S11"] and len(d) == 2
        assert len(d.trace("S21").s) == 2

    def test_empty_rejected(self):
        with pytest.raises(ValueError):
            SweepData.from_traces({})


class TestCsv:
    def make_meta(self, split: bool) -> SweepMetadata:
        return SweepMetadata(
            timestamp=TS, sweep_index=2, start_hz=60e6, stop_hz=61e6, split_sweep=split,
            overall_start_hz=60e6, overall_stop_hz=67e6, window_hz=1e6,
            readings=[ChannelReading(1, "c1", 0.012, 1500.0, -2.5),
                      ChannelReading(2, "c2")])

    def test_header_layout(self, tmp_path):
        data = SweepData(np.array([60e6, 61e6]),
                         {"S21": np.array([0.1, 0.1j]), "S11": np.array([1.0, -1.0])})
        path = write_trace_csv(tmp_path / "t.csv", data, self.make_meta(split=False))
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[:6] == [
            "Measurement Timestamp: 01-Dec-2026 09:05:07",
            "Sweep Index: 2",
            "Sweep Start Hz: 60000000",
            "Sweep Stop Hz: 61000000",
            "Split Sweep: false",
            "S-Parameters: S21,S11",
        ]
        assert "Bluefors Channel Data:" in lines
        assert "C1 Temperature_K: 0.012" in lines
        assert "C1 Resistance_Ohm: 1500" in lines
        assert "C1 Reactance_Ohm: -2.5" in lines
        assert "C2 Temperature_K: NaN" in lines
        header_idx = lines.index(",".join(data_columns(["S21", "S11"])))
        assert lines[header_idx] == ("Frequency_Hz,S21_Real,S21_Imag,S21_Magnitude_dB,S21_Phase_deg,"
                                     "S11_Real,S11_Imag,S11_Magnitude_dB,S11_Phase_deg")
        assert lines[header_idx + 1] == (
            "6.000000000000e+07,1.000000000000e-01,0.000000000000e+00,-20.000000,0.000000,"
            "1.000000000000e+00,0.000000000000e+00,0.000000,0.000000")
        assert len(lines) == header_idx + 3

    def test_bare_trace_is_written_as_s21(self, tmp_path):
        trace = TraceData.from_interleaved([60e6], [1, 0])
        text = write_trace_csv(tmp_path / "t.csv", trace, self.make_meta(split=False)).read_text()
        assert "S-Parameters: S21\n" in text
        assert "Frequency_Hz,S21_Real," in text

    def test_split_header(self, tmp_path):
        trace = TraceData.from_interleaved([60e6], [1, 0])
        text = write_trace_csv(tmp_path / "t.csv", trace, self.make_meta(split=True)).read_text()
        assert "Split Sweep: true\nOverall Start Hz: 60000000\nOverall Stop Hz: 67000000\n" \
               "Window Hz: 1000000\nS-Parameters: S21\n" in text

    def test_zero_magnitude_row_uses_matlab_spelling(self, tmp_path):
        trace = TraceData(np.array([1e6]), np.array([0j]))
        text = write_trace_csv(tmp_path / "t.csv", trace, self.make_meta(split=False)).read_text()
        assert text.splitlines()[-1].split(",")[3] == "-Inf"

    def test_roundtrip_four_params(self, tmp_path):
        rng = np.random.default_rng(1)
        f = np.linspace(60e6, 67e6, 501)
        params = ["S21", "S11", "S43", "S34"]
        s = {p: rng.standard_normal(501) + 1j * rng.standard_normal(501) for p in params}
        path = write_trace_csv(tmp_path / "t.csv", SweepData(f, s), self.make_meta(split=False))
        loaded = read_trace_csv(path)
        assert loaded.params == params
        assert loaded.header["Sweep Index"] == "2"
        assert loaded.header["S-Parameters"] == "S21,S11,S43,S34"
        assert loaded.header["C1 Temperature_K"] == "0.012"
        np.testing.assert_allclose(loaded.freq_hz, f, rtol=1e-12)
        for p in params:
            t = loaded.trace(p)
            np.testing.assert_allclose(t.s, s[p], rtol=1e-11)
            np.testing.assert_allclose(t.mag_db, TraceData(f, s[p]).mag_db, atol=1e-9)

    def test_reads_legacy_matlab_file(self, tmp_path):
        p = tmp_path / "old.csv"
        p.write_text(
            "Measurement Timestamp: 01-Dec-2025 10:00:00\nSweep Index: 1\n"
            "Sweep Start Hz: 60000000\nSweep Stop Hz: 67000000\nSplit Sweep: false\n\n"
            "Bluefors Channel Data:\n\nC1 Temperature_K: NaN\n\n"
            "Frequency_Hz,Real,Imag,Magnitude_dB,Phase_deg\n"
            "6.0e+07,1.0e-01,0.0e+00,-20.000000,0.000000\n"
            "6.7e+07,0.0e+00,1.0e-01,-20.000000,90.000000\n")
        loaded = read_trace_csv(p)
        assert loaded.params == ["S21"]
        np.testing.assert_allclose(loaded.trace("S21").s, [0.1, 0.1j])
        assert loaded.header["Sweep Index"] == "1"

    def test_read_rejects_non_trace_file(self, tmp_path):
        p = tmp_path / "junk.csv"
        p.write_text("hello\nworld\n")
        with pytest.raises(ValueError):
            read_trace_csv(p)

    def test_read_rejects_column_mismatch(self, tmp_path):
        p = tmp_path / "bad.csv"
        p.write_text("Frequency_Hz,S21_Real,S21_Imag,S21_Magnitude_dB,S21_Phase_deg\n1,2,3\n")
        with pytest.raises(ValueError):
            read_trace_csv(p)
