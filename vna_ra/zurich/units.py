"""Units, power lists and file names for the Zurich UHF tab.

Same conventions as the stand-alone ``main_zurich_uhf_power_sweep_Kinetics_segmented_v4``
app: power is converted for a 50 Ω load, step lists include both ends, and
file names are sanitized the same way.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

LOAD_OHM = 50.0
POWER_UNITS = ("dBm", "Vpk", "mVpk")
FREQ_UNITS = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}


def dbm_to_vpk(dbm: float, impedance_ohm: float = LOAD_OHM) -> float:
    """Peak voltage for ``dbm`` into ``impedance_ohm`` (0 dBm -> 0.316 Vpk at 50 Ω)."""
    watts = 10.0 ** ((float(dbm) - 30.0) / 10.0)
    return math.sqrt(watts * impedance_ohm) * math.sqrt(2.0)


def vpk_to_dbm(vpk: float, impedance_ohm: float = LOAD_OHM) -> float:
    vrms = max(float(vpk), 1e-15) / math.sqrt(2.0)
    return 10.0 * math.log10(vrms * vrms / impedance_ohm) + 30.0


def power_to_vpk(value: float, unit: str) -> float:
    """Output amplitude (Vpk) for a power entered in ``unit``."""
    if unit == "dBm":
        return dbm_to_vpk(value)
    scale = {"Vpk": 1.0, "mVpk": 1e-3, "uVpk": 1e-6, "Vrms": math.sqrt(2.0),
             "mVrms": 1e-3 * math.sqrt(2.0), "uVrms": 1e-6 * math.sqrt(2.0)}
    if unit not in scale:
        raise ValueError(f"Unknown power unit {unit!r}")
    return float(value) * scale[unit]


def make_power_values(start: float, stop: float, step: float) -> list[float]:
    """``start`` towards ``stop`` in steps of ``|step|``, both ends included when on the grid.

    Linear in the entered unit (dB steps for dBm). Computed from the index and
    rounded to 1e-9, so there is no ``-29.000000000000004`` drift.
    """
    start, stop, step = float(start), float(stop), abs(float(step))
    if step == 0:
        raise ValueError("Power step cannot be zero.")
    direction = 1.0 if stop >= start else -1.0
    n = int(math.floor(abs(stop - start) / step + 1e-9)) + 1
    return [round(start + direction * k * step, 9) for k in range(n)]


def parse_power_list(text: str) -> list[float]:
    """``"-30, -20, -10"`` -> ``[-30.0, -20.0, -10.0]`` (order kept, duplicates allowed)."""
    values = []
    for item in str(text).split(","):
        item = item.strip()
        if not item:
            raise ValueError("Power list contains an empty value.")
        value = float(item)
        if not math.isfinite(value):
            raise ValueError("Power list values must be finite.")
        values.append(value)
    if not values:
        raise ValueError("Power list is empty.")
    return values


def format_short(value: float) -> str:
    """Compact number for names and labels: ``-30``, ``12.5``, ``0.001``."""
    return f"{round(float(value), 9):.10g}"


def power_text(value: float, unit: str) -> str:
    return f"{format_short(value)}{unit}"


_BAD_CHARS = re.compile(r'[<>:"/\\|?*]')


def sanitize_filename(text: str) -> str:
    text = _BAD_CHARS.sub("_", str(text))
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("._")


def unique_file_path(path: Path) -> Path:
    """``path``, or ``<stem>_001<suffix>`` ... if it exists already."""
    path = Path(path)
    if not path.exists():
        return path
    for k in range(1, 10_000):
        candidate = path.with_name(f"{path.stem}_{k:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(f"No free file name for {path}")
