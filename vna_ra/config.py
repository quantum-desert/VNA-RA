"""Default settings, mirroring the values in the original MATLAB App Designer app."""

from __future__ import annotations

from pathlib import Path

#: VISA resource string of the R&S ZNB20 used in the lab.
DEFAULT_RESOURCE = "USB0::2733::416::102106::0::INSTR"

#: Resource name shown in the GUI when the built-in simulator is selected.
SIMULATED_RESOURCE = "SIM::ZNB20"

#: VNA channel used for all measurements (the MATLAB app used SENS2 / CALC2).
DEFAULT_CHANNEL = 2

#: Timeout used for ordinary SCPI traffic (s).
DEFAULT_IO_TIMEOUT_S = 20.0
#: Timeout used for the large ASCII trace transfers (s).
DATA_TIMEOUT_S = 60.0
#: Short timeout used when probing ``*OPC?`` so the run loop stays responsive (s).
PROBE_TIMEOUT_S = 1.0

#: Period of the sweep state machine tick (s).
FSM_PERIOD_S = 0.25

#: Bluefors readings. Default: the temperature controller's own REST API (port 5001).
#: A URL containing "/values" (e.g. "http://127.0.0.1:49099/values/") uses the
#: Bluefors control-software API instead, as the MATLAB app did.
BLUEFORS_BASE_URL = "http://169.254.253.20:5001"
BLUEFORS_TIMEOUT_S = 2.0
#: How far back (and ahead, for clock skew) to look for a channel's latest
#: measurement on the controller (s).
BLUEFORS_LOOKBACK_S = 900.0

#: Display names of the Bluefors thermometer channels (standard BF wiring;
#: edit to match your fridge).
FLANGE_LABELS = {1: "50K flange", 2: "4K flange", 5: "Still", 6: "MXC"}
#: Temperature plot: polling period (s) and the allowed Y-axis range (K).
TEMPERATURE_POLL_S = 10.0
TEMPERATURE_MIN_K = 1e-3
TEMPERATURE_MAX_K = 310.0

# Sweep defaults (same as the MATLAB GUI).
DEFAULT_START_MHZ = 60.0
DEFAULT_STOP_MHZ = 67.0
DEFAULT_RBW_HZ = 200.0
DEFAULT_POWER_DBM = -30.0
DEFAULT_POINTS = 100_000
DEFAULT_RUNTIME_HR = 22.0
DEFAULT_WINDOW_MHZ = 7.0

# Power-sweep mode: the source power is stepped from start to stop and every level is swept.
DEFAULT_POWER_START_DBM = -40.0
DEFAULT_POWER_STOP_DBM = -10.0
DEFAULT_POWER_STEP_DBM = 5.0
DEFAULT_SWEEPS_PER_POWER = 1
#: Source power range accepted by the GUI and the settings check (dBm).
POWER_MIN_DBM = -150.0
POWER_MAX_DBM = 30.0
#: Refuse power sweeps with more levels than this (most likely a typo in the step).
MAX_POWER_LEVELS = 1000

#: Project root (the folder that contains the ``vna_ra`` package).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Data folder. The MATLAB app wrote to ``../VNA_data`` relative to the app folder.
DEFAULT_DATA_DIR = PROJECT_ROOT.parent / "VNA_data"

#: Application log (rotated at 2 MB, 3 old copies kept).
LOG_FILE = PROJECT_ROOT / "logs" / "vna_ra.log"

STARTUP_WARNING = "Check for Windows auto-update BEFORE starting collection!"
