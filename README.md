<img src="vna_ra/gui/assets/logo.png" alt="VNA-RA logo" width="96" align="right">

# VNA-RA — ZNB sweep logger

This is a Python / PySide6 port of the MATLAB App Designer app `VNA_control_converted(_update).mlapp`.
It drives a Rohde & Schwarz ZNB20 network analyzer and sweeps up to four S-parameters (any S*ij*, *i, j* = 1–4)
over and over. Every sweep is saved to CSV together with Bluefors temperature-controller readings, and the flange
temperatures are plotted live.

## Quick start (Windows)

| Command              | What it does                                                    |
|----------------------|-----------------------------------------------------------------|
| `vna.bat`            | Starts the GUI for the real instrument (no console window)      |
| `vna.bat console`    | Same, but attached to a console that shows the log live         |
| `vna.bat sim`        | Starts the GUI with the built-in ZNB simulator (no hardware)    |
| `vna.bat test`       | Runs the test-suite (extra arguments go to pytest)              |
| `run_tests.bat`      | Same as `vna.bat test`; keeps the window open if double-clicked |
| `vna.bat setup`      | Only creates the venv and installs the dependencies             |
| `vna.bat zurich-setup` | Also installs the LabOne API, for the Zurich UHF tab on hardware |

The first run creates a virtual environment in `.venv` with Python 3.10 or newer, found through the `py` launcher or
`python` on PATH, and installs `requirements.txt`. Running the tests also installs `requirements-dev.txt`. Each
requirements file is installed again whenever it changes.

The LabOne API (`zhinst-core`, in `requirements-zurich.txt`) is optional and is only installed by
`vna.bat zurich-setup`. Its version must match the LabOne software on the PC (26.01 → `zhinst-core` 26.1.x). The
ZNB tab, simulator mode and the tests don't need it.

Any other options go to the app, for example `vna.bat --resource "USB0::0x0AAD::0x01A0::102106::INSTR" --data-dir D:\VNA_data`.
Run `vna.bat --help` to list them all. The app logs to `logs\vna_ra.log` (rotated at 2 MB); look there first
if something goes wrong.

### VISA

PyVISA uses the VISA library already installed on the machine (NI-VISA, R&S VISA or Keysight IO Libraries), the same
library MATLAB's `visadev` uses. If none is found, it falls back to the pure-Python `pyvisa-py` backend. The **Scan**
button lists the instruments it can see.

## Using the app

1. **Connect.** The status lamp turns green, and the instrument's `*IDN?` string and port count appear.
2. **Pick S-parameters** in the 4×4 grid (row *i* = receive port, column *j* = drive port). You can pick up to 4.
   Each one gets its own plot panel, in the order you clicked them: 1 panel, 2 side by side, or a 2×2 grid. The
   panels zoom and pan together along the frequency axis. Parameters that need more ports than the analyzer has are
   disabled.

   Channel 2 traces that already measure a chosen parameter (such as the default `Trc1` = S21) are reused. For the
   others the app creates traces named `VNARA_Ch2_<Sij>` with `CALC2:PAR:SDEF`. Those traces aren't added to a
   diagram on the instrument's screen.
3. Set the sweep: start/stop, RBW, number of points, and either of the modes below.
   * The frequency fields pick their unit to fit the value. A bare number is read in the unit shown. Below 1 the
     field switches to the next smaller unit (`0.5` in a MHz field becomes `500 kHz`); 1000 or more switches to
     the next larger one (`1500` becomes `1.5 GHz`). You can also type the unit: `250 kHz`, `5.2M`, `2 GHz`.
   * *Points* accepts scientific notation: `1e5` is 100000, `2.5e3` is 2500.

   The modes:
   * **Timed mode:** the full span is swept over and over until *Runtime (hr)* has passed.
   * **Split sweep:** the span is cut into *Window (MHz)* pieces. Each piece is swept once, and the runtime is
     ignored.
4. **Start.** Each sweep is saved as one file,
   `ZNB_trace_<yyyymmdd_HHMMSS_FFF>_sweep<NNNN>_<start>Hz_to_<stop>Hz.csv`, in the data folder. The file holds all
   the selected S-parameters. By default the folder is `..\VNA_data` next to this repo, as before, and it is
   created automatically.
5. **Stop** ends the run after the current step finishes.

Pick the **Mode** at the top of the *Sweep* card while no run is going:

* **Repeat** is the normal mode described above: sweep over and over at one power.
* **Single** takes one sweep at the *Power* setting, saves it, and stops. With split sweep it makes one pass over
  the windows. The runtime and infinity mode are ignored.
* **Power sweep** steps the power (below).

You can stop a run, switch the mode, run again, and switch back.

Double-click a file under *Collected files* to plot it again; its own S-parameters get the panels. *Messages* shows
the current sweep and an activity log.

The **VNA sweep** plots and the **Flange temperatures** plot share one area, and only one is open at a time. Click a
header (or press **Ctrl+1** / **Ctrl+2**) to switch; clicking the open header collapses it and opens the other. A
collapsed section keeps a one-line summary in its header (the latest sweep, or the four latest temperatures). Sweeps
and temperature polling keep running whichever one is open.

### Power sweep

In **Power sweep** mode the *Power* row is replaced by *Power start*, *Power stop*, *Power step* and
*Sweeps / level*. The run sets the source power (`SOUR2:POW`) to the start level, then sweeps and saves the
selected S-parameters over the same span, points and RBW as normal mode. With split sweep it does every window.
It repeats that *Sweeps / level* times, steps the power, and goes on until the last level.

* The sweep goes up or down, from start towards stop, and the sign of the step doesn't matter. Stop is the last
  level when the steps land on it; otherwise the last level is the one just short of it (−30 to 0 in steps of
  7 gives −30, −23, −16, −9, −2). The line under the fields previews the levels and the total number of sweeps.
* The runtime is ignored. *Remaining* counts the sweeps still to do.
* With **∞ Infinity mode** the power sweep starts over at the start level until you press **Stop**.
* The source power the instrument had before the run is read first. It is set back when the run ends, whether it
  finished, was stopped, or failed, so a later fixed-power run without *Power* ticked behaves as before.
* File names get the level appended: `..._60000000Hz_to_67000000Hz_-35dBm.csv`. Each CSV header gets
  `Source Power dBm`, `Power Sweep: true` and `Power Step: 2 of 7`.

### Flange temperatures

The *Flange temperatures* plot shows the 50K flange, 4K flange, Still and MXC (Bluefors channels 1, 2, 5 and 6)
against wall-clock time, all on one plot:

* Tick or untick a channel to show or hide it. Each checkbox also shows that channel's latest reading.
* **Log scale** switches the Y axis between logarithmic and linear.
* **Y from / to** sets the range anywhere between 1 mK and 310 K. **Auto range** fits the range to the data instead.
* **Live, every N s** polls the Bluefors source in the background (10 s by default), whether or not a run is
  going. **Clear** empties the plot.

The channel names live in `FLANGE_LABELS` in `vna_ra/config.py`. In simulator mode the temperatures are simulated
too.

## Zurich UHF tab

The second tab, **Zurich UHF · lock-in**, runs the segmented power / kinetics sweeps of the stand-alone
`main_zurich_uhf_power_sweep_Kinetics_segmented_v4` app with the LabOne sweeper module. It uses the same driver.
The two tabs are independent, and a ZNB run and a UHF run can go at the same time.

1. **Connect.** Set the LabOne host and port (`localhost:8004`), and pick the device or leave it on *Auto*. **Find**
   lists the devices LabOne can see. Tick *Simulate LabOne + UHF* to try the tab without hardware; `vna.bat sim`
   ticks it for you. Without `zhinst-core` installed, the tab says to run `vna.bat zurich-setup`. The first time
   the tab is opened it searches for devices once, like the stand-alone app did at start.
   * **Read LabOne** runs *Read / verify* for every route at once and logs what LabOne has set.
   * **Read trace** fetches the last sweeper trace of this session (also what a stopped sweep leaves behind), plots
     it, and lets **Save CSV** save it with `Module = Read Trace` in the metadata.
2. **Routes.** *Sweep 1* (default Output 1, Input 1, Demod 4, Osc 1) is always on. *Sweep 2* (Output 2, Input 2,
   Demod 8, Osc 2) is optional and runs in parallel with Sweep 1. **Read / verify** shows what LabOne has for the
   route: demod enabled, input, oscillator, rate, amplitude and output state. Two routes can't share an output, a
   demodulator or an oscillator. Sharing an input only gives a warning. Each route has its own optional *Folder*
   (empty = `<Save folder>\Sweep<n>_Data`) and *File text*, added to that route's file names after the tab-wide
   *File text*. Two routes pointed at the same folder give a warning; the files still differ by `Sweep<n>`.
3. **Segments.** Each route has 20 rows. Tick *Use* and set *F start*, *F stop* and *Points*. Each row is swept in
   turn with *Gap* seconds between rows. Frequencies scale their unit like the ZNB fields; a bare number is read in
   the route's *Unit*. *P mode* = **Step** uses *P start / stop / step* (both ends included). **List** uses a
   comma-separated *P list*. Without **Power sweep**, each row is measured once at its first power. *P unit* is
   dBm (50 Ω), Vpk or mVpk.
4. **Mode.**
   * **Single** sweeps every row once and saves it.
   * **Repeat** sweeps every row over and over until **Stop**, numbering the files `continuous_0001`, `0002`, ...
   * **Kinetics** measures for *Dwell* seconds, then waits *Wait* seconds, and repeats that cycle. It stops after
     *Stop after N cycles* or when you press **Stop**. A sweep still going when the dwell ends is cut short and saved
     as `_incomplete`. *Repeat spectra* keeps taking spectra until the dwell ends, numbered `_001`, `_002`, ...
5. **Start.** The *Status* column follows each row: Awaiting, Running, Completed, Incomplete or Stopped. The plot
   shows amplitude and phase. With a power sweep each power gets its own colour; the forward sweep is drawn solid
   and the backward one dashed.

Files go to `<Save folder>\Sweep1_Data` (and `Sweep2_Data`). The default save folder is `UHF_data` next to the ZNB
data folder. They are named
`<yyyymmdd-HHMMSS>_Sweep<n>_<F|R|B>_<power>_<file text>_<single|continuous_NNNN|NNNN>.csv`. The layout is the
stand-alone app's: a `# Metadata` block, then `Option<n>_Frequency_Hz`, `_Forward_Amplitude_R`,
`_Forward_Phase_deg`, `_Backward_Amplitude_R` and `_Backward_Phase_deg` for each row. With **Power sweep** each row
gets its own file in `Option01\`, `Option02\`, ..., with one column group per power
(`Option01_P003_-20dBm_Frequency_Hz`, ...). *Log file next to each CSV* writes the run log as `<name>_log.txt`.
Besides the original's rows, the metadata has every segment row as entered (`Option <n> enabled`, `start`, `stop`,
`points`, `P Start` / `P Stop` / `P Step` / `P List`, all 20, used or not) and the plot settings.

**Plots during sweep.** Tick *Save plots during sweep (PNG per segment)* (off by default) to get one PNG per
segment and power, written in the route's data folder as each one finishes, to look at results without any
processing. Amplitude (in the plot's *Amplitude* mode: linear, log or dB) is drawn above phase, forward solid and
backward dashed, titled with the time, *Data taken by*, the sweep, power and option. The names follow the
stand-alone app:
`<yyyymmdd-HHMMSS>_Sweep<n>_<F|R|B>_<power>_<file text>_<single|continuous_NNNN|NNNN>_power<NNNN>_option<n>.png`,
with `_incomplete` added for a sweep cut short. The log says how many were saved when the run ends.

**Other controls.**

* *Beep when the run ends, for N s* sounds an alarm when a run finishes, however it ends.
* **Profiles** (below Start/Stop) save the whole tab (connection, routes, segments, mode, data fields) under a
  name, and load or delete it later. Each profile is a file, `<Save folder>\Profiles\<name>.json`, so it stays
  with the data it was used for and can be copied to another folder or PC. The list shows the profiles in the
  current save folder and follows it when the folder changes. Loading a profile also sets its save folder.
  Profiles saved by an earlier version in `VNA-RA.ini` (`zurich/profiles`) are moved to the save folder the first
  time the app starts.
* **Save log** writes the log pane to a text file; **Clear** empties it.

**Fridge temperatures.** As on the ZNB tab, *Log Bluefors temperatures* (on by default) reads channels 1, 2, 5
and 6 when each pass over the segments ends:

* Each CSV's metadata gets `Bluefors logging`, `Bluefors URL`, `Bluefors read at`, and `C<n> Temperature_K`,
  `C<n> Resistance_Ohm` and `C<n> Reactance_Ohm` for each channel. A value that can't be read is `NaN`. With
  logging off the rows are still there, all `NaN`.
* Each run also writes `<run id>_Sweep<n>_temperatures.csv` in the save folder, next to `Sweep1_Data`: one row
  per saved file (`Measured_At`, `Elapsed_s`, `File`, `Incomplete`, `C1_Temperature_K` ... `C6_Temperature_K`).
  For kinetics, it gives temperature against cycle in one file. It is kept out of the `Sweep<n>_Data` folders,
  so those hold only sweeps.
* The Bluefors URL is shared with the ZNB tab: editing it on either tab changes both. In simulator mode
  (`vna.bat sim`) the fridge is simulated too.

The plot area has the same two sections as the ZNB tab, **Selected sweep trace** and **Flange temperatures**. Click
a header or press **Ctrl+1** / **Ctrl+2** to switch; the keys act on the tab being shown. The temperature plot shows
the same readings as the ZNB tab's, from one poller, so the fridge isn't polled twice. *Live*, the interval and
*Clear* change both tabs; channel visibility, log scale and Y range are set per tab.

Differences from the stand-alone app:

* **Amplitude restored.** The output amplitude in use before the run is set back when the run ends, however it
  ends. Untick *Set the amplitude back after the run* to keep the old behaviour.
* **Output limit.** A power that works out above 1.5 Vpk is refused before anything is sent.
* **Single scans are saved** to CSV, like every other mode.
* **Exact power steps.** Each step is computed from its index, so `-30:0.1:-20` gives `-29.0`, not
  `-29.000000000000004`, in names and headers.
* **Device "Auto"** picks the first device LabOne finds; the original sent the word `Auto` as a serial.
* **Data taken by** is a field, saved in the metadata, instead of a fixed name.
* **Error partials.** If a route fails partway, what it measured is saved as `..._error_partial.csv` and the
  amplitude is still restored.
* **Settings.** The tab's settings (connection, routes, all 40 segment rows, mode and data fields) are remembered
  in the same `VNA-RA.ini` as the ZNB tab, under `zurich/state`, as well as in the named profile files. **Save PNG**
  saves the current plot on request; *Save plots during sweep* gives the original's automatic per-segment PNGs.
* **PNG look.** The per-segment plots are drawn with pyqtgraph instead of matplotlib, so no extra package is
  needed; the content and names are the original's.

## Zurich UHF PID/PLL tab

Long recordings (hours to weeks) of a PID/PLL running on the UHF. Set the loop up in LabOne as usual, then:

1. **Connect** (own LabOne session; the other tabs and LabOne's UI keep working).
2. **Read from LabOne** loads every setting of the chosen PID (1–4), as on LabOne's PID/PLL tab: mode, auto mode,
   input and demodulator, setpoint, phase unwrap, filter bandwidth and order, harmonic, output and oscillator,
   center and limits, P, I, D, D-limit time constant, PID rate, keep integral and stream rate. It also sets
   *Demodulator* to the one the PID reads and *Rate* to that demodulator's rate. Error, shift, value and the
   PLL lock are shown live (once a second).
3. **Start** records until **Stop**, or for *Stop after N days*.

**Apply to LabOne** writes the settings edited here (their labels turn amber) after a confirmation that lists
every change. Only the edited settings are written, the enable switch last. Each is read back, and a value the
instrument adjusted is reported in the log. When the app is idle, Apply also writes the rate. During a recording
the rate is fixed and the recording continues in a new file, so each file's metadata matches its data.
Numbers take LabOne's notation: `64.10601568M`, `499.6m`, `-25k`, `1e3`.

**Rate (Sa/s).** The UHF streams a demodulator only at 1.8 GHz / 2^k (13.41 Sa/s is 1.8 GHz / 2^27, 1.717 kSa/s
is 1.8 GHz / 2^20). Type a value or pick one from the list. A value the UHF cannot do, such as 1000, selects the
nearest supported rate (858.3 Sa/s), opens the list and says so. The list goes from 0.42 Sa/s to 109.9 kSa/s; the
instrument can go faster, but not into a CSV over USB. *Set this rate on the demodulator at Start* writes it
(otherwise LabOne's rate is used). The demodulator must be on (LabOne Lock-in tab, Data Transfer *En*).

**Disk.** The *Disk* list (Data card) shows every drive connected to the PC, external ones first, with name,
bus and free space. "External" is the bus the disk is on (USB, FireWire, SD), because Windows reports most USB
hard disks as fixed drives. Picking a disk puts the save folder on it as `<disk>\<folder name>`, for example
`E:\UHF_PLL_data`; the folder can still be typed or browsed. Under the folder, the tab shows the free space and
how many days of data it holds at the chosen rate. A disk plugged in later appears within 10 s, or press ⟳.

The disk is remembered by its volume serial number. If Windows gives it another letter next time (`E:` → `G:`),
the save folder moves with it and the log says so. A save folder on a disk that is not connected is shown as
*not connected*, and Start checks the folder can be written to before it begins.

*If the disk is unplugged or fails, continue in* (on by default) is for long runs on an external disk. It
defaults to the tab's folder on the PC's own disk. If writing stops working (unplugged, full or failing), the
recording continues there in a run folder of the same name. The next part number is used and nothing is lost
at the switch. A non-blocking warning appears, and the status reads *Recording (fallback disk)*. Files written
before the failure stay on the external disk. The recording does not move back when the disk returns; with the
option off, the run stops instead.

**Files.** Each run gets a folder `<Save folder>\PLL_<yyyymmdd-HHMMSS>[_<file text>]` with:

* `<run>_PLL_Demod<n>_part00001.csv`, `_part00002.csv` …: the data. A new part starts when the current one
  covers *New file every* hours or holds *or every (rows)* rows (default 1 h / 1,000,000 rows, so each file
  still opens in Excel). A new part also starts when the rate is changed in LabOne, after a reconnection, after
  *Apply* and on *New file now*. Every part starts with the `# Metadata` rows (why it started, the demodulator
  and every PID setting at that moment, the PLL lock, Bluefors temperatures, the run's counters) and its own
  column header.
* `<run>_PLL_Demod<n>_log.txt`: everything the recording logged (gaps, lock changes, reconnections, new files).
* `<run>_PLL_Demod<n>_temperatures.csv`: Bluefors temperatures every *N* s (if logging is on).

Columns (one row per demodulator sample; time, frequency, amplitude, then the two fridge temperatures):

| Column | Meaning |
|---|---|
| `Time_s` | seconds since the run's first sample, from the instrument clock (continues across files) |
| `Frequency_Hz` | demodulator / oscillator frequency, which the PLL drives |
| `Amplitude_R_Vrms` | R = √(X² + Y²) |
| `C5_Temperature_K`, `C6_Temperature_K` | Bluefors channels 5 and 6: the latest reading, held until the next one (every *N* s, as set by *Log Bluefors temperatures every*); `NaN` if logging is off or a read failed |
| `Theta_deg` | atan2(Y, X), the phase the PLL locks |
| `X_Vrms`, `Y_Vrms` | demodulator X and Y |
| `Shift_Hz` | Frequency − PID center (blank if the PID does not drive this demodulator's oscillator) |
| `AuxIn1_V`, `AuxIn2_V`, `DIO`, `Trigger` | the rest of the LabOne demodulator sample |
| `Osc_Phase_rad` | the sample's oscillator phase (not the demodulated phase) |
| `Timestamp_ticks` | instrument timestamp in clock-base ticks (1.8 GHz) |
| `Unix_time_s` | PC time of the sample |
| `Missing_before` | samples lost just before this row (from the timestamps) |
| `PLL_locked` | 1 / 0, read about once a second (blank if the PID is not in PLL mode) |

**For month-long runs.** Every file is flushed after each poll (twice a second) and synced to disk every
10 s, so a crash or power cut loses at most a few seconds. Samples lost between the instrument and the PC
are counted from the timestamps and logged, and so is LabOne's own data-loss flag. A lost connection to the
data server is retried until Stop (1 s, 2 s, 5 s … then every minute), and the data continues in a new file.
The run stops cleanly if the data disk has less than 2 GB free, with a warning below 4 GB; the free space and
how many days it holds are logged at the start. *Keep the PC awake while recording* (on by default) stops
Windows from sleeping. The size estimate under *Rate* is about 215 bytes per row: about 10 MB/h at 13.41 Sa/s
and 1.3 GB/h (32 GB/day) at 1.717 kSa/s.

## CSV format

One file per sweep. Every selected S-parameter gets four columns:

```
Measurement Timestamp: 01-Dec-2026 10:43:12
Run ID: 20261201_104310_120
Sweep Index: 1
Sweep Start Hz: 60000000
Sweep Stop Hz: 67000000
Split Sweep: false
Source Power dBm: -35          (only when the app set the power)
Power Sweep: true              (power sweeps only)
Power Step: 2 of 7             (power sweeps only)
S-Parameters: S21,S11

Bluefors Channel Data:

C1 Temperature_K: 0.0123
C1 Resistance_Ohm: 1523.4
C1 Reactance_Ohm: -2.1
...
Frequency_Hz,S21_Real,S21_Imag,S21_Magnitude_dB,S21_Phase_deg,S11_Real,S11_Imag,S11_Magnitude_dB,S11_Phase_deg
6.000000000000e+07,...
```

This differs from the MATLAB layout (`Frequency_Hz,Real,Imag,Magnitude_dB,Phase_deg`) even when only S21 is
selected. Analysis scripts that look up columns by name need the `S21_` prefix. `vna_ra.data.read_trace_csv(path)`
reads both layouts; old MATLAB files come back as S21.

## Run metadata file

Each run (Start → Stop) also writes one `ZNB_run_<run id>_metadata.txt` next to its CSVs. It holds the run
settings (span, points, RBW, power or power-sweep levels, S-parameters, runtime or infinity mode, split
windows), the instrument ID, VISA resource and Bluefors URL; then one row per saved sweep (file name, time,
elapsed seconds, source power, flange temperatures); and when the run ends, the end time, duration, end reason, sweep count and total size. The file
is only appended to, so a crash keeps everything up to the last sweep (only the summary is missing). Every sweep
CSV carries the same `Run ID`. `vna_ra.data.read_run_log(path)` returns `(info dict, sweep rows)`.

## Infinity mode

Tick **∞ Infinity mode** to ignore the runtime and sweep until you press **Stop** (with split sweep, the windows
repeat forever). Switching it on flashes a red warning for a few seconds (click to dismiss) that also shows the
free disk space. While it runs, *Remaining* shows ∞ and the progress bar is a busy bar. Infinity mode is not
remembered between sessions, so the app always opens in a timed mode.

## Project layout

```
vna_ra/
  config.py        defaults (resource string, sweep defaults, Bluefors URL, data folder)
  instrument.py    ZNB SCPI driver + PyVISA transport
  simulator.py     in-process ZNB simulator (used by "vna.bat sim" and the tests)
  bluefors.py      Bluefors web-API client (T, R, X for channels 1, 2, 5, 6)
  disks.py         connected drives: name, bus (USB = external), free space, volume serial
  data.py          ASCII parsing, S-parameter math, filename + CSV writer/reader
  controller.py    sweep state machine (IDLE → START_SWEEP → WAIT_SWEEP_DONE → READ_SAVE → STOPPED)
  gui/             PySide6 + pyqtgraph user interface (sweeps run on a worker QThread)
    sparams.py     S-parameter selector grid + 1–4 plot panels
    temperature.py flange-temperature plot + background Bluefors poller
    widgets.py     auto-unit frequency fields, points field with scientific notation
    zurich_panel.py the Zurich UHF tab (segment tables, run controls, plots)
    pll_panel.py   the Zurich UHF PID/PLL tab (PID read / apply, recording, live plot)
    assets/        logo (SVG, PNG, ICO)
  zurich/          Zurich UHF lock-in (no GUI code)
    driver.py      LabOne driver (zhinst-core), from the stand-alone app
    engine.py      segments, power lists, run modes, CSV writer, one thread per route
    pll.py         demod rates, PID read / apply, rolling-CSV PID/PLL recorder
    simulator.py   in-process LabOne + UHF stand-in (simulate mode and the tests)
    units.py       dBm ↔ Vpk, power steps, file names
tests/             pytest suite (pytest-qt for the GUI, runs headless)
```

## Differences from the MATLAB version

* **Responsive GUI.** Instrument I/O runs on a background thread, so the window no longer freezes during the
  60-second trace transfer.
* **Full frequency precision.** Frequencies go to the instrument with `%.12g`. MATLAB's `%g` rounded them to six
  significant digits, so a start of 61.234567 MHz was sent as 61.2346 MHz.
* **Sweep-completion check.** The default is `INIT;*OPC` followed by polling `*ESR?`, the non-blocking method
  R&S recommends. The original polling of `*OPC?` with a 1-second timeout can still be selected under
  *Sweep done check*.
* **Bluefors readings.** A value that fails to read is saved as `NaN` on its own; before, any failure set all
  12 values to `NaN`. If the server can't be reached, the remaining reads are skipped so the sweep isn't held up.
  Bluefors logging can be turned off in the GUI.
* **Bluefors source.** By default the app reads the temperature controller's own REST API
  (`http://169.254.253.20:5001`), so the Bluefors control software doesn't need to be running. A URL containing
  `/values` (e.g. `http://127.0.0.1:49099/values/`, the MATLAB app's source) uses the control-software API instead.
  The MXC channel reports no temperature (NaN) while its sensor is outside its calibration range, e.g. at room
  temperature; its resistance and reactance are still logged.
* **Power.** The MATLAB power field was disabled (marked TODO). Here it is opt-in: tick *Power* to send
  `SOUR2:POW`. Otherwise the instrument setting is left alone.
* **Progress.** The bar shows 100 % only when a run finishes, not after a manual stop. In single, split-sweep
  and power-sweep runs it counts finished sweeps and also moves during the sweep under way, from the
  instrument's sweep time (`SWE:TIME?`), so a one-sweep run no longer sits at 0 %. On the UHF tab the bar
  moves during each LabOne sweep too, from the sweeper module's own progress.
* **Remembered settings.** The sidebar (instrument, sweep, S-parameters, data folder, Bluefors URL) is
  saved when you press Start or close the app, and restored next time, in
  `%APPDATA%\VNA-RA\VNA-RA.ini`. Delete that file to go back to the defaults. `--resource` and
  `--data-dir` on the command line override the saved values.
* **Simulator.** A simulator mode lets you try the app without the instrument.
