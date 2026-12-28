# Photodiode monitor

A live PyQt6 window with three displays, each with its own on/off tick box:

1. **Measured voltage** in mV over the last N seconds.
2. **g²(0) over time**, from a rolling window after subtracting the dark voltage.
3. **BSV Gamma fit** (Eq. 2) of the last N seconds, with its histogram.

The current g²(0) and mean voltage are always shown in large text at the bottom
left, whichever displays are on.

## Install and run

From this folder:

    pip install ".[daq]"          # leave out [daq] on a computer without NI-DAQ

In a `uv` environment, which has no pip, use this from the folder above instead
(macOS: `.venv/bin/python`). It also replaces an older version:

    uv pip install --python ".\.venv\Scripts\python.exe" --reinstall-package photodiode-monitor "./photodiode-monitor[daq]"

Then, from the folder that contains `data_folder`:

    photodiode-monitor --simulate              # try it without hardware
    photodiode-monitor --signal "/Astrella_DAQ/ai4" --sample-clock "/Astrella_DAQ/PFI13" --start-trigger "/Astrella_DAQ/PFI12"

`python -m photodiode_monitor` also works from this folder without installing it
(NumPy, SciPy, PyQt6 and pyqtgraph are still needed).

The rate, dark voltage, time windows and fit settings are all set in the window;
press Enter to apply a typed value. They can change while data arrives, except the
rate: press Stop, change it, then start a new recording. The program starts with
the defaults below each time. An option on the command line changes the starting
value for that run:

| Option | Default | Meaning |
|---|---|---|
| `--rate` | 1000 | external clock frequency in Hz |
| `--voltage-window` | 30 | seconds of voltage shown |
| `--mean-window` | 10 | seconds averaged for the large mean voltage |
| `--readout-font-size` | 28 | size of the large g² and mean voltage, in points |
| `--dark-mv` | 259.833580387 | dark voltage, for g² and the fit |
| `--dark-noise-csv` | none | dark recording; its variance is subtracted in g², and its mean is the dark voltage unless `--dark-mv` is given |
| `--polarity` | `signal-minus-dark` | use `dark-minus-signal` if the output falls with light |
| `--g2-window`, `--g2-update` | 2, 1 | seconds per g² value, and between values |
| `--fit-window`, `--fit-update` | 30, 1 | seconds of samples fitted, and between fits |
| `--bin-width-mv` | 1 | histogram bin width |
| `--fit-min-mv`, `--modes`, `--fit-method` | off, fitted, `mle` | as in `photodiode_bsv_gamma_fit.py` |
| `--hide-voltage`, `--hide-g2`, `--hide-fit` | shown | start with a display off |
| `--history` | 600 | seconds of raw samples kept in memory; the longest window you can choose |
| `--duration` | none | stop after this many seconds |
| `--output-dir`, `--no-save` | `data_folder` | where CSVs go, or do not record |

`photodiode-monitor --help` lists the rest (channels, clock, trigger, fonts).

## Behaviour worth knowing

- **Recording.** Each start writes a new CSV in the format the offline scripts
  read. "Stop" ends it; "Start new recording" clears the displays and starts
  another. Time is sample number divided by `--rate`, as before.
- **g² definition.** `1 + (variance - dark-noise variance) / (mean - dark)²` with
  the population variance, as in `photodiode_g2_dark_mv.py`. Where that script
  would stop with an error (mean not above dark, noise variance larger than the
  measured variance) the plot has a gap and the heading gives the reason.
- **Blocked beam.** If the mean signal is within 3 standard errors of the dark
  voltage, g² can be arbitrarily large. Such points are drawn as hollow grey
  circles and do not stretch the axis.
- **Hidden displays.** g² keeps accumulating while hidden, so there is no gap when
  you turn it back on. The fit stops while hidden.
- **Changing the g² window** recalculates g² from the raw samples still in memory,
  so points older than `--history` disappear. Changing the dark voltage keeps
  them all.
- **Zoom.** Scroll or drag on the voltage or g² plot to change its vertical
  range; the small "A" that appears at the lower left returns to automatic.
  Right-click a plot to export it.
- **Electronic noise and the fit.** The Gamma law has no noise term, and samples
  at or below the dark voltage are left out, so noise raises the fitted m. For
  simulated m = 1 pulses of 14 mV mean with 1 mV noise, the default fit gives
  m ≈ 1.4 and a 3 mV fit minimum gives m ≈ 1.1.

## Numerical design

- Each window's variance is built by merging block moments, which only adds
  non-negative terms. Differences of running sums lose digits over a long run.
- Raw samples live in a fixed-size ring buffer, so memory does not grow with run
  length (g² keeps its last 200,000 points).
- Acquisition, display and fitting are separate threads. A slow display cannot
  make the DAQ buffer overflow.
- Voltages are scaled by their mean before fitting.
- The default maximum-likelihood fit is the one in `photodiode_bsv_gamma_fit.py`.
  With least squares or a fit minimum, that script's optimiser can fail or return
  a meaningless m; here the same objective is minimised by a coarse scan and
  Nelder-Mead refinement.

## Files

| File | Contents |
|---|---|
| `cli.py` | options and defaults |
| `acquisition.py` | NI-DAQ and simulated sources, CSV recording |
| `buffer.py` | ring buffer |
| `moments.py` | rolling mean and variance, g² |
| `gamma_fit.py` | histogram and Gamma fit |
| `plots.py`, `window.py` | the displays and controls |

Run the tests with `pip install ".[test]"` and `pytest`.
