"""Command-line options and program entry point."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import math
from pathlib import Path
import sys
import traceback

MAX_STORED_SAMPLES = 20_000_000            # 160 MB of float64


@dataclass
class Config:
    """Every setting, with its default. Times are seconds, voltages as named."""

    # Acquisition
    simulate: bool = False
    rate: float = 1000.0
    duration: float | None = None
    signal: str = "/Astrella_DAQ/ai6"
    sample_clock: str = "/Astrella_DAQ/PFI0"
    start_trigger: str = "/Astrella_DAQ/PFI12"
    min_volts: float = -10.0
    max_volts: float = 10.0
    wait_timeout: float = 30.0
    output_dir: Path = Path("data_folder")
    no_save: bool = False
    # Baseline
    dark_mv: float = 259.833580387
    dark_noise_mv: float = 0.0
    polarity: int = 1
    # Displays
    hide_voltage: bool = False
    hide_g2: bool = False
    hide_fit: bool = False
    voltage_window: float = 30.0
    mean_window: float = 10.0
    g2_window: float = 2.0
    g2_update: float = 1.0
    g2_span: float = 0.0
    fit_window: float = 30.0
    fit_update: float = 1.0
    bin_width_mv: float = 1.0
    fit_min_mv: float = 0.0
    modes: float | None = None
    fit_method: str = "mle"
    x_max_mv: float = 0.0
    log_y: bool = False
    normalize_peak: bool = False
    # Program
    history: float = 600.0
    refresh_ms: int = 100
    label_font_size: float = 14.0
    tick_font_size: float = 11.0
    readout_font_size: float = 28.0

    @property
    def sample_limit(self) -> int | None:
        return None if self.duration is None else math.ceil(self.rate * self.duration)

    def check(self) -> None:
        """Raise ValueError for combinations the program cannot run with."""
        if self.min_volts >= self.max_volts:
            raise ValueError("--min-volts must be below --max-volts.")
        if self.rate * self.history > MAX_STORED_SAMPLES:
            raise ValueError(
                f"--rate times --history exceeds {MAX_STORED_SAMPLES:,} stored "
                "samples. Use a shorter --history.")
        for name in ("voltage_window", "mean_window", "g2_window", "g2_update", "fit_window"):
            if getattr(self, name) > self.history:
                raise ValueError(f"--{name.replace('_', '-')} must not exceed "
                                 f"--history ({self.history:g} s).")
        if self.rate * self.g2_window < 2:
            raise ValueError("The g2 window needs at least two samples.")
        if self.refresh_ms < 20:
            raise ValueError("--refresh-ms must be at least 20.")
        if self.modes is not None and not 1 <= self.modes <= 1e6:
            raise ValueError("--modes must be between 1 and 1,000,000.")


def finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("must be finite")
    return value


def positive(text):
    value = finite(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def nonnegative(text):
    value = finite(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="photodiode-monitor",
        description="Live photodiode voltage, rolling g2(0) and BSV Gamma fit. "
                    "Display and analysis settings can also be changed in the window.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = p.add_argument_group("acquisition")
    g.add_argument("--simulate", action="store_true",
                   help="use simulated pulses instead of the NI-DAQ")
    g.add_argument("--rate", type=positive, help="external clock frequency in Hz")
    g.add_argument("--duration", type=positive,
                   help="stop after this many seconds (otherwise run until stopped)")
    g.add_argument("--signal", help="analog input channel")
    g.add_argument("--sample-clock", help="clock terminal, or 'onboard'")
    g.add_argument("--start-trigger", help="start-trigger terminal")
    g.add_argument("--min-volts", type=finite, help="input range minimum")
    g.add_argument("--max-volts", type=finite, help="input range maximum")
    g.add_argument("--wait-timeout", type=positive,
                   help="seconds without samples before reporting an error")
    g.add_argument("--output-dir", type=Path, help="folder for recorded CSVs")
    g.add_argument("--no-save", action="store_true", help="do not record a CSV")

    g = p.add_argument_group("dark voltage (used by g2 and the fit)")
    g.add_argument("--dark-mv", type=finite, metavar="MV", default=argparse.SUPPRESS,
                   help="blocked-light voltage in mV (default: "
                        f"{Config.dark_mv:.12g}, or the mean of --dark-noise-csv)")
    g.add_argument("--dark-noise-csv", type=Path, metavar="CSV",
                   help="blocked-light recording: its variance is subtracted in g2 "
                        "and its mean is the dark voltage unless --dark-mv is given")
    g.add_argument("--polarity", choices=("signal-minus-dark", "dark-minus-signal"),
                   default="signal-minus-dark", help="detector response sign")

    g = p.add_argument_group("voltage display")
    g.add_argument("--hide-voltage", action="store_true", help="start with it off")
    g.add_argument("--voltage-window", type=positive, metavar="S",
                   help="show the last S seconds")

    g = p.add_argument_group("large current values")
    g.add_argument("--mean-window", type=positive, metavar="S",
                   help="average the last S seconds for the mean voltage")
    g.add_argument("--readout-font-size", type=positive, metavar="PT",
                   help="size of the current g2 and mean voltage")

    g = p.add_argument_group("g2 display")
    g.add_argument("--hide-g2", action="store_true", help="start with it off")
    g.add_argument("--g2-window", type=positive, metavar="S",
                   help="seconds of samples in each g2 value")
    g.add_argument("--g2-update", type=positive, metavar="S",
                   help="seconds between g2 values")
    g.add_argument("--g2-span", type=nonnegative, metavar="S",
                   help="show the last S seconds of g2 values; 0 shows all")

    g = p.add_argument_group("Gamma-fit display")
    g.add_argument("--hide-fit", action="store_true", help="start with it off")
    g.add_argument("--fit-window", type=positive, metavar="S",
                   help="fit the last S seconds of samples")
    g.add_argument("--fit-update", type=positive, metavar="S",
                   help="seconds between fits")
    g.add_argument("--bin-width-mv", type=positive, metavar="MV",
                   help="histogram bin width")
    g.add_argument("--fit-min-mv", type=nonnegative, metavar="MV",
                   help="fit only dark-subtracted signals at or above this")
    g.add_argument("--modes", type=positive, metavar="M",
                   help="hold m fixed (otherwise it is fitted)")
    g.add_argument("--fit-method", choices=("mle", "least-squares"),
                   help="maximum likelihood, or least squares on the histogram")
    g.add_argument("--x-max-mv", type=nonnegative, metavar="MV",
                   help="voltage-axis maximum; 0 chooses it automatically")
    g.add_argument("--log-y", action="store_true", help="logarithmic count axis")
    g.add_argument("--normalize-peak", action="store_true",
                   help="scale the histogram peak to one")

    g = p.add_argument_group("program")
    g.add_argument("--history", type=positive, metavar="S",
                   help="seconds of raw samples kept in memory; the longest "
                        "window that can be chosen")
    g.add_argument("--refresh-ms", type=int, help="screen refresh interval")
    g.add_argument("--label-font-size", type=positive, metavar="PT",
                   help="axis-title size")
    g.add_argument("--tick-font-size", type=positive, metavar="PT",
                   help="tick-number size")
    p.set_defaults(**{f.name: f.default for f in fields(Config)
                      if f.name not in ("polarity", "dark_mv")})
    return p


def read_dark_csv(path: Path):
    """Mean (V) and population standard deviation (V) of a dark recording."""
    import numpy as np
    with path.open(encoding="utf-8-sig") as stream:
        header = [part.strip() for part in stream.readline().split(",")]
        if header != ["time_since_start_s", "voltage_V"]:
            raise ValueError(f"Expected columns time_since_start_s,voltage_V in {path}.")
        voltage = np.loadtxt(stream, delimiter=",", ndmin=2)[:, 1]
    voltage = voltage[np.isfinite(voltage)]
    if len(voltage) < 2:
        raise ValueError(f"Need at least two finite voltages in {path}.")
    return float(np.mean(voltage)), float(np.std(voltage))


def parse_config(argv=None) -> Config:
    p = make_parser()
    args = vars(p.parse_args(argv))
    dark_csv = args.pop("dark_noise_csv")
    args["polarity"] = -1 if args["polarity"] == "dark-minus-signal" else 1
    config = Config(**args)
    config.output_dir = config.output_dir.expanduser().resolve()
    try:
        if dark_csv is not None:
            path = dark_csv.expanduser()
            if not path.is_file():
                path = config.output_dir / dark_csv
            mean, deviation = read_dark_csv(path)
            config.dark_noise_mv = deviation * 1000
            if "dark_mv" not in args:
                config.dark_mv = mean * 1000
        config.check()
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    return config


def main(argv=None) -> int:
    config = parse_config(argv)
    from .window import run              # Qt is only needed past this point

    # PyQt6 aborts the process on an exception in a slot, which would cut a
    # recording short. Print the traceback and keep acquiring instead.
    sys.excepthook = lambda *exc: traceback.print_exception(*exc)
    return run(config)
