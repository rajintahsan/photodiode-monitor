"""Voltage sources and the thread that records them.

The NI-DAQ configuration and the CSV format are those of photodiode_g2_live.py,
so recordings can be analysed with the existing offline scripts.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import threading
import time

import numpy as np

from .buffer import RingBuffer


def simulated_chunks(config, stop: threading.Event):
    """Gamma-distributed pulses (shape 2, so m = 4 and g2 = 1.5) on the baseline."""
    rng = np.random.default_rng(1234)
    began, made = time.monotonic(), 0
    size = max(1, round(config.rate * 0.05))
    while not stop.is_set():
        due = began + (made + size) / config.rate
        if stop.wait(max(0.0, due - time.monotonic())):
            return
        made += size
        yield (config.dark_mv / 1000
               + config.polarity * rng.gamma(shape=2.0, scale=0.007, size=size))


def daq_chunks(config, stop: threading.Event):
    """One reading per external clock edge after the start trigger."""
    import nidaqmx
    from nidaqmx.constants import AcquisitionType, Edge
    from nidaqmx.stream_readers import AnalogSingleChannelReader

    with nidaqmx.Task() as task:
        task.ai_channels.add_ai_voltage_chan(
            config.signal, min_val=config.min_volts, max_val=config.max_volts)
        clock = ("" if config.sample_clock.lower() == "onboard"
                 else config.sample_clock)
        task.timing.cfg_samp_clk_timing(
            rate=config.rate, source=clock, active_edge=Edge.RISING,
            sample_mode=AcquisitionType.CONTINUOUS,
            samps_per_chan=max(8192, min(1_000_000, math.ceil(config.rate * 5))))
        task.triggers.start_trigger.cfg_dig_edge_start_trig(
            config.start_trigger, trigger_edge=Edge.RISING)
        reader = AnalogSingleChannelReader(task.in_stream)
        buffer = np.empty(max(4096, math.ceil(config.rate * 0.05)), dtype=np.float64)
        task.start()
        last_sample = time.monotonic()
        while not stop.is_set():
            available = task.in_stream.avail_samp_per_chan
            if not available:
                if time.monotonic() - last_sample > config.wait_timeout:
                    raise TimeoutError(
                        f"No clocked samples for {config.wait_timeout:g} s. Check the "
                        f"start trigger ({config.start_trigger}) and sample clock "
                        f"({config.sample_clock}).")
                stop.wait(0.01)
                continue
            requested = min(available, len(buffer))
            count = reader.read_many_sample(
                buffer[:requested], number_of_samples_per_channel=requested,
                timeout=2.0)
            if count:
                last_sample = time.monotonic()
                yield buffer[:count].copy()


class Recorder(threading.Thread):
    """Move samples from the source into the ring buffer and, optionally, a CSV.

    It never waits for the display: a slow or busy window cannot make the DAQ
    driver's own buffer overflow.
    """

    def __init__(self, config, buffer: RingBuffer, csv_path: Path | None,
                 source=None):
        super().__init__(name="photodiode-recorder", daemon=True)
        self.config = config
        self.buffer = buffer
        self.csv_path = csv_path
        self.source = source or (simulated_chunks if config.simulate else daq_chunks)
        self.error: str | None = None
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    @property
    def stopping(self) -> bool:
        return self._stop_event.is_set()

    def run(self) -> None:
        try:
            if self.csv_path is None:
                self._acquire(None)
            else:
                with self.csv_path.open("x", newline="", encoding="utf-8") as stream:
                    self._acquire(stream)
        except Exception as exc:          # reported in the window's status line
            self.error = f"{type(exc).__name__}: {exc}"

    def _acquire(self, stream) -> None:
        rate, limit = self.config.rate, self.config.sample_limit
        writer = csv.writer(stream) if stream else None
        if writer:
            writer.writerow(("time_since_start_s", "voltage_V"))
        saved, flushed = 0, time.monotonic()
        chunks = self.source(self.config, self._stop_event)
        try:
            for values in chunks:
                if limit is not None:
                    values = values[:limit - saved]
                if writer:
                    writer.writerows(
                        (f"{index / rate:.12g}", f"{voltage:.17g}")
                        for index, voltage in enumerate(values.tolist(), saved))
                    if time.monotonic() - flushed > 1:
                        stream.flush()
                        flushed = time.monotonic()
                self.buffer.append(values)
                saved += len(values)
                if limit is not None and saved >= limit:
                    return
        finally:
            chunks.close()                # releases the DAQ task promptly
