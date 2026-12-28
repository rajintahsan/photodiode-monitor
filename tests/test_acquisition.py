import csv
import sys
import threading
import time
import types

import numpy as np
import pytest

from photodiode_monitor.acquisition import Recorder
from photodiode_monitor.buffer import RingBuffer
from photodiode_monitor.cli import Config, parse_config


def test_csv_holds_exactly_the_buffered_samples(tmp_path):
    config = Config(simulate=True, rate=20000, duration=.31)
    ring, path = RingBuffer(100000), tmp_path / "run.csv"
    recorder = Recorder(config, ring, path)
    recorder.start()
    recorder.join(10)
    assert recorder.error is None and ring.total == 6200
    with path.open() as stream:
        rows = list(csv.reader(stream))
    assert rows[0] == ["time_since_start_s", "voltage_V"]
    table = np.array(rows[1:], dtype=float)
    assert np.array_equal(table[:, 1], ring.last(6200)[1])
    assert np.allclose(table[:, 0], np.arange(6200) / 20000)


class FakeDaq:
    """The parts of nidaqmx the program uses, producing 0, 1, 2, ..."""

    def __init__(self, burst, silent=False):
        self.calls, self.made, self.burst, self.closed = [], 0, burst, 0
        self.silent = silent
        fake = self

        class Task:
            def __init__(self):
                note = lambda name: lambda *a, **k: fake.calls.append((name, a, k))
                self.ai_channels = types.SimpleNamespace(
                    add_ai_voltage_chan=note("channel"))
                self.timing = types.SimpleNamespace(cfg_samp_clk_timing=note("clock"))
                self.triggers = types.SimpleNamespace(
                    start_trigger=types.SimpleNamespace(
                        cfg_dig_edge_start_trig=note("trigger")))
                self.in_stream = types.SimpleNamespace(
                    avail_samp_per_chan=0 if silent else burst)
                self.start = note("start")

            def __enter__(self):
                return self

            def __exit__(self, *_):
                fake.closed += 1

        class Reader:
            def __init__(self, stream):
                pass

            def read_many_sample(self, data, number_of_samples_per_channel, timeout):
                n = number_of_samples_per_channel
                assert len(data) == n
                data[:] = np.arange(fake.made, fake.made + n)
                fake.made += n
                time.sleep(.001)
                return n

        self.modules = {
            "nidaqmx": types.SimpleNamespace(Task=Task),
            "nidaqmx.constants": types.SimpleNamespace(
                AcquisitionType=types.SimpleNamespace(CONTINUOUS="continuous"),
                Edge=types.SimpleNamespace(RISING="rising")),
            "nidaqmx.stream_readers": types.SimpleNamespace(
                AnalogSingleChannelReader=Reader)}


def test_daq_configuration_order_and_release(monkeypatch):
    fake = FakeDaq(burst=700)
    for name, module in fake.modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    ring = RingBuffer(10000)
    recorder = Recorder(Config(duration=5), ring, None)
    recorder.start()
    recorder.join(10)
    assert recorder.error is None and fake.closed == 1
    assert np.array_equal(ring.last(5000)[1], np.arange(5000))
    calls = {name: (args, kwargs) for name, args, kwargs in fake.calls}
    assert [c[0] for c in fake.calls] == ["channel", "clock", "trigger", "start"]
    assert calls["channel"][0] == ("/Astrella_DAQ/ai6",)
    assert calls["clock"][1]["source"] == "/Astrella_DAQ/PFI0"
    assert calls["trigger"][0] == ("/Astrella_DAQ/PFI12",)


def test_missing_clock_is_reported(monkeypatch):
    fake = FakeDaq(burst=0, silent=True)
    for name, module in fake.modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    recorder = Recorder(Config(wait_timeout=.05), RingBuffer(10), None)
    recorder.start()
    recorder.join(5)
    assert "PFI12" in recorder.error and "PFI0" in recorder.error
    assert fake.closed == 1


def test_options(tmp_path, capsys):
    c = parse_config([])
    assert (c.rate, c.dark_mv, c.voltage_window, c.mean_window, c.g2_window,
            c.g2_update, c.fit_window, c.bin_width_mv) == (
        1000, 259.833580387, 30, 10, 2, 1, 30, 1)
    dark = tmp_path / "dark.csv"
    dark.write_text("time_since_start_s,voltage_V\n0,0.349\n1,0.351\n")
    c = parse_config(["--dark-noise-csv", str(dark)])
    assert (c.dark_mv, c.dark_noise_mv) == pytest.approx((350, 1))
    assert parse_config(["--dark-noise-csv", str(dark), "--dark-mv", "340"]).dark_mv == 340
    assert parse_config(["--polarity", "dark-minus-signal"]).polarity == -1
    for bad in (["--g2-window", "900"], ["--rate", "1e6"], ["--modes", ".5"],
                ["--dark-mv", "nan"], ["--min-volts", "20"]):
        with pytest.raises(SystemExit):
            parse_config(bad)
