import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from photodiode_monitor.cli import Config, parse_config
from photodiode_monitor.window import MonitorWindow, make_app


@pytest.fixture
def monitor(tmp_path):
    app = make_app()
    windows = []

    def wait(condition, seconds=10):
        end = time.monotonic() + seconds
        while not condition():
            assert time.monotonic() < end, "timed out"
            app.processEvents()
            time.sleep(.005)

    def build(voltages=None, **settings):
        def source(config, stop):
            for chunk in np.array_split(voltages, 20):
                yield chunk
        settings = dict(simulate=True, output_dir=tmp_path, refresh_ms=20,
                        dark_mv=350., voltage_window=10., mean_window=5.,
                        g2_window=6., fit_window=10.) | settings
        window = MonitorWindow(Config(**settings),
                               source if voltages is not None else None)
        window.show()
        window.wait = wait
        windows.append(window)
        return window
    yield build
    for window in windows:
        window.close()
        assert not window.recorder.is_alive()


def pulses(n=20000):
    return .35 + np.random.default_rng(9).gamma(2, .007, n)


def loaded(monitor, volts, **settings):
    w = monitor(volts, **settings)
    w.wait(lambda: not w.running and w.drawn_total == len(volts)
           and not w.fit_busy and not w.fit_dirty)
    return w


def test_g2_history_follows_every_setting(monitor):
    volts = pulses()
    w = loaded(monitor, volts)

    def expected(window, step, dark, noise=0.):
        ends = np.arange(window, len(volts) + 1, step)
        return (ends - 1) / 1000, np.array([
            1 + (np.var(volts[e - window:e]) - noise) /
            (volts[e - window:e].mean() - dark) ** 2 for e in ends])

    def check(*args):
        times, values, _ = w.g2_values()
        for got, want in zip((times, values), expected(*args)):
            assert got == pytest.approx(want, rel=1e-9)
    check(6000, 1000, .35)
    w.dark.setValue(349.5)
    check(6000, 1000, .3495)
    w.g2_seconds.setValue(2.5)
    w.g2_every.setValue(.3)
    check(2500, 300, .3495)
    w.noise.setValue(1.5)
    check(2500, 300, .3495, 1.5e-3 ** 2)


def test_displays_toggle_independently(monitor):
    w = loaded(monitor, pulses())
    panels = {w.voltage_group: w.voltage_panel, w.g2_group: w.g2_panel,
              w.fit_group: w.fit_panel}
    for shown in range(8):
        for bit, group in enumerate(panels):
            group.setChecked(bool(shown >> bit & 1))
        for bit, panel in enumerate(panels.values()):
            assert panel.isVisible() == bool(shown >> bit & 1)
        assert w.empty.isVisible() == (shown == 0)


def test_g2_continues_and_fit_pauses_while_hidden(monitor):
    w = loaded(monitor, pulses(), hide_g2=True, hide_fit=False)
    assert len(w.g2_values()[0]) == 15
    w = monitor(pulses(), hide_fit=True)
    w.wait(lambda: w.drawn_total == 20000)
    assert w.fit_started < 0
    w.fit_group.setChecked(True)
    w.wait(lambda: w.fit_axis is not None)


def test_history_longer_than_the_buffer(monitor):
    volts = pulses(50000)
    w = loaded(monitor, volts, history=10., fit_window=5.)
    assert w.buffer.oldest > 0
    w.g2_seconds.setValue(3)              # recalculated from what is still stored
    times, values, _ = w.g2_values()
    ends = np.rint(times * 1000).astype(int) + 1
    assert ends[0] - 3000 >= w.buffer.oldest and ends[-1] == 50000
    assert values == pytest.approx(
        [1 + np.var(volts[e - 3000:e]) / (volts[e - 3000:e].mean() - .35) ** 2
         for e in ends], rel=1e-9)


@pytest.mark.parametrize("volts", [
    np.full(20000, .35), np.full(20000, np.nan), np.full(20000, .2),
    .35 + 5e-4 * np.random.default_rng(1).normal(size=20000)],
    ids=["at-dark", "nan", "below-dark", "noise-only"])
def test_degenerate_signals_do_not_raise(monitor, volts):
    w = loaded(monitor, volts)
    w.log_y.setChecked(True)
    w.wait(lambda: not w.fit_busy and not w.fit_dirty)


def test_restart_makes_a_new_recording(monitor, tmp_path):
    w = monitor(rate=5000.)
    w.wait(lambda: w.buffer.total > 1000)
    w.start_or_stop()
    w.wait(lambda: not w.running)
    first = w.recorder.csv_path
    w.start_or_stop()
    w.wait(lambda: w.buffer.total > 1000)
    assert w.recorder.csv_path != first and len(list(tmp_path.glob("*.csv"))) == 2


def test_source_error_reaches_the_status_line(monitor):
    def broken(config, stop):
        yield pulses(100)
        raise RuntimeError("clock lost")
    w = monitor()
    w.recorder.stop()
    w.wait(lambda: not w.running)
    w.source = broken
    w.start()
    w.wait(lambda: not w.running)
    w.show_status()
    assert "clock lost" in w.status.text() and "100 samples" in w.status.text()


def test_large_readouts(monitor):
    volts = pulses()
    w = loaded(monitor, volts, mean_window=5., hide_voltage=True, hide_g2=True)
    assert w.g2_readout.isVisible() and w.mean_readout.isVisible()

    def g2(dark):
        return f"{1 + np.var(volts[-6000:]) / (volts[-6000:].mean() - dark) ** 2:.4f}"
    assert w.g2_readout.value.text() == g2(.35)
    assert w.mean_readout.value.text() == f"{volts[-5000:].mean() * 1000:.3f} mV"
    w.mean_seconds.setValue(2)
    assert w.mean_readout.value.text() == f"{volts[-2000:].mean() * 1000:.3f} mV"
    w.dark.setValue(345)
    assert w.g2_readout.value.text() == g2(.345)
    assert f"{volts[-2000:].mean() * 1000 - 345:.3f} mV" in w.mean_readout.detail.text()
    w.dark.setValue(400)
    assert w.g2_readout.value.text() == "—"
    assert "not above the dark" in w.g2_readout.detail.text()


def test_every_setting_of_the_short_command_is_in_the_window(monitor):
    c = parse_config(["--signal", "/Astrella_DAQ/ai4"])
    w = monitor(**{name: getattr(c, name) for name in (
        "rate", "dark_mv", "voltage_window", "mean_window", "g2_window",
        "g2_update", "fit_window", "bin_width_mv")})
    boxes = (w.rate, w.dark, w.voltage_seconds, w.mean_seconds, w.g2_seconds,
             w.g2_every, w.fit_seconds, w.bin_width)
    assert [b.value() for b in boxes] == [1000, 259.833580387, 30, 10, 2, 1, 30, 1]
    assert all(b.isEnabled() for b in boxes[1:])


def test_rate_applies_to_the_next_recording(monitor):
    w = monitor()
    w.wait(lambda: w.buffer.total > 100 and not w.rate.isEnabled())
    assert "stop to change" in w.rate.text()
    w.start_or_stop()
    w.wait(lambda: not w.running and w.rate.isEnabled())
    count = w.buffer.total
    w.rate.lineEdit().setText("4000")     # typed, Enter not pressed
    w.tick()
    assert w.config.rate == 1000 and w.buffer.total == count
    w.start_or_stop()
    assert w.config.rate == 4000 and w.rate.value() == 4000
    w.wait(lambda: w.buffer.total > 2000)
    w.start_or_stop()
    w.wait(lambda: not w.running)
    table = np.loadtxt(w.recorder.csv_path, delimiter=",", skiprows=1)
    assert np.diff(table[:, 0]) == pytest.approx(1 / 4000)
    assert len(table) == w.buffer.total


def test_low_rate_raises_window_minimums(monitor):
    w = monitor(rate=2., g2_window=1., g2_update=.01, mean_window=.01)
    assert w.g2_seconds.minimum() == 1 and w.g2_every.value() == .5
    assert w.mean_seconds.value() == .5 and w.fit_seconds.minimum() == 1.5
