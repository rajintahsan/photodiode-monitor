"""Main window: parameters on the left, up to three live displays on the right."""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
import signal
import time

os.environ["PYQTGRAPH_QT_LIB"] = "PyQt6"

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from .acquisition import Recorder
from .buffer import RingBuffer
from .cli import MAX_STORED_SAMPLES
from .gamma_fit import FitSettings, analyse
from .moments import above_baseline, g2_from_moments, rolling_moments
from .plots import FitPanel, G2Panel, VoltagePanel

MAX_G2_POINTS = 200_000


class NumberBox(QtWidgets.QDoubleSpinBox):
    """Spin box that applies on Enter/focus-out and hides trailing zeros."""

    def __init__(self, value, low, high, decimals=3, step=1.0, special=None, tip=""):
        super().__init__()
        self.setDecimals(decimals)
        self.setRange(low, high)
        self.setSingleStep(step)
        self.setKeyboardTracking(False)
        if special:
            self.setSpecialValueText(special)
        self.setValue(value)
        self.setToolTip(tip)

    def textFromValue(self, value):
        text = super().textFromValue(value)
        point = self.locale().decimalPoint()
        return text.rstrip("0").rstrip(point) if point in text else text

    def wheelEvent(self, event):
        event.ignore()                    # scrolling the sidebar must not edit it


class Readout(QtWidgets.QWidget):
    """A caption, one large value and a line of small print."""

    def __init__(self, caption: str, point_size: float, extra=None):
        super().__init__()
        self.value, self.detail = QtWidgets.QLabel(), QtWidgets.QLabel()
        font = self.value.font()
        font.setPointSizeF(point_size)
        font.setBold(True)
        self.value.setFont(font)
        # Room for the widest usual reading, so the panel does not resize.
        self.value.setMinimumWidth(
            QtGui.QFontMetrics(font).horizontalAdvance("-0000.000 mV"))
        self.value.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.setWordWrap(True)
        self.detail.setStyleSheet("color: #5b636d")
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel(f"<b>{caption}</b>"))
        top.addStretch()
        if extra is not None:
            top.addWidget(extra)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(top)
        layout.addWidget(self.value)
        layout.addWidget(self.detail)

    def show_value(self, text: str, detail: str) -> None:
        self.value.setText(text)
        self.detail.setText(detail)


class FitWorker(QtCore.QObject):
    """Runs fits off the GUI thread, one at a time."""

    finished = QtCore.pyqtSignal(object, object, str)

    @QtCore.pyqtSlot(object)
    def run(self, job):
        tag, voltages, settings, previous_axis = job
        try:
            self.finished.emit(tag, analyse(voltages, settings, previous_axis), "")
        except Exception as exc:
            self.finished.emit(tag, None, str(exc) or type(exc).__name__)


class MonitorWindow(QtWidgets.QMainWindow):
    fit_requested = QtCore.pyqtSignal(object)

    def __init__(self, config, source=None):
        super().__init__()
        self.config = config
        self.source = source
        self.recorder = None
        self.session = 0
        self.setWindowTitle("Photodiode monitor")
        room = QtGui.QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1360, room.width() - 20), min(960, room.height() - 60))
        self._build_plots()
        self._build_controls()

        self.fit_thread = QtCore.QThread(self)
        self.fit_worker = FitWorker()
        self.fit_worker.moveToThread(self.fit_thread)
        self.fit_requested.connect(self.fit_worker.run)
        self.fit_worker.finished.connect(self.fit_finished)
        self.fit_thread.start()

        self.start()
        self.arrange()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(config.refresh_ms)

    # ---- Construction ----------------------------------------------------

    def _build_plots(self):
        c = self.config
        self.voltage_panel, self.g2_panel = VoltagePanel(c), G2Panel(c)
        self.fit_panel = FitPanel(c)
        self.left = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.left.addWidget(self.voltage_panel)
        self.left.addWidget(self.g2_panel)
        self.displays = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.displays.addWidget(self.left)
        self.displays.addWidget(self.fit_panel)
        for splitter in (self.left, self.displays):
            splitter.setChildrenCollapsible(False)
            splitter.setSizes([1000, 1000])
        self.empty = QtWidgets.QLabel("All displays are off.")
        self.empty.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

    def _build_controls(self):
        c = self.config
        side = QtWidgets.QWidget()
        column = QtWidgets.QVBoxLayout(side)
        self.start_button = QtWidgets.QPushButton()
        self.start_button.clicked.connect(self.start_or_stop)
        column.addWidget(self.start_button)

        # The rate sets the DAQ clock, the time axis and the CSV times, so it
        # cannot change within a recording. start() reads it.
        self.rate = NumberBox(
            c.rate, min(1.0, c.rate), MAX_STORED_SAMPLES / c.history, step=100,
            tip="Expected external clock frequency. Stop the recording to change "
                "it; it applies when you start the next one.")
        rate_row = QtWidgets.QFormLayout()
        rate_row.setContentsMargins(11, 0, 11, 0)
        rate_row.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        rate_row.addRow("Rate (Hz)", self.rate)
        column.addLayout(rate_row)

        def group(title, rows, visible=None):
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            form.setFieldGrowthPolicy(
                QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            for row in rows:
                form.addRow(*row)
            if visible is not None:
                box.setCheckable(True)
                box.setChecked(visible)
                box.setToolTip("Tick to show this display")
                box.toggled.connect(self.arrange)
            column.addWidget(box)
            return box

        # apply_rate() raises these minimums to what the rate can support.
        seconds = lambda value, tip: NumberBox(
            value, min(0.001, value), c.history, tip=tip)

        self.dark = NumberBox(
            c.dark_mv, min(c.min_volts * 1000, c.dark_mv),
            max(c.max_volts * 1000, c.dark_mv), decimals=9, step=0.1,
            tip="Blocked-light voltage subtracted for g² and the fit. All g² "
                "points are recalculated; recorded voltages do not change.")
        self.noise = NumberBox(
            c.dark_noise_mv, 0, 1e4, decimals=6, step=0.1, special="Not subtracted",
            tip="Standard deviation of a blocked-light recording. Its square is "
                "subtracted from the variance in g².")
        self.polarity = QtWidgets.QComboBox()
        self.polarity.addItem("V − dark", 1)
        self.polarity.addItem("dark − V", -1)
        self.polarity.setCurrentIndex(0 if c.polarity > 0 else 1)
        self.polarity.setToolTip("Use dark − V if the output falls with light")
        group("Dark voltage", [("Dark (mV)", self.dark),
                               ("Noise SD (mV)", self.noise),
                               ("Signal", self.polarity)])

        self.voltage_seconds = seconds(c.voltage_window,
                                       "Length of the scrolling voltage trace")
        self.voltage_group = group(
            "Measured voltage", [("Show last (s)", self.voltage_seconds)],
            not c.hide_voltage)

        self.g2_seconds = seconds(
            c.g2_window,
            "Samples used for each g² value. Changing this recalculates g² from "
            f"the raw samples still in memory (last {c.history:g} s).")
        self.g2_every = seconds(c.g2_update,
                                "Time between successive g² values")
        self.g2_span = NumberBox(c.g2_span, 0, 1e7, special="All",
                                 tip="Length of g² history shown; 0 shows all")
        self.g2_group = group("g²(0) over time", [
            ("Window (s)", self.g2_seconds), ("New point every (s)", self.g2_every),
            ("Show last (s)", self.g2_span)], not c.hide_g2)

        self.fit_seconds = seconds(c.fit_window,
                                   "The fit uses the most recent samples of this length")
        self.fit_every = NumberBox(c.fit_update, min(0.1, c.fit_update), 1e5,
                                   tip="Time between fits")
        self.bin_width = NumberBox(c.bin_width_mv, min(1e-4, c.bin_width_mv), 1e4,
                                   decimals=4, step=0.1, tip="Histogram bin width")
        self.fit_min = NumberBox(
            c.fit_min_mv, 0, 1e5, decimals=4, special="Off",
            tip="Fit only dark-subtracted signals at or above this value")
        self.x_max = NumberBox(c.x_max_mv, 0, 1e5, decimals=4, special="Automatic",
                               tip="Voltage-axis maximum; 0 chooses it automatically")
        self.fix_modes = QtWidgets.QCheckBox("Hold m at")
        self.fix_modes.setChecked(c.modes is not None)
        self.modes = NumberBox(c.modes or 1.0, 1, 1e6, decimals=4,
                               tip="Mode parameter m of Eq. (2)")
        self.modes.setEnabled(self.fix_modes.isChecked())
        self.method = QtWidgets.QComboBox()
        self.method.addItem("Max. likelihood", "mle")
        self.method.addItem("Least squares", "least-squares")
        self.method.setCurrentIndex(self.method.findData(c.fit_method))
        self.log_y = QtWidgets.QCheckBox("Logarithmic counts")
        self.log_y.setChecked(c.log_y)
        self.normalize = QtWidgets.QCheckBox("Normalize peak to 1")
        self.normalize.setChecked(c.normalize_peak)
        self.fit_group = group("BSV Gamma fit", [
            ("Window (s)", self.fit_seconds), ("Refit every (s)", self.fit_every),
            ("Bin width (mV)", self.bin_width), ("Fit minimum (mV)", self.fit_min),
            (self.fix_modes, self.modes), ("Method", self.method),
            ("Axis maximum (mV)", self.x_max), (self.log_y,), (self.normalize,)],
            not c.hide_fit)
        self.fit_notes = QtWidgets.QLabel()
        self.fit_notes.setWordWrap(True)
        self.fit_notes.setStyleSheet("color: #8a4b00")
        self.fit_group.layout().addRow(self.fit_notes)
        column.addStretch()

        for signal in (self.dark.valueChanged, self.noise.valueChanged,
                       self.polarity.currentIndexChanged):
            signal.connect(self.dark_changed)
        self.voltage_seconds.valueChanged.connect(self.draw_voltage)
        self.g2_seconds.valueChanged.connect(self.recalculate_g2)
        self.g2_every.valueChanged.connect(self.recalculate_g2)
        self.g2_span.valueChanged.connect(self.draw_g2)
        self.fix_modes.toggled.connect(self.modes.setEnabled)
        for signal in (self.fit_seconds.valueChanged, self.bin_width.valueChanged,
                       self.fit_min.valueChanged, self.x_max.valueChanged,
                       self.fix_modes.toggled, self.modes.valueChanged,
                       self.method.currentIndexChanged, self.log_y.toggled,
                       self.normalize.toggled):
            signal.connect(self.fit_settings_changed)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # Large current values. They sit outside the scrolling controls and do
        # not depend on which displays are ticked.
        self.mean_seconds = seconds(c.mean_window,
                                    "Length of recent data averaged for this value")
        self.mean_seconds.setSuffix(" s")
        self.mean_seconds.valueChanged.connect(self.show_mean)
        self.g2_readout = Readout("Current g²(0)", c.readout_font_size)
        self.mean_readout = Readout("Mean voltage over last", c.readout_font_size,
                                    self.mean_seconds)
        readouts = QtWidgets.QFrame()
        readouts.setObjectName("readouts")
        readouts.setStyleSheet("#readouts { border-top: 1px solid #c4c9cf }")
        stack = QtWidgets.QVBoxLayout(readouts)
        stack.setSpacing(8)
        stack.addWidget(self.g2_readout)
        stack.addWidget(self.mean_readout)

        panel = QtWidgets.QWidget()
        left = QtWidgets.QVBoxLayout(panel)
        left.setContentsMargins(0, 0, 0, 0)
        left.addWidget(scroll, 1)
        left.addWidget(readouts)
        panel.setFixedWidth(max(side.sizeHint().width() + 24,
                                readouts.sizeHint().width()))

        central = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(central)
        row.setContentsMargins(4, 4, 8, 4)
        row.addWidget(panel)
        row.addWidget(self.displays, 1)
        row.addWidget(self.empty, 1)
        self.setCentralWidget(central)
        self.status = QtWidgets.QLabel()
        self.status.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.statusBar().addWidget(self.status, 1)

    # ---- Acquisition -----------------------------------------------------

    @property
    def running(self) -> bool:
        return self.recorder is not None and self.recorder.is_alive()

    def start_or_stop(self):
        self.recorder.stop() if self.running else self.start()
        self.show_status()

    def apply_rate(self):
        """Adopt the rate in the box for the recording about to start."""
        self.rate.interpretText()         # accept a value still being typed
        rate = self.config.rate = self.rate.value()
        for box, least in ((self.voltage_seconds, max(0.01, 1 / rate)),
                           (self.mean_seconds, 1 / rate),
                           (self.g2_seconds, 2 / rate),
                           (self.g2_every, max(0.01, 1 / rate)),
                           (self.fit_seconds, max(0.01, 3 / rate))):
            with QtCore.QSignalBlocker(box):    # start() redraws everything
                box.setMinimum(max(0.001, least))

    def start(self):
        """Begin a new recording with empty displays and a new CSV."""
        self.apply_rate()
        c = self.config
        path, error = None, None
        if not c.no_save:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            path = c.output_dir / f"photodiode_voltage_{stamp}.csv"
            try:
                c.output_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                error = f"Cannot create {c.output_dir}: {exc}"
        self.session += 1
        # A little more than the longest window, so that a window of the full
        # history survives the samples that arrive while it is being read.
        self.buffer = RingBuffer(math.ceil(c.rate * (c.history + 5)) + 8192)
        self.g2_rows = RingBuffer(MAX_G2_POINTS, columns=4)
        self.next_window = 0
        self.drawn_total = -1
        self.fit_busy = False
        self.fit_dirty = True
        self.fit_total = 0
        self.fit_started = -math.inf
        self.fit_axis = None
        self.recorder = Recorder(c, self.buffer, path, self.source)
        if error:
            self.recorder.error = error
        else:
            self.recorder.start()
        self.fit_notes.clear()
        self.fit_panel.message("waiting for samples")
        self.show_mean()
        self.draw_voltage()
        self.draw_g2()

    def tick(self):
        total = self.buffer.total
        if total != self.drawn_total:
            self.drawn_total = total
            self.show_mean()
            self.draw_voltage()
            if self.extend_g2():
                self.draw_g2()
        self.request_fit()
        self.show_status()

    def show_status(self):
        r, total = self.recorder, self.buffer.total
        if self.running:
            state = ("Stopping" if r.stopping else
                     "Acquiring" if total else "Waiting for the start trigger")
        else:
            state = "Stopped"
        parts = [state, f"{total / self.config.rate:.1f} s", f"{total:,} samples",
                 f"CSV: {r.csv_path}" if r.csv_path else "not saving"]
        if r.error:
            parts.insert(0, f"ERROR: {r.error}")
        self.status.setText("   |   ".join(parts))
        self.status.setStyleSheet("color: #b00020" if r.error else "")
        self.start_button.setText("Stop" if self.running else "Start new recording")
        self.start_button.setEnabled(not (self.running and r.stopping))
        if self.rate.isEnabled() == self.running:
            self.rate.setEnabled(not self.running)
            self.rate.setSuffix("  (stop to change)" if self.running else "")

    # ---- Displays --------------------------------------------------------

    def arrange(self, *_):
        """Show the ticked displays; the remaining ones fill the space."""
        voltage, g2, fit = (box.isChecked() for box in
                            (self.voltage_group, self.g2_group, self.fit_group))
        self.voltage_panel.setVisible(voltage)
        self.g2_panel.setVisible(g2)
        self.left.setVisible(voltage or g2)
        self.fit_panel.setVisible(fit)
        self.displays.setVisible(voltage or g2 or fit)
        self.empty.setVisible(not (voltage or g2 or fit))
        self.draw_voltage()
        self.draw_g2()
        self.fit_settings_changed()

    def samples(self, seconds: float, least: int = 1) -> int:
        return max(least, round(self.config.rate * seconds))

    def draw_voltage(self, *_):
        if not self.voltage_group.isChecked():
            return
        seconds = self.voltage_seconds.value()
        first, volts = self.buffer.last(self.samples(seconds))
        self.voltage_panel.show_samples(first, volts, self.config.rate, seconds)

    def show_mean(self, *_):
        """Large measured mean, with the dark-subtracted mean beneath it."""
        _, volts = self.buffer.last(self.samples(self.mean_seconds.value()))
        finite = volts[np.isfinite(volts)]
        if not len(finite):
            self.mean_readout.show_value("—", "waiting for samples")
            return
        mean = float(finite.mean())
        signal = self.polarity.currentData() * (mean - self.dark.value() / 1000)
        detail = f"{signal * 1000:.3f} mV after subtracting dark"
        if len(volts) < self.samples(self.mean_seconds.value()):
            detail += f"; only {len(volts) / self.config.rate:.3g} s so far"
        self.mean_readout.show_value(f"{mean * 1000:.3f} mV", detail)

    def dark_changed(self, *_):
        self.show_mean()
        self.draw_g2()
        self.fit_settings_changed()

    def recalculate_g2(self, *_):
        self.g2_rows = RingBuffer(MAX_G2_POINTS, columns=4)
        self.next_window = 0
        self.extend_g2()
        self.draw_g2()

    def extend_g2(self) -> bool:
        """Store the moments of every newly completed window.

        Moments rather than g2 values are kept: the variance does not depend on
        the dark voltage, so changing it needs no second pass over the samples.
        This continues while the g2 display is off, leaving no gap in it.
        """
        window = self.samples(self.g2_seconds.value(), 2)
        step = self.samples(self.g2_every.value())
        total, oldest = self.buffer.total, self.buffer.oldest
        first = max(self.next_window, -(-oldest // step))
        first = max(first, (total - window) // step + 1 - MAX_G2_POINTS)
        if first * step + window > total:
            return False
        start, volts = self.buffer.read(first * step, total)
        if start != first * step:         # overwritten meanwhile; retry next tick
            return False
        count, mean, variance = rolling_moments(volts, window, step)
        ends = (first + np.arange(len(count))) * step + window
        self.g2_rows.append(np.column_stack(
            ((ends - 1) / self.config.rate, count, mean, variance)))
        self.next_window = first + len(count)
        return True

    def g2_values(self):
        """Times, g2 values and whether each has a signal above the baseline."""
        _, rows = self.g2_rows.last(MAX_G2_POINTS)
        times, count, mean, variance = rows.T
        dark, sign = self.dark.value() / 1000, self.polarity.currentData()
        g2 = g2_from_moments(count, mean, variance, dark,
                             (self.noise.value() / 1000) ** 2, sign)
        return times, g2, above_baseline(count, mean, variance, dark, sign)

    def draw_g2(self, *_):
        """Update the large g2 value and, if it is on, the g2 plot."""
        window = self.g2_seconds.value()
        times, g2, reliable = self.g2_values()
        value, warning = self.describe_g2(g2, reliable)
        self.g2_readout.show_value(value, warning or f"from the last {window:g} s")
        if not self.g2_group.isChecked():
            return
        title = "g<sup>(2)</sup>(0)"
        if not len(times):
            self.g2_panel.show_values(times, g2, reliable, 0, window)
            self.g2_panel.heading(title, warning)
            return
        span = self.g2_span.value()
        left = times[-1] - span if span else times[0] - window
        self.g2_panel.show_values(times, g2, reliable, max(0.0, left),
                                  max(times[-1], span))
        self.g2_panel.heading(title, warning or f"{window:g} s window")

    def describe_g2(self, g2, reliable):
        """Text of the newest value, and what is wrong with it if anything is."""
        if not len(g2):
            return "—", f"waiting for a full {self.g2_seconds.value():g} s window"
        if math.isfinite(g2[-1]):
            text = f"{g2[-1]:.4f}" if g2[-1] < 1000 else f"{g2[-1]:.3g}"
            return text, ("" if reliable[-1] else
                          "unreliable: signal is within 3 standard errors of dark")
        count, mean, _ = self.g2_rows.last(1)[1][0, 1:]
        signal = self.polarity.currentData() * (mean - self.dark.value() / 1000)
        return "—", ("undefined: too few valid samples" if count < 2 else
                     "undefined: dark noise exceeds the measured variance"
                     if signal > 0 else
                     "undefined: mean signal is not above the dark voltage")

    # ---- Gamma fit -------------------------------------------------------

    def fit_settings(self) -> FitSettings:
        return FitSettings(
            dark_v=self.dark.value() / 1000,
            bin_width_v=self.bin_width.value() / 1000,
            polarity=self.polarity.currentData(),
            fit_min_v=self.fit_min.value() / 1000,
            modes=self.modes.value() if self.fix_modes.isChecked() else None,
            method=self.method.currentData(),
            x_max_v=self.x_max.value() / 1000 or None,
            log_y=self.log_y.isChecked(),
            normalize_peak=self.normalize.isChecked())

    def fit_settings_changed(self, *_):
        self.fit_dirty = True
        self.fit_axis = None

    def request_fit(self):
        """Hand the newest window to the worker if a fit is due and it is free."""
        if self.fit_busy or not self.fit_group.isChecked():
            return
        total = self.buffer.total
        due = time.monotonic() - self.fit_started >= self.fit_every.value()
        fresh = total != self.fit_total
        if total < 3 or not (self.fit_dirty or fresh and (due or not self.running)):
            return
        _, volts = self.buffer.last(self.samples(self.fit_seconds.value(), 3))
        self.fit_busy, self.fit_dirty = True, False
        self.fit_total, self.fit_started = total, time.monotonic()
        self.fit_requested.emit(((self.session, len(volts) / self.config.rate),
                                 volts, self.fit_settings(), self.fit_axis))

    def fit_finished(self, tag, result, error):
        session, seconds = tag
        if session != self.session:       # from before a restart
            return
        self.fit_busy = False
        if self.fit_dirty:                # settings changed meanwhile: refit
            return
        if result is None:
            self.fit_panel.message("no fit")
            self.fit_notes.setText(error)
            return
        self.fit_axis = float(result.edges_v[-1])
        self.fit_panel.show_fit(result, seconds)
        self.fit_notes.setText(". ".join(
            note[0].upper() + note[1:] for note in result.notes))

    # ---- Shutdown --------------------------------------------------------

    def closeEvent(self, event):
        self.timer.stop()
        self.recorder.stop()
        if self.recorder.ident is not None:
            self.recorder.join(5)         # closes the CSV and the DAQ task
        self.fit_thread.quit()
        self.fit_thread.wait(5000)
        event.accept()


def white_palette() -> QtGui.QPalette:
    """Black on white even when the operating system uses a dark theme."""
    palette = QtGui.QPalette()
    role, colour = QtGui.QPalette.ColorRole, QtGui.QColor
    for name, value in (("Window", "white"), ("Base", "white"),
                        ("AlternateBase", "#f4f5f7"), ("Button", "#f4f5f7"),
                        ("ToolTipBase", "white"), ("WindowText", "#1f2328"),
                        ("Text", "#1f2328"), ("ButtonText", "#1f2328"),
                        ("ToolTipText", "#1f2328"), ("Highlight", "#2f80d9"),
                        ("HighlightedText", "white"), ("Light", "white"),
                        ("Midlight", "#eceef1"), ("Mid", "#c4c9cf"),
                        ("Dark", "#9aa1aa"), ("Shadow", "#6b727b")):
        palette.setColor(getattr(role, name), colour(value))
    disabled = QtGui.QPalette.ColorGroup.Disabled
    for name in ("WindowText", "Text", "ButtonText"):
        palette.setColor(disabled, getattr(role, name), colour("#9aa1aa"))
    return palette


def make_app() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
        ["photodiode-monitor"])
    app.setStyle("Fusion")
    app.setPalette(white_palette())
    pg.setConfigOptions(antialias=False, background="w", foreground="k")
    return app


def run(config) -> int:
    app = make_app()
    window = MonitorWindow(config)
    window.show()
    # Ctrl+C in the terminal closes the CSV and the DAQ task like the window does.
    signal.signal(signal.SIGINT, lambda *_: window.close())
    return app.exec()
