"""The three plot panels. Each is given data; none of them does analysis."""

from __future__ import annotations

import math

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

INK, MUTED = "#1f2328", "#5b636d"
VOLTAGE, G2 = "#2478a8", "#d46425"
MEASURED, FITTED = "#b8cbee", "#2f80d9"
MAX_POINTS = 4000


def thin(first: int, values: np.ndarray, max_points: int = MAX_POINTS):
    """Reduce a long trace to per-bin minima and maxima, keeping every extreme.

    Bins are aligned to absolute sample numbers, so the drawn shape does not
    shimmer as the window scrolls. Returns (sample positions, values).
    """
    count = len(values)
    if count <= max_points:
        return np.arange(first, first + count, dtype=np.float64), values
    size = math.ceil(count / (max_points // 2))
    lead = -first % size
    starts = np.arange(lead, count, size)
    if lead:
        starts = np.r_[0, starts]
    x = np.repeat((first + starts).astype(np.float64), 2)
    x[1::2] += size / 2
    y = np.empty(len(x))
    y[0::2] = np.fmin.reduceat(values, starts)
    y[1::2] = np.fmax.reduceat(values, starts)
    return x, y


class Panel(QtWidgets.QWidget):
    """A heading above one plot on a white background."""

    def __init__(self, config, x_label: str, y_label: str):
        super().__init__()
        self.title = QtWidgets.QLabel()
        self.title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.title.setWordWrap(True)      # never forces the plot to be wider
        self.plot = pg.PlotWidget(background="w")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.title)
        layout.addWidget(self.plot, 1)
        font = QtGui.QFont()
        font.setPointSizeF(config.tick_font_size)
        for side, text in (("bottom", x_label), ("left", y_label)):
            axis = self.plot.getAxis(side)
            axis.setPen(pg.mkPen("#8a929c"))
            axis.setTextPen(pg.mkPen(INK))
            axis.enableAutoSIPrefix(False)
            axis.setStyle(tickFont=font, autoReduceTextSpace=False)
            axis.setLabel(text, color=INK,
                          **{"font-size": f"{config.label_font_size:g}pt"})
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.setMouseEnabled(x=False, y=True)
        self.setMinimumSize(260, 170)

    def heading(self, title: str, detail: str = "") -> None:
        self.title.setText(
            f"<span style='font-size:11pt; color:{INK}'><b>{title}</b></span> &nbsp;"
            f"<span style='font-size:11pt; color:{MUTED}'>{detail}</span>")


class VoltagePanel(Panel):
    def __init__(self, config):
        super().__init__(config, "Time (s)", "Voltage (mV)")
        self.curve = self.plot.plot(pen=pg.mkPen(VOLTAGE, width=1))

    def show_samples(self, first, volts, rate, seconds) -> None:
        latest = (first + len(volts) - 1) / rate if len(volts) else 0.0
        right = max(latest, seconds)
        self.plot.setXRange(right - seconds, right, padding=0)
        if not np.isfinite(volts).any():
            self.curve.setData([], [])
            self.heading("Measured voltage", "waiting for samples")
            return
        x, y = thin(first, volts * 1000)
        self.curve.setData(x / rate, y, connect="finite")
        self.heading("Measured voltage", f"last {seconds:.4g} s")


class G2Panel(Panel):
    def __init__(self, config):
        super().__init__(config, "Window end time (s)",
                         "g<sup>(2)</sup>(0)")
        self.curve = self.plot.plot(symbolPen=None, symbolBrush=G2, symbolSize=6)
        # Drawn, but not allowed to stretch the axis: see above_baseline().
        self.weak = pg.ScatterPlotItem(size=6, pen=pg.mkPen("#9aa1aa"),
                                       brush=pg.mkBrush("w"))
        self.plot.addItem(self.weak, ignoreBounds=True)

    def show_values(self, times, g2, reliable, left, right) -> None:
        self.plot.setXRange(left, right, padding=0.02)
        shown = (times >= left) & (times <= right)
        times, g2, reliable = times[shown], g2[shown], reliable[shown]

        def reduced(mask):
            index, y = thin(0, np.where(mask, g2, np.nan))
            x = np.interp(index, np.arange(len(times)), times) if len(y) else index
            return x, y
        x, y = reduced(reliable)
        if np.isfinite(y).any():
            few = len(y) <= 400           # wide lines are slow to draw in Qt
            self.curve.setData(x, y, connect="finite", symbol="o" if few else None,
                               pen=pg.mkPen(G2, width=2 if few else 1))
        else:
            self.curve.setData([], [])
        x, y = reduced(~reliable)
        finite = np.isfinite(y)
        self.weak.setData(x[finite], y[finite])


class FitPanel(Panel):
    def __init__(self, config):
        super().__init__(config, "Dark-subtracted voltage (mV)", "Sample count")
        self.plot.setMouseEnabled(x=False, y=False)
        self.histogram = pg.PlotCurveItem()
        self.curve = pg.PlotCurveItem(pen=pg.mkPen(FITTED, width=2))
        self.plot.addItem(self.histogram)
        self.plot.addItem(self.curve)
        self.key = pg.LabelItem(justify="left", color=INK, size="10pt")
        self.key.setParentItem(self.plot.getViewBox())
        self.key.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-12, 8))
        self.message("Waiting for samples")

    def message(self, text: str) -> None:
        """Clear the plot and say why there is no fit."""
        self.histogram.clear()
        self.curve.clear()
        self.key.setText("")
        self.heading("BSV Gamma fit", text)

    def show_fit(self, r, seconds: float) -> None:
        s = r.settings
        heights, curve = r.heights, r.curve_y
        top = max(float(heights.max()), float(curve.max()))
        if s.log_y:
            floor = math.log10(r.y_floor)
            heights = np.log10(np.maximum(heights, r.y_floor))
            curve = np.log10(np.maximum(curve, r.y_floor * 1e-3))
            limits = floor, math.log10(max(2 * r.y_floor, 2 * top))
        else:
            floor, limits = 0.0, (0.0, 1.2 * top)
        self.plot.getAxis("left").setLogMode(y=s.log_y)
        self.plot.getAxis("left").setLabel(
            "Normalized yield" if s.normalize_peak else "Sample count")
        self.histogram.setData(r.edges_v * 1000, heights, stepMode="center",
                               fillLevel=floor, brush=pg.mkBrush(MEASURED), pen=None)
        self.curve.setData(r.curve_x_v * 1000, curve)
        self.plot.setXRange(0, r.edges_v[-1] * 1000, padding=0)
        self.plot.setYRange(*limits, padding=0)
        self.key.setText(
            f"<span style='color:{MEASURED}'>&#9632;</span> Measured<br>"
            f"<span style='color:{FITTED}'><b>&#8212;</b></span> Eq. (2) Gamma fit<br>"
            f"m = {r.modes:.5g} ({'fixed' if s.modes is not None else 'fitted'})<br>"
            f"Mean signal &mu; = {r.mu_v * 1000:.5g} mV<br>"
            f"1 + 2/m = {r.model_ratio:.5g}<br>"
            f"&lt;x&sup2;&gt;/&lt;x&gt;&sup2; = {r.second_moment_ratio:.5g}<br>"
            f"Dark voltage = {s.dark_v * 1000:.9g} mV<br>"
            f"{len(r.heights):,} bins of {s.bin_width_v * 1000:.5g} mV")
        self.heading("BSV Gamma fit",
                     f"last {seconds:.4g} s, {r.fit_samples:,} samples fitted")
