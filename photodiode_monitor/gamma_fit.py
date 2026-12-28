"""Fit of the multimode BSV Gamma density, Eq. (2), to recent voltages.

Same model, histogram rules and axis selection as photodiode_bsv_gamma_fit.py:

    p(x; m, mu) = x**(m/2-1) (m/2mu)**(m/2) exp(-m x/2mu) / Gamma(m/2)

with x the dark-subtracted signal, i.e. a Gamma law of shape m/2 and scale
2 mu/m. Voltages are divided by their mean before fitting, so the arithmetic
is the same for microvolt and volt signals.

The untruncated maximum-likelihood fit (the default) is that script's. For a
least-squares fit or a fit minimum above zero, the script's Powell search can
fail or settle on a meaningless solution, so the same objective functions are
minimised here by a coarse scan followed by Nelder-Mead refinement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import (digamma, gammainc, gammaincc, gammaincinv, gammaln,
                           xlogy)

from .moments import EPS

MAX_BINS = 100_000
MODE_LIMITS = (1.0, 1e6)


@dataclass(frozen=True)
class FitSettings:
    dark_v: float
    bin_width_v: float
    polarity: int = 1
    fit_min_v: float = 0.0
    modes: float | None = None          # None: estimate m from the data
    method: str = "mle"                 # or "least-squares"
    x_max_v: float | None = None        # None: automatic
    log_y: bool = False
    normalize_peak: bool = False


@dataclass
class FitResult:
    settings: FitSettings
    mu_v: float
    modes: float
    edges_v: np.ndarray
    heights: np.ndarray
    curve_x_v: np.ndarray
    curve_y: np.ndarray
    y_floor: float                      # lower limit of a logarithmic axis
    samples: int                        # positive samples
    fit_samples: int
    nonpositive: int
    beyond_axis: int
    second_moment_ratio: float          # <x^2>/<x>^2 of the positive samples
    notes: list[str] = field(default_factory=list)

    @property
    def model_ratio(self) -> float:
        return 1 + 2 / self.modes


def pdf(x, mu, m):
    shape, scale = m / 2, 2 * mu / m
    z = np.asarray(x) / scale
    with np.errstate(divide="ignore", over="ignore"):
        return np.exp(xlogy(shape - 1, z) - z - gammaln(shape)) / scale


def bin_probabilities(edges, mu, m):
    """Integrate the Gamma law over bins, using whichever tail is accurate."""
    z = np.asarray(edges) * m / (2 * mu)
    cdf, sf = gammainc(m / 2, z), gammaincc(m / 2, z)
    return np.maximum(np.where(cdf[:-1] < .5, np.diff(cdf), sf[:-1] - sf[1:]), 0)


def _fit_normalized(y, edges, method, lower, fixed_m):
    """Return (mu, m) for samples ``y`` >= ``lower`` whose mean is one."""
    # mean(y - 1) is zero, so this equals mean(log y), but every term is <= 0
    # and nothing cancels when the samples are nearly equal (large m).
    offset = y - 1
    log_y = np.where(y > .5, np.log1p(np.maximum(offset, -.5)), np.log(y))
    mean_log = float(np.mean(log_y - offset))
    if method == "mle" and lower == 0:
        # Untruncated likelihood: mu is the sample mean and the shape solves
        # one monotonic score equation.
        if fixed_m is not None:
            return 1.0, fixed_m

        def score(shape):
            return math.log(shape) - float(digamma(shape)) + mean_log
        if score(.5) <= 0:
            return 1.0, MODE_LIMITS[0]
        if score(5e5) >= 0:
            return 1.0, MODE_LIMITS[1]
        return 1.0, 2 * brentq(score, .5, 5e5, xtol=1e-11)

    if method == "least-squares":
        fit_edges = np.r_[lower, edges[edges > lower], np.inf]
        observed = np.histogram(y, fit_edges)[0] / len(y)

    def objective(log_mu, log_m):
        mu, m = math.exp(log_mu), math.exp(log_m)
        shape = m / 2
        survival = float(gammaincc(shape, lower * shape / mu))
        if survival < 1e-280:
            return 1e300
        if method == "mle":
            return (shape * (log_mu - math.log(shape)) + float(gammaln(shape))
                    - (shape - 1) * mean_log + shape / mu + math.log(survival))
        expected = bin_probabilities(fit_edges, mu, m) / survival
        return float(np.sum((observed - expected) ** 2))

    # Far from the solution the objective is flat (all of the model in one bin,
    # or none of it in the fit range), and a line search started there can stop
    # at a meaningless point. So scan coarsely first and refine from the best.
    log_mus = np.arange(-8., 4.01, .5)
    if fixed_m is not None:
        log_m = math.log(fixed_m)
        best = min(log_mus, key=lambda z: objective(z, log_m))
        result = minimize_scalar(lambda z: objective(z, log_m), method="bounded",
                                 bounds=(best - .5, best + .5),
                                 options={"xatol": 1e-10})
        point, value = (result.x, log_m), result.fun
    else:
        limits = [(-16., 16.), tuple(math.log(m) for m in MODE_LIMITS)]
        variance = float(np.var(y))
        moments = min(MODE_LIMITS[1], max(1., 2 / variance if variance > 0 else 1e6))
        starts = [(0., math.log(moments))]
        starts += [(a, b) for a in log_mus for b in np.arange(0., 7., .7)]
        point = min(starts, key=lambda z: objective(*z))
        value = objective(*point)
        for _ in range(8):                # restart until nothing improves
            # Step inward from a limit so the starting simplex is not flat.
            step_m = -.1 if point[1] > limits[1][1] - .2 else .1
            simplex = [point, (point[0] + .1, point[1]),
                       (point[0], point[1] + step_m)]
            result = minimize(lambda z: objective(*z), point, bounds=limits,
                              method="Nelder-Mead",
                              options={"initial_simplex": simplex, "maxiter": 500,
                                       "xatol": 1e-8, "fatol": math.inf})
            improved = value - result.fun
            if result.fun <= value:
                point, value = tuple(result.x), result.fun
            if improved <= 1e-13 * abs(value):
                break
    if not value < 1e299:
        raise ValueError("The Gamma fit did not converge. Check the fit minimum "
                         "and dark voltage.")
    return math.exp(point[0]), math.exp(point[1])


def fit_model(x, edges, method="mle", lower=0.0, fixed_m=None):
    """Fit positive signals; return mu, m, full-model sample count, n used."""
    selected = x[x >= lower]
    if len(selected) < 3:
        raise ValueError("Fewer than three positive samples are in the fit range.")
    scale = float(np.mean(selected))
    mu, m = _fit_normalized(selected / scale, np.asarray(edges) / scale,
                            method, lower / scale, fixed_m)
    mu *= scale
    survival = float(gammaincc(m / 2, lower * m / (2 * mu)))
    if survival <= 0:
        raise ValueError("The fit range has numerically zero model probability.")
    return mu, m, len(selected) / survival, len(selected)


def automatic_axis_max(x, fit_min, mu=None, m=None, previous=None):
    """Readable upper limit; ``previous`` stops it flickering between refits."""
    high = float(np.quantile(x, .995)) if len(x) >= 200 else float(x.max())
    selected = x[x >= fit_min]
    fit_high = (float(np.quantile(selected, .95)) if len(selected) >= 200
                else float(selected.max())) if len(selected) else high
    upper = 1.05 * max(high, fit_high, fit_min)
    if mu is not None and m is not None:
        model_high = float(gammaincinv(m / 2, .95)) * 2 * mu / m
        if math.isfinite(model_high):
            upper = max(upper, min(model_high, 1.3 * high))
    if not math.isfinite(upper) or upper <= 0:
        raise ValueError("Could not choose a finite positive axis limit.")
    if previous is not None and .6 * previous <= upper <= previous:
        return previous
    decade = 10. ** math.floor(math.log10(upper))
    for tick in (1., 1.25, 1.5, 2., 2.5, 3., 4., 5., 6., 8., 10.):
        if upper <= tick * decade:
            return tick * decade
    return 10. * decade


def histogram_edges(axis_max, width):
    """Edges of exactly the requested width, rounded up to a whole bin."""
    ratio = axis_max / width
    if not math.isfinite(ratio) or ratio > MAX_BINS:
        raise ValueError(f"This bin width needs more than {MAX_BINS:,} bins. "
                         "Increase it or set a smaller x maximum.")
    nearest = round(ratio)
    bins = (nearest if nearest >= 1 and abs(ratio - nearest) <= 8 * math.ulp(ratio)
            else max(1, math.ceil(ratio)))
    return width * np.arange(bins + 1, dtype=float)


def analyse(voltages, settings: FitSettings, previous_axis=None) -> FitResult:
    """Histogram one window of raw voltages and fit Eq. (2) to it."""
    s = settings
    voltages = np.asarray(voltages, dtype=np.float64)
    signal = s.polarity * (voltages[np.isfinite(voltages)] - s.dark_v)
    # A reading equal to the baseline can survive subtraction as ~1e-17 V,
    # and log(1e-17) would then dominate the likelihood. Count it as zero.
    positive = signal > 8 * EPS * abs(s.dark_v)
    x = signal[positive]
    nonpositive = len(signal) - len(x)
    if len(x) < 3:
        raise ValueError("Fewer than three samples lie above the dark voltage. "
                         "Check the dark voltage and signal polarity.")
    if s.x_max_v is not None and s.x_max_v <= s.fit_min_v:
        raise ValueError("The x maximum must exceed the fit minimum.")

    def edges_for(mu=None, m=None):
        limit = s.x_max_v if s.x_max_v is not None else automatic_axis_max(
            x, s.fit_min_v, mu, m, previous_axis)
        return histogram_edges(limit, s.bin_width_v)

    provisional = edges_for()
    fit = fit_model(x, provisional, s.method, s.fit_min_v, s.modes)
    edges = edges_for(fit[0], fit[1])
    if s.method == "least-squares" and not np.array_equal(edges, provisional):
        fit = fit_model(x, edges, s.method, s.fit_min_v, s.modes)
    mu, m, amplitude, used = fit

    counts = np.histogram(x, edges)[0]
    if not counts.any():
        raise ValueError("No samples fall below the chosen x maximum.")
    divisor = float(counts.max()) if s.normalize_peak else 1.0
    # Eq. (2) diverges at x=0 for m<2; start a linear plot at measured voltages.
    start = (max(s.bin_width_v * .5, float(x.min())) if not s.log_y and m < 2
             else s.bin_width_v * 1e-4)
    grid = np.geomspace(min(start, edges[-1] * .5), edges[-1], 2000)
    curve = amplitude * s.bin_width_v * pdf(grid, mu, m) / divisor

    notes = []
    if nonpositive:
        notes.append(f"{nonpositive:,} samples at or below the dark voltage excluded")
    beyond = int(np.count_nonzero(x > edges[-1]))
    if beyond:
        notes.append(f"{beyond:,} samples beyond the axis (still fitted)")
    if s.modes is None and (m <= 1.000001 or m >= 999999):
        notes.append("fitted m is at its allowed limit")
    if int(np.argmax(counts)) > 0 and m <= 2:
        notes.append("histogram peaks away from zero but Eq. (2) with m ≤ 2 cannot")
    if s.fit_min_v > 0:
        notes.append("tail-only fit; curve below the fit minimum is extrapolated")
    normalized = x / np.mean(x)
    return FitResult(
        settings=s, mu_v=mu, modes=m, edges_v=edges, heights=counts / divisor,
        curve_x_v=grid, curve_y=curve, y_floor=.8 / divisor, samples=len(x),
        fit_samples=used, nonpositive=nonpositive, beyond_axis=beyond,
        second_moment_ratio=float(np.mean(normalized * normalized)), notes=notes)
