"""Rolling mean/variance and the bright-limit g2(0) estimate.

The estimator is the one in photodiode_g2_dark_mv.py:

    g2 = 1 + (population variance - dark-noise variance) / (mean signal)**2

with mean signal = mean voltage - dark voltage (or the reverse for a detector
whose output falls with light).

Differencing running sums, S2/n - (S1/n)**2, loses digits when the variance is
much smaller than the squared offset, and gets worse as a run grows. Here every
window is assembled by *merging* the moments of disjoint blocks. A merge only
ever adds non-negative terms to the sum of squared deviations, so nothing
cancels and the accuracy does not depend on how long the run has lasted.
"""

from __future__ import annotations

import math

import numpy as np

EPS = np.finfo(np.float64).eps
CHUNK = 1 << 20                           # samples per pass, bounds temporaries


def block_moments(data: np.ndarray, size: int):
    """Count, mean and summed squared deviation of consecutive blocks."""
    blocks = data[:len(data) // size * size].reshape(-1, size)
    rows = max(1, CHUNK // size)
    parts = [_moments_of_rows(blocks[i:i + rows])
             for i in range(0, len(blocks), rows)]
    return tuple(np.concatenate(item) for item in zip(*parts))


def _moments_of_rows(blocks: np.ndarray):
    size = blocks.shape[1]
    finite = np.isfinite(blocks)
    if finite.all():
        count = np.full(len(blocks), float(size))
        mean = blocks.mean(axis=1)
        spread = (np.square(blocks - mean[:, None]).sum(axis=1) if size > 1
                  else np.zeros(len(blocks)))
        return count, mean, spread
    values = np.where(finite, blocks, 0.0)
    count = finite.sum(axis=1).astype(np.float64)
    mean = values.sum(axis=1) / np.maximum(count, 1.0)
    spread = np.square(np.where(finite, values - mean[:, None], 0.0)).sum(axis=1)
    return count, mean, spread


def merge_moments(a, b):
    """Combine the moments of disjoint samples (Chan, Golub & LeVeque)."""
    (na, ma, sa), (nb, mb, sb) = a, b
    n = na + nb
    weight = nb / np.maximum(n, 1.0)
    delta = mb - ma
    return n, ma + delta * weight, sa + sb + delta * delta * na * weight


def rolling_moments(data: np.ndarray, window: int, step: int):
    """Finite count, mean and population variance of regularly spaced windows.

    Window k covers ``data[k*step : k*step + window]``; only complete windows
    are returned. Nonfinite samples are left out of a window's statistics.
    The cost grows as len(data) * log(window), not windows * window.
    """
    if window < 1 or step < 1:
        raise ValueError("Window and step must be at least one sample.")
    if len(data) < window:
        return (np.empty(0),) * 3
    data = np.asarray(data, dtype=np.float64)
    size = math.gcd(window, step)
    windows = (len(data) - window) // step + 1
    if windows * window <= 8 * len(data):      # few windows: evaluate directly
        parts = [_moments_of_rows(data[None, k * step:k * step + window])
                 for k in range(windows)]
        count, mean, spread = (np.concatenate(item) for item in zip(*parts))
        return _finish(count, mean, spread)
    level = block_moments(data, size)
    remaining, span, offset, result = window // size, 1, 0, None
    starts = len(level[0]) - remaining + 1
    # Build each window from power-of-two runs of blocks laid end to end.
    while True:
        if remaining & 1:
            part = tuple(item[offset:offset + starts] for item in level)
            result = part if result is None else merge_moments(result, part)
            offset += span
        remaining >>= 1
        if not remaining:
            break
        level = merge_moments(tuple(item[:-span] for item in level),
                              tuple(item[span:] for item in level))
        span *= 2
    return _finish(*(item[::step // size] for item in result))


def _finish(count, mean, spread):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (count, np.where(count > 0, mean, np.nan),
                np.where(count > 0, spread / count, np.nan))


def mean_signal(mean, dark_v: float, polarity: int = 1):
    """Baseline-corrected mean, with pure rounding residue set to zero."""
    signal = polarity * (np.asarray(mean, dtype=np.float64) - dark_v)
    return np.where(np.abs(signal) <= 8 * EPS * abs(dark_v), 0.0, signal)


def g2_from_moments(count, mean, variance, dark_v: float,
                    noise_variance: float = 0.0, polarity: int = 1):
    """Bright-limit g2(0); NaN wherever photodiode_g2_dark_mv.py would refuse.

    That is: fewer than two finite samples, a nonpositive mean signal, or a
    dark-noise variance larger than the measured variance.
    """
    count = np.asarray(count, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    signal = mean_signal(mean, dark_v, polarity)
    excess = variance - noise_variance
    tolerance = 1e-12 * np.maximum(variance, noise_variance)
    excess = np.where((excess < 0) & (excess >= -tolerance), 0.0, excess)
    valid = (count >= 2) & (signal > 0) & (excess >= 0)
    result = np.full(np.shape(signal), np.nan)
    # Scaling before squaring avoids overflow/underflow of the denominator.
    np.square(np.divide(np.sqrt(np.where(valid, excess, 0.0)), signal,
                        out=result, where=valid), out=result, where=valid)
    return result + 1.0


def above_baseline(count, mean, variance, dark_v: float, polarity: int = 1,
                   sigmas: float = 3.0):
    """True where the mean signal exceeds ``sigmas`` standard errors.

    Below that the g2 denominator is consistent with zero (blocked beam), so
    the estimate is arithmetically fine but can be arbitrarily large.
    """
    signal = mean_signal(mean, dark_v, polarity)
    error = np.sqrt(np.asarray(variance) / np.maximum(count, 1.0))
    return signal > sigmas * error
