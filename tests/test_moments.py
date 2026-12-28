from fractions import Fraction

import numpy as np
import pytest

from photodiode_monitor.moments import (above_baseline, g2_from_moments,
                                        rolling_moments)


def exact(window):
    values = [Fraction(float(v)) for v in window if np.isfinite(v)]
    mean = sum(values) / len(values)
    return len(values), float(mean), float(sum((v - mean) ** 2 for v in values)
                                           / len(values))


@pytest.mark.parametrize("window,step", [(60, 10), (64, 1), (7, 13), (63, 5),
                                         (2, 1), (500, 500), (1000, 999)])
def test_rolling_moments_match_exact_arithmetic(window, step):
    rng = np.random.default_rng(1)
    data = .35 + rng.gamma(2, .007, 1000)
    data[[3, 400, 401]] = np.nan, np.inf, -np.inf
    count, mean, variance = rolling_moments(data, window, step)
    assert len(count) == (1000 - window) // step + 1
    for k in range(0, len(count), max(1, len(count) // 40)):
        n, m, v = exact(data[k * step:k * step + window])
        assert count[k] == n
        assert mean[k] == pytest.approx(m, rel=1e-14)
        assert variance[k] == pytest.approx(v, rel=1e-12, abs=1e-32)


def test_small_variance_on_a_large_offset_keeps_its_digits():
    """1 uV of spread on 10 V, a case where S2/n - (S1/n)^2 is useless."""
    data = 10 + 1e-6 * np.random.default_rng(2).normal(size=4096)
    _, _, variance = rolling_moments(data, 512, 1)
    for k in (0, 1000, 3584):
        assert variance[k] == pytest.approx(exact(data[k:k + 512])[2], rel=1e-9)


def test_blocked_beam_next_to_bright_beam():
    data = np.r_[np.full(5000, 9.0), .35 + 1e-5 * np.arange(5000) % 3e-5]
    _, _, variance = rolling_moments(data, 1000, 10)
    assert variance[0] == 0
    assert variance[-1] == pytest.approx(exact(data[-1000:])[2], rel=1e-9)


def test_g2_definition_and_polarity():
    v = .35 + np.random.default_rng(3).gamma(2, .007, 5000)
    expected = 1 + np.var(v) / (v.mean() - .349) ** 2
    assert g2_from_moments(5000, v.mean(), np.var(v), .349) == pytest.approx(expected)
    flipped = .349 - (v - .349)
    assert g2_from_moments(5000, flipped.mean(), np.var(flipped), .349, 0, -1) \
        == pytest.approx(expected)
    noise = .3 * np.var(v)
    assert g2_from_moments(5000, v.mean(), np.var(v), .349, noise) \
        == pytest.approx(1 + .7 * np.var(v) / (v.mean() - .349) ** 2)


def test_g2_is_undefined_rather_than_wrong():
    count = np.array([1, 100, 100, 100, 100, 0])
    mean = np.array([.4, .35, .34, .35 + 5e-17, .4, np.nan])
    variance = np.array([1e-4, 1e-4, 1e-4, 1e-4, 1e-8, np.nan])
    assert np.isnan(g2_from_moments(count, mean, variance, .35, 1e-6)).all()


def test_above_baseline_flags_a_blocked_beam():
    assert not above_baseline(6000, .35 + 1e-6, 25e-8, .35)
    assert above_baseline(6000, .364, 1e-4, .35)
