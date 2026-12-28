import numpy as np
import pytest
from scipy.stats import gamma

from photodiode_monitor.gamma_fit import FitSettings, analyse, pdf


def pulses(m, mu=.014, size=20000, seed=5):
    return .35 + np.random.default_rng(seed).gamma(m / 2, 2 * mu / m, size)


@pytest.mark.parametrize("m", [1, 2, 4, 40, 1000])
@pytest.mark.parametrize("method", ["mle", "least-squares"])
@pytest.mark.parametrize("fit_min_v", [0, .005])
def test_recovers_known_parameters(m, method, fit_min_v):
    width = .001 if m < 100 else .0001
    result = analyse(pulses(m), FitSettings(.35, width, method=method,
                                            fit_min_v=fit_min_v))
    assert result.modes == pytest.approx(m, rel=.12)
    assert result.mu_v == pytest.approx(.014, rel=.05)


@pytest.mark.parametrize("scale", [1e-6, 1, 1e6])
def test_result_does_not_depend_on_voltage_scale(scale):
    x = pulses(4) - .35
    a = analyse(x, FitSettings(0, .001, fit_min_v=.004))
    b = analyse(x * scale, FitSettings(0, .001 * scale, fit_min_v=.004 * scale))
    assert b.modes == pytest.approx(a.modes, rel=1e-5)
    assert b.mu_v / scale == pytest.approx(a.mu_v, rel=1e-5)


def test_pdf_and_curve_normalisation():
    x = np.geomspace(1e-6, .1, 50)
    assert pdf(x, .014, 3) == pytest.approx(gamma.pdf(x, 1.5, scale=.028 / 3))
    r = analyse(pulses(4), FitSettings(.35, .001))
    area = np.trapezoid(r.curve_y, r.curve_x_v) if hasattr(np, "trapezoid") \
        else np.trapz(r.curve_y, r.curve_x_v)
    assert area / .001 == pytest.approx(20000, rel=.01)
    assert r.heights.sum() + r.beyond_axis == r.samples == 20000


def test_reading_equal_to_baseline_does_not_dominate_the_fit():
    v = pulses(4)
    clean = analyse(v, FitSettings(.35, .001))
    r = analyse(np.r_[v, np.nextafter(.35, 1), .35, .34, np.nan],
                FitSettings(.35, .001))
    assert r.nonpositive == 3 and r.modes == clean.modes


def test_nearly_constant_signal_and_unusable_input():
    r = analyse(np.full(100, .4) + 1e-9 * np.arange(100), FitSettings(.35, .001))
    assert r.modes == 1e6 and "allowed limit" in " ".join(r.notes)
    for bad in (np.full(100, .3), np.full(100, np.nan), np.empty(0)):
        with pytest.raises(ValueError, match="above the dark voltage"):
            analyse(bad, FitSettings(.35, .001))
    with pytest.raises(ValueError, match="bins"):
        analyse(pulses(4), FitSettings(.35, 1e-9))
