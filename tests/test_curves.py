"""Layer 2 curve bootstrap and spline tests."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sofr_hw.curves.bootstrap import bootstrap_sofr_curve
from sofr_hw.curves.curve_object import require_yield_curve
from sofr_hw.data.synthetic import load_swap_history_pct, truth_valuation_curve
from sofr_hw.interfaces import HullWhiteParams, YieldCurve
from sofr_hw.models.hw_affine import hw_futures_convexity

SYNTHETIC = Path(__file__).resolve().parents[1] / "data" / "synthetic"


@pytest.fixture(scope="module")
def swap_quotes() -> tuple[pd.DataFrame, pd.DataFrame]:
    rates = load_swap_history_pct(SYNTHETIC / "usosfr_history.csv").loc["2026-09-30"]
    deposits = pd.DataFrame({"maturity": [t for t in rates.index if t < 1],
                             "rate": [rates[t] for t in rates.index if t < 1]})
    swaps = pd.DataFrame({"maturity": [t for t in rates.index if t >= 1],
                          "rate": [rates[t] for t in rates.index if t >= 1]})
    return deposits, swaps


@pytest.fixture(scope="module")
def curve(swap_quotes) -> YieldCurve:
    return bootstrap_sofr_curve(*swap_quotes[:1], None, swap_quotes[1], "2026-09-30")


def test_bootstrapped_curve_reprices_market_instruments(curve, swap_quotes) -> None:
    deposits, swaps = swap_quotes
    for t, rate in zip(deposits["maturity"], deposits["rate"]):
        assert abs(curve.simple_forward(0.0, t) - rate) < 1e-10
    for t, rate in zip(swaps["maturity"], swaps["rate"]):
        annuity = sum(curve.df(float(i)) for i in range(1, int(t) + 1))
        assert abs((1 - curve.df(t)) / annuity - rate) < 1e-10


def test_bootstrapped_curve_satisfies_contract_and_recovers_truth(curve) -> None:
    require_yield_curve(curve)
    assert curve.df(0.0) == 1.0
    truth = truth_valuation_curve()
    for t in np.linspace(0.1, 29.9, 40):
        assert abs(curve.zero_rate(t) - truth.zero_rate(t)) < 0.25e-4  # within 0.25bp
        step = 1e-5
        fd = -(np.log(curve.df(t + step)) - np.log(curve.df(t - step))) / (2 * step)
        assert abs(curve.inst_forward(t) - fd) < 1e-6


def test_forward_curve_is_c2_at_knots(curve) -> None:
    spline = curve._g  # the fitted log-discount spline
    second = spline.derivative(2)
    for knot in spline.x[1:-1]:
        assert abs(second(knot - 1e-9) - second(knot + 1e-9)) < 1e-6


def test_futures_strip_bootstrap_removes_convexity() -> None:
    """Futures rates generated from a known curve + HW convexity give that curve back."""
    truth = truth_valuation_curve()
    params = HullWhiteParams(0.03, 0.0085)
    starts = np.arange(0.25, 9.75, 0.25)
    futures = pd.DataFrame({"start": starts, "end": starts + 0.25})
    futures["convexity"] = [hw_futures_convexity(truth, params, s, e)
                            for s, e in zip(futures["start"], futures["end"])]
    futures["rate"] = [truth.simple_forward(s, e) for s, e in
                       zip(futures["start"], futures["end"])] + futures["convexity"]
    deposits = pd.DataFrame({"maturity": [0.25], "rate": [truth.simple_forward(0.0, 0.25)]})
    curve = bootstrap_sofr_curve(deposits, futures, None, "2026-09-30")
    assert futures["convexity"].iloc[-1] > 5e-4  # adjustment is material at the long end
    for t in np.linspace(0.25, 9.75, 20):
        assert abs(curve.df(t) / truth.df(t) - 1.0) < 1e-6


def test_bootstrap_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="whole years"):
        bootstrap_sofr_curve(None, None, pd.DataFrame({"maturity": [1.5, 2.0],
                                                      "rate": [0.04, 0.04]}), "2026-09-30")
    with pytest.raises(ValueError, match="at least two"):
        bootstrap_sofr_curve(pd.DataFrame({"maturity": [1.0], "rate": [0.04]}), None, None,
                             "2026-09-30")
