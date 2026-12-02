"""Layer 2 Hull-White and Layer 4 model-free parity tests."""

import math

import numpy as np
import pytest

from sofr_hw.data.synthetic import truth_valuation_curve
from sofr_hw.interfaces import CalibrationSet, CapFloorQuote, HullWhiteParams
from sofr_hw.models.hw_affine import (
    hw_bond_price,
    hw_capfloor_price,
    hw_futures_convexity,
    hw_futures_option_price,
    hw_theta,
)
from sofr_hw.models.hw_calibration import calibrate_hw_params, model_normal_vol
from sofr_hw.models.hw_tree import HullWhiteTree, price_capfloor_tree
from sofr_hw.pricing.instruments import atm_strike, make_capfloor
from sofr_hw.pricing.parity import cap_floor_parity_from_curve, cap_floor_parity_value

CURVE = truth_valuation_curve()
PARAMS = HullWhiteParams(0.03, 0.0085)


def test_affine_bond_price_reproduces_market_curve() -> None:
    r0 = CURVE.inst_forward(0.0)
    for t in (0.5, 2.0, 10.0, 25.0):
        assert abs(hw_bond_price(CURVE, PARAMS, 0.0, t, r0) - CURVE.df(t)) < 1e-12
    # Higher short rate => cheaper bond, with sensitivity -B(t,T) in log price.
    low = hw_bond_price(CURVE, PARAMS, 3.0, 8.0, 0.03)
    high = hw_bond_price(CURVE, PARAMS, 3.0, 8.0, 0.04)
    b = (1 - math.exp(-PARAMS.kappa * 5.0)) / PARAMS.kappa
    assert math.log(low / high) == pytest.approx(0.01 * b)


def test_theta_matches_definition() -> None:
    t, h = 4.0, 1e-4
    slope = (CURVE.inst_forward(t + h) - CURVE.inst_forward(t - h)) / (2 * h)
    k, s = PARAMS.kappa, PARAMS.sigma
    expected = slope + k * CURVE.inst_forward(t) + s * s / (2 * k) * (1 - math.exp(-2 * k * t))
    assert abs(hw_theta(CURVE, PARAMS, t) - expected) < 1e-8


def test_tree_prices_reproduce_curve_and_cap_floor_parity() -> None:
    tree = HullWhiteTree(CURVE, PARAMS, horizon=10.0, steps=480)
    value = np.ones(2 * tree.jmax + 1)
    for m in range(tree.steps - 1, -1, -1):
        value = tree.roll_back(value, m)
    assert abs(value[tree.jmax] - CURVE.df(10.0)) < 1e-12  # tree reprices the curve
    strike = atm_strike(CURVE, 5.0, 0.25)
    cap = price_capfloor_tree(make_capfloor(5.0, strike, "cap"), CURVE, PARAMS)
    floor = price_capfloor_tree(make_capfloor(5.0, strike, "floor"), CURVE, PARAMS)
    analytic = hw_capfloor_price(CURVE, 0.03, 0.0085, strike, 5.0, 0.25, "cap")
    assert abs(cap / analytic - 1.0) < 2e-3
    assert abs(cap_floor_parity_from_curve(cap, floor, strike, CURVE, 5.0)) < 1e-7


def test_tree_converges_to_analytic_as_dt_shrinks() -> None:
    schedule = make_capfloor(3.0, 0.04, "cap")
    analytic = hw_capfloor_price(CURVE, 0.03, 0.0085, 0.04, 3.0, 0.25, "cap")
    # Trinomial trees converge with oscillation, so check accuracy at fine grids.
    errors = {n: abs(price_capfloor_tree(schedule, CURVE, PARAMS, n) / analytic - 1.0)
              for n in (48, 384)}
    assert errors[48] < 1e-3
    assert errors[384] < 1e-4


def test_analytic_prices_satisfy_parity_exactly() -> None:
    for maturity in (2.0, 10.0):
        for strike in (0.03, 0.045):
            cap = hw_capfloor_price(CURVE, 0.03, 0.0085, strike, maturity, 0.25, "cap")
            floor = hw_capfloor_price(CURVE, 0.03, 0.0085, strike, maturity, 0.25, "floor")
            assert abs(cap_floor_parity_from_curve(cap, floor, strike, CURVE, maturity)) < 1e-12


def test_futures_option_parity_and_ho_lee_convexity_limit() -> None:
    expiry, start, end, strike, fut = 1.9, 2.0, 2.25, 0.04, 0.042
    cap = hw_futures_option_price(CURVE, PARAMS, expiry, start, end, strike, "cap", fut)
    floor = hw_futures_option_price(CURVE, PARAMS, expiry, start, end, strike, "floor", fut)
    assert abs(cap_floor_parity_value(cap, floor, strike, CURVE.df(expiry), fut)) < 1e-14
    # kappa -> 0 (Ho-Lee): C = s^2 (t2^3 - t1^3)/3 - s^2 t1^2 tau / 2
    s, tau = 0.01, end - start
    c = s * s * (end ** 3 - start ** 3) / 3 - s * s * start ** 2 * tau / 2
    expected = CURVE.df(start) / CURVE.df(end) * math.expm1(c) / tau
    got = hw_futures_convexity(CURVE, HullWhiteParams(1e-5, s), start, end)
    assert abs(got / expected - 1.0) < 1e-3


@pytest.mark.parametrize("truth", [HullWhiteParams(0.03, 0.0085), HullWhiteParams(0.15, 0.012)])
def test_calibration_recovers_parameters_from_sr3_style_quotes(truth) -> None:
    quotes = []
    for i, expiry in enumerate((0.5, 1.0, 2.0, 3.0)):
        start = expiry + 0.05
        base = CapFloorQuote(expiry, 0.04, 0.01, "cap", True, f"q{i}", "ATM", start, start + 0.25)
        vol = model_normal_vol(base, CURVE, truth)
        quotes.append(CapFloorQuote(expiry, 0.04, vol, "cap", True, f"q{i}", "ATM", start,
                                    start + 0.25))
    fitted = calibrate_hw_params(CalibrationSet(tuple(quotes)), CURVE)
    assert abs(fitted.kappa - truth.kappa) < 1e-4
    assert abs(fitted.sigma - truth.sigma) < 1e-6


def test_quote_fixing_period_validation() -> None:
    with pytest.raises(ValueError, match="together"):
        CapFloorQuote(1.0, 0.04, 0.01, "cap", True, "x", "ATM", 1.1, None)
    with pytest.raises(ValueError, match="maturity <= fixing_start"):
        CapFloorQuote(1.0, 0.04, 0.01, "cap", True, "x", "ATM", 0.9, 1.15)
