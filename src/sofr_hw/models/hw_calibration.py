"""In-sample-only calibration API for scalar Hull-White parameters."""

import numpy as np
from scipy.optimize import least_squares

from sofr_hw.interfaces import CalibrationSet, CapFloorQuote, HullWhiteParams, YieldCurve
from sofr_hw.models.hw_affine import (
    hw_capfloor_price,
    hw_futures_convexity,
    hw_futures_option_price,
)
from sofr_hw.pricing.instruments import implied_flat_normal_vol, implied_normal_vol

CAP_DT = 0.25  # conventions.yaml capfloor_accrual_dt
KAPPA_BOUNDS = (0.001, 2.0)  # conventions.yaml hull_white bounds
SIGMA_BOUNDS = (1e-6, 0.05)


def model_normal_vol(quote: CapFloorQuote, curve: YieldCurve, params: HullWhiteParams) -> float:
    """Hull-White price of the quoted instrument, expressed as a market normal vol."""
    if quote.fixing_start is None:
        price = hw_capfloor_price(curve, params.kappa, params.sigma, quote.strike,
                                  quote.maturity, CAP_DT, quote.option_type)
        return implied_flat_normal_vol(curve, price, quote.strike, quote.maturity, CAP_DT,
                                       quote.option_type)
    start, end, expiry = quote.fixing_start, quote.fixing_end, quote.maturity
    futures_rate = model_futures_rate(curve, params, start, end)
    price = hw_futures_option_price(curve, params, expiry, start, end, quote.strike,
                                    quote.option_type, futures_rate)
    return implied_normal_vol(price / curve.df(expiry), futures_rate, quote.strike, expiry,
                              quote.option_type)


def model_futures_rate(curve: YieldCurve, params: HullWhiteParams, start: float,
                       end: float) -> float:
    """SR3 futures rate implied by the curve forward plus the HW convexity adjustment."""
    return curve.simple_forward(start, end) + hw_futures_convexity(curve, params, start, end)


def calibrate_hw_params(
    calibration: CalibrationSet,
    curve: YieldCurve,
    initial: HullWhiteParams = HullWhiteParams(0.05, 0.01),
) -> HullWhiteParams:
    """Fit constant kappa and sigma to in-sample benchmark ATM quotes.

    The argument type is deliberately restricted to ``CalibrationSet`` to prevent
    full quote tables and held-out observations entering model calibration.
    The objective is the sum of squared normal-vol errors (in bp).
    """
    quotes = calibration.quotes

    def residuals(x: np.ndarray) -> np.ndarray:
        params = HullWhiteParams(float(x[0]), float(x[1]))
        return np.array([(model_normal_vol(q, curve, params) - q.volatility) * 1e4
                         for q in quotes])

    result = least_squares(
        residuals,
        x0=[initial.kappa, initial.sigma],
        bounds=([KAPPA_BOUNDS[0], SIGMA_BOUNDS[0]], [KAPPA_BOUNDS[1], SIGMA_BOUNDS[1]]),
        x_scale=[0.05, 0.005],
        xtol=1e-12, ftol=1e-12,
    )
    if not result.success:
        raise RuntimeError(f"Hull-White calibration failed: {result.message}")
    return HullWhiteParams(float(result.x[0]), float(result.x[1]))
