"""Model-free cap-floor parity calculations."""

from sofr_hw.interfaces import YieldCurve
from sofr_hw.pricing.instruments import atm_strike, capfloor_schedule


def cap_floor_parity_value(
    cap_price: float,
    floor_price: float,
    strike: float,
    annuity: float,
    forward_swap_rate: float,
) -> float:
    """Return the parity residual C-F-A(F-K) for unit notional.

    The model-free identity is ``C-F=A(F-K)`` for matched cap/floor terms.
    Prices are per $1 notional, and rates, strikes, and annuity are decimals/year.
    For a single SR3 option pair, ``annuity`` is the discount factor to expiry and
    ``forward_swap_rate`` is the futures rate.
    """
    if annuity <= 0.0:
        raise ValueError("annuity must be positive")
    return cap_price - floor_price - annuity * (forward_swap_rate - strike)


def cap_floor_parity_from_curve(
    cap_price: float, floor_price: float, strike: float, curve: YieldCurve,
    maturity: float, dt: float = 0.25,
) -> float:
    """Evaluate the cap-floor parity residual using curve-implied forward and annuity."""
    _, pays = capfloor_schedule(maturity, dt)
    annuity = dt * sum(curve.df(float(t)) for t in pays)
    return cap_floor_parity_value(cap_price, floor_price, strike, annuity,
                                  atm_strike(curve, maturity, dt))
