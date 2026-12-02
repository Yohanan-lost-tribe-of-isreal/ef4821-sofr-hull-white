"""SOFR caplet, cap, and floor instrument definitions and model-free pricing."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from sofr_hw.interfaces import YieldCurve


@dataclass(frozen=True)
class CapFloorSchedule:
    """Reset/payment schedule with decimal strike and year-fraction accruals."""

    reset_times: tuple[float, ...]
    payment_times: tuple[float, ...]
    accrual_fractions: tuple[float, ...]
    strike: float
    option_type: str

    def __post_init__(self) -> None:
        """Require aligned, ordered periods and a known option type."""
        if not len(self.reset_times) == len(self.payment_times) == len(self.accrual_fractions):
            raise ValueError("schedule arrays must have equal length")
        if any(p <= r for r, p in zip(self.reset_times, self.payment_times)):
            raise ValueError("each payment must follow its reset")
        if self.option_type not in ("cap", "floor"):
            raise ValueError("option_type must be 'cap' or 'floor'")


def capfloor_schedule(maturity: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Reset and payment times, first caplet (fixed at t=0) excluded."""
    n = int(round(maturity / dt))
    pay = dt * np.arange(2, n + 1, dtype=float)
    return pay - dt, pay


def make_capfloor(maturity: float, strike: float, option_type: str, dt: float = 0.25
                  ) -> CapFloorSchedule:
    """Standard spot-starting cap/floor schedule (quarterly, first caplet excluded)."""
    resets, pays = capfloor_schedule(maturity, dt)
    return CapFloorSchedule(tuple(resets), tuple(pays), (dt,) * len(pays), strike, option_type)


def capfloor_cashflows(
    schedule: CapFloorSchedule, curve: YieldCurve, forwards: Sequence[float]
) -> tuple[float, ...]:
    """Return discounted expected floating-leg option cashflows per $1 notional.

    A caplet amount is ``delta * max(L-K,0)``; a floorlet is
    ``delta * max(K-L,0)``. All rates and strikes are decimal-valued.
    """
    if len(forwards) != len(schedule.payment_times):
        raise ValueError("need one forward per caplet period")
    sign = 1.0 if schedule.option_type == "cap" else -1.0
    return tuple(
        delta * max(sign * (rate - schedule.strike), 0.0) * curve.df(pay)
        for rate, delta, pay in zip(forwards, schedule.accrual_fractions, schedule.payment_times)
    )


def atm_strike(curve: YieldCurve, maturity: float, dt: float) -> float:
    """Forward swap rate over the cap's caplet periods (the ATM strike)."""
    resets, pays = capfloor_schedule(maturity, dt)
    dfs = np.array([curve.df(t) for t in pays])
    return (curve.df(resets[0]) - dfs[-1]) / (dt * dfs.sum())


def bachelier(forward: float, strike: float, std: float, option_type: str) -> float:
    """Undiscounted Bachelier price of a call ('cap') or put ('floor') on a rate."""
    if std <= 0.0:
        return max(forward - strike, 0.0) if option_type == "cap" else max(strike - forward, 0.0)
    d = (forward - strike) / std
    if option_type == "cap":
        return (forward - strike) * norm.cdf(d) + std * norm.pdf(d)
    return (strike - forward) * norm.cdf(-d) + std * norm.pdf(d)


def implied_normal_vol(undiscounted_price: float, forward: float, strike: float,
                       expiry: float, option_type: str) -> float:
    """Invert a single-period Bachelier price to an annualised normal vol (decimal)."""
    intrinsic = bachelier(forward, strike, 0.0, option_type)
    if undiscounted_price <= intrinsic + 1e-14:
        raise ValueError("price at or below intrinsic value; no implied vol")
    return brentq(lambda v: bachelier(forward, strike, v * math.sqrt(expiry), option_type)
                  - undiscounted_price, 1e-7, 0.2, xtol=1e-14, maxiter=200)


def bachelier_capfloor_price(
    curve: YieldCurve, normal_vol: float, strike: float, maturity: float, dt: float,
    option_type: str,
) -> float:
    """Cap/floor price per $1 notional using one flat normal (bp) vol."""
    resets, pays = capfloor_schedule(maturity, dt)
    total = 0.0
    for s, t in zip(resets, pays):
        fwd = curve.simple_forward(s, t)
        total += dt * curve.df(t) * bachelier(fwd, strike, normal_vol * math.sqrt(s), option_type)
    return total


def implied_flat_normal_vol(
    curve: YieldCurve, price: float, strike: float, maturity: float, dt: float, option_type: str
) -> float:
    """Invert a cap/floor price to a flat normal vol (decimal)."""

    def objective(v: float) -> float:
        return bachelier_capfloor_price(curve, v, strike, maturity, dt, option_type) - price

    return brentq(objective, 1e-6, 0.2, xtol=1e-14, maxiter=200)
