"""Concrete market curve adapting spline functions to the YieldCurve contract."""

import math
from datetime import date

from scipy.interpolate import CubicSpline

from sofr_hw.interfaces import YieldCurve

_EDGE = 1e-12


class CubicSplineYieldCurve:
    """YieldCurve backed by a C² log-discount cubic spline."""

    def __init__(self, valuation_date: date, max_maturity: float, log_discount_spline: CubicSpline):
        """Store the valuation date, supported horizon, and fitted spline."""
        if max_maturity <= 0.0:
            raise ValueError("max_maturity must be positive")
        self._valuation_date = valuation_date
        self._max_maturity = float(max_maturity)
        self._g = log_discount_spline
        self._dg = log_discount_spline.derivative()

    @property
    def valuation_date(self) -> date:
        """Return the curve valuation date."""
        return self._valuation_date

    @property
    def max_maturity(self) -> float:
        """Return the maximum supported year-fraction maturity."""
        return self._max_maturity

    def _check(self, t: float) -> None:
        if not -_EDGE <= t <= self._max_maturity + _EDGE:
            raise ValueError(f"maturity {t} outside [0, {self._max_maturity}]")

    def df(self, t: float) -> float:
        """Return P^mkt(0,t), requiring 0 <= t <= max_maturity."""
        self._check(t)
        return 1.0 if t == 0.0 else math.exp(float(self._g(t)))

    def zero_rate(self, t: float) -> float:
        """Return the continuously compounded zero rate in decimal units."""
        self._check(t)
        return self.inst_forward(0.0) if t == 0.0 else -float(self._g(t)) / t

    def inst_forward(self, t: float) -> float:
        """Return -d/dt ln P^mkt(0,t), smooth through second order."""
        self._check(t)
        return -float(self._dg(t))

    def simple_forward(self, t1: float, t2: float) -> float:
        """Return (P(0,t1)/P(0,t2)-1)/(t2-t1) for t2 > t1."""
        if t2 <= t1:
            raise ValueError("t2 must be greater than t1")
        return (self.df(t1) / self.df(t2) - 1.0) / (t2 - t1)


def require_yield_curve(curve: YieldCurve) -> YieldCurve:
    """Validate and return an object conforming to the shared curve protocol."""
    if not isinstance(curve, YieldCurve):
        raise TypeError(f"{type(curve).__name__} does not implement YieldCurve")
    if abs(curve.df(0.0) - 1.0) > 1e-12:
        raise ValueError("curve must satisfy P(0,0)=1")
    if not curve.df(curve.max_maturity) > 0.0:
        raise ValueError("discount factors must be positive over the curve domain")
    return curve
