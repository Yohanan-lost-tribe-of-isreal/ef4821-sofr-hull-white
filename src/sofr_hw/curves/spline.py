"""C² interpolation and derivatives for market discount and forward curves."""

import numpy as np
from scipy.interpolate import CubicSpline


def fit_log_discount_spline(times: np.ndarray, discount_factors: np.ndarray) -> CubicSpline:
    """Fit a C² cubic spline to log discount factors.

    The interpolant is ``g(t)=ln(P^mkt(0,t))``; its instantaneous forward is
    ``f(0,t)=-g'(t)``. Preconditions: increasing nonnegative times and positive
    discount factors with ``P(0)=1``.
    """
    times = np.asarray(times, dtype=float)
    discount_factors = np.asarray(discount_factors, dtype=float)
    if times.ndim != 1 or times.shape != discount_factors.shape or len(times) < 3:
        raise ValueError("need matching 1-D arrays with at least three points")
    if times[0] != 0.0 or discount_factors[0] != 1.0:
        raise ValueError("the first node must be (t=0, P=1)")
    if np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be strictly increasing")
    if np.any(discount_factors <= 0.0):
        raise ValueError("discount factors must be strictly positive")
    # Natural end conditions: zero forward slope at both ends, no extrapolation wiggle.
    return CubicSpline(times, np.log(discount_factors), bc_type="natural")
