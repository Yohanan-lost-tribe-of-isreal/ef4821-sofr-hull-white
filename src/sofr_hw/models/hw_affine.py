"""Affine zero-coupon bond pricing and closed-form options in one-factor Hull-White.

Model: ``dr = (theta(t) - kappa r) dt + sigma dW`` under the risk-neutral measure,
with ``theta`` fitted so model discount factors equal the market curve at t=0.
Write ``r(t) = x(t) + phi(t)`` with ``x`` an OU process started at 0; every
formula below follows from ``x`` being Gaussian.
"""

import math

from scipy.stats import norm

from sofr_hw.interfaces import HullWhiteParams, YieldCurve
from sofr_hw.pricing.instruments import capfloor_schedule

_FD_STEP = 1e-4


def hw_b(kappa: float, t: float, maturity: float) -> float:
    """``B(t,T) = (1 - exp(-kappa (T-t))) / kappa``."""
    return -math.expm1(-kappa * (maturity - t)) / kappa


def hw_bond_price(
    curve: YieldCurve, params: HullWhiteParams, t: float, maturity: float, short_rate: float
) -> float:
    """Return P(t,T)=A(t,T)exp(-B(t,T)r_t) calibrated to the initial curve.

    ``B(t,T)=(1-exp(-kappa*(T-t)))/kappa``; the deterministic ``A`` term is
    chosen so model bond prices reproduce the market discount curve at t=0.
    """
    if maturity < t:
        raise ValueError("maturity must not precede t")
    k, s = params.kappa, params.sigma
    b = hw_b(k, t, maturity)
    log_a = (math.log(curve.df(maturity) / curve.df(t)) + b * curve.inst_forward(t)
             - s * s / (4.0 * k) * -math.expm1(-2.0 * k * t) * b * b)
    return math.exp(log_a - b * short_rate)


def hw_theta(curve: YieldCurve, params: HullWhiteParams, t: float) -> float:
    """Return theta(t)=f'(0,t)+kappa*f(0,t)+sigma²/(2*kappa)*(1-exp(-2*kappa*t))."""
    k, s = params.kappa, params.sigma
    lo, hi = max(t - _FD_STEP, 0.0), min(t + _FD_STEP, curve.max_maturity)
    slope = (curve.inst_forward(hi) - curve.inst_forward(lo)) / (hi - lo)
    return slope + k * curve.inst_forward(t) + s * s / (2.0 * k) * -math.expm1(-2.0 * k * t)


def zcb_option(curve: YieldCurve, params: HullWhiteParams, expiry: float, maturity: float,
               strike: float, kind: str) -> float:
    """Price at 0 of a call ('call') or put ('put') at ``expiry`` on P(expiry, maturity)."""
    k, s = params.kappa, params.sigma
    p_s, p_t = curve.df(expiry), curve.df(maturity)
    sig_p = s * math.sqrt(-math.expm1(-2.0 * k * expiry) / (2.0 * k)) * hw_b(k, expiry, maturity)
    h = math.log(p_t / (p_s * strike)) / sig_p + 0.5 * sig_p
    if kind == "call":
        return p_t * norm.cdf(h) - strike * p_s * norm.cdf(h - sig_p)
    return strike * p_s * norm.cdf(-h + sig_p) - p_t * norm.cdf(-h)


def hw_caplet_price(curve: YieldCurve, params: HullWhiteParams, reset: float, pay: float,
                    strike: float, option_type: str) -> float:
    """Caplet = (1+K d) ZBP(reset, pay, 1/(1+K d)); floorlet uses the ZB call."""
    delta = pay - reset
    x = 1.0 / (1.0 + strike * delta)
    kind = "put" if option_type == "cap" else "call"
    return (1.0 + strike * delta) * zcb_option(curve, params, reset, pay, x, kind)


def hw_capfloor_price(
    curve: YieldCurve, kappa: float, sigma: float, strike: float, maturity: float, dt: float,
    option_type: str,
) -> float:
    """One-factor Hull-White cap/floor price per $1 notional (ZCB-option formula)."""
    params = HullWhiteParams(kappa, sigma)
    resets, pays = capfloor_schedule(maturity, dt)
    return sum(hw_caplet_price(curve, params, s, t, strike, option_type)
               for s, t in zip(resets, pays))


def _integrated_variance(k: float, s: float, a: float) -> float:
    """Var[int_0^a x(u) du] = s²/k² (a - B - k B²/2) for the OU factor x.

    ``a - B`` is formed with expm1 so the expression stays accurate as kappa -> 0.
    """
    b = -math.expm1(-k * a) / k
    a_minus_b = (k * a + math.expm1(-k * a)) / k
    return s * s / (k * k) * (a_minus_b - 0.5 * k * b * b)


def hw_futures_convexity(curve: YieldCurve, params: HullWhiteParams, start: float,
                         end: float) -> float:
    """Futures rate minus forward rate for a compounded-in-arrears SOFR period.

    A daily-margined future pays the risk-neutral expectation of
    ``(exp(int_start^end r) - 1) / tau``. With ``X = int_start^end x``,
    ``E[e^X] = P(0,s)/P(0,e) * exp(C)`` where ``C = V(e) - V(s) - Cov(Y_s, X)``.
    """
    k, s = params.kappa, params.sigma
    tau = end - start
    cov = (s * s / (2.0 * k ** 3) * (math.exp(-k * start) - math.exp(-k * end))
           * (math.exp(k * start) + math.exp(-k * start) - 2.0))
    c = _integrated_variance(k, s, end) - _integrated_variance(k, s, start) - cov
    return curve.df(start) / curve.df(end) * math.expm1(c) / tau


def hw_futures_rate_vol(params: HullWhiteParams, expiry: float, start: float,
                        end: float) -> float:
    """Total (not annualised) std-dev of ln(1 + tau R_fut) at option expiry."""
    if expiry > start:
        raise ValueError("option must expire before the futures reference period starts")
    k, s = params.kappa, params.sigma
    b = (math.exp(-k * (start - expiry)) - math.exp(-k * (end - expiry))) / k
    return b * s * math.sqrt(-math.expm1(-2.0 * k * expiry) / (2.0 * k))


def hw_futures_option_price(curve: YieldCurve, params: HullWhiteParams, expiry: float,
                            start: float, end: float, strike: float, option_type: str,
                            futures_rate: float) -> float:
    """Price per unit rate notional of an option on a SOFR futures rate.

    ``1 + tau R_fut(expiry)`` is lognormal with mean ``1 + tau futures_rate`` (the
    futures rate is a Q-martingale), so the payoff is a Black call/put with
    forward ``1 + tau F`` and strike ``1 + tau K``. 'cap' = call on the rate (a
    put on the futures price); premium is paid up front, discounted to ``expiry``.
    """
    tau = end - start
    fwd, k_shift = 1.0 + tau * futures_rate, 1.0 + tau * strike
    v = hw_futures_rate_vol(params, expiry, start, end)
    d1 = (math.log(fwd / k_shift) + 0.5 * v * v) / v
    d2 = d1 - v
    if option_type == "cap":
        black = fwd * norm.cdf(d1) - k_shift * norm.cdf(d2)
    else:
        black = k_shift * norm.cdf(-d2) - fwd * norm.cdf(-d1)
    return curve.df(expiry) * black / tau
