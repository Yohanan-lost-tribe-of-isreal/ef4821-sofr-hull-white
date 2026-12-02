"""Bootstrap a market discount curve from SOFR instruments."""

from datetime import date

import numpy as np
import pandas as pd
from scipy.optimize import root

from sofr_hw.curves.curve_object import CubicSplineYieldCurve
from sofr_hw.curves.spline import fit_log_discount_spline
from sofr_hw.interfaces import YieldCurve

TOLERANCE = 1e-10  # max repricing error in decimal rate units (1e-6 bp)


def bootstrap_sofr_curve(
    deposits: pd.DataFrame,
    futures: pd.DataFrame,
    swaps: pd.DataFrame,
    valuation_date: str,
) -> YieldCurve:
    """Solve the spline curve that reprices every input instrument exactly.

    All inputs are in decimals and year fractions from ``valuation_date``; any
    frame may be empty.

    * ``deposits``: ``maturity``, ``rate`` -- simple rate ``(1/P(T)-1)/T``.
    * ``futures``: ``start``, ``end``, ``rate`` and optional ``convexity`` --
      the forward over [start, end] equals ``rate - convexity`` (futures rates
      sit above forwards; the adjustment comes from the short-rate model).
    * ``swaps``: ``maturity``, ``rate`` -- annual fixed vs annual float,
      ``S = (1-P(T)) / sum_i P(i)`` (single-curve, year-fraction convention).

    The unknowns are log discount factors at the instrument end dates and the
    interpolant is the same C² spline the curve exposes, so the curve reprices
    its inputs to ``TOLERANCE`` rather than only at the nodes.
    """
    deposits = _frame(deposits, ["maturity", "rate"])
    futures = _frame(futures, ["start", "end", "rate"])
    swaps = _frame(swaps, ["maturity", "rate"])
    if "convexity" not in futures:
        futures = futures.assign(convexity=0.0)
    if (swaps["maturity"] % 1.0 > 1e-9).any():
        raise ValueError("swap maturities must be whole years (annual schedule)")

    nodes = np.concatenate([deposits["maturity"], futures["end"], swaps["maturity"]])
    if len(nodes) < 2:
        raise ValueError("need at least two instruments")
    if len(np.unique(nodes)) != len(nodes):
        raise ValueError("instrument end dates must be distinct (one node per instrument)")
    order = np.argsort(nodes)
    nodes = nodes[order]
    if (futures["start"] < 0.0).any() or nodes[0] <= 0.0:
        raise ValueError("instrument times must be positive")

    def curve_from(log_dfs: np.ndarray) -> CubicSplineYieldCurve:
        spline = fit_log_discount_spline(np.r_[0.0, nodes], np.exp(np.r_[0.0, log_dfs]))
        return CubicSplineYieldCurve(date.fromisoformat(valuation_date), nodes[-1], spline)

    def residuals(log_dfs: np.ndarray) -> np.ndarray:
        curve = curve_from(log_dfs)
        out = [curve.simple_forward(0.0, t) - r for t, r in zip(deposits["maturity"],
                                                                 deposits["rate"])]
        out += [curve.simple_forward(s, e) - (r - c) for s, e, r, c in zip(
            futures["start"], futures["end"], futures["rate"], futures["convexity"])]
        for t, r in zip(swaps["maturity"], swaps["rate"]):
            annuity = sum(curve.df(float(i)) for i in range(1, int(round(t)) + 1))
            out.append((1.0 - curve.df(float(t))) / annuity - r)
        return np.asarray(out)

    guess = -0.04 * nodes  # flat 4% start; Newton converges in a handful of steps
    solution = root(residuals, guess, method="hybr", options={"xtol": 1e-14})
    error = np.max(np.abs(residuals(solution.x)))
    if error > TOLERANCE:
        raise RuntimeError(f"bootstrap failed to reprice inputs (max error {error:.2e})")
    return curve_from(solution.x)


def _frame(frame: pd.DataFrame | None, columns: list[str]) -> pd.DataFrame:
    if frame is None or len(frame) == 0:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in columns})
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"instrument frame missing columns: {sorted(missing)}")
    return frame.reset_index(drop=True)
