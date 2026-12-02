"""Recombining Hull-White short-rate tree pricing interface."""

import math

import numpy as np

from sofr_hw.interfaces import HullWhiteParams, YieldCurve
from sofr_hw.pricing.instruments import CapFloorSchedule


class HullWhiteTree:
    """Hull-White (1994) trinomial tree for the Δt-period rate, fitted to the curve.

    Node rate ``R[m, j] = alpha[m] + j*dx``. Branching switches from (+1, 0, -1)
    to (0, -1, -2) at ``+jmax`` and (+2, +1, 0) at ``-jmax`` so probabilities
    stay positive; ``alpha`` is solved step by step with Arrow-Debreu prices so
    the tree reprices every market discount factor on its grid.
    """

    def __init__(self, curve: YieldCurve, params: HullWhiteParams, horizon: float, steps: int):
        self.dt = dt = horizon / steps
        self.steps = steps
        k = params.kappa
        m_drift = math.expm1(-k * dt)  # E[dx] = M * x
        variance = params.sigma ** 2 * -math.expm1(-2.0 * k * dt) / (2.0 * k)
        self.dx = math.sqrt(3.0 * variance)
        self.jmax = jmax = max(1, math.ceil(0.184 / -m_drift))
        j = np.arange(-jmax, jmax + 1)
        jm, jm2 = j * m_drift, (j * m_drift) ** 2
        # Columns: probability to the highest, middle and lowest child.
        probs = np.stack([1 / 6 + (jm2 + jm) / 2, 2 / 3 - jm2, 1 / 6 + (jm2 - jm) / 2], axis=1)
        mid = j.copy()
        top, bottom = j == jmax, j == -jmax
        probs[top] = np.stack([7 / 6 + (jm2 + 3 * jm) / 2, -1 / 3 - jm2 - 2 * jm,
                               1 / 6 + (jm2 + jm) / 2], axis=1)[top]
        probs[bottom] = np.stack([1 / 6 + (jm2 - jm) / 2, -1 / 3 - jm2 + 2 * jm,
                                  7 / 6 + (jm2 - 3 * jm) / 2], axis=1)[bottom]
        mid[top], mid[bottom] = jmax - 1, -jmax + 1
        self.probs = probs
        self.children = np.stack([mid + 1, mid, mid - 1], axis=1) + jmax  # array indices
        self.alpha = self._fit_alpha(curve)

    def _fit_alpha(self, curve: YieldCurve) -> np.ndarray:
        width = 2 * self.jmax + 1
        x = (np.arange(width) - self.jmax) * self.dx
        q = np.zeros(width)
        q[self.jmax] = 1.0
        alpha = np.empty(self.steps)
        for m in range(self.steps):
            target = curve.df((m + 1) * self.dt)
            alpha[m] = (math.log(np.sum(q * np.exp(-x * self.dt))) - math.log(target)) / self.dt
            weight = q * np.exp(-(alpha[m] + x) * self.dt)
            q_next = np.zeros(width)
            for col in range(3):
                np.add.at(q_next, self.children[:, col], weight * self.probs[:, col])
            q = q_next
        return alpha

    def discount_factors(self, m: int) -> np.ndarray:
        """One-step discount factor at every node of step ``m``."""
        x = (np.arange(2 * self.jmax + 1) - self.jmax) * self.dx
        return np.exp(-(self.alpha[m] + x) * self.dt)

    def roll_back(self, values: np.ndarray, m: int) -> np.ndarray:
        """Discounted expectation at step ``m`` of node values at step ``m+1``."""
        expected = np.einsum("jk,jk->j", self.probs, values[self.children])
        return self.discount_factors(m) * expected


def price_capfloor_tree(
    schedule: CapFloorSchedule,
    curve: YieldCurve,
    params: HullWhiteParams,
    time_steps_per_year: int = 48,
) -> float:
    """Price a cap or floor per $1 notional using a curve-fitted trinomial tree.

    Each caplet pays ``delta*max(L-K,0)`` at its payment date, which equals
    ``max(1-(1+K*delta)P(reset,pay), 0)`` at the reset date; ``P(reset,pay)`` is
    itself rolled back through the tree, so no closed form enters the price.
    """
    horizon = max(schedule.payment_times)
    steps = int(round(horizon * time_steps_per_year))
    tree = HullWhiteTree(curve, params, horizon, steps)

    def step_of(t: float) -> int:
        m = t / tree.dt
        if abs(m - round(m)) > 1e-6:
            raise ValueError(f"time {t} is not on the tree grid; adjust time_steps_per_year")
        return int(round(m))

    sign = 1.0 if schedule.option_type == "cap" else -1.0
    payoff_at: dict[int, np.ndarray] = {}
    for reset, pay, delta in zip(schedule.reset_times, schedule.payment_times,
                                 schedule.accrual_fractions):
        m_reset, m_pay = step_of(reset), step_of(pay)
        bond = np.ones(2 * tree.jmax + 1)
        for m in range(m_pay - 1, m_reset - 1, -1):
            bond = tree.roll_back(bond, m)
        caplet = np.maximum(sign * (1.0 - (1.0 + schedule.strike * delta) * bond), 0.0)
        payoff_at[m_reset] = payoff_at.get(m_reset, 0.0) + caplet

    value = np.zeros(2 * tree.jmax + 1)
    for m in range(steps - 1, -1, -1):
        if m + 1 in payoff_at:
            value = value + payoff_at[m + 1]
        value = tree.roll_back(value, m)
    if 0 in payoff_at:
        value = value + payoff_at[0]
    return float(value[tree.jmax])
