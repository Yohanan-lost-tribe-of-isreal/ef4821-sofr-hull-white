"""Daily SOFR swap-rate changes from Eris SOFR swap-future settlements.

An Eris contract is a futures-wrapped SOFR swap with a fixed coupon:
``price = 100 + NPV(receive fixed) + accrued terms``. Coupons are not in the
data, so rate *levels* cannot be recovered, but the daily change of the par
rate is ``dS = -dP / (100 * A)`` where ``A`` is the swap's remaining annuity.
"""

from __future__ import annotations

import math
import re
from datetime import date

import numpy as np
import pandas as pd

from sofr_hw.pricing.market_quotes import third_wednesday

_MONTH_CODES = {c: i + 1 for i, c in enumerate("FGHJKMNQUVXZ")}
_SYMBOL = re.compile(r"^YI[A-Z]([FGHJKMNQUVXZ])(\d\d)$")
# shortcut: annuities use a flat 4% discount rate (rate levels are unknown);
# a 1% level error scales a 10Y change by ~5%. Upgrade with a historical curve.
ANNUITY_RATE = 0.04


def eris_effective_date(symbol: str) -> date:
    """Swap start date: the IMM (third Wednesday) date of the contract month."""
    match = _SYMBOL.match(symbol)
    if not match:
        raise ValueError(f"not an Eris outright symbol: {symbol}")
    return third_wednesday(2000 + int(match.group(2)), _MONTH_CODES[match.group(1)])


def remaining_annuity(effective: date, tenor: int, on: date, rate: float = ANNUITY_RATE) -> float:
    """Annual-pay fixed-leg annuity (per unit rate) of the payments still to come."""
    times = [(effective.replace(year=effective.year + i) - on).days / 365.0
             for i in range(1, tenor + 1)]
    return sum(math.exp(-rate * t) for t in times if t > 0.0)


def eris_rate_changes(eris: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Daily par-rate changes (decimal), rows = dates, columns = tenor in years.

    Each day uses the contract with the largest open interest on the previous
    day (no look-ahead) and differences that same contract's settlements.
    """
    frames = {}
    for tenor, group in eris.groupby("tenor"):
        prices = group.pivot(index="date", columns="symbol", values="settle").sort_index()
        oi = group.pivot(index="date", columns="symbol", values="open_interest")
        oi = oi.reindex(index=prices.index, columns=prices.columns).fillna(0.0)
        front = oi.shift(1).iloc[1:].idxmax(axis=1)
        dp = prices.diff().iloc[1:]
        rows = {}
        for day, symbol in front.items():
            change = dp.at[day, symbol]
            if not np.isfinite(change):
                continue
            prev = prices.index[prices.index.get_loc(day) - 1]
            annuity = remaining_annuity(eris_effective_date(symbol), int(tenor),
                                        date.fromisoformat(prev))
            if annuity > 0.0:  # contract matured: no payments left
                rows[day] = -change / (100.0 * annuity)
        frames[float(tenor)] = pd.Series(rows)
    panel = pd.DataFrame(frames).sort_index(axis=1)
    panel.index = pd.to_datetime(panel.index)
    panel.index.name = "date"
    return panel.loc[start:end].dropna()
