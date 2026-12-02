"""Normalize market cap/floor quotes into domain types.

Also adapts CME SR3 futures and options settlements to the model conventions:

* SR3 rate = 100 - price, compounded SOFR over the reference quarter (third
  Wednesday to third Wednesday), quoted ACT/360. The model uses ACT/365 year
  fractions, so market rates, strikes, premiums and vols are scaled by 365/360.
* A put on the futures price pays ``max(R-K, 0)``: a caplet ("cap"). A call on
  the price is a floorlet ("floor"). Premiums are in bp of rate.
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import pandas as pd

from sofr_hw.data.validators import validate_capfloor_quotes
from sofr_hw.interfaces import CapFloorQuote, Moneyness, OptionType, YieldCurve
from sofr_hw.pricing.instruments import implied_normal_vol
from sofr_hw.pricing.parity import cap_floor_parity_value

ACT360_TO_ACT365 = 365.0 / 360.0


def quotes_from_frame(frame: pd.DataFrame) -> tuple[CapFloorQuote, ...]:
    """Convert normalized rows to immutable quotes, preserving decimal units.

    Required columns: ``quote_id, option_type, maturity_years, strike_pct,
    moneyness, normal_vol_bp``; optional ``fixing_start, fixing_end`` (years).
    """
    validate_capfloor_quotes(frame)
    has_fixing = {"fixing_start", "fixing_end"} <= set(frame.columns)
    quotes = []
    for row in frame.itertuples(index=False):
        option_type: OptionType = row.option_type
        moneyness: Moneyness = row.moneyness
        quotes.append(CapFloorQuote(
            maturity=float(row.maturity_years),
            strike=float(row.strike_pct) / 100.0,
            volatility=float(row.normal_vol_bp) / 1e4,
            option_type=option_type,
            is_atm=moneyness == "ATM",
            quote_id=str(row.quote_id),
            moneyness=moneyness,
            fixing_start=float(row.fixing_start) if has_fixing else None,
            fixing_end=float(row.fixing_end) if has_fixing else None,
        ))
    return tuple(quotes)


def moneyness_label(option_type: str, offset_bp: float) -> Moneyness:
    """Caps are ITM below ATM; floors are ITM above ATM."""
    if offset_bp == 0:
        return "ATM"
    below = offset_bp < 0
    if option_type == "cap":
        return "ITM" if below else "OTM"
    return "OTM" if below else "ITM"


def third_wednesday(year: int, month: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(2 - first.weekday()) % 7 + 14)


def sr3_reference_period(expiration: str) -> tuple[date, date]:
    """Reference quarter of an SR3 contract from its last trading day.

    Trading stops the business day before the third Wednesday that ends the
    quarter; the quarter starts on the third Wednesday three months earlier.
    """
    last = date.fromisoformat(expiration[:10])
    end = third_wednesday(last.year, last.month)
    start_month = (last.month - 4) % 12 + 1
    start_year = last.year - (1 if last.month <= 3 else 0)
    return third_wednesday(start_year, start_month), end


def year_fraction(valuation_date: date, d: date) -> float:
    return (d - valuation_date).days / 365.0


def sr3_curve_instruments(futures_day: pd.DataFrame, valuation_date: str
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deposit stub and futures strip for ``bootstrap_sofr_curve`` from one day's SR3.

    The contract whose quarter is in progress becomes a simple-rate deposit to
    its quarter end. shortcut: assumes SOFR already fixed this quarter equals
    the futures rate (no daily SOFR fixings in the data); add fixings to refine.
    """
    val = date.fromisoformat(valuation_date)
    rows = []
    for row in futures_day.itertuples(index=False):
        start, end = sr3_reference_period(row.expiration)
        if end <= val:
            continue
        rows.append({"symbol": row.symbol, "start": year_fraction(val, start),
                     "end": year_fraction(val, end),
                     "rate": (100.0 - row.settle) / 100.0 * ACT360_TO_ACT365})
    strip = pd.DataFrame(rows).sort_values("end", ignore_index=True)
    live = strip["start"] <= 0.0
    if live.sum() != 1:
        raise ValueError("expected exactly one SR3 contract in its reference quarter")
    deposits = strip.loc[live, ["end", "rate"]].rename(columns={"end": "maturity"})
    futures = strip.loc[~live].reset_index(drop=True)
    if (futures["start"].iloc[0] - deposits["maturity"].iloc[0]) > 1e-9:
        raise ValueError("gap between the stub and the first futures quarter")
    return deposits.reset_index(drop=True), futures


def sr3_option_tables(options: pd.DataFrame, futures_day: pd.DataFrame, curve: YieldCurve,
                      valuation_date: str, offsets_bp: tuple[int, ...] = (-100, -50, 0, 50, 100)
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (normalized vol quotes, put-call parity table) for one settlement date.

    Vol quotes: at the strike nearest the futures rate (ATM) and at rate offsets
    ``offsets_bp``, the implied normal vol comes from the out-of-the-money option
    (European formula; early-exercise value of OTM options is negligible) and is
    used for both the cap and the floor, as in a market vol surface.
    Parity table: every strike with both premiums, residual ``C-F-D(F-K)`` in bp
    using the curve discount factor ``D`` to expiry (European parity).
    """
    val = date.fromisoformat(valuation_date)
    settle = futures_day.set_index("symbol")
    quote_rows, parity_rows = [], []
    for (expiration, underlying), group in options.groupby(["expiration", "underlying"]):
        start, end = sr3_reference_period(settle.loc[underlying, "expiration"])
        expiry, t1, t2 = (year_fraction(val, d) for d in
                          (date.fromisoformat(expiration), start, end))
        if expiry <= 0.0:
            continue
        fut = (100.0 - settle.loc[underlying, "settle"]) / 100.0 * ACT360_TO_ACT365
        disc = curve.df(expiry)
        book = group.pivot_table(index="strike_px", columns="call_put", values="premium_bp")
        book = book.dropna()
        # Offsets are matched on the exchange's ACT/360 strike grid, then rescaled.
        quoted = (100.0 - book.index.to_numpy()) / 100.0
        book.index = quoted * ACT360_TO_ACT365  # rate strikes
        book = book.sort_index() * ACT360_TO_ACT365 / 1e4  # premiums per unit notional
        quoted = sorted(quoted)
        for strike, (cap, floor) in zip(book.index, book[["P", "C"]].to_numpy()):
            parity_rows.append({
                "expiration": expiration, "underlying": underlying, "expiry": expiry,
                "strike_pct": strike * 100.0, "futures_rate_pct": fut * 100.0,
                "moneyness_bp": (strike - fut) * 1e4,
                "cap_premium_bp": cap * 1e4, "floor_premium_bp": floor * 1e4,
                "discount_factor": disc,
                "residual_bp": cap_floor_parity_value(cap, floor, strike, disc, fut) * 1e4,
            })
        atm = min(quoted, key=lambda k: abs(k * ACT360_TO_ACT365 - fut))
        for offset in offsets_bp:
            target = atm + offset / 1e4
            listed = min(quoted, key=lambda k: abs(k - target))
            if abs(listed - target) > 1e-9:
                continue  # strike not listed at this offset
            strike = book.index[abs(book.index - listed * ACT360_TO_ACT365).argmin()]
            otm_type = "cap" if strike >= fut else "floor"
            premium = book.loc[strike, "P" if otm_type == "cap" else "C"]
            try:
                vol = implied_normal_vol(premium / disc, fut, strike, expiry, otm_type)
            except ValueError:
                continue  # premium at/below intrinsic (tick rounding deep OTM)
            for option_type in ("cap", "floor"):
                quote_rows.append({
                    "quote_id": f"{option_type}-{underlying}-{expiration}-{offset:+04d}bp",
                    "option_type": option_type, "maturity_years": expiry,
                    "strike_pct": strike * 100.0, "strike_offset_bp": offset,
                    "moneyness": moneyness_label(option_type, offset),
                    "normal_vol_bp": vol * 1e4, "fixing_start": t1, "fixing_end": t2,
                    "futures_rate_pct": fut * 100.0, "underlying": underlying,
                    "expiration": expiration,
                    "premium_bp": book.loc[strike, "P" if option_type == "cap" else "C"] * 1e4,
                })
    quotes = pd.DataFrame(quote_rows).sort_values(["maturity_years", "strike_offset_bp",
                                                   "option_type"], ignore_index=True)
    if not math.isfinite(quotes["normal_vol_bp"].sum()):
        raise ValueError("non-finite implied vols")
    return quotes, pd.DataFrame(parity_rows)
