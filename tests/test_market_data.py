"""Adapters from CME (Databento) settlements to model conventions."""

import math
from datetime import date

import pandas as pd
import pytest

from sofr_hw.data.eris import eris_effective_date, eris_rate_changes, remaining_annuity
from sofr_hw.data.loaders import load_bloomberg_csv, tenor_years
from sofr_hw.data.synthetic import truth_valuation_curve
from sofr_hw.pricing.instruments import bachelier
from sofr_hw.pricing.market_quotes import (
    ACT360_TO_ACT365,
    sr3_curve_instruments,
    sr3_option_tables,
    sr3_reference_period,
    third_wednesday,
)

VAL = "2026-09-30"


def test_sr3_reference_period_and_imm_dates() -> None:
    assert third_wednesday(2026, 12) == date(2026, 12, 16)
    # SR3Z6 last trades 16 Mar 2027 and references 16 Dec 2026 -> 17 Mar 2027.
    assert sr3_reference_period("2027-03-16") == (date(2026, 12, 16), date(2027, 3, 17))
    assert sr3_reference_period("2026-12-15") == (date(2026, 9, 16), date(2026, 12, 16))


FUTURES_DAY = pd.DataFrame({
    "symbol": ["SR3U6", "SR3Z6", "SR3H7"],
    "settle": [96.0325, 95.70, 95.39],
    "expiration": ["2026-12-15", "2027-03-16", "2027-06-15"],
})


def test_sr3_curve_instruments_stub_and_strip() -> None:
    deposits, futures = sr3_curve_instruments(FUTURES_DAY, VAL)
    assert len(deposits) == 1 and len(futures) == 2
    assert deposits["rate"].iloc[0] == pytest.approx((100 - 96.0325) / 100 * 365 / 360)
    assert futures["start"].iloc[0] == pytest.approx(deposits["maturity"].iloc[0])
    assert futures["end"].iloc[0] == pytest.approx(futures["start"].iloc[1])


def test_sr3_option_vols_round_trip_and_european_parity() -> None:
    """Premiums built from a known normal vol give that vol back and zero parity residual."""
    curve = truth_valuation_curve()
    expiry_date, vol_360 = "2027-03-12", 0.0090
    expiry = (date.fromisoformat(expiry_date) - date(2026, 9, 30)).days / 365
    fut_360 = (100 - 95.70) / 100
    rows = []
    for strike_px in (94.6875, 95.1875, 95.6875, 96.1875, 96.6875):
        k_360 = (100 - strike_px) / 100
        for cp, kind in (("P", "cap"), ("C", "floor")):
            std = vol_360 * math.sqrt(expiry)
            premium = curve.df(expiry) * bachelier(fut_360, k_360, std, kind)
            rows.append({"expiration": expiry_date, "underlying": "SR3Z6", "call_put": cp,
                         "strike_px": strike_px, "premium_bp": premium * 1e4})
    quotes, parity = sr3_option_tables(pd.DataFrame(rows), FUTURES_DAY, curve, VAL)
    assert set(quotes["strike_offset_bp"]) == {-100, -50, 0, 50, 100}
    assert quotes["normal_vol_bp"].to_numpy() == pytest.approx(vol_360 * 1e4 * ACT360_TO_ACT365)
    assert parity["residual_bp"].abs().max() < 1e-9
    atm = quotes[quotes["strike_offset_bp"] == 0]
    assert set(atm["moneyness"]) == {"ATM"}
    itm_cap = quotes[(quotes["strike_offset_bp"] == -100) & (quotes["option_type"] == "cap")]
    assert itm_cap["moneyness"].item() == "ITM"


def test_eris_decoding_and_rate_change_sign() -> None:
    assert eris_effective_date("YIYZ26") == date(2026, 12, 16)
    annuity = remaining_annuity(date(2026, 12, 16), 10, date(2026, 9, 30))
    assert 7.5 < annuity < 8.5
    frame = pd.DataFrame({
        "date": ["2026-09-29", "2026-09-30"] * 2,
        "tenor": [10] * 4,
        "symbol": ["YIYZ26", "YIYZ26", "YIYH26", "YIYH26"],
        "settle": [94.00, 94.10, 90.0, 95.0],  # H26 jump must be ignored (lower OI)
        "open_interest": [1000.0, 1000.0, 10.0, 10.0],
    })
    changes = eris_rate_changes(frame, "2026-09-01", "2026-09-30")
    expected = -0.10 / (100 * remaining_annuity(date(2026, 12, 16), 10, date(2026, 9, 29)))
    assert changes.loc["2026-09-30", 10.0] == pytest.approx(expected)  # price up => rate down


def test_bloomberg_loader_renames_tickers(tmp_path) -> None:
    path = tmp_path / "usosfr.csv"
    path.write_text("date,USOSFRC Curncy,USOSFR10 Curncy\n2026-09-30,4.1,4.5\n")
    frame = load_bloomberg_csv(path)
    assert list(frame.columns) == [0.25, 10.0]
    assert frame.iloc[0].tolist() == pytest.approx([0.041, 0.045])
    assert tenor_years("9M") == 0.75
