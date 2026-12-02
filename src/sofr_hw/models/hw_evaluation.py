"""Strict in-sample versus out-of-sample model audit."""

import pandas as pd

from sofr_hw.interfaces import CalibrationTestSplit, HullWhiteParams, YieldCurve
from sofr_hw.models.hw_calibration import model_normal_vol

BUCKETS = ("calibration", "oos_term_structure", "oos_moneyness")


def evaluate_hw_split(
    split: CalibrationTestSplit, curve: YieldCurve, params: HullWhiteParams
) -> pd.DataFrame:
    """Evaluate calibration fit and distinct term-structure/moneyness OOS errors.

    One row per quote, labelled by bucket; parameters are never refitted here.
    Vols are reported in bp; ``error_bp`` is model minus market.
    """
    buckets = {
        "calibration": split.calibration.quotes,
        "oos_term_structure": split.oos_term_structure,
        "oos_moneyness": split.oos_moneyness,
    }
    rows = []
    for bucket, quotes in buckets.items():
        for quote in quotes:
            model_vol = model_normal_vol(quote, curve, params)
            rows.append({
                "bucket": bucket,
                "quote_id": quote.quote_id,
                "option_type": quote.option_type,
                "moneyness": quote.moneyness,
                "maturity": quote.maturity,
                "strike_pct": quote.strike * 100.0,
                "market_vol_bp": quote.volatility * 1e4,
                "model_vol_bp": model_vol * 1e4,
                "error_bp": (model_vol - quote.volatility) * 1e4,
            })
    return pd.DataFrame(rows)


def summarize_errors(results: pd.DataFrame) -> pd.DataFrame:
    """Per-bucket count, mean error, RMSE and max absolute error (all bp)."""
    grouped = results.groupby("bucket", sort=False)["error_bp"]
    summary = pd.DataFrame({
        "n_quotes": grouped.size(),
        "mean_error_bp": grouped.mean(),
        "rmse_bp": grouped.apply(lambda e: (e ** 2).mean() ** 0.5),
        "max_abs_error_bp": grouped.apply(lambda e: e.abs().max()),
    })
    return summary.reindex([b for b in BUCKETS if b in summary.index])
