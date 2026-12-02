"""Schema and domain validation for externally sourced market data."""

from collections.abc import Mapping
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

_CAPFLOOR_COLUMNS = {"quote_id", "option_type", "maturity_years", "strike_pct",
                     "moneyness", "normal_vol_bp"}
_CONVENTION_KEYS = {"valuation_date", "history_start", "history_end", "rate_units",
                    "hull_white", "option_split"}


def validate_discount_curve_quotes(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate positive discount factors and strictly increasing year fractions."""
    missing = {"time", "discount_factor"} - set(frame.columns)
    if missing:
        raise ValueError(f"discount-curve frame missing columns: {sorted(missing)}")
    times = frame["time"].to_numpy(dtype=float)
    dfs = frame["discount_factor"].to_numpy(dtype=float)
    if np.any(times < 0.0) or np.any(np.diff(times) <= 0.0):
        raise ValueError("times must be nonnegative and strictly increasing")
    if np.any(~np.isfinite(dfs)) or np.any(dfs <= 0.0):
        raise ValueError("discount factors must be finite and strictly positive")
    return frame


def validate_capfloor_quotes(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate cap/floor quote schema, decimal units, and positive volatilities."""
    missing = _CAPFLOOR_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"cap/floor frame missing columns: {sorted(missing)}")
    if frame["quote_id"].duplicated().any():
        raise ValueError("quote_id values must be unique")
    if not frame["option_type"].isin(["cap", "floor"]).all():
        raise ValueError("option_type must be 'cap' or 'floor'")
    if not frame["moneyness"].isin(["ATM", "ITM", "OTM"]).all():
        raise ValueError("moneyness must be ATM, ITM or OTM")
    if (frame["maturity_years"] <= 0).any() or (frame["normal_vol_bp"] <= 0).any():
        raise ValueError("maturities and normal vols must be strictly positive")
    if (frame["normal_vol_bp"] < 1.0).any():
        raise ValueError("normal_vol_bp below 1bp: vols look like decimals, not bp")
    return frame


def validate_conventions(config: Mapping[str, Any]) -> None:
    """Validate required keys, date ordering, decimal units, and split conventions."""
    missing = _CONVENTION_KEYS - set(config)
    if missing:
        raise ValueError(f"conventions missing keys: {sorted(missing)}")
    start, end, valuation = (date.fromisoformat(str(config[k]))
                             for k in ("history_start", "history_end", "valuation_date"))
    if not start < end <= valuation:
        raise ValueError("require history_start < history_end <= valuation_date")
    if config["rate_units"] != "decimal":
        raise ValueError("rate_units must be 'decimal'")
    for key in ("kappa_bounds", "sigma_bounds"):
        low, high = config["hull_white"][key]
        if not 0.0 < low < high:
            raise ValueError(f"hull_white.{key} must satisfy 0 < low < high")
    for bucket in ("calibration", "oos_term_structure", "oos_moneyness"):
        if not config["option_split"][bucket].get("maturities"):
            raise ValueError(f"option_split.{bucket}.maturities must be non-empty")
