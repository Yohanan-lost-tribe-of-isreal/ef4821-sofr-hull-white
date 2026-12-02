"""File I/O boundary for raw exports, processed datasets, and pipeline outputs."""

import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from sofr_hw.data.validators import validate_conventions

_TENOR_LABEL = re.compile(r"^(\d+)([MY])$")
# Bloomberg USOSFR ticker suffixes for sub-1Y tenors (USOSFRA = 1M ... USOSFRI = 9M).
_SUB_YEAR_TICKERS = {"A": "1M", "B": "2M", "C": "3M", "D": "4M", "E": "5M", "F": "6M",
                     "G": "7M", "H": "8M", "I": "9M"}


def tenor_years(label: str) -> float:
    """Convert a tenor label such as ``3M`` or ``10Y`` to a year fraction."""
    match = _TENOR_LABEL.match(label.strip().upper())
    if not match:
        raise ValueError(f"unrecognised tenor label: {label!r}")
    count, unit = int(match.group(1)), match.group(2)
    return count / 12.0 if unit == "M" else float(count)


def _normalise_ticker(column: str) -> str:
    """``USOSFR10 Curncy`` -> ``10Y``; ``USOSFRC Curncy`` -> ``3M``; labels pass through."""
    name = column.replace("Curncy", "").strip().upper()
    if not name.startswith("USOSFR"):
        return name
    suffix = name[len("USOSFR"):]
    if suffix.isdigit():
        return f"{int(suffix)}Y"
    if suffix in _SUB_YEAR_TICKERS:
        return _SUB_YEAR_TICKERS[suffix]
    raise ValueError(f"unrecognised USOSFR ticker: {column!r}")


def load_bloomberg_csv(path: Path) -> pd.DataFrame:
    """Load a manually exported Bloomberg USOSFR history (percent) as decimals.

    Rows are dates (``date`` column); columns are tickers or tenor labels.
    Returns a date-indexed frame whose columns are year-fraction maturities.
    """
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index.name = "date"
    labels = [_normalise_ticker(str(c)) for c in frame.columns]
    frame.columns = [tenor_years(label) for label in labels]
    frame = frame.sort_index(axis=1) / 100.0
    if frame.isna().all(axis=None):
        raise ValueError(f"{path} contains no rates")
    if not frame.index.is_monotonic_increasing:
        frame = frame.sort_index()
    if (frame.abs() > 0.5).any(axis=None):
        raise ValueError("rates above 50% after percent->decimal conversion; check units")
    return frame


def load_processed_parquet(path: Path) -> pd.DataFrame:
    """Read a processed Parquet dataset from the data boundary."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run pipelines/prepare_databento.py first")
    return pd.read_parquet(path)


def write_processed_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Persist validated processed data beneath ``data/processed/``."""
    if frame.empty:
        raise ValueError(f"refusing to write an empty table to {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def load_conventions(path: Path) -> dict[str, Any]:
    """Load and structurally validate the shared YAML project conventions."""
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    validate_conventions(config)
    return config
