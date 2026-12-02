"""Extract compact settlement tables from raw Databento GLBX.MDP3 CSV exports.

The raw exports are several GB of CME "statistics" messages. This keeps only
what the study needs and writes small Parquet files to ``data/processed/``:

* ``sr3_futures.parquet``  daily SR3 outright settlements + contract expiry
* ``sr3_options.parquet``  SR3 option settlements on the valuation date
* ``eris.parquet``         daily Eris SOFR swap-future settlements + open interest

Usage::

    python pipelines/prepare_databento.py --raw-dir data/raw/databento

``--raw-dir`` is the folder holding the three dataset folders as delivered
("3 Month SOFR futures", "Eris SOFR Swap Futures (...)", ...). Raw and processed
market data are gitignored; each teammate rebuilds from their own copy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sofr_hw.data.loaders import load_conventions, write_processed_parquet  # noqa: E402

SR3 = "3 Month SOFR futures"
SETTLEMENT, OPEN_INTEREST = 3, 9  # Databento StatType codes
STAT_COLS = ["ts_recv", "instrument_id", "ts_ref", "price", "quantity", "stat_type", "symbol"]
ERIS_TENORS = {"1y": 1, "2y": 2, "3y": 3, "4y": 4, "5y": 5, "7y": 7, "10y": 10, "12y": 12,
               "15y": 15, "20y": 20, "30y": 30}


def _one(raw_dir: Path, pattern: str) -> Path:
    matches = sorted(raw_dir.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one file for {pattern!r}, found {matches}")
    return matches[0]


def read_stats(path: Path, stat_types: set[int], date_from: str | None = None,
               date_on: str | None = None) -> pd.DataFrame:
    """Final value per (instrument, trade date) for the requested stat types."""
    parts = []
    dtypes = {"symbol": str, "ts_ref": str}
    for chunk in pd.read_csv(path, usecols=STAT_COLS, chunksize=2_000_000, dtype=dtypes):
        chunk = chunk[chunk["stat_type"].isin(stat_types) & chunk["ts_ref"].notna()]
        chunk = chunk.assign(date=chunk["ts_ref"].str[:10])
        if date_from:
            chunk = chunk[chunk["date"] >= date_from]
        if date_on:
            chunk = chunk[chunk["date"] == date_on]
        parts.append(chunk)
    frame = pd.concat(parts, ignore_index=True).sort_values("ts_recv")
    # Preliminary settlements are re-sent as final later the same day: keep the last.
    return frame.drop_duplicates(["instrument_id", "stat_type", "date"], keep="last")


def read_definitions(path: Path, cols: list[str], ids: set[int] | None = None) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=1_000_000, dtype=str):
        parts.append(chunk if ids is None else chunk[chunk["instrument_id"].astype(int).isin(ids)])
    out = pd.concat(parts).drop_duplicates("instrument_id", keep="last")
    return out.astype({"instrument_id": "int64"})


def sr3_futures(raw_dir: Path) -> pd.DataFrame:
    stats = read_stats(_one(raw_dir, f"{SR3}/Three-Month SOFR Futures Statistics/*.csv"),
                       {SETTLEMENT})
    stats = stats[stats["symbol"].str.fullmatch(r"SR3[HMUZ]\d")]
    defs = read_definitions(
        _one(raw_dir, f"{SR3}/Three-Month SOFR Futures Definition/*.csv"),
        ["instrument_id", "expiration"], set(stats["instrument_id"]))
    out = stats.merge(defs, on="instrument_id", how="left")
    if out["expiration"].isna().any():
        raise ValueError("SR3 futures settlement without a definition record")
    out["expiration"] = out["expiration"].str[:10]
    return out[["date", "symbol", "price", "expiration"]].rename(columns={"price": "settle"})


def sr3_options(raw_dir: Path, valuation_date: str) -> pd.DataFrame:
    stats = read_stats(
        _one(raw_dir, f"{SR3}/Options on Three-Month SOFR Futures Statistics/*.csv"),
        {SETTLEMENT}, date_on=valuation_date)
    defs = read_definitions(
        _one(raw_dir, f"{SR3}/Options on Three-Month SOFR Futures Definition/*.csv"),
        ["instrument_id", "raw_symbol", "instrument_class", "expiration", "strike_price",
         "underlying"], set(stats["instrument_id"]))
    out = stats.merge(defs, on="instrument_id", how="inner")
    out = out[out["instrument_class"].isin(["C", "P"])]
    return pd.DataFrame({
        "date": out["date"],
        "symbol": out["raw_symbol"],
        "call_put": out["instrument_class"],
        "strike_px": out["strike_price"].astype(float) / 100.0,  # 9525 -> 95.25 index points
        "expiration": out["expiration"].str[:10],
        "underlying": out["underlying"],
        "premium_bp": out["price"],  # quoted in basis points of rate
    }).sort_values(["expiration", "underlying", "strike_px", "call_put"], ignore_index=True)


def eris(raw_dir: Path, date_from: str) -> pd.DataFrame:
    frames = []
    for label, tenor in ERIS_TENORS.items():
        path = _one(raw_dir, f"Eris SOFR Swap Futures*/{label} Eris.csv")
        stats = read_stats(path, {SETTLEMENT, OPEN_INTEREST}, date_from=date_from)
        stats = stats[stats["symbol"].str.fullmatch(r"YI[A-Z][FGHJKMNQUVXZ]\d\d")]
        settle = stats[stats["stat_type"] == SETTLEMENT][["date", "symbol", "price"]]
        oi = stats[stats["stat_type"] == OPEN_INTEREST][["date", "symbol", "quantity"]]
        merged = settle.merge(oi, on=["date", "symbol"], how="left")
        frames.append(merged.assign(tenor=tenor))
    out = pd.concat(frames, ignore_index=True)
    return out.rename(columns={"price": "settle", "quantity": "open_interest"})[
        ["date", "tenor", "symbol", "settle", "open_interest"]
    ].sort_values(["tenor", "date", "symbol"], ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw" / "databento")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    args = parser.parse_args(argv)
    conventions = load_conventions(ROOT / "configs" / "conventions.yaml")
    # Keep one month before the history window so the first daily change exists.
    history_from = str(pd.Timestamp(conventions["history_start"]) - pd.DateOffset(months=1))[:10]
    tables = {
        "sr3_futures": sr3_futures(args.raw_dir),
        "sr3_options": sr3_options(args.raw_dir, str(conventions["valuation_date"])),
        "eris": eris(args.raw_dir, history_from),
    }
    for name, frame in tables.items():
        path = args.out_dir / f"{name}.parquet"
        write_processed_parquet(frame, path)
        print(f"{name:>12}: {len(frame):>8} rows -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
