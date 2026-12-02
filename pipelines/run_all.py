"""Command-line orchestration for the SOFR Hull-White project.

Modes:
  mock       anti-leakage split invariants on the fixture surface (no data needed)
  synthetic  full study on data/synthetic/ (known answers; never for the report)
  databento  full study on CME data (run pipelines/prepare_databento.py first)

Tables go to outputs/tables/<mode>/, figures to outputs/figures/<mode>/, and the
headline numbers to outputs/tables/<mode>/summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sofr_hw.curves.bootstrap import bootstrap_sofr_curve  # noqa: E402
from sofr_hw.data.loaders import load_conventions, load_processed_parquet  # noqa: E402
from sofr_hw.interfaces import HullWhiteParams, YieldCurve  # noqa: E402
from sofr_hw.models.hw_affine import hw_capfloor_price, hw_futures_convexity  # noqa: E402
from sofr_hw.models.hw_calibration import calibrate_hw_params  # noqa: E402
from sofr_hw.models.hw_evaluation import evaluate_hw_split, summarize_errors  # noqa: E402
from sofr_hw.models.hw_tree import price_capfloor_tree  # noqa: E402
from sofr_hw.pca.backtest import backtest_hedge  # noqa: E402
from sofr_hw.pca.factor_model import fit_yield_pca  # noqa: E402
from sofr_hw.pca.hedging import factor_exposures, factor_hedge_ratios  # noqa: E402
from sofr_hw.pricing.dataset_split import build_calibration_test_split  # noqa: E402
from sofr_hw.pricing.instruments import atm_strike, make_capfloor  # noqa: E402
from sofr_hw.pricing.market_quotes import quotes_from_frame  # noqa: E402
from sofr_hw.pricing.parity import cap_floor_parity_from_curve  # noqa: E402
from sofr_hw.reporting.plots import (  # noqa: E402
    plot_curve,
    plot_model_evaluation,
    plot_pca_loadings,
    plot_vol_term_structure,
)

CONVENTIONS = ROOT / "configs" / "conventions.yaml"


class Output:
    """Writes tables, figures and the summary for one mode."""

    def __init__(self, mode: str) -> None:
        self.tables = ROOT / "outputs" / "tables" / mode
        self.figures = ROOT / "outputs" / "figures" / mode
        self.tables.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.summary: dict = {"mode": mode}

    def table(self, name: str, frame: pd.DataFrame, index: bool = False) -> None:
        frame.to_csv(self.tables / f"{name}.csv", index=index, float_format="%.8g")

    def figure(self, name: str) -> Path:
        return self.figures / f"{name}.png"

    def finish(self) -> None:
        path = self.tables / "summary.json"
        path.write_text(json.dumps(self.summary, indent=2, default=float), encoding="utf-8")
        print(json.dumps(self.summary, indent=2, default=float))


# ---------------------------------------------------------------------------
# Shared study stages
# ---------------------------------------------------------------------------


def curve_outputs(curve: YieldCurve, out: Output) -> None:
    grid = np.round(np.arange(0.0, curve.max_maturity + 1e-9, 0.25), 4)
    frame = pd.DataFrame({
        "maturity": grid,
        "discount_factor": [curve.df(t) for t in grid],
        "zero_rate_pct": [curve.zero_rate(t) * 100 for t in grid],
        "inst_forward_pct": [curve.inst_forward(t) * 100 for t in grid],
    })
    out.table("curve_grid", frame)
    plot_curve(frame.set_index("maturity")["discount_factor"],
               frame.set_index("maturity")["zero_rate_pct"] / 100, out.figure("curve"))
    out.summary["curve"] = {f"zero_{t:g}y_pct": round(curve.zero_rate(t) * 100, 4)
                            for t in (0.25, 1.0, 2.0, 5.0, 9.0) if t <= curve.max_maturity}


def pca_and_hedge(changes: pd.DataFrame, cfg: dict, out: Output) -> None:
    """PCA on the full window, then an out-of-sample hedge test after estimation_end."""
    n = int(cfg["n_factors"])
    full = fit_yield_pca(changes, n, changes=True)
    out.table("pca_loadings", full.loadings, index=True)
    out.table("pca_explained_variance", pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(len(full.explained_variance_ratio))],
        "explained_variance_ratio": full.explained_variance_ratio,
        "cumulative": np.cumsum(full.explained_variance_ratio)}))
    plot_pca_loadings(full.loadings, out.figure("pca_loadings"))

    end = pd.Timestamp(cfg["estimation_end"])
    estimation, test = changes.loc[:end], changes.loc[end + pd.Timedelta(days=1):]
    pca = fit_yield_pca(estimation, n, changes=True)
    target_tenor, level_tenor = float(cfg["target_tenor"]), float(cfg["level_hedge_tenor"])
    hedge_tenors = [float(t) for t in cfg["hedge_tenors"]]
    target = pd.Series({target_tenor: 1.0})  # +1 P&L unit per +1bp on the target tenor
    hedge_dv01 = pd.DataFrame(np.eye(len(changes.columns)), index=changes.columns,
                              columns=[f"{t:g}Y" for t in changes.columns])
    pnl = test * 1e4  # P&L per unit DV01 = rate change in bp
    hedge_pnl = pnl.rename(columns=lambda t: f"{t:g}Y")
    strategies = {
        "Unhedged": pd.Series(dtype=float),
        f"Level only ({level_tenor:g}Y)":
            factor_hedge_ratios(target, hedge_dv01[[f"{level_tenor:g}Y"]], pca, 1),
        "3-factor PCA (" + "/".join(f"{t:g}Y" for t in hedge_tenors) + ")":
            factor_hedge_ratios(target, hedge_dv01[[f"{t:g}Y" for t in hedge_tenors]], pca, n),
    }
    in_pnl = estimation * 1e4
    in_hedge_pnl = in_pnl.rename(columns=lambda t: f"{t:g}Y")
    rows = []
    for name, ratios in strategies.items():
        bt = backtest_hedge(pnl[target_tenor], hedge_pnl, ratios)
        in_sample = backtest_hedge(in_pnl[target_tenor], in_hedge_pnl, ratios)
        position = target.add(pd.Series(ratios.to_numpy(), index=[float(c[:-1]) for c in
                                                                    ratios.index]),
                              fill_value=0.0)
        exposure = factor_exposures(position, pca, n)
        rows.append({"strategy": name,
                     "hedge_notionals": "; ".join(f"{k}={v:+.3f}" for k, v in ratios.items()),
                     **{f"{f}_exposure": e for f, e in zip(pca.loadings.columns, exposure)},
                     "in_sample_variance_reduction": in_sample.attrs["variance_reduction"],
                     "oos_days": bt.attrs["n_days"],
                     "oos_daily_std_bp": bt.attrs["hedged_std"],
                     "oos_variance_reduction": bt.attrs["variance_reduction"]})
    hedges = pd.DataFrame(rows)
    out.table("hedge_backtest", hedges)
    out.summary["pca"] = {
        "window": f"{changes.index.min().date()}..{changes.index.max().date()}",
        "n_days": len(changes),
        "explained_pct": [round(x * 100, 2) for x in full.explained_variance_ratio[:n]],
        "cumulative_pct": round(float(full.explained_variance_ratio[:n].sum()) * 100, 2),
        "hedge_in_sample_variance_reduction": dict(zip(
            hedges["strategy"], hedges["in_sample_variance_reduction"].round(4))),
        "hedge_oos_variance_reduction": dict(zip(hedges["strategy"],
                                                  hedges["oos_variance_reduction"].round(4))),
    }


def model_outputs(split, curve: YieldCurve, params: HullWhiteParams, out: Output,
                  tree_maturities: tuple[float, ...]) -> None:
    results = evaluate_hw_split(split, curve, params)
    summary = summarize_errors(results)
    out.table("hw_quote_errors", results)
    out.table("hw_error_summary", summary, index=True)
    plot_model_evaluation(results, out.figure("hw_errors"))
    plot_vol_term_structure(results, out.figure("hw_atm_vol_term_structure"))
    tree_rows = []
    for maturity in tree_maturities:
        strike = atm_strike(curve, maturity, 0.25)
        analytic = hw_capfloor_price(curve, params.kappa, params.sigma, strike, maturity, 0.25,
                                     "cap")
        tree = price_capfloor_tree(make_capfloor(maturity, strike, "cap"), curve, params)
        tree_rows.append({"maturity": maturity, "atm_strike_pct": strike * 100,
                          "analytic_bp": analytic * 1e4, "tree_bp": tree * 1e4,
                          "rel_diff_pct": (tree / analytic - 1) * 100})
    tree_check = pd.DataFrame(tree_rows)
    out.table("tree_vs_analytic", tree_check)
    out.summary["hull_white"] = {
        "kappa": params.kappa, "sigma_bp": params.sigma * 1e4,
        "n_calibration_quotes": len(split.calibration.quotes),
        "errors_bp": summary.round(3).to_dict(orient="index"),
        "tree_max_abs_rel_diff_pct": float(tree_check["rel_diff_pct"].abs().max()),
    }


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def run_mock() -> int:
    """Run the deterministic mock-data split and report its invariants."""
    sys.path.insert(0, str(ROOT))
    from tests.fixtures.mock_market import (
        NelsonSiegelMockCurve,
        generate_synthetic_2d_vcub_quotes,
    )

    with CONVENTIONS.open(encoding="utf-8") as handle:
        conventions = yaml.safe_load(handle)
    curve = NelsonSiegelMockCurve()
    quotes = generate_synthetic_2d_vcub_quotes(curve)
    split = build_calibration_test_split(quotes, conventions)
    calibration_ids = {quote.quote_id for quote in split.calibration.quotes}
    term_ids = {quote.quote_id for quote in split.oos_term_structure}
    moneyness_ids = {quote.quote_id for quote in split.oos_moneyness}
    disjoint = not (calibration_ids & term_ids or calibration_ids & moneyness_ids)
    print(f"Calibration quotes: {len(split.calibration.quotes)}")
    print(f"OOS term-structure quotes: {len(split.oos_term_structure)}")
    print(f"OOS moneyness quotes: {len(split.oos_moneyness)}")
    print(f"Matched parity pairs: {len(split.parity_pairs)}")
    print(f"Calibration/OOS disjoint: {disjoint}")
    if not disjoint:
        raise RuntimeError("Anti-leakage invariant failed")
    return 0


def run_synthetic() -> int:
    """Full study on the synthetic Bloomberg-shaped data (development check only)."""
    from sofr_hw.data.synthetic import load_swap_history_pct

    conventions = load_conventions(CONVENTIONS)
    valuation = str(conventions["valuation_date"])
    out = Output("synthetic")
    out.summary["WARNING"] = "synthetic data: development only, never for report results"
    history = load_swap_history_pct(ROOT / "data" / "synthetic" / "usosfr_history.csv")
    rates = history.loc[valuation]
    deposits = pd.DataFrame({"maturity": [t for t in rates.index if t < 1.0],
                             "rate": [rates[t] for t in rates.index if t < 1.0]})
    swaps = pd.DataFrame({"maturity": [t for t in rates.index if t >= 1.0],
                          "rate": [rates[t] for t in rates.index if t >= 1.0]})
    curve = bootstrap_sofr_curve(deposits, None, swaps, valuation)
    curve_outputs(curve, out)

    swap_tenors = [t for t in history.columns if t >= 1.0]
    pca_cfg = {**conventions["pca"], "hedge_tenors": [2.0, 10.0, 30.0]}
    pca_and_hedge(history[swap_tenors].diff().dropna(), pca_cfg, out)

    vcub = pd.read_csv(ROOT / "data" / "synthetic" / f"vcub_{valuation}.csv")
    split = build_calibration_test_split(quotes_from_frame(vcub), conventions)
    params = calibrate_hw_params(split.calibration, curve)
    model_outputs(split, curve, params, out, (2.0, 5.0, 10.0, 20.0))

    pairs = vcub.pivot_table(index=["maturity_years", "strike_pct"], columns="option_type",
                             values="premium_bp").reset_index()
    pairs["residual_bp"] = [cap_floor_parity_from_curve(r.cap / 1e4, r.floor / 1e4,
                                                        r.strike_pct / 100, curve,
                                                        r.maturity_years) * 1e4
                            for r in pairs.itertuples()]
    out.table("parity", pairs)
    out.summary["parity"] = {"n_pairs": len(pairs),
                             "max_abs_residual_bp": float(pairs["residual_bp"].abs().max())}
    out.finish()
    return 0


def run_databento() -> int:
    """Full study on Databento CME data: SR3 curve and options, Eris history."""
    from sofr_hw.data.eris import eris_rate_changes
    from sofr_hw.pricing.market_quotes import sr3_curve_instruments, sr3_option_tables

    conventions = load_conventions(CONVENTIONS)
    valuation = str(conventions["valuation_date"])
    sr3_cfg = conventions["sr3"]
    processed = ROOT / "data" / "processed"
    out = Output("databento")

    futures = load_processed_parquet(processed / "sr3_futures.parquet")
    futures_day = futures[futures["date"] == valuation]
    options = load_processed_parquet(processed / "sr3_options.parquet")
    deposits, strip = sr3_curve_instruments(futures_day, valuation)

    # The curve needs the futures convexity, which needs (kappa, sigma), which are
    # calibrated on that curve: iterate to a fixed point (converges in ~3 rounds).
    params = HullWhiteParams(0.05, 0.01)
    for _ in range(10):
        strip = strip.assign(convexity=[0.0] * len(strip))
        curve = bootstrap_sofr_curve(deposits, strip, None, valuation)
        strip = strip.assign(convexity=[hw_futures_convexity(curve, params, s, e)
                                        for s, e in zip(strip["start"], strip["end"])])
        curve = bootstrap_sofr_curve(deposits, strip, None, valuation)
        quotes, parity = sr3_option_tables(options, futures_day, curve, valuation,
                                           tuple(sr3_cfg["strike_offsets_bp"]))
        split = build_calibration_test_split(quotes_from_frame(quotes), sr3_cfg)
        new = calibrate_hw_params(split.calibration, curve, params)
        converged = (abs(new.kappa - params.kappa) < 1e-7
                     and abs(new.sigma - params.sigma) < 1e-9)
        params = new
        if converged:
            break
    strip = strip.assign(convexity=[hw_futures_convexity(curve, params, s, e)
                                    for s, e in zip(strip["start"], strip["end"])])
    curve = bootstrap_sofr_curve(deposits, strip, None, valuation)

    instruments = strip.assign(
        futures_rate_pct=strip["rate"] * 100, convexity_bp=strip["convexity"] * 1e4,
        model_forward_pct=[curve.simple_forward(s, e) * 100
                           for s, e in zip(strip["start"], strip["end"])])
    out.table("curve_instruments", instruments.drop(columns=["rate", "convexity"]))
    curve_outputs(curve, out)
    out.summary["curve"]["stub_rate_pct"] = round(float(deposits["rate"].iloc[0]) * 100, 4)
    out.summary["curve"]["max_convexity_bp"] = round(float(strip["convexity"].max()) * 1e4, 2)

    eris = load_processed_parquet(processed / "eris.parquet")
    changes = eris_rate_changes(eris, str(conventions["history_start"]),
                                str(conventions["history_end"]))
    pca_and_hedge(changes, conventions["pca"], out)

    out.table("sr3_vol_quotes", quotes)
    model_outputs(split, curve, params, out, (1.0, 2.0, 3.0, 5.0, 9.0))

    out.table("parity_all_strikes", parity)
    parity["bucket"] = pd.cut(parity["moneyness_bp"].abs(), [-0.1, 12.5, 50, 100, 200, np.inf],
                              labels=["ATM (<=12.5bp)", "12.5-50bp", "50-100bp", "100-200bp",
                                      ">200bp"])
    by_expiry = parity.groupby("expiration").agg(
        expiry=("expiry", "first"), n_pairs=("residual_bp", "size"),
        mean_residual_bp=("residual_bp", "mean"),
        mean_abs_residual_bp=("residual_bp", lambda r: r.abs().mean()),
        max_abs_residual_bp=("residual_bp", lambda r: r.abs().max()))
    near = parity[parity["moneyness_bp"].abs().between(25, 150)]
    implied = ((near["cap_premium_bp"] - near["floor_premium_bp"])
               / (near["futures_rate_pct"] - near["strike_pct"]) / 100)
    by_expiry["implied_discount"] = implied.groupby(near["expiration"]).median()
    by_expiry["curve_discount"] = parity.groupby("expiration")["discount_factor"].first()
    out.table("parity_by_expiry", by_expiry, index=True)
    by_moneyness = parity.groupby("bucket", observed=True)["residual_bp"].agg(
        n_pairs="size", mean_abs_residual_bp=lambda r: r.abs().mean())
    out.table("parity_by_moneyness", by_moneyness, index=True)
    out.summary["parity"] = {
        "n_pairs": len(parity),
        "mean_abs_residual_bp": float(parity["residual_bp"].abs().mean()),
        "median_abs_residual_bp": float(parity["residual_bp"].abs().median()),
        "share_within_0p5bp": float((parity["residual_bp"].abs() <= 0.5).mean()),
    }
    out.finish()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch the requested data mode."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=("mock", "synthetic", "databento"), required=True)
    args = parser.parse_args(argv)
    return {"mock": run_mock, "synthetic": run_synthetic, "databento": run_databento}[
        args.mode]()


if __name__ == "__main__":
    raise SystemExit(main())
