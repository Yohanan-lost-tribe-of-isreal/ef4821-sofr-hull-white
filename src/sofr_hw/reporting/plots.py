"""Reusable figures for curves, PCA factors, and option evaluation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

_BUCKET_STYLE = {
    "calibration": ("Calibration (in-sample)", "o"),
    "oos_term_structure": ("OOS term structure", "s"),
    "oos_moneyness": ("OOS moneyness", "^"),
}


def _save(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_curve(discount_curve: pd.Series, zero_curve: pd.Series, output_path: Path) -> None:
    """Plot discount factors and zero rates with year-fraction tenor axes."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(discount_curve.index, discount_curve.to_numpy())
    left.set(title="Discount factor P(0,t)", xlabel="Maturity (years)")
    right.plot(zero_curve.index, zero_curve.to_numpy() * 100.0)
    right.set(title="Zero rate (cont. comp., %)", xlabel="Maturity (years)")
    for ax in (left, right):
        ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_pca_loadings(loadings: pd.DataFrame, output_path: Path) -> None:
    """Plot the leading Level, Slope, and Curvature loading vectors."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in loadings.columns:
        ax.plot(loadings.index, loadings[name], marker="o", label=name)
    ax.axhline(0.0, color="grey", lw=0.8)
    ax.set(title="PCA loadings of daily rate changes", xlabel="Tenor (years)",
           ylabel="Loading")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, output_path)


def plot_model_evaluation(results: pd.DataFrame, output_path: Path) -> None:
    """Plot in-sample and OOS errors without mixing their labels or observations."""
    buckets = [b for b in _BUCKET_STYLE if b in set(results["bucket"])]
    fig, axes = plt.subplots(1, len(buckets), figsize=(5 * len(buckets), 4), squeeze=False)
    for ax, bucket in zip(axes[0], buckets):
        label, marker = _BUCKET_STYLE[bucket]
        # A cap and floor at one strike share a vol: plot each strike once (cap label).
        part = results[results["bucket"] == bucket].drop_duplicates(["maturity", "strike_pct"])
        for (option_type, moneyness), rows in part.groupby(["option_type", "moneyness"]):
            ax.scatter(rows["maturity"], rows["error_bp"], marker=marker, s=18,
                       label=f"{option_type} {moneyness}")
        ax.axhline(0.0, color="grey", lw=0.8)
        ax.set(title=label, xlabel="Expiry / maturity (years)", ylabel="Model - market vol (bp)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    _save(fig, output_path)


def plot_vol_term_structure(results: pd.DataFrame, output_path: Path) -> None:
    """Market versus model ATM normal vols by expiry (calibration and OOS points)."""
    atm = results[(results["moneyness"] == "ATM") & (results["option_type"] == "cap")]
    atm = atm.sort_values("maturity")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(atm["maturity"], atm["model_vol_bp"], color="black", lw=1.2, label="Hull-White")
    for bucket, rows in atm.groupby("bucket"):
        label, marker = _BUCKET_STYLE[bucket]
        ax.scatter(rows["maturity"], rows["market_vol_bp"], marker=marker, label=f"Market: {label}")
    ax.set(title="ATM normal vol term structure", xlabel="Expiry (years)",
           ylabel="Normal vol (bp/yr)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, output_path)
