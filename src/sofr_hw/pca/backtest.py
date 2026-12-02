"""Out-of-sample historical evaluation of factor hedge performance."""

import pandas as pd


def backtest_hedge(
    target_pnl: pd.Series, hedge_pnl: pd.DataFrame, hedge_ratios: pd.Series
) -> pd.DataFrame:
    """Return date-aligned residual P&L and hedged/unhedged risk statistics.

    The backtest uses only observations after hedge ratios are established; no
    future return may enter ratio estimation. Columns: ``unhedged``, ``hedge``
    and ``hedged`` (= unhedged + hedge) daily P&L; summary statistics are in
    ``frame.attrs`` (std devs and variance reduction).
    """
    hedge_pnl = hedge_pnl[hedge_ratios.index]
    aligned = pd.concat([target_pnl.rename("unhedged"),
                         (hedge_pnl @ hedge_ratios).rename("hedge")], axis=1).dropna()
    if aligned.empty:
        raise ValueError("no overlapping dates between target and hedge P&L")
    aligned["hedged"] = aligned["unhedged"] + aligned["hedge"]
    unhedged_std, hedged_std = aligned["unhedged"].std(), aligned["hedged"].std()
    aligned.attrs = {
        "n_days": len(aligned),
        "unhedged_std": unhedged_std,
        "hedged_std": hedged_std,
        "variance_reduction": 1.0 - (hedged_std / unhedged_std) ** 2,
    }
    return aligned
