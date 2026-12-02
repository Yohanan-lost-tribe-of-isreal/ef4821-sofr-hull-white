"""Layer 2 historical PCA and hedging tests."""

import numpy as np
import pandas as pd
import pytest

from sofr_hw.pca.backtest import backtest_hedge
from sofr_hw.pca.factor_model import curve_zero_vector, fit_yield_pca
from sofr_hw.pca.hedging import factor_exposures, factor_hedge_ratios


def test_pca_loadings_orthonormal_and_three_factors_explain_fixture(zero_yield_panel) -> None:
    pca = fit_yield_pca(zero_yield_panel, 3)
    loadings = pca.loadings.to_numpy()
    assert np.allclose(loadings.T @ loadings, np.eye(3), atol=1e-12)
    assert pca.explained_variance_ratio[:3].sum() > 0.999  # fixture is exactly 3-factor
    assert list(pca.loadings.columns) == ["Level", "Slope", "Curvature"]
    assert (pca.loadings["Level"] > 0).all()
    assert pca.loadings["Slope"].iloc[-1] > pca.loadings["Slope"].iloc[0]
    assert np.all(np.diff(pca.explained_variance_ratio) <= 1e-15)


def test_levels_and_changes_inputs_agree(zero_yield_panel) -> None:
    from_levels = fit_yield_pca(zero_yield_panel, 3)
    from_changes = fit_yield_pca(zero_yield_panel.diff().dropna(), 3, changes=True)
    assert np.allclose(from_levels.loadings, from_changes.loadings)


def test_three_factor_hedge_neutralizes_level_slope_curvature(zero_yield_panel) -> None:
    pca = fit_yield_pca(zero_yield_panel, 3)
    tenors = pca.loadings.index
    target = pd.Series({5.0: 1.0})
    hedges = pd.DataFrame(np.eye(len(tenors)), index=tenors, columns=tenors)[[0.5, 2.0, 20.0]]
    ratios = factor_hedge_ratios(target, hedges, pca, 3)
    position = target.add(pd.Series(ratios.to_numpy(), index=hedges.columns), fill_value=0.0)
    assert np.all(np.abs(factor_exposures(position, pca, 3)) < 1e-10)
    # On an exactly 3-factor history the hedge removes (almost) all P&L variance.
    changes = zero_yield_panel.diff().dropna() * 1e4
    bt = backtest_hedge(changes[5.0], changes[hedges.columns], ratios)
    assert bt.attrs["variance_reduction"] > 0.999
    assert np.allclose(bt["hedged"], bt["unhedged"] + bt["hedge"])


def test_hedge_requires_spanning_instruments(zero_yield_panel) -> None:
    pca = fit_yield_pca(zero_yield_panel, 3)
    hedges = pd.DataFrame({"only": np.ones(len(pca.loadings))}, index=pca.loadings.index)
    with pytest.raises(ValueError, match="span"):
        factor_hedge_ratios(pd.Series({5.0: 1.0}), hedges, pca, 3)


def test_curve_zero_vector(mock_curve) -> None:
    vector = curve_zero_vector(mock_curve, (1.0, 5.0))
    assert vector.tolist() == [mock_curve.zero_rate(1.0), mock_curve.zero_rate(5.0)]
