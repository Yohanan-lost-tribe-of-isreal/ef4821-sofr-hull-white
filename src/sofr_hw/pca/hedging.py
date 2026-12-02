"""Three-factor Level/Slope/Curvature hedge ratio construction."""

import numpy as np
import pandas as pd

from sofr_hw.pca.factor_model import YieldPCAResult


def factor_hedge_ratios(
    instrument_dv01: pd.Series,
    hedge_dv01: pd.DataFrame,
    pca: YieldPCAResult,
    n_factors: int = 3,
) -> pd.Series:
    """Solve minimum-norm hedge notionals neutralizing the selected PCA factors.

    ``instrument_dv01`` is indexed by tenor; ``hedge_dv01`` has tenors as rows and
    one column per hedge instrument (DV01 per unit notional). Returns notionals
    ``h`` with ``L' (d + H h) = 0`` for the first ``n_factors`` loadings ``L``.
    """
    tenors = pca.loadings.index
    d = instrument_dv01.reindex(tenors, fill_value=0.0).to_numpy()
    h_mat = hedge_dv01.reindex(tenors, fill_value=0.0).to_numpy()
    loadings = pca.loadings.iloc[:, :n_factors].to_numpy()
    system = loadings.T @ h_mat
    if np.linalg.matrix_rank(system) < n_factors:
        raise ValueError("hedge instruments cannot span the selected factors")
    ratios = np.linalg.pinv(system) @ (-(loadings.T @ d))
    return pd.Series(ratios, index=hedge_dv01.columns, name="notional")


def factor_exposures(
    position_dv01: pd.Series, pca: YieldPCAResult, n_factors: int = 3
) -> np.ndarray:
    """Project tenor DV01 exposure onto the leading orthonormal PCA loadings."""
    d = position_dv01.reindex(pca.loadings.index, fill_value=0.0).to_numpy()
    return pca.loadings.iloc[:, :n_factors].to_numpy().T @ d
