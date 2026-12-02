"""Historical principal-component analysis of zero-yield changes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sofr_hw.interfaces import YieldCurve

FACTOR_NAMES = ("Level", "Slope", "Curvature")


@dataclass(frozen=True)
class YieldPCAResult:
    """PCA loadings, explained-variance ratios, and factor score time series."""

    loadings: pd.DataFrame
    explained_variance_ratio: np.ndarray
    scores: pd.DataFrame


def fit_yield_pca(
    zero_yield_panel: pd.DataFrame, n_factors: int = 3, changes: bool = False
) -> YieldPCAResult:
    """Fit PCA to demeaned historical zero-yield changes.

    Columns represent maturities and rows dates. Pass levels (differenced here)
    or ``changes=True`` for an already-differenced panel. Loadings are
    orthonormal in Euclidean tenor space; factors are ordered by descending
    explained variance and signed as Level (sum > 0), Slope (long end up) and
    Curvature (belly up relative to the wings).
    """
    data = zero_yield_panel if changes else zero_yield_panel.diff().iloc[1:]
    data = data.dropna()
    if data.shape[0] <= data.shape[1]:
        raise ValueError("need more observations than tenors")
    if not 1 <= n_factors <= data.shape[1]:
        raise ValueError("n_factors must be between 1 and the number of tenors")
    centred = data - data.mean()
    eigvals, eigvecs = np.linalg.eigh(np.cov(centred.to_numpy(), rowvar=False))
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    eigvecs = eigvecs * _signs(eigvecs)
    names = [FACTOR_NAMES[i] if i < len(FACTOR_NAMES) else f"PC{i + 1}"
             for i in range(n_factors)]
    loadings = pd.DataFrame(eigvecs[:, :n_factors], index=data.columns, columns=names)
    scores = pd.DataFrame(centred.to_numpy() @ loadings.to_numpy(), index=data.index,
                          columns=names)
    return YieldPCAResult(loadings, eigvals / eigvals.sum(), scores)


def _signs(vectors: np.ndarray) -> np.ndarray:
    """Sign convention so factor interpretation is stable across samples."""
    signs = np.ones(vectors.shape[1])
    n = vectors.shape[0]
    for i in range(vectors.shape[1]):
        v = vectors[:, i]
        if i == 0:
            key = v.sum()
        elif i == 1:
            key = v[-1] - v[0]
        else:
            key = v[n // 2] - 0.5 * (v[0] + v[-1])
        signs[i] = -1.0 if key < 0 else 1.0
    return signs


def curve_zero_vector(curve: YieldCurve, maturities: tuple[float, ...]) -> np.ndarray:
    """Sample decimal zero rates from the abstract YieldCurve at given tenors."""
    return np.array([curve.zero_rate(float(t)) for t in maturities])
