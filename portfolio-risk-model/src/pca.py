"""
pca.py — principal component analysis for risk decomposition.

PCA finds the directions along which a portfolio's returns vary most. Those directions
are the eigenvectors of the covariance matrix; the variance along each is its eigenvalue.

Why this matters for risk
-------------------------
A book of many correlated assets rarely has many independent sources of risk. PCA
reveals how few underlying directions ("factors") drive most of the variance — often
the first component behaves like "the whole market moving together". This is a standard
risk-decomposition tool.

Maths notes
-----------
* The covariance matrix Σ is symmetric and positive-semidefinite. By the Spectral
  Theorem it therefore has real, non-negative eigenvalues and an orthonormal basis of
  eigenvectors. We use ``np.linalg.eigh`` (for symmetric matrices) rather than ``eig``:
  it is faster and guarantees real output.
* Eigenvalues are returned ascending by ``eigh``; we sort them descending so component 0
  is the largest (PC1).
* Variance explained by component k = λ_k / Σλ.
* Covariance or correlation? PCA on the covariance matrix is dominated by the most
  volatile assets (long-dated bonds or a single tech stock can take a component to
  themselves). PCA on the correlation matrix first puts every asset on the same
  scale, so it describes shared movement rather than size. ``pca_of_returns`` offers
  both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PCAResult:
    eigenvalues: np.ndarray          # variance along each PC, descending
    eigenvectors: np.ndarray         # columns are PCs (loadings), matched order
    explained_variance_ratio: np.ndarray  # each PC's share of total variance
    labels: list[str]                # asset names (rows of eigenvectors)

    def n_components_for(self, threshold: float = 0.9) -> int:
        """Smallest number of PCs whose cumulative variance reaches ``threshold``."""
        cum = np.cumsum(self.explained_variance_ratio)
        return int(np.searchsorted(cum, threshold) + 1)


def pca(cov: pd.DataFrame | np.ndarray) -> PCAResult:
    """Eigendecompose a covariance matrix into principal components.

    Parameters
    ----------
    cov : DataFrame or ndarray
        A symmetric covariance matrix.

    Returns
    -------
    PCAResult
    """
    if isinstance(cov, pd.DataFrame):
        labels = list(cov.columns)
        S = cov.values
    else:
        S = np.asarray(cov, dtype=float)
        labels = [f"x{i}" for i in range(S.shape[0])]

    # eigh: for symmetric matrices -> real eigenvalues, orthonormal eigenvectors
    vals, vecs = np.linalg.eigh(S)

    # eigh returns ascending; reverse to descending (PC1 first)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]

    # numerical floor: tiny negatives from floating point -> 0
    vals = np.clip(vals, 0.0, None)

    ratio = vals / vals.sum() if vals.sum() > 0 else np.zeros_like(vals)

    return PCAResult(
        eigenvalues=vals,
        eigenvectors=vecs,
        explained_variance_ratio=ratio,
        labels=labels,
    )


def pca_of_returns(returns: pd.DataFrame, on: str = "covariance") -> PCAResult:
    """PCA of a return frame, on its covariance or its correlation matrix."""
    if on == "covariance":
        return pca(returns.cov())
    if on == "correlation":
        return pca(returns.corr())
    raise ValueError(f"on must be 'covariance' or 'correlation', not {on!r}")
