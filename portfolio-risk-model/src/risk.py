"""
risk.py — the risk model.

Turns a frame of asset returns into the core risk objects:
  * the covariance matrix  Σ,
  * the correlation matrix  ρ,
  * portfolio return wᵀμ and volatility sqrt(wᵀ Σ w),
and bundles the estimates into a ``MarketModel`` that the optimiser and the
validation code share.

Maths notes
-----------
* Covariance Σ_ij is the sample covariance (divide by n − 1) of returns i and j.
  The diagonal holds each asset's variance; the off-diagonals hold co-movement.
* Correlation ρ_ij = Σ_ij / (σ_i σ_j): covariance with the scale removed, in [−1, 1].
  Equivalently, the cosine of the angle between the two mean-centred return vectors.
* Portfolio variance is the quadratic form wᵀ Σ w. It is NOT a weighted average of
  variances: the cross terms 2 w_i w_j Σ_ij are exactly where diversification lives.
* Annualisation: mean × 252 and covariance × 252 for daily data (volatility × √252).
  This assumes returns are roughly independent from day to day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def covariance_matrix(returns: pd.DataFrame, annualise: bool = False) -> pd.DataFrame:
    """Sample covariance matrix Σ of the return columns (optionally annualised)."""
    cov = returns.cov()
    return cov * TRADING_DAYS if annualise else cov


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Correlation matrix ρ (scale-free, so unaffected by annualisation)."""
    return returns.corr()


def correlation_from_vectors(returns: pd.DataFrame) -> pd.DataFrame:
    """Correlation computed by hand as the cosine of the angle between mean-centred
    return vectors. Exists to demonstrate the inner-product identity; it matches
    ``correlation_matrix`` to numerical precision."""
    X = returns.values - returns.values.mean(axis=0, keepdims=True)
    unit = X / np.linalg.norm(X, axis=0)
    return pd.DataFrame(unit.T @ unit, index=returns.columns, columns=returns.columns)


def portfolio_volatility(weights, cov) -> float:
    """sqrt(wᵀ Σ w), in the same units as ``cov`` (daily cov gives daily volatility)."""
    w = np.asarray(weights, dtype=float)
    S = np.asarray(cov, dtype=float)
    return float(np.sqrt(max(w @ S @ w, 0.0)))   # max() guards tiny negative round-off


def portfolio_return(weights, mean_returns) -> float:
    """wᵀ μ: with simple returns this is exactly the portfolio's expected return."""
    return float(np.asarray(weights, dtype=float) @ np.asarray(mean_returns, dtype=float))


@dataclass(frozen=True)
class MarketModel:
    """Annualised estimates of expected returns and covariance for a set of assets.

    Everything downstream works in annual units, so a risk-free rate is always an
    annual rate (e.g. 0.04 for 4%) and Sharpe ratios are annualised.
    """

    mean: pd.Series          # annual expected (simple) returns
    cov: pd.DataFrame        # annual covariance matrix

    @classmethod
    def from_returns(cls, returns: pd.DataFrame, periods_per_year: int = TRADING_DAYS) -> "MarketModel":
        """Estimate the model from per-period (e.g. daily) simple returns."""
        return cls(mean=returns.mean() * periods_per_year,
                   cov=returns.cov() * periods_per_year)

    @property
    def assets(self) -> list[str]:
        return list(self.cov.columns)

    @property
    def n(self) -> int:
        return len(self.assets)

    def expected_return(self, weights) -> float:
        return portfolio_return(weights, self.mean)

    def volatility(self, weights) -> float:
        return portfolio_volatility(weights, self.cov)

    def sharpe(self, weights, risk_free: float = 0.0) -> float:
        """(wᵀμ − r_f) / sqrt(wᵀΣw), with r_f an annual rate."""
        vol = self.volatility(weights)
        return (self.expected_return(weights) - risk_free) / vol if vol > 0 else 0.0
