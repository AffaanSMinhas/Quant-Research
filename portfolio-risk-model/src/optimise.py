"""
optimise.py — portfolio optimisation.

Given expected returns μ and a covariance matrix Σ, find:
  * the minimum-variance portfolio (lowest risk of all mixes),
  * the maximum-Sharpe portfolio  (best excess return per unit of risk),
  * the efficient frontier        (lowest risk for each achievable return).

Method
------
Each problem is solved with ``scipy.optimize.minimize`` (SLSQP), with analytic
gradients, subject to:
  * weights sum to 1  (fully invested),
  * weights in [0, 1] (long-only, no leverage), unless ``allow_short`` is set.

Numerical scaling matters. Daily variances are around 1e-4, small enough that SLSQP's
stopping tolerance treats the starting point as already optimal and returns it
unchanged. So every problem is first rescaled so that the average asset variance is 1.
Rescaling Σ by a constant does not move the minimiser, and rescaling μ by 1/√scale
alongside it leaves the Sharpe-maximising weights unchanged too.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

_OPTIONS = {"ftol": 1e-12, "maxiter": 500}


def _prepare(mean_returns, cov):
    """Return (μ, Σ, scale) with Σ rescaled to unit average variance."""
    S = np.asarray(cov, dtype=float)
    scale = float(np.mean(np.diag(S))) or 1.0
    mu = None if mean_returns is None else np.asarray(mean_returns, dtype=float) / np.sqrt(scale)
    return mu, S / scale, scale


def _bounds(n: int, allow_short: bool):
    return [(-1.0, 1.0) if allow_short else (0.0, 1.0)] * n


def _fully_invested():
    return {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones_like(w)}


def _solve(objective, gradient, n, constraints, allow_short, w0=None):
    res = minimize(objective, np.repeat(1 / n, n) if w0 is None else w0, jac=gradient,
                   method="SLSQP", bounds=_bounds(n, allow_short),
                   constraints=constraints, options=_OPTIONS)
    if not res.success:
        raise RuntimeError(f"optimisation failed: {res.message}")
    w = res.x
    if not allow_short:
        w = np.clip(w, 0.0, None)   # remove tiny negative round-off at the bounds
    return w / w.sum()


def minimum_variance_portfolio(cov, allow_short: bool = False) -> np.ndarray:
    """Weights of the minimum-variance portfolio (ignores expected returns)."""
    _, S, _ = _prepare(None, cov)
    return _solve(lambda w: w @ S @ w, lambda w: 2 * S @ w,
                  S.shape[0], (_fully_invested(),), allow_short)


def maximum_sharpe_portfolio(mean_returns, cov, risk_free: float = 0.0,
                             allow_short: bool = False) -> np.ndarray:
    """Weights of the maximum-Sharpe (tangency) portfolio.

    Sharpe = (wᵀμ − r_f) / sqrt(wᵀΣw). ``risk_free`` must be in the same units as
    ``mean_returns`` (with a ``MarketModel``, both are annual).
    """
    mu_raw = np.asarray(mean_returns, dtype=float)
    _, S, scale = _prepare(mean_returns, cov)
    excess = (mu_raw - risk_free) / np.sqrt(scale)   # fully invested, so wᵀ(μ − r_f) = wᵀμ − r_f

    def neg_sharpe(w):
        return -(w @ excess) / np.sqrt(max(w @ S @ w, 1e-18))

    def grad(w):
        var = max(w @ S @ w, 1e-18)
        vol = np.sqrt(var)
        return -(excess * vol - (w @ excess) * (S @ w) / vol) / var

    return _solve(neg_sharpe, grad, S.shape[0], (_fully_invested(),), allow_short)


def efficient_frontier(mean_returns, cov, n_points: int = 40,
                       allow_short: bool = False) -> pd.DataFrame:
    """Trace the efficient frontier.

    For each target return from the minimum-variance portfolio's return up to the
    highest achievable return, find the lowest-variance portfolio with exactly that
    return. Portfolios below the minimum-variance return are not efficient (one with
    the same risk and a higher return exists), so they are not included.

    Returns one row per point: ``target_return``, ``risk`` and one weight column per
    asset (named after the asset when ``mean_returns`` is a Series).
    """
    mu_raw = np.asarray(mean_returns, dtype=float)
    mu, S, scale = _prepare(mean_returns, cov)
    n = len(mu_raw)
    names = list(mean_returns.index) if isinstance(mean_returns, pd.Series) else [f"w{i}" for i in range(n)]

    w_min = minimum_variance_portfolio(cov, allow_short)
    lo = float(w_min @ mu_raw)
    hi = float(mu_raw.max()) if not allow_short else float(mu_raw.max()) * 1.5
    rows, w_prev = [], w_min
    for target in np.linspace(lo, hi, n_points):
        t = target / np.sqrt(scale)
        constraints = (_fully_invested(),
                       {"type": "eq", "fun": lambda w, t=t: w @ mu - t, "jac": lambda w: mu})
        try:
            w = _solve(lambda w: w @ S @ w, lambda w: 2 * S @ w, n, constraints, allow_short, w_prev)
        except RuntimeError:
            continue   # target not reachable under the constraints
        w_prev = w
        rows.append({"target_return": target,
                     "risk": float(np.sqrt(max(w @ np.asarray(cov) @ w, 0.0))),
                     **dict(zip(names, w))})
    return pd.DataFrame(rows)
