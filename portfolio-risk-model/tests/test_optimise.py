"""Optimiser correctness, checked against known answers."""

import numpy as np
import pandas as pd
import pytest

from src.optimise import efficient_frontier, maximum_sharpe_portfolio, minimum_variance_portfolio
from src.risk import MarketModel, portfolio_volatility


def analytic_min_variance(cov):
    """Unconstrained (shorting allowed) minimum-variance weights: Σ⁻¹1 / 1ᵀΣ⁻¹1."""
    w = np.linalg.solve(np.asarray(cov), np.ones(len(cov)))
    return w / w.sum()


def analytic_tangency(mu, cov, rf=0.0):
    """Unconstrained maximum-Sharpe weights: Σ⁻¹(μ − r_f) normalised to sum to 1."""
    w = np.linalg.solve(np.asarray(cov), np.asarray(mu) - rf)
    return w / w.sum()


def test_min_variance_matches_the_analytic_solution_on_daily_data(mixed_returns):
    """Regression test for the scaling bug: on raw daily covariances (~1e-4) the old
    optimiser stopped at its equal-weight starting point."""
    cov = mixed_returns.cov()
    expected = analytic_min_variance(cov)
    assert (expected > 0).all()   # interior solution, so long-only gives the same answer
    w = minimum_variance_portfolio(cov)
    assert np.allclose(w, expected, atol=1e-4)
    assert not np.allclose(w, 0.25, atol=0.05)


def test_min_variance_is_scale_invariant(mixed_returns):
    cov = mixed_returns.cov()
    assert np.allclose(minimum_variance_portfolio(cov), minimum_variance_portfolio(cov * 252), atol=1e-5)


def test_min_variance_beats_random_long_only_portfolios(mixed_returns):
    cov = mixed_returns.cov()
    vol_min = portfolio_volatility(minimum_variance_portfolio(cov), cov)
    rng = np.random.default_rng(1)
    for w in rng.dirichlet(np.ones(4), size=500):
        assert portfolio_volatility(w, cov) >= vol_min - 1e-12


def test_equal_weight_is_optimal_for_identical_independent_assets(iid_returns):
    w = minimum_variance_portfolio(np.diag(np.full(4, 1e-4)))
    assert np.allclose(w, 0.25, atol=1e-6)


def test_max_sharpe_matches_the_tangency_portfolio():
    mu = pd.Series([0.10, 0.08, 0.06, 0.05], index=list("ABCD"))
    vols = np.array([0.20, 0.15, 0.10, 0.08])
    cov = np.outer(vols, vols) * (0.2 + 0.8 * np.eye(4))
    expected = analytic_tangency(mu, cov, rf=0.01)
    assert (expected > 0).all()
    assert np.allclose(maximum_sharpe_portfolio(mu, cov, risk_free=0.01), expected, atol=1e-4)


def test_max_sharpe_beats_every_random_portfolio(mixed_returns):
    m = MarketModel.from_returns(mixed_returns)
    best = m.sharpe(maximum_sharpe_portfolio(m.mean, m.cov))
    rng = np.random.default_rng(2)
    for w in rng.dirichlet(np.ones(4), size=500):
        assert m.sharpe(w) <= best + 1e-9


def test_long_only_weights_are_valid(mixed_returns):
    m = MarketModel.from_returns(mixed_returns)
    for w in (minimum_variance_portfolio(m.cov), maximum_sharpe_portfolio(m.mean, m.cov)):
        assert np.isclose(w.sum(), 1.0) and (w >= 0).all()


def test_frontier_is_only_the_efficient_branch(mixed_returns):
    m = MarketModel.from_returns(mixed_returns)
    f = efficient_frontier(m.mean, m.cov, n_points=25)
    w_min = minimum_variance_portfolio(m.cov)
    assert f["target_return"].iloc[0] == pytest.approx(m.expected_return(w_min))
    assert f["risk"].iloc[0] == pytest.approx(m.volatility(w_min), rel=1e-4)
    assert np.all(np.diff(f["risk"]) >= -1e-9)            # risk rises with return
    assert np.all(np.diff(f["target_return"]) > 0)


def test_frontier_points_are_optimal_and_carry_their_weights(mixed_returns):
    m = MarketModel.from_returns(mixed_returns)
    f = efficient_frontier(m.mean, m.cov, n_points=10)
    weights = f[m.assets].values
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.allclose(weights @ m.mean.values, f["target_return"], atol=1e-8)
    rng = np.random.default_rng(3)
    cloud = rng.dirichlet(np.ones(4), size=3000)
    for _, row in f.iterrows():   # no random mix with (about) the same return has less risk
        near = np.abs(cloud @ m.mean.values - row.target_return) < 1e-3
        if near.any():
            assert np.sqrt(np.einsum("ij,jk,ik->i", cloud[near], m.cov.values, cloud[near])).min() >= row.risk - 1e-9
