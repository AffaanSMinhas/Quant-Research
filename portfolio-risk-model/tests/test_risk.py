"""Properties of the risk model that must hold whatever the data."""

import numpy as np
import pytest

from src.risk import (TRADING_DAYS, MarketModel, correlation_from_vectors, correlation_matrix,
                      covariance_matrix, portfolio_return, portfolio_volatility)


def test_covariance_is_symmetric_with_variances_on_the_diagonal(mixed_returns):
    cov = covariance_matrix(mixed_returns)
    assert np.allclose(cov.values, cov.values.T)
    for col in mixed_returns.columns:
        assert np.isclose(cov.loc[col, col], mixed_returns[col].var())


def test_correlation_is_bounded_with_unit_diagonal(mixed_returns):
    corr = correlation_matrix(mixed_returns).values
    assert np.allclose(np.diag(corr), 1.0)
    assert corr.min() >= -1 - 1e-12 and corr.max() <= 1 + 1e-12


def test_correlation_is_the_cosine_of_centred_vectors(mixed_returns):
    assert np.allclose(correlation_matrix(mixed_returns), correlation_from_vectors(mixed_returns), atol=1e-12)


def test_single_asset_portfolio_has_that_assets_volatility(mixed_returns):
    cov = covariance_matrix(mixed_returns)
    assert np.isclose(portfolio_volatility([1, 0, 0, 0], cov), mixed_returns.iloc[:, 0].std())


def test_portfolio_variance_is_the_quadratic_form(mixed_returns):
    cov = covariance_matrix(mixed_returns).values
    w = np.array([0.4, 0.3, 0.2, 0.1])
    assert np.isclose(portfolio_volatility(w, cov) ** 2, w @ cov @ w)


def test_simple_returns_aggregate_exactly_across_assets(mixed_returns):
    """With simple returns, wᵀμ is exactly the mean of the portfolio's daily returns."""
    w = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.isclose(portfolio_return(w, mixed_returns.mean()), (mixed_returns.values @ w).mean())


def test_market_model_annualises(mixed_returns):
    m = MarketModel.from_returns(mixed_returns)
    assert np.allclose(m.mean, mixed_returns.mean() * TRADING_DAYS)
    w = np.full(4, 0.25)
    assert np.isclose(m.volatility(w), portfolio_volatility(w, mixed_returns.cov()) * np.sqrt(TRADING_DAYS))


def test_sharpe_uses_an_annual_risk_free_rate(mixed_returns):
    m = MarketModel.from_returns(mixed_returns)
    w = np.full(4, 0.25)
    assert m.sharpe(w, 0.02) == pytest.approx((m.expected_return(w) - 0.02) / m.volatility(w))
