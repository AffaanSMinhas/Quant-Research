"""The cointegration statistics recover what the synthetic data was built with."""

import numpy as np
import pandas as pd
import pytest

from conftest import TRUE_ALPHA, TRUE_BETA, TRUE_PHI
from src.pairs import (adf, chow_test, engle_granger, half_life, hedge_ratio, integration_order, johansen,
                       rolling_cointegration, rolling_hedge_ratio, zscore)


def test_random_walks_are_I1(coint_pair):
    _, x = coint_pair
    io = integration_order(x)
    assert io["level_pvalue"] > 0.05 and io["diff_pvalue"] < 0.05 and io["is_I1"]


def test_engle_granger_detects_cointegration(coint_pair):
    assert engle_granger(*coint_pair)["pvalue"] < 0.01


def test_engle_granger_rejects_unrelated_walks(independent_pair):
    assert engle_granger(*independent_pair)["pvalue"] > 0.05


def test_johansen_agrees(coint_pair, independent_pair):
    assert johansen(*coint_pair)["cointegrated"]
    assert not johansen(*independent_pair)["cointegrated"]


def test_hedge_ratio_recovers_alpha_and_beta(coint_pair):
    fit = hedge_ratio(*coint_pair)
    assert fit.beta == pytest.approx(TRUE_BETA, abs=0.02)
    assert fit.alpha == pytest.approx(TRUE_ALPHA, abs=0.1)


def test_spread_is_stationary(coint_pair):
    fit = hedge_ratio(*coint_pair)
    assert adf(fit.spread(*coint_pair))["pvalue"] < 0.01


def test_half_life_recovers_a_known_ar1():
    rng = np.random.default_rng(0)
    s = np.zeros(20000)
    for t in range(1, len(s)):
        s[t] = TRUE_PHI * s[t - 1] + rng.normal()
    assert half_life(pd.Series(s)) == pytest.approx(-np.log(2) / np.log(TRUE_PHI), rel=0.1)


def test_half_life_is_infinite_without_mean_reversion(independent_pair):
    y, _ = independent_pair
    assert half_life(y.cumsum()) == float("inf")   # an integrated random walk never pulls back


def test_zscore_uses_only_the_supplied_statistics():
    s = pd.Series([1.0, 2.0, 3.0])
    assert list(zscore(s, mean=2.0, std=0.5)) == [-2.0, 0.0, 2.0]


def test_rolling_statistics(coint_pair):
    y, x = coint_pair
    beta = rolling_hedge_ratio(y, x, window=500)
    assert len(beta) == len(y) - 499
    assert beta["beta"].between(TRUE_BETA - 0.15, TRUE_BETA + 0.15).all()
    p = rolling_cointegration(y, x, window=500, step=100)
    assert (p < 0.05).mean() > 0.9


def test_chow_detects_a_change_in_the_return_beta():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2015-01-01", periods=1000)
    xr = pd.Series(rng.normal(0, 0.01, 1000), index=idx)
    noise = pd.Series(rng.normal(0, 0.005, 1000), index=idx)
    steady = 0.8 * xr + noise
    broken = steady.where(idx < idx[500], 0.2 * xr + noise)
    assert chow_test(steady, xr, idx[500])["pvalue"] > 0.01
    res = chow_test(broken, xr, idx[500])
    assert res["pvalue"] < 1e-6
    assert res["beta_before"] == pytest.approx(0.8, abs=0.05) and res["beta_after"] == pytest.approx(0.2, abs=0.05)
