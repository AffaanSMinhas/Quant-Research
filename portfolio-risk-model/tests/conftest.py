"""Shared fixtures: synthetic markets with known structure (no network needed)."""

import numpy as np
import pandas as pd
import pytest


def make_returns(vols, corr, n=1500, mean=0.0004, seed=0):
    """Daily returns with chosen volatilities and correlation matrix."""
    rng = np.random.default_rng(seed)
    vols = np.asarray(vols)
    cov = np.outer(vols, vols) * np.asarray(corr)
    data = rng.multivariate_normal(np.full(len(vols), mean), cov, size=n)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(data, index=idx, columns=[f"A{i}" for i in range(len(vols))])


@pytest.fixture
def iid_returns():
    """Four identical, independent assets: here equal weight IS the minimum-variance mix."""
    return make_returns([0.01] * 4, np.eye(4), n=600, seed=7)


@pytest.fixture
def mixed_returns():
    """Assets with very different volatilities and some correlation, so the
    optimal weights are far from equal (the case the old optimiser got wrong)."""
    corr = np.array([[1.0, 0.3, 0.2, 0.1],
                     [0.3, 1.0, 0.25, 0.0],
                     [0.2, 0.25, 1.0, 0.15],
                     [0.1, 0.0, 0.15, 1.0]])
    return make_returns([0.02, 0.015, 0.008, 0.005], corr, n=1500, seed=1)


@pytest.fixture
def prices(mixed_returns):
    return 100 * (1 + mixed_returns).cumprod()
