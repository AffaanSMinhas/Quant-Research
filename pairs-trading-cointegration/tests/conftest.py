"""Synthetic pairs with known properties, so the statistics can be checked offline."""

import numpy as np
import pandas as pd
import pytest

N = 2000
INDEX = pd.bdate_range("2010-01-01", periods=N)
TRUE_ALPHA, TRUE_BETA, TRUE_PHI = 0.3, 0.8, 0.9     # half-life = −ln2 / ln 0.9 ≈ 6.6 days


def random_walk(seed, sigma=0.012):
    rng = np.random.default_rng(seed)
    return pd.Series(np.log(50) + np.cumsum(rng.normal(0.0002, sigma, N)), index=INDEX)


@pytest.fixture
def coint_pair():
    """log y = α + β·log x + an AR(1) spread with φ = 0.9: cointegrated by construction."""
    x = random_walk(1)
    rng = np.random.default_rng(2)
    s = np.zeros(N)
    for t in range(1, N):
        s[t] = TRUE_PHI * s[t - 1] + rng.normal(0, 0.01)
    y = TRUE_ALPHA + TRUE_BETA * x + s
    return pd.Series(y, index=INDEX, name="Y"), x.rename("X")


@pytest.fixture
def independent_pair():
    """Two unrelated random walks: not cointegrated."""
    return random_walk(3).rename("Y"), random_walk(4).rename("X")
