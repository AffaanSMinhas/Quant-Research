"""Validation: split logic, the strategy registry and walk-forward testing."""

import numpy as np
import pytest

from src import validate
from src.validate import STRATEGIES, strategy, train_test_split, validate_all, validate_strategy, walk_forward


def test_split_preserves_order_and_size(mixed_returns):
    train, test = train_test_split(mixed_returns, 0.6)
    assert len(train) == 900 and len(test) == 600
    assert train.index[-1] < test.index[0]


def test_split_rejects_bad_fractions(mixed_returns):
    with pytest.raises(ValueError):
        train_test_split(mixed_returns, 1.2)


def test_every_strategy_returns_valid_weights(mixed_returns):
    for name in STRATEGIES:
        r = validate_strategy(mixed_returns, name)
        assert np.isclose(r.weights.sum(), 1.0)
        assert set(r.in_sample) == set(r.out_sample) == {"return", "vol", "sharpe"}


def test_min_variance_has_the_lowest_in_sample_volatility(mixed_returns):
    """The symptom the old optimiser failed: min-variance must beat every other
    strategy's in-sample volatility, and must not equal equal-weight."""
    table = validate_all(mixed_returns).set_index("strategy")
    assert table["in_sample_vol"].idxmin() == "min_variance"
    assert not np.isclose(table.loc["min_variance", "in_sample_vol"], table.loc["equal_weight", "in_sample_vol"])


def test_unknown_strategy_raises(mixed_returns):
    with pytest.raises(ValueError):
        validate_strategy(mixed_returns, "moon_shot")


def test_registering_a_strategy_adds_it_everywhere(mixed_returns, monkeypatch):
    monkeypatch.setattr(validate, "STRATEGIES", dict(STRATEGIES))

    @strategy("all_in_first")
    def _first(model, rf):
        w = np.zeros(model.n)
        w[0] = 1.0
        return w

    assert "all_in_first" in set(validate_all(mixed_returns)["strategy"])
    assert "all_in_first" in set(walk_forward(mixed_returns)["strategy"])
    with pytest.raises(ValueError):
        strategy("all_in_first")(_first)


def test_walk_forward_is_out_of_sample_only(mixed_returns):
    table = walk_forward(mixed_returns, train_days=504, test_days=126)
    expected_windows = (len(mixed_returns) - 504 - 126) // 126 + 1
    assert (table["windows"] == expected_windows).all()
    assert (table["max_drawdown"] <= 0).all()
    ew = table.set_index("strategy").loc["equal_weight"]
    held = mixed_returns.iloc[504:504 + expected_windows * 126].values.mean(axis=1)
    assert ew.oos_return == pytest.approx(held.mean() * 252)


def test_walk_forward_needs_enough_data(mixed_returns):
    with pytest.raises(ValueError):
        walk_forward(mixed_returns.iloc[:100])
