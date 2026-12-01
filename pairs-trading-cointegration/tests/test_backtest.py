"""The trading rule and its accounting: no look-ahead, correct P&L and costs."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import backtest, performance, positions, trades


def series(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


def test_entries_exits_and_stops():
    z = series([0, 2.5, 1.0, -0.1, 0, -2.5, -0.5, 0.2, 3.0, 4.5, 0])
    assert list(positions(z, entry=2, exit=0, stop=4)) == [0, -1, -1, 0, 0, 1, 1, 0, -1, 0, 0]


def test_no_entry_beyond_the_stop():
    assert list(positions(series([0, 5.0, 3.0]), entry=2, stop=4)) == [0, 0, -1]


def test_position_earns_the_next_days_return_only():
    z = series([0, -2.5, -2.5, 0.5])                     # long the spread at the end of day 1
    y = series([100, 100, 110, 110])                     # y jumps on day 2
    x = series([100, 100, 100, 100])
    bt = backtest(z, y, x, beta=1.0, cost_bps=0)
    assert bt["return"].iloc[1] == 0                     # no return on the day the signal appears
    assert bt["return"].iloc[2] == pytest.approx(0.10 / 2)   # +10% on y, per $2 of gross exposure
    assert bt["return"].iloc[3] == 0


def test_short_spread_profits_when_it_narrows():
    z = series([0, 2.5, 2.5, 0])
    bt = backtest(z, series([100, 100, 95, 95]), series([100] * 4), beta=0.5, cost_bps=0)
    assert bt["return"].iloc[2] == pytest.approx(0.05 / 1.5)


def test_costs_are_charged_on_every_change_of_position():
    z = series([0, 2.5, 0, 0])
    flat = series([100] * 4)
    bt = backtest(z, flat, flat, beta=1.0, cost_bps=10)
    assert bt["return"].sum() == pytest.approx(-2 * 10 / 1e4)    # one entry and one exit


def test_trades_and_performance():
    z = series([0, 2.5, 1, 0, -2.5, -1, 0, 0])
    y = series([100, 100, 98, 97, 97, 99, 100, 100])
    bt = backtest(z, y, series([100] * 8), beta=1.0, cost_bps=0)
    t = trades(bt)
    assert list(t["side"]) == ["short spread", "long spread"]
    assert (t["return"] > 0).all()
    perf = performance(bt)
    assert perf["n_trades"] == 2 and perf["win_rate"] == 1.0
    assert perf["max_drawdown"] == 0.0 and perf["total_return"] > 0
