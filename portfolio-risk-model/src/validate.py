"""
validate.py — out-of-sample model validation.

Tests whether an "optimal" portfolio holds up on data it was not fitted to.

The experiment
--------------
1. Split the return history in time into an in-sample (train) and an out-of-sample
   (test) period. Time-ordered, never shuffled: shuffling would leak the future into
   the past.
2. On the train period, estimate a ``MarketModel`` and let each strategy choose its
   weights.
3. Freeze those weights and measure realised return, volatility and Sharpe on the
   test period.
4. Compare in-sample (promised) with out-of-sample (realised).

A single split is one draw of luck, so ``walk_forward`` repeats the experiment on
rolling windows (fit on two years, hold for the next six months, roll forward) and
reports the out-of-sample performance of the stitched-together holding periods.

Why we expect degradation
-------------------------
The optimiser leans hardest on expected returns, the noisiest quantity to estimate
from history (the "Markowitz error-maximiser" problem). Covariance is more stable,
so strategies that ignore expected returns usually degrade less.

Strategies
----------
A strategy is any function ``(model, risk_free) -> weights``. Register one with the
``@strategy("name")`` decorator and every validation function picks it up; nothing
else needs to change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .optimise import maximum_sharpe_portfolio, minimum_variance_portfolio
from .risk import TRADING_DAYS, MarketModel

Strategy = Callable[[MarketModel, float], np.ndarray]
STRATEGIES: dict[str, Strategy] = {}


def strategy(name: str):
    """Decorator that registers a strategy under ``name``."""
    def register(fn: Strategy) -> Strategy:
        if name in STRATEGIES:
            raise ValueError(f"strategy {name!r} is already registered")
        STRATEGIES[name] = fn
        return fn
    return register


@strategy("max_sharpe")
def _max_sharpe(model: MarketModel, risk_free: float) -> np.ndarray:
    return maximum_sharpe_portfolio(model.mean, model.cov, risk_free)


@strategy("min_variance")
def _min_variance(model: MarketModel, risk_free: float) -> np.ndarray:
    return minimum_variance_portfolio(model.cov)


@strategy("equal_weight")
def _equal_weight(model: MarketModel, risk_free: float) -> np.ndarray:
    return np.repeat(1 / model.n, model.n)


def get_strategy(name: str) -> Strategy:
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[name]


@dataclass
class ValidationResult:
    strategy: str
    weights: np.ndarray
    in_sample: dict      # annual return, vol and Sharpe on the train period
    out_sample: dict     # the same on the test period

    def sharpe_retained(self) -> float:
        """Out-of-sample Sharpe as a fraction of the in-sample Sharpe."""
        ins = self.in_sample["sharpe"]
        return self.out_sample["sharpe"] / ins if ins != 0 else np.nan


def train_test_split(returns: pd.DataFrame, train_frac: float = 0.6):
    """Split a return frame in time. No shuffling: order is preserved."""
    if not 0 < train_frac < 1:
        raise ValueError("train_frac must be between 0 and 1")
    cut = int(len(returns) * train_frac)
    return returns.iloc[:cut], returns.iloc[cut:]


def realised_metrics(weights, returns: pd.DataFrame, risk_free: float = 0.0) -> dict:
    """Annualised performance of fixed weights held over ``returns`` (simple, daily)."""
    model = MarketModel.from_returns(returns)
    return {"return": model.expected_return(weights),
            "vol": model.volatility(weights),
            "sharpe": model.sharpe(weights, risk_free)}


def validate_strategy(returns: pd.DataFrame, name: str = "max_sharpe",
                      train_frac: float = 0.6, risk_free: float = 0.0) -> ValidationResult:
    """Fit a strategy in-sample, apply it out-of-sample, and report both.

    ``risk_free`` is an annual rate.
    """
    train, test = train_test_split(returns, train_frac)
    weights = get_strategy(name)(MarketModel.from_returns(train), risk_free)
    return ValidationResult(name, weights,
                            realised_metrics(weights, train, risk_free),
                            realised_metrics(weights, test, risk_free))


def validate_all(returns: pd.DataFrame, train_frac: float = 0.6,
                 risk_free: float = 0.0) -> pd.DataFrame:
    """Single-split comparison table for every registered strategy."""
    rows = []
    for name in STRATEGIES:
        r = validate_strategy(returns, name, train_frac, risk_free)
        rows.append({"strategy": name,
                     "in_sample_sharpe": r.in_sample["sharpe"],
                     "out_sample_sharpe": r.out_sample["sharpe"],
                     "sharpe_retained": r.sharpe_retained(),
                     "in_sample_vol": r.in_sample["vol"],
                     "out_sample_vol": r.out_sample["vol"]})
    return pd.DataFrame(rows)


def walk_forward(returns: pd.DataFrame, train_days: int = 2 * TRADING_DAYS,
                 test_days: int = TRADING_DAYS // 2, risk_free: float = 0.0) -> pd.DataFrame:
    """Rolling out-of-sample test for every registered strategy.

    Repeatedly fit on ``train_days``, hold the weights for the next ``test_days``,
    then roll forward by ``test_days``. The daily returns of all holding periods are
    stitched together and summarised, so every number is genuinely out-of-sample.
    Weights are reset at the start of each holding period and drift with prices
    within it is ignored (a standard simplification).
    """
    if len(returns) < train_days + test_days:
        raise ValueError("not enough data for one train/test window")
    held = {name: [] for name in STRATEGIES}
    windows = 0
    for start in range(0, len(returns) - train_days - test_days + 1, test_days):
        train = returns.iloc[start:start + train_days]
        test = returns.iloc[start + train_days:start + train_days + test_days]
        model = MarketModel.from_returns(train)
        for name, fn in STRATEGIES.items():
            held[name].append(test.values @ fn(model, risk_free))
        windows += 1

    rf_daily = risk_free / TRADING_DAYS
    rows = []
    for name, chunks in held.items():
        r = np.concatenate(chunks)
        vol = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
        wealth = np.cumprod(1 + r)
        rows.append({"strategy": name,
                     "windows": windows,
                     "oos_return": r.mean() * TRADING_DAYS,
                     "oos_vol": vol,
                     "oos_sharpe": (r.mean() - rf_daily) * TRADING_DAYS / vol if vol > 0 else np.nan,
                     "max_drawdown": float((wealth / np.maximum.accumulate(wealth) - 1).min())})
    return pd.DataFrame(rows)
