"""
pairs.py — the statistics of a two-asset cointegration (pairs) trade.

Everything works on *log* prices. If y and x are each non-stationary (I(1)) but
some combination  s = y − α − βx  is stationary, the pair is cointegrated: s, the
spread, keeps returning to its mean, and that is what a pairs trade bets on.

Order of the tests, and what each one is for
--------------------------------------------
1. ``integration_order``   each series must be non-stationary in levels
                           (ADF p > 0.05) and stationary in differences (p < 0.05).
2. ``engle_granger``       the cointegration test itself. Its p-values account for
                           α and β being estimated, which a plain ADF test on the
                           regression residuals does not (that test is too optimistic).
3. ``hedge_ratio``         OLS of y on x gives α and β, and so the spread.
4. ``half_life``           how fast the spread mean-reverts, from an AR(1) fit.
5. ``rolling_*``           whether β and the cointegration hold up through time.
6. ``chow_test``           whether the pair's *return* relationship changed at a
                           given date. This is run on returns, which are stationary;
                           on price levels the F distribution does not apply.
7. ``johansen``            a second, system-based cointegration test as a cross-check.
"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.regression.rolling import RollingOLS
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen


# Newer statsmodels can return a result object from adfuller; ask for the classic
# tuple where that option exists, so the code works on old and new versions alike.
_ADF_KW = {"result_object": False} if "result_object" in inspect.signature(adfuller).parameters else {}


# --------------------------------------------------------------------------- tests
def adf(series: pd.Series) -> dict:
    """Augmented Dickey–Fuller test (lag length chosen by AIC).
    Null hypothesis: the series has a unit root (is non-stationary)."""
    stat, pvalue, lags, nobs, crit, _ = adfuller(series.dropna(), autolag="AIC", **_ADF_KW)
    return {"stat": float(stat), "pvalue": float(pvalue), "lags": int(lags), "nobs": int(nobs),
            "crit_5pct": float(crit["5%"])}


def integration_order(series: pd.Series, alpha: float = 0.05) -> dict:
    """Check a series is I(1): non-stationary in levels, stationary once differenced."""
    level, diff = adf(series), adf(series.diff())
    return {"level_pvalue": level["pvalue"], "diff_pvalue": diff["pvalue"],
            "is_I1": level["pvalue"] > alpha and diff["pvalue"] < alpha}


def engle_granger(y: pd.Series, x: pd.Series) -> dict:
    """Engle–Granger test with y regressed on x (the same direction as the hedge
    regression, since the test is not symmetric). Null: no cointegration."""
    stat, pvalue, crit = coint(y, x, trend="c", autolag="AIC")
    return {"stat": float(stat), "pvalue": float(pvalue), "crit_5pct": float(crit[1])}


def johansen(y: pd.Series, x: pd.Series) -> dict:
    """Johansen trace test for at least one cointegrating vector (constant term,
    one lagged difference). Cointegrated at 5% if the trace statistic exceeds its
    critical value."""
    with warnings.catch_warnings():
        # statsmodels' eigen-solver can return values with a ~1e-17 imaginary part
        # from round-off; it discards them itself and warns. The result is unaffected.
        warnings.simplefilter("ignore", np.exceptions.ComplexWarning)
        res = coint_johansen(pd.concat([y, x], axis=1).dropna(), det_order=0, k_ar_diff=1)
    trace, crit = float(res.lr1[0]), float(res.cvt[0, 1])
    return {"trace_stat": trace, "crit_5pct": crit, "cointegrated": trace > crit}


# --------------------------------------------------------------------------- spread
@dataclass(frozen=True)
class HedgeFit:
    alpha: float
    beta: float
    r_squared: float

    def spread(self, y: pd.Series, x: pd.Series) -> pd.Series:
        """s = y − α − βx, using this fit's α and β (never re-estimated)."""
        return y - self.alpha - self.beta * x


def hedge_ratio(y: pd.Series, x: pd.Series) -> HedgeFit:
    """OLS of y on a constant and x."""
    res = sm.OLS(y, sm.add_constant(x)).fit()
    return HedgeFit(alpha=float(res.params.iloc[0]), beta=float(res.params.iloc[1]),
                    r_squared=float(res.rsquared))


def zscore(spread: pd.Series, mean: float, std: float) -> pd.Series:
    """Standardise a spread with a mean and standard deviation fixed in advance
    (from the training period), so the z-score never uses future data."""
    return (spread - mean) / std


def half_life(spread: pd.Series) -> float:
    """Days for a deviation to halve, from the AR(1) fit Δs_t = a + λ s_{t−1} + ε.
    With φ = 1 + λ, the half-life is −ln 2 / ln φ. Infinite if there is no pull back."""
    s = spread.dropna()
    res = sm.OLS(s.diff().iloc[1:], sm.add_constant(s.shift(1).iloc[1:])).fit()
    phi = 1 + float(res.params.iloc[1])
    return float(-np.log(2) / np.log(phi)) if 0 < phi < 1 else float("inf")


# --------------------------------------------------------------------------- stability
def rolling_hedge_ratio(y: pd.Series, x: pd.Series, window: int = 756) -> pd.DataFrame:
    """α and β from OLS on a trailing window (756 trading days ≈ 3 years)."""
    params = RollingOLS(y, sm.add_constant(x), window=window).fit().params
    params.columns = ["alpha", "beta"]
    return params.dropna()


def rolling_cointegration(y: pd.Series, x: pd.Series, window: int = 756, step: int = 21) -> pd.Series:
    """Engle–Granger p-value on a trailing window, recomputed every ``step`` days."""
    out = {}
    for end in range(window, len(y) + 1, step):
        out[y.index[end - 1]] = engle_granger(y.iloc[end - window:end], x.iloc[end - window:end])["pvalue"]
    return pd.Series(out, name="eg_pvalue")


def chow_test(y_returns: pd.Series, x_returns: pd.Series, break_date) -> dict:
    """Chow test for a change in the regression y_ret = a + b·x_ret at ``break_date``.

    F = ((RSS_pooled − RSS_1 − RSS_2) / k) / ((RSS_1 + RSS_2) / (n − 2k)), with k = 2.
    Run on returns because they are stationary; on price levels the residuals are
    strongly autocorrelated and the F distribution does not hold.
    """
    df = pd.concat([y_returns, x_returns], axis=1).dropna()
    df.columns = ["y", "x"]
    before, after = df[df.index < break_date], df[df.index >= break_date]
    rss = lambda d: float(sm.OLS(d["y"], sm.add_constant(d["x"])).fit().ssr)  # noqa: E731
    k, n = 2, len(df)
    r1, r2 = rss(before), rss(after)
    f_stat = ((rss(df) - r1 - r2) / k) / ((r1 + r2) / (n - 2 * k))
    beta = lambda d: float(sm.OLS(d["y"], sm.add_constant(d["x"])).fit().params.iloc[1])  # noqa: E731
    return {"break_date": str(pd.Timestamp(break_date).date()), "f_stat": float(f_stat),
            "pvalue": float(stats.f.sf(f_stat, k, n - 2 * k)),
            "beta_before": beta(before), "beta_after": beta(after)}
