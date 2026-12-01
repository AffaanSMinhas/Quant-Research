"""
backtest.py — a simple z-score pairs-trading rule, tested without look-ahead.

The rule
--------
* z > +entry: the spread is unusually wide, so short it (short y, long β of x).
* z < −entry: the spread is unusually narrow, so go long it (long y, short β of x).
* Close when z crosses back through ``exit`` towards zero, or when |z| passes
  ``stop`` (the relationship may have broken).

Accounting
----------
* A position decided at the close of day t earns day t+1's return, never day t's.
* Holding +1 of the spread means $1 long y and $β short x. Daily P&L is
  r_y − β·r_x on simple returns, expressed per dollar of gross exposure (1 + |β|).
* Each change of position costs ``cost_bps`` basis points of gross exposure traded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def positions(z: pd.Series, entry: float = 2.0, exit: float = 0.0, stop: float = 4.0) -> pd.Series:
    """Position held at the end of each day: +1 long spread, −1 short, 0 flat."""
    pos, out = 0, []
    for value in z.to_numpy():
        if pos == 0:
            if value > entry and value < stop:
                pos = -1
            elif value < -entry and value > -stop:
                pos = 1
        elif pos == 1 and (value >= -exit or value <= -stop):
            pos = 0
        elif pos == -1 and (value <= exit or value >= stop):
            pos = 0
        out.append(pos)
    return pd.Series(out, index=z.index, name="position")


def backtest(z: pd.Series, y_prices: pd.Series, x_prices: pd.Series, beta: float,
             entry: float = 2.0, exit: float = 0.0, stop: float = 4.0,
             cost_bps: float = 5.0) -> pd.DataFrame:
    """Daily P&L of the rule. Returns a frame with z, position, return and equity."""
    pos = positions(z, entry, exit, stop)
    leg = (y_prices.pct_change() - beta * x_prices.pct_change()) / (1 + abs(beta))
    held = pos.shift(1).fillna(0)                      # decided yesterday, earned today
    costs = pos.diff().abs().fillna(pos.abs()) * cost_bps / 1e4
    ret = (held * leg).fillna(0) - costs
    return pd.DataFrame({"z": z, "position": pos, "return": ret, "equity": (1 + ret).cumprod()})


def trades(bt: pd.DataFrame) -> pd.DataFrame:
    """One row per completed or open trade: side, entry and exit dates, return."""
    rows, start, side = [], None, 0
    for date, p in bt["position"].items():
        if side == 0 and p != 0:
            start, side = date, p
        elif side != 0 and p != side:
            rows.append((start, date, side))
            start, side = (date, p) if p != 0 else (None, 0)
    if side != 0:
        rows.append((start, bt.index[-1], side))
    out = []
    for s, e, side in rows:
        r = bt.loc[s:e, "return"].iloc[1:]               # returns earned while held
        out.append({"entry": s, "exit": e, "side": "long spread" if side > 0 else "short spread",
                    "days": len(r), "return": float((1 + r).prod() - 1)})
    return pd.DataFrame(out, columns=["entry", "exit", "side", "days", "return"])


def performance(bt: pd.DataFrame, periods_per_year: int = 252) -> dict:
    """Annualised return, volatility, Sharpe (0% risk-free), drawdown and trade stats."""
    r = bt["return"]
    vol = r.std(ddof=1) * np.sqrt(periods_per_year)
    equity = bt["equity"]
    t = trades(bt)
    return {
        "annual_return": float(r.mean() * periods_per_year),
        "annual_vol": float(vol),
        "sharpe": float(r.mean() * periods_per_year / vol) if vol > 0 else float("nan"),
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "total_return": float(equity.iloc[-1] - 1),
        "n_trades": int(len(t)),
        "win_rate": float((t["return"] > 0).mean()) if len(t) else float("nan"),
        "time_in_market": float((bt["position"] != 0).mean()),
    }
