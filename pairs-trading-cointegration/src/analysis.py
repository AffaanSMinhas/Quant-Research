"""
analysis.py — the full KO–PEP study, end to end.

    python -m src.analysis             # cached prices if present, else download
    python -m src.analysis --refresh   # force a fresh download

Steps: check both series are I(1); test for cointegration (Engle–Granger and
Johansen) on the training period; fit the hedge ratio there; freeze it and check
whether the spread stays stationary out of sample; track the hedge ratio and the
cointegration p-value through time; test for a break in the return relationship at
the split date; and backtest a z-score rule on the test period only.

Writes figures and summary.json to outputs/ and rewrites the Results section of
README.md (between the results markers) from those numbers.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .backtest import backtest, performance  # noqa: E402
from .data import DEFAULT_END, DEFAULT_START, X_TICKER, Y_TICKER, load_pair  # noqa: E402
from .pairs import (adf, chow_test, engle_granger, half_life, hedge_ratio, integration_order,  # noqa: E402
                    johansen, rolling_cointegration, rolling_hedge_ratio, zscore)

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
TRAIN_FRAC = 0.8
WINDOW = 756            # ≈ 3 years of trading days for the rolling statistics
ENTRY, EXIT, STOP, COST_BPS = 2.0, 0.0, 4.0, 5.0
log = logging.getLogger("analysis")


def _split_line(ax, date):
    ax.axvline(date, color="black", ls="--", lw=1, label="train / test split")
    ax.legend(fontsize=8, loc="upper left")


def make_figures(s: dict, out: Path) -> None:
    logp, spread, z, roll_beta, roll_p, bt, split = (s[k] for k in
        ("logp", "spread", "z", "roll_beta", "roll_p", "bt", "split"))
    y, x = logp.columns

    fig, ax = plt.subplots(figsize=(10, 4))
    (logp - logp.iloc[0]).plot(ax=ax, lw=1)
    ax.set_ylabel("log price, rebased to 0")
    ax.set_title(f"{y} and {x}: log prices")
    _split_line(ax, split)
    fig.tight_layout(); fig.savefig(out / "prices.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    mu, sd = s["train_mean"], s["train_std"]
    spread.plot(ax=ax, lw=0.8, color="#2f7fbf", label="spread")
    for k, style in ((0, "-"), (ENTRY, "--"), (-ENTRY, "--")):
        ax.axhline(mu + k * sd, color="#c0392b" if k else "black", ls=style, lw=1)
    ax.set_title(f"Spread {y} − α − β·{x} with the training-period hedge ratio (β = {s['fit'].beta:.3f}); "
                 f"dashed lines at ±{ENTRY:g}σ", fontsize=10)
    _split_line(ax, split)
    fig.tight_layout(); fig.savefig(out / "spread.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    roll_beta["beta"].plot(ax=axes[0], color="#e0a53b")
    axes[0].axhline(s["fit"].beta, color="black", ls="--", lw=1, label="training-period β")
    axes[0].set_ylabel("rolling β (3 years)"); axes[0].legend(fontsize=8)
    roll_p.plot(ax=axes[1], color="#3f9b4f")
    axes[1].axhline(0.05, color="#c0392b", ls="--", lw=1, label="5% significance")
    axes[1].set_ylabel("Engle–Granger p-value\n(3-year window)"); axes[1].legend(fontsize=8)
    axes[0].set_title("Is the relationship stable through time?")
    for a in axes:
        a.axvline(split, color="black", ls=":", lw=1)
    fig.tight_layout(); fig.savefig(out / "stability.png", dpi=150); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    bt["z"].plot(ax=axes[0], lw=0.8, color="#2f7fbf")
    for k in (ENTRY, -ENTRY):
        axes[0].axhline(k, color="#c0392b", ls="--", lw=1)
    axes[0].fill_between(bt.index, 0, 1, where=bt["position"] != 0, color="#e0a53b", alpha=0.2,
                         transform=axes[0].get_xaxis_transform(), label="position open")
    axes[0].set_ylim(min(-4.5, bt["z"].min() - 0.5), max(4.5, bt["z"].max() + 0.5))
    axes[0].set_ylabel("z-score (training stats)"); axes[0].legend(fontsize=8, loc="upper left")
    bt["equity"].plot(ax=axes[1], color="#3f9b4f")
    axes[1].axhline(1, color="black", lw=0.8)
    axes[1].set_ylabel(f"equity (after {COST_BPS:g} bp costs)")
    axes[0].set_title("Out-of-sample backtest of the z-score rule")
    fig.tight_layout(); fig.savefig(out / "backtest.png", dpi=150); plt.close(fig)


def _p(x: float) -> str:
    return f"{x:.3f}" if x >= 0.001 else "< 0.001"


def results_markdown(r: dict) -> str:
    y, x = r["y"], r["x"]
    io = r["integration"]
    eg_tr, eg_full = r["eg_train"], r["eg_full"]
    oos = r["adf_oos_spread"]
    bt_in, bt_out = r["backtest_in"], r["backtest_out"]
    verdict_train = "cointegrated" if eg_tr["pvalue"] < 0.05 else "not cointegrated"
    verdict_oos = "stationary" if oos["pvalue"] < 0.05 else "not stationary"
    lines = [
        f"Daily adjusted closes for {y} and {x}, {r['first']} to {r['last']} ({r['n_days']:,} days). "
        f"Training period {r['train_span']} ({TRAIN_FRAC:.0%}), test period {r['test_span']}. "
        f"Generated by `python -m src.analysis` on {r['generated']}.",
        "",
        "![Log prices](outputs/prices.png)",
        "",
        "| test | statistic | p-value | reading |",
        "|---|---:|---:|---|",
        f"| ADF, {y} log price (level) | | {_p(io[y]['level_pvalue'])} | "
        f"{'non-stationary' if io[y]['level_pvalue'] > 0.05 else 'stationary'} |",
        f"| ADF, {x} log price (level) | | {_p(io[x]['level_pvalue'])} | "
        f"{'non-stationary' if io[x]['level_pvalue'] > 0.05 else 'stationary'} |",
        f"| ADF, daily changes of both | | {_p(max(io[y]['diff_pvalue'], io[x]['diff_pvalue']))} (larger) | "
        f"{'stationary: both are I(1)' if io[y]['is_I1'] and io[x]['is_I1'] else 'check: not both I(1)'} |",
        f"| Engle–Granger, training period | {eg_tr['stat']:.2f} | {_p(eg_tr['pvalue'])} | {verdict_train} |",
        f"| Engle–Granger, full sample | {eg_full['stat']:.2f} | {_p(eg_full['pvalue'])} | "
        f"{'cointegrated' if eg_full['pvalue'] < 0.05 else 'not cointegrated'} |",
        f"| Johansen trace, training period | {r['johansen']['trace_stat']:.2f} (5% critical {r['johansen']['crit_5pct']:.2f}) | | "
        f"{'cointegrated' if r['johansen']['cointegrated'] else 'not cointegrated'} |",
        f"| ADF, out-of-sample spread (training α, β) | {oos['stat']:.2f} | {_p(oos['pvalue'])} | {verdict_oos} |",
        f"| Chow test, return regression at {r['chow']['break_date']} | {r['chow']['f_stat']:.2f} | "
        f"{_p(r['chow']['pvalue'])} | return β {r['chow']['beta_before']:.2f} before, {r['chow']['beta_after']:.2f} after |",
        "",
        f"Training-period hedge ratio: {y} = {r['alpha']:.3f} + {r['beta']:.3f} × {x} in log prices "
        f"(R² {r['r_squared']:.2f}). Half-life of the training spread: {r['half_life']:.0f} trading days. "
        f"The 3-year rolling Engle–Granger test is below 5% in {r['roll_share']:.0%} of windows, and the "
        f"3-year rolling β ranges from {r['beta_min']:.2f} to {r['beta_max']:.2f}.",
        "",
        "![Spread](outputs/spread.png)",
        "",
        "![Stability through time](outputs/stability.png)",
        "",
        "### Backtest",
        "",
        f"Enter at |z| > {ENTRY:g}, exit when z crosses {EXIT:g}, stop at |z| > {STOP:g}; z uses the training "
        f"mean and standard deviation; {COST_BPS:g} bp cost per change of position; returns per dollar of "
        "gross exposure. The in-sample row is shown only for comparison: its parameters were fitted on the "
        "same data.",
        "",
        "| period | annual return | volatility | Sharpe | max drawdown | trades | win rate | time in market |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, b in (("training (in-sample)", bt_in), ("test (out-of-sample)", bt_out)):
        win = "n/a" if np.isnan(b["win_rate"]) else f"{b['win_rate']:.0%}"
        lines.append(f"| {name} | {b['annual_return']:.1%} | {b['annual_vol']:.1%} | {b['sharpe']:.2f} | "
                     f"{b['max_drawdown']:.1%} | {b['n_trades']} | {win} | {b['time_in_market']:.0%} |")
    lines += ["", "![Backtest](outputs/backtest.png)"]
    return "\n".join(lines)


def update_readme(readme: Path, markdown: str) -> None:
    text = readme.read_text()
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no results markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{markdown}\n{END}{tail}")


def run(prices: pd.DataFrame, out: Path, readme: Path | None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    y, x = prices.columns
    logp = np.log(prices)
    cut = int(len(logp) * TRAIN_FRAC)
    train, split = logp.iloc[:cut], logp.index[cut]

    fit = hedge_ratio(train[y], train[x])
    spread = fit.spread(logp[y], logp[x])
    train_spread = spread.iloc[:cut]
    mu, sd = float(train_spread.mean()), float(train_spread.std())
    z = zscore(spread, mu, sd)

    bt_in = backtest(z.iloc[:cut], prices[y].iloc[:cut], prices[x].iloc[:cut], fit.beta,
                     ENTRY, EXIT, STOP, COST_BPS)
    bt_out = backtest(z.iloc[cut:], prices[y].iloc[cut:], prices[x].iloc[cut:], fit.beta,
                      ENTRY, EXIT, STOP, COST_BPS)
    roll_beta = rolling_hedge_ratio(logp[y], logp[x], WINDOW)
    roll_p = rolling_cointegration(logp[y], logp[x], WINDOW)
    rets = logp.diff()

    span = lambda d: f"{d.index[0]:%b %Y} to {d.index[-1]:%b %Y}"  # noqa: E731
    r = {
        "generated": pd.Timestamp.today().strftime("%d %B %Y"),
        "y": y, "x": x, "n_days": len(prices),
        "first": f"{prices.index[0]:%d %b %Y}", "last": f"{prices.index[-1]:%d %b %Y}",
        "train_span": span(train), "test_span": span(logp.iloc[cut:]),
        "integration": {y: integration_order(train[y]), x: integration_order(train[x])},
        "eg_train": engle_granger(train[y], train[x]),
        "eg_full": engle_granger(logp[y], logp[x]),
        "johansen": johansen(train[y], train[x]),
        "alpha": fit.alpha, "beta": fit.beta, "r_squared": fit.r_squared,
        "half_life": half_life(train_spread),
        "adf_oos_spread": adf(spread.iloc[cut:]),
        "chow": chow_test(rets[y], rets[x], split),
        "roll_share": float((roll_p < 0.05).mean()),
        "beta_min": float(roll_beta["beta"].min()), "beta_max": float(roll_beta["beta"].max()),
        "backtest_in": performance(bt_in), "backtest_out": performance(bt_out),
    }
    make_figures({"logp": logp, "spread": spread, "z": z, "roll_beta": roll_beta, "roll_p": roll_p,
                  "bt": bt_out, "split": split, "fit": fit, "train_mean": mu, "train_std": sd}, out)
    (out / "summary.json").write_text(json.dumps(r, indent=2, default=float))
    if readme is not None:
        update_readme(readme, results_markdown(r))
    return r


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="KO–PEP cointegration study")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--refresh", action="store_true", help="download prices even if cached")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prices = load_pair(Y_TICKER, X_TICKER, args.start, args.end,
                       cache=ROOT / "data" / "prices.csv", refresh=args.refresh)
    r = run(prices, ROOT / "outputs", ROOT / "README.md")
    log.info("done: %d days, results written to outputs/ and README.md", r["n_days"])


if __name__ == "__main__":
    main()
