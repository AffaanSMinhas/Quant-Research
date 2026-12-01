"""
analysis.py — run the whole pipeline end to end.

    python -m src.analysis                 # use cached prices if present, else download
    python -m src.analysis --refresh       # force a fresh download
    python -m src.analysis --risk-free 0.03

Writes to outputs/:
  heatmap.png, frontier.png, pca_scree.png   figures
  validation.csv, walk_forward.csv            out-of-sample tables
  summary.json                                every headline number
and rewrites the Results section of README.md (between the results markers) from
those numbers, so the README always matches the latest run.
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

from .data import DEFAULT_END, DEFAULT_START, DEFAULT_TICKERS, load_prices, returns_from_prices  # noqa: E402
from .optimise import efficient_frontier, maximum_sharpe_portfolio, minimum_variance_portfolio  # noqa: E402
from .pca import pca_of_returns  # noqa: E402
from .risk import MarketModel  # noqa: E402
from .validate import train_test_split, validate_all, walk_forward  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"
log = logging.getLogger("analysis")


# --------------------------------------------------------------------------- figures
def plot_heatmap(corr: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdYlGn")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="correlation")
    ax.set_title("Correlation of daily returns")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_frontier(model: MarketModel, frontier: pd.DataFrame, w_min, w_max,
                  risk_free: float, path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(model.n), size=4000)        # random long-only mixes
    cloud_ret = w @ model.mean.values
    cloud_vol = np.sqrt(np.einsum("ij,jk,ik->i", w, model.cov.values, w))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(cloud_vol, cloud_ret, s=4, alpha=0.25, color="#3f9b4f", label="random long-only portfolios")
    ax.plot(frontier["risk"], frontier["target_return"], color="#e0a53b", lw=2.5, label="efficient frontier")
    vols = np.sqrt(np.diag(model.cov.values))
    ax.scatter(vols, model.mean.values, color="black", s=18, zorder=3)
    for name, x, y in zip(model.assets, vols, model.mean.values):
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=8)
    ax.scatter(model.volatility(w_min), model.expected_return(w_min), color="#2f7fbf", s=70, zorder=4,
               label="minimum variance")
    ax.scatter(model.volatility(w_max), model.expected_return(w_max), color="#c0392b", s=70, zorder=4,
               label=f"maximum Sharpe (risk-free {risk_free:.1%})")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("annual volatility")
    ax.set_ylabel("annual expected return (historical mean)")
    ax.set_title("Efficient frontier (long-only, full sample)")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_scree(pca_cov, pca_corr, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, res, title in ((axes[0], pca_cov, "covariance matrix"), (axes[1], pca_corr, "correlation matrix")):
        k = np.arange(1, len(res.eigenvalues) + 1)
        ax.bar(k, res.explained_variance_ratio, color="#e0a53b")
        ax.plot(k, np.cumsum(res.explained_variance_ratio), color="#17150F", marker="o", ms=3, label="cumulative")
        ax.set_xticks(k)
        ax.set_xlabel("principal component")
        ax.set_title(f"PCA of the {title}")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].set_ylabel("share of total variance")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- README
def _pct(x: float) -> str:
    return f"{x:.1%}"


def _top_weights(weights, assets, k: int = 4) -> str:
    order = np.argsort(weights)[::-1][:k]
    return ", ".join(f"{assets[i]} {weights[i]:.0%}" for i in order if weights[i] >= 0.005)


def results_markdown(s: dict) -> str:
    """Render the Results section from the summary dictionary."""
    v = pd.DataFrame(s["validation"]).set_index("strategy")
    wf = pd.DataFrame(s["walk_forward"]).set_index("strategy")
    lines = [
        f"Daily adjusted prices for {len(s['tickers'])} assets ({', '.join(s['tickers'])}), "
        f"{s['first_date']} to {s['last_date']}: {s['n_days']:,} trading days. "
        f"Simple returns, annualised with 252 trading days, risk-free rate {_pct(s['risk_free'])}. "
        f"Generated by `python -m src.analysis` on {s['generated']}.",
        "",
        "![Correlation heatmap](outputs/heatmap.png)",
        "",
        "![Efficient frontier](outputs/frontier.png)",
        "",
        f"Over the full sample the minimum-variance portfolio has volatility {_pct(s['min_var']['vol'])} "
        f"(lowest single asset: {s['lowest_vol_asset']} at {_pct(s['lowest_vol'])}); its largest holdings are "
        f"{s['min_var']['top']}. The maximum-Sharpe portfolio holds {s['max_sharpe']['top']}.",
        "",
        "![PCA scree plots](outputs/pca_scree.png)",
        "",
        f"The first principal component explains {_pct(s['pca']['cov_pc1'])} of the variance of the "
        f"covariance matrix and {_pct(s['pca']['corr_pc1'])} of the correlation matrix; "
        f"{s['pca']['corr_k90']} components are needed to reach 90% on the correlation matrix.",
        "",
        "### Out-of-sample validation",
        "",
        f"**Single split.** Fit on {s['split']['train']}, tested on {s['split']['test']}.",
        "",
        "| strategy | in-sample Sharpe | out-of-sample Sharpe | in-sample vol | out-of-sample vol |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in v.iterrows():
        lines.append(f"| {name} | {r.in_sample_sharpe:.2f} | {r.out_sample_sharpe:.2f} | "
                     f"{_pct(r.in_sample_vol)} | {_pct(r.out_sample_vol)} |")
    lines += [
        "",
        f"**Walk-forward.** Fit on 2 years, hold for the next 6 months, roll forward "
        f"({int(wf['windows'].iloc[0])} windows). Every figure below is out-of-sample.",
        "",
        "| strategy | return | volatility | Sharpe | max drawdown |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, r in wf.iterrows():
        lines.append(f"| {name} | {_pct(r.oos_return)} | {_pct(r.oos_vol)} | {r.oos_sharpe:.2f} | {_pct(r.max_drawdown)} |")
    return "\n".join(lines)


def update_readme(readme: Path, markdown: str) -> None:
    text = readme.read_text()
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no results markers")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(f"{head}{START}\n{markdown}\n{END}{tail}")


# --------------------------------------------------------------------------- pipeline
def run(prices: pd.DataFrame, out: Path, readme: Path | None, risk_free: float = 0.0) -> dict:
    """Run every step on a price frame and write the outputs. Returns the summary."""
    out.mkdir(parents=True, exist_ok=True)
    returns = returns_from_prices(prices, kind="simple")
    model = MarketModel.from_returns(returns)

    plot_heatmap(returns.corr(), out / "heatmap.png")

    w_min = minimum_variance_portfolio(model.cov)
    w_max = maximum_sharpe_portfolio(model.mean, model.cov, risk_free)
    frontier = efficient_frontier(model.mean, model.cov, n_points=50)
    plot_frontier(model, frontier, w_min, w_max, risk_free, out / "frontier.png")

    pca_cov, pca_corr = pca_of_returns(returns, "covariance"), pca_of_returns(returns, "correlation")
    plot_scree(pca_cov, pca_corr, out / "pca_scree.png")

    validation = validate_all(returns, train_frac=0.6, risk_free=risk_free)
    validation.to_csv(out / "validation.csv", index=False)
    wf = walk_forward(returns, risk_free=risk_free)
    wf.to_csv(out / "walk_forward.csv", index=False)

    train, test = train_test_split(returns, 0.6)
    vols = np.sqrt(np.diag(model.cov.values))
    span = lambda df: f"{df.index[0]:%b %Y} to {df.index[-1]:%b %Y}"  # noqa: E731
    summary = {
        "generated": pd.Timestamp.today().strftime("%d %B %Y"),
        "tickers": model.assets,
        "first_date": f"{returns.index[0]:%d %b %Y}",
        "last_date": f"{returns.index[-1]:%d %b %Y}",
        "n_days": len(returns),
        "risk_free": risk_free,
        "lowest_vol_asset": model.assets[int(np.argmin(vols))],
        "lowest_vol": float(vols.min()),
        "min_var": {"vol": model.volatility(w_min), "ret": model.expected_return(w_min),
                    "top": _top_weights(w_min, model.assets),
                    "weights": dict(zip(model.assets, map(float, w_min)))},
        "max_sharpe": {"vol": model.volatility(w_max), "ret": model.expected_return(w_max),
                       "sharpe": model.sharpe(w_max, risk_free), "top": _top_weights(w_max, model.assets),
                       "weights": dict(zip(model.assets, map(float, w_max)))},
        "pca": {"cov_pc1": float(pca_cov.explained_variance_ratio[0]),
                "corr_pc1": float(pca_corr.explained_variance_ratio[0]),
                "corr_k90": pca_corr.n_components_for(0.9)},
        "split": {"train": span(train), "test": span(test)},
        "validation": validation.to_dict(orient="records"),
        "walk_forward": wf.to_dict(orient="records"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    if readme is not None:
        update_readme(readme, results_markdown(summary))
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--risk-free", type=float, default=0.0, help="annual rate, e.g. 0.03")
    parser.add_argument("--refresh", action="store_true", help="download prices even if cached")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    prices = load_prices(DEFAULT_TICKERS, args.start, args.end,
                         cache=ROOT / "data" / "prices.csv", refresh=args.refresh)
    summary = run(prices, ROOT / "outputs", ROOT / "README.md", args.risk_free)
    log.info("done: %d trading days, results written to outputs/ and README.md", summary["n_days"])


if __name__ == "__main__":
    main()
