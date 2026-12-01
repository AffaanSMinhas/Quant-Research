# Quant maths, intuitively

An ongoing project to self-teach mathematics, once finished, i hope to publish it as a resource for learning.

Three connected projects on the mathematics of quantitative finance: an animated
explainer that builds the ideas from scratch, and two Python projects that apply
them to market data with tests and out-of-sample checks.

| project | what it is | open it |
|---|---|---|
| **Explainer website** | An animated walk from a single price to returns, logs, distributions, volatility, correlation, the efficient frontier, PCA and the spectral theorem. Each step shows the chart, the formula, the line of Python and, where it applies, the linear algebra underneath. | Open [`docs/index.html`](docs/index.html) in a browser. No install or server needed. |
| **[Portfolio risk model](portfolio-risk-model)** | Covariance risk, long-only optimisation (minimum variance, maximum Sharpe, efficient frontier), PCA, and out-of-sample validation on a 12-asset universe. 37 tests. | [`portfolio-risk-model/README.md`](portfolio-risk-model/README.md) |
| **[Pairs trading: KO–PEP](pairs-trading-cointegration)** | Engle–Granger and Johansen cointegration tests, hedge ratio, half-life, rolling stability, a structural-break test, and a cost-aware z-score backtest on held-out data. 18 tests. | [`pairs-trading-cointegration/README.md`](pairs-trading-cointegration/README.md) |

## How they connect

The explainer teaches each idea on simulated data; the two Python projects use the
same ideas on real prices. Log returns and stationarity lead into the
cointegration study; covariance, wᵀΣw, the efficient frontier and PCA lead into the
risk model.

## Engineering notes

- **Numbers come from code.** Every statistic, frontier point and PCA share in the
  explainer is computed by its authoring script; every figure and table in the two
  project READMEs is written by that project's `python -m src.analysis`.
- **Tested against known answers.** The Python tests check the optimiser against
  closed-form solutions and the cointegration statistics against synthetic data
  with known parameters. The explainer's tests check its maths helpers, its scene
  data and the links on its overview page.
- **Out-of-sample by default.** Parameters are fitted on a training window and
  frozen before anything is measured on the test window.

## Running everything

```bash
# explainer (Node 18+ and Python 3)
cd explainer && npm install && npm test && npm run build

# each Python project (Python 3.10+)
cd portfolio-risk-model && pip install -r requirements.txt && pytest && python -m src.analysis
cd pairs-trading-cointegration && pip install -r requirements.txt && pytest && python -m src.analysis
```

## Layout

```
docs/                          the built explainer website (static files)
explainer/                     its source, authoring script and tests
portfolio-risk-model/          Python project
pairs-trading-cointegration/   Python project
```
