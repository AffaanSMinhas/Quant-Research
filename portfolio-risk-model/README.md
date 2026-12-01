# Portfolio risk model

A tested Python pipeline for multi-asset portfolio risk: covariance and correlation,
long-only portfolio optimisation (minimum variance, maximum Sharpe, the efficient
frontier), PCA risk decomposition, and out-of-sample validation on a single split
and on rolling walk-forward windows.

The question it answers is practical: **does an "optimal" portfolio, chosen on
history, still look optimal on data it has not seen?**

## Results

<!-- results:start -->
This section is generated from the data by `python -m src.analysis` (see
[Running it](#running-it)). Run it once and it fills in the figures, the
validation tables and the headline numbers below.
<!-- results:end -->

## What the pipeline does

| step | module | what it does |
|---|---|---|
| Data | `src/data.py` | Downloads adjusted closes for 12 assets (tech, energy, healthcare, consumer staples, financials, gold, long bonds, the S&P 500), caches them to `data/prices.csv`, drops incomplete days and converts to returns. |
| Risk model | `src/risk.py` | Covariance and correlation matrices, portfolio return wᵀμ and volatility √(wᵀΣw), and a `MarketModel` holding annualised estimates. |
| Optimisation | `src/optimise.py` | Minimum-variance and maximum-Sharpe portfolios and the efficient frontier, long-only, with SciPy's SLSQP and analytic gradients. |
| PCA | `src/pca.py` | Eigendecomposition of the covariance or the correlation matrix; variance explained per component. |
| Validation | `src/validate.py` | Fits each strategy on a training window and measures it on the following one: a 60/40 split, then a walk-forward of 2-year fits and 6-month holds. |
| Report | `src/analysis.py` | Runs everything, saves figures and tables to `outputs/`, and rewrites the Results section above. |

## The maths, briefly

- **Returns.** Portfolio maths uses simple returns, r = p(t)/p(t−1) − 1, because a
  portfolio's simple return is exactly the weighted sum of its assets' simple returns.
  Log returns add up over *time* but not across *assets*, so they are only an
  approximation here.
- **Risk.** Portfolio variance is the quadratic form wᵀΣw. The off-diagonal
  covariances are what make diversification work: with low or negative co-movement
  a mix can be calmer than any single asset in it.
- **Correlation.** ρ = cov(A, B) / (σ_A σ_B), which is also the cosine of the angle
  between the two mean-centred return vectors (tested in `tests/test_risk.py`).
- **Optimisation.** Minimise wᵀΣw, or maximise (wᵀμ − r_f)/√(wᵀΣw), subject to
  Σw = 1 and 0 ≤ w ≤ 1. The frontier is traced from the minimum-variance return
  upwards; portfolios below that return are dominated and are not part of it.
- **PCA.** The principal components are the eigenvectors of Σ and each eigenvalue
  is the variance along its direction. Σ is symmetric, so the spectral theorem
  guarantees real eigenvalues and orthonormal components (`np.linalg.eigh`).
- **Units.** Means and covariances are annualised with 252 trading days. A
  risk-free rate is always an annual rate, and Sharpe ratios are annualised.

## Design decisions worth knowing

- **Rescaling before optimising.** Daily variances are around 10⁻⁴, so small that
  SLSQP's stopping rule treats an equal-weight starting point as already optimal.
  An earlier version of this project did exactly that, and its "minimum-variance"
  portfolio was really equal weight. Each problem is now rescaled so the average
  variance is 1 (this does not move the optimum) and solved with analytic gradients.
  `tests/test_optimise.py` checks the results against closed-form solutions on data
  with very different volatilities, so the bug cannot come back unnoticed.
- **Strategies are pluggable.** A strategy is a function from a `MarketModel` to
  weights, registered with `@strategy("name")`. Every validation table picks up a
  new strategy automatically.
- **Prices are cached.** `data/prices.csv` is committed, so the analysis reruns
  offline and gives the same numbers until you ask for `--refresh`.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                         # 37 tests, all offline, a few seconds
python -m src.analysis         # full pipeline; downloads prices on the first run
python -m src.analysis --risk-free 0.03 --refresh   # other options
```

## Limitations

- Expected returns are historical means, the noisiest input; that noise is what the
  validation measures.
- The 12 assets were chosen with hindsight, all of them survivors.
- Walk-forward rebalancing ignores transaction costs and the weight drift between
  rebalances.
- Sample covariance only. Ledoit–Wolf shrinkage would be a natural next step for a
  larger universe, where the sample covariance becomes unstable.

## Layout

```
portfolio-risk-model/
  src/        data · risk · optimise · pca · validate · analysis
  tests/      pytest suite (synthetic data, no network)
  data/       prices.csv, the cached download
  outputs/    figures and tables written by src.analysis
```
