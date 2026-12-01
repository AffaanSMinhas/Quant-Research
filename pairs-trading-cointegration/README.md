# Pairs trading: is Coca-Cola–PepsiCo still cointegrated?

Coca-Cola (KO) and PepsiCo (PEP) are the textbook example of a cointegrated pair:
two prices that wander, but whose gap keeps returning to the same level. A pairs
trade bets on that return. This project tests whether the relationship actually
holds, whether it survives out of sample, and whether a simple trading rule built
on it would have made money after costs.

## Method

Everything is fitted on the first 80% of the history and then **frozen**; the last
20% is used only for testing.

1. **Both prices must be I(1).** An ADF test should *fail* to reject a unit root in
   each log price (p > 0.05) and reject it in their daily changes (p < 0.05).
   Cointegration only makes sense between non-stationary series.
2. **Test for cointegration** with Engle–Granger (KO regressed on PEP), and
   cross-check with the Johansen trace test. Engle–Granger's p-values allow for the
   hedge ratio being estimated; a plain ADF test on the regression residuals would
   overstate the evidence.
3. **Hedge ratio and spread.** OLS of log KO on log PEP gives α and β; the spread is
   s = log KO − α − β·log PEP. Its half-life, from an AR(1) fit, says how fast it
   mean-reverts.
4. **Out of sample.** Apply the *training* α and β to the test period and check
   whether the spread is still stationary.
5. **Stability through time.** A 3-year rolling β, and the Engle–Granger p-value
   on 3-year windows, show when the relationship held and when it did not.
6. **Structural break.** A Chow test at the train/test date asks whether the
   relationship between the two stocks' daily returns changed. It is run on returns
   because they are stationary; on price levels the test's F distribution does not
   hold.
7. **Backtest.** z = (s − training mean) / training σ. Short the spread above +2,
   buy it below −2, close when z crosses 0, stop out beyond ±4. A position decided
   at today's close earns tomorrow's return, and every trade pays 5 bp.

## Results

<!-- results:start -->
This section is generated from the data by `python -m src.analysis` (see
[Running it](#running-it)). Run it once and it fills in the tests, the figures and
the backtest below.
<!-- results:end -->

## Reading the results

A pair can test as cointegrated over a long history and still be untradeable now. A
strategy that holds positions for days or weeks relies on the *recent*
relationship, which is why the rolling 3-year test matters more than the
full-sample one. Possible reasons for a relationship weakening, none of them tested
here:

- **Different businesses.** PepsiCo earns much of its revenue from snacks as well
  as drinks; Coca-Cola is almost entirely beverages. Shocks to one business line
  move the two stocks apart.
- **Index and ETF flows.** Passive and sector funds buy and sell both stocks
  together, adding co-movement that is not about fundamentals.
- **Faster arbitrage.** Electronic and high-frequency traders close simple price
  gaps faster than a daily rule can.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                       # 18 tests on synthetic pairs with known answers, offline
python -m src.analysis       # full study; downloads prices on the first run
python -m src.analysis --refresh --start 2005-01-01 --end 2025-01-01
```

## Layout

```
pairs-trading-cointegration/
  src/        data (download and cache) · pairs (statistics) · backtest · analysis
  tests/      pytest suite
  data/       prices.csv, the cached download
  outputs/    figures and summary.json written by src.analysis
```
