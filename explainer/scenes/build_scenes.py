"""
build_scenes.py — authoring script for the explainer.

Writes two files that the site bundles at build time:
  src/data/raw.json     the datasets the scenes draw on
  src/data/scenes.json  the ordered list of scenes (the timeline)

Every number the site shows that comes from a calculation (sample statistics,
the efficient frontier, PCA variance shares) is computed here from the data,
rather than typed in by hand. The browser code only draws.

Run from the explainer/ folder:  python scenes/build_scenes.py
Uses the Python standard library only.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MINUS = "−"

# ---------------------------------------------------------------------------
# Data: one simulated price. Daily log returns are drawn from a normal
# distribution (a geometric random walk), so the price looks realistic and the
# return histogram is genuinely built from the same series.
# ---------------------------------------------------------------------------
DAYS = 1500
DAILY_DRIFT = 0.0004
DAILY_VOL = 0.011


def simulate_log_returns(count=DAYS, mu=DAILY_DRIFT, sigma=DAILY_VOL, seed=7):
    rng = random.Random(seed)
    return [rng.gauss(mu, sigma) for _ in range(count)]


def prices_from_returns(log_returns, start=100.0):
    p = [start]
    for r in log_returns:
        p.append(p[-1] * math.exp(r))
    return p


def pick_window(prices, size):
    """The most active stretch of `size` prices: the clearest one to draw."""
    best, score = 0, -1.0
    for i in range(len(prices) - size):
        w = prices[i:i + size]
        s = sum(abs(w[j + 1] - w[j]) for j in range(len(w) - 1))
        if s > score:
            best, score = i, s
    return prices[best:best + size]


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    """Population standard deviation (divide by n), matching np.std's default."""
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


LOG_RETURNS = simulate_log_returns()
PRICES = prices_from_returns(LOG_RETURNS)
RET_MEAN = mean(LOG_RETURNS)
RET_STD = std(LOG_RETURNS)
RET_RANGE = [round(RET_MEAN - 4 * RET_STD, 4), round(RET_MEAN + 4 * RET_STD, 4)]


def build_raw():
    return {
        "prices": [round(p, 3) for p in pick_window(PRICES, 60)],
        "returns": [round(r, 6) for r in LOG_RETURNS],
        "frontier": {"cloud": CLOUD, **FRONTIER},
    }


# ---------------------------------------------------------------------------
# Portfolio maths for the frontier scenes: three assets with the covariance
# matrix shown in the "Building a portfolio" heatmap.
# ---------------------------------------------------------------------------
ASSETS = ["A", "B", "C"]
MU = [0.14, 0.10, 0.06]                       # expected annual returns
COV = [[0.048, 0.021, -0.006],
       [0.021, 0.031, 0.004],
       [-0.006, 0.004, 0.019]]                # annual covariance matrix


def port_stats(w):
    ret = sum(wi * mi for wi, mi in zip(w, MU))
    var = sum(w[i] * w[j] * COV[i][j] for i in range(3) for j in range(3))
    return math.sqrt(max(var, 0.0)), ret


def random_portfolios(n=420, seed=11):
    """Long-only weights drawn uniformly from the simplex (a flat Dirichlet)."""
    rng = random.Random(seed)
    pts = []
    for _ in range(n):
        e = [rng.expovariate(1.0) for _ in range(3)]
        s = sum(e)
        risk, ret = port_stats([x / s for x in e])
        pts.append([round(risk, 5), round(ret, 5)])
    return pts


def frontier(grid=400, bins=60):
    """Long-only frontier: for each return level, the lowest-risk mix.

    Searches a fine grid over the weight simplex and returns the minimum-variance
    point, the maximum-Sharpe point (0% risk-free rate), and the frontier split
    into its efficient (upper) and inefficient (lower) branches.
    """
    best = {}
    lo, hi = min(MU), max(MU)
    min_var = max_sharpe = None
    for i in range(grid + 1):
        for j in range(grid + 1 - i):
            w = [i / grid, j / grid, (grid - i - j) / grid]
            risk, ret = port_stats(w)
            if min_var is None or risk < min_var[0]:
                min_var = (risk, ret, w)
            if risk > 0 and (max_sharpe is None or ret / risk > max_sharpe[1] / max_sharpe[0]):
                max_sharpe = (risk, ret, w)
            k = min(bins, int((ret - lo) / (hi - lo) * bins))
            if k not in best or risk < best[k][0]:
                best[k] = (risk, ret)
    curve = [best[k] for k in sorted(best)]
    split = min_var[1]
    mv = [round(min_var[0], 5), round(min_var[1], 5)]
    upper = [[round(r, 5), round(m, 5)] for r, m in curve if m > split]
    lower = [[round(r, 5), round(m, 5)] for r, m in curve if m < split]

    def point(p):
        return {"risk": round(p[0], 5), "ret": round(p[1], 5), "w": [round(x, 3) for x in p[2]]}

    return {
        "efficient": [mv] + upper,
        "inefficient": lower + [mv],
        "minVar": point(min_var),
        "maxSharpe": point(max_sharpe),
        "assets": [{"name": a, "risk": round(math.sqrt(COV[k][k]), 5), "ret": MU[k]}
                   for k, a in enumerate(ASSETS)],
    }


FRONTIER = frontier()
CLOUD = random_portfolios()


def fr(**opts):
    """Frontier render block: what to show. The geometry is the 'frontier' dataset."""
    return {"mode": "frontier", "state": {}, "fr": opts}


# ---------------------------------------------------------------------------
# PCA of a 2x2 covariance matrix, used for the variance-explained bars.
# ---------------------------------------------------------------------------
def pca_shares_2x2(sig_a, sig_b, rho):
    a, b, c = sig_a ** 2, sig_b ** 2, rho * sig_a * sig_b
    tr, det = a + b, a * b - c * c
    disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    return [round(l1 / tr, 3), round(l2 / tr, 3)]


PCA_CLOUD = {"rho": 0.8, "sigA": 1.6, "sigB": 0.8}
PCA_SHARES = pca_shares_2x2(PCA_CLOUD["sigA"], PCA_CLOUD["sigB"], PCA_CLOUD["rho"])

# A many-asset spectrum, shown on screen as illustrative rather than measured.
SPECTRUM = {"values": [0.62, 0.16, 0.09, 0.05, 0.03],
            "labels": ["PC1", "PC2", "PC3", "PC4", "PC5"],
            "caption": "illustrative numbers"}


def hist(**opts):
    """Histogram of the simulated daily log returns (the 'returns' dataset)."""
    return {"mode": "histogram", "state": {},
            "hist": {"bins": 31, "range": RET_RANGE, "mean": round(RET_MEAN, 6),
                     "sigma": round(RET_STD, 6), "xLabel": "Daily log return",
                     "countLabel": "How often", "ticks": "pct", **opts}}


def zhist(**opts):
    """Histogram of the same returns after standardising them (z-scores)."""
    return {"mode": "histogram", "state": {},
            "hist": {"bins": 31, "range": [-4, 4], "mean": 0.0, "sigma": 1.0,
                     "xLabel": "Return in σ units (z)", "countLabel": "How often", **opts}}


DICE = [7, 7, 8, 10, 6, 6, 7, 7, 8, 9, 9, 10, 4, 8, 9, 7, 7, 7, 4, 4,
        9, 10, 10, 10, 9, 5, 2, 6, 5, 10, 9, 9, 9, 8, 9, 7, 9, 4, 11, 8]


def dice(stacked, **opts):
    return {"mode": "histogram", "state": {},
            "hist": {"values": DICE, "categories": list(range(2, 13)), "stacked": stacked,
                     "xLabel": "Dice total", "countLabel": "How often" if stacked else "Dice total",
                     **opts}}



# shorthand for a render block
def R(primitives, state, **extra):
    d = {"primitives": primitives, "window": 40, "state": state}
    d.update(extra)
    return d


def scenes():
    return [
        # 1 — streaming price line
        {"id": "s1", "topic": "Differencing",
         "description": "A simulated price, moving \u2014 going nowhere in particular. Just a line, drifting.",
         "data": "prices", "transform": "none",
         "render": R(["line"], {"barsAmt": 0, "diffView": 0, "stream": 1}, yLabel="Price")},

        # 2 — analyse (hold)
        {"id": "s2", "topic": None,
         "description": "We want to find patterns in this line \u2014 and for that we reach for mathematical and statistical tools.",
         "data": "prices", "transform": "none",
         "render": R(["line"], {"barsAmt": 0, "diffView": 0, "stream": 1}, yLabel="Price")},

        # 3 — noisy (hold)
        {"id": "s3", "topic": None,
         "description": "But the raw price is awkward for those tools. Its level drifts with no fixed centre, so \u2018how big is a typical move?\u2019 has no stable answer.",
         "data": "prices", "transform": "none",
         "render": R(["line"], {"barsAmt": 0, "diffView": 0, "stream": 1}, yLabel="Price")},

        # 4 — need stationary (hold)
        {"id": "s4", "topic": None,
         "description": "We need it stationary \u2014 statistically the same from one stretch to the next, hovering around a fixed centre. The way there is to stop watching the price itself and watch how much it changes.",
         "data": "prices", "transform": "none",
         "render": R(["line"], {"barsAmt": 0, "diffView": 0, "stream": 1}, yLabel="Price")},

        # 5 — line becomes bars
        {"id": "s5", "topic": None,
         "description": "Let\u2019s look at it as bars \u2014 the same information, in a shape we can pull apart.",
         "data": "prices", "transform": "none",
         "render": R(["line", "bars"], {"barsAmt": 1, "diffView": 0, "stream": 1}, yLabel="Price")},

        # 6 — pick a bar (freeze)
        {"id": "s6", "topic": None,
         "description": "Take this one bar. Call it p.",
         "data": "prices", "transform": "difference",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 0, "stream": 0, "pickP": 1},
                     yLabel="Price", pick={"index": "mid"}),
         "formula": [{"t": "p", "c": "p"}],
         "codeNote": {"python": "p = prices[t]", "explain": "One price at time t \u2014 a single element of the list."}},

        # 7 — label p(t)
        {"id": "s7", "topic": None,
         "description": "It sits at position t, so we\u2019ll write it p(t).",
         "data": "prices", "transform": "difference",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 0, "stream": 0, "pickP": 1},
                     yLabel="Price", pick={"index": "mid"}),
         "formula": [{"t": "p", "c": "p"}, {"t": "(t)", "c": "p"}],
         "codeNote": {"python": "p_t = prices[t]", "explain": "Indexing by t names the moment."}},

        # 8 — pick previous
        {"id": "s8", "topic": None,
         "description": "Now take the bar just behind it \u2014 p(t" + MINUS + "1), the price one step earlier.",
         "data": "prices", "transform": "difference",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 0, "stream": 0, "pickP": 1, "pickPrev": 1},
                     yLabel="Price", pick={"index": "mid"}),
         "formula": [{"t": "p(t)", "c": "p"}, {"t": MINUS, "c": "ink"}, {"t": "p(t" + MINUS + "1)", "c": "prev"}],
         "codeNote": {"python": "p_prev = prices[t-1]", "explain": "t-1 steps back one moment in the list."}},

        # 9 — subtract → r(t) (picked bar collapses to its difference)
        {"id": "s9", "topic": None,
         "description": "Subtract the one before from this one. The result \u2014 the change \u2014 we call r(t).",
         "data": "prices", "transform": "difference",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 0, "stream": 0, "pickP": 1, "pickPrev": 1, "subtract": 1},
                     yLabel="Price", pick={"index": "mid"}),
         "formula": [{"t": "r(t)", "c": "ink"}, {"t": "=", "c": "ink"}, {"t": "p(t)", "c": "p"}, {"t": MINUS, "c": "ink"}, {"t": "p(t" + MINUS + "1)", "c": "prev"}],
         "codeNote": {"python": "r_t = prices[t] - prices[t-1]", "explain": "The difference: how much price moved in one step."}},

        # 10 — apply everywhere (ripple), generalize
        {"id": "s10", "topic": None,
         "description": "Now apply that everywhere \u2014 every bar becomes its own change from the moment before.",
         "data": "prices", "transform": "difference",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 0, "diffAll": 1}, yLabel="Change"),
         "formula": [{"t": "r(t)", "c": "ink"}, {"t": "=", "c": "ink"}, {"t": "p(t)", "c": "ink"}, {"t": MINUS, "c": "ink"}, {"t": "p(t" + MINUS + "1)", "c": "ink"}],
         "generalize": True,
         "codeNote": {"python": "import numpy as np\nr = np.diff(prices)", "explain": "np.diff does it across the whole array at once."}},

        # 11 — centred streaming differences
        {"id": "s11", "topic": None,
         "description": "There it is: a series that hovers around a stable centre (the average step, called the drift) \u2014 differencing, our first attempt. But it has a catch we\u2019ll hit in a moment: this raw change can\u2019t tell us how BIG a move really is.",
         "data": "prices", "transform": "difference",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 1, "diffAll": 1}, yLabel="Change"),
         "formula": [{"t": "r(t)", "c": "ink"}, {"t": "=", "c": "ink"}, {"t": "p(t)", "c": "ink"}, {"t": MINUS, "c": "ink"}, {"t": "p(t" + MINUS + "1)", "c": "ink"}],
         "generalize": True},
        # ===== RETURNS (percentage + log, two answers to one question) =====
        {"id": "s12", "topic": "Returns",
         "description": "We have change that hovers around a stable centre. But what does a change of +1 actually MEAN? Is it the same for a \u00a31 stock and a \u00a3100 stock? That flaw sends us looking for a better measure of change.",
         "data": "prices", "transform": "difference",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 1, "diffAll": 1}, yLabel="Change")},

        {"id": "s13", "topic": None,
         "description": "Zoom in on two prices \u2014 one small, one large.",
         "data": "prices", "transform": "none",
         "render": {"mode": "twoPrice", "state": {}, "two": {"small": 1, "large": 8}, "yLabel": "Price"}},

        {"id": "s14", "topic": None,
         "description": "Add 1 to the small one. It doubles \u2014 a huge move.",
         "data": "prices", "transform": "none",
         "render": {"mode": "twoPrice", "state": {"addSmall": 1}, "two": {"small": 1, "large": 8}, "yLabel": "Price"}},

        {"id": "s15", "topic": None,
         "description": "Add the same 1 to the large one. It barely stirs.",
         "data": "prices", "transform": "none",
         "render": {"mode": "twoPrice", "state": {"addSmall": 1, "addLarge": 1}, "two": {"small": 1, "large": 8}, "yLabel": "Price"}},

        {"id": "s16", "topic": None,
         "description": "Same absolute change, totally different meaning. The fix: measure change RELATIVE to where it started. The moment we do that, \u2018change\u2019 becomes a RETURN \u2014 a move judged against its starting point.",
         "data": "prices", "transform": "none",
         "render": {"mode": "twoPrice", "state": {"addSmall": 1, "addLarge": 1, "proportion": 1}, "two": {"small": 1, "large": 8}, "yLabel": "Price"},
         "descriptive": [{"t": "change measured relative to its start = a RETURN", "c": "ink"}]},

        {"id": "s17", "topic": None,
         "description": "Answer one: the percentage return. Measure change as a proportion \u2014 a percentage of where it started.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pctDerive", "state": {}, "pd": {"old": 100, "new": 110}, "yLabel": "Price"}},

        {"id": "s17b", "topic": None,
         "description": "We take the new value \u2014 where the price ended up.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pctDerive", "state": {}, "pd": {"old": 100, "new": 110, "showNew": True}, "yLabel": "Price"},
         "descriptive": [{"t": "new value", "c": "p", "pulse": True}],
         "formula": [{"t": "p(t)", "c": "p"}]},

        {"id": "s17c", "topic": None,
         "description": "And take away the old value \u2014 where it started.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pctDerive", "state": {}, "pd": {"old": 100, "new": 110, "showNew": True, "showOld": True}, "yLabel": "Price"},
         "descriptive": [{"t": "new value", "c": "p"}, {"t": "\u2212 old value", "c": "prev", "pulse": True}],
         "formula": [{"t": "p(t)", "c": "p"}, {"t": MINUS, "c": "ink"}, {"t": "p(t"+MINUS+"1)", "c": "prev"}]},

        {"id": "s17d", "topic": None,
         "description": "Then divide by the old value \u2014 that gives the change as a fraction of where it began.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pctDerive", "state": {}, "pd": {"old": 100, "new": 110, "showNew": True, "showOld": True, "showResult": True}, "yLabel": "Price"},
         "descriptive": [{"t": "( new value", "c": "p"}, {"t": "\u2212 old value )", "c": "prev"}, {"t": "\u00f7 old value", "c": "prev", "pulse": True}],
         "formula": [{"t": "R =", "c": "ink"}, {"t": "( p(t)", "c": "p"}, {"t": MINUS, "c": "ink"}, {"t": "p(t"+MINUS+"1) )", "c": "prev"}, {"t": "\u00f7", "c": "ink"}, {"t": "p(t"+MINUS+"1)", "c": "prev"}],
         "generalize": True,
         "codeNote": {"python": "R = (prices[t]-prices[t-1])/prices[t-1]", "explain": "Change as a fraction of the start."}},

        # --- percentage trap, expanded ---
        {"id": "s18", "topic": None,
         "description": "So percentages are our fix. But before we trust them, we check: do they behave when chained over time?",
         "data": "prices", "transform": "none",
         "render": {"mode": "pctDerive", "state": {}, "pd": {"old": 100, "new": 100, "startLine": 100}, "yLabel": "Price"}},

        {"id": "s19", "topic": None,
         "description": "Take a price of 100. Add 10% \u2014 it grows by a tenth of itself, up to 110.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pctDerive", "state": {}, "pd": {"old": 100, "new": 110, "showNew": True, "startLine": 100}, "yLabel": "Price"},
         "formula": [{"t": "+10%", "c": "p"}]},

        {"id": "s20", "topic": None,
         "description": "Now reduce that by 10%. Ten percent of 110 is 11 \u2014 bigger than the 10 we added. So we drop to 99, below where we began.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pctDerive", "state": {}, "pd": {"old": 110, "new": 99, "showNew": True, "startLine": 100}, "yLabel": "Price"},
         "formula": [{"t": MINUS+"10%", "c": "prev"}]},

        {"id": "s21", "topic": None,
         "description": "So +10% then \u221210% does NOT return you to the start. You land at 99, not 100 \u2014 the moves don\u2019t cancel.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pctDerive", "state": {}, "pd": {"old": 110, "new": 99, "showNew": True, "startLine": 100}, "yLabel": "Price"},
         "formula": [{"t": "+10%", "c": "p"}, {"t": MINUS, "c": "ink"}, {"t": "10%", "c": "prev"}, {"t": "\u2260 start", "c": "ink"}]},

        {"id": "s22", "topic": None,
         "description": "This is the trap. The percentage return is a complete, usable return \u2014 but this one flaw (it doesn\u2019t add cleanly over time) is why quants reach for a SECOND answer. Not a replacement of the idea \u2014 a better-behaved version.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pctDerive", "state": {}, "pd": {"old": 110, "new": 99, "showNew": True, "startLine": 100}, "yLabel": "Price"}},

        {"id": "s23", "topic": None,
         "description": "Answer two: the log return \u2014 same job as the percentage, but it adds. It starts with a growth factor: not the change, but the ratio of new to old. It answers \u2018times what?\u2019",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100]}, "yLabel": "Price"},
         "descriptive": [{"t": "growth factor = new \u00f7 old", "c": "ink"}]},

        {"id": "s24", "topic": None,
         "description": "100 going to 110 is \u00d71.10 \u2014 multiply by 1.10 to get there.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110], "stepLabel": {"txt": "\u00d71.10", "col": "amber", "bar": 1}}, "yLabel": "Price"},
         "formula": [{"t": "\u00d71.10", "c": "p"}]},

        {"id": "s25", "topic": None,
         "description": "110 going back to 100 is \u00d70.909 \u2014 multiply by 0.909 to return.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110, 100], "stepLabel": {"txt": "\u00d70.909", "col": "blue", "bar": 2}}, "yLabel": "Price"},
         "formula": [{"t": "\u00d70.909", "c": "prev"}]},

        {"id": "s26", "topic": None,
         "description": "Multiply the two ratios and you land home: 1.10 \u00d7 0.909 = 1. Ratios are scalings \u2014 a stretch of a stretch \u2014 so they combine by multiplying, and the two undo each other.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110, 100]}, "yLabel": "Price"},
         "formula": [{"t": "\u00d71.10", "c": "p"}, {"t": "\u00d7", "c": "ink"}, {"t": "0.909", "c": "prev"}, {"t": "= 1", "c": "ink"}]},

        {"id": "s27", "topic": None,
         "description": "But growth factors still aren\u2019t enough. They combine by multiplying \u2014 and statistics (means, variance, risk) is built on adding. We can\u2019t just switch everything to multiplication; the maths needs a sum.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110, 100]}, "yLabel": "Price"},
         "descriptive": [{"t": "stats needs +, growth factors give \u00d7", "c": "ink"}]},

        {"id": "s27b", "topic": None,
         "description": "Here is the idea that makes logs work. Picture two number-worlds. INSIDE a log lives the multiplicative world \u2014 times, divide, powers. OUTSIDE lives the additive world \u2014 plus, minus. A log carries you from one to the other, and every operation drops one rung: \u00d7 becomes +, \u00f7 becomes \u2212.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110, 100]}, "yLabel": "Price"},
         "descriptive": [{"t": "log = the translator: ", "c": "ink"}, {"t": "\u00d7", "c": "p"}, {"t": " becomes ", "c": "ink"}, {"t": "+", "c": "prev"}]},

{"id": "s28", "topic": None,
         "description": "So we need a tool that turns \u00d7 into +. Take a quantity that multiplies, and get back something that adds. That tool is the logarithm.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110, 100]}, "yLabel": "Price"},
         "descriptive": [{"t": "turn", "c": "ink"}, {"t": "\u00d7", "c": "p"}, {"t": "into", "c": "ink"}, {"t": "+", "c": "prev"}]},

        {"id": "s29", "topic": None,
         "description": "Here is the cleanest way to see a log: a log is an exponent. Remember exponents \u2014 10\u00b3 means 10\u00d710\u00d710. The exponent, 3, just counts how many times you multiply.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110, 100]}, "yLabel": "Price"},
         "descriptive": [{"t": "a log is an exponent", "c": "ink"}]},

        {"id": "s30", "topic": None,
         "description": "And exponents have a rule: to multiply powers of the same base, you ADD the exponents. 10\u00b2 \u00d7 10\u00b3 = 10\u2075. Multiplying became adding \u2014 because exponents only ever stack by addition.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110, 100]}, "yLabel": "Price"},
         "formula": [{"t": "10\u00b2", "c": "p"}, {"t": "\u00d7", "c": "ink"}, {"t": "10\u00b3", "c": "prev"}, {"t": "=", "c": "ink"}, {"t": "10\u2075", "c": "ink"}]},

        {"id": "s31", "topic": None,
         "description": "So what IS a log? It answers: how many times do I multiply to reach a number? log\u2081\u2080(1000) = 3, because 10\u00d710\u00d710 = 1000. A log counts multiplications.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110, 100]}, "yLabel": "Price"},
         "descriptive": [{"t": "log = how many multiplications", "c": "ink"}]},

        {"id": "s32", "topic": None,
         "description": "Picture it on a bar: its height is built from repeated multiplication. The log is simply the count of those steps \u2014 the exponent that produced the value.",
         "data": "prices", "transform": "none",
         "render": {"mode": "logCount", "state": {}, "lc": {"value": 1000, "base": 10}, "yLabel": "Value"},
         "descriptive": [{"t": "10 \u00d7 10 \u00d7 10 = 1000, so log = 3", "c": "ink"}]},

        {"id": "s33", "topic": None,
         "description": "And here is the magic \u2014 the exponent rule in disguise. Because a log IS the exponent, multiplying two numbers adds their logs: log(a\u00d7b) = log a + log b. Multiplying becomes adding.",
         "data": "prices", "transform": "none",
         "render": {"mode": "logCount", "state": {}, "lc": {"combine": True, "a": 100, "b": 10, "base": 10}, "yLabel": "Value"},
         "formula": [{"t": "log(a\u00d7b)", "c": "ink"}, {"t": "=", "c": "ink"}, {"t": "log a", "c": "p"}, {"t": "+", "c": "ink"}, {"t": "log b", "c": "prev"}]},

        {"id": "s33b", "topic": None,
         "description": "The same rule works twice, and this is the key for returns. Multiply inside \u2192 add outside. DIVIDE inside \u2192 SUBTRACT outside. The operations flip together, because the log drops each one a rung.",
         "data": "prices", "transform": "none",
         "render": {"mode": "logCount", "state": {}, "lc": {"combine": True, "a": 100, "b": 10, "base": 10}, "yLabel": "Value"},
         "formula": [{"t": "ln(a\u00d7b) = ln a + ln b", "c": "p"}, {"t": "  \u2022  ", "c": "ink"}, {"t": "ln(a\u00f7b) = ln a \u2212 ln b", "c": "prev"}]},

{"id": "s34", "topic": None,
         "description": "One thing to settle: the base. We used base 10 to count multiplications, but quants always use base e (\u2248 2.718), written \u2018ln\u2019. Same idea \u2014 log counts multiplications \u2014 just a base that fits growth. We\u2019ll see why shortly.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110, 100]}, "yLabel": "Price"},
         "descriptive": [{"t": "base e, written ln", "c": "ink"}]},

        {"id": "s35", "topic": None,
         "description": "Now the log return. Two equal ways to see it. Way one: take the growth factor 1.10 and log it \u2014 ln(1.10) = 0.0953. We are logging the ratio itself, not any bar.",
         "data": "prices", "transform": "none",
         "render": {"mode": "additivity", "state": {}, "add": {"vals": [100, 110], "stepLabel": {"txt": "\u00d71.10", "col": "amber", "bar": 1}}, "yLabel": "Price"},
         "formula": [{"t": "ln(1.10)", "c": "p"}, {"t": "=", "c": "ink"}, {"t": "0.0953", "c": "p"}]},

        {"id": "s36", "topic": None,
         "description": "Way two, the pipeline\u2019s way: log EVERY price first. Watch the shape change \u2014 each bar\u2019s height becomes ln(price). The tall price bars compress into log-price bars.",
         "data": "prices", "transform": "logPrice",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 0, "stream": 0}, yLabel="ln(price)"),
         "descriptive": [{"t": "every price \u2192 ln(price)", "c": "ink"}]},

        {"id": "s37", "topic": None,
         "description": "Difference these log-prices once. By the identity, ln p(t) \u2212 ln p(t\u22121) = ln(p(t)\u00f7p(t\u22121)) \u2014 the division IS the subtraction. So \u2018log the growth factor\u2019 and \u2018difference the log-prices\u2019 are the SAME single operation. Not a second differencing \u2014 pick either recipe, never both.",
         "data": "prices", "transform": "logPrice",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 0, "stream": 0, "pickP": 1, "pickPrev": 1, "subtract": 1}, yLabel="ln(price)", pick={"index": "mid"}),
         "formula": [{"t": "ln p(t)", "c": "p"}, {"t": MINUS, "c": "ink"}, {"t": "ln p(t"+MINUS+"1)", "c": "prev"}, {"t": "= ln(p(t)\u00f7p(t"+MINUS+"1))", "c": "ink"}],
         "descriptive": [{"t": "two recipes, one operation \u2014 pick either, never both", "c": "ink"}]},

        {"id": "s38", "topic": None,
         "description": "Apply it across every bar \u2014 one line of code. The result adds cleanly to zero over a round trip: the flaw that broke percentages is gone.",
         "data": "prices", "transform": "logReturn",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 0, "diffAll": 1}, yLabel="Log return"),
         "formula": [{"t": "r(t)", "c": "ink"}, {"t": "=", "c": "ink"}, {"t": "ln p(t)", "c": "ink"}, {"t": MINUS, "c": "ink"}, {"t": "ln p(t"+MINUS+"1)", "c": "ink"}],
         "generalize": True,
         "codeNote": {"python": "r = np.diff(np.log(prices))", "explain": "Log every price, then difference \u2014 one line."}},

        {"id": "s39", "topic": None,
         "description": "Log returns act like percentages for small moves but add correctly over time. This is the return quants actually use.",
         "data": "prices", "transform": "logReturn",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 1, "diffAll": 1}, yLabel="Log return"),
         "formula": [{"t": "r(t)", "c": "ink"}, {"t": "=", "c": "ink"}, {"t": "ln p(t)", "c": "ink"}, {"t": MINUS, "c": "ink"}, {"t": "ln p(t"+MINUS+"1)", "c": "ink"}],
         "generalize": True},

        # ===== WHY e =====
        {"id": "s40", "topic": "Why e",
         "description": "But why base e? Start with \u00a31 growing 100% in a year. Compound it once: \u00a31 becomes \u00a32. Simple.",
         "data": "prices", "transform": "none",
         "render": {"mode": "compound", "state": {}, "cmp": {"n": 1}, "yLabel": "Value"}},

        {"id": "s41", "topic": None,
         "description": "Now split the year into two half-steps of 50% each, compounding on itself. \u00a31 \u2192 \u00a32.25. Splitting finer earns a little more.",
         "data": "prices", "transform": "none",
         "render": {"mode": "compound", "state": {}, "cmp": {"n": 2}, "yLabel": "Value"}},

        {"id": "s42", "topic": None,
         "description": "Twelve monthly steps: \u00a32.61. Daily: \u00a32.71. Each finer split adds less than the last \u2014 the gains are shrinking toward a ceiling.",
         "data": "prices", "transform": "none",
         "render": {"mode": "compound", "state": {}, "cmp": {"n": 12}, "yLabel": "Value"}},

        {"id": "s43", "topic": None,
         "description": "Compound every instant \u2014 infinitely fine \u2014 and it converges exactly to 2.71828\u2026 That ceiling IS e. e is what continuous, smooth growth reaches.",
         "data": "prices", "transform": "none",
         "render": {"mode": "compound", "state": {}, "cmp": {"n": 365}, "yLabel": "Value"},
         "descriptive": [{"t": "e = continuous growth", "c": "ink"}]},

        {"id": "s44", "topic": None,
         "description": "So ln \u2014 log base e \u2014 measures growth as if it compounds continuously, every instant. So a log return IS the continuously-compounded rate of growth between two prices. That\u2019s the natural fit.",
         "data": "prices", "transform": "none",
         "render": {"mode": "compound", "state": {}, "cmp": {"n": 365}, "yLabel": "Value"},
         "descriptive": [{"t": "ln = continuous rate of growth", "c": "ink"}]},

        {"id": "s45", "topic": None,
         "description": "And one clean gift. Plot y = ln(x). Its steepness at any point x is exactly 1/x \u2014 no messy constant, unlike every other base.",
         "data": "prices", "transform": "none",
         "render": {"mode": "slope", "state": {}, "slp": {"x": 2}, "yLabel": "ln(x)"},
         "formula": [{"t": "slope of ln(x)", "c": "ink"}, {"t": "=", "c": "ink"}, {"t": "1/x", "c": "p"}]},

        {"id": "s46", "topic": None,
         "description": "That clean slope is why the calculus quants live in \u2014 the models that price options and measure risk \u2014 stays simple with ln. Any other base drags a constant through every equation. e removes it.",
         "data": "prices", "transform": "none",
         "render": {"mode": "slope", "state": {}, "slp": {"x": 4}, "yLabel": "ln(x)"},
         "descriptive": [{"t": "clean derivative \u2192 clean calculus", "c": "ink"}]},

        {"id": "s47", "topic": "Recap: the pipeline",
         "description": "Let\u2019s retrace the whole journey \u2014 why each step exists.",
         "data": "prices", "transform": "none",
         "render": R(["line"], {"barsAmt": 0, "diffView": 0, "stream": 1}, yLabel="Price")},

        {"id": "s48", "topic": None,
         "description": "The first step in shaping our data: raw price drifts with no centre, so we DIFFERENCE \u2014 each value minus the one before \u2014 giving change that hovers around a stable centre (the drift).",
         "data": "prices", "transform": "difference",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 1, "diffAll": 1}, yLabel="Change"),
         "formula": [{"t": "p(t)", "c": "ink"}, {"t": MINUS, "c": "ink"}, {"t": "p(t"+MINUS+"1)", "c": "ink"}]},

        {"id": "s49", "topic": None,
         "description": "That raw change isn\u2019t comparable, so we measure it RELATIVE to its start \u2014 a return. Two answers exist: the percentage return, and the log return.",
         "data": "prices", "transform": "difference",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 1, "diffAll": 1}, yLabel="Change"),
         "formula": [{"t": "(p(t)", "c": "ink"}, {"t": MINUS, "c": "ink"}, {"t": "p(t"+MINUS+"1))", "c": "ink"}, {"t": "\u00f7 p(t"+MINUS+"1)", "c": "ink"}]},

        {"id": "s49b", "topic": None,
         "description": "The percentage return is comparable but doesn\u2019t add over time. The log return fixes exactly that \u2014 same job, but additive \u2014 by logging the growth factor (which IS differencing the log-price).",
         "data": "prices", "transform": "logReturn",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 1, "diffAll": 1}, yLabel="Log return"),
         "formula": [{"t": "r(t)", "c": "ink"}, {"t": "=", "c": "ink"}, {"t": "ln p(t)", "c": "ink"}, {"t": MINUS, "c": "ink"}, {"t": "ln p(t"+MINUS+"1)", "c": "ink"}],
         "generalize": True},

        {"id": "s49c", "topic": None,
         "description": "Not stacked steps \u2014 successive answers to one question: measure change so it\u2019s comparable AND additive. Differencing makes it stationary; the return makes it comparable; the log makes it additive. The log return does all three at once.",
         "data": "prices", "transform": "logReturn",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 1, "diffAll": 1}, yLabel="Log return"),
         "formula": [{"t": "r(t)", "c": "ink"}, {"t": "=", "c": "ink"}, {"t": "ln p(t)", "c": "ink"}, {"t": MINUS, "c": "ink"}, {"t": "ln p(t"+MINUS+"1)", "c": "ink"}],
         "generalize": True},
        # ===== RETURN DISTRIBUTION: what is a distribution =====
        {"id": "s50", "topic": "Distributions",
         "description": "Before returns, one idea on its own: a distribution. Forget finance. Imagine rolling two dice, again and again, and writing down each total.",
         "data": "prices", "transform": "none",
         "render": dice(False, xLabel="Dice total")},

        {"id": "s51", "topic": None,
         "description": "Here they are in the order we rolled them \u2014 roll 1, roll 2, roll 3, along the bottom, each dot\u2019s height its total. Just noise over time, exactly like our returns. One roll tells us nothing.",
         "data": "prices", "transform": "none",
         "render": dice(False, xLabel="Dice total")},

        {"id": "s52", "topic": None,
         "description": "So drop the time axis entirely. Stop asking \u2018when did each happen\u2019 and ask \u2018how often did each value happen\u2019. Re-place every roll by its value, and stack repeats into a column.",
         "data": "prices", "transform": "none",
         "render": dice(True, xLabel="Dice total"),
         "descriptive": [{"t": "stack each value by how often it appears", "c": "ink"}]},

        {"id": "s53", "topic": None,
         "description": "That shape IS the distribution. The height of each column is how often that value happens. Totals near 7 pile up; 2 and 12 are rare. The shape tells you what to expect.",
         "data": "prices", "transform": "none",
         "render": dice(True, xLabel="Dice total"),
         "descriptive": [{"t": "distribution = the shape of how often each value occurs", "c": "ink"}]},

        {"id": "s54", "topic": None,
         "description": "Why line the columns up smallest-to-largest? Because then distance across the axis is real \u2014 7 and 8 sit close, 2 and 12 far apart. That ordering is what lets us later measure \u2018how far from the middle\u2019: the spread, and the rare tails at the edges.",
         "data": "prices", "transform": "none",
         "render": dice(True, xLabel="Dice total (small \u2192 large)"),
         "descriptive": [{"t": "ordered by size \u2192 distance and tails become measurable", "c": "ink"}]},
        # ===== RETURN DISTRIBUTION (applied) =====
        {"id": "s55", "topic": None,
         "description": "Now back to finance. Here are the log returns of our simulated price \u2014 a realistic random walk with about 1.1% daily volatility \u2014 bouncing over time. Same problem as the dice: in order, it\u2019s just noise.",
         "data": "prices", "transform": "logReturn",
         "render": R(["bars"], {"barsAmt": 1, "diffView": 1, "stream": 0, "diffAll": 1}, yLabel="Log return")},

        {"id": "s56", "topic": None,
         "description": "So do exactly what we did with the dice. Drop the time axis. Ask instead: how often does each size of return happen?",
         "data": "returns", "transform": "none",
         "render": hist(xLabel="Daily log return (small \u2192 large)"),
         "descriptive": [{"t": "stack returns by size", "c": "ink"}]},

        {"id": "s57", "topic": None,
         "description": "This shape is the return distribution. Small moves near the centre are common; big moves are rare. With enough data it bulges in the middle and thins at the edges \u2014 the bell shape.",
         "data": "returns", "transform": "none",
         "render": hist(),
         "descriptive": [{"t": "returns cluster near zero, extremes are rare", "c": "ink"}]},

        {"id": "s58", "topic": None,
         "description": "The centre of the pile is the mean \u2014 the average return, the drift. For daily returns it is tiny \u2014 very close to zero.",
         "data": "returns", "transform": "none",
         "render": hist(showMean=True, meanLabel="mean (drift)"),
         "formula": [{"t": "mean", "c": "p"}, {"t": "= average return = drift", "c": "ink"}]},

        {"id": "s59", "topic": None,
         "description": "How wide the pile spreads from that centre is the volatility \u2014 the standard deviation, sigma. Narrow pile = calm; wide pile = wild.",
         "data": "returns", "transform": "none",
         "render": hist(showMean=True, showSigma=True),
         "formula": [{"t": "\u03c3", "c": "prev"}, {"t": "= spread = volatility", "c": "ink"}]},

        {"id": "s60", "topic": None,
         "description": "The edges \u2014 far from the mean \u2014 are the tails. Rare, but these are the crashes and spikes. Their size is what risk really cares about.",
         "data": "returns", "transform": "none",
         "render": hist(showMean=True, tails=True, tailK=2),
         "descriptive": [{"t": "tails = rare extreme moves = crash risk", "c": "ink"}]},

        {"id": "s61", "topic": None,
         "description": "Measure distance from the mean in units of sigma, and you can compare any market on one scale. A move of 2\u03c3 is notable; 5\u03c3 should almost never happen \u2014 yet in real markets crashes happen far more often than a bell predicts. That excess is fat tails.",
         "data": "returns", "transform": "none",
         "render": hist(showMean=True, tails=True, tailK=2),
         "descriptive": [{"t": "normalise by \u03c3 \u2192 compare markets, spot fat tails", "c": "ink"}]},

        {"id": "s62", "topic": "Volatility (\u03c3)",
         "description": "Volatility is one number: standard deviation, \u03c3. Let\u2019s build it. Take a handful of returns and mark each one\u2019s distance from the mean \u2014 the deviation. Some above, some below.",
         "data": "prices", "transform": "none",
         "render": {"mode": "sigmaCalc", "state": {}, "sc": {"values": [0.004, -0.011, 0.002, 0.014, -0.006], "mean": 0.0006, "step": "dev"}},
         "descriptive": [{"t": "deviation = value \u2212 mean", "c": "ink"}]},

        {"id": "s63", "topic": None,
         "description": "Above and below would cancel if we just added them. So square each deviation \u2014 now all are positive, and big deviations count much more than small ones.",
         "data": "prices", "transform": "none",
         "render": {"mode": "sigmaCalc", "state": {}, "sc": {"values": [0.004, -0.011, 0.002, 0.014, -0.006], "mean": 0.0006, "step": "sq"}},
         "formula": [{"t": "(value \u2212 mean)\u00b2", "c": "prev"}]},

        {"id": "s64", "topic": None,
         "description": "Average those squares \u2014 that average is the variance. It measures spread, but in squared units.",
         "data": "prices", "transform": "none",
         "render": {"mode": "sigmaCalc", "state": {}, "sc": {"values": [0.004, -0.011, 0.002, 0.014, -0.006], "mean": 0.0006, "step": "avg"}},
         "formula": [{"t": "variance", "c": "ink"}, {"t": "= average of squares (\u00f7 n)", "c": "ink"}]},

        {"id": "s65", "topic": None,
         "description": "Take the square root to get back to normal units. That is \u03c3 \u2014 the standard deviation, the typical distance a return sits from the mean. That is volatility.",
         "data": "prices", "transform": "none",
         "render": {"mode": "sigmaCalc", "state": {}, "sc": {"values": [0.004, -0.011, 0.002, 0.014, -0.006], "mean": 0.0006, "step": "root"}},
         "formula": [{"t": "\u03c3", "c": "prev"}, {"t": "= \u221avariance = typical distance", "c": "ink"}],
         "codeNote": {"python": "sigma = np.std(returns)", "explain": "np.std divides by n by default (ddof=0). Pass ddof=1 for the sample estimate, which divides by n \u2212 1."}},

        {"id": "s66", "topic": None,
         "description": "Now normalise: divide every return by \u03c3. This re-expresses each move in units of volatility instead of raw size. A return becomes \u2018how many \u03c3 from the mean\u2019 \u2014 a z-score.",
         "data": "returns", "transform": "zscore",
         "render": zhist(showMean=True, showSigma=True),
         "formula": [{"t": "z", "c": "ink"}, {"t": "= (return \u2212 mean) \u00f7 \u03c3", "c": "prev"}],
         "codeNote": {"python": "z = (returns - returns.mean()) / returns.std()", "explain": "Centre, then scale by volatility."}},

        {"id": "s67", "topic": None,
         "description": "Why bother? Two reasons. Every market now sits on one scale \u2014 a 3\u03c3 move means the same everywhere. And extremes are readable: past \u00b12\u03c3 is rare, past \u00b15\u03c3 should almost never happen \u2014 when it does often, that\u2019s fat tails.",
         "data": "returns", "transform": "zscore",
         "render": zhist(showMean=True, tails=True, tailK=2),
         "descriptive": [{"t": "one scale for all markets; tails become comparable", "c": "ink"}]},

        {"id": "s68", "topic": "Recap: distribution",
         "description": "So: returns over time \u2192 drop time, stack by size \u2192 a bell. Centre = drift, width = volatility, edges = tail risk. One shape holds a market\u2019s whole character.",
         "data": "returns", "transform": "none",
         "render": hist(showMean=True, showSigma=True)},
        # ===== COVARIANCE & CORRELATION =====
        {"id": "s69", "topic": "Correlation",
         "description": "One asset has a distribution. But you never hold just one \u2014 a portfolio is many. The new question: do two assets move together, or apart?",
         "data": "prices", "transform": "none",
         "render": {"mode": "scatter", "state": {}, "sc2": {"rho": 0.0, "n": 70, "colorAxes": True, "label1": "Asset A return", "label2": "Asset B return"}},
         "descriptive": [{"t": "do two assets move together?", "c": "ink"}]},

        {"id": "s70", "topic": None,
         "description": "How do we even plot two stocks at once? Each DAY gives two numbers \u2014 A\u2019s return and B\u2019s return. Pair them: A across (amber), B up (blue). That pairing is one dot.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {"rho": 0.8, "stage": "pair", "sigA": 1.2, "sigB": 1.2}},
         "descriptive": [{"t": "one day = (A return, B return) = one dot", "c": "ink"}]},

        {"id": "s71", "topic": None,
         "description": "Every day becomes a dot at its own (A, B). A dot isn\u2019t \u2018an A\u2019 or \u2018a B\u2019 \u2014 it\u2019s a day, belonging to both. Stack all the days and a cloud appears.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {"rho": 0.8, "stage": "raw", "sigA": 1.2, "sigB": 1.2, "grow": True}},
         "descriptive": [{"t": "each dot = one day, using both returns", "c": "ink"}]},

        {"id": "s72", "topic": None,
         "description": "When both rise together, dots line up bottom-left to top-right \u2014 positive. If one rises as the other falls, they slope the other way \u2014 negative. A shapeless blob means unrelated.",
         "data": "prices", "transform": "none",
         "render": {"mode": "scatter", "state": {}, "sc2": {"rho": 0.85, "n": 80, "colorAxes": True, "showLabel": True, "label1": "Asset A return", "label2": "Asset B return"}}},

        {"id": "s73", "topic": None,
         "description": "A distinction that trips everyone up. Deviation is per-day: how far ONE day sits from the mean, with a sign. Sigma is the whole asset\u2019s typical deviation \u2014 one positive number. Deviation is the daily signal; sigma is the yardstick.",
         "data": "prices", "transform": "none",
         "render": {"mode": "scatter", "state": {}, "sc2": {"rho": 0.85, "n": 80, "colorAxes": True, "devDot": 12, "label1": "Asset A return", "label2": "Asset B return"}},
         "descriptive": [{"t": "deviation = one day, signed", "c": "p"}, {"t": " \u2022 ", "c": "ink"}, {"t": "sigma = overall size", "c": "prev"}]},

        {"id": "s74", "topic": None,
         "description": "Covariance. Pick one day: it has two deviations \u2014 how far A sat from meanA (amber), how far B from meanB (blue). Multiply them.",
         "data": "prices", "transform": "none",
         "render": {"mode": "scatter", "state": {}, "sc2": {"rho": 0.85, "n": 80, "colorAxes": True, "devDot": 12, "label1": "Asset A return", "label2": "Asset B return"}},
         "formula": [{"t": "(A\u2212meanA)", "c": "p"}, {"t": "\u00d7", "c": "ink"}, {"t": "(B\u2212meanB)", "c": "prev"}]},

        {"id": "s75", "topic": None,
         "description": "The product is an area. Same sign \u2192 positive (they agreed that day); opposite \u2192 negative. The sign asks: did they move the same way?",
         "data": "prices", "transform": "none",
         "render": {"mode": "scatter", "state": {}, "sc2": {"rho": 0.85, "n": 80, "colorAxes": True, "product1": 12, "label1": "Asset A return", "label2": "Asset B return"}},
         "formula": [{"t": "same sign \u2192 +", "c": "ink"}, {"t": " \u2022 ", "c": "ink"}, {"t": "opposite \u2192 \u2212", "c": "ink"}]},

        {"id": "s76", "topic": None,
         "description": "Every day at once: green where they agreed, red where they disagreed. Mostly green = they move together. Average all the products \u2014 that average is the covariance.",
         "data": "prices", "transform": "none",
         "render": {"mode": "scatter", "state": {}, "sc2": {"rho": 0.85, "n": 80, "colorAxes": True, "products": True, "label1": "Asset A return", "label2": "Asset B return"}},
         "formula": [{"t": "cov", "c": "ink"}, {"t": "= average of ", "c": "ink"}, {"t": "(A\u2212meanA)", "c": "p"}, {"t": "\u00d7", "c": "ink"}, {"t": "(B\u2212meanB)", "c": "prev"}],
         "codeNote": {"python": "cov = np.mean((A-A.mean())*(B-B.mean()))", "explain": "Daily deviations multiplied, then averaged."}},

        {"id": "s77", "topic": None,
         "description": "Watch the cloud build \u2014 A swings wider than B, because sigmaA is bigger than sigmaB. The cloud stretches along A. That skew IS the differing sigma.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {"rho": 0.8, "stage": "raw", "sigA": 1.9, "sigB": 0.6, "grow": True}},
         "formula": [{"t": "\u03c3A", "c": "p"}, {"t": " > ", "c": "ink"}, {"t": "\u03c3B", "c": "prev"}, {"t": "  \u2192 cloud skews along A", "c": "ink"}]},

        {"id": "s78", "topic": None,
         "description": "To compare fairly, divide each axis by its own sigma. The wide A-direction squeezes, the narrow B stretches, until the cloud is balanced.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {"rho": 0.8, "stage": "level", "sigA": 1.9, "sigB": 0.6}},
         "formula": [{"t": "A \u00f7 \u03c3A", "c": "p"}, {"t": " , ", "c": "ink"}, {"t": "B \u00f7 \u03c3B", "c": "prev"}],
         "descriptive": [{"t": "\u03c3 levels the axes to one scale", "c": "ink"}],
         "formalNote": {"book": "Axler", "ref": "Ch 6: Inner products", "note": "Volatility is a norm; dividing by \u03c3 rescales the geometry. Correlation is the cosine of the angle between centered return vectors."}},

        {"id": "s79", "topic": None,
         "description": "The levelled cloud still leans along the diagonal. That lean is what covariance detected: the two tend to move together. The green line is the principal direction \u2014 once both axes share one scale, it always runs along the diagonal.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {"rho": 0.8, "stage": "tilt", "sigA": 1.9, "sigB": 0.6}},
         "descriptive": [{"t": "covariance = moving together \u2022 sigma = the scale", "c": "ink"}],
         "formalNote": {"book": "Axler", "ref": "Ch 3: Linear maps", "note": "The covariance matrix is a linear operator \u2014 it transforms space. Its tilt is the action of that operator."}},

        {"id": "s79b", "topic": None,
         "description": "So where does correlation live? Not in the angle \u2014 after levelling, the line always sits on the diagonal. Correlation, written \u03c1 (rho), is how TIGHTLY the dots hug that line: near \u00b11 a thin streak, near 0 a round blob.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {"rho": 0.8, "stage": "tilt", "sigA": 1.9, "sigB": 0.6}},
         "descriptive": [{"t": "\u03c1 (rho) = how tightly the cloud hugs its line", "c": "ink"}]},

        {"id": "s80", "topic": None,
         "description": "Now turn the axes so the new horizontal runs along that diagonal \u2014 every point rotates by the same angle. In these new coordinates the cloud is long and thin: the long side holds the movement the two share, the short side what\u2019s left. The thinner it is, the higher \u03c1 \u2014 measured exactly by covariance \u00f7 (\u03c3A \u00d7 \u03c3B).",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {"rho": 0.8, "stage": "rotate", "sigA": 1.9, "sigB": 0.6}},
         "formula": [{"t": "\u03c1", "c": "ink"}, {"t": "= cov \u00f7 (", "c": "ink"}, {"t": "\u03c3A", "c": "p"}, {"t": "\u00d7", "c": "ink"}, {"t": "\u03c3B", "c": "prev"}, {"t": ")", "c": "ink"}],
         "codeNote": {"python": "rho = cov / (A.std() * B.std())", "explain": "Divide covariance by both volatilities \u2192 -1..+1."}},

        {"id": "s81", "topic": None,
         "description": "That rotation onto the cloud\u2019s own natural axes is Principal Component Analysis. The long axis is where the portfolio varies most. You\u2019ve seen its heart; we\u2019ll build it fully later.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {"rho": 0.8, "stage": "rotate", "sigA": 1.9, "sigB": 0.6}},
         "descriptive": [{"t": "natural axes = principal components (PCA)", "c": "ink"}]},

        {"id": "s81b", "topic": None,
         "description": "That tightness is one number per pair: their correlation. Shrink the whole cloud down to that value and it becomes a single cell. Do it for every pair and the cells form a grid.",
         "data": "prices", "transform": "none",
         "render": {"mode": "heatmap", "state": {}, "hm": {"labels": ["A","B","C","D"], "matrix": [[1.0,0.8,-0.3,0.1],[0.8,1.0,-0.2,0.0],[-0.3,-0.2,1.0,0.6],[0.1,0.0,0.6,1.0]], "reveal": 2}},
         "descriptive": [{"t": "one pair \u2192 one number \u2192 one cell", "c": "ink"}]},

        {"id": "s82", "topic": None,
         "description": "+1 lockstep, \u22121 opposite, 0 unrelated \u2014 one clean number per pair. A portfolio has many pairs, so lay them in a grid. Start with A vs itself: 1.00 on the diagonal.",
         "data": "prices", "transform": "none",
         "render": {"mode": "heatmap", "state": {}, "hm": {"labels": ["A","B","C","D"], "matrix": [[1.0,0.8,-0.3,0.1],[0.8,1.0,-0.2,0.0],[-0.3,-0.2,1.0,0.6],[0.1,0.0,0.6,1.0]], "reveal": 1}},
         "descriptive": [{"t": "each cell = correlation of a pair", "c": "ink"}]},

        {"id": "s83", "topic": None,
         "description": "Fill each pair in turn \u2014 A\u2013B positive (green), A\u2013C negative (red). Row by row the grid compiles.",
         "data": "prices", "transform": "none",
         "render": {"mode": "heatmap", "state": {}, "hm": {"labels": ["A","B","C","D"], "matrix": [[1.0,0.8,-0.3,0.1],[0.8,1.0,-0.2,0.0],[-0.3,-0.2,1.0,0.6],[0.1,0.0,0.6,1.0]], "reveal": 7}}},

        {"id": "s84", "topic": None,
         "description": "The full heatmap: green = together, red = apart, pale = unrelated. Diagonal always 1, symmetric across it. Hold low/negative pairs and swings cancel \u2014 diversification, and this is how you spot it.",
         "data": "prices", "transform": "none",
         "render": {"mode": "heatmap", "state": {}, "hm": {"labels": ["A","B","C","D"], "matrix": [[1.0,0.8,-0.3,0.1],[0.8,1.0,-0.2,0.0],[-0.3,-0.2,1.0,0.6],[0.1,0.0,0.6,1.0]]}},
         "descriptive": [{"t": "low/negative pairs \u2192 diversification \u2192 less risk", "c": "ink"}]},

        {"id": "s85", "topic": "Recap: correlation",
         "description": "Pair returns by day \u2192 multiply deviations = covariance (do they move together?) \u2192 \u00f7 both sigmas (level the axes) = correlation (how tightly) \u2192 a heatmap of every pair. The map of how a portfolio hangs together.",
         "data": "prices", "transform": "none",
         "render": {"mode": "heatmap", "state": {}, "hm": {"labels": ["A","B","C","D"], "matrix": [[1.0,0.8,-0.3,0.1],[0.8,1.0,-0.2,0.0],[-0.3,-0.2,1.0,0.6],[0.1,0.0,0.6,1.0]]}}},

        # ===== PORTFOLIO RISK & THE EFFICIENT FRONTIER =====
        {"id": "s86", "topic": "Building a portfolio",
         "description": "The heatmap showed correlations. Its cousin, the covariance matrix, keeps the raw covariances \u2014 each asset\u2019s variance on the diagonal, each pair\u2019s covariance off it. This grid is the engine of portfolio risk.",
         "data": "prices", "transform": "none",
         "render": {"mode": "heatmap", "state": {}, "hm": {"labels": ["A","B","C"], "matrix": COV, "scale": 0.05, "digits": 3}},
         "descriptive": [{"t": "covariance matrix: variances on the diagonal, covariances off it", "c": "ink"}]},

        {"id": "s87", "topic": None,
         "description": "A portfolio is a set of weights \u2014 how much of each asset you hold. Its return is just the weighted average of the parts. Simple.",
         "data": "prices", "transform": "none",
         "render": {"mode": "heatmap", "state": {}, "hm": {"labels": ["A","B","C"], "matrix": COV, "scale": 0.05, "digits": 3}},
         "formula": [{"t": "portfolio return", "c": "ink"}, {"t": " = w\u2081\u00b5\u2081 + w\u2082\u00b5\u2082 + \u2026", "c": "ink"}],
         "formalNote": {"book": "Axler", "ref": "Ch 1\u20133: Vector spaces", "note": "These weights are a vector; all possible portfolios form a vector space. w lives in R\u207f."}},

        {"id": "s88", "topic": None,
         "description": "But risk is not the weighted average. Because assets co-move, you must combine every pair\u2019s covariance, scaled by both weights. That\u2019s the covariance matrix squeezed between the weights \u2014 and it\u2019s why diversification works.",
         "data": "prices", "transform": "none",
         "render": {"mode": "heatmap", "state": {}, "hm": {"labels": ["A","B","C"], "matrix": COV, "scale": 0.05, "digits": 3}},
         "formula": [{"t": "portfolio variance", "c": "ink"}, {"t": " = \u03a3 w\u1d62 w\u2c7c cov(i,j)", "c": "prev"}],
         "codeNote": {"python": "var = w @ cov_matrix @ w", "explain": "Weights times covariance matrix times weights."}},

        {"id": "s89", "topic": None,
         "description": "Negative and low covariances pull that sum DOWN \u2014 pairs that move apart cancel each other\u2019s swings. So a mix can be less risky than either asset alone. That\u2019s the mathematical heart of diversification.",
         "data": "prices", "transform": "none",
         "render": {"mode": "heatmap", "state": {}, "hm": {"labels": ["A","B","C"], "matrix": COV, "scale": 0.05, "digits": 3}},
         "descriptive": [{"t": "off-diagonal covariances lower total risk", "c": "ink"}]},

        {"id": "s90", "topic": None,
         "description": "Now try many possible mixes of these three assets. Each set of weights gives one portfolio with a risk and a return \u2014 plot it: risk across, return up. Hundreds of mixes fill a cloud.",
         "data": "frontier", "transform": "none",
         "render": fr(showCloud=True),
         "descriptive": [{"t": "each dot = one portfolio (a set of weights)", "c": "ink"}]},

        {"id": "s91", "topic": None,
         "description": "The cloud has an edge. Its upper-left boundary is the efficient frontier: for each level of risk, the highest return any mix can reach. The lower part of the edge (dashed) is not efficient \u2014 a mix directly above it earns more for the same risk.",
         "data": "frontier", "transform": "none",
         "render": fr(showCloud=True, showCurve=True),
         "descriptive": [{"t": "efficient frontier = best return for each level of risk", "c": "ink"}]},

        {"id": "s92", "topic": None,
         "description": "One special point: the leftmost tip \u2014 the minimum-variance mix. Because the assets don\u2019t move in lockstep, it sits LEFT of every single asset: the blend is calmer than anything in it.",
         "data": "frontier", "transform": "none",
         "render": fr(showCurve=True, showAssets=True, highlight="min"),
         "descriptive": [{"t": "min-variance portfolio: calmer than its parts", "c": "ink"}]},

        {"id": "s93", "topic": None,
         "description": "And the best risk-adjusted point \u2014 the highest return per unit of risk, the maximum Sharpe ratio (here with a 0% risk-free rate). This is what Markowitz\u2019s portfolio theory chases: not the biggest return, but the best return for the risk taken.",
         "data": "frontier", "transform": "none",
         "render": fr(showCurve=True, highlight="best"),
         "descriptive": [{"t": "best risk-adjusted mix (the Markowitz idea)", "c": "ink"}]},

        {"id": "s94", "topic": "Recap: portfolios",
         "description": "Returns \u2192 covariance matrix \u2192 squeeze between weights for portfolio risk \u2192 every mix forms a cloud \u2192 its efficient edge is the frontier. Choosing a point on it is choosing your risk-return trade-off.",
         "data": "frontier", "transform": "none",
         "render": fr(showCloud=True, showCurve=True, highlight="best")},
        # ===== PCA =====
        {"id": "s95", "topic": "PCA",
         "description": "Remember the rotation that found the cloud\u2019s natural axes? It had a name: Principal Component Analysis. Now we use it \u2014 and extend it past two assets.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {"rho": 0.8, "stage": "rotate", "sigA": 1.9, "sigB": 0.6}},
         "descriptive": [{"t": "the rotation had a name: PCA", "c": "ink"}]},

        {"id": "s96", "topic": None,
         "description": "A portfolio of many assets scatters in many dimensions \u2014 one axis per stock. But they move together, so most of that scatter isn\u2019t independent. PCA asks: what few underlying directions explain most of the movement?",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {**PCA_CLOUD, "stage": "tilt", "scale": "raw"}},
         "descriptive": [{"t": "find the hidden directions the whole portfolio moves along", "c": "ink"}]},

        {"id": "s97", "topic": None,
         "description": "The first principal component is the cloud\u2019s long axis \u2014 the single direction capturing the most variance. The second is perpendicular to it, capturing what\u2019s left.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaCloud", "state": {}, "p3": {**PCA_CLOUD, "stage": "tilt", "scale": "raw", "pc2": True}},
         "descriptive": [{"t": "PC1 = most variance \u2022 PC2 = the leftover, perpendicular", "c": "ink"}],
         "formalNote": {"book": "Axler", "ref": "Ch 5: Eigenvalues & eigenvectors", "note": "PC1 and PC2 are eigenvectors of the covariance matrix: directions it only stretches, never rotates. A\u00b7v = \u03bbv."}},

        {"id": "s98", "topic": None,
         "description": "Here is the payoff. After rotating onto those axes, the variance splits cleanly \u2014 most of it lies along PC1, a little along PC2. Two correlated stocks are really \u2018mostly one number\u2019.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaBars", "state": {}, "pcb": {"values": PCA_SHARES, "labels": ["PC1", "PC2"]}},
         "descriptive": [{"t": "one direction explains most of the movement", "c": "ink"}]},

        {"id": "s99", "topic": None,
         "description": "Scale it up. A 500-stock market might be driven by a handful of directions \u2014 PC1 is often \u2018the whole market moving together\u2019, the next few are sectors. PCA compresses hundreds of assets into a few real drivers.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaBars", "state": {}, "pcb": {**SPECTRUM}},
         "descriptive": [{"t": "500 stocks \u2192 a few underlying factors", "c": "ink"}]},

        {"id": "s100", "topic": None,
         "description": "The maths bridge: those principal directions are the eigenvectors of the covariance matrix you already built, and each one\u2019s eigenvalue is the variance along it. The rotation you watched IS that decomposition.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaBars", "state": {}, "pcb": {**SPECTRUM}},
         "formula": [{"t": "principal components", "c": "ink"}, {"t": " = eigenvectors of the covariance matrix", "c": "ink"}],
         "codeNote": {"python": "vals, vecs = np.linalg.eigh(cov_matrix)", "explain": "eigh is built for symmetric matrices: real eigenvalues (ascending) and orthonormal eigenvectors. Each eigenvalue is the variance along its direction."},
         "formalNote": {"book": "Axler", "ref": "Ch 7: Spectral Theorem", "note": "Because the covariance matrix is symmetric, the Spectral Theorem guarantees real eigenvalues and orthogonal eigenvectors \u2014 exactly why PCA\u2019s axes are perpendicular. This theorem IS why PCA works."}},

        {"id": "s101", "topic": None,
         "description": "One honest caveat: PC1 is usually \u2018the market\u2019, but PC2, PC3 don\u2019t always map to clean real-world stories. They are statistical directions of variance \u2014 powerful, but not always interpretable.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaBars", "state": {}, "pcb": {**SPECTRUM}},
         "descriptive": [{"t": "statistical directions, not always tidy stories", "c": "ink"}]},

        {"id": "s102", "topic": "Recap: PCA",
         "description": "Covariance matrix \u2192 its natural axes (PCA) \u2192 most of a portfolio\u2019s variance lives in a few directions. Correlation compared two assets; PCA finds the hidden drivers across many.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaBars", "state": {}, "pcb": {**SPECTRUM}}},
        # ===== LINEAR ALGEBRA BRIDGE (Axler) =====
        {"id": "s103", "topic": "Linear algebra bridge",
         "description": "Everything you just saw has a home in pure linear algebra. Let\u2019s connect the journey to the formal maths \u2014 the language of Axler\u2019s Linear Algebra Done Right.",
         "data": "prices", "transform": "none",
         "render": {"mode": "linTransform", "state": {}, "lt": {"stage": "vectors"}},
         "descriptive": [{"t": "the applied shadow of pure structure", "c": "ink"}]},

        {"id": "s104", "topic": None,
         "description": "A matrix is not a grid of numbers \u2014 it is a linear map: a function that transforms space. Watch it act on a fan of vectors. Most get rotated AND stretched, pushed off their original direction.",
         "data": "prices", "transform": "none",
         "render": {"mode": "linTransform", "state": {}, "lt": {"stage": "vectors"}},
         "formalNote": {"book": "Axler", "ref": "Ch 3: Linear maps", "note": "A linear map T sends vectors to vectors, preserving addition and scaling. The matrix is just its coordinates."}},

        {"id": "s105", "topic": None,
         "description": "But some special vectors resist rotation. Apply the matrix and they stay on their own line \u2014 only stretched or shrunk, never turned. These are eigenvectors. The stretch factor is the eigenvalue.",
         "data": "prices", "transform": "none",
         "render": {"mode": "linTransform", "state": {}, "lt": {"stage": "eigen"}},
         "formula": [{"t": "A\u00b7v", "c": "p"}, {"t": " = ", "c": "ink"}, {"t": "\u03bb\u00b7v", "c": "prev"}],
         "formalNote": {"book": "Axler", "ref": "Ch 5: Eigenvalues", "note": "v is an eigenvector, \u03bb its eigenvalue: the matrix acts on v as pure scaling. Av = \u03bbv."}},

        {"id": "s106", "topic": None,
         "description": "Your covariance matrix is exactly such an operator, and it is symmetric. That symmetry is special: it guarantees real eigenvalues and a full set of perpendicular (orthonormal) eigenvectors. That guarantee is the Spectral Theorem.",
         "data": "prices", "transform": "none",
         "render": {"mode": "linTransform", "state": {}, "lt": {"stage": "eigen"}},
         "formalNote": {"book": "Axler", "ref": "Ch 7: Spectral Theorem", "note": "Symmetric (self-adjoint) operators have an orthonormal basis of eigenvectors with real eigenvalues. This is WHY PCA\u2019s axes are always perpendicular."}},

        {"id": "s107", "topic": None,
         "description": "So PCA was the Spectral Theorem all along: rotating onto the covariance matrix\u2019s orthogonal eigenvectors, ranked by eigenvalue (variance). Correlation was the cosine of an angle between return vectors (an inner product). Volatility was a length (a norm, scaled by 1/\u221an). The intuition and the proofs are the same object.",
         "data": "prices", "transform": "none",
         "render": {"mode": "pcaBars", "state": {}, "pcb": {**SPECTRUM}},
         "formalNote": {"book": "Axler", "ref": "Ch 6 & 7", "note": "Corr = cosine of angle between centered return vectors (inner product). Vol = norm. PCA = spectral decomposition. Verify each in your own Python."},
         "descriptive": [{"t": "intuition and proof, the same structure", "c": "ink"}]},
    ]

MODES = {"series", "twoPrice", "pctDerive", "additivity", "logCount", "compound", "slope",
         "histogram", "sigmaCalc", "scatter", "heatmap", "pcaCloud", "frontier", "pcaBars",
         "linTransform"}
TRANSFORMS = {"none", "difference", "logReturn", "logPrice", "zscore"}


def validate(scene_list, raw):
    """Fail loudly on authoring mistakes instead of shipping a broken timeline."""
    ids = [s["id"] for s in scene_list]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    assert not dupes, f"duplicate scene ids: {dupes}"
    assert scene_list[0].get("topic"), "the first scene must start a topic"
    for s in scene_list:
        mode = s.get("render", {}).get("mode", "series")
        assert mode in MODES, f"{s['id']}: unknown mode {mode!r}"
        assert s.get("data", "prices") in raw, f"{s['id']}: unknown dataset {s.get('data')!r}"
        assert s.get("transform", "none") in TRANSFORMS, f"{s['id']}: unknown transform"
        assert s.get("description"), f"{s['id']}: missing narration"
        if mode == "frontier":
            assert s.get("data") == "frontier", f"{s['id']}: frontier scenes use the frontier dataset"


def main():
    raw, scene_list = build_raw(), scenes()
    validate(scene_list, raw)
    out = ROOT / "src" / "data"
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw.json").write_text(json.dumps(raw) + "\n")
    (out / "scenes.json").write_text(json.dumps({"scenes": scene_list}, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote src/data/raw.json and src/data/scenes.json ({len(scene_list)} scenes)")


if __name__ == "__main__":
    main()