"""End-to-end run on a synthetic cointegrated pair, offline."""

import json

import numpy as np
import pandas as pd

from src.analysis import END, START, run


def test_run_writes_outputs_and_the_results_block(coint_pair, tmp_path):
    y, x = coint_pair
    prices = np.exp(pd.concat([y, x], axis=1))
    readme = tmp_path / "README.md"
    readme.write_text(f"# Pairs\n\n{START}\nplaceholder\n{END}\n\nend\n")
    r = run(prices, tmp_path / "outputs", readme)
    for f in ("prices.png", "spread.png", "stability.png", "backtest.png", "summary.json"):
        assert (tmp_path / "outputs" / f).exists(), f
    text = readme.read_text()
    assert "placeholder" not in text and text.endswith("\n\nend\n")
    assert "| Engle–Granger, training period |" in text and "cointegrated" in text
    assert json.loads((tmp_path / "outputs" / "summary.json").read_text())["n_days"] == len(prices)
    assert r["eg_train"]["pvalue"] < 0.05 and r["backtest_out"]["n_trades"] > 0
