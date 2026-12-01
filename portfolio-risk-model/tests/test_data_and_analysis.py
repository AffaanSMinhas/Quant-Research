"""The data pipeline and the end-to-end analysis, run offline on synthetic prices."""

import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import END, START, run
from src.data import clean_prices, load_prices, returns_from_prices, to_log_returns, to_simple_returns


def test_log_and_simple_returns(prices):
    simple, logr = to_simple_returns(prices), to_log_returns(prices)
    assert np.allclose(np.log1p(simple), logr)
    assert np.allclose(logr.sum(), np.log(prices.iloc[-1] / prices.iloc[0]))   # logs add over time


def test_clean_prices_drops_incomplete_rows(prices):
    gappy = prices.copy()
    gappy.iloc[5, 1] = np.nan
    assert len(clean_prices(gappy)) == len(prices) - 1


def test_returns_kind_is_checked(prices):
    with pytest.raises(ValueError):
        returns_from_prices(prices, kind="excess")


def test_cached_prices_are_used_without_downloading(prices, tmp_path):
    cache = tmp_path / "prices.csv"
    prices.to_csv(cache)
    loaded = load_prices(list(prices.columns), "2020-01-01", "2026-01-01", cache=cache)
    assert np.allclose(loaded.values, prices.values)


def test_run_writes_outputs_and_rewrites_only_the_results_block(prices, tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\nintro\n\n{START}\nold\n{END}\n\nfooter\n")
    summary = run(prices, tmp_path / "outputs", readme)
    for f in ("heatmap.png", "frontier.png", "pca_scree.png", "validation.csv", "walk_forward.csv", "summary.json"):
        assert (tmp_path / "outputs" / f).exists(), f
    text = readme.read_text()
    assert text.startswith("# Title\n\nintro\n\n") and text.endswith("\n\nfooter\n")
    assert "\nold\n" not in text and "| min_variance |" in text
    assert json.loads((tmp_path / "outputs" / "summary.json").read_text())["n_days"] == summary["n_days"]
    assert summary["min_var"]["vol"] <= summary["lowest_vol"] + 1e-12
