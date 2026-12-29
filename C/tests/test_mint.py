"""Unit tests for MinT reconciliation (src/26_mint_reconciliation.py)."""

import importlib
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

mint = importlib.import_module("26_mint_reconciliation")


def test_damped_trend_bounded_and_monotone():
    hist = pd.Series(np.linspace(100, 200, 20), index=range(2000, 2020))
    f = mint.damped_trend_forecast(hist, [2021, 2025, 2030])
    assert f.iloc[0] >= 200 * 0.95  # continues the trend
    # damping: later horizons grow less than early ones
    d1 = f.iloc[1] - f.iloc[0]
    d2 = f.iloc[2] - f.iloc[1]
    assert d2 < d1


def test_mint_projection_satisfies_aggregation():
    # tiny synthetic hierarchy: 2 countries, 1 region, 1 world
    nodes = {
        ("country", "A"): {2024: 10.0, 2025: 12.0, "region": "R"},
        ("country", "B"): {2024: 20.0, 2025: 30.0, "region": "R"},
        ("region", "R"): {2024: 33.0, 2025: 44.0},   # incoherent on purpose
        ("world", "World"): {2024: 40.0, 2025: 50.0},
    }
    variances = {k: 1.0 for k in nodes}
    rec, _, keys = mint.mint_reconcile(nodes, variances, horizons=[2024, 2025])
    for y in (2024, 2025):
        csum = sum(rec[k][y] for k in rec if k[0] == "country")
        rsum = rec[("region", "R")][y]
        w = rec[("world", "World")][y]
        assert csum == pytest.approx(rsum, abs=1e-6)
        assert rsum == pytest.approx(w, abs=1e-6)


def test_summary_coherence_and_backtest():
    s = mint.json.load(open(mint.TAB / "mint_summary.json", encoding="utf-8"))
    # coherence: all post-reconciliation gaps are ~0
    for y, gap in s["coherence_after"].items():
        assert abs(gap) < 0.01, y
    # absolute incoherence grows with horizon before reconciliation
    assert abs(s["incoherence_before"]["2030"]["gap_pct"]) > \
        abs(s["incoherence_before"]["2024"]["gap_pct"])
    # backtest scores must be finite and reported; no universal accuracy-gain claim
    bt = s["backtest_validation_2019_2023"]
    assert set(bt) == {"world_direct_base", "countries_sum_base", "mint_reconciled"}
    assert all(np.isfinite(v["rmse_mw"]) for v in bt.values())
