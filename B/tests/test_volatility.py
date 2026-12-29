"""Unit tests for the volatility index (innovation #8)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import volatility as vol


def test_addition_cv_is_dimensionless():
    cap = pd.DataFrame({
        "iso3": ["DEU"] * 8, "entity": ["Germany"] * 8, "year": 2017 + np.arange(8),
        "technology": ["solar_pv"] * 8,
        "capacity_mw": [100, 110, 120, 130, 140, 150, 160, 170],
        "region": ["Europe & Central Asia"] * 8,
    })
    out = vol.capacity_addition_cv(cap, start_year=2018, end_year=2024)
    row = out.iloc[0]
    # perfectly constant additions => CV = 0
    assert row["addition_cv"] == pytest.approx(0.0)


def test_addition_cv_detects_whiplash():
    cap = pd.DataFrame({
        "iso3": ["DEU"] * 8, "entity": ["Germany"] * 8, "year": 2017 + np.arange(8),
        "technology": ["solar_pv"] * 8,
        "capacity_mw": [100, 200, 110, 300, 120, 400, 130, 500],
        "region": ["Europe & Central Asia"] * 8,
    })
    out = vol.capacity_addition_cv(cap, start_year=2018, end_year=2024)
    assert out.iloc[0]["addition_cv"] > 1.0


def test_generation_growth_cv_runs():
    gen = pd.DataFrame({
        "iso3": ["DEU"] * 6, "entity": ["Germany"] * 6, "year": 2019 + np.arange(6),
        "technology": ["solar_pv"] * 6,
        "generation_gwh": [50, 60, 70, 80, 90, 100],
        "region": ["Europe & Central Asia"] * 6,
    })
    out = vol.generation_growth_cv(gen)
    assert len(out) == 1
    assert np.isfinite(out.iloc[0]["growth_cv"])


def test_regional_volatility_aggregates():
    vol_country = pd.DataFrame({
        "region": ["A", "A", "B"], "addition_cv": [1.0, 3.0, 2.0],
    })
    out = vol.regional_volatility(vol_country)
    assert out.loc[out.region == "A", "median_cv"].iloc[0] == 2.0
    assert out.loc[out.region == "B", "n_countries"].iloc[0] == 1
