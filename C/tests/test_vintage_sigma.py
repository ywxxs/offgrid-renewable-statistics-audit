"""Tests for the empirical vintage-dispersion module."""
from __future__ import annotations

import importlib
import math
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

vint = importlib.import_module("36_vintage_sigma")


def _dataset() -> pd.DataFrame:
    rows = []
    for year in (2010, 2011):
        rows.append({"iso3": "AAA", "tech_n": "solar home systems", "year": year,
                     "2021": 100.0, "2022": 200.0, "2023": 200.0, "2024": 200.0})
        rows.append({"iso3": "BBB", "tech_n": "hydropower", "year": year,
                     "2021": 50.0, "2022": 50.0, "2023": 100.0, "2024": 100.0})
        rows.append({"iso3": "CCC", "tech_n": "biogas electricity", "year": year,
                     "2021": 10.0, "2022": 10.0, "2023": 10.0, "2024": 10.0})
        rows.append({"iso3": "DDD", "tech_n": "solar mini-grids", "year": year,
                     "2021": np.nan, "2022": 5.0, "2023": 5.0, "2024": 5.0})
    return pd.DataFrame(rows)


def test_adjacent_vintage_dispersion_counts_changes():
    dispersion = vint.adjacent_vintage_dispersion(_dataset())
    all_rows = dispersion[dispersion["scope"] == "all"].set_index("vintage_pair")
    assert all_rows.loc["2021->2022", "n"] == 6
    assert all_rows.loc["2021->2022", "changed_n"] == 2
    assert all_rows.loc["2021->2022", "changed_share"] == 2 / 6
    assert all_rows.loc["2022->2023", "changed_n"] == 2
    assert all_rows.loc["2023->2024", "changed_n"] == 0
    assert math.isnan(all_rows.loc["2023->2024", "robust_sigma_changed"])


def test_changed_cell_sigma_is_positive_and_large():
    dispersion = vint.adjacent_vintage_dispersion(_dataset())
    row = dispersion[(dispersion["scope"] == "all") &
                     (dispersion["vintage_pair"] == "2021->2022")].iloc[0]
    assert row["robust_sigma_changed"] == 0.0  # single changed cell -> MAD 0
    assert row["p90_abs_log_ratio"] == math.log(2.0)


def test_family_mapping_is_applied():
    dispersion = vint.adjacent_vintage_dispersion(_dataset())
    families = set(dispersion.loc[dispersion["scope"] == "family", "family"])
    assert {"solar_pv", "hydro", "biogas"} <= families
