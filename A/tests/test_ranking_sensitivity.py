"""Tests for the ranking population-threshold sensitivity table."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_ranking_population_sensitivity_table():
    path = ROOT / "tables" / "sdg7_ranking_population_sensitivity.csv"
    assert path.exists()
    table = pd.read_csv(path)
    assert set(table["population_floor"]) == {0, 500_000, 1_000_000}
    for floor, group in table.groupby("population_floor"):
        assert list(group["rank"]) == list(range(1, len(group) + 1))
        assert group["offgrid_renewable_capacity_w_per_capita"].is_monotonic_decreasing
        if floor > 0:
            assert (group["population"] > floor).all()
    zero_top10 = set(table[table["population_floor"] == 0]["iso3"])
    million_top10 = set(table[table["population_floor"] == 1_000_000]["iso3"])
    assert zero_top10 != million_top10
    assert not (million_top10 - zero_top10) == set()
