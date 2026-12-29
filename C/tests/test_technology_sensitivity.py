"""Tests for the leave-one-technology-out sensitivity module."""

from __future__ import annotations

import importlib
import math
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

sens = importlib.import_module("35_technology_sensitivity")


def _panel() -> pd.DataFrame:
    rows = []
    for year in range(2000, 2024):
        rows.append({"iso3": "AAA", "country": "Alpha", "region": "Asia",
                     "year": year, "technology_leaf": "Hydropower",
                     "family": "hydro",
                     "capacity_mw": 100.0 + (year - 2000)})
        rows.append({"iso3": "AAA", "country": "Alpha", "region": "Asia",
                     "year": year, "technology_leaf": "Other solid biofuels",
                     "family": "biofuels",
                     "capacity_mw": 50.0 + 2 * (year - 2000)})
        rows.append({"iso3": "BBB", "country": "Beta", "region": "Africa",
                     "year": year, "technology_leaf": "Hydropower",
                     "family": "hydro",
                     "capacity_mw": 10.0 + (year - 2000)})
    return pd.DataFrame(rows)


def _master() -> pd.DataFrame:
    rows = []
    for year in (2022, 2023):
        rows.append({"iso3": "AAA", "year": year, "population": 1_200_000})
        rows.append({"iso3": "BBB", "year": year, "population": 200_000})
    return pd.DataFrame(rows)


def test_country_loo_table_splits_biofuels():
    table = sens.country_loo_table(_panel()).set_index("iso3")
    assert table.loc["AAA", "with_biofuels_mw"] == 100 + 23 + 50 + 46
    assert table.loc["AAA", "biofuels_mw"] == 50 + 46
    assert table.loc["AAA", "biofuels_share"] == 96 / 219
    assert table.loc["BBB", "biofuels_mw"] == 0
    assert table.loc["BBB", "biofuels_share"] == 0.0


def test_ranking_loo_respects_population_floors():
    ranking = sens.ranking_loo_table(_panel(), _master())
    assert set(ranking["population_floor"]) == {0, 500_000, 1_000_000}
    zero = ranking[ranking["population_floor"] == 0]
    assert set(zero["scope"]) == {"with_biofuels", "without_biofuels"}
    # AAA has 219 MW/1.2m people, BBB 33 MW/200k people = 165 W/person.
    top_with = zero[(zero["scope"] == "with_biofuels") & (zero["rank"] == 1)].iloc[0]
    assert top_with["iso3"] == "AAA"
    without = zero[(zero["scope"] == "without_biofuels") &
                   (zero["rank"] == 1)].iloc[0]
    assert without["iso3"] == "BBB"
    assert without["w_per_capita"] == 33 * 1e6 / 200_000
    aaa_without = zero[(zero["scope"] == "without_biofuels") &
                       (zero["iso3"] == "AAA")].iloc[0]
    assert aaa_without["w_per_capita"] == 123 * 1e6 / 1_200_000


def test_biofuels_concentration_uses_top5():
    concentration = sens.biofuels_concentration(_panel())
    assert concentration["biofuels_2023_mw"] == 96
    assert concentration["n_countries_with_biofuels"] == 1
    assert concentration["top5_share"] == 1.0


def test_active_capacity_and_forecast_loo_are_finite():
    active = sens.active_capacity_loo(_panel())
    assert set(active["scope"]) == {"with_biofuels", "without_biofuels"}
    assert (active["functioning_lower_mw"] >= 0).all()
    assert (active["functioning_upper_mw"]
            >= active["functioning_lower_mw"]).all()

    forecast = sens.forecast_loo(_panel())
    assert set(forecast["scope"]) == {"with_biofuels", "without_biofuels"}
    assert (forecast["forecast_2030_mw"] > 0).all()
    with_row = forecast[forecast["scope"] == "with_biofuels"].iloc[0]
    without_row = forecast[forecast["scope"] == "without_biofuels"].iloc[0]
    assert without_row["forecast_2030_mw"] < with_row["forecast_2030_mw"]
