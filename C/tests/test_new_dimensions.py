# -*- coding: utf-8 -*-
"""Tests for modules 37 (active pathway) and 38 (VIIRS subnational)."""

import importlib
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

ap = importlib.import_module("37_active_pathway")
vs = importlib.import_module("38_viirs_subnational")


def _hist():
    idx = list(range(2000, 2024))
    leaf_a = pd.Series(np.linspace(1.0, 5.0, len(idx)), index=idx)
    leaf_b = pd.Series(np.linspace(2.0, 5.0, len(idx)), index=idx)
    return pd.DataFrame({"Solar lights (<11 W)": leaf_a,
                         "Hydropower": leaf_b})


def test_extend_with_forecast_allocates_by_share():
    hist = _hist()
    fc = pd.Series({2024: 12.0, 2025: 14.0})
    out = ap._extend_with_forecast(hist, fc)
    base_total = hist.loc[2023].sum()
    assert out.loc[2024].sum() == pytest.approx(12.0)
    assert out.loc[2025].sum() == pytest.approx(14.0)
    share_a = hist.loc[2023, "Solar lights (<11 W)"] / base_total
    assert out.loc[2024, "Solar lights (<11 W)"] == pytest.approx(
        hist.loc[2023, "Solar lights (<11 W)"] + share_a * (12.0 - base_total))


def test_extend_with_forecast_clips_negative_to_zero():
    hist = _hist()
    fc = pd.Series({2024: 1.0})  # far below 2023 level
    out = ap._extend_with_forecast(hist, fc)
    assert (out.loc[2024] >= 0).all()


def test_functioning_path_monotone_in_gross_and_below_gross():
    hist = _hist()
    fc = pd.Series({y: 15.0 + (y - 2024) * 2.5 for y in range(2024, 2031)})
    extended = ap._extend_with_forecast(hist, fc)
    regular = ap._functioning_path(extended, "regular")
    early = ap._functioning_path(extended, "early")
    gross = extended.sum(axis=1).reindex(regular.index).ffill()
    assert (regular.values <= gross.values + 1e-9).all()
    assert (early.values <= regular.values + 1e-9).all()
    assert regular.loc[2030] >= regular.loc[2023]


def test_scenario_parameters_are_declared_for_every_leaf():
    for leaf in ap.LEAF_PARAMS:
        family = ap.LEAF_PARAMS[leaf]
        assert family in ap.FAMILY_SCENARIOS
        regular, early = ap.FAMILY_SCENARIOS[family]
        assert regular[0] > early[0]  # regular lifetime longer than early-loss
        assert regular[1] > 0 and early[1] > 0


def test_gini_known_values():
    assert vs.gini(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(0.0, abs=1e-9)
    assert vs.gini(np.array([0.0, 0.0, 0.0, 10.0])) == pytest.approx(0.75, abs=1e-6)
    assert np.isnan(vs.gini(np.array([0.0, 0.0])))


def test_admin1_loader_maps_iso3():
    if not vs.ADMIN1_RAW.exists():
        pytest.skip("admin-1 boundaries not downloaded")
    units = vs.load_admin1()
    assert {"iso3", "admin1_name", "geometry"} <= set(units.columns)
    assert units["iso3"].str.fullmatch(r"[A-Z]{3}").all()
