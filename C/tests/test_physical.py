"""Unit tests for the physical / indicator layers."""

import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from common import ROOT  # noqa: E402


def test_pv_capacity_factor_bounds():
    from importlib import import_module
    phys = import_module("09_physical")
    cf = phys.pv_capacity_factor(pd.Series([1000.0, 1800.0, 2400.0]))
    assert (cf > 0).all() and (cf < 0.30).all()
    # monotonically increasing in GHI
    assert cf.iloc[0] < cf.iloc[1] < cf.iloc[2]


def test_physical_flags_table_schema():
    flags = pd.read_csv(ROOT / "tables" / "physical_impossible_flags.csv")
    if len(flags):
        assert {"iso3", "check", "value", "bound"} <= set(flags.columns)


def test_dqi_range():
    dqi = pd.read_csv(ROOT / "tables" / "dqi_scores.csv")
    assert dqi["dqi"].between(0, 100).all()
    # discriminating power: not all countries equal
    assert dqi["dqi"].std() > 5


def test_energy_index_positive_and_not_reliable_capacity():
    eff = pd.read_csv(ROOT / "tables" / "irradiance_adjusted_energy_index.csv")
    assert (eff["irradiance_adjusted_energy_index_mw"] >= 0).all()
    assert eff["cf_theoretical"].between(0.02, 0.30).all()
    assert eff["metric_status"].eq("energy_yield_index_not_reliable_capacity").all()
