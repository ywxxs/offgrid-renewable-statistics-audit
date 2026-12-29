#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
tests/test_validate.py — five-layer validation engine unit tests (v1 §8.5 / §9.2 acceptance: every layer has unit tests)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common as C
import importlib.util

spec = importlib.util.spec_from_file_location("validate_mod", ROOT / "src" / "03_validate.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


@pytest.fixture
def base_df():
    return pd.DataFrame({
        "iso3": ["KEN", "KEN", "NGA", "NGA", "USA", "USA"],
        "irena_name": ["Kenya"] * 2 + ["Nigeria"] * 2 + ["United States"] * 2,
        "year": [2010, 2011, 2010, 2011, 2010, 2011],
        "technology": ["Solar photovoltaic"] * 3 + ["Renewable hydropower"] * 3,
        "producer_type": ["Off-grid electricity", "Off-grid electricity",
                          "On-grid electricity", "On-grid electricity",
                          "On-grid electricity", "On-grid electricity"],
        "re_flag": [C.RE_GROUP] * 6,
        "sub_tech": ["Solar photovoltaic", "Solar photovoltaic",
                     "Renewable hydropower", "Renewable hydropower",
                     "Solar photovoltaic", "Solar photovoltaic"],
        "capacity_mw": [10.0, 12.0, 500.0, 510.0, 1000.0, 1050.0],
        "generation_gwh": [np.nan, np.nan, 4380.0, 4468.0, 2000.0, 2200.0],
        "sdg7b1_w_per_capita": [np.nan] * 6,
    })


# ---------------------------------------------------------------- L1
def test_layer1_negative_capacity(base_df):
    d = base_df.copy()
    d.loc[0, "capacity_mw"] = -5.0
    _, flags = V.layer1_type(d)
    assert (flags["code"] == "negative_capacity").any()


def test_layer1_implausible_magnitude(base_df):
    d = base_df.copy()
    d.loc[1, "capacity_mw"] = 9e6  # 9 million MW > threshold
    _, flags = V.layer1_type(d)
    assert (flags["code"] == "implausible_magnitude").any()


def test_layer1_clean_passes(base_df):
    _, flags = V.layer1_type(base_df)
    assert len(flags) == 0


# ---------------------------------------------------------------- L4
def test_layer4_cf_impossible(base_df):
    d = base_df.copy()
    # 4380 GWh / (500 MW × 8760h) = 1.0 > 0.95
    _, flags = V.layer4_physical(d)
    assert (flags["code"] == "physical_impossible").any()


def test_layer4_cf_ok(base_df):
    d = base_df.copy()
    # all rows' CF set to a reasonable range (0.15–0.30); no physical_impossible expected
    d["generation_gwh"] = [np.nan, np.nan, 1000.0, 1100.0, 2200.0, 2400.0]
    _, flags = V.layer4_physical(d)
    assert not (flags["code"] == "physical_impossible").any()


def test_layer4_generation_without_capacity(base_df):
    d = base_df.copy()
    d.loc[3, "capacity_mw"] = 0.0
    _, flags = V.layer4_physical(d)
    assert (flags["code"] == "generation_without_capacity").any()


def test_layer4_zero_generation(base_df):
    d = base_df.copy()
    d.loc[2, "generation_gwh"] = 0.0
    _, flags = V.layer4_physical(d)
    assert (flags["code"] == "zero_or_negative_generation").any()


# ---------------------------------------------------------------- L5
def test_layer5_cliff_detected():
    n = 12
    d = pd.DataFrame({
        "iso3": ["KEN"] * n,
        "irena_name": ["Kenya"] * n,
        "year": list(range(2009, 2009 + n)),
        "technology": ["Solar photovoltaic"] * n,
        "producer_type": ["Off-grid electricity"] * n,
        "re_flag": [C.RE_GROUP] * n,
        "sub_tech": ["Solar photovoltaic"] * n,
        "capacity_mw": [10.0] * 5 + [25.0] + [10.0] * 6,  # 2014 surges 150% then falls back
        "generation_gwh": [np.nan] * n,
        "sdg7b1_w_per_capita": [np.nan] * n,
    })
    _, flags = V.layer5_logic(d)
    assert (flags["code"] == "revision_or_pulse").any()
    assert flags.loc[flags["code"] == "revision_or_pulse", "year"].iloc[0] == 2014


# ---------------------------------------------------------------- Benford
def test_benford_uniform_rejected():
    # uniformly distributed leading digits (synthetic data) should deviate from Benford significantly
    n, k = 198, 198
    d = pd.DataFrame({
        "iso3": ["XXX"] * k,
        "producer_type": ["Off-grid electricity"] * k,
        "re_flag": [C.RE_GROUP] * k,
        "technology": ["Solar photovoltaic"] * k,
        "sub_tech": ["Solar photovoltaic"] * k,
        "capacity_mw": [float(dd) * 100 for dd in np.repeat(np.arange(1, 10), 22)],
        "generation_gwh": [np.nan] * k,
    })
    res = V.benford_foresic(d)
    assert len(res) == 1
    assert res.iloc[0]["verdict"] == "deviates"


def test_benford_low_n_skipped():
    d = pd.DataFrame({
        "iso3": ["XXX"] * 10,
        "producer_type": ["Off-grid electricity"] * 10,
        "re_flag": [C.RE_GROUP] * 10,
        "technology": ["Solar photovoltaic"] * 10,
        "sub_tech": ["Solar photovoltaic"] * 10,
        "capacity_mw": [100.0, 200.0, 300.0, 1.0, 5000.0, 2.0, 700.0, 80.0, 9000.0, 40.0],
        "generation_gwh": [np.nan] * 10,
    })
    assert len(V.benford_foresic(d)) == 0


# ---------------------------------------------------------------- physical constants
def test_hours_constant():
    assert C.HOURS_PER_YEAR == 8760
    assert C.CF_UPPER_BOUND == 0.95


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
