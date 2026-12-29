"""Unit tests for the five validation layers and forensic statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import validate as val


def test_layer1_flags_negative_and_missing():
    df = pd.DataFrame({
        "iso3": ["DEU", "USA", "FRA"], "year": [2020] * 3,
        "technology": ["solar_pv"] * 3,
        "capacity_mw": [-5.0, 10.0, np.nan],
    })
    out = val.layer1_type_range(df, "capacity_mw")
    assert out.loc[0, "flag_type"] == "negative_value"
    assert out.loc[2, "flag_type"] == "missing_value"
    assert out.loc[1, "flag_type"] == ""


def test_layer4_flags_impossible_capacity_factor(sample_capacity,
                                                  sample_generation):
    out = val.layer4_physical(sample_capacity, sample_generation)
    # DEU 2024: 1400 GWh from 150 MW => CF ~1.07 > 0.95 -> impossible
    deu = out[(out.iso3 == "DEU") & (out.year == 2024)].iloc[0]
    assert deu["flag"] == "cf_physically_impossible"
    # USA 2024: 300 GWh from 120 MW => CF ~0.29 (envelope 0.05-0.60) -> pass
    usa = out[(out.iso3 == "USA") & (out.year == 2024)].iloc[0]
    assert usa["flag"] == ""


def test_layer4_cf_formula_is_exact(sample_capacity, sample_generation):
    out = val.layer4_physical(sample_capacity, sample_generation)
    row = out[(out.iso3 == "USA") & (out.year == 2023)].iloc[0]
    expected = 260.0 * 1e3 / (120.0 * 8760.0)
    assert row["capacity_factor"] == pytest.approx(expected, rel=1e-9)


def test_layer5_flags_decline_and_pulse(sample_capacity):
    out = val.layer5_timeseries(sample_capacity)
    # USA 2022: 110 after 120 -> decline
    usa = out[(out.iso3 == "USA") & (out.year == 2022)].iloc[0]
    assert usa["flag"] == "yoy_decline"
    # DEU 2023: +65 MW vs rolling baseline of additions 10,15 -> pulse
    deu = out[(out.iso3 == "DEU") & (out.year == 2023)].iloc[0]
    assert deu["flag"] == "implausible_jump"


def test_benford_detects_uniform_and_benford_like():
    rng = np.random.default_rng(42)
    # pure Benford-like data: numbers spanning orders of magnitude
    benford_like = 10 ** rng.uniform(0, 5, size=5000)
    res = val.benford_first_digit_test(benford_like)
    assert res["verdict"] == "benford_conformant" and res["p"] > 0.05

    # fabricate uniform first digits (a classic fingerprint of made-up data):
    # d * 10^k keeps the leading digit exactly d, by construction
    digits = rng.integers(1, 10, size=5000)
    exponents = rng.integers(0, 5, size=5000)
    uniform = digits.astype(float) * 10.0 ** exponents
    res2 = val.benford_first_digit_test(uniform)
    assert res2["verdict"] == "benford_departure" and res2["p"] < 0.05


def test_benford_small_sample_is_rejected():
    res = val.benford_first_digit_test(np.array([1.0, 2.0, 3.0]))
    assert res["verdict"] == "insufficient_sample"


def test_vintage_completeness_drops_are_labelled():
    gen = pd.DataFrame({
        "iso3": ([f"C{i:03d}" for i in range(100)]
                 + [f"C{i:03d}" for i in range(100)]
                 + [f"C{i:03d}" for i in range(60)]),
        "year": [2022] * 100 + [2023] * 100 + [2024] * 60,
        "technology": ["solar_pv"] * 260,
        "generation_gwh": np.ones(260),
    })
    out = val.vintage_completeness(gen)
    row = out[out.year == 2024].iloc[0]
    assert bool(row["coverage_drop"]) is True
    assert row["n_entities"] == 60
