"""Unit tests for reconciliation (constraint graph, banding, fusion)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import reconcile as rec


def test_band_relative_diff_thresholds():
    assert rec.band_relative_diff(0.5) == "consistent"
    assert rec.band_relative_diff(2.0) == "definition_or_calendar_effect"
    assert rec.band_relative_diff(7.0) == "scope_vintage_candidate"
    assert rec.band_relative_diff(15.0) == "unresolved_discrepancy"
    assert rec.band_relative_diff(-3.0) == "definition_or_calendar_effect"


def test_constraint_generation_balance_detects_violation():
    cs = pd.DataFrame({
        "entity": ["World", "World"],
        "year": [2020, 2021],
        "technology": ["solar_pv", "wind"],
        "value_gwh": [600.0, 1400.0],
    })
    mix = pd.DataFrame({
        "entity": ["World", "World"],
        "year": [2020, 2021],
        "total_gwh": [600.0, 1500.0],  # 2021 components sum to 1400 -> 100 residual
    })
    out = rec.constraint_generation_balance(cs, mix)
    assert list(out["constraint"]) == ["balance_ok", "balance_violated"]
    assert out.loc[1, "residual_pct"] > 0


def test_independence_audit_insufficient():
    res = rec.independence_audit(pd.DataFrame(
        {"left_gwh": [1.0], "right_gwh": [1.0]}))
    assert res["verdict"] == "insufficient_overlap"


def test_independence_audit_correlation_is_diagnostic_only():
    df = pd.DataFrame({"left_gwh": np.arange(100.0),
                       "right_gwh": np.arange(100.0),
                       "rel_diff_pct": np.zeros(100)})
    res = rec.independence_audit(df)
    assert res["verdict"] == "correlation_diagnostic_only"
    assert res["lineage_status"] == "not_established_from_correlation"
    assert res["pearson_r"] > 0.999


def test_fuse_population_inverse_variance():
    """Two explicitly distinct-lineage sources with equal sigma fuse to the
    plain mean and halve the variance; shared-ancestry collapse is tested
    separately."""
    pop = pd.DataFrame({
        "iso3": ["DEU", "DEU"],
        "entity": ["Germany", "Germany"],
        "region": ["Europe & Central Asia"] * 2,
        "year": [2020, 2020],
        "population": [83_000_000, 84_000_000],
        "source": ["un_wpp_owid", "world_bank_wdi"],
    })
    sigma = pd.DataFrame({"iso3": ["DEU"], "sigma_pop_pct": [1.0],
                          "n_overlap": [10]})
    audit = {"n_paired_rows": 2, "pearson_r": 0.95,
             "verdict": "lineage_distinct_assumption", "n_effective_sources": 2}
    out = rec.fuse_population(pop, sigma, independence=audit)
    row = out.iloc[0]
    assert row["basis"] == "both_sources"
    assert row["population_fused"] == np.mean([83_000_000, 84_000_000])
    # sigma_fused for two equal-weight sources halves the variance
    sigma_abs = 0.01 * 83_000_000
    assert row["sigma_pop_abs"] == pytest.approx(
        sigma_abs / np.sqrt(2), rel=1e-6)


def test_fuse_population_single_source_passthrough():
    pop = pd.DataFrame({
        "iso3": ["DEU", "DEU"], "entity": ["Germany", "Germany"],
        "region": ["Europe & Central Asia"] * 2, "year": [2020, 2020],
        "population": [83_000_000, np.nan],
        "source": ["un_wpp_owid", "world_bank_wdi"],
    })
    sigma = pd.DataFrame({"iso3": ["DEU"], "sigma_pop_pct": [1.0],
                          "n_overlap": [10]})
    out = rec.fuse_population(pop, sigma)
    row = out.iloc[0]
    assert row["basis"] == "un_wpp_only"
    assert row["population_fused"] == 83_000_000


def test_fuse_population_collapses_shared_ancestry_sources():
    """Explicit shared lineage is one effective observation: no sqrt(2)
    variance reduction from related inputs."""
    pop = pd.DataFrame({
        "iso3": ["DEU", "DEU"], "entity": ["Germany", "Germany"],
        "region": ["Europe & Central Asia"] * 2, "year": [2020, 2020],
        "population": [83_000_000, 83_100_000],
        "source": ["un_wpp_owid", "world_bank_wdi"],
    })
    sigma = pd.DataFrame({"iso3": ["DEU"], "sigma_pop_pct": [1.0],
                          "n_overlap": [10]})
    audit = {"n_paired_rows": 2, "pearson_r": 0.50,
             "verdict": "shared_ancestry_assumption", "n_effective_sources": 1}
    out = rec.fuse_population(pop, sigma, independence=audit)
    row = out.iloc[0]
    sigma_abs = 0.01 * 83_000_000
    assert row["fusion_mode"] == "shared_ancestry_collapsed"
    assert row["n_effective_sources"] == 1
    assert row["population_fused"] == pytest.approx(83_050_000)
    # NOT sigma/sqrt(2): the variance must not double-count the duplicate
    assert row["sigma_pop_abs"] == pytest.approx(sigma_abs, rel=1e-6)


def test_population_sources_pair_by_iso3_despite_country_label_variant():
    pop = pd.DataFrame({
        "iso3": ["BHS", "BHS"], "entity": ["Bahamas", "Bahamas, The"],
        "region": ["Latin America & Caribbean"] * 2, "year": [2024, 2024],
        "population": [400_000.0, 401_000.0],
        "source": ["un_wpp_owid", "world_bank_wdi"],
    })
    comparisons, _ = rec.reconcile_population(pop)
    assert len(comparisons) == 1
    assert comparisons.iloc[0]["iso3"] == "BHS"
    sigma = pd.DataFrame({"iso3": ["BHS"], "sigma_pop_pct": [1.0],
                          "n_overlap": [10]})
    fused = rec.fuse_population(
        pop, sigma, independence={"n_effective_sources": 1}
    )
    assert len(fused) == 1
    assert fused.iloc[0]["basis"] == "both_sources"
    assert fused.iloc[0]["population_fused"] == pytest.approx(400_500.0)


def test_population_independence_audit_uses_explicit_lineage():
    pop = pd.DataFrame({
        "iso3": ["DEU", "FRA", "USA", "DEU", "FRA", "USA"],
        "entity": ["Germany", "France", "United States"] * 2,
        "region": ["Europe & Central Asia"] * 6,
        "year": [2020] * 6,
        "population": [83e6, 67e6, 330e6, 83.1e6, 67.05e6, 330.4e6],
        "source": ["un_wpp_owid"] * 3 + ["world_bank_wdi"] * 3,
    })
    audit = rec.population_independence_audit(pop)
    assert audit["verdict"] == "shared_ancestry_assumption"
    assert audit["lineage_status"] == "explicit_metadata"
    assert audit["n_effective_sources"] == 1
    assert audit["lineage_groups"]["un_wpp_owid"] == "UN_WPP_family"
    assert audit["lineage_groups"]["world_bank_wdi"] == "UN_WPP_family"
