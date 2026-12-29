"""Cross-cutting scientific invariants required by the review."""

import importlib
import json
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from common import ROOT, TAB, load_authoritative_capacity  # noqa: E402


def _synthetic_capacity_panel():
    rows = []
    for iso in ["AAA", "BBB", "CCC"]:
        for year in range(2000, 2024):
            rows.append({"iso3": iso, "country": iso, "region": "Africa",
                         "un_subregion": "Sub-Saharan Africa", "year": year,
                         "tech_group": "Solar energy", "subtech": "Solar mini-grids",
                         "technology": "Solar mini-grids", "capacity_mw": float(year - 1999),
                         "data_type": "ELECCAP", "energy_scope": "renewable",
                         "grid_scope": "off_grid", "supply_scope": "offgrid",
                         "stock_type": "reported_gross", "stock_flow": "stock",
                         "is_leaf": True, "technology_leaf": "Solar mini-grids",
                         "source_vintage": "IRENA Off-grid Renewable Energy Statistics 2024",
                         "included_in_total": True,
                         "family": "minigrid", "population": 1_000_000.0})
    return pd.DataFrame(rows)


def test_tft_dataset_has_no_future_targets_or_features(monkeypatch):
    pred = importlib.import_module("04_predict")
    panel = _synthetic_capacity_panel()
    countries = ["AAA", "BBB", "CCC"]
    seq1, static1, target1, meta1 = pred.make_tft_dataset(panel, countries, 2015, 3)
    changed = panel.copy()
    changed.loc[changed["year"] > 2015, "capacity_mw"] *= 1000
    seq2, static2, target2, meta2 = pred.make_tft_dataset(changed, countries, 2015, 3)
    assert np.array_equal(seq1, seq2)
    assert np.array_equal(static1, static2)
    assert np.array_equal(target1, target2)
    assert meta1 == meta2
    assert max(row["target_last_year"] for row in meta1) <= 2015
    pred.validate_temporal_contract(meta1, 2015, 3)
    with pytest.raises(ValueError):
        pred.validate_temporal_contract([{"target_last_year": 2016, "sample_year": 2015}], 2015, 1)


def test_anomaly_features_ignore_future_values(monkeypatch):
    anomaly = importlib.import_module("05_anomaly")
    panel = _synthetic_capacity_panel()
    monkeypatch.setattr(anomaly, "load_authoritative_capacity", lambda: panel.copy())
    first = anomaly.build_features()
    changed = panel.copy()
    changed.loc[changed["year"] > 2015, "capacity_mw"] *= 1000
    monkeypatch.setattr(anomaly, "load_authoritative_capacity", lambda: changed)
    second = anomaly.build_features()
    cols = ["log_cap", "yoy", "roll_med", "dev_from_roll", "trailing_growth_mean",
            "trailing_growth_std", "level_shift", "tech_hhi"]
    a = first[first["year"] <= 2015].set_index(["iso3", "year"])[cols].sort_index()
    b = second[second["year"] <= 2015].set_index(["iso3", "year"])[cols].sort_index()
    pd.testing.assert_frame_equal(a, b)
    feature_cols = ["log_cap", "yoy", "dev_from_roll", "trailing_growth_mean",
                    "trailing_growth_std", "level_shift", "tech_hhi"]
    assert not np.isinf(first[feature_cols].to_numpy(dtype=float)).any()


def test_clean_preserves_zero_and_consumes_upstream_authority(monkeypatch, tmp_path):
    clean = importlib.import_module("02_clean")
    upstream = pd.DataFrame([
        {"iso3": "AAA", "year": 2023, "technology_leaf": "Solar mini-grids",
         "capacity_mw": 0.0, "energy_scope": "renewable", "grid_scope": "off_grid",
         "stock_type": "reported_gross", "source_vintage": "IRENA Off-grid Renewable Energy Statistics 2024",
         "included_in_total": True},
        {"iso3": "AAA", "year": 2023, "technology_leaf": "Hydropower",
         "capacity_mw": 2.0, "energy_scope": "renewable", "grid_scope": "off_grid",
         "stock_type": "reported_gross", "source_vintage": "IRENA Off-grid Renewable Energy Statistics 2024",
         "included_in_total": True},
    ])
    path = tmp_path / "upstream.parquet"
    upstream.to_parquet(path, index=False)
    monkeypatch.setattr(clean, "UPSTREAM_AUTHORITY", path)
    monkeypatch.setattr(clean, "OFFGRID_2023_CHECKSUM_MW", 2.0)
    raw = pd.DataFrame([
        {"iso3": "AAA", "year": 2023, "technology": "Solar mini-grids", "value": 0.0,
         "data_type": "ELECCAP", "unit": "MW", "country": "A", "region": "Africa",
         "un_subregion": "x", "tech_group": "Solar energy", "subtech": "x", "publication": "x"},
        {"iso3": "AAA", "year": 2023, "technology": "Hydropower", "value": 2.0,
         "data_type": "ELECCAP", "unit": "MW", "country": "A", "region": "Africa",
         "un_subregion": "x", "tech_group": "Hydropower", "subtech": "x", "publication": "x"},
        {"iso3": "AAA", "year": 2023, "technology": "Solar lights and solar home systems (SHS)",
         "value": 5.0, "data_type": "ELECCAP", "unit": "MW", "country": "A", "region": "Africa",
         "un_subregion": "x", "tech_group": "Solar energy", "subtech": "x", "publication": "x"},
    ])
    out = clean.build_authoritative_capacity(raw)
    assert len(out) == 2
    assert out.set_index("technology_leaf").loc["Solar mini-grids", "capacity_mw"] == 0.0
    assert out.set_index("technology_leaf").loc["Hydropower", "capacity_mw"] == 2.0
    assert "Solar lights and solar home systems (SHS)" not in set(out["technology_leaf"])
    assert out["grid_scope"].eq("off_grid").all()
    assert out["stock_type"].eq("reported_gross").all()
    assert out["included_in_total"].all()


def test_milp_soc_rte_and_energy_conservation():
    storage = importlib.import_module("17_storage_uncertainty")
    result = storage.milp_island_sizing()
    assert result["status"] == "optimal"
    assert result["round_trip_efficiency"] == pytest.approx(
        result["eta_charge"] * result["eta_discharge"])
    assert result["soc_min_kwh"] >= -1e-6
    assert result["soc_capacity_violation_max_kwh"] < 1e-5
    assert result["energy_balance_max_abs_kwh"] < 1e-4
    assert result["soc_recursion_max_abs_kwh"] < 1e-4
    assert result["LPSP"] <= 0.02 + 1e-8


def test_association_uses_baseline_covariates_and_sampling_se():
    panel = pd.read_csv(TAB / "association_panel.csv")
    result = pd.read_csv(TAB / "association_partial_linear_result.csv").iloc[0]
    assert {"gdp_per_capita_2010", "population_2010", "low_access_baseline"} <= set(panel.columns)
    assert "gdp_per_capita" not in panel.columns
    assert result["se_method"] == "cross_fitted_influence_function_not_seed_sd"
    assert "not_causal" in result["interpretation"]


def test_nightlight_and_mse_boundaries():
    corr = pd.read_csv(TAB / "claimed_vs_survey_correlation.csv").iloc[0]
    assert corr["viirs_status"] == "not_run_in_this_survey_comparison"
    assert corr["viirs_module"] == "34_viirs_validation.py"
    assert bool(corr["independent_validation"]) is False
    assert bool(corr["grid_offgrid_separable"]) is False
    mse = json.loads((TAB / "mse_summary.json").read_text(encoding="utf-8"))
    assert mse["pooled"]["identification_status"] == "not_identified_same_reporting_system"


def test_evidence_chain_reads_table_numbers():
    evidence_module = importlib.import_module("21_evidence_chain")
    evidence = evidence_module.build_evidence()
    cap = load_authoritative_capacity()
    world = float(cap[cap["year"] == 2023]["capacity_mw"].sum())
    forecast = pd.read_csv(TAB / "forecast_to_2030.csv")
    assert f"{world/1000:.2f} GW" in evidence["nodes"][0][1]
    assert f"{forecast['fc_2030'].sum()/1000:.2f} GW" in evidence["nodes"][5][1]
    assert all(node[3].endswith((".csv", ".parquet")) for node in evidence["nodes"])
    assert any(node[0] == "VIIRS observation" for node in evidence["nodes"])
    captions = json.loads((ROOT / "figures" / "_CAPTIONS.json").read_text(encoding="utf-8"))
    assert "fig38_viirs_validation" in captions


def test_pipeline_declares_viirs_module_and_outputs():
    import run_all

    scripts = [script for stage in run_all.STAGES.values() for script in stage]
    assert "34_viirs_validation.py" in scripts
    assert "35_technology_sensitivity.py" in scripts
    assert "36_vintage_sigma.py" in scripts
    assert {
        "viirs_zonal_stats.csv", "viirs_validation_panel.csv",
        "viirs_validation_summary.json",
    } <= set(run_all.EXPECTED_TABLES)
    assert {
        "technology_loo_country_2023.csv", "technology_loo_ranking.csv",
        "technology_loo_active_capacity.csv", "technology_loo_forecast.csv",
        "technology_sensitivity_summary.json",
        "vintage_sigma_empirical.csv", "vintage_sigma_summary.json",
    } <= set(run_all.EXPECTED_TABLES)
    assert "fig38_viirs_validation" in run_all.FIGURE_STEMS
    assert "fig39_biofuels_sensitivity" in run_all.FIGURE_STEMS
    assert "data/raw/viirs_sources.json" in run_all.EXPECTED


def test_document_numbers_match_tables():
    status = importlib.import_module("15_status")
    assert status.validate_document_numbers() == []
