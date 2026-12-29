"""Hard tests for forecasting, anomaly, storage and result-table invariants."""

import importlib
import json
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from common import ROOT  # noqa: E402


def test_mape_basic():
    from importlib import import_module
    pred = import_module("04_predict")
    assert pred.mape([1.0, 2.0], [1.0, 2.0]) == pytest.approx(0.0)
    assert pred.mape([1.0], [2.0]) == pytest.approx(100.0)
    assert np.isnan(pred.mape([0.0], [1.0]))


def test_scoring_skips_missing():
    from importlib import import_module
    pred = import_module("04_predict")
    out = pred._score(np.array([np.nan, 5.0]), np.array([4.0, 6.0]))
    assert out["RMSE_MW"] == pytest.approx(1.0)


def test_rolling_origin_temporal_contract():
    df = pd.read_csv(ROOT / "tables" / "backtest_by_country_model.csv")
    assert (df["train_last_year"] < df["forecast_first_year"]).all()
    assert (df["forecast_first_year"] == df["origin"] + 1).all()
    assert df["input_sha256"].str.len().eq(64).all()
    assert df["origin"].nunique() >= 3


def test_backtest_summary_and_tft_selection():
    summary = pd.read_csv(ROOT / "tables" / "model_accuracy_summary.csv")
    assert {"naive_last", "naive_drift", "arima", "damped_trend"} <= set(summary["model"])
    selection = json.loads((ROOT / "tables" / "forecast_model_selection.json").read_text(encoding="utf-8"))
    if selection["tft_status"] != "selected":
        assert not any(m.startswith("tft") for m in selection["headline_models"])
        forecast = pd.read_csv(ROOT / "tables" / "forecast_to_2030.csv")
        assert not forecast["model_set"].str.contains("tft").any()


def test_anomaly_eval_schema_and_forward_window():
    an = pd.read_csv(ROOT / "tables" / "anomaly_detector_evaluation.csv")
    assert {"track", "detector", "precision", "recall", "f1", "roc_auc", "n_train", "n_test"} <= set(an.columns)
    assert set(an["track"]) == {"value_anomaly", "reporting_discontinuation"}
    assert (an["n_test"] > 0).all()


def test_lcos_rte_and_cost_components():
    from importlib import import_module
    storage = import_module("06_storage")
    table = pd.read_csv(ROOT / "tables" / "storage_lcoe_comparison.csv")
    assert np.allclose(table["rte"], table["charge_efficiency"] * table["discharge_efficiency"])
    base = storage.lcos(280, 0.96, 0.96, 300, 4.0, 0.0, replacement_interval=10)
    with_charging = storage.lcos(280, 0.96, 0.96, 300, 4.0, 0.08, replacement_interval=10)
    with_replacement = storage.lcos(280, 0.96, 0.96, 300, 4.0, 0.0, replacement_interval=5)
    assert with_charging > base
    assert with_replacement > base
    assert table.set_index("technology").loc["LAES", "lcos_usd_kwh"] > \
        table.set_index("technology").loc["Li-ion LFP", "lcos_usd_kwh"]


def test_breakeven_is_conditional():
    b = pd.read_csv(ROOT / "tables" / "lcoe_breakeven_vs_diesel.csv")
    assert b["evidence_status"].eq("conditional_scenario_not_country_estimate").all()
    assert (b["system_lcoe"] > 0).all()


def test_revision_rates_schema():
    r = pd.read_csv(ROOT / "tables" / "revision_rates.csv")
    assert (r["revision_rate"] >= 0).all()
    assert set(r["pair"].unique()) >= {"2021->2022", "2022->2023", "2023->2024"}


def test_meta_science_schema_not_significance():
    t = pd.read_csv(ROOT / "tables" / "revision_meta_science_tests.csv")
    row = t[t["test"] == "revision_sigma_vs_gdp_ols"].iloc[0]
    assert np.isfinite(row["coef_log_gdp"])
    assert 0 <= row["p_log_gdp"] <= 1


def test_sprint_scenarios_complete():
    s = pd.read_csv(ROOT / "tables" / "sdg7_sprint_scenarios.csv")
    assert set(s["scenario"]) == {"high", "central", "low"}
    central = s[s["scenario"] == "central"]
    assert central["prob_double_by_2030"].between(0, 1).all()
    g = pd.read_csv(ROOT / "tables" / "sdg7_sprint_global_pathway.csv")
    assert g["fc_2030"].max() > g["fc_2030"].min()


def test_conformal_calibration_uses_only_earlier_origins():
    pred = importlib.import_module("04_predict")
    scores = pd.DataFrame({
        "iso3": ["AAA"] * 3,
        "origin": [2013, 2015, 2017],
        "horizon": [1, 1, 1],
        "size_regime": ["small_fleet"] * 3,
        "abs_error_mw": [1.0, 2.0, 100.0],
        "complete_model_set": [True] * 3,
    })
    calibration = pred.build_conformal_calibration(
        scores, target_origins=[2013, 2015, 2017])
    row = calibration[(calibration["target_origin"] == 2015) &
                      (calibration["horizon"] == 1) &
                      (calibration["size_regime"] == "small_fleet")].iloc[0]
    assert row["n_calibration_scores"] == 1
    assert row["max_calibration_origin"] == 2013
    assert row["max_calibration_origin"] < row["target_origin"]
    assert row["conformal_radius_mw"] == pytest.approx(1.0)
    later = calibration[(calibration["target_origin"] == 2017) &
                        (calibration["horizon"] == 1) &
                        (calibration["size_regime"] == "small_fleet")].iloc[0]
    assert later["n_calibration_scores"] == 2
    assert later["max_calibration_origin"] == 2015
    assert later["conformal_radius_mw"] == pytest.approx(2.0)

    changed = scores.copy()
    changed.loc[changed["origin"] == 2017, "abs_error_mw"] = 1000.0
    recalibrated = pred.build_conformal_calibration(
        changed, target_origins=[2013, 2015, 2017])
    changed_row = recalibrated[(recalibrated["target_origin"] == 2015) &
                               (recalibrated["horizon"] == 1) &
                               (recalibrated["size_regime"] == "small_fleet")].iloc[0]
    assert changed_row["conformal_radius_mw"] == pytest.approx(row["conformal_radius_mw"])


def test_production_conformal_intervals_are_finite_and_ordered(monkeypatch):
    pred = importlib.import_module("04_predict")
    rows = []
    for iso, capacity in [("AAA", 5.0), ("BBB", 20.0)]:
        for year in range(2018, 2024):
            rows.append({"iso3": iso, "country": iso, "region": "Africa",
                         "year": year, "capacity_mw": capacity + (year - 2018)})
    panel = pd.DataFrame(rows)
    for name in ["forecast_naive_last", "forecast_naive_drift",
                 "forecast_arima", "forecast_damped_trend"]:
        monkeypatch.setattr(pred, name,
                            lambda series, horizon: np.repeat(float(series.iloc[-1]), horizon))
    monkeypatch.setattr(pred, "load_covariates", lambda: pd.DataFrame())
    calibration_rows = []
    for regime in [*pred.SIZE_REGIMES, "all"]:
        for horizon in range(1, 5):
            calibration_rows.append({
                "target_origin": 2023, "horizon": horizon, "size_regime": regime,
                "conformal_radius_mw": 2.0, "target_coverage": 0.9,
                "calibration_horizon": horizon, "n_calibration_scores": 10,
            })
    selection = {"headline_models": ["naive_last", "naive_drift", "arima", "damped_trend"]}
    forecast = pred.run_forecast(panel, pd.DataFrame(), selection,
                                 calibration=pd.DataFrame(calibration_rows))
    assert np.isfinite(forecast[["conformal_low_2030", "conformal_high_2030"]].to_numpy()).all()
    assert (forecast["conformal_low_2030"] <= forecast["fc_2030"]).all()
    assert (forecast["fc_2030"] <= forecast["conformal_high_2030"]).all()
    assert np.allclose(forecast["ci_low_2030"], forecast["conformal_low_2030"])
    assert np.allclose(forecast["ci_high_2030"], forecast["conformal_high_2030"])
    assert forecast["conformal_fallback_2030"].eq("horizon_clamped").all()


def test_conformal_coverage_calculation():
    pred = importlib.import_module("04_predict")
    scores = pd.DataFrame({
        "origin": [2015, 2017], "horizon": [1, 1],
        "size_regime": ["small_fleet", "small_fleet"],
        "abs_error_mw": [1.0, 5.0],
    })
    calibration = pd.DataFrame({
        "target_origin": [2015, 2017], "horizon": [1, 1],
        "size_regime": ["small_fleet", "small_fleet"],
        "conformal_radius_mw": [2.0, 4.0], "target_coverage": [0.9, 0.9],
    })
    coverage = pred.summarize_conformal_coverage(scores, calibration)
    row = coverage.iloc[0]
    assert row["n_scores"] == 2
    assert row["n_covered"] == 1
    assert row["coverage"] == pytest.approx(0.5)
    assert row["target_coverage"] == pytest.approx(0.9)
