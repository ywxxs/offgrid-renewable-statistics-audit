"""Tests for descriptive same-system capture overlap."""

import importlib
import math
import sys
import pathlib

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

mse = importlib.import_module("25_mse_undercount")


def test_norm_name_handles_variants():
    assert mse.norm_name("Cote d'Ivoire") == mse.norm_name("Ivory Coast")
    assert mse.norm_name("Democratic Republic of the Congo") == mse.norm_name("DRC")
    assert mse.norm_name("Bolivia (Plurinational State of)") == "bolivia"


def test_lp_estimator_basic():
    assert mse.lp(100, 60, 30) == pytest.approx(200.0)
    assert mse.lp(100, 60, 0) != mse.lp(100, 60, 0)


def test_lists_aligned_by_iso3_and_authoritative_region():
    l1, l2, _ = mse.load_lists()
    assert {"iso3", "key", "year", "region"}.issubset(l1.columns)
    assert {"iso3", "key", "Region" if "Region" in l2.columns else "region", "year"}.issubset(l2.columns)
    assert l2["year"].max() <= 2020
    assert l1["iso3"].notna().all() and l2["iso3"].notna().all()


def test_summary_does_not_claim_identifiable_lower_bound():
    s = mse.json.load(open(mse.TAB / "mse_summary.json", encoding="utf-8"))
    p = s["pooled"]
    assert p["n1_2021"] == p["n11_both"] + p["n10_only2021"]
    assert p["n2_2024"] == p["n11_both"] + p["n01_only2024"]
    assert p["identification_status"] == "not_identified_same_reporting_system"
    assert p["lp_interpretation"] == "independence_scenario_only_not_lower_bound"
    partial = s["partial_identification"]
    assert partial["pooled"]["bound_status"] != "no_admissible_population"
    rho_zero = next(row for row in partial["dependence_sensitivity"]
                    if row["dependence_rho"] == 0.0)
    assert math.isfinite(rho_zero["n_population_lower"])
    assert math.isfinite(rho_zero["n_population_upper"])
    assert rho_zero["n_population_lower"] <= p["lp_independence_scenario"] <= \
        rho_zero["n_population_upper"]
    assert all(row["bound_status"] != "no_admissible_population"
               for row in partial["dependence_sensitivity"])


def test_capture_bounds_are_ordered_and_independence_contains_lp():
    n1, n2, n11 = 1596, 1746, 1316
    independent = mse.capture_recapture_bounds(n1, n2, n11, rho=0.0)
    estimate = mse.lp(n1, n2, n11)
    assert independent["n_population_lower"] <= independent["n_population_upper"]
    assert independent["n_population_lower"] <= estimate <= independent["n_population_upper"]
    assert independent["n_population_lower"] < estimate < independent["n_population_upper"]
    lower, upper = mse.binary_capture_interval(0.4, 0.5, rho=0.0)
    assert lower == pytest.approx(0.2)
    assert upper == pytest.approx(0.2)


def test_gaussian_copula_extremes_match_frechet_bounds():
    assert mse.binary_capture_interval(0.4, 0.5, rho=1.0) == pytest.approx((0.4, 0.4))
    assert mse.binary_capture_interval(0.4, 0.5, rho=-1.0) == pytest.approx((0.0, 0.0))
    assert mse.binary_capture_interval(0.4, 0.5, rho=0.5) == pytest.approx(
        (0.2804363763072948, 0.2804363763072948))


def test_dependence_grid_produces_ordered_sensitivity():
    bounds = [mse.capture_recapture_bounds(1596, 1746, 1316, rho=rho)
              for rho in mse.DEPENDENCE_GRID]
    assert all(row["bound_status"] == "conditional_partial_identification" for row in bounds)
    assert all(row["n_population_lower"] <= row["n_population_upper"] for row in bounds)
    lower_bounds = [row["n_population_lower"] for row in bounds]
    upper_bounds = [row["n_population_upper"] for row in bounds]
    assert lower_bounds == sorted(lower_bounds)
    assert upper_bounds == sorted(upper_bounds)
    assert len(set(zip(lower_bounds, upper_bounds))) == len(bounds)


def test_dependence_changes_admissible_upper_bound():
    independent = mse.capture_recapture_bounds(100, 100, 80, rho=0.0,
                                                p_min=0.1, p_max=0.95)
    positive = mse.capture_recapture_bounds(100, 100, 80, rho=0.75,
                                            p_min=0.1, p_max=0.95)
    assert independent["n_population_lower"] <= independent["n_population_upper"]
    assert positive["n_population_lower"] <= positive["n_population_upper"]
    assert positive["n_population_upper"] > independent["n_population_upper"]
