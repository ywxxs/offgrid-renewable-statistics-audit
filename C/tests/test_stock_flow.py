"""Hard tests for stock/flow retirement scenarios."""

import importlib
import json
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

sf = importlib.import_module("22_stock_flow")

RAW_XLSX = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "irena_offgrid_extract_2024.xlsx"
needs_raw = pytest.mark.skipif(
    not RAW_XLSX.exists(),
    reason="raw IRENA extract is re-downloadable and not version-controlled")


def test_weibull_survival_bounds_and_monotone():
    tau = np.arange(0.0, 40.0, 0.5)
    s = sf.weibull_survival(tau, T=10.0, alpha=2.0)
    assert s[0] == pytest.approx(1.0)
    assert np.all(np.diff(s) <= 1e-12)
    assert s[-1] < 0.05


def test_functioning_stock_immortal_matches_reported():
    idx = list(range(2010, 2020))
    stock = pd.Series(np.cumsum(np.arange(1, 11) * 5.0), index=idx)
    functioning = sf.functioning_stock(stock, T=1e9, alpha=2.0)
    assert np.allclose(functioning.values, stock.values)


def test_functioning_stock_fills_missing_years_and_separates_negative_revision():
    stock = pd.Series([10.0, 20.0, 15.0, 25.0], index=[2010, 2011, 2013, 2014])
    functioning, diag = sf.functioning_stock(stock, T=10.0, alpha=2.0,
                                             return_diagnostics=True)
    assert list(functioning.index) == [2010, 2011, 2012, 2013, 2014]
    assert diag["filled_years"] == 1
    assert diag["negative_revision_mw"] < 0
    assert diag["gross_additions_mw"] >= 0


def test_family_params_complete():
    for _, (_, regular, early) in sf.FAMILY_PARAMS.items():
        assert regular[0] > 0 and early[0] > 0


@needs_raw
def test_authority_excludes_children_and_matches_pdf_totals():
    corr, _, mono = sf.build_corrected_panel()
    assert not corr["technology"].str.startswith("Other off-grid solar PV (of which").any()
    assert not corr["technology"].isin(["Solar pumps (agriculture)",
                                        "Solar pumps (public water supply)",
                                        "Solar lights and solar home systems (SHS)",
                                        "Ethanol cookers"]).any()
    stock = corr[corr["year"] == 2023].groupby("technology")["capacity_mw"].sum()
    for tech, official in sf.PDF_TOTAL_2023.items():
        if tech == "Solar lights and solar home systems (SHS)":
            continue
        assert abs(stock.get(tech, 0.0) - official) < 0.1, tech
    assert mono["decline_share"] < 0.10


def test_partial_identification_bounds_are_ordered_and_labelled():
    corr = pd.DataFrame({
        "family": ["minigrid"] * 6,
        "year": list(range(2018, 2024)),
        "capacity_mw": [10.0, 14.0, 19.0, 25.0, 32.0, 40.0],
    })
    bounds = sf.active_capacity_partial_identification(corr)
    family = bounds[bounds["scope"] == "family"].iloc[0]
    world = bounds[bounds["scope"] == "world"].iloc[0]
    assert 0 <= family["functioning_lower_mw"] <= family["functioning_upper_mw"]
    assert family["functioning_upper_mw"] == pytest.approx(world["functioning_upper_mw"])
    assert family["parameter_status"] == "not_externally_identified"


def test_external_calibration_is_consumed(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"minigrid": {"T": [20.0], "alpha": [2.0]}}),
                    encoding="utf-8")
    corr = pd.DataFrame({
        "family": ["minigrid"] * 4,
        "year": [2020, 2021, 2022, 2023],
        "capacity_mw": [10.0, 15.0, 21.0, 28.0],
    })
    bounds = sf.active_capacity_partial_identification(corr, calibration=path)
    row = bounds[bounds["scope"] == "family"].iloc[0]
    assert row["parameter_status"] == "externally_calibrated"
    assert row["n_parameter_combinations"] == 1
    assert row["lower_T"] == pytest.approx(20.0)
    assert row["upper_alpha"] == pytest.approx(2.0)


def test_simulation_recovery_covers_known_truth_across_revisions():
    result = sf.simulate_active_capacity_recovery(n_simulations=3, seed=7)
    assert result["n_covered"] == result["n_simulations"]
    assert result["coverage_rate"] == pytest.approx(1.0)
    assert result["failures"] == []
