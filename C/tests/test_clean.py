"""Hard tests for the authoritative measurement contract and SDG units."""

import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from common import ROOT, load_authoritative_beneficiaries, load_authoritative_capacity  # noqa: E402

RAW_XLSX = ROOT / "data" / "raw" / "irena_offgrid_extract_2024.xlsx"


@pytest.mark.skipif(not RAW_XLSX.exists(),
                    reason="raw IRENA extract is re-downloadable and not version-controlled")
def test_raw_present():
    assert RAW_XLSX.exists()


def test_capacity_authority_scope_and_uniqueness():
    panel = load_authoritative_capacity()
    assert panel["data_type"].eq("ELECCAP").all()
    assert panel["energy_scope"].eq("renewable").all()
    assert panel["supply_scope"].eq("offgrid").all()
    assert panel["is_leaf"].all()
    assert not panel.duplicated(["iso3", "year", "technology"]).any()
    assert (panel["capacity_mw"] >= 0).all()
    assert panel["capacity_mw"].notna().all()
    assert abs(panel.loc[panel["year"] == 2023, "capacity_mw"].sum() - 11143.169341147257) < 0.2


def test_parent_child_categories_are_absent():
    panel = load_authoritative_capacity()
    forbidden = [
        "Solar lights and solar home systems (SHS)",
        "Solar pumps (agriculture)",
        "Solar pumps (public water supply)",
        "Ethanol cookers",
    ]
    assert not panel["technology"].isin(forbidden).any()
    assert not panel["technology"].str.startswith("Other off-grid solar PV (of which").any()


def test_beneficiaries_are_elecacc_only():
    ben = load_authoritative_beneficiaries()
    assert ben["data_type"].eq("ELECACC").all()
    assert (ben["beneficiaries_thousand"] >= 0).all()
    assert abs(ben.loc[ben["year"] == 2023, "beneficiaries_thousand"].sum() - 155038.0) < 5.0


def test_mw_per_person_to_w_per_person_exact_and_zero_missing():
    from importlib import import_module
    ind = import_module("03_indicators")
    assert ind.mw_per_person_to_w_per_person(1.0, 1_000_000) == pytest.approx(1.0)
    assert ind.mw_per_person_to_w_per_person(0.0, 1_000_000) == pytest.approx(0.0)
    assert np.isnan(ind.mw_per_person_to_w_per_person(1.0, 0.0))
    assert np.isnan(ind.mw_per_person_to_w_per_person(np.nan, 1_000_000))


def test_sdg_table_units_and_metric_names():
    sdg = pd.read_csv(ROOT / "tables" / "renewable_capacity_per_capita.csv")
    for prefix, cap_col in [("offgrid_renewable_capacity", "capacity_mw"),
                            ("total_renewable_capacity", "total_capacity_mw")]:
        metric = f"{prefix}_w_per_capita"
        sub = sdg.dropna(subset=[metric, cap_col, "population"])
        assert len(sub) > 0
        assert np.allclose(sub[metric], sub[cap_col] * 1e6 / sub["population"])
        assert (sub[f"{prefix}_ci_low"] <= sub[metric] + 1e-9).all()
        assert (sub[f"{prefix}_ci_high"] >= sub[metric] - 1e-9).all()
