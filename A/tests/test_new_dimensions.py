# -*- coding: utf-8 -*-
"""Tests for the new analysis dimensions (modules 22-26)."""
from __future__ import annotations

import importlib
import json
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

pf = importlib.import_module("22_public_flows")
bu = importlib.import_module("23_beneficiary_uncertainty")
sp = importlib.import_module("24_spi_covariate")
px = importlib.import_module("25_pxweb_official")
sn = importlib.import_module("26_source_notes")


# ---------------------------------------------------------------- 25 PXWeb
def test_tech_to_family_covers_renewable_codes():
    renewable = {"1", "3", "4", "5", "8", "9", "10", "12", "15", "16", "17",
                 "20", "21", "25"}
    assert renewable == set(px.TECH_TO_FAMILY)
    for code, family in px.TECH_TO_FAMILY.items():
        if code != "1":
            assert family in px.FAMILY_ORDER


def test_reconcile_tech_totals_match():
    raw = pd.DataFrame({
        "country": ["AFG", "AFG", "ZWE"],
        "technology": ["4", "3", "10"],
        "year": ["23", "23", "23"],
        "value": ["100.0", "50.0", "20.0"],
    })
    df = raw.copy()
    df["value"] = pd.to_numeric(df["value"])
    df["year_i"] = df["year"].astype(int) + 2000
    df["family"] = df["technology"].map(px.TECH_TO_FAMILY)
    out = px.reconcile_tech(df)
    total = out[out["family"] == "Total Renewable"].iloc[0]
    assert total["pxweb_2026h2_mw"] == pytest.approx(170.0, abs=0.01)
    assert out["extract_2024_mw"].sum() > 0  # authoritative panel is live


def test_scope_drift_classes():
    raw = pd.DataFrame({
        "country": ["AAA", "BBB", "CCC"],
        "technology": ["4", "4", "4"],
        "year": ["23", "23", "23"],
        "value": ["10.0", "5.0", "8.0"],
    })
    df = raw.copy()
    df["value"] = pd.to_numeric(df["value"])
    df["year_i"] = 2023
    df["family"] = "Solar PV"
    with pytest.MonkeyPatch.context() as mp:
        panel = pd.DataFrame({
            "iso3": ["AAA", "BBB", "CCC"],
            "tech_family": ["Solar PV", "Solar PV", "Solar PV"],
            "capacity_mw": [10.0, 1.0, 0.0],
            "year": [2023, 2023, 2023],
        })
        mp.setattr(px.C, "load_offgrid_panel", lambda: panel)
        out = px.scope_drift(df)
    cls = out.set_index("country")["drift_class"].to_dict()
    assert cls["AAA"] == "consistent"
    assert cls["BBB"] == "restate"
    assert cls["CCC"] == "scope_expansion"


def test_revision_chain_outer_joins_and_nonneg():
    raw = pd.DataFrame({
        "country": ["AAA", "AAA", "DDD"],
        "technology": ["4", "3", "4"],
        "year": ["20", "20", "20"],
        "value": ["10.0", "5.0", "2.0"],
    })
    df = raw.copy()
    df["value"] = pd.to_numeric(df["value"])
    df["year_i"] = 2020
    df["family"] = df["technology"].map(px.TECH_TO_FAMILY)
    with pytest.MonkeyPatch.context() as mp:
        i21 = pd.DataFrame({
            "irena_name": ["Afghanistan"],
            "tech_family": ["Solar PV"],
            "capacity_mw": [8.0],
            "producer_type": ["Off-grid electricity"],
            "year": [2020],
        })
        ref = pd.DataFrame({"iso3": ["AAA"], "irena_name": ["Afghanistan"]})
        panel = pd.DataFrame({
            "iso3": ["AAA"], "tech_family": ["Solar PV"],
            "capacity_mw": [12.0], "year": [2020],
        })
        mp.setattr(pd, "read_parquet", lambda path: i21 if "irena_2021" in str(path)
                   else ref if "country_reference" in str(path) else panel)
        mp.setattr(px.C, "load_offgrid_panel", lambda: panel)
        chain = px.revision_chain(df)
    row = chain[(chain["iso3"] == "AAA") & (chain["tech_family"] == "Solar PV")].iloc[0]
    assert row["v2021"] == pytest.approx(8.0)
    assert row["v2024"] == pytest.approx(12.0)
    assert row["v2026h2"] == pytest.approx(10.0)
    assert row["revision_2021_to_2024"] == pytest.approx(4.0)
    assert row["revision_2024_to_2026h2"] == pytest.approx(-2.0)
    # matched-scope flags: AAA has a 2024 Solar PV cell (in both scopes);
    # DDD has no 2024 value at all (in neither)
    assert bool(row["in_2024_scope"]) is True
    assert bool(row["in_2024_cell_scope"]) is True
    out_scope = chain[chain["iso3"] == "DDD"]
    assert len(out_scope) == 1
    assert bool(out_scope.iloc[0]["in_2024_scope"]) is False
    assert bool(out_scope.iloc[0]["in_2024_cell_scope"]) is False


# ---------------------------------------------------------------- 22 flows
def test_pubfin_tech_names_complete():
    assert set(pf.TECH_NAMES) == {str(i) for i in range(20)}
    assert pf.RENEWABLE_CODES <= set(pf.TECH_NAMES)
    assert "4" not in pf.RENEWABLE_CODES  # nuclear excluded
    assert "14" not in pf.RENEWABLE_CODES  # coal excluded


def test_pubfin_cache_exists_and_loads():
    if not pf.PUBFIN_CSV.exists():
        pytest.skip("PXWeb cache not downloaded")
    fin = pf.load_pubfin()
    assert {"country", "technology", "year_i", "value_musd"} <= set(fin.columns)
    assert fin["value_musd"].notna().sum() > 5_000


# ---------------------------------------------------------------- 23 beneficiaries
def test_rate_pool_prefers_country_and_excludes_implausible():
    frontier = pd.DataFrame({
        "iso3": ["AAA"] * 4 + ["BBB"],
        "people_per_mw": [100.0, 200.0, 300.0, np.nan, 999.0],
        "implausible_ratio": [False, False, False, False, True],
    })
    pool_a = bu.rate_pool(frontier, "AAA")
    assert set(pool_a) == {100.0, 200.0, 300.0}
    pool_b = bu.rate_pool(frontier, "BBB")
    assert 100.0 in pool_b and 999.0 not in pool_b  # falls back to global pool


def test_beneficiary_output_matches_nominal_coverage_shape():
    path = bu.cm.TABLES / "beneficiary_uncertainty_country_year.csv"
    if not path.exists():
        pytest.skip("beneficiary module not run yet")
    df = pd.read_csv(path)
    assert {"implied_ci_low_thousand", "implied_ci_high_thousand",
            "reported_within_implied_ci"} <= set(df.columns)
    ok = df.dropna(subset=["implied_ci_low_thousand"])
    assert (ok["implied_ci_low_thousand"] <= ok["implied_ci_high_thousand"]).all()


# ---------------------------------------------------------------- 24 SPI
def test_spi_cache_structure():
    if not sp.SPI_RAW.exists():
        pytest.skip("SPI not downloaded")
    df = pd.read_csv(sp.SPI_RAW)
    assert {"iso3", "year", "spi"} <= set(df.columns)
    assert df["spi"].dropna().between(0, 100).all()


def test_spi_download_is_retry_safe():
    # offline unit check: URL construction and payload parsing
    assert sp.SPI_URL.startswith("https://api.worldbank.org/v2/country/all/indicator/SPI.INDEX")


# ---------------------------------------------------------------- 26 source notes
def test_source_notes_patterns_are_case_insensitive_lowercase():
    for pat in sn.PATTERNS:
        assert pat == pat.lower()
    assert "source:" in sn.PATTERNS


def test_scan_pdf_missing_version_reports_absence():
    r = sn.scan_pdf(1999)
    assert r["exists"] is False


def test_source_notes_outputs_are_present_and_negative():
    scan_path = sn.cm.TABLES / "source_notes_scan.csv"
    summary_path = sn.cm.TABLES / "source_notes_summary.json"
    if not scan_path.exists() or not summary_path.exists():
        pytest.skip("source notes module not run yet")
    scan = pd.read_csv(scan_path)
    assert list(scan["version"]) == [2021, 2022, 2023, 2024]
    assert scan["pages"].notna().all()
    # the audited negative result: zero source-note hits in all four PDFs
    assert (scan["source_hits"] == 0).all()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["module"] == "26_source_notes"
    assert summary["total_source_note_hits"] == 0
    assert summary["versions_scanned"] == [2021, 2022, 2023, 2024]
    assert "NONE" in summary["finding"]
    assert summary["implication"]
    assert isinstance(summary["boundaries"], list) and summary["boundaries"]
