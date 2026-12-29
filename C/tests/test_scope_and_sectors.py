"""Unit tests for scope rebase (23) and application sectors (24)."""

import importlib
import sys
import pathlib

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

rb = importlib.import_module("23_scope_rebase")
asx = importlib.import_module("24_application_sectors")

RAW_XLSX = pathlib.Path(__file__).resolve().parents[1] / "data" / "raw" / "irena_offgrid_extract_2024.xlsx"
needs_raw = pytest.mark.skipif(
    not RAW_XLSX.exists(),
    reason="raw IRENA extract is re-downloadable and not version-controlled")


def test_beneficiaries_panel_is_electricity_only():
    ben = rb.build_corrected_beneficiaries()
    assert ben["beneficiaries_thousand"].notna().all()
    w23 = ben[ben["year"] == 2023]["beneficiaries_thousand"].sum()
    # official ELECACC 2023 total = 155.0M (IRENA 2024 PDF, tables pp. 56-68);
    # extract sums to 155,036.9 (PDF rounding), tolerance 5k catches scope errors
    assert abs(w23 - 155_038) < 5.0


def test_rebase_is_audit_only():
    s = rb.json.load(open(rb.TAB / "scope_rebase_summary.json", encoding="utf-8"))
    assert s["mode"] == "audit_only_no_model_rescaling"
    assert s["capacity_2023"]["ratio_authoritative_over_legacy"] == pytest.approx(
        s["capacity_2023"]["authoritative_mw"] / s["capacity_2023"]["legacy_buggy_mw"],
        abs=1e-3)
    assert s["downstream_audit"]["sprint_2030_central_authoritative_gw"] is not None


@needs_raw
def test_sector_map_covers_all_application_children():
    raw = pd.read_excel(rb.RAW, sheet_name="data")
    cap = raw[(raw["DataType"] == "ELECCAP") & (raw["Unit"] == "MW")]
    kids = [t for t in cap["Technology"].unique()
            if t.startswith("Other off-grid solar PV (of which")
            or t.startswith("Solar pumps (")]
    for t in kids:
        assert t in asx.SECTOR_MAP, t


def test_application_mix_sums_and_growth_shares():
    s = asx.json.load(open(asx.TAB / "application_sector_summary.json", encoding="utf-8"))
    assert sum(s["world_2023_share_pct"].values()) == pytest.approx(100.0, abs=0.2)
    for period in ("2000-2010", "2010-2019", "2019-2023"):
        tot = sum(r["share_of_growth_pct"] for r in s["growth_decomposition"]
                  if r["period"] == period)
        assert tot == pytest.approx(100.0, abs=0.5)
