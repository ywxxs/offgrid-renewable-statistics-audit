"""Tests for the 2021 mirror integrity audit."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

spec = importlib.util.spec_from_file_location(
    "mirror_audit", ROOT / "src" / "21_mirror_audit.py")
mirror_audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mirror_audit)


def _mirror() -> pd.DataFrame:
    rows = []
    for year in range(2000, 2021):
        rows.append({"irena_name": "Alpha", "technology": "Hydropower",
                     "tech_family": "Hydropower",
                     "producer_type": "Off-grid electricity",
                     "year": year, "capacity_mw": 10.0})
        rows.append({"irena_name": "Alpha", "technology": "Biogas",
                     "tech_family": "Bioenergy",
                     "producer_type": "Off-grid electricity",
                     "year": year, "capacity_mw": 0.0})
        rows.append({"irena_name": "Alpha", "technology": "Solar photovoltaic",
                     "tech_family": "Solar PV",
                     "producer_type": "Off-grid electricity",
                     "year": year, "capacity_mw": 3.0})
        rows.append({"irena_name": "Alpha", "technology": "Solar photovoltaic",
                     "tech_family": "Solar PV",
                     "producer_type": "On-grid electricity",
                     "year": year, "capacity_mw": 5.0})
    return pd.DataFrame(rows)


def _official() -> pd.DataFrame:
    rows = []
    for year in range(2000, 2021):
        rows.append({"iso3": "AAA", "year": year, "tech_family": "Hydropower",
                     "capacity_mw": 9.0})
    return pd.DataFrame(rows)


def test_zero_fill_artifact_counts_and_exclusions():
    artifact = mirror_audit.zero_fill_artifact(_mirror())
    assert artifact["mirror_offgrid_rows"] == 63
    assert artifact["mirror_exact_zero_rows"] == 21
    assert artifact["mirror_zero_share"] == 21 / 63
    assert artifact["revised_cells_used"] >= 0
    assert artifact["new_reporting_cells_excluded"] >= 0


def test_family_coverage_reports_shared_and_mirror_only():
    coverage = mirror_audit.family_coverage(_mirror(), _official())
    assert "Hydropower" in coverage["shared_renewable_families"]
    assert "Solar PV" in coverage["mirror_only_renewable_families"]
    assert "Bioenergy" in coverage["mirror_only_renewable_families"]
    assert "Hydropower" in coverage["official_families"]


def test_yearly_level_comparison_aligns_shared_years():
    levels = mirror_audit.yearly_level_comparison(_mirror(), _official())
    assert list(levels["year"]) == list(range(2000, 2021))
    assert set(levels["family_scope"]) == {"all_renewable"}
    row = levels[levels["year"] == 2010].iloc[0]
    assert row["mirror_2021_mw"] == 13.0
    assert row["official_2024_mw"] == 9.0
    assert row["difference_mw"] == -4.0
    assert row["difference_share"] == -4 / 13


def test_shared_family_comparison_removes_mirror_only_families():
    shared = mirror_audit.yearly_level_comparison(
        _mirror(), _official(), families=["Hydropower"], scope="shared_families")
    assert set(shared["family_scope"]) == {"shared_families"}
    row = shared[shared["year"] == 2010].iloc[0]
    assert row["mirror_2021_mw"] == 10.0
    assert row["official_2024_mw"] == 9.0
    assert row["difference_share"] == -0.1


def test_mirror_summary_artefacts_exist_after_pipeline():
    summary = ROOT / "tables" / "mirror_integrity_summary.json"
    audit = ROOT / "tables" / "mirror_integrity_audit.csv"
    assert summary.exists() and audit.exists()
    payload = __import__("json").loads(summary.read_text(encoding="utf-8"))
    assert payload["module"] == "21_mirror_audit"
    assert payload["mirror_status"] == "third_party_public_mirror_not_official_irena_release"
    assert payload["zero_fill_artifact"]["revised_cells_used"] > 0
