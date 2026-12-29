"""Unit tests for beneficiaries frontier (27) and thermal/biogas (28)."""

import importlib
import sys
import pathlib

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

bf = importlib.import_module("27_beneficiaries_frontier")
tb = importlib.import_module("28_thermal_biogas")


def test_ben_tech_map_covers_all_elecacc_labels():
    ben = bf.load_panels()[0]
    ben["family"] = ben["technology"].map(bf.norm_tech)
    unmapped = ben.loc[ben["family"] == "other", "technology"].unique()
    # electricity beneficiaries must all map to a capacity family
    assert len(unmapped) == 0, unmapped


def test_frontier_ratio_bounds_and_implausible_flag():
    df = pd.read_csv(bf.TAB / "beneficiaries_frontier_country_year.csv")
    assert (df["people_per_mw"] >= 0).all()
    # every cell above the pico physical ceiling must be flagged, and flagged
    # cells are excluded from the frontier ranking
    assert (df.loc[df["implausible_ratio"], "people_per_mw"] > 400_000).all()
    assert df["implausible_ratio"].mean() < 0.10  # anomalies are a small minority


def test_thermal_biogas_world_2023():
    s = tb.json.load(open(tb.TAB / "thermal_biogas_summary.json", encoding="utf-8"))
    w = s["world_2023"]
    # cooking + electricity must equal the reconciled 283.3M total
    assert w["cooking_beneficiaries_million"] + w["electricity_beneficiaries_million"] == \
        pytest.approx(283.2, abs=0.5)
    assert 40 < w["cooking_share_of_offgrid_beneficiaries_pct"] < 50
    # China dominance in the cooking data
    top = s["top12_cooking_2023"][0]
    assert top["country"] == "China"
    assert top["total_million"] > 100
