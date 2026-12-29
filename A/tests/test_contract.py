# -*- coding: utf-8 -*-
"""Contract and unit tests for OffGrid-SDG7."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common as C


def test_mw_to_w_per_capita_unit():
    assert C.mw_to_w_per_capita(1.0, 1_000_000) == 1.0
    assert np.isnan(C.mw_to_w_per_capita(1.0, 0.0))


def test_gwh_to_mwh_unit():
    assert C.gwh_to_mwh(1.0) == 1000.0


def test_capacity_factor_unit():
    assert np.isclose(C.capacity_factor(0.876, 1.0), 0.1)


def test_parent_total_rows_are_not_leaves():
    df = pd.DataFrame({
        "technology": ["Biogas", "Biogas", "Renewable hydropower"],
        "sub_tech": ["Biogas", "Landfill gas", "Renewable hydropower"],
    })
    assert C.renewable_leaf_mask(df).tolist() == [False, True, True]


def test_offgrid_master_is_renewable_and_matches_authoritative_panel():
    panel = pd.read_parquet(ROOT / "data" / "processed" /
                            "offgrid_renewable_capacity_panel.parquet")
    master = pd.read_parquet(ROOT / "data" / "processed" / "offgrid_master.parquet")
    assert set(panel["energy_scope"]) == {"renewable"}
    assert set(panel["grid_scope"]) == {"off_grid"}
    assert set(panel["stock_type"]) == {"reported_gross"}
    assert set(panel["source_vintage"]) == {"IRENA Off-grid Renewable Energy Statistics 2024"}
    assert panel["capacity_mw"].notna().all()
    assert (panel["capacity_mw"] >= 0).all()
    assert panel["included_in_total"].all()
    assert not panel["technology_leaf"].isin(C.RENEWABLE_PARENT_TOTAL_ROWS).any()
    assert np.isclose(panel.loc[panel["year"] == 2023, "capacity_mw"].sum(),
                      11143.169341147259)
    summed = panel.groupby(["iso3", "year"])["capacity_mw"].sum()
    got = master.set_index(["iso3", "year"])["offgrid_renewable_capacity_mw"]
    assert np.allclose(summed.sort_index(), got.sort_index(), equal_nan=True)


def test_sdg7_output_separates_total_and_offgrid_and_has_hierarchical_sigma():
    d = pd.read_csv(ROOT / "tables" / "sdg7_b1_with_ci.csv")
    assert "total_renewable_capacity_w_per_capita" in d.columns
    assert "offgrid_renewable_capacity_w_per_capita" in d.columns
    assert "sigma_country_used" in d.columns
    assert "sigma_region_common" in d.columns
    assert "sigma_vintage_common" in d.columns
    assert (d["sigma_country_used"] > 0).all()
    assert (d["sigma_region_common"] > 0).all()
    assert (d["sigma_vintage_common"] > 0).all()


def test_claim_register_uses_current_revision_metric():
    claims = pd.read_csv(ROOT / "tables" / "claim_register.csv")
    row = claims.loc[claims["id"] == "C13"].iloc[0]
    assert "0.566" in row["evidence"]
    assert "0.575" in row["evidence"]
    assert "0.670" not in row["evidence"]


def test_pairwise_ranking_outputs_cover_top5():
    pairs = pd.read_csv(ROOT / "tables" / "sdg7_pairwise_rank_comparisons.csv")
    top5 = pd.read_csv(ROOT / "tables" / "sdg7_top5_pairwise_comparisons.csv")
    assert len(top5) == 10
    assert {"ci_low", "ci_high", "distinguishable_at_95"} <= set(pairs.columns)


def test_offgrid_share_scope_mismatch_is_not_silently_capped():
    ladder = pd.read_csv(ROOT / "tables" / "conceptual_ladder.csv")
    assert ladder["offgrid_share"].dropna().le(1.0 + 1e-12).all()
    mismatch = ladder["offgrid_share_raw"] > 1.0
    assert ladder.loc[mismatch, "offgrid_share"].isna().all()
    assert ladder.loc[mismatch, "offgrid_share_status"].eq("scope_mismatch").all()


def test_download_cache_requires_matching_hash(tmp_path):
    import importlib.util
    import hashlib

    spec = importlib.util.spec_from_file_location("download_mod", ROOT / "src" / "01_download.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    path = tmp_path / "sample.csv"
    path.write_text("Entity,Code,Year\nKenya,KEN,2020\n", encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert mod._cache_ok(path, {"sha256": digest})
    assert not mod._cache_ok(path, {"sha256": "0" * 64})
