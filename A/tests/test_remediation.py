# -*- coding: utf-8 -*-
"""Hard regression tests for Project A remediation."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import common as C
import uncertainty as U


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundled_owid_archive_is_verified_and_extractable():
    archive = ROOT / "data" / "external" / "owid-datasets.tar.gz"
    extracted = ROOT / "data" / "external" / "owid-extract" / "owid-datasets-master" / "datasets"
    assert archive.exists() and archive.stat().st_size > 1_000_000
    if extracted.exists():
        assert any(extracted.iterdir())
    else:
        # The extracted tree is regenerable; on a fresh checkout, verify the
        # archive is extractable into a scratch directory instead.
        import tarfile
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            with tarfile.open(archive, "r:gz") as tf:
                tf.extractall(td)  # noqa: S202 - fixed, SHA-256-verified archive
            inner = Path(td) / "owid-datasets-master" / "datasets"
            assert inner.exists() and any(inner.iterdir())
    ledger = json.loads((ROOT / "data" / "raw" / "_SOURCES.json").read_text(encoding="utf-8"))
    record = next(row for row in ledger["sources"]
                  if row["fname"] == "external/owid-datasets.tar.gz")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert record["sha256"] == digest
    assert record["bytes"] == archive.stat().st_size


def test_makefile_script_order_matches_run_all_stages():
    import run_all

    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    scripts = re.findall(r"\$\(PYTHON\)\s+(src/[^\s]+\.py)", makefile)
    expected = [script for _, script in run_all.STAGES if script is not None]
    assert scripts == expected
    capacity = expected.index("src/06_capacity_value.py")
    sdg7 = expected.index("src/08_sdg7_ladder.py")
    assert capacity < sdg7


def test_generic_irena_reads_are_limited_to_declared_scopes():
    allowed = {
        "common.py", "02_clean.py", "03_validate.py", "04_reconcile.py", "07_revision_meta.py",
        "08_sdg7_ladder.py", "13_b_integration.py", "16_revision_forecast.py",
        "22_public_flows.py",
    }
    offenders = []
    for path in (ROOT / "src").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name not in allowed and (
                "irena_2024_clean.parquet" in text or "GENERIC_IRENA_FILENAME" in text):
            offenders.append((path.name, 0))
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "read_parquet":
                continue
            for arg in node.args:
                if isinstance(arg, ast.Constant) and "irena_2024_clean.parquet" in str(arg.value):
                    if path.name not in allowed:
                        offenders.append((path.name, node.lineno))
    assert offenders == []


def test_shared_shocks_have_expected_covariance_and_ids():
    rows = []
    for region in ("R1", "R2"):
        for year in (2021, 2022):
            for country in ("A", "B"):
                rows.append({
                    "iso3": f"{region}{country}",
                    "region": region,
                    "year": year,
                    "source_vintage": "V1",
                    "off_cap_used": 100.0,
                    "sigma_country_used": 0.10,
                    "pop": 1_000_000.0,
                })
    sim = U.simulate_offgrid(
        pd.DataFrame(rows), n_draws=2000, seed=77,
        region_sigma=0.04, vintage_sigma=0.02,
        ranking_year=2021, return_draws=True,
    )
    draws = sim.capacity_draws
    assert draws is not None
    same_region = np.cov(draws[0], draws[1], ddof=1)[0, 1]
    cross_region = np.cov(draws[0], draws[2], ddof=1)[0, 1]
    cross_year = np.cov(draws[0], draws[4], ddof=1)[0, 1]
    assert same_region > 0
    assert cross_region > 0
    assert cross_year > 0

    long = sim.ranking_draws
    assert long is not None
    same_key = long[long["region_year_vintage_shock_id"] == "region_year_vintage:R1|2021|V1"]
    assert same_key.groupby("draw_id")["log_region_year_vintage_shock"].nunique().eq(1).all()
    assert long.groupby("draw_id")["log_vintage_common_shock"].nunique().eq(1).all()
    assert set(sim.table["country_shock_id"]) == {
        "country:R1A", "country:R1B", "country:R2A", "country:R2B"}


def test_synthetic_truth_coverage_and_covariance_are_hard_checked():
    coverage, diagnostics = U.synthetic_truth_coverage(
        n_regions=4, n_countries=6, n_years=4, n_vintages=4,
        n_draws=1200, seed=1234,
    )
    rates = coverage.groupby("level")["covered"].mean()
    assert 0.85 <= rates["country"] <= 0.995
    assert 0.80 <= rates["region_year_vintage"] <= 1.0
    assert rates["vintage"] >= 0.50
    assert diagnostics["mean_within_region_year_vintage_covariance_mw2"] > 0
    assert diagnostics["mean_cross_year_same_country_vintage_covariance_mw2"] > 0
    assert diagnostics["mean_cross_region_same_year_vintage_covariance_mw2"] > 0
    assert diagnostics["independent_country_error_covariance_assumption"] == 0.0


def test_generated_covariance_and_backtest_outputs():
    mc = pd.read_csv(ROOT / "tables" / "sdg7_b1_with_ci.csv")
    assert {"country_shock_id", "region_year_vintage_shock_id",
            "vintage_common_shock_id", "source_vintage"} <= set(mc.columns)
    assert mc["region_year_vintage_shock_id"].notna().all()

    global_summary = pd.read_csv(ROOT / "tables" / "global_covariance_summary.csv")
    assert {"country_variance_contribution_mw2",
            "region_year_vintage_variance_contribution_mw2",
            "vintage_common_variance_contribution_mw2"} <= set(global_summary.columns)
    assert global_summary["region_year_vintage_variance_contribution_mw2"].gt(0).all()
    assert global_summary["vintage_common_variance_contribution_mw2"].gt(0).all()

    for name in ("imputation_masking_summary.csv", "fusion_masking_summary.csv"):
        summary = pd.read_csv(ROOT / "tables" / name)
        assert len(summary) > 0
        assert summary["n"].gt(0).all()
        assert np.isfinite(summary[["mae", "rmse", "mape", "bias_pct"]]).all().all()
    payload = json.loads((ROOT / "data" / "processed" / "masking_backtest.json").read_text(encoding="utf-8"))
    assert payload["external_calibration"] is False


def test_ranking_pairs_reuse_saved_draws_and_report_covariance():
    draws = pd.read_parquet(ROOT / "data" / "processed" / "sdg7_offgrid_mc_draws_2022.parquet")
    pairs = pd.read_csv(ROOT / "tables" / "sdg7_pairwise_covariance.csv")
    assert len(pairs) > 0
    assert {"covariance_w2", "correlation", "variance_difference_w2",
            "region_year_vintage_shock_id_a", "vintage_common_shock_id_b"} <= set(pairs.columns)
    row = pairs.iloc[0]
    a = draws[draws["iso3"] == row["iso3_a"]].sort_values("draw_id")[
        "offgrid_renewable_capacity_w_per_capita"].to_numpy()
    b = draws[draws["iso3"] == row["iso3_b"]].sort_values("draw_id")[
        "offgrid_renewable_capacity_w_per_capita"].to_numpy()
    expected_cov = np.cov(a, b, ddof=1)[0, 1]
    expected_var_diff = np.var(a, ddof=1) + np.var(b, ddof=1) - 2 * expected_cov
    assert np.isclose(row["covariance_w2"], expected_cov)
    assert np.isclose(row["variance_difference_w2"], expected_var_diff)


def test_revision_2024_capacity_scope_is_canonical_panel():
    cells = pd.read_csv(ROOT / "tables" / "revision_cells.csv")
    assert cells["capacity_scope_2024"].eq(C.OFFGRID_PANEL_SCOPE).all()
    assert cells["capacity_scope_2021"].eq("generic_irena_2021_cross_vintage_comparator").all()
    panel = C.load_offgrid_panel()
    expected = panel.groupby(["iso3", "year", "tech_family"])["capacity_mw"].sum()
    sample = cells.head(25)
    for row in sample.itertuples():
        key = (row.iso3, int(row.year), row.tech_family)
        assert np.isclose(row.cap_2024, expected.get(key, 0.0))
