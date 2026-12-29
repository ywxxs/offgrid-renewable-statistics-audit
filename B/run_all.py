"""Windows-friendly equivalent of ``make all`` with full artefact verification.

Usage::

    python run_all.py            # full pipeline (idempotent, hash-verified cache)
    python run_all.py --force    # re-download every raw source first
    python run_all.py --test     # run pipeline + unit tests
    python run_all.py --verify-only  # check the complete declared artefact list
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [
    "src/01_download.py",
    "src/02_clean.py",
    "src/03_analyze.py",
    "src/claim_c2_falsification.py",
    "src/claim_c6_sensitivity.py",
    "src/04_visualize.py",
    "src/llm_summary.py",
]

RAW_FILES = [
    "electricity-prod-source-stacked.csv",
    "installed-solar-pv-capacity.csv",
    "cumulative-installed-wind-energy-capacity-gigawatts.csv",
    "installed-geothermal-capacity.csv",
    "population.csv",
    "electricity-mix.csv",
    "share-elec-by-source.csv",
    "solar-pv-prices-vs-cumulative-capacity.csv",
    "wb_population.csv",
]
PROCESSED_FILES = [
    "generation_long.csv", "generation_long.parquet",
    "capacity_long.csv", "capacity_long.parquet",
    "population_long.csv", "population_long.parquet",
    "aggregates_long.csv", "aggregates_long.parquet",
    "cross_source_regions.csv", "cross_source_regions.parquet",
    "_clean_log.json",
]
TABLE_FILES = [
    "world_renewable_generation_summary.csv",
    "global_summary.json",
    "layer1_type_range_flags_generation.csv",
    "layer1_type_range_flags_capacity.csv",
    "layer2_coverage_matrix.csv",
    "implied_capacity_factors.csv",
    "layer4_physical_flags.csv",
    "layer5_stock_flags.csv",
    "vintage_completeness.csv",
    "benford_forensics.csv",
    "validation_flags_all.csv",
    "constraint_generation_balance.csv",
    "reconciliation_generation_sources.csv",
    "reconciliation_generation_overview.csv",
    "independence_audit.json",
    "reconciliation_population.csv",
    "population_cross_source_sigma.csv",
    "population_independence_audit.json",
    "population_fused.csv",
    "volatility_capacity.csv",
    "volatility_generation.csv",
    "volatility_regional.csv",
    "dqi_scores.csv",
    "dqi_pca_diagnostic.json",
    "uncertainty_assumptions.json",
    "percapita_capacity_with_ci.csv",
    "ranking_pairwise_comparisons.csv",
    "top5_rank_conclusion.json",
    "percapita_world_ci_series.csv",
    "uncertainty_sensitivity.csv",
    "regional_capacity_2024.csv",
    "_analysis_log.json",
    "claim_c2_test_results.csv",
    "claim_c2_violations.csv",
    "claim_c2_verdict.json",
    "claim_c6_envelope_sensitivity.csv",
    "claim_c6_verdict.json",
]
FIGURE_STEMS = [
    "fig1_global_generation_stacked",
    "fig2_top15_capacity_2024",
    "fig3_capacity_vs_generation",
    "fig4_cross_source_reconciliation",
    "fig5_volatility_profile",
    "fig6_percapita_ranking_with_ci",
    "fig7_dqi_distribution",
    "fig8_solar_learning_curve",
    "fig9_world_percapita_ci_series",
]
EXPECTED_RAW = ["data/raw/_SOURCES.json"] + [
    f"data/raw/{name}" for name in RAW_FILES
]
EXPECTED_DERIVED = (
    [f"data/processed/{name}" for name in PROCESSED_FILES]
    + [f"tables/{name}" for name in TABLE_FILES]
    + [f"figures/{stem}.{ext}" for stem in FIGURE_STEMS
       for ext in ("png", "svg")]
    + ["figures/_captions.json", "docs/AI_SUMMARY.md"]
)
EXPECTED = EXPECTED_RAW + EXPECTED_DERIVED


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"[run_all] stage failed: {' '.join(cmd)} (exit {r.returncode})")


def verify_artefacts(root: Path = ROOT,
                     newer_than_ns: int | None = None) -> tuple[list[str], list[str]]:
    """Return missing and stale declared artefacts.

    Raw files may be legitimately reused from a hash-verified cache.  Derived
    files must be rewritten by the current run, preventing an old output from
    masking a stage that silently failed to produce its declared product.
    """
    missing = [p for p in EXPECTED if not (root / p).exists()]
    stale = []
    if newer_than_ns is not None:
        for rel in EXPECTED_DERIVED:
            path = root / rel
            if path.exists() and path.stat().st_mtime_ns < newer_than_ns:
                stale.append(rel)
    return missing, stale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true",
                    help="re-download every raw source even if its cache is valid")
    ap.add_argument("--test", action="store_true",
                    help="run the unit test suite afterwards")
    ap.add_argument("--verify-only", action="store_true",
                    help="verify all declared artefacts without running stages")
    args = ap.parse_args()

    if args.verify_only:
        missing, _ = verify_artefacts()
        if missing:
            sys.exit(f"[run_all] missing artefacts: {missing}")
        print(f"[run_all] OK: all {len(EXPECTED)} declared artefacts exist")
        return

    started_ns = time.time_ns()
    for stage in STAGES:
        cmd = [sys.executable, stage]
        if stage.endswith("01_download.py") and args.force:
            cmd.append("--force")
        run(cmd)
    if args.test:
        run([sys.executable, "-m", "pytest", "tests/", "-q"])

    missing, stale = verify_artefacts(newer_than_ns=started_ns)
    if missing:
        sys.exit(f"[run_all] missing artefacts: {missing}")
    if stale:
        sys.exit(f"[run_all] stale artefacts not rewritten this run: {stale}")
    n_tables = len(list((ROOT / "tables").glob("*.csv")))
    n_figures = len(list((ROOT / "figures").glob("*.png")))
    print(f"\n[run_all] OK: all {len(EXPECTED)} declared artefacts verified "
          f"({len(EXPECTED_RAW)} raw, {len(EXPECTED_DERIVED)} derived); "
          f"{n_tables} result tables, {n_figures} figures (png+svg each).")


if __name__ == "__main__":
    main()
