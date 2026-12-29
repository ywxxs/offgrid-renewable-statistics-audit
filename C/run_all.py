"""run_all.py — Python driver equivalent to ``make all``.

Usage: python run_all.py [--stage data|models|figures|docs|test]
"""

from __future__ import annotations

import subprocess
import sys
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parent
PY = sys.executable

STAGES = {
    "data": ["01_download.py", "02_clean.py", "03_indicators.py",
             "07_llm_extract.py", "08_meta_science.py", "09_physical.py",
             "10_nightlights.py", "18_extraction_errors.py"],
    "models": ["04_predict.py", "05_anomaly.py", "06_storage.py",
               "11_causal.py", "12_sdg7_sprint.py", "16_anomaly_fusion.py",
               "17_storage_uncertainty.py", "19_revision_early_warning.py",
               "20_causal_sprint.py", "22_stock_flow.py", "23_scope_rebase.py",
               "24_application_sectors.py", "25_mse_undercount.py",
               "26_mint_reconciliation.py", "27_beneficiaries_frontier.py",
               "28_thermal_biogas.py", "29_convergence_theil.py",
               "30_bass_diffusion.py", "31_scm_policy.py", "32_tune_models.py",
               "33_reliable_capacity.py", "34_viirs_validation.py",
               "35_technology_sensitivity.py", "36_vintage_sigma.py",
               "37_active_pathway.py", "38_viirs_subnational.py",
               "39_capacity_factor.py"],
    "figures": ["13_visualize.py", "21_evidence_chain.py"],
    "docs": ["14_report.py"],
}

EXPECTED_PROCESSED = [
    "data/processed/offgrid_renewable_capacity_panel.parquet",
    "data/processed/offgrid_renewable_capacity_panel.parquet.json",
    "data/processed/offgrid_renewable_beneficiaries_panel.parquet",
    "data/processed/offgrid_renewable_beneficiaries_panel.parquet.json",
    "data/processed/total_renewable_capacity_panel.parquet",
    "data/processed/total_renewable_capacity_panel.parquet.json",
    "data/processed/country_year_master.parquet",
    "data/processed/country_year_master.parquet.json",
    "data/processed/country_year_capacity_imputed.parquet",
]
EXPECTED_TABLES = [
    "anomaly_calibration.csv", "anomaly_detector_evaluation.csv",
    "anomaly_fit_windows.csv", "anomaly_probabilities.csv",
    "anomaly_scores_detail.csv", "association_heterogeneity.csv",
    "active_capacity_partial_identification.csv", "active_capacity_summary.json",
    "association_panel.csv", "association_partial_linear_result.csv",
    "association_scenario_decomposition.csv", "association_scenario_lever_by_country.csv",
    "association_scenario_pathway.csv", "association_two_period_result.csv",
    "backtest_anomaly_suppression.csv", "backtest_by_country_model.csv",
    "breakeven_by_diesel_scenario.csv", "breakeven_by_pv_cost.csv",
    "breakeven_carbon_overlay.csv", "breakeven_crossover.csv",
    "claimed_offgrid_growth_vs_survey_access_change.csv",
    "claimed_vs_survey_correlation.csv", "conditional_storage_scenarios.csv",
    "conditional_storage_summary.csv", "conformal_calibration.csv",
    "conformal_coverage.csv", "data_quality_flags_raw.csv", "dqi_scores.csv",
    "dqi_v2.csv", "forecast_model_selection.json", "forecast_to_2030.csv",
    "historical_cagr.csv", "imputation_holdout_evaluation.csv",
    "imputed_with_uncertainty.csv", "irradiance_adjusted_energy_index.csv",
    "island_microgrid_milp.csv", "lcoe_breakeven_vs_diesel.csv",
    "llm_extractor_evaluation.csv", "model_accuracy_by_horizon.csv",
    "model_accuracy_summary.csv", "offgrid_capacity_coverage_by_year.csv",
    "pdf_error_catalogue.csv", "pdf_extraction_confusion.csv",
    "pdf_extractor_unresolved_labels.csv", "pdf_extract_2021.csv",
    "pdf_extract_2022.csv", "pdf_extract_2023.csv", "pdf_extract_2024.csv",
    "physical_impossible_flags.csv",
    "renewable_capacity_per_capita.csv", "reliable_capacity_summary.csv",
    "reliable_capacity_hourly.parquet", "reliable_capacity_assumptions.json",
    "reporting_discontinuation_events.csv",
    "revision_dataset_vintages.csv", "revision_early_warning.csv",
    "revision_early_warning_metrics.csv", "revision_global_summary.csv",
    "revision_meta_science_panel.csv", "revision_meta_science_tests.csv",
    "revision_rates.csv", "revision_rupture_stats.csv", "revision_sigma_by_country.csv",
    "sdg7_sprint_global_pathway.csv", "sdg7_sprint_scenarios.csv",
    "sdg_access_association_by_region.csv", "storage_demand_by_tech_region.csv",
    "storage_lcoe_comparison.csv", "storage_pathway_map.csv", "tune_arima_order.csv",
    "tune_bass_multistart.csv", "tune_early_warning.csv", "tune_isolation_forest.csv",
    "volatility_index.csv", "application_sector_country_2023.csv",
    "application_sector_summary.json", "application_sector_world_year.csv",
    "sector_growth_decomposition.csv", "stock_flow_summary.json",
    "stock_flow_country_year.csv", "stock_flow_tech_family.csv",
    "data_audit_reconciliation.csv", "scope_audit_pathway.csv",
    "scope_rebase_summary.json", "mse_capture_histories.csv",
    "mse_region_estimates.csv", "mse_partial_identification.csv", "mse_summary.json",
    "mint_base_vs_reconciled.csv",
    "technology_loo_country_2023.csv", "technology_loo_ranking.csv",
    "technology_loo_active_capacity.csv", "technology_loo_forecast.csv",
    "technology_sensitivity_summary.json",
    "vintage_sigma_empirical.csv", "vintage_sigma_summary.json",
    "mint_summary.json", "beneficiaries_frontier_country_year.csv",
    "beneficiaries_frontier_decomposition.csv", "beneficiaries_frontier_summary.json",
    "thermal_biogas_country_2023.csv", "thermal_biogas_summary.json",
    "thermal_biogas_world_year.csv", "convergence_summary.json",
    "convergence_beta.csv", "convergence_sigma.csv", "theil_decomposition.csv",
    "bass_parameters.csv", "bass_summary.json", "scm_bangladesh.csv", "scm_summary.json",
    "viirs_zonal_stats.csv", "viirs_validation_panel.csv", "viirs_validation_summary.json",
    "active_pathway_country_year.csv", "active_pathway_summary.json",
    "viirs_subnational_admin1.csv", "viirs_subnational_summary.json",
    "offgrid_capacity_factor_country_year.csv",
    "offgrid_capacity_factor_summary.json",
    "_NOTES.json",
]
FIGURE_STEMS = [
    "fig01_capacity_evolution", "fig02_model_accuracy", "fig03_forecast_2030",
    "fig04_anomaly_detectors", "fig05_revision_sigma", "fig06_revision_vs_gdp",
    "fig07_dqi_map", "fig08_sdg7_b1_ci", "fig09_storage_pathway",
    "fig10_breakeven_diesel", "fig11_storage_demand", "fig12_claimed_vs_observed",
    "fig13_nameplate_vs_energy_index", "fig14_sdg7_sprint", "fig15_physical",
    "fig16_imputation", "fig_evidence_chain", "fig24_stock_flow_world",
    "fig25_stock_gap_by_family", "fig26_top_gap_countries",
    "fig27_sector_stacked_world", "fig28_productive_share_countries",
    "fig29_health_education_ranking", "fig30_mse_undercount", "fig31_mint_coherence",
    "fig32_beneficiaries_frontier", "fig33_cooking_beneficiaries",
    "fig34_convergence_theil", "fig35_bass_diffusion", "fig36_scm_bangladesh",
    "fig37_reliable_capacity", "fig38_viirs_validation",
    "fig39_biofuels_sensitivity", "fig40_active_pathway", "fig41_viirs_subnational",
]
EXPECTED = (
    EXPECTED_PROCESSED
    + [f"tables/{name}" for name in EXPECTED_TABLES]
    + [f"figures/{stem}.{ext}" for stem in FIGURE_STEMS for ext in ("png", "svg")]
    + ["data/raw/viirs_sources.json", "figures/_CAPTIONS.json",
       "docs/RESULTS.md", "docs/EVIDENCE_CHAIN.md"]
)


def verify_artefacts(newer_than_ns: int | None = None) -> bool:
    missing = [name for name in EXPECTED if not (ROOT / name).exists()]
    stale = []
    if newer_than_ns is not None:
        stale = [name for name in EXPECTED
                 if (ROOT / name).exists()
                 and (ROOT / name).stat().st_mtime_ns < newer_than_ns]
    if missing or stale:
        if missing:
            print("[run_all] missing artefacts: " + ", ".join(missing))
        if stale:
            print("[run_all] stale artefacts: " + ", ".join(stale))
        return False
    print(f"[run_all] verified {len(EXPECTED)} declared artefacts")
    return True


def run(script: str) -> bool:
    path = ROOT / "src" / script
    print(f"\n=== {script} ===", flush=True)
    result = subprocess.run([PY, str(path)], cwd=ROOT, text=True)
    return result.returncode == 0


def main() -> int:
    if "--verify-only" in sys.argv[1:]:
        return 0 if verify_artefacts() else 1
    started_ns = time.time_ns()
    only = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--stage" else None
    if only == "test":
        scripts = []
    else:
        stages = [only] if only else list(STAGES)
        if only and only not in STAGES:
            print(f"unknown stage {only}; choose from {list(STAGES) + ['test']}")
            return 2
        scripts = [s for stage in stages for s in STAGES[stage]]
    for script in scripts:
        if not run(script):
            print(f"FAILED at {script}")
            return 1
    if not only and not verify_artefacts(newer_than_ns=started_ns):
        return 1
    if not only or only in ("docs", "test"):
        tests = subprocess.run([PY, "-m", "pytest", "tests/", "-q"], cwd=ROOT, text=True)
        if tests.returncode != 0:
            return 1
    print("\n=== numerical/scientific status ===", flush=True)
    status = subprocess.run([PY, str(ROOT / "src" / "15_status.py")], cwd=ROOT, text=True)
    return 0 if status.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
