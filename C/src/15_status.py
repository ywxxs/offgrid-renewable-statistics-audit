"""15_status.py — numerical and scientific-invariant acceptance checks."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from common import (
    DOCS,
    FIG,
    ROOT,
    TAB,
    UPSTREAM_AUTHORITY,
    file_sha256,
    load_authoritative_beneficiaries,
    load_authoritative_capacity,
    log,
)


def _assert(condition, message):
    """Assert with a clear message; used by the status checks."""
    if not condition:
        raise AssertionError(message)


def check_authority():
    """Check the authoritative panel scope, uniqueness and checksums."""
    cap = load_authoritative_capacity()
    ben = load_authoritative_beneficiaries()
    _assert(cap["data_type"].eq("ELECCAP").all(), "non-ELECCAP capacity row")
    _assert(cap["energy_scope"].eq("renewable").all(), "non-renewable capacity row")
    _assert(cap["grid_scope"].eq("off_grid").all(), "non-off-grid capacity row")
    _assert(cap["supply_scope"].eq("offgrid").all(), "non-off-grid capacity row")
    _assert(cap["stock_type"].eq("reported_gross").all(), "non-reported-gross capacity row")
    _assert(cap["source_vintage"].eq("IRENA Off-grid Renewable Energy Statistics 2024").all(),
            "source vintage mismatch")
    _assert(cap["included_in_total"].all(), "capacity row excluded from authoritative total")
    _assert(cap["technology_leaf"].eq(cap["technology"]).all(), "technology leaf mismatch")
    _assert(cap["is_leaf"].all(), "parent/child row in authority")
    _assert(not cap.duplicated(["iso3", "year", "technology"]).any(), "duplicate capacity key")
    _assert((cap["capacity_mw"] >= 0).all(), "negative capacity")
    _assert(ben["data_type"].eq("ELECACC").all(), "non-ELECACC beneficiary row")
    total = float(cap[cap["year"] == 2023]["capacity_mw"].sum())
    _assert(abs(total - 11143.169341147257) < 0.2,
            f"2023 authoritative total drifted: {total}")
    sidecar = json.loads((ROOT / "data" / "processed" /
                          "offgrid_renewable_capacity_panel.parquet.json").read_text(encoding="utf-8"))
    _assert(sidecar.get("upstream_sha256") == file_sha256(UPSTREAM_AUTHORITY),
            "C capacity view is not bound to the current A authority hash")
    _assert(sidecar.get("source") == "A/data/processed/offgrid_renewable_capacity_panel.parquet",
            "C capacity view does not declare A as its physical source")
    _assert(sidecar.get("upstream_path") == "../A/data/processed/offgrid_renewable_capacity_panel.parquet",
            "C upstream path is not repository-relative")
    upstream = pd.read_parquet(UPSTREAM_AUTHORITY)
    merged = cap.merge(upstream, left_on=["iso3", "year", "technology_leaf"],
                       right_on=["iso3", "year", "technology_leaf"],
                       how="outer", suffixes=("_c", "_a"), indicator=True)
    _assert(merged["_merge"].eq("both").all(), "C and A authority keys differ")
    _assert(np.allclose(merged["capacity_mw_c"], merged["capacity_mw_a"],
                        rtol=0, atol=1e-12), "C capacity values differ from A authority")
    ben_total = float(ben[ben["year"] == 2023]["beneficiaries_thousand"].sum())
    _assert(abs(ben_total - 155038.0) < 5.0, f"ELECACC total drifted: {ben_total}")
    return f"2023={total:.1f} MW; ELECACC={ben_total:.1f} thousand"


def check_sdg_units():
    """Check the per-capita SDG 7.b.1 units."""
    df = pd.read_csv(TAB / "renewable_capacity_per_capita.csv")
    for prefix, capacity_col in [("offgrid_renewable_capacity", "capacity_mw"),
                                 ("total_renewable_capacity", "total_capacity_mw")]:
        col = f"{prefix}_w_per_capita"
        _assert(col in df.columns, f"missing explicit metric {col}")
        sub = df.dropna(subset=[col, capacity_col, "population"])
        expected = sub[capacity_col] * 1e6 / sub["population"]
        _assert(np.allclose(sub[col], expected, rtol=1e-10, atol=1e-10),
                f"MW/person -> W/person conversion is not 1e6 for {prefix}")
    _assert("total_renewable_capacity_w_per_capita" in df.columns,
            "total and off-grid renewable metrics are not separated")
    return "explicit total/off-grid metrics; 1e6 conversion verified"


def check_temporal_contract():
    """Check the forecasting temporal contract (no leakage)."""
    df = pd.read_csv(TAB / "backtest_by_country_model.csv")
    _assert((df["train_last_year"] < df["forecast_first_year"]).all(),
            "training target is not strictly before forecast period")
    _assert((df["forecast_first_year"] == df["origin"] + 1).all(), "forecast origin mismatch")
    _assert(df["input_sha256"].notna().all() and df["input_sha256"].str.len().eq(64).all(),
            "missing origin input hash")
    return f"{len(df)} scores across {df['origin'].nunique()} origins"


def check_model_selection():
    """Check the model-selection rule artefact."""
    selection = json.loads((TAB / "forecast_model_selection.json").read_text(encoding="utf-8"))
    forecast = pd.read_csv(TAB / "forecast_to_2030.csv")
    if selection["tft_status"] != "selected":
        _assert(not any(m.startswith("tft") for m in selection["headline_models"]),
                "excluded TFT remains in headline model set")
        _assert(not forecast["model_set"].str.contains("tft").any(),
                "excluded TFT remains in production forecast")
    return f"TFT={selection['tft_status']}; models={selection['headline_models']}"


def check_storage_physics():
    """Check the storage physics (round-trip efficiency as a product)."""
    lcos = pd.read_csv(TAB / "storage_lcoe_comparison.csv")
    _assert(np.allclose(lcos["rte"], lcos["charge_efficiency"] * lcos["discharge_efficiency"]),
            "RTE is not charge efficiency times discharge efficiency")
    milp = pd.read_csv(TAB / "island_microgrid_milp.csv")
    _assert(milp["soc_min_kwh"].min() >= -1e-6, "negative SOC")
    _assert(milp["soc_capacity_violation_max_kwh"].max() < 1e-5, "SOC exceeds battery capacity")
    _assert(milp["energy_balance_max_abs_kwh"].max() < 1e-4, "energy balance residual too large")
    _assert(milp["soc_recursion_max_abs_kwh"].max() < 1e-4, "SOC recursion residual too large")
    _assert(milp["LPSP"].max() <= 0.02 + 1e-8, "LPSP constraint violated")
    return f"max balance={milp['energy_balance_max_abs_kwh'].max():.2e}; min SOC={milp['soc_min_kwh'].min():.2e}"


def check_active_capacity_partial_identification():
    """Check the functioning-capacity partial-identification flags."""
    summary = json.loads((TAB / "active_capacity_summary.json").read_text(encoding="utf-8"))
    world = summary["world"]
    _assert(summary["parameter_status"] == "not_externally_identified",
            "active-capacity parameters overclaimed as externally identified")
    _assert(world["functioning_lower_mw"] <= world["reported_mw"] <= world["functioning_upper_mw"],
            "active-capacity bounds do not contain reported stock")
    _assert(summary["simulation_recovery"]["coverage_rate"] >= 0.95,
            "active-capacity simulation recovery coverage too low")
    return (f"conditional bounds {world['functioning_lower_mw']/1000:.3f}-"
            f"{world['functioning_upper_mw']/1000:.3f} GW; not externally calibrated")


def check_conformal_forecasting():
    """Check the conformal calibration artefacts."""
    calibration = pd.read_csv(TAB / "conformal_calibration.csv")
    coverage = pd.read_csv(TAB / "conformal_coverage.csv")
    forecast = pd.read_csv(TAB / "forecast_to_2030.csv")
    _assert(calibration["temporal_contract_ok"].all(), "conformal calibration uses future origins")
    _assert((calibration["max_calibration_origin"].isna() |
             (calibration["max_calibration_origin"] < calibration["target_origin"])).all(),
            "conformal calibration origin is not strictly earlier")
    _assert(coverage["coverage"].between(0, 1).all(), "invalid conformal coverage")
    _assert(np.isfinite(forecast[["conformal_low_2030", "conformal_high_2030"]]).all().all(),
            "non-finite conformal forecast interval")
    _assert((forecast["conformal_low_2030"] <= forecast["fc_2030"]).all() and
            (forecast["fc_2030"] <= forecast["conformal_high_2030"]).all(),
            "conformal forecast interval does not contain point forecast")
    return (f"{len(coverage)} horizon/regime cells; "
            f"weighted coverage={coverage['n_covered'].sum()/coverage['n_scores'].sum():.1%}")


def check_mse_partial_identification():
    """Check the MSE undercount flags."""
    summary = json.loads((TAB / "mse_summary.json").read_text(encoding="utf-8"))
    pi = summary["partial_identification"]["pooled"]
    _assert(pi["bound_status"] == "conditional_partial_identification_over_dependence_range",
            "MSE partial-identification bounds not produced")
    _assert(np.isfinite(pi["n_population_lower"]) and np.isfinite(pi["n_population_upper"]),
            "MSE partial-identification bounds are not finite")
    _assert(pi["n_population_lower"] <= pi["n_population_upper"],
            "MSE partial-identification bounds are reversed")
    _assert(pi["n_population_lower"] >= pi["n_union"],
            "MSE population lower bound is below the observed union")
    return (f"conditional population {int(pi['n_population_lower'])}-"
            f"{int(pi['n_population_upper'])}; dependence-sensitive")


def check_reliable_capacity():
    """Check the reliable-capacity summary artefacts."""
    summary = pd.read_csv(TAB / "reliable_capacity_summary.csv")
    assumptions = json.loads((TAB / "reliable_capacity_assumptions.json").read_text(encoding="utf-8"))
    _assert(summary["reliability_target_met"].all(), "reliable-capacity target violated")
    _assert(summary["metric_status"].eq("scenario_resource_load_credit_not_empirical_national_elcc").all(),
            "reliable-capacity metric overclaimed")
    _assert(not assumptions["synthetic_fixture"]["all_countries_synthetic"],
            "reliable-capacity pipeline fell back to synthetic resource")
    _assert(not assumptions["synthetic_fixture"]["fallback_countries"],
            "reliable-capacity pipeline has synthetic fallback countries")
    _assert(assumptions["capacity_source"]["upstream_a_sha256"] == file_sha256(UPSTREAM_AUTHORITY),
            "reliable-capacity provenance is not bound to A authority")
    return f"{summary['iso3'].nunique()} countries; {len(summary)} scenarios; real cached resource"


def check_technology_sensitivity():
    """Check the leave-one-out technology sensitivity artefacts."""
    payload = json.loads(
        (TAB / "technology_sensitivity_summary.json").read_text(encoding="utf-8"))
    _assert(payload["module"] == "35_technology_sensitivity",
            "technology sensitivity summary missing")
    share = payload["biofuels_share_of_2023_world"]
    _assert(0.30 <= share <= 0.60,
            "biofuels share outside the audited dominance range")
    world_with = payload["world_2023_with_biofuels_mw"]
    world_without = payload["world_2023_without_biofuels_mw"]
    _assert(world_with > world_without > 0,
            "leave-one-out world totals are not ordered")
    metrics = {row["metric"]: row for row in payload["metric_sensitivity"]}
    _assert(metrics["functioning_lower_mw"]["without_biofuels"] <
            metrics["functioning_lower_mw"]["with_biofuels"],
            "active lower bound did not decrease without biofuels")
    _assert(metrics["forecast_2030_mw"]["without_biofuels"] <
            metrics["forecast_2030_mw"]["with_biofuels"],
            "2030 forecast did not decrease without biofuels")
    for metric, row in metrics.items():
        _assert(np.isfinite(row["with_biofuels"]) and
                np.isfinite(row["without_biofuels"]),
                f"non-finite sensitivity value for {metric}")
    _assert((FIG / "fig39_biofuels_sensitivity.png").exists(),
            "biofuels sensitivity figure missing")
    return (f"biofuels {share:.1%} of 2023 world; 2030 forecast "
            f"{metrics['forecast_2030_mw']['without_biofuels']:.0f} vs "
            f"{metrics['forecast_2030_mw']['with_biofuels']:.0f} MW")


def check_vintage_sigma():
    """Check the vintage-sigma artefacts."""
    payload = json.loads(
        (TAB / "vintage_sigma_summary.json").read_text(encoding="utf-8"))
    _assert(payload["module"] == "36_vintage_sigma",
            "vintage sigma summary missing")
    changed = payload["changed_share_by_pair"]
    _assert(len(changed) == 3 and all(0 <= value <= 1 for value in changed.values()),
            "vintage changed shares missing or out of range")
    sigma_changed = payload["pooled_median_robust_sigma_changed_cells"]
    _assert(np.isfinite(sigma_changed) and sigma_changed >= 0,
            "changed-cell vintage sigma not finite")
    _assert(payload["a_assumptions"]["vintage_common_log_sigma"] == 0.01,
            "A vintage-common assumption changed without updating this check")
    return (f"changed-cell sigma={sigma_changed:.3f}; changed shares "
            + ", ".join(f"{k.split('->')[-1]}={v:.0%}" for k, v in changed.items()))


def check_viirs_validation():
    """Check the VIIRS validation summary."""
    summary = json.loads((TAB / "viirs_validation_summary.json").read_text(encoding="utf-8"))
    zonal = pd.read_csv(TAB / "viirs_zonal_stats.csv")
    panel = pd.read_csv(TAB / "viirs_validation_panel.csv")
    _assert(summary["validation_status"] == "completed_real_raster",
            "VIIRS validation did not complete with verified real rasters")
    _assert(summary["ground_truth"] is False and summary["causal_identification"] is False,
            "VIIRS proxy overclaimed as truth or causal evidence")
    _assert(summary["independent_validation"] is False and
            summary["grid_offgrid_separable"] is False,
            "VIIRS validation boundary missing")
    years = summary["years"]
    _assert(len(years) >= 2 and len(set(years)) == len(years), "invalid VIIRS year pair")
    _assert(set(zonal["year"]) == set(years), "VIIRS zonal years do not match summary")
    _assert(not zonal.duplicated(["iso3", "year"]).any(), "duplicate VIIRS country-year")
    valid_radiance = zonal["ntl_area_weighted_mean"].dropna()
    _assert(len(valid_radiance) >= 100 and (valid_radiance >= 0).all(),
            "insufficient or invalid VIIRS country radiance statistics")
    _assert(int(panel["viirs_pair_complete"].sum()) >= 50,
            "insufficient complete VIIRS country pairs")
    records = summary["raster_metadata"]
    _assert(len(records) == len(years), "VIIRS raster metadata count mismatch")
    for record in records:
        _assert(record["cache_status"] in ("hit_verified", "downloaded_verified"),
                "VIIRS ZIP cache not hash-verified")
        _assert(record["raster_cache_status"] in ("hit_verified", "extracted_verified"),
                "VIIRS raster cache not hash-verified")
        _assert(record["bytes"] == record["expected_bytes"] and record["bytes"] > 0,
                "VIIRS downloaded byte count mismatch")
        _assert(record["sha256"] == record["expected_sha256"] and
                len(record["sha256"]) == 64, "VIIRS downloaded SHA-256 mismatch")
        _assert(record["raster_bytes"] > 0 and len(record["raster_sha256"]) == 64,
                "VIIRS extracted raster provenance incomplete")
    _assert((FIG / "fig38_viirs_validation.png").exists(), "VIIRS figure missing")
    _assert(all(not pathlib.Path(path).is_absolute()
                for path in summary["outputs"].values()),
            "VIIRS summary contains non-portable absolute output paths")
    source_meta = json.loads((ROOT / "data" / "raw" / "viirs_sources.json").read_text(encoding="utf-8"))
    _assert(len(source_meta["records"]) == len(years),
            "VIIRS source metadata count mismatch")
    _assert("D:\\" not in str(source_meta) and "C:\\" not in str(source_meta),
            "VIIRS source metadata contains non-portable absolute paths")
    return (f"{len(years)} verified years; {len(valid_radiance)} country-year statistics; "
            f"{int(panel['viirs_pair_complete'].sum())} complete pairs")


def check_bass_scm_stock():
    """Check the Bass and synthetic-control stock outputs."""
    cap = load_authoritative_capacity()
    solar_families = {"lights", "shs_mid", "shs_large", "minigrid", "pumps", "other_pv"}
    solar = cap[cap["family"].isin(solar_families)]
    stock = solar.groupby(["iso3", "year"])["capacity_mw"].sum()
    bass = pd.read_csv(TAB / "bass_parameters.csv")
    for _, row in bass.iterrows():
        expected = float(stock.loc[(row["iso3"], 2023)])
        _assert(abs(row["stock_2023_mw"] - expected) < 0.2,
                f"Bass stock was cumsummed again for {row['iso3']}")
    scm = pd.read_csv(TAB / "scm_bangladesh.csv")
    bangladesh = cap[cap["country"] == "Bangladesh"]
    expected = float(bangladesh[(bangladesh["year"] == 2023) &
                                bangladesh["family"].isin(solar_families)]["capacity_mw"].sum())
    actual = float(scm.loc[scm["year"] == 2023, "treated_mw"].iloc[0])
    _assert(abs(actual - expected) < 0.2, "SCM treated stock was cumsummed again")
    return "Bass/SCM use reported stock directly"


def check_scientific_boundaries():
    """Check the published non-claims list."""
    mse = json.loads((TAB / "mse_summary.json").read_text(encoding="utf-8"))
    _assert(mse["pooled"]["identification_status"] == "not_identified_same_reporting_system",
            "MSE claims identification from same-system lists")
    corr = pd.read_csv(TAB / "claimed_vs_survey_correlation.csv").iloc[0]
    _assert(bool(corr["independent_validation"]) is False, "survey comparison called independent validation")
    _assert(corr["viirs_status"] == "not_run_in_this_survey_comparison",
            "survey comparison VIIRS status misreported")
    _assert(corr["viirs_module"] == "34_viirs_validation.py",
            "survey comparison does not point to the real VIIRS module")
    assoc = pd.read_csv(TAB / "association_partial_linear_result.csv").iloc[0]
    _assert(assoc["se_method"] == "cross_fitted_influence_function_not_seed_sd",
            "association SE is not sampling-based")
    _assert("not_causal" in assoc["interpretation"], "association interpreted causally")
    return "MSE/VIIRS/association boundaries enforced"


def check_pipeline_consistency():
    """Check that run_all.py stages match the documented order."""
    spec = importlib.util.spec_from_file_location("run_all", ROOT / "run_all.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scripts = [s for stage in module.STAGES.values() for s in stage]
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    missing = [s for s in scripts if f"src/{s}" not in makefile]
    _assert(not missing, f"Makefile missing run_all stages: {missing}")
    for number in range(22, 35):
        _assert(any(s.startswith(f"{number:02d}_") for s in scripts), f"module {number} absent from run_all")
    return f"{len(scripts)} scripts aligned"


def validate_document_numbers() -> list[str]:
    """Return document/table inconsistencies; empty list means pass."""
    errors = []
    results = (DOCS / "RESULTS.md").read_text(encoding="utf-8") if (DOCS / "RESULTS.md").exists() else ""
    readme = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
    cap = load_authoritative_capacity()
    total = float(cap[cap["year"] == 2023]["capacity_mw"].sum())
    if f"{total:,.1f} MW" not in results:
        errors.append("RESULTS missing authoritative 2023 MW total")
    selection = json.loads((TAB / "forecast_model_selection.json").read_text(encoding="utf-8"))
    if selection["tft_status"] not in results:
        errors.append("RESULTS missing TFT status")
    for phrase in ["world first", "144/144", "causal advantage"]:
        if phrase.lower() in readme.lower():
            errors.append(f"README retains unsupported phrase: {phrase}")
    for old_name in ["offgrid_capacity_panel.parquet", "offgrid_beneficiaries_panel.parquet"]:
        if old_name in readme or old_name in results:
            errors.append(f"document retains superseded panel name: {old_name}")
    for phrase in ["144/144", "effective capacity", "effective off-grid solar capacity",
                   "SDG 7.b.1 (off-grid"]:
        if phrase.lower() in results.lower():
            errors.append(f"RESULTS retains misleading phrase: {phrase}")
    if "offgrid_renewable_capacity_panel.parquet" not in readme:
        errors.append("README missing canonical capacity panel name")
    notes = json.loads((TAB / "_NOTES.json").read_text(encoding="utf-8"))
    stale_notes = [name for name in notes if not (TAB / name).exists()]
    if stale_notes:
        errors.append("table notes retain deleted outputs: " + ", ".join(stale_notes))
    notes_text = " ".join(notes.values()).lower()
    for phrase in ["causal lever", "theta=0.059", "effective capacity"]:
        if phrase in notes_text:
            errors.append(f"table notes retain misleading phrase: {phrase}")
    if "34_viirs_validation.py" not in results:
        errors.append("RESULTS missing separate VIIRS module boundary")
    if (TAB / "reliable_capacity_summary.csv").exists() and \
            "Hourly resource-load reliable-capacity scenarios" not in results:
        errors.append("RESULTS missing reliable-capacity scenario section")
    if (TAB / "active_capacity_summary.json").exists() and \
            "Active-capacity partial identification" not in results:
        errors.append("RESULTS missing active-capacity partial-identification section")
    if (TAB / "conformal_coverage.csv").exists() and \
            "split-conformal" not in results:
        errors.append("RESULTS missing split-conformal coverage section")
    if (TAB / "viirs_validation_summary.json").exists() and \
            "VIIRS independent observational check" not in results:
        errors.append("RESULTS missing VIIRS observational-check section")
    if "not causal" not in results.lower():
        errors.append("RESULTS missing non-causal boundary")
    return errors


def check_documents():
    """Check the document-to-table number consistency."""
    errors = validate_document_numbers()
    _assert(not errors, "; ".join(errors))
    return "document numbers and non-claims match tables"


def check_active_pathway():
    """Check the 2030 pathway artefacts."""
    payload = json.loads(
        (TAB / "active_pathway_summary.json").read_text(encoding="utf-8"))
    _assert(payload["module"] == "37_active_pathway",
            "summary module tag mismatch")
    world = payload["world"]
    _assert(world["functioning_2030_regular_mw"] < world["gross_2030_mw"],
            "functioning must not exceed gross")
    _assert(world["functioning_2030_early_mw"]
            < world["functioning_2030_regular_mw"],
            "early-loss must be below regular")
    lo, hi = world["functioning_2030_envelope_mw"]
    _assert(lo <= world["functioning_2030_early_mw"]
            and hi >= world["functioning_2030_regular_mw"],
            "envelope must cover both scenarios")
    return (f"2030 gross {world['gross_2030_mw']:.0f} MW -> functioning "
            f"{world['functioning_2030_early_mw']:.0f}-"
            f"{world['functioning_2030_regular_mw']:.0f} MW")


def check_viirs_subnational():
    """Check the VIIRS subnational artefacts."""
    payload = json.loads(
        (TAB / "viirs_subnational_summary.json").read_text(encoding="utf-8"))
    _assert(payload["module"] == "38_viirs_subnational",
            "summary module tag mismatch")
    _assert(payload["n_admin1_units"] > 100, "too few admin-1 units")
    _assert(-1 <= payload["within_country_light_gini_vs_offgrid_density"]
            ["spearman_rho"] <= 1, "rho out of range")
    return f"{payload['n_admin1_units']} admin-1 units, {payload['n_countries']} countries"


CHECKS = [
    ("authoritative panel", check_authority),
    ("SDG unit and metric names", check_sdg_units),
    ("temporal leakage contract", check_temporal_contract),
    ("model selection", check_model_selection),
    ("split-conformal forecasting", check_conformal_forecasting),
    ("active-capacity partial identification", check_active_capacity_partial_identification),
    ("MSE dependence-aware bounds", check_mse_partial_identification),
    ("storage SOC/RTE/energy", check_storage_physics),
    ("hourly reliable-capacity scenarios", check_reliable_capacity),
    ("VIIRS independent observational check", check_viirs_validation),
    ("leave-one-technology-out sensitivity", check_technology_sensitivity),
    ("empirical vintage dispersion", check_vintage_sigma),
    ("functioning-capacity pathway to 2030", check_active_pathway),
    ("VIIRS subnational (admin-1) analysis", check_viirs_subnational),
    ("Bass/SCM stock invariant", check_bass_scm_stock),
    ("scientific boundaries", check_scientific_boundaries),
    ("Makefile/run_all consistency", check_pipeline_consistency),
    ("document/table consistency", check_documents),
]


def main() -> int:
    """Run all status checks and exit non-zero on any failure."""
    passed = 0
    print(f"{'check':38s} status  detail")
    print("-" * 100)
    for name, fn in CHECKS:
        try:
            detail = fn()
            ok, note = True, str(detail)
        except Exception as exc:
            ok, note = False, str(exc)
        passed += int(ok)
        print(f"{name:38s} {'PASS' if ok else 'FAIL':4s}   {note}")
    print("-" * 100)
    print(f"{passed}/{len(CHECKS)} numerical/scientific checks satisfied")
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
