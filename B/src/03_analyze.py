"""Stage 03 - analysis: validation, reconciliation, derived metrics, UQ, DQI.

This stage wires the modules together and writes every result table to
``tables/``.  Every output is a CSV (paper-ready, importable by OffGrid-SDG7)
and comes with provenance metadata in ``tables/_analysis_log.json``.

Derived metrics follow v1 §4 / v2 deep chapters:

* **CAGR** - compound annual growth rate of world generation/capacity by
  technology, 2000 -> 2024, on the aggregate (World) series;
* **shares** - technology share of world renewable generation and of world
  electricity (fossil/nuclear/renewables split);
* **per-capita capacity** - reporting-country solar PV + wind + geothermal
  capacity over fused population (W per person), with all three technologies
  required for the country cross-section;
* **implied capacity factor** - generation / (capacity x 8760) per country,
  used as a candidate-inconsistency screen rather than proof of source error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import dqi as dqi_mod
import reconcile as rec
import uncertainty as unc
import validate as val
import volatility as vol_mod
from common import (  # noqa: E402
    AGGREGATE_ENTITIES,
    ANALYSIS_YEAR_SPAN,
    FIRST_YEAR,
    LATEST_YEAR,
    PROCESSED_DIR,
    RAW_DIR,
    REGIONS,
    RENEWABLE_TECHS,
    TABLES_DIR,
)

log: dict = {}


def _note(stage: str, msg: str) -> None:
    """Append a message to the run log under a stage name."""
    log.setdefault(stage, []).append(msg)
    print(f"[03:{stage}] {msg}")


def _write(df: pd.DataFrame, name: str, note: str = "") -> None:
    """Write a result table with a provenance note."""
    df.to_csv(TABLES_DIR / f"{name}.csv", index=False)
    _note("io", f"wrote tables/{name}.csv ({len(df)} rows) {note}")


def _write_json(obj: dict, name: str) -> None:
    """Write a JSON result table."""
    (TABLES_DIR / f"{name}.json").write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=float) + "\n",
        encoding="utf-8",
    )
    _note("io", f"wrote tables/{name}.json")


# ---------------------------------------------------------------------------
def load_processed() -> dict:
    """Load the processed generation and capacity tables."""
    gen = pd.read_parquet(PROCESSED_DIR / "generation_long.parquet")
    cap = pd.read_parquet(PROCESSED_DIR / "capacity_long.parquet")
    pop = pd.read_parquet(PROCESSED_DIR / "population_long.parquet")
    agg = pd.read_parquet(PROCESSED_DIR / "aggregates_long.parquet")
    cs = pd.read_parquet(PROCESSED_DIR / "cross_source_regions.parquet")
    return {"generation": gen, "capacity": cap, "population": pop,
            "aggregates": agg, "cross_source": cs}


def load_mix_totals() -> pd.DataFrame:
    """Independently published world/region generation totals (Ember mix)."""
    df = pd.read_csv(RAW_DIR / "electricity-mix.csv", encoding="utf-8")
    df = df.rename(columns={"Entity": "entity", "Year": "year",
                            "Total electricity": "total_twh"})
    df = df[df["entity"].isin(AGGREGATE_ENTITIES)]
    df["total_gwh"] = df["total_twh"] * 1000.0
    return df[["entity", "year", "total_gwh"]]


# ---------------------------------------------------------------------------
def world_aggregates(data: dict) -> dict:
    """World totals, technology shares and CAGR (Figure 1 numbers)."""
    agg = data["aggregates"]
    world = agg[agg["entity"] == "World"].copy()

    piv = world.pivot_table(index="year", columns="technology",
                            values="value_gwh", aggfunc="sum")
    year_idx = piv.index.astype(int)
    piv = piv[(year_idx >= FIRST_YEAR) & (year_idx <= LATEST_YEAR)]

    renew = [t for t in RENEWABLE_TECHS if t in piv.columns]
    # beware: total must be computed from the *source* columns only, before
    # adding derived aggregate columns (a double-count bug found and fixed
    # during development)
    source_cols = [c for c in piv.columns if c not in
                   ("renewables_total", "total_generation")]
    piv["renewables_total"] = piv[renew].sum(axis=1)
    piv["total_generation"] = piv[source_cols].sum(axis=1)

    def _cagr(series: pd.Series) -> float:
        """Compound annual growth rate of a series over its span."""
        y0, y1 = series.index.min(), series.index.max()
        v0, v1 = series.iloc[0], series.iloc[-1]
        if v0 <= 0 or y1 <= y0:
            return np.nan
        return float(((v1 / v0) ** (1.0 / (y1 - y0)) - 1.0) * 100.0)

    tech_gwh = piv[renew].copy()
    shares = (tech_gwh.div(piv["renewables_total"], axis=0) * 100.0)
    rows = []
    for t in renew:
        rows.append({
            "technology": t,
            "gwh_2000": float(tech_gwh[t].iloc[0]),
            "gwh_latest": float(tech_gwh[t].iloc[-1]),
            "cagr_pct_2000_2024": _cagr(tech_gwh[t]),
            "share_of_renewables_latest_pct": float(shares[t].iloc[-1]),
            "x_factor": float(tech_gwh[t].iloc[-1] / tech_gwh[t].iloc[0])
            if tech_gwh[t].iloc[0] > 0 else np.nan,
        })
    out = pd.DataFrame(rows).sort_values("gwh_latest", ascending=False)
    _write(out, "world_renewable_generation_summary",
           "(Ember/OWID; world aggregate)")

    summary = {
        "world_generation_gwh_2024": float(piv.loc[LATEST_YEAR, "total_generation"]),
        "world_renewables_gwh_2024": float(piv.loc[LATEST_YEAR, "renewables_total"]),
        "renewable_share_2024_pct": float(
            piv.loc[LATEST_YEAR, "renewables_total"]
            / piv.loc[LATEST_YEAR, "total_generation"] * 100.0
        ),
        "renewable_share_2000_pct": float(
            piv.loc[FIRST_YEAR, "renewables_total"]
            / piv.loc[FIRST_YEAR, "total_generation"] * 100.0
        ),
        "world_generation_cagr_pct": _cagr(piv["total_generation"]),
        "renewables_cagr_pct": _cagr(piv["renewables_total"]),
    }
    # Capacity charts cover reporting countries and three technologies only.
    cap = data["capacity"]
    wcap = (cap[cap["year"] == LATEST_YEAR]
            .groupby("technology")["capacity_mw"].sum())
    summary["capacity_scope"] = {
        "geographic_scope": "reporting countries only",
        "technologies": ["solar_pv", "wind", "geothermal"],
        "complete_global_renewable_capacity": False,
    }
    summary["reporting_country_capacity_2024_gw_by_tech"] = {
        k: float(v / 1000.0) for k, v in wcap.items()
    }
    return summary


# ---------------------------------------------------------------------------
def run_validation(data: dict) -> pd.DataFrame:
    """Run the constraint-graph validation (World total versus components, regional residuals)."""
    gen, cap = data["generation"], data["capacity"]
    flags_all = []

    # Layer 1 (type/range) - run on both long tables
    gen1 = val.layer1_type_range(gen, "generation_gwh")
    cap1 = val.layer1_type_range(cap, "capacity_mw")
    n1 = int((gen1["flag_type"] != "").sum() + (cap1["flag_type"] != "").sum())
    _write(gen1[gen1["flag_type"] != ""], "layer1_type_range_flags_generation")
    _write(cap1[cap1["flag_type"] != ""], "layer1_type_range_flags_capacity")
    flags_all.append(pd.concat([
        gen1[gen1["flag_type"] != ""].assign(layer="layer1"),
        cap1[cap1["flag_type"] != ""].assign(layer="layer1"),
    ], ignore_index=True))
    _note("validation", f"layer1 type/range: {n1} flagged rows")

    # Layer 2 (cross-table coverage)
    l2 = val.layer2_cross_table(cap, gen)
    l2f = l2[l2["flag"] != ""]
    _write(l2, "layer2_coverage_matrix")
    flags_all.append(l2f.assign(layer="layer2"))
    _note("validation",
          f"layer2 coverage: {len(l2f)} mismatches of {len(l2)} cells "
          f"({len(l2f)/max(len(l2),1)*100:.1f}%)")

    # Layer 4 (physical plausibility of implied CF)
    l4 = val.layer4_physical(cap, gen)
    _write(l4, "implied_capacity_factors")
    l4f = l4[l4["flag"] != ""]
    _write(l4f, "layer4_physical_flags")
    flags_all.append(l4f.assign(layer="layer4"))
    _note("validation",
          f"layer4 physical: {len(l4f)} flagged of {len(l4)} matched cells; "
          f"median CF {l4['capacity_factor'].median():.3f}")

    # Layer 5 (cumulative-stock logic)
    l5 = val.layer5_timeseries(cap)
    l5f = l5[l5["flag"] != ""]
    _write(l5f, "layer5_stock_flags")
    flags_all.append(l5f.assign(layer="layer5"))
    _note("validation",
          f"layer5 stock logic: {len(l5f)} flagged rows "
          f"({(l5f['flag']=='yoy_decline').sum()} declines, "
          f"{(l5f['flag']=='implausible_jump').sum()} pulses)")

    # Version completeness audit
    vintage = val.vintage_completeness(gen)
    _write(vintage, "vintage_completeness")
    prov = vintage[vintage["vintage"] == "provisional"]
    _note("validation",
          f"vintage: provisional years = {sorted(prov['year'].tolist())}")

    # Benford forensics (v2 §5.2) on capacity stocks and generation flows
    bf_cap = val.benford_by_group(cap[cap["year"] == LATEST_YEAR],
                                  "capacity_mw", "region")
    bf_gen = val.benford_by_group(
        gen[(gen["year"] == LATEST_YEAR) & (gen["technology"].isin(["solar_pv", "wind", "hydropower", "bioenergy"]))],
        "generation_gwh", "region")
    bf_cap["measure"] = "capacity_2024"
    bf_gen["measure"] = "generation_2024"
    _write(pd.concat([bf_cap, bf_gen], ignore_index=True), "benford_forensics")
    _note("validation", "benford forensics written (per region, 2 measures)")

    all_flags = pd.concat([f for f in flags_all if len(f)], ignore_index=True) \
        if flags_all else pd.DataFrame()
    return all_flags


# ---------------------------------------------------------------------------
def run_reconciliation(data: dict, mix_totals: pd.DataFrame) -> dict:
    """Constraint graph on the plain aggregates; Ember-vs-EI on named pairs."""
    constraint = rec.constraint_generation_balance(data["aggregates"],
                                                   mix_totals)
    _write(constraint, "constraint_generation_balance")
    _note("reconciliation",
          f"energy-balance constraint: {(constraint['constraint'] == 'balance_violated').sum()} "
          f"violations of {len(constraint)} entity-years; "
          f"max |residual| = {constraint['residual_pct'].abs().max():.4f}%")

    gen_rec = rec.reconcile_generation_sources(data["aggregates"],
                                               data["cross_source"])
    _write(gen_rec, "reconciliation_generation_sources")
    if len(gen_rec):
        overview = (gen_rec.dropna(subset=["rel_diff_pct"])
                    .groupby(["pair_kind", "left_series", "right_series",
                              "attribution"])
                    .agg(n_years=("year", "size"),
                         mean_rel_diff_pct=("rel_diff_pct", "mean"),
                         max_abs_rel_diff_pct=("rel_diff_pct",
                                               lambda s: s.abs().max()))
                    .reset_index())
        _write(overview, "reconciliation_generation_overview")
    _note("reconciliation",
          f"Ember-vs-EI: {len(gen_rec)} paired years across "
          f"{gen_rec['left_series'].nunique() if len(gen_rec) else 0} series pairs "
          f"({gen_rec['pair_kind'].value_counts().to_dict() if len(gen_rec) else {}})")

    audit = rec.independence_audit(gen_rec)
    _write_json(audit, "independence_audit")
    _note("reconciliation",
          f"independence audit: r={audit.get('pearson_r')} ({audit.get('verdict')})")

    pop_cmp, pop_sigma = rec.reconcile_population(data["population"])
    _write(pop_cmp, "reconciliation_population")
    _write(pop_sigma, "population_cross_source_sigma")
    _note("reconciliation",
          f"population UN-vs-WB: {len(pop_cmp)} paired population rows "
          f"(including World aggregate); "
          f"median |diff| = {pop_cmp['rel_diff_pct'].abs().median():.2f}%")

    pop_audit = rec.population_independence_audit(data["population"])
    _write_json(pop_audit, "population_independence_audit")
    _note("reconciliation",
          f"population independence audit: r={pop_audit.get('pearson_r'):.6f} "
          f"({pop_audit.get('verdict')}, "
          f"n_effective={pop_audit.get('n_effective_sources')})")

    fused = rec.fuse_population(data["population"], pop_sigma,
                                independence=pop_audit)
    _write(fused, "population_fused")
    _note("reconciliation",
          f"fused population: {len(fused)} population rows "
          f"({(fused['basis'] == 'both_sources').sum()} dual-source, "
          f"modes={fused['fusion_mode'].value_counts().to_dict()})")
    return {"generation": gen_rec, "population": pop_cmp,
            "fused_population": fused, "audit": audit,
            "population_audit": pop_audit}


# ---------------------------------------------------------------------------
def run_quality_and_uncertainty(data: dict, reconciliation: dict) -> dict:
    """Run the quality diagnostics and uncertainty stage (DQI, volatility, ranking intervals)."""
    gen, cap = data["generation"], data["capacity"]

    vol_cap = vol_mod.capacity_addition_cv(cap)
    vol_gen = vol_mod.generation_growth_cv(gen)
    vol_reg = vol_mod.regional_volatility(vol_cap)
    _write(vol_cap, "volatility_capacity")
    _write(vol_gen, "volatility_generation")
    _write(vol_reg, "volatility_regional")
    _note("quality", f"volatility: {len(vol_cap)} country-technology series, "
                     f"median CV = {vol_cap['addition_cv'].median():.2f}")

    # DQI needs the Layer-4/5 flags (physical + stock) with a flag column.
    # Only *severe* flags count toward the anomaly dimension: below-envelope
    # capacity factors in early vintages are a known data-start artifact and
    # would otherwise saturate the dimension (documented in METHOD.md §4).
    l4 = val.layer4_physical(cap, gen)
    l5 = val.layer5_timeseries(cap)
    severe = {"cf_physically_impossible", "cf_above_envelope(solar_pv)",
              "cf_above_envelope(wind)", "yoy_decline", "implausible_jump"}
    flags_for_dqi = pd.concat([
        l4[l4["flag"].isin(severe)],
        l5[l5["flag"].isin(severe)],
    ], ignore_index=True)
    components = dqi_mod.dqi_components(
        gen, reconciliation["population"], flags_for_dqi, vol_cap)
    dqi_table = dqi_mod.dqi(components)
    _write(dqi_table.sort_values("dqi", ascending=False), "dqi_scores")
    pca = dqi_mod.pca_diagnostic(components)
    _write_json(pca, "dqi_pca_diagnostic")
    _note("quality", f"DQI: {len(dqi_table)} countries scored; "
                     f"PC1 share = {pca.get('pc1_share')} ({pca.get('verdict')})")

    # Scenario-based uncertainty propagation.  Capacity sigma is an explicit
    # assumption, not an empirical estimate from generation-side differences.
    assumptions = unc.uncertainty_metadata(cap, reconciliation["fused_population"])
    _write_json(assumptions, "uncertainty_assumptions")
    pc, pc_draws = unc.mc_percapita_capacity(
        cap, reconciliation["fused_population"],
        scenario=unc.DEFAULT_SCENARIO, return_draws=True,
    )
    _write(pc.sort_values("rank"), "percapita_capacity_with_ci")
    pairwise = unc.pairwise_rank_comparisons(pc, pc_draws)
    _write(pairwise, "ranking_pairwise_comparisons")
    top5 = unc.top5_rank_conclusion(pc, pairwise)
    _write_json(top5, "top5_rank_conclusion")
    _note("uncertainty",
          f"paired ranking: {len(pairwise)} country pairs; Top-5 "
          f"{top5['conclusion']} ({top5['n_significant_bonferroni_top5']}/"
          f"{top5['n_pairs']} familywise-significant pairs)")
    _note("uncertainty",
          f"per-capita W/capita with 95% scenario CI for {len(pc)} countries; "
          f"median CI half-width = {pc['ci_rel_pct'].median():.2f}%")

    # World series keeps reported capacity, reporting population, global
    # population, coverage and a strict fixed-country panel separate.
    world_ci = unc.mc_world_percapita_series(
        cap, reconciliation["fused_population"],
        scenario=unc.DEFAULT_SCENARIO,
    )
    _write(world_ci, "percapita_world_ci_series")
    sensitivity = unc.uncertainty_sensitivity(
        cap, reconciliation["fused_population"],
    )
    _write(sensitivity, "uncertainty_sensitivity")
    if len(world_ci):
        first = world_ci.iloc[0]; last = world_ci.iloc[-1]
        _note("uncertainty",
              f"world series: population coverage "
              f"{first['population_coverage_pct']:.1f}% -> "
              f"{last['population_coverage_pct']:.1f}%; matched reporters "
              f"{int(first['matched_reporting_countries'])} -> "
              f"{int(last['matched_reporting_countries'])}; fixed panel "
              f"{int(last['fixed_country_set_size'])} countries")
    return {"volatility": vol_cap, "volatility_regional": vol_reg,
            "dqi": dqi_table, "percapita": pc,
            "pairwise": pairwise, "top5": top5,
            "uncertainty_assumptions": assumptions,
            "world_ci": world_ci, "sensitivity": sensitivity, "pca": pca}


# ---------------------------------------------------------------------------
def main() -> None:
    """Run the B analysis stage."""
    log.clear()
    data = load_processed()
    mix = load_mix_totals()
    summary = world_aggregates(data)
    _write_json(summary, "global_summary")
    flags = run_validation(data)
    _write(flags, "validation_flags_all")
    recon = run_reconciliation(data, mix)
    quality = run_quality_and_uncertainty(data, recon)

    # headline regional table for the Results section
    cap = data["capacity"]
    reg = (cap[cap["year"] == LATEST_YEAR]
           .groupby(["region", "technology"], as_index=False)
           .agg(capacity_mw=("capacity_mw", "sum"),
                n_countries=("iso3", "nunique")))
    reg["capacity_gw"] = reg["capacity_mw"] / 1000.0
    _write(reg, "regional_capacity_2024")

    log["summary"] = summary
    log["uncertainty"] = {
        "status": quality["uncertainty_assumptions"]["status"],
        "default_scenario": quality["uncertainty_assumptions"][
            "default_scenario"
        ],
        "top5_rank_conclusion": quality["top5"]["conclusion"],
        "population_coverage_2024_pct": float(
            quality["world_ci"].iloc[-1]["population_coverage_pct"]
        ),
        "fixed_country_set_size": int(
            quality["world_ci"].iloc[-1]["fixed_country_set_size"]
        ),
    }
    (TABLES_DIR / "_analysis_log.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False, default=float) + "\n",
        encoding="utf-8",
    )
    print("[03] done -> tables/_analysis_log.json")


if __name__ == "__main__":
    main()
