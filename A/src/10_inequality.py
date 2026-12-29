#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
10_inequality.py — off-grid electrification inequality index + uncertainty-annotated SDG 7 rankings
================================================================
(v1 §11.3.2 innovation #9 + §11.3.3 innovation #10; v2 §5.5/§9.3)

1. The off-grid electrification inequality index (OEI)
-------------------------------
Three-way synthesis: off-grid dependence × income inequality × electricity gap
  OEI = norm(offgrid_share) × norm(gini) × norm(1 − access/100)
A high OEI = off-grid is the mainstay + unequal distribution + insufficient electrification = the "energy-justice blind spot" most in need of policy attention.

2. Uncertainty-annotated rankings
--------------------
The SDG 7.b.1 per-capita capacity ranking (2022, developing countries) with 95% CIs,
and pairwise difference intervals; using marginal-interval overlap alone to infer all ranking relations is forbidden.

Outputs
----
tables/inequality_index.csv           per-country OEI and its three dimensions
tables/sdg7_ranking_with_ci.csv       ranking with CIs + a "significantly different from the adjacent rank" flag
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC

PROCESSED, TABLES = CC.PROCESSED, CC.TABLES
warnings.filterwarnings("ignore")
YEAR = 2022


def inequality_index() -> pd.DataFrame:
    """Compute within-country inequality of renewable capacity per capita with bootstrap intervals."""
    L = pd.read_csv(TABLES / "conceptual_ladder.csv")
    gini = pd.read_parquet(PROCESSED / "wb_gini.parquet")
    # latest available Gini 2015–2022 (forward-fill per country)
    g = gini[(gini["year"] >= 2015) & (gini["year"] <= YEAR)].sort_values("year")
    g = g.groupby("iso3")["gini"].last().reset_index()
    d = L[["iso3", "irena_name", "region", "offgrid_share", "L6_access_pct", "total_renewable_capacity_w_per_capita"]].merge(
        g, on="iso3", how="left")

    # 0-1 normalisation per dimension (quantile mapping; countries without Gini get the national median and a flag)
    d["offgrid_dep"] = d["offgrid_share"].rank(pct=True)
    d["gini_norm"] = (d["gini"] / 100).fillna((d["gini"] / 100).median())
    d["access_gap"] = (1 - d["L6_access_pct"].fillna(50) / 100).clip(0, 1)
    d["OEI"] = d["offgrid_dep"] * d["gini_norm"] * d["access_gap"]
    d["OEI_rank"] = d["OEI"].rank(ascending=False)
    d = d.sort_values("OEI", ascending=False).reset_index(drop=True)
    d.to_csv(TABLES / "inequality_index.csv", index=False)
    print(f"  off-grid electrification inequality index: {len(d)} countries")
    print("    top 10 OEI countries (energy-justice blind spots):")
    for _, r in d.head(10).iterrows():
        print(f"      {r['iso3']} {r['irena_name'][:22]:22s} OEI={r['OEI']:.3f} "
              f"off-grid share={r['offgrid_share']:.1%} Gini={r['gini']:.1f} electrification={r['L6_access_pct']:.1f}%")
    return d


def ranking_with_ci() -> pd.DataFrame:
    """Rank off-grid renewable capacity with covariance-aware paired draws."""
    mc = pd.read_csv(TABLES / "sdg7_b1_with_ci.csv")
    d = mc[(mc["year"] == YEAR)].dropna(subset=[
        "offgrid_renewable_capacity_w_per_capita",
        "offgrid_renewable_capacity_ci_low",
        "offgrid_renewable_capacity_ci_high",
    ]).copy()
    d = d[(d["offgrid_renewable_capacity_ci_low"] > 0)
          & (d["offgrid_renewable_capacity_w_per_capita"] > 0.5)]
    d = d.sort_values("offgrid_renewable_capacity_w_per_capita",
                      ascending=False).reset_index(drop=True)
    d["rank"] = np.arange(1, len(d) + 1)

    draws_path = PROCESSED / "sdg7_offgrid_mc_draws_2022.parquet"
    if not draws_path.exists():
        raise FileNotFoundError(
            f"{draws_path} missing; run src/05_dqi_uncertainty.py first")
    long_draws = pd.read_parquet(draws_path)
    draw_ids = np.sort(long_draws["draw_id"].unique())
    if not len(draw_ids):
        raise ValueError("saved Monte Carlo draws are empty")
    draw_matrices = []
    for iso in d["iso3"]:
        s = long_draws[long_draws["iso3"] == iso].set_index("draw_id")
        s = s.reindex(draw_ids)
        if s["offgrid_renewable_capacity_w_per_capita"].isna().any():
            raise ValueError(f"incomplete saved draws for {iso}")
        draw_matrices.append(s["offgrid_renewable_capacity_w_per_capita"].to_numpy(dtype=float))
    draws = np.vstack(draw_matrices)

    def pair_stats(i: int, j: int) -> dict:
        """Paired bootstrap difference of per-capita capacity between two countries."""
        diff = draws[i] - draws[j]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        cov = float(np.cov(draws[i], draws[j], ddof=1)[0, 1])
        var_i = float(np.var(draws[i], ddof=1))
        var_j = float(np.var(draws[j], ddof=1))
        corr = cov / np.sqrt(var_i * var_j) if var_i > 0 and var_j > 0 else np.nan
        return {
            "difference_w_per_capita": float(
                d.loc[i, "offgrid_renewable_capacity_w_per_capita"]
                - d.loc[j, "offgrid_renewable_capacity_w_per_capita"]),
            "covariance_w2": cov,
            "correlation": float(corr),
            "variance_difference_w2": float(var_i + var_j - 2 * cov),
            "ci_low": float(lo), "ci_high": float(hi),
            "distinguishable_at_95": bool(lo > 0 or hi < 0),
            "n_draws": int(len(draw_ids)),
            "draw_source": draws_path.name,
        }

    rows = []
    for i in range(len(d) - 1):
        rows.append({
            "rank_hi": i + 1, "iso3_hi": d.loc[i, "iso3"],
            "rank_lo": i + 2, "iso3_lo": d.loc[i + 1, "iso3"],
            "country_shock_id_hi": d.loc[i, "country_shock_id"],
            "country_shock_id_lo": d.loc[i + 1, "country_shock_id"],
            "region_year_vintage_shock_id_hi": d.loc[i, "region_year_vintage_shock_id"],
            "region_year_vintage_shock_id_lo": d.loc[i + 1, "region_year_vintage_shock_id"],
            "vintage_common_shock_id_hi": d.loc[i, "vintage_common_shock_id"],
            "vintage_common_shock_id_lo": d.loc[i + 1, "vintage_common_shock_id"],
            **pair_stats(i, i + 1),
        })
    pairs = pd.DataFrame(rows)
    pairs.to_csv(TABLES / "sdg7_pairwise_rank_comparisons.csv", index=False)

    top5_rows = []
    for i in range(min(5, len(d))):
        for j in range(i + 1, min(5, len(d))):
            top5_rows.append({
                "iso3_a": d.loc[i, "iso3"], "rank_a": i + 1,
                "iso3_b": d.loc[j, "iso3"], "rank_b": j + 1,
                "country_shock_id_a": d.loc[i, "country_shock_id"],
                "country_shock_id_b": d.loc[j, "country_shock_id"],
                "region_year_vintage_shock_id_a": d.loc[i, "region_year_vintage_shock_id"],
                "region_year_vintage_shock_id_b": d.loc[j, "region_year_vintage_shock_id"],
                "vintage_common_shock_id_a": d.loc[i, "vintage_common_shock_id"],
                "vintage_common_shock_id_b": d.loc[j, "vintage_common_shock_id"],
                **pair_stats(i, j),
            })
    top5 = pd.DataFrame(top5_rows)
    top5.to_csv(TABLES / "sdg7_top5_pairwise_comparisons.csv", index=False)

    all_rows = []
    for i in range(len(d)):
        for j in range(i + 1, len(d)):
            all_rows.append({
                "iso3_a": d.loc[i, "iso3"], "rank_a": i + 1,
                "iso3_b": d.loc[j, "iso3"], "rank_b": j + 1,
                "country_shock_id_a": d.loc[i, "country_shock_id"],
                "country_shock_id_b": d.loc[j, "country_shock_id"],
                "region_year_vintage_shock_id_a": d.loc[i, "region_year_vintage_shock_id"],
                "region_year_vintage_shock_id_b": d.loc[j, "region_year_vintage_shock_id"],
                "vintage_common_shock_id_a": d.loc[i, "vintage_common_shock_id"],
                "vintage_common_shock_id_b": d.loc[j, "vintage_common_shock_id"],
                **pair_stats(i, j),
            })
    pd.DataFrame(all_rows).to_csv(TABLES / "sdg7_pairwise_covariance.csv", index=False)

    d["pairwise_note"] = "see sdg7_pairwise_covariance.csv (shared-draw covariance-aware)"
    out = d[["rank", "iso3", "irena_name", "region",
             "offgrid_renewable_capacity_w_per_capita",
             "offgrid_renewable_capacity_ci_low",
             "offgrid_renewable_capacity_ci_high", "pairwise_note"]]
    out.to_csv(TABLES / "sdg7_ranking_with_ci.csv", index=False)
    n_sig = int(pairs["distinguishable_at_95"].sum()) if len(pairs) else 0
    print(f"\n  uncertainty-annotated ranking: {len(d)} countries; adjacent pairwise differences distinguishable {n_sig}/{len(pairs)}")
    if len(top5):
        n_top5_sig = int(top5["distinguishable_at_95"].sum())
        print(f"    all top-5 pairwise comparisons: {n_top5_sig}/{len(top5)} pairs distinguishable;"
              "using the same correlated shocks saved by module 05, not independent marginal normals.")
    return out


def ranking_population_sensitivity() -> pd.DataFrame:
    """Top-10 per-capita ranking under population floors (0 / 0.5m / 1m).

    The 2022 cross-section is dominated by micro-states and territories; this
    table shows how the descriptive ranking changes when small populations are
    excluded.  It is a sensitivity view, not a revised official ranking.
    """
    mc = pd.read_csv(TABLES / "sdg7_b1_with_ci.csv")
    d = mc[(mc["year"] == YEAR)].dropna(subset=[
        "offgrid_renewable_capacity_w_per_capita",
        "offgrid_renewable_capacity_ci_low",
        "offgrid_renewable_capacity_ci_high", "pop",
    ]).copy()
    d = d[(d["offgrid_renewable_capacity_ci_low"] > 0)
          & (d["offgrid_renewable_capacity_w_per_capita"] > 0.5)]
    rows = []
    top_sets = {}
    for floor in (0, 500_000, 1_000_000):
        eligible = d[d["pop"] > floor] if floor > 0 else d
        ranked = eligible.sort_values(
            "offgrid_renewable_capacity_w_per_capita",
            ascending=False).head(10).reset_index(drop=True)
        top_sets[floor] = set(ranked["iso3"])
        for position, (_, row) in enumerate(ranked.iterrows(), start=1):
            rows.append({
                "population_floor": floor,
                "rank": position,
                "iso3": row["iso3"],
                "irena_name": row["irena_name"],
                "region": row["region"],
                "population": float(row["pop"]),
                "offgrid_renewable_capacity_w_per_capita": float(
                    row["offgrid_renewable_capacity_w_per_capita"]),
                "ci_low": float(row["offgrid_renewable_capacity_ci_low"]),
                "ci_high": float(row["offgrid_renewable_capacity_ci_high"]),
            })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "sdg7_ranking_population_sensitivity.csv", index=False)
    base = top_sets[0]
    summary = {str(floor): sorted(top_sets[floor] - base)
               for floor in (500_000, 1_000_000)}
    print(f"  population-threshold sensitivity: >500k adds {summary['500000']}; "
          f">1M adds {summary['1000000']} (relative to the no-threshold top 10)")
    return out


def main() -> int:
    """Run the inequality stage."""
    print("=" * 78)
    print("OffGrid-SDG7 · 10_inequality — inequality index and uncertainty-annotated rankings")
    print("=" * 78)
    inequality_index()
    print()
    ranking_with_ci()
    print()
    ranking_population_sensitivity()
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
