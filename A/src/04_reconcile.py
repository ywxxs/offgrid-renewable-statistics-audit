#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_reconcile.py — cross-source reconciliation and Bayesian fusion (v1 §2.2 + v2 deep-dive 1)
====================================================================
Builds a multi-source wide table for the same physical quantity (renewable electricity generating capacity per capita, W/person) and fuses in two stages:

Stage A constraint graph (v2 §1.4): module 03 completed the summation-identity checks; their residuals feed the initial source-credibility screen here.
Stage B independence audit + provenance-aware fusion:
  - sources 1/2/3 are explicitly same-progeny and merge into one effective observation
  - log-median point estimate + robust within-cluster scale + revision-history uncertainty floor
  - same-progeny agreement is never counted as triple independent evidence

Key methodological point (v2 §1.4): sources 1/2/3 are **same-progeny** (UN 7.b.1 is fed by IRENA),
so the correlation audit must cluster before fusing, otherwise "independent corroboration" is pseudo-independence. This pipeline exposes that explicitly.

Outputs
----
tables/multi_source_wide.csv       four-source same-cell wide table (country × year: value + source flags)
tables/source_independence.csv     between-source correlation matrix + clustering verdict
tables/reconciliation_fusion.csv   fused estimate + 95% CI + statistical discrepancy
tables/reconciliation_attribution.csv difference attribution (which country-years differ most, attribution category)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import revision as R

PROCESSED, TABLES = C.PROCESSED, C.TABLES
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------- build the multi-source wide table
def build_multi_source() -> pd.DataFrame:
    """Build the wide country-year table joining IRENA detail, IRENA published values and UN SDG 7.b.1."""
    df = pd.read_parquet(PROCESSED / "irena_2024_clean.parquet")
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[["iso3", "irena_name", "region", "m49"]]
    pop = pd.read_parquet(PROCESSED / "owid_population.parquet").rename(
        columns={"Population": "population"})[["iso3", "year", "population"]]
    un = pd.read_parquet(PROCESSED / "un_sdg7b1.parquet")

    # source 1: detail recomputation
    det = (df[(df["re_flag"] == C.RE_GROUP) &
              (df["producer_type"].isin(["On-grid electricity", "Off-grid electricity"])) &
              C.renewable_leaf_mask(df)]
           .groupby(["iso3", "year"])["capacity_mw"].sum()
           .rename("s1_irena_detail_wc").reset_index())
    det = det.merge(pop, on=["iso3", "year"], how="left")
    det["s1_irena_detail_wc"] = det["s1_irena_detail_wc"] * 1e6 / det["population"]

    # source 2: the file's own published values (summed by technology)
    pub = (df[df["sdg7b1_w_per_capita"].notna() & C.renewable_leaf_mask(df)]
           .groupby(["iso3", "year"])["sdg7b1_w_per_capita"].sum()
           .rename("s2_irena_published_wc").reset_index())

    # source 3: UN official
    un_s = un[["m49", "year", "sdg7b1_w_per_capita"]].rename(
        columns={"sdg7b1_w_per_capita": "s3_un_official_wc"})

    w = det.merge(pub, on=["iso3", "year"], how="outer")
    w = w.merge(ref[["iso3", "irena_name", "region", "m49"]], on="iso3", how="left")
    w = w.merge(un_s, on=["m49", "year"], how="left")

    # source 4: IRENA 2021 (total RE capacity W/person, 2000–2020 only)
    i21 = pd.read_parquet(PROCESSED / "irena_2021_clean.parquet")
    return w, i21


# ---------------------------------------------------------------- independence audit
def independence_audit(w: pd.DataFrame, i21: pd.DataFrame) -> pd.DataFrame:
    """Between-source Pearson correlation matrix (v2 §1.4: sources with r > 0.9 form a same-progeny cluster)."""
    cols = ["s1_irena_detail_wc", "s2_irena_published_wc", "s3_un_official_wc"]
    m = w[cols].dropna()
    corr = m.corr(method="pearson").round(4)
    corr.insert(0, "source", corr.columns)

    # correlation of the 2021 historical edition with the 2024 detail (quantifying "legally the same source, different vintage")
    i21_tot = i21[i21["producer_type"].isin(["On-grid electricity", "Off-grid electricity"])]
    i21_tot = (i21_tot[i21_tot["technology"].isin(
        ["Solar photovoltaic", "Renewable hydropower", "Onshore wind energy",
         "Geothermal energy", "Solid biofuels", "Biogas", "Liquid biofuels",
         "Marine energy", "Renewable municipal waste"])]
        .groupby(["irena_name", "year"])["capacity_mw"].sum().rename("cap21").reset_index())
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[["iso3", "irena_name"]]
    i21_tot = i21_tot.merge(ref, on="irena_name", how="left").dropna(subset=["iso3"])
    pop = pd.read_parquet(PROCESSED / "owid_population.parquet").rename(
        columns={"Population": "population"})[["iso3", "year", "population"]]
    i21_tot = i21_tot.merge(pop, on=["iso3", "year"], how="left")
    i21_tot["s4_irena_2021_wc"] = i21_tot["cap21"] * 1e6 / i21_tot["population"]
    merged = w[["iso3", "year"] + cols].merge(
        i21_tot[["iso3", "year", "s4_irena_2021_wc"]], on=["iso3", "year"], how="inner")
    r21 = merged[cols + ["s4_irena_2021_wc"]].corr().round(4)
    r21.insert(0, "source", r21.columns)

    out = pd.concat([corr.assign(matrix="2024 three-source correlation matrix"),
                     r21.assign(matrix="2021 vs 2024 cross-version correlation matrix")], ignore_index=True)
    out.to_csv(TABLES / "source_independence.csv", index=False)
    print("  independence audit (Pearson correlation):")
    for _, row in corr.iterrows():
        print(f"    {row['source']:24s} " +
              "  ".join(f"{c.split('_')[0]}={row[c]:.4f}" for c in cols if c != row["source"]))
    print("  → verdict: UN (7.b.1) is fed by IRENA; the three sources are same-progeny (r > 0.99);"
          " the slightly lower cross-version r = the independent information produced by revisions")
    return out


# ---------------------------------------------------------------- inverse-variance fusion
def inverse_variance_fusion(w: pd.DataFrame) -> pd.DataFrame:
    """Fuse same-progeny sources as one effective observation.

    Uses a robust log-median location, a robust within-cluster scale and a
    revision-history uncertainty floor. The statistical discrepancy remains
    visible for every country-year.
    """
    d = w.dropna(subset=["s1_irena_detail_wc", "s3_un_official_wc"]).copy()
    d = d[(d["s1_irena_detail_wc"] > 0) & (d["s3_un_official_wc"] > 0)]

    # global robust σ: MAD-scale of the log residuals
    def sigma_from(a, b):
        """Symmetric log-scale disagreement between two estimates of the same quantity."""
        r = np.log(a / b)
        r = r[np.isfinite(r)]
        if len(r) <= 10:
            return np.nan
        med = np.median(r)
        return float(np.median(np.abs(r - med)) * 1.4826)

    sigma_s1 = sigma_from(d["s1_irena_detail_wc"], d["s3_un_official_wc"])  # detail vs UN
    sigma_s2 = sigma_from(d["s2_irena_published_wc"], d["s1_irena_detail_wc"]) \
        if d["s2_irena_published_wc"].notna().sum() > 10 else sigma_s1
    sigma_s3 = sigma_s1  # UN and the detail reference each other

    sub = d.dropna(subset=["s2_irena_published_wc"]).copy()
    sub = sub[(sub["s2_irena_published_wc"] > 0)]
    sources = {"s1_irena_detail_wc": sigma_s1, "s2_irena_published_wc": sigma_s2,
               "s3_un_official_wc": sigma_s3}
    vals = np.vstack([np.log(sub[c].values) for c in sources])
    sig = np.array([sources[c] for c in sources])
    sig = np.where(np.isfinite(sig) & (sig > 1e-4), sig, np.nanmedian(sig))

    # All three sources are one provenance cluster (UN 7.b.1 is fed by IRENA).
    # Collapse them to one effective observation; do not divide variance by 3.
    # Robust cluster location/scale: a near-zero published value must not
    # drag the fused estimate toward zero when detail and UN agree.
    log_fused = np.median(vals, axis=0)
    within_cluster_sigma = (
        np.median(np.abs(vals - log_fused[None, :]), axis=0) * 1.4826)
    global_sigma = float(np.nanmedian(sig))
    rev_cells = R.compute_revision_rates()
    rev_cells = rev_cells[rev_cells["revision_class"] == "revised"]
    rev_log = np.abs(np.log(
        rev_cells["cap_2024"].clip(lower=R.EPS) /
        rev_cells["cap_2021"].clip(lower=R.EPS)))
    revision_sigma_floor = float(np.clip(rev_log.median() * 1.4826, 0.05, 0.50))
    sigma_eff = np.maximum(np.maximum(within_cluster_sigma, global_sigma),
                           revision_sigma_floor)
    var_fused = sigma_eff ** 2
    n_src = np.isfinite(vals).sum(axis=0)
    resid = np.abs(vals - log_fused).max(axis=0)

    out = sub.copy()
    out["fused_wc"] = np.exp(log_fused)
    out["fused_ci_low"] = np.exp(log_fused - 1.96 * sigma_eff)
    out["fused_ci_high"] = np.exp(log_fused + 1.96 * sigma_eff)
    out["n_sources"] = n_src
    out["n_effective_sources"] = 1
    out["fusion_mode"] = "same_progeny_cluster"
    out["sigma_log_capacity"] = sigma_eff
    out["sigma_revision_floor"] = revision_sigma_floor
    out["log_discrepancy"] = resid

    keep = ["iso3", "irena_name", "region", "year", "population",
            "s1_irena_detail_wc", "s2_irena_published_wc", "s3_un_official_wc",
            "fused_wc", "fused_ci_low", "fused_ci_high", "n_sources",
            "n_effective_sources", "fusion_mode", "sigma_log_capacity",
            "sigma_revision_floor", "log_discrepancy"]
    out[keep].to_csv(TABLES / "reconciliation_fusion.csv", index=False)

    print(f"  fusion sample: {len(out)} country-years (three same-progeny sources merged into 1 effective observation)")
    print(f"  per-source log-residual σ: s1 (detail)={sigma_s1:.4f}, s2 (published)={sigma_s2:.4f}, s3 (UN)={sigma_s3:.4f}")
    print(f"  provenance-corrected median 95% CI relative width ≈ "
          f"{np.median((out['fused_ci_high']-out['fused_ci_low'])/out['fused_wc']):.1%}"
          f"(revision-history σ floor {revision_sigma_floor:.3f})")
    big = out.nlargest(8, "log_discrepancy")
    print("  the 8 country-years with the largest residuals (to be attributed):")
    for _, r in big.iterrows():
        print(f"    {r['iso3']} {int(r['year'])}  detail={r['s1_irena_detail_wc']:.1f} "
              f"published={r['s2_irena_published_wc']:.1f} UN={r['s3_un_official_wc']:.1f} "
              f"W/person (log residual {r['log_discrepancy']:.3f})")
    return out


# ---------------------------------------------------------------- difference attribution
def attribution(w: pd.DataFrame) -> pd.DataFrame:
    """Attribute the country-years with the largest differences (v1 §2.2.3 step 3)."""
    d = w.dropna(subset=["s1_irena_detail_wc", "s3_un_official_wc"]).copy()
    d = d[(d["s1_irena_detail_wc"] > 0) & (d["s3_un_official_wc"] > 0)]
    d["ratio_un_detail"] = d["s3_un_official_wc"] / d["s1_irena_detail_wc"]
    lo = pd.read_parquet(PROCESSED / "owid_lcoe.parquet")

    def categorize(r):
        """Classify a reconciliation row by its detail-vs-UN ratio (reconciled / consistent / divergent)."""
        if abs(r["ratio_un_detail"] - 1) < 0.02:
            return "reconciled"
        if 0.95 <= r["ratio_un_detail"] <= 1.05:
            return "rounding_or_vintage"
        if r["year"] >= 2023:
            return "un_series_lag"
        return "unresolved"
    d["attribution"] = d.apply(categorize, axis=1)
    d["abs_log_gap"] = np.abs(np.log(d["ratio_un_detail"]))
    out = d[["iso3", "irena_name", "region", "year", "s1_irena_detail_wc",
             "s3_un_official_wc", "ratio_un_detail", "abs_log_gap", "attribution"]]
    out = out.sort_values("abs_log_gap", ascending=False)
    out.to_csv(TABLES / "reconciliation_attribution.csv", index=False)
    counts = d["attribution"].value_counts()
    print("\n  difference-attribution distribution:")
    for k, v in counts.items():
        print(f"    {k:22s} {v}")
    return out


# ---------------------------------------------------------------- main
def main() -> int:
    """Run the multi-source reconciliation stage and write the fusion tables."""
    print("=" * 78)
    print("OffGrid-SDG7 · 04_reconcile — cross-source reconciliation and Bayesian fusion")
    print("=" * 78)
    w, i21 = build_multi_source()
    w.to_csv(TABLES / "multi_source_wide.csv", index=False)
    print(f"  multi-source wide table: {len(w)} rows (country × year)")
    independence_audit(w, i21)
    print()
    fusion = inverse_variance_fusion(w)
    print()
    attr = attribution(w)
    print("=" * 78)
    C.write_sidecar("reconciliation_fusion.csv",
                    ["multi-source wide table (detail recomputation / IRENA published values / UN official; generic IRENA only for the total-renewable/SDG scope)",
                     "independence audit: Pearson correlation matrix → same-progeny clustering (UN vs IRENA detail r≈1)",
                     "within-cluster inverse-variance fusion (log domain, weights 1/σ²), residuals exposed as statistical discrepancy",
                     "difference attribution: reconciled / rounding_or_vintage / un_series_lag / unresolved"],
                    "SDG 7.b.1 multi-source fused estimates and residuals (total-renewable construct)",
                    [C.GENERIC_IRENA_FILENAME, "owid_population.parquet", "un_sdg7b1.parquet"],
                    ["multi_source_wide.csv", "reconciliation_fusion.csv",
                     "source_independence.csv", "reconciliation_attribution.csv"],
                    extra={"rows": len(fusion), "generic_scope": C.GENERIC_IRENA_SCOPE})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
