#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
07_revision_meta.py — revision-history meta-science (v1 §2.3/§5.4 + v2 deep-dive 5 §5.1)

Question: between IRENA 2021→2024, by how much were the same "country × year × technology" off-grid installations revised?
Which countries are systematically revised most? Can revisions be predicted by country size/income?

Method (v2 §1.3 + §5.1)
-----------------------
1. Per-cell revision rate R = (v2024 - v2021)/v2021 (positive starts), robustified by |Δ|/max(|old|,|new|)
2. Fit the revision-rate distribution LogNormal (μ, σ); σ is the country quality index (v2 §1.3)
3. Hypothesis tests (OLS + p-values, v2 §5.1):
   H1  higher GDP per capita → smaller relative revisions (stronger statistical capacity)
   H2  off-grid data revised more frequently than on-grid (same country, same year)
   H3  Sub-Saharan Africa revised more than OECD (region fixed effects)
4. Compare with the Hoesly & Smith (2018) UN energy-data revision benchmark (they find ~70% of non-zero
   points revised within one year — our IRENA sample is comparable to that benchmark, with a different construct noted).

Outputs
----
tables/revision_cells.csv         per-cell revision long table
tables/revision_country.csv       country summary (μ, σ, LogNormal parameters)
tables/revision_hypothesis_tests.csv  H1–H3 test results (coefficients, p, CI)
tables/revision_benchmark.csv     comparable metrics against the Hoesly & Smith benchmark
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import revision as R

warnings.filterwarnings("ignore")


def lognormal_fit(rates: np.ndarray) -> tuple[float, float]:
    """Fit |R| ~ LogNormal (μ, σ); return (mu, sigma)."""
    a = np.abs(rates[np.isfinite(rates)])
    a = a[a > 1e-6]
    if len(a) < 30:
        return np.nan, np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s, loc, scale = stats.lognorm.fit(a, floc=0)
    return float(np.log(scale)), float(s)


def main() -> int:
    """Run the revision meta-science stage: rates, country table, GDP/SPI covariates, early-warning AUC."""
    print("=" * 78)
    print("OffGrid-SDG7 · 07_revision_meta — revision-history meta-science (IRENA 2021 → 2024)")
    print("=" * 78)

    cells = R.compute_revision_rates()
    cells.to_csv(C.TABLES / "revision_cells.csv", index=False)
    summary = R.country_revision_summary(cells)
    print(f"  off-grid revision cells {len(cells)}: {cells['revision_class'].value_counts().to_dict()}")

    # LogNormal fit (global + per country)
    rev = cells[cells["revision_class"] == "revised"]
    mu_g, sigma_g = lognormal_fit(rev["revision_rate"].values)
    summary["lognorm_mu"] = np.nan
    summary["lognorm_sigma"] = np.nan
    for iso3, g in rev.groupby("iso3"):
        m, s = lognormal_fit(g["revision_rate"].values)
        summary.loc[summary["iso3"] == iso3, "lognorm_mu"] = m
        summary.loc[summary["iso3"] == iso3, "lognorm_sigma"] = s
    summary.to_csv(C.TABLES / "revision_country.csv", index=False)
    print(f"  global |revision rate| LogNormal fit: μ={mu_g:.3f}, σ={sigma_g:.3f}"
          " (median |R| ≈ {:.1f}%)".format(100 * np.exp(mu_g)))

    # ---------------------------------------------------------------- H1–H3
    wb = pd.read_parquet(C.PROCESSED / "wb_gdp.parquet")
    d = summary.dropna(subset=["rel_abs_mean"]).merge(
        wb[wb["year"] == 2020][["iso3", "gdp_pc_usd"]], on="iso3", how="left")
    d["log_gdp"] = np.log(d["gdp_pc_usd"].clip(lower=100))
    tests = []

    # H1: GDP → revision magnitude
    m1 = smf.ols("rel_abs_mean ~ log_gdp", data=d).fit()
    tests.append(dict(test="H1: GDP per capita (log) → relative revision magnitude",
                      coefficient=m1.params["log_gdp"], p_value=m1.pvalues["log_gdp"],
                      ci_low=m1.conf_int().loc["log_gdp", 0],
                      ci_high=m1.conf_int().loc["log_gdp", 1],
                      n=int(m1.nobs),
                      verdict="supported (high-income countries revise less)" if m1.pvalues["log_gdp"] < 0.05 and m1.params["log_gdp"] < 0
                      else ("supported (opposite direction: high-income countries revise more)" if m1.pvalues["log_gdp"] < 0.05 else "not supported (p≥0.05)")))

    # H2: off-grid vs on-grid revision magnitude (same country, same year)
    # Off-grid 2024 capacity comes from the authoritative panel; the on-grid comparator and 2021 comparator use the generic cross-version table.
    i24 = pd.read_parquet(C.PROCESSED / C.GENERIC_IRENA_FILENAME)
    i21 = pd.read_parquet(C.PROCESSED / "irena_2021_clean.parquet")
    ref = pd.read_parquet(C.PROCESSED / "country_reference.parquet")[["iso3", "irena_name"]]
    off_cells = cells[cells["revision_class"] == "revised"].copy()
    off_cells["rel"] = (off_cells["revision"].abs() /
                        off_cells[["cap_2021", "cap_2024"]].abs().max(axis=1))
    off = off_cells["rel"]
    v24 = i24[(i24["year"] <= 2020) &
              (i24["producer_type"] == "On-grid electricity")]
    v21 = i21[(i21["year"] <= 2020) &
              (i21["producer_type"] == "On-grid electricity")]
    s24 = v24.groupby(["iso3", "year", "tech_family"])["capacity_mw"].sum().rename("c24").reset_index()
    s21 = (v21.groupby(["irena_name", "year", "tech_family"])["capacity_mw"].sum().rename("c21").reset_index()
           .merge(ref, on="irena_name", how="left").dropna(subset=["iso3"]))
    mm = s24.merge(s21, on=["iso3", "year", "tech_family"], how="outer")
    mm["c21"] = mm["c21"].fillna(0.0); mm["c24"] = mm["c24"].fillna(0.0)
    both = mm[(mm["c21"] > R.EPS) & (mm["c24"] > R.EPS)].copy()
    both["rel"] = (both["c24"] - both["c21"]).abs() / both[["c21", "c24"]].max(axis=1)
    on = both["rel"]
    t2 = stats.mannwhitneyu(off, on, alternative="greater")
    tests.append(dict(test="H2: off-grid revision magnitude > on-grid (Mann-Whitney U, one-sided)",
                      coefficient=off.median() - on.median(), p_value=t2.pvalue,
                      ci_low=np.nan, ci_high=np.nan, n=int(len(off) + len(on)),
                      verdict="supported (off-grid revision heavier)" if t2.pvalue < 0.05 else "not supported (p≥0.05)"))

    # H2b: same-system control — separating "off-grid revision" from the "2021→2024 product-switch/scope-rearrangement" contribution.
    # The current H2 off-grid side is a cross-product comparison (authoritative off-grid panel 2024 vs generic 2021),
    # while the on-grid side is same-system (generic 2024 vs generic 2021). A same-system off-grid control is added here.
    off24 = i24[(i24["year"] <= 2020) &
                (i24["producer_type"] == "Off-grid electricity")]
    off21 = i21[(i21["year"] <= 2020) &
                (i21["producer_type"] == "Off-grid electricity")]
    o24 = (off24.groupby(["iso3", "year", "tech_family"])["capacity_mw"]
           .sum().rename("c24").reset_index())
    o21 = (off21.groupby(["irena_name", "year", "tech_family"])["capacity_mw"]
           .sum().rename("c21").reset_index()
           .merge(ref, on="irena_name", how="left").dropna(subset=["iso3"]))
    oo = o24.merge(o21, on=["iso3", "year", "tech_family"], how="outer")
    oo["c21"] = oo["c21"].fillna(0.0)
    oo["c24"] = oo["c24"].fillna(0.0)
    oo_both = oo[(oo["c21"] > R.EPS) & (oo["c24"] > R.EPS)].copy()
    oo_both["rel"] = ((oo_both["c24"] - oo_both["c21"]).abs()
                      / oo_both[["c21", "c24"]].max(axis=1))
    off_same = oo_both["rel"]

    groups = {
        "offgrid_cross_system": off,        # authoritative off-grid 2024 vs generic 2021 (current H2)
        "offgrid_same_system": off_same,    # generic 2024 vs generic 2021
        "ongrid_same_system": on,           # generic 2024 vs generic 2021
    }
    comp_rows = []
    for name, vals in groups.items():
        comp_rows.append({"group": name, "n": int(len(vals)),
                          "median_rel": float(vals.median()),
                          "mean_rel": float(vals.mean()),
                          "p75_rel": float(vals.quantile(0.75))})
    p_same = stats.mannwhitneyu(off_same, on, alternative="greater").pvalue
    p_switch = stats.mannwhitneyu(off, off_same, alternative="greater").pvalue
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(C.TABLES / "revision_system_comparison.csv", index=False)
    print("\n  H2 same-system control (separating the product-switch contribution; same-system at tech_family granularity):")
    for _, r in comp.iterrows():
        print(f"    {r['group']:24s} n={int(r['n']):6d}  median rel={r['median_rel']:.3f}")
    print(f"    same-system off-grid > same-system on-grid: p={p_same:.4g}")
    print(f"    cross-system off-grid > same-system off-grid (product-switch increment): p={p_switch:.4g}")

    tests.append(dict(test="H2b-a: same-system off-grid revision magnitude > same-system on-grid (Mann-Whitney U, one-sided)",
                      coefficient=float(off_same.median() - on.median()), p_value=p_same,
                      ci_low=np.nan, ci_high=np.nan, n=int(len(off_same) + len(on)),
                      verdict="supported (off-grid still heavier within the same system)" if p_same < 0.05 else "not supported (p≥0.05)"))
    tests.append(dict(test="H2b-b: cross-system off-grid > same-system off-grid (2021→2024 product-switch increment, one-sided)",
                      coefficient=float(off.median() - off_same.median()), p_value=p_switch,
                      ci_low=np.nan, ci_high=np.nan, n=int(len(off) + len(off_same)),
                      verdict="product-switch increment significant" if p_switch < 0.05 else "product-switch increment not significant (p≥0.05)"))

    # H3: regional differences (ANOVA)
    cm = summary.reset_index().merge(
        cells.drop_duplicates("iso3")[["iso3", "irena_name"]], on="iso3", how="left")
    cm = cm.merge(pd.read_parquet(C.PROCESSED / "country_reference.parquet")[["iso3", "region"]], on="iso3", how="left")
    cm = cm.dropna(subset=["rel_abs_mean", "region"])
    groups = [g["rel_abs_mean"].values for _, g in cm.groupby("region")]
    groups = [g for g in groups if len(g) >= 5]
    f3, p3 = stats.f_oneway(*groups)
    tests.append(dict(test="H3: revision magnitude differs across regions (one-way ANOVA)",
                      coefficient=f3, p_value=p3, ci_low=np.nan, ci_high=np.nan,
                      n=int(cm.shape[0]),
                      verdict="supported (regions differ significantly)" if p3 < 0.05 else "not supported (p≥0.05)"))

    hdf = pd.DataFrame(tests)
    hdf.to_csv(C.TABLES / "revision_hypothesis_tests.csv", index=False)
    print("\n  Hypothesis tests:")
    for _, r in hdf.iterrows():
        print(f"    {r['test']}")
        print(f"      coefficient={r['coefficient']:.4f}  p={r['p_value']:.4g}  n={r['n']}  → {r['verdict']}")

    # Hoesly & Smith benchmark comparison
    nonzero = (cells["revision_class"].isin(["revised", "new_reporting"])).sum()
    total = len(cells)
    hs = pd.DataFrame([{
        "metric": "share of non-empty cells touched at least once between 2021→2024",
        "irena_this_study": nonzero / total,
        "hoesly_smith_2018_un_energy": 0.70,
        "note": "Hoesly & Smith's annual tracking construct is 'share of non-zero points revised within one year ≈ 70%'; "
                "this sample is a three-year-span off-grid subset with a different construct, a magnitude reference only.",
    }])
    hs.to_csv(C.TABLES / "revision_benchmark.csv", index=False)
    print(f"\n  Against the Hoesly & Smith (2018) benchmark: this sample's three-year non-empty touch rate "
          f"{nonzero/total:.1%} (their annual construct ≈70%)")

    top = summary.nlargest(10, "rel_abs_mean")
    print("\n  Top 10 most heavily revised countries (mean |Δ|/max(|old|,|new|)):")
    for _, r in top.iterrows():
        print(f"    {r['iso3']} {r['irena_name']:26s} rel={r['rel_abs_mean']:.1%} "
              f"n={int(r['n_cells'])} σ={r['revision_rate_sigma']:.3f}")
    print("=" * 78)

    C.write_sidecar("revision_country.csv",
                    ["IRENA 2021 vs 2024 aligned cell by cell (2024 off-grid capacity from the authoritative panel; 2021 generic as cross-version comparison only)",
                     "revision rate + relative magnitude |Δ|/max(|old|,|new|) (robustified)",
                     "LogNormal fit (μ, σ); H1/H2/H3 hypothesis tests; Hoesly & Smith benchmark comparison"],
                    "Revision-history meta-science: country revision summary and test results",
                    [C.OFFGRID_PANEL_FILENAME, "irena_2021_clean.parquet",
                     C.GENERIC_IRENA_FILENAME, "wb_gdp.parquet"],
                    ["revision_cells.csv", "revision_country.csv",
                     "revision_hypothesis_tests.csv", "revision_benchmark.csv",
                     "revision_system_comparison.csv"],
                    extra={"rows": len(summary)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
