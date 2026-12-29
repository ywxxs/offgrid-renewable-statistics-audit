
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
13_b_integration.py — RePipeline reuse: empirical population σ + Ember non-same-progeny generation check
=============================================================================
(landing v1 §1.2 "B builds the generic ETL pipeline first; A and C import it directly")

Among RePipeline's (../B/) products, three are directly usable upgrade inputs for A:

1. **multi-source population fusion σ** (B: tables/population_cross_source_sigma.csv, 184 countries)
   — per-country log-residual standard deviation of UN WPP vs World Bank WDI.
   A's layer-05 Monte Carlo previously used the documented constant POP_REL_SIGMA = 0.5%;
   this module replaces it with per-country measured σ (constant fallback when missing), re-runs the propagation and compares CI changes.
2. **Ember generation series** (B: data/processed/generation_long.parquet, 215 countries 1920–2025)
   — Ember is independent of the IRENA lineage, the **non-same-progeny** check source required by v2 §1.4.
   Cross-source reconciliation of A's IRENA 2024 country generation (hydro/solar PV/wind/bioenergy).
3. **implied capacity factors** (B: tables/implied_capacity_factors.csv, 6,740 cells)
   — CF implied by Ember generation / IRENA installations, cross-validated against the ladder's technology CFs.

Outputs
----
tables/population_sigma_empirical.csv     per-country population σ (from B)
tables/sdg7_b1_with_ci_empirical.csv     Monte Carlo 95% CI with empirical σ
tables/ember_vs_irena_generation.csv     Ember vs IRENA country generation reconciliation + attribution
tables/cf_cross_validation.csv           ladder CF vs B's implied CF cross-validation
figures/fig19_population_sigma.png       population σ distribution
figures/fig20_ember_irena_reconciliation.png  Ember vs IRENA reconciliation scatter
"""
from __future__ import annotations
import journal_style  # noqa: E402

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC

PROCESSED, TABLES = CC.PROCESSED, CC.TABLES
FIGURES = CC.FIGURES
RNG = np.random.default_rng(7)

# fallback constant when population σ is missing (consistent with layer 05)
POP_FALLBACK_SIGMA = 0.005


def _b(path: Path) -> Path | None:
    """Return the B-side path if it exists, else raise with a clear message."""
    if path.exists():
        return path
    print(f"  [warn] RePipeline product missing: {path.name} (skipping this integration item)")
    return None


# ---------------------------------------------------------------- 1. population σ
def population_sigma() -> pd.DataFrame:
    """Load B's population cross-source sigma table (same-progeny fusion, no sqrt-2 division)."""
    p = _b(CC.B_TABLES / "population_cross_source_sigma.csv")
    if p is None:
        return pd.DataFrame(columns=["iso3", "sigma_pop_pct", "sigma_pop_rel"])
    df = pd.read_csv(p)
    df["sigma_pop_rel"] = df["sigma_pop_pct"] / 100.0
    df["sigma_used"] = np.where(
        (df["sigma_pop_rel"] > 0) & np.isfinite(df["sigma_pop_rel"]),
        df["sigma_pop_rel"], POP_FALLBACK_SIGMA)
    df.to_csv(TABLES / "population_sigma_empirical.csv", index=False)
    q = df["sigma_pop_pct"].describe(percentiles=[.5, .9, .95])
    print(f"  empirical population σ (B fusion, {len(df)} countries): median {q['50%']:.4f}%, "
          f"90th percentile {q['90%']:.2f}%, 95th percentile {q['95%']:.2f}%")
    print(f"    → sensitivity comparator for the production model's population σ (fallback {POP_FALLBACK_SIGMA:.1%} when missing)")
    return df


# ---------------------------------------------------------------- 2. Monte Carlo re-run (empirical σ)
def mc_with_empirical_sigma(sig: pd.DataFrame) -> pd.DataFrame:
    """Population-sigma sensitivity around the production hierarchical model."""
    base = pd.read_csv(TABLES / "sdg7_b1_with_ci.csv")
    d = base.copy()
    d = d.merge(sig[["iso3", "sigma_used"]], on="iso3", how="left")
    d["sigma_used"] = d["sigma_used"].fillna(POP_FALLBACK_SIGMA)
    d["cap_mw"] = (d["total_renewable_capacity_w_per_capita"]
                   * d["pop"] / 1e6)
    d = d.dropna(subset=["cap_mw", "pop", "sigma_log_cap_total"]).copy()
    d = d[(d["cap_mw"] > 0) & (d["pop"] > 0)].reset_index(drop=True)

    rng = np.random.default_rng(2026)
    B = 4000
    n = len(d)
    point = np.full(n, np.nan)
    lo = np.full(n, np.nan)
    hi = np.full(n, np.nan)
    reg_codes, reg_names = pd.factorize(d["region"])
    for start in range(0, n, 400):
        ch = np.arange(start, min(start + 400, n))
        m = len(ch)
        cap_noise = rng.normal(
            0, d["sigma_log_cap_total"].to_numpy()[ch, None], size=(m, B))
        region_shocks = rng.normal(0, 0.02, size=(len(reg_names), B))
        vintage_shock = rng.normal(0, 0.01, size=(1, B))
        cap_draws = d["cap_mw"].to_numpy()[ch, None] * np.exp(
            cap_noise + region_shocks[reg_codes[ch], :] + vintage_shock)
        pop_draws = d["pop"].to_numpy()[ch, None] * rng.lognormal(
            0, np.maximum(d["sigma_used"].to_numpy()[ch, None], 1e-6),
            size=(m, B))
        samples = cap_draws * 1e6 / pop_draws
        point[ch] = np.median(samples, axis=1)
        lo[ch] = np.percentile(samples, 2.5, axis=1)
        hi[ch] = np.percentile(samples, 97.5, axis=1)

    out = d[["iso3", "irena_name", "region", "year", "pop", "cap_mw",
             "sigma_log_cap_total", "sigma_used"]].copy()
    out["total_renewable_capacity_w_per_capita"] = point
    out["total_renewable_capacity_ci_low"] = lo
    out["total_renewable_capacity_ci_high"] = hi
    out.to_csv(TABLES / "sdg7_b1_with_ci_empirical.csv", index=False)
    w = (out["total_renewable_capacity_ci_high"]
         - out["total_renewable_capacity_ci_low"]) / out[
             "total_renewable_capacity_w_per_capita"]
    old = base.dropna(subset=["total_renewable_capacity_ci_low"])
    oldw = ((old["total_renewable_capacity_ci_high"]
             - old["total_renewable_capacity_ci_low"])
            / old["total_renewable_capacity_w_per_capita"])
    print(f"  population σ sensitivity comparison: {len(out)} country-years")
    print(f"    total-renewable CI median width: empirical population σ {w.median():.2%};"
          f"production model {oldw.median():.2%}")
    return out


# ---------------------------------------------------------------- 3. Ember non-same-progeny generation check
TECH_MAP = {  # Ember (OWID) technology → A's IRENA technology
    "hydropower": "Renewable hydropower",
    "solar_pv": "Solar photovoltaic",
    "wind": "Onshore wind energy",
    "bioenergy": "Solid biofuels",
}


def ember_reconciliation() -> pd.DataFrame:
    """Reconcile IRENA off-grid capacity against B's Ember-based generation series."""
    p = _b(CC.B_PROCESSED / "generation_long.parquet")
    if p is None:
        return pd.DataFrame()
    gen = pd.read_parquet(p)
    gen = gen[(gen["year"] >= 2010) & (gen["year"] <= 2023)]
    irena = pd.read_parquet(PROCESSED / CC.GENERIC_IRENA_FILENAME)
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[["iso3", "irena_name", "region"]]

    rows = []
    for etech, itech in TECH_MAP.items():
        e = (gen[gen["technology"] == etech]
             .groupby(["iso3", "year"])["generation_gwh"].sum().rename("ember_gwh"))
        i = (irena[(irena["technology"] == itech) &
                   (irena["producer_type"].isin(["On-grid electricity", "Off-grid electricity"]))]
             .groupby(["iso3", "year"])["generation_gwh"].sum().rename("irena_gwh"))
        m = pd.concat([e, i], axis=1).dropna()
        m = m[(m["ember_gwh"] > 1) & (m["irena_gwh"] > 1)]
        if not len(m):
            continue
        m["rel_diff"] = (m["irena_gwh"] - m["ember_gwh"]) / m.max(axis=1)
        m["ember_tech"] = etech
        m["irena_tech"] = itech
        rows.append(m.reset_index())
    res = pd.concat(rows, ignore_index=True)
    res = res.merge(ref, on="iso3", how="left")

    def attrib(r):
        """Attribute one reconciliation row to a category by its relative difference."""
        d = r["rel_diff"]
        if abs(d) <= 0.05:
            return "consistent"
        if d > 0.5:
            return "scope_or_vintage (IRENA>Ember>50%)"
        if d < -0.5:
            return "scope_or_vintage (Ember>IRENA>50%)"
        return "moderate_discrepancy"
    res["attribution"] = res.apply(attrib, axis=1)
    res = res.sort_values("rel_diff", key=np.abs, ascending=False)
    res.to_csv(TABLES / "ember_vs_irena_generation.csv", index=False)

    print(f"\n  Ember vs IRENA candidate out-of-lineage generation reconciliation: {len(res)} country-year-technology cells")
    dist = res["attribution"].value_counts()
    for k, v in dist.items():
        print(f"    {k:36s} {v} ({v/len(res):.0%})")
    by_tech = res.groupby("ember_tech")["rel_diff"].median()
    print("    median relative difference by technology (IRENA vs Ember):")
    for k, v in by_tech.items():
        print(f"      {k:12s} {v:+.1%}")
    return res


# ---------------------------------------------------------------- 4. CF cross-validation
def cf_cross_validation() -> pd.DataFrame:
    """Cross-validate implied capacity factors from B against the off-grid panel."""
    p = _b(CC.B_TABLES / "implied_capacity_factors.csv")
    if p is None:
        return pd.DataFrame()
    b = pd.read_csv(p, usecols=["iso3", "year", "technology", "capacity_factor"])
    b = b[(b["year"] >= 2019) & (b["year"] <= 2022)]
    med = b.groupby("technology")["capacity_factor"].median().rename("cf_b_implied")
    a = pd.read_csv(TABLES / "tech_capacity_factors.csv")
    aa = a.set_index("tech_family")[["cf_used"]].rename(columns={"cf_used": "cf_a_ladder"})
    # B's construct: Ember generation / IRENA installations; technology-name mapping
    name_map = {"solar_pv": "Solar PV", "wind": "Wind"}
    med.index = [name_map.get(i, i.title()) for i in med.index]
    out = aa.join(med, how="outer").dropna()
    out["ratio_a_over_b"] = out["cf_a_ladder"] / out["cf_b_implied"]
    out.to_csv(TABLES / "cf_cross_validation.csv")
    print("\n  CF cross-validation (ladder data-driven CF vs B's Ember/IRENA implied CF, 2019–2022):")
    for k, r in out.iterrows():
        print(f"    {k:12s} A={r['cf_a_ladder']:.3f}  B={r['cf_b_implied']:.3f}  "
              f"ratio={r['ratio_a_over_b']:.2f}")
    return out


# ---------------------------------------------------------------- figures
def make_figures(sig: pd.DataFrame, ember: pd.DataFrame) -> None:
    """Render the B-integration figures (population sigma, Ember reconciliation)."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    if len(sig):
        fig, ax = plt.subplots(figsize=(5.6, 3.4))
        ax.hist(sig["sigma_pop_pct"].clip(upper=5), bins=40, color="#10B981", alpha=0.85)
        ax.axvline(POP_FALLBACK_SIGMA * 100, color="k", ls="--", lw=1,
                   label=f"Constant assumption {POP_FALLBACK_SIGMA:.1%}")
        ax.set_xlabel("Multi-source population sigma (%)")
        ax.set_ylabel("Number of countries")
        ax.legend(frameon=False, fontsize=8)
        ax.set_title("Population uncertainty: constant assumption vs per-country empirical", fontsize=11)
        fig.savefig(FIGURES / "fig19_population_sigma.png", bbox_inches="tight")
        fig.savefig(FIGURES / "fig19_population_sigma.svg", bbox_inches="tight")
        plt.close(fig)
        print("\n    saved fig19_population_sigma")
    if len(ember):
        fig, ax = plt.subplots(figsize=(5.4, 5.2))
        for tech, col in [("hydropower", "#2D7FF9"), ("solar_pv", "#F59E0B"),
                          ("wind", "#10B981"), ("bioenergy", "#8B5CF6")]:
            s = ember[ember["ember_tech"] == tech]
            if not len(s):
                continue
            ax.scatter(np.log10(s["ember_gwh"]), np.log10(s["irena_gwh"]), s=12,
                       alpha=0.55, color=col, label=tech, edgecolor="none")
        lim = [-1, max(np.log10(ember["ember_gwh"]).max(),
                       np.log10(ember["irena_gwh"]).max()) + 0.3]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlabel("log10 Ember generation (GWh)")
        ax.set_ylabel("log10 IRENA generation (GWh)")
        ax.legend(frameon=False, fontsize=8)
        ax.set_title("Candidate cross-source check: Ember vs IRENA generation", fontsize=11)
        fig.savefig(FIGURES / "fig20_ember_irena_reconciliation.png", bbox_inches="tight")
        fig.savefig(FIGURES / "fig20_ember_irena_reconciliation.svg", bbox_inches="tight")
        plt.close(fig)
        print("    saved fig20_ember_irena_reconciliation")


# ---------------------------------------------------------------- main
def main() -> int:
    """Run the B-integration stage."""
    print("=" * 78)
    print("OffGrid-SDG7 · 13_b_integration — reusing RePipeline products")
    print("=" * 78)
    if not CC.B_AVAILABLE:
        print("  RePipeline directory unreachable, skipping")
        return 0
    sig = population_sigma()
    print()
    mc_with_empirical_sigma(sig)
    ember = ember_reconciliation()
    cf_cross_validation()
    make_figures(sig, ember)
    CC.write_sidecar("population_sigma_empirical.csv",
                     ["reuses RePipeline's UN WPP vs World Bank population reconciliation residual σ (sensitivity comparator)",
                      "the production Monte Carlo uses the documented population σ; this module provides a per-country empirical σ comparator",
                      "Ember (cleaned by B) vs generic IRENA generation reconciliation as an out-of-lineage check candidate",
                      "B's implied CF (Ember/IRENA) cross-validated against the ladder CF"],
                    "RePipeline reuse: empirical population σ and the non-same-progeny generation check",
                    ["../B/tables/population_cross_source_sigma.csv",
                     "../B/data/processed/generation_long.parquet",
                     "../B/tables/implied_capacity_factors.csv",
                     "sdg7_b1_with_ci.csv", "reconciliation_fusion.csv"],
                    ["population_sigma_empirical.csv", "sdg7_b1_with_ci_empirical.csv",
                     "ember_vs_irena_generation.csv", "cf_cross_validation.csv"],
                    extra={"source": "RePipeline (same-portfolio pipeline base, MIT)",
                           "generic_scope": CC.GENERIC_IRENA_SCOPE})
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
