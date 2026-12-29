#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
08_sdg7_ladder.py — SDG 7.b.1 accounting + conceptual ladder L1–L6 + installation–electrification descriptive association
=============================================================================
(v1 §4.0/§5.1/§5.3 + v2 deep-dive 8)

1. Conceptual ladder formalisation (v2 §8.1)
------------------------------
L1 nameplate = Σ technology nameplate capacity (MW)
L2 energy index = Σ technology capacity × CF_tech / global mean CF (not reliable capacity)
L3 generation = actual generation (GWh)
L4 available = L3 × (1 − line-loss rate) (8% line loss, typical World Bank T&D losses, documented constant)
L5 affordable = L4 per-capita electricity × assumed tariff / GDP per capita (energy burden, tariff constant 0.10 $/kWh, documented)
L6 modern energy services = multi-dimensional (electrification rate access_pct as one proxy, flagged as a proxy)
→ uncertainty grows with each rung (v2 §8.3); the table flags losses and assumptions at L4/L5.

2. Descriptive association (v2 §8.2)
------------------------
access_rate ~ log(per_cap_capacity) + region + region:log(per_cap_capacity)
Tests whether installations and electrification show regionally heterogeneous associations in unsaturated countries; never interpreted as causal effects.

Outputs
----
tables/conceptual_ladder.csv      per-country 2022 snapshot L1–L6
tables/tech_capacity_factors.csv  per-technology CF estimated from IRENA global data (data-driven)
tables/capacity_access_association_by_region.csv
tables/ladder_consistency.csv     physical consistency of L1 vs L3 (L3 ≤ L1×8760)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC

PROCESSED, TABLES = CC.PROCESSED, CC.TABLES
warnings.filterwarnings("ignore")

# physical and economic constants (sources and rationale documented in METHOD.md)
GRID_LOSS_RATE = 0.08       # T&D line losses: World Bank typical 8% (developing-country range 5–15%)
ASSUMED_PRICE_USD_KWH = 0.10  # assumed off-grid/hybrid electricity price (upper edge of the GOGLA/IRENA off-grid solar range)
YEAR = 2022                 # snapshot year (2023 data coverage is narrower)


def estimate_tech_cf() -> pd.DataFrame:
    """Estimate technology CFs from the generic IRENA global generation / (on-grid+off-grid) capacity ratio (total-renewable construct)."""
    df = pd.read_parquet(PROCESSED / CC.GENERIC_IRENA_FILENAME)
    d = df[(df["year"].between(2019, 2022)) &
           (df["re_flag"] == CC.RE_GROUP) &
           (df["producer_type"].isin(["On-grid electricity", "Off-grid electricity"])) &
           CC.renewable_leaf_mask(df)]
    g = (d.groupby("tech_family")
          .agg(gen_gwh=("generation_gwh", "sum"), cap_mw=("capacity_mw", "sum")).reset_index())
    g["cf_actual"] = g["gen_gwh"] * 1000 / (g["cap_mw"] * CC.HOURS_PER_YEAR)
    # per-technology 2019–2022 global average; PV cross-covered by module 06's GHI physical derivation
    ghi = pd.read_csv(TABLES / "country_ghi.csv")
    g.loc[g["tech_family"] == "Solar PV", "cf_physics"] = float(ghi["cf_pv"].mean())
    g["cf_used"] = np.where(g["cf_actual"].between(0.02, 0.9), g["cf_actual"], g["cf_physics"])
    g = g[["tech_family", "gen_gwh", "cap_mw", "cf_actual", "cf_physics", "cf_used"]]
    g.to_csv(TABLES / "tech_capacity_factors.csv", index=False)
    print("  per-technology capacity factors (2019–2022 global actual generation/capacity ratio, PV augmented with GHI physical derivation):")
    for _, r in g.iterrows():
        print(f"    {r['tech_family']:14s} CF={r['cf_used']:.3f} "
              f"(actual {r['cf_actual']:.3f} / physics {r['cf_physics'] if pd.notna(r['cf_physics']) else float('nan'):.3f})")
    return g


def build_ladder(tcf: pd.DataFrame) -> pd.DataFrame:
    """Build the conceptual ladder table (nameplate, energy index, generation, available energy)."""
    df = pd.read_parquet(PROCESSED / CC.GENERIC_IRENA_FILENAME)
    ref = pd.read_parquet(PROCESSED / "country_reference.parquet")[["iso3", "irena_name", "region"]]
    pop = pd.read_parquet(PROCESSED / "owid_population.parquet").rename(
        columns={"Population": "population"})
    acc = pd.read_parquet(PROCESSED / "owid_access.parquet")
    gdp = pd.read_parquet(PROCESSED / "wb_gdp.parquet")

    d = df[(df["year"] == YEAR) &
           (df["re_flag"] == CC.RE_GROUP) &
           (df["producer_type"].isin(["On-grid electricity", "Off-grid electricity"])) &
           CC.renewable_leaf_mask(df)]
    # generic IRENA supplies total renewable nameplate/generation only;
    # the off-grid sub-indicator below is replaced by the canonical panel.
    # L1 nameplate & L3 generation
    agg = d.groupby(["iso3", "tech_family"], as_index=False).agg(
        cap_mw=("capacity_mw", "sum"), gen_gwh=("generation_gwh", "sum"))
    agg = agg.merge(tcf[["tech_family", "cf_used"]], on="tech_family", how="left")
    agg["cf_used"] = agg["cf_used"].fillna(0.35)  # conservative default (hydro-mean magnitude)
    agg["eff_mw"] = agg["cap_mw"] * agg["cf_used"]
    # note: the alias CC here avoids the module alias C shadowing the C(region) category operator in patsy formulas

    L = agg.groupby("iso3", as_index=False).agg(
        L1_nameplate_mw=("cap_mw", "sum"),
        L2_energy_index_mw=("eff_mw", "sum"),
        L3_generation_gwh=("gen_gwh", "sum"))
    off_panel = pd.read_parquet(PROCESSED / "offgrid_renewable_capacity_panel.parquet")
    off = (off_panel[off_panel["year"] == YEAR]
           .groupby("iso3", as_index=False)["capacity_mw"].sum()
           .rename(columns={"capacity_mw": "offgrid_mw"}))
    L = L.merge(off, on="iso3", how="left")

    L = L.merge(ref, on="iso3", how="left")
    L["capacity_basis"] = "year_end_approx"
    L = L.merge(pop[pop["year"] == YEAR][["iso3", "population"]], on="iso3", how="left")
    L = L.merge(acc[acc["year"] == YEAR][["iso3", "access_pct"]], on="iso3", how="left")
    L = L.merge(gdp[gdp["year"] == YEAR][["iso3", "gdp_pc_usd"]], on="iso3", how="left")
    # country-level empirical calibration of L4 line losses (World Bank EG.ELC.LOSS.ZS, latest value after 2015;
    # fallback to the documented 8% constant when missing), L4_loss_origin records each country's source
    try:
        loss = pd.read_parquet(PROCESSED / "wb_tnd_loss.parquet")
        loss = loss[loss["year"] >= 2015].sort_values("year").groupby("iso3")["tnd_loss_pct"].last()
        L = L.merge(loss.rename("tnd_loss_pct"), on="iso3", how="left")
    except FileNotFoundError:
        L["tnd_loss_pct"] = np.nan
    L["loss_used"] = (L["tnd_loss_pct"] / 100.0).clip(0.01, 0.40).fillna(GRID_LOSS_RATE)
    L["L4_loss_origin"] = np.where(L["tnd_loss_pct"].notna(), "wb_observed", "fallback_8pct")

    L = L[L["population"] > 0]
    # L4 uses actual generation only; when generation is missing, NaN is kept — no faking generation from the energy index.
    has_gen = L["L3_generation_gwh"].notna() & (L["L3_generation_gwh"] > 0)
    L["L4_available_gwh"] = np.where(
        has_gen, L["L3_generation_gwh"] * (1 - L["loss_used"]), np.nan)
    L["L4_method"] = np.where(has_gen, "actual_generation", "missing_generation")
    # L5 affordable: energy burden at the assumed tariff
    L["L4_kwh_per_capita"] = L["L4_available_gwh"] * 1e6 / L["population"]
    L["energy_cost_usd_pc"] = L["L4_kwh_per_capita"] * ASSUMED_PRICE_USD_KWH
    L["L5_energy_burden"] = L["energy_cost_usd_pc"] / L["gdp_pc_usd"]
    L["L5_affordable"] = np.where(
        L["L5_energy_burden"].notna(),
        (L["L5_energy_burden"] < 0.05).astype(float),
        np.nan,
    )
    # L6 modern energy services: multi-dimensional proxies (electrification rate + population without electricity)
    L["L6_access_pct"] = L["access_pct"]
    # per-capita indicators (SDG 7.b.1 construct)
    L["total_renewable_capacity_w_per_capita"] = L["L1_nameplate_mw"] * 1e6 / L["population"]
    L["renewable_energy_index_w_per_capita"] = L["L2_energy_index_mw"] * 1e6 / L["population"]
    L["offgrid_share_raw"] = L["offgrid_mw"] / L["L1_nameplate_mw"]
    L["offgrid_share"] = L["offgrid_share_raw"].where(L["offgrid_share_raw"] <= 1.0)
    L["offgrid_share_status"] = np.where(
        L["offgrid_share_raw"].isna(), "missing",
        np.where(L["offgrid_share_raw"] > 1.0, "scope_mismatch", "ok"))

    keep = ["iso3", "irena_name", "region", "population", "L1_nameplate_mw",
            "L2_energy_index_mw", "L3_generation_gwh", "L4_available_gwh", "L4_method",
            "loss_used", "L4_loss_origin", "capacity_basis",
            "L4_kwh_per_capita", "L5_energy_burden", "L5_affordable", "L6_access_pct",
            "offgrid_mw", "offgrid_share_raw", "offgrid_share", "offgrid_share_status",
            "total_renewable_capacity_w_per_capita", "renewable_energy_index_w_per_capita"]
    L = L[keep].sort_values("total_renewable_capacity_w_per_capita", ascending=False).reset_index(drop=True)
    L.to_csv(TABLES / "conceptual_ladder.csv", index=False)
    print(f"\n  conceptual ladder L1–L6: {len(L)} countries ({YEAR} snapshot)")
    # physical consistency: L3 ≤ L1×8760
    chk = L.dropna(subset=["L3_generation_gwh"])
    impossible = chk[chk["L3_generation_gwh"] * 1000.0 >
                      chk["L1_nameplate_mw"] * CC.HOURS_PER_YEAR * 0.95]
    chk[chk["L3_generation_gwh"] <= chk["L1_nameplate_mw"] * 8760 * 0.95]
    impl = impossible[["iso3", "irena_name", "L1_nameplate_mw", "L3_generation_gwh"]].copy()
    impl["layer"] = "L1→L3"
    impl["code"] = "generation_exceeds_nameplate"
    impl["reason"] = ("L3 generation exceeds L1 nameplate × 8760 × 0.95: physically inconsistent within the ladder,"
                      "suspected capacity/generation row scope mismatch")
    impl.to_csv(TABLES / "ladder_consistency.csv", index=False)
    print(f"  ladder physical consistency: {len(impossible)}/{len(chk)} countries exceed the L1 physical ceiling")
    n_obs = int((L["L4_loss_origin"] == "wb_observed").sum())
    print(f"  L4 line losses: {n_obs}/{len(L)} countries use measured World Bank values (median "
          f"{L.loc[L['L4_loss_origin']=='wb_observed','loss_used'].median():.1%}), "
          f"the rest fall back to the {GRID_LOSS_RATE:.0%} constant")
    return L


def capacity_access_association(L: pd.DataFrame) -> pd.DataFrame:
    """Descriptive region-heterogeneous association; not a causal effect."""
    d = L.dropna(subset=["L6_access_pct", "total_renewable_capacity_w_per_capita"]).copy()
    d["access_pct"] = d["L6_access_pct"]
    d["log_cap"] = np.log(d["total_renewable_capacity_w_per_capita"].clip(lower=1e-3))
    # split sample: only unsaturated countries (access < 95%) can identify marginal effects
    unsat = d[d["access_pct"] < 95]
    m_full = smf.ols("access_pct ~ log_cap + C(region)", data=d).fit()
    m_int = smf.ols("access_pct ~ log_cap * C(region)", data=unsat).fit()
    rows = []
    regions = sorted(d["region"].dropna().unique())
    ref_region = regions[0]  # patsy reference category (alphabetically first, no interaction terms)
    for reg in regions:
        key = f"log_cap:C(region)[T.{reg}]"
        if reg == ref_region:
            coef, p = 0.0, np.nan
            base_p = m_int.pvalues["log_cap"]
            rows.append({"region": reg, "association_slope": m_int.params["log_cap"],
                         "p_value": base_p, "n": int((unsat["region"] == reg).sum()),
                         "verdict": "significant (reference category)" if base_p < 0.05 else "not significant"})
            continue
        coef = m_int.params.get(key, np.nan)
        p = m_int.pvalues.get(key, np.nan)
        if not np.isfinite(coef):
            continue
        rows.append({"region": reg, "association_slope": m_int.params["log_cap"] + coef,
                     "p_value": p, "n": int((unsat["region"] == reg).sum()),
                     "verdict": "significant" if (np.isfinite(p) and p < 0.05) else "not significant"})
    res = pd.DataFrame(rows).sort_values("association_slope", ascending=False)
    res.to_csv(TABLES / "capacity_access_association_by_region.csv", index=False)
    print("\n  descriptive association (access < 95% unsaturated subsample, log per-capita renewable installations → electrification rate):")
    print(f"    full-sample baseline slope = {m_full.params['log_cap']:.2f} (p={m_full.pvalues['log_cap']:.2g}, n={int(m_full.nobs)})")
    for _, r in res.iterrows():
        print(f"    {r['region']:28s} β={r['association_slope']:.2f} p={r['p_value']:.3g} "
              f"n={r['n']} → {r['verdict']}")
    return res


def main() -> int:
    """Run the SDG 7.b.1 ladder stage."""
    print("=" * 78)
    print("OffGrid-SDG7 · 08_sdg7_ladder — SDG 7.b.1 accounting and the conceptual ladder")
    print("=" * 78)
    tcf = estimate_tech_cf()
    L = build_ladder(tcf)
    capacity_access_association(L)
    print("=" * 78)
    CC.write_sidecar("conceptual_ladder.csv",
                    ["L1 nameplate → L2 effective (data-driven CF) → L3 generation → L4 available (−8% line losses)"
                     " → L5 affordable ($0.10/kWh × GDP) → L6 services (access proxy)",
                     "CF estimated from IRENA 2019–2022 global generation/capacity ratios; PV augmented with PV-GIS GHI physical derivation",
                     f"constants: GRID_LOSS={GRID_LOSS_RATE}, PRICE={ASSUMED_PRICE_USD_KWH} $/kWh, YEAR={YEAR}"],
                    "SDG 7 conceptual ladder L1–L6 (per-country snapshot)",
                    ["irena_2024_clean.parquet", "owid_population.parquet",
                     "owid_access.parquet", "wb_gdp.parquet", "country_ghi.csv",
                     "offgrid_renewable_capacity_panel.parquet"],
                    ["conceptual_ladder.csv", "tech_capacity_factors.csv",
                     "capacity_access_association_by_region.csv", "ladder_consistency.csv"],
                    extra={"rows": len(L), "generic_scope": CC.GENERIC_IRENA_SCOPE,
                           "offgrid_scope": CC.OFFGRID_PANEL_SCOPE})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
