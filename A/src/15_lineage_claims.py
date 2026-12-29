
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
15_lineage_claims.py — provenance audit + claim register + global aggregate CI
==============================================================
(Methodisation of the "same-progeny warning" of v2 deep-dive 1 §1.4, plus
upgrades 2/3/4 suggested in review.)

1. Provenance audit (lineage audit) — A's headline methodology (deepening v1 §2.2)
-----------------------------------------------------------------
Decomposes "two-source agreement" into two falsifiable signatures:
  - **same-progeny copy signature**: median observed log-residual ~ 0 and sigma -> 0 (r >= 0.99)
    -> not independent validation; fusion must down-weight / merge the cluster
    (the IRENA <-> UN pair of this study is the example, r = 0.9999)
  - **independent measurement signature**: small median residual but clearly non-zero sigma
    (a small systematic shift)
    -> an independent noisy observation of the truth, usable for cross-validation
    (the Ember <-> IRENA pair of this study is the example)

Falsifiable criteria: median |log ratio|, residual sigma, and the upstream statement of
the two sources' metadata (the UN 7.b.1 documentation states "fed by IRENA" -> metadata exposes provenance).

2. Claim register
-------------------------------
One row per claim = "claim | hard-numbered evidence | what data would overturn it | status".
A reviewer re-checks the evidence first — scattered findings become scientific evidence.

3. Global aggregate CI
-----------------
Reuses the Monte Carlo engine at the global aggregate: 2022 global per-capita renewable
capacity (W/person) with a 95% CI, against the COP28 "triple renewable capacity by 2030
(~11,000 GW)" target reference line, answering whether the current gap to the target is
within uncertainty.

Outputs
----
tables/lineage_audit.csv            provenance audit verdict table (per source pair)
tables/claim_register.csv           claim register
tables/global_aggregate_ci.csv      global aggregate CI
figures/fig22_lineage_audit.png     provenance-audit signature figure
figures/fig23_global_target_gap.png global progress vs 2030 target (with CI)
"""
from __future__ import annotations
import journal_style  # noqa: E402

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC

T, P, F = CC.TABLES, CC.PROCESSED, CC.FIGURES
RNG = np.random.default_rng(2026)
POP_FALLBACK_SIGMA = 0.005


# ---------------------------------------------------------------- provenance audit
def lineage_audit() -> pd.DataFrame:
    """Compute provenance signatures for the source pairs: median log-residual, sigma, Pearson r -> verdict."""
    rows = []

    def add(pair, a, b, upstream_note):
        """Register one correlation pair with its upstream-provenance note."""
        a = a[(a > 0) & np.isfinite(a)]
        b = b[(b > 0) & np.isfinite(b)]
        m = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
        if len(m) < 50:
            return
        lr = np.log(m["b"] / m["a"])
        r = float(m["a"].corr(m["b"]))
        med = float(np.median(np.abs(lr)))
        sig = float(lr.std())
        tail = float((np.abs(lr) > 0.5).mean())
        # Criteria (thresholds declared explicitly, falsifiable): **upstream metadata first, statistics corroborate**
        up = upstream_note.lower()
        if ("fed by irena" in up or "same excel file" in up
                or "same source" in up):
            verdict = "same_progeny_copy (same-progeny copy: not independent validation)"
            action = ("merge into one cluster; never counts as independent validation; "
                      "sigma is set by the tail, the verdict is unchanged")
        elif "same institution" in up or "vintage" in up:
            verdict = "same_institution_vintage (same institution, different vintage: a revision object, not independent validation)"
            action = "analyse as revision/vintage drift; never counts as independent validation"
        elif r > 0.99 and sig < 0.02:
            verdict = "same_progeny_copy (same-progeny copy: not independent validation)"
            action = "merge into one cluster; never counts as independent validation"
        elif med < 0.05 and tail > 0.05:
            verdict = "independent with tail outliers"
            action = "cross-validation; fuse after country-level attribution"
        elif med < 0.05 and sig < 0.5:
            verdict = "independent measurement (small shift + finite noise)"
            action = "cross-validation; joins inverse-variance fusion"
        else:
            verdict = "large systematic gap (needs definition attribution)"
            action = "attribute scope (range/year/definition) before fusion"
        rows.append({"source_pair": pair, "n": int(len(m)),
                     "pearson_r": round(r, 4),
                     "median_abs_log_ratio": round(med, 4),
                     "residual_sigma": round(sig, 4),
                     "tail_share_gt50pct": round(tail, 4),
                     "upstream_note": upstream_note,
                     "verdict": verdict, "action": action})

    # Pair 1: IRENA detail recomputation vs UN official
    attr = pd.read_csv(T / "reconciliation_attribution.csv")
    add("IRENA-2024 detail vs UN-SDG 7.b.1",
        attr["s1_irena_detail_wc"], attr["s3_un_official_wc"],
        "UN SDG 7.b.1 metadata states 'fed by IRENA' — same progeny exposed")
    # Pair 2: IRENA detail vs published values (the attribution table holds only s1/s3; take from multi_source_wide)
    w = pd.read_csv(T / "multi_source_wide.csv")
    add("IRENA-2024 detail vs IRENA-published 7.b.1",
        w["s1_irena_detail_wc"], w["s2_irena_published_wc"],
        "Inside the same Excel file (detail rows vs published rows)")
    # Pair 3: Ember vs IRENA generation (from layer 13)
    emb = pd.read_csv(T / "ember_vs_irena_generation.csv")
    add("Ember vs IRENA (generation)",
        emb["ember_gwh"], emb["irena_gwh"],
        "Ember compiled from national official data / industry reports — independent of the IRENA lineage")
    # Pair 4: cross-vintage (Ember 2022 vs current)
    mv = pd.read_csv(T / "multivintage_revision_rates.csv")
    ecur = mv[mv["channel"] == "Ember 2022→current(2026)"]
    add("Ember-2022 vs Ember-current (vintage drift)",
        ecur["value_old"], ecur["value_new"],
        "Same institution, different vintage — the revision itself is the measured object")

    res = pd.DataFrame(rows)
    res.to_csv(T / "lineage_audit.csv", index=False)
    print("  Provenance audit (lineage audit):")
    for _, r in res.iterrows():
        print(f"    {r['source_pair']:42s} r={r['pearson_r']:.4f} "
              f"med|log ratio|={r['median_abs_log_ratio']:.3f} σ={r['residual_sigma']:.3f}")
        print(f"      → {r['verdict']}")
    return res


# ---------------------------------------------------------------- claim register
CLAIMS = [
    ("C1", "Revision instability is a major quality problem of off-grid statistics, but it cannot be attributed to a single missingness mechanism",
     "Cross-source reconciliation 4,409/4,839 consistent; H2 off-grid revision heavier than on-grid p=2.42e-98; penumbra H4 sign reversal β=+0.0584 p=2.16e-07",
     "Overturned if a future IRENA edition shows no off-grid/on-grid revision difference or a reversed one"),
    ("C2", "Multi-source agreement is not independent validation (UN 7.b.1 is fed by IRENA)",
     "UN vs IRENA detail correlation ~0.9999, published column ~0.9934; provenance audit verdict same_progeny_copy; metadata directly exposes the supply relationship",
     "If UN compiled independently and r were still ~1, this would not be 'same progeny' evidence (re-classify as coincidental agreement)"),
    ("C3", "The Ember-IRENA difference is consistent with independent measurement, but independence still needs metadata proof",
     "6,018 cells: median difference hydro +0.0%, solar PV −0.4%, wind −0.1%; statistical signatures cannot prove provenance independence alone",
     "If upstream metadata shows Ember copies IRENA directly, re-classify as same progeny; if residuals correlate systematically with country size/income, re-attribute"),
    ("C4", "Revision rates differ across institutions and vintages, but cross-scope comparison is descriptive",
     "Four-channel >5% revision shares: IRENA 48.8% > Ember-archive 21.0% > Ember-vintage 17.7% > BP 7.1%",
     "Withdraw the institutional-culture explanation if the ladder disappears after unifying year windows, technology sets and missingness rules"),
    ("C5", "Nameplate capacity and the irradiation-normalised energy output index rank countries differently",
     "PV-GIS physical derivation: ranking differences ECU −13, PNG −12, CRI −11; global L2/L1 ≈ 39%",
     "If the reversal disappears under time-matched capacity value or ELCC, restrict the claim to the energy index, not reliable capacity"),
    ("C6", "In the unsaturated-country sample, per-capita renewable installations associate heterogeneously with electrification by region",
     "Cross-sectional OLS: Africa association slope +5.51pp, p=0.00413, n=47; not a causal marginal contribution",
     "Withdraw the strong interpretation if the association vanishes after adding grid reliability, prices, governance or policy variables, or if reverse causality appears"),
    ("C7", "The two capacity-factor estimates agree closely but do not constitute independent validation",
     "Solar PV A=0.134 vs B=0.138 (ratio 0.97); Wind A=0.257 vs B=0.245 (ratio 1.05)",
     "If the two routes share an upstream or method assumption, they are a consistency check only; deviations >20% require attribution first"),
    ("C8", "The 8% fallback line loss of conceptual-ladder L4 is below the level of most countries with measurements",
     "World Bank measured median line loss 9.8% across 148 countries, above the 8% constant",
     "If most measured line losses fall below 8%, change the constant to a conservative estimate"),
    ("C9", "Population error is not the only bottleneck of current uncertainty",
     "The hierarchical model separates country revision, region-year-vintage common, version common and population error; off-grid CI median width 31.1%",
     "Re-assess if capacity error proves negligible and population error dominates on independent population truth"),
    ("C10", "Off-grid statistics show detectable temporal structural breakpoints, but the mechanism is unidentified",
     "PELT+Chow: 167 significant breakpoints, concentrated in 2014 and 2019; deployment pulses, revisions and method changes still need separating",
     "Attribution fails if breakpoint years are unrelated to the IRENA publication calendar (uniformly distributed)"),
    ("C11", "Physical validation identifies scope, unit or technology-mismatch candidates but cannot alone prove real errors",
     "1,939 CF>0.95 flags; 3,711 generation-without-capacity flags, all keeping attribution and scope labels",
     "Correct the attribution if flags are shown to come from legitimate special scopes (CHP, cogeneration, classification differences)"),
    ("C12", "Rankings should carry CIs: the distinguishability of top ranks is limited and error-model dependent",
     "The 2022 ranking covers 81 countries; 6 of the 10 shared-shock pairwise comparisons in the top five are distinguishable at the 95% level",
     "Re-assess if a better error model narrows CIs enough to make most top-five pairwise comparisons distinguishable"),
    ("C13", "Revisions are somewhat predictable but only weakly: 2021-time-point quality features give a weak early warning",
     "RF 5-fold CV AUC=0.566 (best tuned 0.575), hit rate 60.4%; sample of only 101 countries, no temporal extrapolation",
     "Withdraw the early-warning tool claim if AUC falls to ≤0.55 under temporal extrapolation or a new vintage"),
    ("C14", "The provenance correction changes uncertainty: same-progeny agreement must not be counted as independent evidence strength",
     "Total-renewable indicator (SDG 7.b.1) honest CI median 25.4% after provenance merging vs naive pseudo-independent 14.6%; the fusion σ is dominated by the revision-history floor (0.0645), a ratio near √3 (1.732) — a pseudo-replication cost, not an independent effect size; the off-grid sub-indicator is single-source and uses revision propagation (31.1%)",
     "Provenance merging becomes unnecessary if the median within-cluster dispersion is ~0 and metadata proves the three sources independent"),
    ("C15", "Under a 2015–2022 CAGR baseline extrapolation, 2030 capacity falls below the COP28 target",
     "2015–2022 reporting-country CAGR 7.65% → baseline bootstrap ~6,693 GW; the 11,000 GW target lies above the baseline pathway",
     "Re-assess if 2023–2025 actual growth or policy shifts the baseline up significantly; the target must not be called mathematically unreachable"),
]


def claim_register() -> pd.DataFrame:
    """Build the lineage claim register with evidence and statuses (C1-C15)."""
    bounded = {"C1", "C3", "C4", "C5", "C6", "C7", "C9", "C10", "C13", "C15"}
    rows = [dict(id=c[0], claim=c[1], evidence=c[2], falsifier=c[3],
                 status=("bounded / under validation" if c[0] in bounded
                         else "evidenced (within this dataset)"))
            for c in CLAIMS]
    df = pd.DataFrame(rows)
    df.to_csv(T / "claim_register.csv", index=False)
    print(f"\n  Claim register: {len(df)} claims (each with hard-numbered evidence + falsifier)")
    for _, r in df.iterrows():
        print(f"    {r['id']}  {r['claim'][:44]}…")
    return df


# ---------------------------------------------------------------- global aggregate CI
def global_aggregate_ci() -> pd.DataFrame:
    """Global per-capita renewable capacity (2022) with CI, against the COP28 tripling target reference line."""
    sig = pd.read_csv(T / "population_sigma_empirical.csv")
    fus = pd.read_csv(T / "reconciliation_fusion.csv")
    d = fus[fus["year"] == 2022].dropna(subset=["fused_wc"])
    d = d.merge(sig[["iso3", "sigma_used"]], on="iso3", how="left")
    d["sigma_used"] = d["sigma_used"].fillna(POP_FALLBACK_SIGMA)
    d["cap_rel_sigma"] = ((np.log(d["fused_ci_high"]) - np.log(d["fused_ci_low"])) / (2 * 1.96))
    d = d.dropna(subset=["population"])
    d = d[d["population"] > 0]

    # COP28 target: 11,000 GW of global renewable capacity in 2030 (~3x the 2022 ~3,400 GW).
    # Converted to a per-capita reference line (UN WPP 2022 world population)
    world_pop = float(d["population"].sum())
    # 2022 baseline global total capacity (this study's construct, IRENA RE)
    cap2022_gw = float((d["fused_wc"] * d["population"] / 1e6).sum() / 1000)
    target_gw = 11000.0  # COP28 renewable-energy 2030 tripling target (public pledge)

    B = 4000
    n = len(d)
    totals = np.zeros(B)
    capv = (d["fused_wc"] * d["population"] / 1e6).to_numpy(dtype=float)
    cap_sig = np.nan_to_num(d["cap_rel_sigma"].to_numpy(dtype=float), nan=0.20)
    reg_codes, reg_names = pd.factorize(d["region"])
    region_shocks = RNG.normal(0, 0.02, size=(len(reg_names), B))
    vintage_shock = RNG.normal(0, 0.01, size=(1, B))
    for start in range(0, n, 60):
        ch = np.arange(start, min(start + 60, n))
        m = len(ch)
        country_noise = RNG.normal(0, np.maximum(cap_sig[ch, None], 1e-4), size=(m, B))
        cs = capv[ch, None] * np.exp(
            country_noise + region_shocks[reg_codes[ch], :] + vintage_shock)
        totals += cs.sum(axis=0)

    out = pd.DataFrame([{
        "year": 2022,
        "reporting_country_re_capacity_gw": cap2022_gw,
        "reporting_country_re_capacity_ci_low_gw": np.percentile(totals, 2.5) / 1000,
        "reporting_country_re_capacity_ci_high_gw": np.percentile(totals, 97.5) / 1000,
        "reporting_country_population": world_pop,
        "population_scope": "reporting_countries_only",
        "n_countries": n,
        "cop28_target_2030_gw": target_gw,
        "target_ratio_vs_reporting_country_2022": target_gw / cap2022_gw,
    }])
    out.to_csv(T / "global_aggregate_ci.csv", index=False)
    print(f"\n  Reporting-country aggregate CI ({n} countries, {B} draws):")
    print(f"    2022 reporting-country renewable capacity = {cap2022_gw:,.0f} GW "
          f"[{out['reporting_country_re_capacity_ci_low_gw'].iloc[0]:,.0f}, "
          f"{out['reporting_country_re_capacity_ci_high_gw'].iloc[0]:,.0f}]")
    print("    The denominator is reporting-country population only; never interpret as global per-capita or a complete global total.")
    return out


# ---------------------------------------------------------------- figures
def make_figures(lin: pd.DataFrame, glob: pd.DataFrame) -> None:
    """Render the lineage-audit figures."""
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False, "savefig.dpi": 300,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    # fig22 provenance signatures
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    colors = {"same_progeny_copy (same-progeny copy: not independent validation)": "#EF4444",
              "same_institution_vintage (same institution, different vintage: a revision object, not independent validation)": "#F59E0B",
              "independent with tail outliers": "#10B981",
              "independent measurement (small shift + finite noise)": "#10B981",
              "large systematic gap (needs definition attribution)": "#F59E0B"}
    for _, r in lin.iterrows():
        ax.scatter(r["pearson_r"], r["residual_sigma"], s=90,
                   color=colors.get(r["verdict"], "#999"), zorder=3,
                   edgecolor="white", lw=1)
        ax.annotate(r["source_pair"].split(" vs ")[0],
                    (r["pearson_r"], r["residual_sigma"]), fontsize=7,
                    xytext=(6, 5), textcoords="offset points")
    ax.axvline(0.99, color="#EF4444", ls=":", lw=1)
    ax.axhline(0.02, color="#EF4444", ls=":", lw=1)
    ax.set_xlabel("Pearson r (agreement)")
    ax.set_ylabel("Log-residual sigma (noise)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#EF4444", label="same-progeny copy"),
                       Patch(color="#F59E0B", label="same-institution vintage"),
                       Patch(color="#10B981", label="independent measurement candidate"),
                       Patch(color="#F59E0B", label="systematic difference")],
              frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Lineage-audit signature: high r != independent validation (r-sigma plane)", fontsize=11)
    fig.savefig(F / "fig22_lineage_audit.png", bbox_inches="tight")
    fig.savefig(F / "fig22_lineage_audit.svg", bbox_inches="tight")
    plt.close(fig)
    print("\n    saved fig22_lineage_audit")

    # fig23 global target gap
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    lo = glob["reporting_country_re_capacity_ci_low_gw"].iloc[0]
    hi = glob["reporting_country_re_capacity_ci_high_gw"].iloc[0]
    ax.errorbar([2022], [glob["reporting_country_re_capacity_gw"].iloc[0]],
                yerr=[[glob["reporting_country_re_capacity_gw"].iloc[0] - lo],
                      [hi - glob["reporting_country_re_capacity_gw"].iloc[0]]],
                fmt="o", ms=10, lw=2, capsize=4, color="#2D7FF9",
                label="2022 reporting-country RE capacity (95% CI)")
    ax.scatter([2030], [glob["cop28_target_2030_gw"].iloc[0]], marker="*", s=180,
               color="#EF4444", label="COP28 2030 target 11,000 GW", zorder=4)
    ax.annotate(f"{glob['target_ratio_vs_reporting_country_2022'].iloc[0]:.2f}x growth needed",
                (2030, glob["cop28_target_2030_gw"].iloc[0]),
                xytext=(-90, -24), textcoords="offset points", fontsize=9,
                color="#EF4444", fontweight="bold")
    ax.set_ylabel("Reporting-country renewable capacity (GW)")
    ax.set_xticks([2022, 2030])
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Reporting-country progress vs COP28 target: scope matters", fontsize=11)
    fig.savefig(F / "fig23_global_target_gap.png", bbox_inches="tight")
    fig.savefig(F / "fig23_global_target_gap.svg", bbox_inches="tight")
    plt.close(fig)
    print("    saved fig23_global_target_gap")


def main() -> int:
    """Run the lineage-claims stage."""
    print("=" * 78)
    print("OffGrid-SDG7 · 15_lineage_claims — provenance audit / claim register / global aggregate CI")
    print("=" * 78)
    lin = lineage_audit()
    claim_register()
    glob = global_aggregate_ci()
    make_figures(lin, glob)
    CC.write_sidecar("lineage_audit.csv",
                     ["Provenance audit: decomposes 'two-source agreement' into two falsifiable signatures, same-progeny copy vs independent measurement",
                      "Criteria: Pearson r, log-residual σ, upstream metadata (r>0.99 and σ<0.02 → same progeny)",
                      "Claim register with 15 claims (claim × evidence × falsifier); global aggregate CI against the COP28 target"],
                    "Provenance audit, claim register and global aggregate CI",
                    ["reconciliation_attribution.csv", "ember_vs_irena_generation.csv",
                     "multivintage_revision_rates.csv", "population_sigma_empirical.csv"],
                    ["lineage_audit.csv", "claim_register.csv", "global_aggregate_ci.csv",
                     "fig22_lineage_audit", "fig23_global_target_gap"])
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
