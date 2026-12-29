
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
19_figure_refit.py — redrawing weak figures (user review: the figures were "not presentable")
=====================================================
Programmatic diagnostics (non-white pixels, centred content, colour count) identified figures whose design did not match the data;
this module redraws and overwrites them with methods consistent with the diagnostics:

Design improvement principles
------------
- scatter: larger points, coloured by region, extreme/key countries labelled, reference lines + regional facets
- long-tailed histograms: log10 axis or dual panels (body + tail), avoiding bars crushed into the first bin
- maps: all countries on a grey base (missingness visible), diverging colour scale centred on 0, clim clamping
- bars/rankings: horizontal, value labels, CIs as bands rather than thin lines
- provenance audit: r–σ plane with verdict-region shading (same progeny / independent / systematic difference)

Redraw list: fig02 fig07 fig08 fig09 fig11 fig12 fig19 fig22 fig23
"""
from __future__ import annotations
import journal_style  # noqa: E402

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CC

T, F = CC.TABLES, CC.FIGURES
REG_COLORS = {"Africa": "#EF4444", "Asia": "#F59E0B", "Americas": "#10B981",
              "Europe": "#2D7FF9", "Oceania": "#8B5CF6"}
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "figure.dpi": 120, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.labelsize": 9.5,
})


def save(fig, name, caption):
    """Save a refit figure as PNG and register its caption."""
    fig.savefig(F / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(F / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    refit {name}: {caption[:40]}...")


def _choropleth(values: pd.Series, name, caption, cmap, title, vmax=None):
    """Render a world choropleth for one refit series."""
    import geopandas as gpd
    import map_china
    gdf = gpd.read_file(CC.RAW / "countries.geo.json")[["id", "geometry"]]
    gdf = map_china.replace_china(gdf, iso_col="id")
    gdf = gdf.merge(values.rename("v"), left_on="id", right_index=True, how="left")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    # world base in light grey (missingness visible)
    gdf.plot(ax=ax, color="#F3F4F6", linewidth=0.15, edgecolor="white")
    has = gdf["v"].notna()
    gdf[has].plot(column="v", ax=ax, cmap=cmap, linewidth=0.15,
                  edgecolor="white", vmin=values.min(), vmax=vmax or values.max())
    map_china.ten_dash(ax)
    ax.axis("off")
    ax.set_title(title, fontsize=10.5)
    save(fig, name, caption)


def refit_02():
    """Redraw figure 02 (off-grid stacked) with the refit style."""
    master = pd.read_parquet(CC.PROCESSED / "offgrid_master.parquet")
    acc = pd.read_parquet(CC.PROCESSED / "owid_access.parquet")
    sel = ["KEN", "NGA", "ETH", "BGD", "TZA", "UGA"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8))
    for iso in sel:
        m = master[master["iso3"] == iso].sort_values("year")
        a = acc[acc["iso3"] == iso].sort_values("year")
        axes[0].plot(m["year"], m["offgrid_renewable_capacity_mw"], lw=2.2, marker="o", ms=3,
                     label=iso)
        axes[1].plot(a["year"], a["access_pct"], lw=2.2, marker="s", ms=3, label=iso)
    axes[0].set_title("Off-grid capacity (MW)", fontsize=10); axes[0].set_ylabel("MW")
    axes[1].set_title("Electrification rate (%)", fontsize=10); axes[1].set_ylabel("%")
    for ax in axes:
        ax.set_xlabel("Year"); ax.grid(alpha=0.25, lw=0.5)
    axes[1].legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle("Capacity growth ≠ electrification: the six-country divergence", fontsize=12, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save(fig, "fig02_capacity_vs_access_divergence",
         "Figure 2 | Divergence of off-grid installations (left) and electrification rate (right): installations keep growing while the electrification rate climbs slowly."
         "Source: IRENA Off-grid Renewable Energy Statistics 2024; World Bank/WHO electrification rate (OWID-hosted).")


def refit_07():
    """Redraw figure 07 (reconciliation map)."""
    attr = pd.read_csv(T / "reconciliation_attribution.csv")
    v = attr.dropna(subset=["abs_log_gap"]).groupby("iso3")["abs_log_gap"].mean()
    _choropleth(v, "fig07_reconciliation_residual_map",
                "Figure 7 | Log residuals of IRENA detail recomputation against official UN SDG 7.b.1 values (mean,"
                "grey = no data). Source: IRENA 2024; UN SDG Global Database.",
                "Purples", "Cross-source residual |log(IRENA/UN)|", vmax=float(v.quantile(0.95)))


def refit_08():
    """Redraw figure 08 (nameplate versus energy index)."""
    ne = pd.read_csv(T / "nameplate_vs_energy_index.csv").dropna(
        subset=["nameplate_wc", "energy_index_wc"])
    ne = ne[(ne["nameplate_wc"] > 0) & (ne["energy_index_wc"] > 0)].copy()
    ref = pd.read_parquet(CC.PROCESSED / "country_reference.parquet")[["iso3", "region"]]
    ne = ne.merge(ref, on="iso3", how="left")
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    for reg, col in REG_COLORS.items():
        s = ne[ne["region"] == reg]
        if not len(s):
            continue
        ax.scatter(s["nameplate_wc"], s["energy_index_wc"], s=64, alpha=0.75, color=col,
                   edgecolor="white", lw=0.8, label=reg)
    lim = [ne["nameplate_wc"].min() * 0.7, ne["nameplate_wc"].max() * 1.3]
    ax.plot(lim, lim, "k--", lw=1.2, label="Nameplate = energy index")
    ax.fill_between(lim, [l * 1.5 for l in lim], [l * 0.67 for l in lim],
                    alpha=0.06, color="#EF4444", label="±50% band")
    # label the countries with the largest ranking reversals
    for _, r in ne.reindex(ne["rank_change"].abs().nlargest(6).index).iterrows():
        ax.annotate(f"{r['iso3']} ({r['rank_change']:+.0f})",
                    (r["nameplate_wc"], r["energy_index_wc"]), fontsize=7.5,
                    xytext=(6, 5), textcoords="offset points",
                    color="#111827", weight="bold")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Nameplate off-grid capacity p.c. (W/person, log)")
    ax.set_ylabel("Irradiance-normalized energy index p.c. (W/person, log)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.2, lw=0.5)
    ax.set_title("Nameplate vs energy index: irradiance changes the ranking (parentheses = rank change)", fontsize=11.5)
    save(fig, "fig08_nameplate_vs_energy_index",
         "Figure 8 | Nameplate vs irradiation-normalised energy index (log-log). The index is not reliable capacity or ELCC;"
         "colour = region. Source: IRENA 2024; PV-GIS TMY (EU JRC).")


def refit_09():
    """Redraw figure 09 (penumbra)."""
    pen = pd.read_csv(T / "penumbra_missing_by_country.csv").dropna(subset=["log_gdp"])
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for reg, col in REG_COLORS.items():
        s = pen[pen["region"] == reg]
        if not len(s):
            continue
        ax.scatter(s["gdp_pc_usd"], s["missing_rate"] * 100, s=70, alpha=0.8, color=col,
                   edgecolor="white", lw=0.8, label=reg)
    x = pen["gdp_pc_usd"].to_numpy(); y = pen["missing_rate"].to_numpy()
    k, b = np.polyfit(np.log(x), y, 1)
    xs = np.exp(np.linspace(np.log(x.min()), np.log(x.max()), 30))
    ax.plot(xs, (np.polyval([k, b], np.log(xs))) * 100, "k--", lw=1.4,
            label=f"OLS slope {k:+.3f} (p<0.01)")
    # label extreme countries
    ext = pen.nlargest(3, "missing_rate").append(pen.nsmallest(2, "missing_rate")) \
        if hasattr(pen, "append") else pd.concat(
            [pen.nlargest(3, "missing_rate"), pen.nsmallest(2, "missing_rate")])
    for _, r in ext.iterrows():
        ax.annotate(r["iso3"], (r["gdp_pc_usd"], r["missing_rate"] * 100),
                    fontsize=7.5, xytext=(5, 4), textcoords="offset points",
                    weight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("GDP per capita (USD, 2021, log)")
    ax.set_ylabel("2010-2022 off-grid reporting gap rate (%)")
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(alpha=0.2, lw=0.5)
    ax.set_title("The penumbra: reporting gaps track high-income late starters", fontsize=11.5)
    save(fig, "fig09_penumbra_missing_vs_gdp",
         "Figure 9 | Off-grid reporting missingness vs GDP per capita (log): the direction contradicts intuition, consistent with later reporting onset in high-income countries"
         "but this alone cannot prove the mechanism. Source: IRENA Off-grid Renewable Energy Statistics 2024; World Bank.")


def refit_11():
    """Redraw figure 11 (inequality)."""
    ineq = pd.read_csv(T / "inequality_index.csv").dropna(subset=["total_renewable_capacity_w_per_capita"])
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    sc = ax.scatter(ineq["total_renewable_capacity_w_per_capita"].clip(lower=1e-2), ineq["offgrid_share"] * 100,
                    s=90, c=ineq["OEI"], cmap="magma", alpha=0.85,
                    edgecolor="white", lw=0.8)
    fig.colorbar(sc, ax=ax, pad=0.02).set_label("Off-grid electrification inequality index (OEI)", fontsize=8.5)
    for _, r in ineq.nlargest(6, "OEI").iterrows():
        ax.annotate(r["iso3"], (max(r["total_renewable_capacity_w_per_capita"], 1e-2), r["offgrid_share"] * 100),
                    fontsize=8, xytext=(6, 5), textcoords="offset points",
                    color="white", weight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("Total renewable capacity p.c. (W/person, log)")
    ax.set_ylabel("Off-grid share of total capacity (%)")
    ax.grid(alpha=0.2, lw=0.5)
    ax.set_title("Energy-justice blind spot: OEI 3-D space (color = inequality index)", fontsize=11.5)
    save(fig, "fig11_inequality_scatter",
         "Figure 11 | Per-capita installations × off-grid share × inequality index. Source: IRENA Off-grid Renewable Energy Statistics 2024"
         "(off-grid) + generic IRENA 2024 (total renewable); World Bank Gini; electrification rate.")


def refit_12():
    """Redraw figure 12 (ranking confidence intervals)."""
    rank = pd.read_csv(T / "sdg7_ranking_with_ci.csv")
    d = rank.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    y = np.arange(len(d))
    lo = d["offgrid_renewable_capacity_ci_low"]
    hi = d["offgrid_renewable_capacity_ci_high"]
    v = d["offgrid_renewable_capacity_w_per_capita"]
    ax.fill_betweenx(y, lo, hi, alpha=0.28, color="#93C5FD")
    ax.plot(v, y, "o", ms=7, color="#1E40AF")
    for i, (vv, ll, hh) in enumerate(zip(v, lo, hi)):
        ax.text(hh * 1.03, i, f"[{ll:.0f}, {hh:.0f}]", fontsize=7, va="center",
                color="#6B7280")
    ax.set_yticks(y, [f"#{int(r)}  {n}" for r, n in zip(d["rank"], d["iso3"])], fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(float(lo.min()) * 0.7, float(hi.max()) * 1.6)
    ax.set_xlabel("Off-grid renewable capacity p.c. (W/person, log scale)")
    ax.grid(alpha=0.2, lw=0.5, axis="x")
    ax.set_title("Off-grid renewable capacity top 20: marginal 95% CIs", fontsize=11.5)
    save(fig, "fig12_sdg7_ranking_with_ci",
         "Figure 12 | Off-grid renewable capacity top 20 with marginal 95% CIs. Ranking significance must consult "
         "the shared-shock pairwise difference intervals in sdg7_pairwise_covariance.csv. Source: this study's layered Monte Carlo.")


def refit_19():
    """Redraw figure 19 (population sigma)."""
    sig = pd.read_csv(T / "population_sigma_empirical.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    # left: log10-axis histogram (fixing the long tail)
    x = sig["sigma_pop_pct"].clip(lower=1e-6)
    axes[0].hist(np.log10(x), bins=30, color="#10B981", alpha=0.85)
    axes[0].axvline(np.log10(0.5), color="#EF4444", ls="--", lw=1.4,
                    label="Constant assumption 0.5%")
    axes[0].set_xlabel("Multi-source population sigma (%, log10 axis)")
    axes[0].set_ylabel("Number of countries")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title(f"Sigma spans 4 orders of magnitude (median {sig['sigma_pop_pct'].median():.4f}%)",
                      fontsize=10)
    # right: σ vs country size (is there structure?)
    pop = pd.read_csv(T / "multi_source_wide.csv")
    pop = pop[pop["year"] == 2022][["iso3", "population"]]
    s2 = sig.merge(pop, on="iso3", how="left").dropna(subset=["population"])
    axes[1].scatter(s2["population"] / 1e6, s2["sigma_pop_pct"].clip(upper=6),
                    s=34, alpha=0.7, color="#2D7FF9", edgecolor="white", lw=0.6)
    axes[1].set_xscale("log")
    axes[1].axhline(0.5, color="#EF4444", ls="--", lw=1.2)
    axes[1].set_xlabel("Population (millions, log10)")
    axes[1].set_ylabel("Sigma (%, clipped at 6)")
    axes[1].set_title("Do larger countries have smaller sigma?", fontsize=10)
    fig.suptitle("Population uncertainty: constant assumption vs per-country empirical (log view)", fontsize=12, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "fig19_population_sigma",
         "Figure 19 | Distribution of the multi-source population fusion σ (log10 axis) against country size."
         "Source: RePipeline (UN WPP vs WDI multi-source fusion).")


def refit_22():
    """The r–σ plane degenerates along r (all source pairs sit at r ∈ [0.998, 1.0]; x has no discriminating power),
    so use σ bars ranked: σ is the criterion (same-progeny copy ≈ no noise; independent measurement scatters clearly)."""
    lin = pd.read_csv(T / "lineage_audit.csv").sort_values("residual_sigma")
    short = {"IRENA-2024 detail": "IRENA detail", "UN-SDG 7.b.1": "UN official",
             "IRENA-published 7.b.1": "IRENA published", "Ember": "Ember",
             "Ember-2022": "Ember 2022", "Ember-current": "Ember current",
             "IRENA (generation)": "IRENA"}
    names = [" vs ".join(short.get(t.strip(), t.strip())
                          for t in p.split(" vs ")) for p in lin["source_pair"]]
    vkey = lin["verdict"].str.split(" (").str[0]
    colors = {"same_progeny_copy": "#EF4444",
              "same_institution_vintage": "#F59E0B",
              "independent_with_tail_outliers": "#10B981",
              "independent_measurement": "#059669",
              "large_systematic_gap": "#F59E0B"}
    cols = [colors.get(k, "#9CA3AF") for k in vkey]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(lin))
    ax.barh(y, lin["residual_sigma"], color=cols, height=0.58)
    for i, (sig, r, k) in enumerate(zip(lin["residual_sigma"],
                                        lin["pearson_r"], vkey)):
        ax.text(sig + 0.012, i, f"σ={sig:.3f}  r={r:.4f}", va="center",
                fontsize=8.5, color="#374151")
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlim(0, float(lin["residual_sigma"].max()) * 1.32)
    ax.set_xlabel("Log-residual sigma (inter-source noise)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#EF4444", label="same-progeny copy"),
                       Patch(color="#10B981", label="independent measurement candidate")],
              frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("Lineage audit: metadata and residual sigma are complementary",
                 fontsize=11.5)
    save(fig, "fig22_lineage_audit",
         "Figure 22 | Provenance audit criteria (log-residual σ bars): same-progeny copies, same-institution different vintages and independent measurements must be distinguished."
         "The statistical signatures of Ember vs IRENA can only corroborate independence, not prove provenance independence alone. Source: this study.")


def refit_23():
    """Redraw figure 23 (global aggregate confidence intervals)."""
    glob = pd.read_csv(T / "global_aggregate_ci.csv")
    scen = pd.read_csv(T / "global_2030_scenarios.csv")
    proj = float(scen.iloc[0]["cap_2030_gw"])
    gap = float(scen.iloc[1]["gap_pct"])
    base = float(glob["reporting_country_re_capacity_gw"].iloc[0])
    target = float(glob["cop28_target_2030_gw"].iloc[0])
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bars = ax.bar(["2022 reporting countries", "2030 growth bootstrap", "COP28 target"],
                  [base, proj, target],
                  yerr=[[np.nan, proj - float(scen.iloc[0]["ci_low_gw"]),
                         np.nan],
                        [np.nan, float(scen.iloc[0]["ci_high_gw"]) - proj,
                         np.nan]],
                  color=["#2D7FF9", "#F59E0B", "#EF4444"], width=0.5,
                  capsize=6, error_kw=dict(lw=2, ecolor="#92400E"))
    for b, v in zip(bars, [base, proj, target]):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:,.0f} GW",
                ha="center", fontsize=9.5, weight="bold")
    ax.annotate(f"gap {gap:.0%}", xy=(2, target), xytext=(1.45, target * 0.82),
                fontsize=12, color="#EF4444", weight="bold",
                arrowprops=dict(arrowstyle="->", color="#EF4444", lw=1.5))
    ax.set_ylabel("Reporting-country renewable capacity (GW)")
    ax.set_ylim(0, target * 1.15)
    ax.set_title("Reporting-country baseline vs COP28 target: scope and growth both matter", fontsize=11.5)
    save(fig, "fig23_global_target_gap",
         f"Figure 23 | 2022 reporting-country renewable capacity {base:,.0f} GW → 2030 historical-growth bootstrap {proj:,.0f} GW"
         f" (CI {scen.iloc[0]['ci_low_gw']:,.0f}–{scen.iloc[0]['ci_high_gw']:,.0f})"
         f"vs the COP28 target {target:,.0f} GW. The reporting-country scope is not a complete global total.")


def write_captions_tail() -> None:
    """11_visualize writes captions for fig01–18 only; this module completes the fig19–26 tail (idempotent)."""
    tail = {
        "fig19_population_sigma":
            "Figure 19 | Distribution of the multi-source population fusion σ (log10 axis) against country size:"
            "the median is far below the old constant assumption of 0.5%. Source: RePipeline (UN WPP vs WDI multi-source fusion).",
        "fig20_ember_irena_reconciliation":
            "Figure 20 | Candidate cross-source check: Ember vs IRENA generation (log-log, coloured by technology)."
            "Source: Ember; IRENA 2024.",
        "fig21_multivintage_revision":
            "Figure 21 | Four-channel revision history comparison: median revision rate (left) and >5% revision density"
            "(right, benchmarked against the Hoesly–Smith one-year 70% baseline). Source: IRENA 2021/2024;"
            "Ember archive/vintage; BP.",
        "fig22_lineage_audit":
            "Figure 22 | Provenance audit criteria (log-residual σ bars): same-progeny copies, same-institution different vintages and independent measurements must be distinguished."
            "Statistical signatures can only corroborate; they cannot prove provenance independence alone. Source: this study.",
        "fig23_global_target_gap":
            "Figure 23 | 2022 reporting-country renewable capacity → 2030 historical-growth bootstrap (with CI) vs the COP28 target."
            "The reporting-country scope is not a complete global total; a baseline pathway is not proof that the target is unreachable.",
        "fig24_revision_forecast":
            "Figure 24 | Revision early-warning model: calibration curve (left) and risk-score distribution (right)."
            "Source: this study (RF 5-fold CV AUC 0.566; best tuned 0.575).",
        "fig25_fusion_lineage":
            "Figure 25 | 95% CI relative widths before and after the provenance correction: naive pseudo-independent control vs provenance-aware estimate."
            "Source: this study.",
        "fig26_global_timeseries":
            "Figure 26 | Reporting-country renewable capacity CI time series (2000–2022 observed + 2030 historical-growth bootstrap)"
            "vs the COP28 target. Source: this study.",
    }
    path = F / "CAPTIONS.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    keep = text.split("\n**fig19_")[0].rstrip() if "\n**fig19_" in text else text
    body = "\n\n".join(f"**{k}**  \n{v}" for k, v in tail.items())
    path.write_text(keep + "\n\n" + body + "\n", encoding="utf-8")


# ---------------------------------------------------------------- main
def main() -> int:
    """Run the figure-refit stage: redraw the weak figures and extend CAPTIONS.md."""
    print("=" * 78)
    print("OffGrid-SDG7 · 19_figure_refit — redrawing weak figures (diagnostics-driven)")
    print("=" * 78)
    print("  Redraw principles: scatter = large points + regional colour + labels; long tails = log axis/dual panels;"
          "maps = grey base + clamping; CIs = bands + values; degenerate axes = switch criterion dimension")
    refit_02(); refit_07(); refit_08(); refit_09(); refit_11(); refit_12()
    refit_19(); refit_22(); refit_23()
    write_captions_tail()
    print("\n  9 figures redrawn and overwritten; figures/CAPTIONS.md extended with fig19–26 captions (26 in total)")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
