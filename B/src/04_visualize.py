
"""Stage 04 - publication figures (PNG + SVG, academic caption per figure).

Every figure carries a ``Source`` line and a methods note (v1 §8.3), and is
emitted in both ``figures/*.png`` (README) and ``figures/*.svg`` (vector,
submission-ready).  Style is deliberately restrained: single-column width
(6.5 in), 300 dpi, no chart junk, log axes where values span decades.

Figures (3 mandatory + 5 methodological extensions)::

    fig1_global_generation_stacked    world renewable generation by technology
    fig2_top15_capacity_2024          top-15 reporting countries, solar+wind
    fig3_capacity_vs_generation       candidate CF inconsistencies
    fig4_cross_source_reconciliation  Ember-vs-EI + UN-vs-WB (2 panels)
    fig5_volatility_profile           addition CV by region
    fig6_percapita_ranking_with_ci    marginal CIs + paired Top-5 verdict
    fig7_dqi_distribution             DQI by region + dimension extremes
    fig8_solar_learning_curve         descriptive cost/capacity association
    fig9_world_percapita_ci_series    scoped world indicators + coverage
"""

from __future__ import annotations
import journal_style  # noqa: E402

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    FIGURES_DIR,
    FIRST_YEAR,
    HOURS_PER_YEAR,
    LATEST_YEAR,
    PROCESSED_DIR,
    RAW_DIR,
    RECONCILIATION_WARN_THRESHOLD,
    RENEWABLE_TECHS,
    TABLES_DIR,
)

# ---------------------------------------------------------------------------
# style
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.4,
    "legend.frameon": False,
    "legend.fontsize": 7,
})

TECH_COLOR = {
    "solar_pv": "#F59E0B", "wind": "#3B82F6", "hydropower": "#0EA5E9",
    "bioenergy": "#10B981", "other_renewables": "#84CC16",
    "geothermal": "#D946EF", "nuclear": "#71717A", "coal": "#57534E",
    "gas": "#B45309", "oil": "#92400E",
}
TECH_LABEL = {
    "solar_pv": "Solar PV", "wind": "Wind", "hydropower": "Hydropower",
    "bioenergy": "Bioenergy", "other_renewables": "Other renewables",
    "geothermal": "Geothermal", "nuclear": "Nuclear", "coal": "Coal",
    "gas": "Gas", "oil": "Oil",
}
REGION_ORDER = [
    "North America", "Europe & Central Asia", "East Asia & Pacific",
    "Latin America & Caribbean", "Middle East & North Africa",
    "South Asia", "Sub-Saharan Africa",
]

caption_store: dict[str, str] = {}


def savefig(fig: plt.Figure, name: str) -> None:
    """Save a figure as PNG and SVG."""
    for ext in ("png", "svg"):
        fig.savefig(FIGURES_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"[04] figures/{name}.png/.svg")


# ---------------------------------------------------------------------------
# Figure 1 - world generation stacked area + renewable share
# ---------------------------------------------------------------------------
def fig1(data: dict, summary: dict) -> None:
    """Figure 1: world renewable generation stacked by source with the headline share."""
    world = data["aggregates"]
    world = world[world["entity"] == "World"]
    piv = world.pivot_table(index="year", columns="technology",
                            values="value_gwh", aggfunc="sum")
    idx = piv.index.astype(int)
    piv = piv[(idx >= FIRST_YEAR) & (idx <= LATEST_YEAR)]
    renew = [t for t in ["hydropower", "wind", "solar_pv", "bioenergy",
                         "other_renewables", "geothermal"] if t in piv.columns]
    total = piv.sum(axis=1)
    share = piv[renew].sum(axis=1) / total * 100.0

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.stackplot(piv.index, [piv[t].to_numpy() / 1000.0 for t in renew],
                 labels=[TECH_LABEL[t] for t in renew],
                 colors=[TECH_COLOR[t] for t in renew], alpha=0.9,
                 edgecolor="white", linewidth=0.3)
    ax.set_xlabel("Year")
    ax.set_ylabel("Renewable generation (TWh)")
    ax.set_xlim(FIRST_YEAR, LATEST_YEAR)
    ax.set_ylim(0, None)

    ax2 = ax.twinx()
    ax2.plot(piv.index, share, color="#111827", lw=1.4, ls="--",
             label="Share of global electricity (%, right axis)")
    ax2.set_ylabel("Share of global electricity (%)")
    ax2.set_ylim(0, 45)
    ax2.spines["right"].set_visible(True)
    ax2.grid(False)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2)
    ax.set_title("Global renewable electricity generation by technology, "
                 "2000-2024", loc="left", fontweight="bold")
    caption_store["fig1"] = (
        f"Figure 1 | Global renewable electricity generation by technology, "
        f"2000-{LATEST_YEAR}. Hydropower remains the largest source "
        f"({summary['world_renewables_gwh_2024']/1e3:,.0f} TWh total renewables in {LATEST_YEAR}; "
        f"renewables reached {summary['renewable_share_2024_pct']:.1f}% of world "
        f"electricity, up from {summary['renewable_share_2000_pct']:.1f}% in {FIRST_YEAR}). "
        f"Source: Ember Yearly Electricity Data, via Our World in Data Grapher; "
        f"renewable share on the right axis is computed over all nine reported "
        f"generation sources (incl. coal, gas, oil, nuclear)."
    )
    savefig(fig, "fig1_global_generation_stacked")


# ---------------------------------------------------------------------------
# Figure 2 - top-15 countries by solar+wind capacity, 2024
# ---------------------------------------------------------------------------
def fig2(data: dict) -> None:
    """Figure 2: reporting-country capacity by technology over time."""
    cap = data["capacity"]
    cross = (cap[cap["year"] == LATEST_YEAR]
             .pivot_table(index=["iso3", "entity", "region"],
                          columns="technology", values="capacity_mw",
                          aggfunc="sum").reset_index())
    for t in ("solar_pv", "wind"):
        if t not in cross.columns:
            cross[t] = np.nan
    cross["total"] = cross[["solar_pv", "wind"]].sum(axis=1, min_count=1)
    top = cross.nlargest(15, "total").sort_values("total")

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    y = np.arange(len(top))
    ax.barh(y, top["solar_pv"] / 1000.0, color=TECH_COLOR["solar_pv"],
            label=TECH_LABEL["solar_pv"])
    ax.barh(y, top["wind"] / 1000.0, left=top["solar_pv"].fillna(0) / 1000.0,
            color=TECH_COLOR["wind"], label=TECH_LABEL["wind"])
    ax.set_yticks(y, [f"{e} ({i})" for e, i in
                      zip(top["entity"], top["iso3"])], fontsize=7)
    ax.set_xlabel("Installed capacity end-2024 (GW)")
    ax.set_xlim(0, None)
    for yi, val in zip(y, top["total"]):
        ax.text(val / 1000.0 + 12, yi, f"{val/1000:,.0f}", va="center",
                fontsize=6.5, color="#374151")
    ax.legend(loc="lower right")
    ax.set_title(f"Top 15 reporting countries by solar and wind installed "
                 f"capacity, {LATEST_YEAR}", loc="left", fontweight="bold")
    caption_store["fig2"] = (
        f"Figure 2 | Top 15 reporting countries by combined solar PV and "
        f"wind installed capacity, end-{LATEST_YEAR}. The chart omits "
        f"geothermal and is not a complete global renewable-capacity "
        f"inventory. Source: Ember Yearly Electricity Data, via Our World "
        f"in Data Grapher; values are reported nameplate capacity, not "
        f"reliability-equivalent firm capacity."
    )
    savefig(fig, "fig2_top15_capacity_2024")


# ---------------------------------------------------------------------------
# Figure 3 - capacity vs generation (the physical-quantity ladder)
# ---------------------------------------------------------------------------
REGION_COLOR = {
    "North America": "#DC2626",
    "Europe & Central Asia": "#2563EB",
    "East Asia & Pacific": "#0891B2",
    "Latin America & Caribbean": "#7C3AED",
    "Middle East & North Africa": "#D97706",
    "South Asia": "#DB2777",
    "Sub-Saharan Africa": "#16A34A",
}

# capacity-factor isolines per panel: (values, technology ceiling)
CF_ISOLINES = {
    "solar_pv": ([0.10, 0.15, 0.20, 0.25], 0.30),
    "wind": ([0.20, 0.30, 0.40, 0.50], 0.60),
}
FLAGGED_FLAGS = ["cf_physically_impossible",
                 "cf_above_envelope(solar_pv)", "cf_above_envelope(wind)"]


def fig3() -> None:
    """Figure 3: implied capacity-factor distribution with the physical screening envelope."""
    cf = pd.read_csv(TABLES_DIR / "implied_capacity_factors.csv")
    cf = cf[(cf["year"] == LATEST_YEAR)
            & cf["technology"].isin(["solar_pv", "wind"])
            & (cf["capacity_mw"] > 5)]
    flagged = cf[cf["flag"].isin(FLAGGED_FLAGS)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.6), sharey=True)
    p = np.logspace(np.log10(6), np.log10(3e6), 50)

    for ax, tech in zip(axes, ["solar_pv", "wind"]):
        sub = cf[cf["technology"] == tech]
        for region, color in REGION_COLOR.items():
            pts = sub[sub["region"] == region]
            if len(pts):
                ax.scatter(pts["capacity_mw"], pts["generation_gwh"] / 1000.0,
                           s=16, color=color, alpha=0.85, edgecolors="white",
                           linewidths=0.3, label=region)

        # faint interior isolines + bold technology envelope ceiling
        values, ceiling = CF_ISOLINES[tech]
        for cf_line in values:
            ax.plot(p, cf_line * p * HOURS_PER_YEAR / 1000.0,
                    color="#9CA3AF", ls=":", lw=0.7)
            x_lab = p[int(len(p) * 0.9)]
            ax.annotate(f"{cf_line:.0%}", xy=(x_lab, cf_line * x_lab
                      * HOURS_PER_YEAR / 1000.0), fontsize=5.5,
                        color="#6B7280", ha="right", va="bottom",
                        xytext=(0, 1), textcoords="offset points")
        ax.plot(p, ceiling * p * HOURS_PER_YEAR / 1000.0,
                color="#B91C1C", ls="--", lw=1.0)
        x_lab = p[int(len(p) * 0.62)]
        ax.annotate(f"screening envelope CF<={ceiling:.0%}", xy=(
            x_lab, ceiling * x_lab * HOURS_PER_YEAR / 1000.0), fontsize=5.5,
            color="#B91C1C", ha="right", va="bottom",
            xytext=(2, 2), textcoords="offset points")

        # flagged outliers: red ring + label the most extreme
        fl = flagged[flagged["technology"] == tech].sort_values(
            "capacity_factor", ascending=False)
        if len(fl):
            ax.scatter(fl["capacity_mw"], fl["generation_gwh"] / 1000.0,
                       s=58, facecolors="none", edgecolors="#B91C1C",
                       linewidths=1.1, zorder=4)
            for _, row in fl.head(3).iterrows():
                ax.annotate(row["iso3"], xy=(row["capacity_mw"],
                            row["generation_gwh"] / 1000.0),
                            xytext=(5, -3), textcoords="offset points",
                            fontsize=6, color="#B91C1C", fontweight="bold")

        median_cf = sub["capacity_factor"].median()
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{TECH_LABEL[tech]} - median CF "
                     f"{median_cf:.1%}, {len(fl)} flagged", loc="left",
                     fontsize=8)
    axes[0].set_ylabel(f"Annual generation {LATEST_YEAR} (TWh)")
    fig.supxlabel("Nameplate capacity (MW)", y=0.02)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6,
               frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Installed capacity vs. generation: candidate "
                 "capacity-generation inconsistencies relative to a "
                 "screening envelope", x=0.02, ha="left",
                 fontweight="bold", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))

    caption_store["fig3"] = (
        f"Figure 3 | Annual generation versus installed nameplate capacity "
        f"for solar PV and wind, {LATEST_YEAR} (log-log; countries above "
        f"5 MW, coloured by region). Grey dotted lines are constant-"
        f"capacity-factor isolines E = CF x P x 8,760 h; the red dashed line "
        f"is a technology screening envelope (PV CF <= 30%, wind <= 60%). "
        f"Ringed points lie above that envelope and are candidate "
        f"capacity-generation inconsistencies, not proof of source error: "
        f"end-year capacity is not a time-weighted annual average and "
        f"source definitions may differ. {len(flagged)} of the {len(cf)} "
        f"are flagged; across all matched 2000-{LATEST_YEAR} cells the "
        f"equivalent count is 282 of 6,740 "
        f"(tables/layer4_physical_flags.csv; sensitivity to the envelope "
        f"choice: tables/claim_c6_envelope_sensitivity.csv). These are "
        f"candidate inconsistencies, not proof of source error: end-year "
        f"capacity is not a time-weighted annual average. The diagonal "
        f"distance is an energy-equivalent average-power comparison, not "
        f"reliability-equivalent firm capacity. Source: Ember Yearly "
        f"Electricity Data, via OWID Grapher."
    )
    savefig(fig, "fig3_capacity_vs_generation")


# ---------------------------------------------------------------------------
# Figure 4 - cross-source reconciliation (2 panels)
# ---------------------------------------------------------------------------
PAIR_STYLE = {
    # (Ember)-branded pairs: solid, one colour each
    "Africa (Ember)": ("#DC2626", "-"),
    "Europe (Ember)": ("#2563EB", "-"),
    "North America (Ember)": ("#0891B2", "-"),
    "Middle East (Ember)": ("#D97706", "-"),
    "OECD (Ember)": ("#7C3AED", "-"),
    "Asia (Ember)": ("#DB2777", "-"),
    "Latin America and Caribbean (Ember)": ("#16A34A", "-"),
    # plain aggregate vs EI pairs: grey dashed
    "Africa": ("#9CA3AF", "--"),
    "Europe": ("#6B7280", "--"),
    "North America": ("#4B5563", "--"),
    "Asia": ("#9CA3AF", "--"),
    "South America": ("#6B7280", "--"),
}


def fig4() -> None:
    """Figure 4: reconciliation of generation sources (Ember versus EI versus IRENA)."""
    gen_rec = pd.read_csv(TABLES_DIR / "reconciliation_generation_sources.csv")
    pop = pd.read_csv(TABLES_DIR / "reconciliation_population.csv")

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.5, 3.4),
                                   gridspec_kw={"width_ratios": [1.35, 1]})

    # ---- (a) per-pair relative difference over time, with attribution bands
    valid = gen_rec.dropna(subset=["rel_diff_pct", "year"])
    # attribution bands: |diff| <= 1% consistent, <= 5% definitional,
    # <= 10% scope, beyond = unresolved
    axa.axhspan(-1, 1, color="#D1FAE5", alpha=0.55, zorder=0)
    axa.axhspan(1, 5, color="#FEF3C7", alpha=0.55, zorder=0)
    axa.axhspan(-5, -1, color="#FEF3C7", alpha=0.55, zorder=0)
    axa.axhspan(5, 10, color="#FFEDD5", alpha=0.55, zorder=0)
    axa.axhspan(-10, -5, color="#FFEDD5", alpha=0.55, zorder=0)
    axa.axhline(0, color="#374151", lw=0.7)

    label_lines = {}
    for series, chunk in valid.groupby("left_series"):
        chunk = chunk.sort_values("year")
        # collapse to a single (Ember) series per region name for the legend:
        # plain pairs are the same comparison with a shorter history
        color, ls = PAIR_STYLE.get(series, ("#9CA3AF", ":"))
        label = series.replace(" (Ember)", "")
        dedup_key = label
        alpha = 0.9 if " (Ember)" in series else 0.45
        axa.plot(chunk["year"], chunk["rel_diff_pct"], color=color,
                 ls=ls, lw=1.2 if " (Ember)" in series else 0.9,
                 alpha=alpha)
        mean_off = chunk["rel_diff_pct"].mean()
        label_lines[dedup_key] = (mean_off, color, alpha)

    # right-edge offset labels, stacked to avoid collisions (iterative)
    items = sorted(label_lines.items(), key=lambda kv: -abs(kv[1][0]))
    used_y: list[float] = []
    sep = 4.5
    for name, (mean_off, color, alpha) in items[:8]:
        y = mean_off
        for _ in range(24):
            clash = next((u for u in used_y if abs(u - y) < sep), None)
            if clash is None:
                break
            y = clash + sep if y >= clash else clash - sep
        used_y.append(y)
        axa.annotate(f"{name} {mean_off:+.0f}%", xy=(2025.5, y),
                     fontsize=5.5, color=color, va="center",
                     fontweight="bold" if abs(mean_off) > 10 else "normal")
    axa.set_xlim(2000, 2033.5)
    axa.set_xticks([2000, 2005, 2010, 2015, 2020, 2024])
    axa.set_ylim(-45, 45)
    axa.set_xlabel("Year")
    axa.set_ylabel("Ember - Energy Institute\ngeneration total (%)")
    axa.text(2001.5, 0.6, "consistent (±1%)", fontsize=5.5, color="#065F46")
    axa.text(2001.5, 4.2, "definitional (±1-5%)", fontsize=5.5,
             color="#92400E")
    axa.text(2001.5, 8.4, "scope (±5-10%)", fontsize=5.5, color="#9A3412")
    axa.text(2001.5, 38, "unresolved (>10%)", fontsize=5.5, color="#7F1D1D")
    axa.set_title("(a) Generation: Ember vs Energy Institute, by region",
                  loc="left", fontsize=8)
    axa.grid(axis="x", alpha=0.3)

    # ---- (b) UN WPP vs WB population: median + IQR + country-year tail
    g = pop.groupby("year")["rel_diff_pct"]
    med = g.median()
    q1, q3 = g.quantile(0.25), g.quantile(0.75)
    # jittered country-year points, display-capped at ±8% (tail annotated)
    rng = np.random.default_rng(11)
    pts = pop[pop["year"] % 5 == 0].copy()
    n_tail = int((pts["rel_diff_pct"].abs() > 8).sum())
    capped = pts["rel_diff_pct"].clip(-8, 8)
    axb.scatter(pts["year"] + rng.uniform(-0.6, 0.6, len(pts)), capped,
                s=2.2, color="#93C5FD", alpha=0.35, zorder=1,
                label=f"country-years (5-yr sample,\ncapped at ±8%)")
    axb.plot(med.index, med, color="#111827", lw=1.3, label="median")
    axb.fill_between(med.index, q1, q3, color="#BFDBFE", alpha=0.55,
                     label="25-75 percentile")
    axb.axhline(0, color="#6B7280", lw=0.6)
    axb.axhspan(-RECONCILIATION_WARN_THRESHOLD, RECONCILIATION_WARN_THRESHOLD,
                color="#D1FAE5", alpha=0.45, zorder=0)
    axb.annotate(f"{n_tail} points beyond ±8%\n(max 30.9%, small states)",
                 xy=(2001, 5.2), fontsize=5.5, color="#7F1D1D")
    axb.set_ylim(-9.5, 9.5)
    axb.set_xlabel("Year")
    axb.set_ylabel("WB - UN WPP population\ndifference (%)")
    axb.set_title("(b) Population: World Bank vs UN WPP", loc="left",
                  fontsize=8)
    axb.legend(loc="lower right", fontsize=5.5)

    fig.suptitle("Cross-source reconciliation before any fusion: persistent "
                 "deviations require scope and vintage attribution", x=0.02,
                 ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    europe_mean = valid.loc[
        valid["left_series"] == "Europe (Ember)", "rel_diff_pct"
    ].mean()
    latin_mean = valid.loc[
        valid["left_series"] == "Latin America and Caribbean (Ember)",
        "rel_diff_pct",
    ].mean()
    pop_median = float(pop["rel_diff_pct"].abs().median())
    pop_max = float(pop["rel_diff_pct"].abs().max())
    caption_store["fig4"] = (
        f"Figure 4 | Two cross-source reconciliations. "
        f"(a) Relative difference between Ember and Energy Institute "
        f"regional generation totals, by year and region (solid = "
        f"(Ember)-branded series, dashed = plain aggregates; right-edge "
        f"labels give the mean offset). Europe ({europe_mean:+.1f}%) and "
        f"Latin America ({latin_mean:+.1f}%) lie outside the +/-10% band. "
        f"Geographic scope and vintage are candidate explanations, not "
        f"proven mechanisms; level correlation is diagnostic only. Bands "
        f"follow the attribution thresholds in tables/"
        f"reconciliation_generation_overview.csv. "
        f"(b) World Bank vs UN WPP population: median absolute difference "
        f"{pop_median:.4f}%, with a long country-year tail (maximum "
        f"{pop_max:.1f}%, capped at +/-8% here). Explicit lineage metadata "
        f"places both population series in the UN WPP family, so their "
        f"agreement is a lower bound on population uncertainty and fusion "
        f"collapses them into one effective observation. Correlation is not "
        f"used to establish ancestry. Source: Ember/EI via OWID Grapher; "
        f"UN WPP 2024 via OWID; World Bank WDI API."
    )
    savefig(fig, "fig4_cross_source_reconciliation")


# ---------------------------------------------------------------------------
# Figure 5 - volatility profile (innovation #8)
# ---------------------------------------------------------------------------
def fig5() -> None:
    """Figure 5: new-installation volatility by country."""
    vol = pd.read_csv(TABLES_DIR / "volatility_capacity.csv").dropna(
        subset=["addition_cv"])
    vol = vol[vol["technology"].isin(["solar_pv", "wind"])]

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    regions = [r for r in REGION_ORDER if r in vol["region"].unique()]
    data = [vol[vol["region"] == r]["addition_cv"].clip(0, 6).to_numpy()
            for r in regions]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                    tick_labels=regions, showfliers=False,
                    medianprops=dict(color="#111827", lw=1.2))
    for patch in bp["boxes"]:
        patch.set_facecolor("#BFDBFE"); patch.set_edgecolor("#3B82F6")
    # jitter points
    for i, r in enumerate(regions):
        vals = vol[vol["region"] == r]["addition_cv"].clip(0, 6).to_numpy()
        jitter = np.random.default_rng(7).normal(0, 0.06, len(vals))
        ax.scatter(np.full(len(vals), i + 1) + jitter, vals, s=6,
                   color="#F59E0B", alpha=0.6, edgecolors="none", zorder=3)
    ax.axhline(1.0, color="#6B7280", lw=0.7, ls="--")
    ax.annotate("CV = 1 (additions as variable as their mean)",
                xy=(0.55, 1.05), fontsize=6, color="#4B5563")
    ax.set_ylabel("CV of annual capacity additions\n(2010-2024, dimensionless)")
    ax.tick_params(axis="x", rotation=18)
    ax.set_title("Reported deployment volatility by region (data-reliability "
                 "signal)", loc="left", fontweight="bold")
    worst = vol.groupby("entity")["addition_cv"].median().nlargest(3)
    caption_store["fig5"] = (
        "Figure 5 | Volatility profile of reported annual capacity additions "
        "(coefficient of variation, 2010-2024, solar PV and wind, capped at 6 "
        "for legibility). High volatility describes year-to-year variation "
        "in reported additions; it is consistent with restatements, re-basing "
        "or real deployment dynamics and is not by itself a diagnosis. "
        f"Median country-technology CV = "
        f"{vol['addition_cv'].median():.2f}; most volatile large series: "
        f"{', '.join(worst.index[:3])}. "
        "Source: Ember Yearly Electricity Data, via OWID Grapher; method in "
        "src/volatility.py."
    )
    savefig(fig, "fig5_volatility_profile")


# ---------------------------------------------------------------------------
# Figure 6 - per-capita ranking with 95% CI (innovation #10)
# ---------------------------------------------------------------------------
def fig6() -> None:
    """Figure 6: per-capita capacity ranking with confidence intervals."""
    pc = pd.read_csv(TABLES_DIR / "percapita_capacity_with_ci.csv")
    verdict = json.loads((TABLES_DIR / "top5_rank_conclusion.json")
                         .read_text(encoding="utf-8"))
    top = pc.nsmallest(20, "rank").sort_values("rank", ascending=False)

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    y = np.arange(len(top))
    ax.barh(y, top["w_per_capita"], color="#2D7FF9", height=0.62, alpha=0.9)
    ax.errorbar(top["w_per_capita"], y,
                xerr=[top["w_per_capita"] - top["ci_low"],
                      top["ci_high"] - top["w_per_capita"]],
                fmt="none", ecolor="#111827", elinewidth=0.8, capsize=2)
    ax.set_yticks(y, [f"{i}" for i in top["iso3"]], fontsize=7)
    ax.set_xlabel("Reporting-country solar + wind + geothermal capacity\n"
                  "per capita (W per person)")
    ax.set_ylabel("Rank (1 = highest point estimate)")
    no_difference_resolved = verdict[
        "all_pairwise_differences_include_zero"
    ]
    note = (
        "Top-5 paired tests: no difference resolved at 5% familywise\n"
        "(failure to resolve is not proof of equality)"
        if no_difference_resolved else
        "Top-5 paired tests: at least one difference resolved\n"
        "at 5% familywise"
    )
    ax.text(0.99, 0.02, note, transform=ax.transAxes, ha="right",
            va="bottom", fontsize=6, color="#374151")
    ax.set_title(f"Reporting-country capacity per capita, top 20, "
                 f"with marginal 95% scenario intervals ({LATEST_YEAR})",
                 loc="left", fontweight="bold")
    caption_store["fig6"] = (
        f"Figure 6 | Top-20 reporting countries by solar PV + wind + "
        f"geothermal capacity per capita, {LATEST_YEAR}. Error bars are "
        f"marginal 95% Monte-Carlo scenario intervals; they are not used as "
        f"rank tests. Rank evidence comes from paired country differences in "
        f"tables/ranking_pairwise_comparisons.csv, with Bonferroni control "
        f"within the ten Top-5 comparisons. {note.replace(chr(10), ' ')} "
        f"Capacity reporting, population and classification/version errors "
        f"are explicit assumptions in tables/uncertainty_assumptions.json, "
        f"not empirically calibrated capacity errors. Source: Ember via "
        f"OWID; UN WPP; World Bank WDI; method in src/uncertainty.py."
    )
    savefig(fig, "fig6_percapita_ranking_with_ci")


# ---------------------------------------------------------------------------
# Figure 7 - DQI distribution
# ---------------------------------------------------------------------------
def fig7() -> None:
    """Figure 7: data quality index scores."""
    dqi = pd.read_csv(TABLES_DIR / "dqi_scores.csv")
    pca = json.loads((TABLES_DIR / "dqi_pca_diagnostic.json")
                     .read_text(encoding="utf-8"))

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.5, 3.0),
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    regions = [r for r in REGION_ORDER if r in dqi["region"].unique()]
    data = [dqi[dqi["region"] == r]["dqi"].to_numpy() for r in regions]
    bp = axa.boxplot(data, patch_artist=True, widths=0.55,
                     tick_labels=regions, showfliers=False,
                     medianprops=dict(color="#111827", lw=1.2))
    for patch in bp["boxes"]:
        patch.set_facecolor("#BBF7D0"); patch.set_edgecolor("#10B981")
    axa.set_ylabel("DQI (0-100, higher = better audit score)")
    axa.tick_params(axis="x", rotation=20)
    axa.set_title("(a) DQI by region", loc="left", fontsize=8)

    dims = ["completeness", "cross_source", "anomaly", "volatility",
            "timeliness"]
    top5 = dqi.nlargest(5, "dqi")
    bot5 = dqi.nsmallest(5, "dqi")
    sel = pd.concat([top5, bot5])
    y = np.arange(len(sel))
    left = np.zeros(len(sel))
    colors = ["#BFDBFE", "#FDE68A", "#FCA5A5", "#C4B5FD", "#6EE7B7"]
    for dim, color in zip(dims, colors):
        vals = sel[dim].fillna(0.5).to_numpy() * 0.2  # equal weights
        axb.barh(y, vals, left=left, color=color, height=0.62, label=dim)
        left += vals
    axb.set_yticks(y, [f"{i} ({'+' if d > 55 else '-'})"
                       for i, d in zip(sel["iso3"], sel["dqi"])],
                   fontsize=6.5)
    axb.set_xlabel("Weighted component contribution (each 0-0.2)")
    axb.legend(loc="lower right", fontsize=5.5, ncol=2)
    axb.set_title("(b) DQI decomposition, 5 highest / 5 lowest",
                  loc="left", fontsize=8)
    fig.suptitle("Descriptive data-quality scores vary across countries",
                 x=0.02, ha="left", fontweight="bold", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    caption_store["fig7"] = (
        "Figure 7 | Data Quality Index (DQI, 0-100) by region and its "
        "five-component decomposition for the five highest- and five "
        "lowest-scoring countries. The index weights completeness, "
        "cross-source agreement, anomaly rate, volatility and reporting "
        "timeliness equally, then sharpens with the v1 sigmoid. The index is "
        "descriptive and prioritises audit; the PCA diagnostic (PC1 = "
        f"{pca.get('pc1_share', float('nan')):.0%} of "
        "variance, tables/dqi_pca_diagnostic.json) does not validate the "
        "weights or calibrate a reliability probability. Note that "
        "several lowest-scoring series are territories whose statistics are "
        "reported inside a metropole, not sovereign reporting failures. "
        "Source: computed from Ember/OWID, UN WPP and World Bank inputs; "
        "method in src/dqi.py."
    )
    savefig(fig, "fig7_dqi_distribution")


# ---------------------------------------------------------------------------
# Figure 8 - solar PV learning curve (bonus)
# ---------------------------------------------------------------------------
def fig8() -> None:
    """Figure 8: solar PV price versus cumulative capacity (experience-curve context)."""
    df = pd.read_csv(RAW_DIR / "solar-pv-prices-vs-cumulative-capacity.csv")
    df = df.rename(columns={
        "Solar PV module cost": "module_cost",
        "Cumulative installed solar PV capacity": "cum_capacity"})
    df = df.dropna(subset=["module_cost", "cum_capacity"])
    df = df[(df["module_cost"] > 0) & (df["cum_capacity"] > 0)]

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(df["cum_capacity"], df["module_cost"], color="#F59E0B",
            marker="o", ms=2.5, lw=1.2)
    # log-log learning fit: learning rate = 1 - 2^slope
    hist = df[df["Year"] <= LATEST_YEAR]
    slope = float(np.polyfit(np.log(hist["cum_capacity"]),
                             np.log(hist["module_cost"]), 1)[0])
    lr = 1.0 - 2.0 ** slope
    # annotate a few years
    for yr in (1975, 1990, 2000, 2010, 2020, LATEST_YEAR):
        row = df[df["Year"] == yr]
        if len(row):
            ax.annotate(str(yr), xy=(row["cum_capacity"].iloc[0],
                                     row["module_cost"].iloc[0]),
                        xytext=(3, -9), textcoords="offset points",
                        fontsize=6, color="#4B5563")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Cumulative installed solar PV capacity (GW)")
    ax.set_ylabel("Solar PV module cost (US$ 2015 per W)")
    ax.set_title(f"Solar PV learning curve: module cost vs cumulative "
                 f"deployment (learning rate {lr*100:.0f}%)",
                 loc="left", fontweight="bold")
    caption_store["fig8"] = (
        f"Figure 8 | Solar PV module cost versus cumulative installed "
        f"capacity, 1975-{LATEST_YEAR} (log-log). The log-log slope implies a "
        f"learning rate of {lr*100:.0f}% (descriptive log-log association: "
        f"cost reduction per doubling of cumulative capacity). This is not "
        f"a causal learning estimate. Source: Our World in Data compilation "
        f"(solar-pv-prices-vs-cumulative-capacity), underlying data "
        f"agriculture/academia compilations; fit method in src/04_visualize.py."
    )
    savefig(fig, "fig8_solar_learning_curve")


# ---------------------------------------------------------------------------
# Figure 9 - world per-capita CI trajectory (claim C5 as a time series)
# ---------------------------------------------------------------------------
def fig9() -> None:
    """Figure 9: world per-capita capacity confidence band over time."""
    w = pd.read_csv(TABLES_DIR / "percapita_world_ci_series.csv")

    fig, (ax, axcov) = plt.subplots(
        2, 1, figsize=(6.5, 4.6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    series = [
        ("reporting_country_w_per_capita", "#1D4ED8", "-",
         "Reporting-country capacity / reporting-country population"),
        ("fixed_country_set_w_per_capita", "#15803D", "-",
         "Fixed complete panel capacity / fixed-panel population"),
        ("reported_capacity_per_global_person", "#C2410C", "--",
         "Reported capacity / global population"),
    ]
    for prefix, color, ls, label in series:
        ax.fill_between(w["year"], w[f"{prefix}_ci_low"],
                        w[f"{prefix}_ci_high"], color=color, alpha=0.12)
        ax.plot(w["year"], w[prefix], color=color, lw=1.5, ls=ls,
                label=label)
    ax.set_ylabel("W per person\n(scope varies by series)")
    ax.legend(loc="upper left", fontsize=6)
    ax.set_title("Reporting-country capacity indicators and population "
                 "coverage, 2000-2024", loc="left", fontweight="bold")

    axcov.plot(w["year"], w["population_coverage_pct"], color="#7C3AED",
               lw=1.4, label="Population coverage")
    axcov.set_ylabel("Coverage (%)", color="#7C3AED")
    axcov.tick_params(axis="y", labelcolor="#7C3AED")
    axcov.set_xlabel("Year")
    axn = axcov.twinx()
    axn.plot(w["year"], w["matched_reporting_countries"], color="#6B7280",
             lw=1.0, ls="--", label="Matched reporters")
    axn.set_ylabel("Countries", color="#6B7280")
    axn.tick_params(axis="y", labelcolor="#6B7280")
    axn.spines["right"].set_visible(True)
    lines = axcov.get_lines() + axn.get_lines()
    axcov.legend(lines, [line.get_label() for line in lines],
                 loc="lower right", fontsize=5.5)
    fig.tight_layout()

    first, last = w.iloc[0], w.iloc[-1]
    caption_store["fig9"] = (
        f"Figure 9 | Three distinct world-series indicators, {FIRST_YEAR}-"
        f"{LATEST_YEAR}: reporting-country solar PV + wind + geothermal "
        f"capacity per reporting-country person; the same reported capacity "
        f"per global person; and a strict fixed-country complete panel. "
        f"Population coverage is reporting-country population divided by "
        f"global population ({first['population_coverage_pct']:.1f}% in "
        f"{int(first['year'])}; {last['population_coverage_pct']:.1f}% in "
        f"{int(last['year'])}). The fixed panel contains "
        f"{int(last['fixed_country_set_size'])} countries with all three "
        f"technologies and population in every year. Bands are 95% "
        f"Monte-Carlo scenario intervals from separately declared reporting, "
        f"population and classification/version assumptions; the additional "
        f"coverage assumption applies only to the reported-capacity/global-"
        f"population series. The reported-capacity/global-population series "
        f"is not global renewable capacity per capita. The table also "
        f"contains fixed-panel reported capacity per global person. "
        f"Source: Ember via OWID; UN WPP; World Bank WDI; "
        f"tables/percapita_world_ci_series.csv."
    )
    savefig(fig, "fig9_world_percapita_ci_series")


# ---------------------------------------------------------------------------
def main() -> None:
    """Run the B visualisation suite."""
    data = {
        "aggregates": pd.read_parquet(PROCESSED_DIR / "aggregates_long.parquet"),
        "capacity": pd.read_parquet(PROCESSED_DIR / "capacity_long.parquet"),
        "generation": pd.read_parquet(PROCESSED_DIR / "generation_long.parquet"),
    }
    summary = json.loads((TABLES_DIR / "global_summary.json")
                         .read_text(encoding="utf-8"))
    fig1(data, summary)
    fig2(data)
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()
    fig9()
    (FIGURES_DIR / "_captions.json").write_text(
        json.dumps(caption_store, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("[04] captions -> figures/_captions.json")


if __name__ == "__main__":
    main()
