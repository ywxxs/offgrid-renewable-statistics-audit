
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
11_visualize.py — full visualisation suite (v1 §10.4: >= 8 figures with a story; 18 delivered)

Conventions (v1 §8.3)
--------------
- every figure saved as both .png (for the README, 300 dpi) and .svg (vector submission version)
- every figure carries an academic caption: "Figure N | title. Source: ..."
- font: sans-serif; sized for a single-column paper (6.2 in wide)
- no Unicode subscript characters in labels (font compatibility)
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

FIG, TAB = CC.FIGURES, CC.TABLES
PROCESSED = CC.PROCESSED

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 120, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False,
})
C_TECH = {"Solar PV": "#F59E0B", "Hydropower": "#2D7FF9", "Wind": "#10B981",
          "Bioenergy": "#8B5CF6", "Geothermal": "#EF4444", "Other RE": "#9CA3AF",
          "Pumped storage": "#6366F1", "CSP": "#FB923C", "Marine": "#06B6D4",
          "Mixed": "#A3A3A3", "Other": "#D1D5DB"}
CAP = []  # caption collection


def save(fig: plt.Figure, name: str, caption: str) -> None:
    """Save a figure as PNG (300 dpi) and register its caption in the module CAP list."""
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    CAP.append((name, caption))
    print(f"    saved {name}.png/.svg")


def load(*names):
    """Load the named processed tables (parquet or csv) as a tuple."""
    return tuple(pd.read_parquet(PROCESSED / n) if n.endswith(".parquet")
                 else pd.read_csv(TAB / n) for n in names)


# ---------------------------------------------------------------- data figures
def fig01_offgrid_stacked(panel):
    """Figure 1: stacked area of the off-grid capacity stock by technology family, 2000-2023."""
    by = (panel.groupby(["year", "tech_family"])["capacity_mw"].sum().unstack() / 1000)
    top = by.sum().sort_values(ascending=False).index[:8]
    by = by[top]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.stackplot(by.index, by.T, labels=by.columns,
                 colors=[C_TECH.get(c, "#999") for c in by.columns], alpha=0.92)
    ax.set_xlabel("Year"); ax.set_ylabel("Off-grid capacity (GW)")
    ax.set_title("Global off-grid renewable capacity by technology (2000-2023)", fontsize=11)
    ax.legend(loc="upper left", frameon=False, fontsize=7, ncol=2)
    save(fig, "fig01_offgrid_capacity_stacked",
         "Figure 1 | Global off-grid renewable installed capacity stacked by technology, 2000–2023."
         "Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract (authoritative panel).")


def fig02_offgrid_vs_access(master, acc):
    """Figure 2: off-grid capacity versus survey electricity access for six benchmark countries."""
    sel = ["KEN", "NGA", "ETH", "BGD", "TZA", "UGA"]
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.4), sharex=True)
    for iso in sel:
        m = master[master["iso3"] == iso].sort_values("year")
        a = acc[(acc["iso3"] == iso)].sort_values("year")
        axes[0].plot(m["year"], m["offgrid_renewable_capacity_mw"], label=iso)
        axes[1].plot(a["year"], a["access_pct"], label=iso)
    axes[0].set_title("Off-grid capacity (MW)", fontsize=10); axes[0].set_ylabel("MW")
    axes[1].set_title("Electrification rate (%)", fontsize=10); axes[1].set_ylabel("%")
    axes[1].legend(frameon=False, fontsize=7)
    for ax in axes: ax.set_xlabel("Year")
    fig.suptitle("Capacity growth ≠ electrification: the six-country divergence", fontsize=11)
    save(fig, "fig02_capacity_vs_access_divergence",
         "Figure 2 | Divergence of off-grid installations (left) and electrification rate (right): installations keep growing while the electrification rate climbs slowly."
         "Source: IRENA Off-grid Renewable Energy Statistics 2024; World Bank/WHO electrification rate (OWID-hosted).")


def fig03_sdg7b1_heatmap(master):
    """Figure 3: SDG 7.b.1 per-capita capacity heatmap (countries by years, log colour scale)."""
    d = master[master["year"] >= 2005]
    top = (d[d["year"] == 2023].nlargest(32, "offgrid_renewable_w_per_capita")["iso3"].tolist())
    piv = d[d["iso3"].isin(top)].pivot_table(index="iso3", columns="year",
                                             values="offgrid_renewable_w_per_capita")
    piv = piv.reindex(top)
    fig, ax = plt.subplots(figsize=(6.6, 5.4))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#D1D5DB")  # unreported = light grey, avoiding ambiguous NaN rendering
    im = ax.imshow(np.ma.masked_invalid(np.log10(piv.to_numpy())),
                   aspect="auto", cmap=cmap)
    ax.set_yticks(range(len(piv.index)), piv.index, fontsize=7)
    ax.set_xticks(range(0, len(piv.columns), 3), piv.columns[::3])
    ax.set_xlabel("Year")
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label("log10 off-grid capacity p.c. (W/person)", fontsize=8)
    ax.set_title("Off-grid renewable capacity p.c.: top 32 countries (grey = not reported)", fontsize=11)
    save(fig, "fig03_sdg7b1_heatmap",
         "Figure 3 | Off-grid per-capita installations heatmap (log scale), 2005–2023."
         "Source: IRENA Off-grid Renewable Energy Statistics 2024 + UN WPP population.")


def fig04_quality_heatmap(panel, flags=None):
    """Figure 4: validation-flag density heatmap by country and year."""
    piv = panel.groupby(["iso3", "year"])["capacity_mw"].sum().unstack()
    cov = piv.notna().astype(int)
    order = cov[cov.columns[cov.columns >= 2010]].sum(axis=1).sort_values().index
    sub = cov.loc[order[::3]]  # subsample to reduce density
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.imshow(sub.to_numpy(), aspect="auto", cmap="RdYlGn", vmin=-0.2, vmax=1)
    ax.set_yticks(range(len(sub.index)), sub.index, fontsize=6)
    ax.set_xticks(range(0, len(sub.columns), 3), sub.columns[::3])
    ax.set_xlabel("Year"); ax.set_title("Off-grid data coverage: green = reported, red = missing", fontsize=11)
    save(fig, "fig04_data_coverage_heatmap",
         "Figure 4 | Off-grid data coverage (missingness as evidence): reporting start and missingness patterns differ by country,"
         "but this alone cannot prove a missingness mechanism. Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract.")


def _choropleth(values: pd.Series, name: str, caption: str, cmap="RdYlGn",
                title=""):
    """Render a world choropleth map for one series and register it as a figure."""
    import geopandas as gpd
    import map_china
    gdf = gpd.read_file(CC.RAW / "countries.geo.json")[["id", "geometry"]]
    gdf = map_china.replace_china(gdf, iso_col="id")
    gdf = gdf.merge(values.rename("v"), left_on="id", right_index=True, how="left")
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    vmin = float(np.nanmin(values)) if len(values) else 0.0
    vmax = float(np.nanmax(values)) if len(values) else 1.0
    gdf.plot(column="v", ax=ax, cmap=cmap, missing_kwds=dict(color="#E5E7EB"),
             vmin=vmin, vmax=vmax, linewidth=0.1, edgecolor="white")
    map_china.ten_dash(ax)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    save(fig, name, caption)


def fig05_dqi_map(dqi):
    """Figure 5: world map of the descriptive data quality index (2022)."""
    v = dqi[dqi["year"] == 2022].set_index("iso3")["dqi"]
    _choropleth(v, "fig05_dqi_choropleth",
                "Figure 5 | Descriptive data quality audit score (DQI, 0–100; not a reliability probability), 2022."
                "Source: this study's computation (IRENA 2024 + UN SDG + revision history + five-layer validation).",
                cmap="RdYlGn", title="DQI data-quality index (2022)")


def fig06_revision_map(rev_country):
    """Figure 6: world map of mean relative revision magnitude by country."""
    v = rev_country.set_index("iso3")["rel_abs_mean"].dropna()
    _choropleth(v, "fig06_revision_map",
                "Figure 6 | IRENA 2021→2024 off-grid installation relative revision magnitude (|Δ|/max, mean)."
                "Source: 2024 authoritative off-grid panel vs 2021 generic mirror.",
                cmap="Reds", title="Revision magnitude (2021→2024)")


def fig07_reconciliation_map(attr):
    """Figure 7: world map of the mean absolute log reconciliation gap."""
    v = attr.dropna(subset=["abs_log_gap"]).groupby("iso3")["abs_log_gap"].mean()
    _choropleth(v, "fig07_reconciliation_residual_map",
                "Figure 7 | Log residuals of IRENA detail recomputation against official UN SDG 7.b.1 values (mean)."
                "Source: IRENA 2024; UN SDG Global Database.",
                cmap="Purples", title="Cross-source residual |log(IRENA/UN)|")


def fig08_nameplate_vs_energy_index(ne):
    """Figure 8: nameplate capacity versus energy index scatter (log-log, regional colour)."""
    d = ne.dropna(subset=["nameplate_wc", "energy_index_wc"])
    d = d[(d["nameplate_wc"] > 0) & (d["energy_index_wc"] > 0)].copy()
    d["lr"] = np.log10(d["nameplate_wc"].clip(lower=1e-2))
    d["le"] = np.log10(d["energy_index_wc"].clip(lower=1e-2))
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.scatter(d["lr"], d["le"], s=22, c="#2D7FF9", alpha=0.7, edgecolor="white", lw=0.4)
    lim = [min(d["lr"].min(), d["le"].min()) - 0.3, max(d["lr"].max(), d["le"].max()) + 0.3]
    ax.plot(lim, lim, "k--", lw=0.8, label="Nameplate = energy index (diagonal)")
    for lab in d.nlargest(4, "nameplate_wc")["iso3"]:
        r = d[d["iso3"] == lab].iloc[0]
        ax.annotate(lab, (r["lr"], r["le"]), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    ax.set_xlabel("log10 nameplate off-grid capacity p.c. (W/person)")
    ax.set_ylabel("log10 irradiance-normalized energy index (W/person)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Nameplate vs energy index: irradiance changes the ranking", fontsize=11)
    save(fig, "fig08_nameplate_vs_energy_index",
         "Figure 8 | Nameplate per capita vs the irradiation-normalised energy output index. The index is not reliable capacity or ELCC."
         "Source: IRENA 2024; PV-GIS TMY (EU JRC).")


def fig09_penumbra(pen):
    """Figure 9: missing-data penumbra - missing years versus log GDP with marginal histograms."""
    d = pen.dropna(subset=["log_gdp"]).copy()
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    regions = d["region"].dropna().unique()
    cmap = plt.get_cmap("tab10")
    for i, reg in enumerate(regions):
        s = d[d["region"] == reg]
        ax.scatter(s["log_gdp"], s["missing_rate"], s=26, alpha=0.75,
                   color=cmap(i % 10), label=reg, edgecolor="white", lw=0.4)
    if len(d) > 10:
        x = d["log_gdp"].to_numpy(); y = d["missing_rate"].to_numpy()
        k, b = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 30)
        ax.plot(xs, np.polyval([k, b], xs), "k--", lw=0.9,
                label=f"OLS slope {k:+.3f}")
    ax.set_xlabel("log GDP per capita (USD, 2021)")
    ax.set_ylabel("2010-2022 off-grid reporting gap rate")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("The penumbra: reporting gaps track high-income late starters", fontsize=11)
    save(fig, "fig09_penumbra_missing_vs_gdp",
         "Figure 9 | Off-grid reporting missingness vs GDP per capita: the direction contradicts intuition, consistent with later reporting onset in high-income countries"
         "but this alone cannot prove the mechanism. Source: IRENA Off-grid Renewable Energy Statistics 2024; World Bank.")


def fig10_volatility_map(vol):
    """Figure 10: world map of new-installation volatility (coefficient of variation)."""
    v = vol.dropna(subset=["cv_log"]).set_index("iso3")["cv_log"]
    _choropleth(v, "fig10_volatility_map",
                "Figure 10 | Log coefficient of variation of off-grid installations. High volatility can come from real deployment, scope changes or revisions,"
                "and cannot alone be read as unreliable data. Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract.",
                cmap="Oranges", title="Data volatility (log CV)")


def fig11_inequality(ineq):
    """Figure 11: within-country inequality of renewable capacity per capita."""
    d = ineq.dropna(subset=["total_renewable_capacity_w_per_capita"]).copy()
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    sc = ax.scatter(np.log10(d["total_renewable_capacity_w_per_capita"].clip(lower=1e-2)), d["offgrid_share"] * 100,
                    s=24, c=d["OEI"], cmap="magma", alpha=0.85, edgecolor="white", lw=0.4)
    fig.colorbar(sc, ax=ax, pad=0.02).set_label("Off-grid electrification inequality index (OEI)", fontsize=8)
    for lab in d.nlargest(4, "OEI")["iso3"]:
        r = d[d["iso3"] == lab].iloc[0]
        ax.annotate(lab, (np.log10(max(r["total_renewable_capacity_w_per_capita"], 1e-2)), r["offgrid_share"] * 100),
                    fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("log10 SDG 7.b.1 capacity p.c. (W/person)")
    ax.set_ylabel("Off-grid share of total capacity (%)")
    ax.set_title("Energy-justice blind spot: 3-D inequality space", fontsize=11)
    save(fig, "fig11_inequality_scatter",
         "Figure 11 | Per-capita installations × off-grid share × inequality index (colour = OEI)."
         "Source: IRENA Off-grid Renewable Energy Statistics 2024 (off-grid) + generic IRENA 2024 (total renewable);"
         "World Bank Gini; electrification rate.")


def fig12_ranking_ci(rank):
    """Figure 12: per-capita capacity ranking with bootstrap confidence intervals (top 25)."""
    d = rank.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    y = np.arange(len(d))
    point = d["offgrid_renewable_capacity_w_per_capita"]
    lo = d["offgrid_renewable_capacity_ci_low"]
    hi = d["offgrid_renewable_capacity_ci_high"]
    ax.errorbar(point, y, xerr=[point - lo, hi - point],
                fmt="o", ms=4, lw=1, capsize=2, color="#2D7FF9", ecolor="#93C5FD")
    ax.set_yticks(y, [f"{int(r)} {n}" for r, n in zip(d["rank"], d["iso3"])], fontsize=7)
    ax.set_xlabel("Off-grid renewable capacity p.c. (W/person, log scale)")
    ax.set_xscale("log")
    ax.set_title("Off-grid renewable capacity ranking with marginal 95% CIs", fontsize=11)
    save(fig, "fig12_sdg7_ranking_with_ci",
         "Figure 12 | Off-grid renewable capacity top 25 with marginal 95% CIs. Ranking significance must consult "
         "the shared-shock pairwise difference intervals in sdg7_pairwise_covariance.csv; marginal-interval overlap must not be used to infer it.")


def fig13_rupture_timeline(master, rupture):
    """Figure 13: capacity timelines for six countries with detected ruptures marked."""
    sel = ["KEN", "IND", "TUN", "SLV", "SYR", "NRU"]
    fig, axes = plt.subplots(len(sel), 1, figsize=(6.2, 7.2), sharex=True)
    rup = rupture[rupture["iso3"].isin(sel) & rupture["significant"]]
    for ax, iso in zip(axes, sel):
        m = master[master["iso3"] == iso].sort_values("year")
        ax.plot(m["year"], m["offgrid_renewable_capacity_mw"], color="#2D7FF9", lw=1.2)
        bps = rup[rup["iso3"] == iso]
        for _, b in bps.iterrows():
            ax.axvline(b["break_year"], color="#EF4444", ls=":", lw=1)
            ymax = m["offgrid_renewable_capacity_mw"].max() or 1
            ax.annotate(f"{int(b['break_year'])} | Chow p={b['chow_p']:.1g}",
                        (b["break_year"], ymax * 0.92), fontsize=6, color="#EF4444",
                        rotation=90, va="top", ha="right")
        ax.set_ylabel(iso, fontsize=8, rotation=0, labelpad=24)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Year")
    fig.suptitle("Methodological changepoints: PELT (red dashed) + Chow test", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save(fig, "fig13_rupture_timeline",
         "Figure 13 | Off-grid installation time series with PELT-detected breakpoints (red dashed, Chow p<0.05)."
         "Candidate breakpoints can come from deployment pulses, statistical revisions or method changes; the mechanism is unidentified."
         "Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract.")


def fig14_marginal(mc):
    """Figure 14: marginal association slopes of finance and access with capacity, by region."""
    d = mc.dropna(subset=["association_slope"])
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    colors = ["#EF4444" if str(v).startswith("significant") else "#9CA3AF" for v in d["verdict"]]
    ax.barh(d["region"], d["association_slope"], color=colors)
    for i, (r, p) in enumerate(zip(d["association_slope"], d["p_value"])):
        ax.text(r, i, f"  p={p:.2g}", fontsize=7, va="center")
    ax.set_xlabel("association slope: log renewable capacity p.c. vs access (pp)")
    ax.set_title("Descriptive association varies by region; not a causal effect", fontsize=11)
    save(fig, "fig14_marginal_contribution",
         "Figure 14 | Regional descriptive associations of per-capita renewable installations with the electrification rate in the unsaturated-country sample."
         "Cross-sectional OLS cannot be interpreted as a causal marginal contribution. Source: IRENA 2024 + World Bank.")


def fig15_ladder(L):
    """Figure 15: the conceptual ladder from nameplate to available energy (world totals)."""
    g = L[["L1_nameplate_mw", "L2_energy_index_mw",
           "L3_generation_gwh", "L4_available_gwh"]].sum()
    # capacity (GW) and generation (GWh) have different dimensions: left/right panels each keep one dimension, never mixed axes
    panels = [
        ([("L1 nameplate", g["L1_nameplate_mw"] / 1000),
          ("L2 energy index", g["L2_energy_index_mw"] / 1000)], "GW",
         f"CF scaling ×{g['L2_energy_index_mw'] / g['L1_nameplate_mw']:.3f}"),
        ([("L3 generation", g["L3_generation_gwh"]),
          ("L4 available", g["L4_available_gwh"])], "GWh",
         f"losses {1 - g['L4_available_gwh'] / g['L3_generation_gwh']:.1%}"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4))
    for ax, (pair, unit, note) in zip(axes, panels):
        labels, vals = zip(*pair)
        bars = ax.bar(labels, vals, color=["#93C5FD", "#2D7FF9"], width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center",
                    va="bottom", fontsize=8.5)
        ax.set_ylabel(unit)
        ax.set_ylim(0, max(vals) * 1.24)
        ax.text(0.5, 0.93, note, transform=ax.transAxes, ha="center",
                fontsize=8.5, color="#374151")
    fig.suptitle("Conceptual ladder: nameplate to usable electricity (left: capacity / right: generation)",
                 fontsize=11, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    save(fig, "fig15_conceptual_ladder",
         "Figure 15 | Conceptual ladder: left=nameplate to irradiance-normalized energy index; "
         "right=generation to available electricity. L2 is not reliable capacity. Source: IRENA 2024.")


def fig16_benford(panel):
    """Figure 16: Benford first-digit diagnostic of capacity values (descriptive only)."""
    off = panel[panel["capacity_mw"].fillna(0) > 0]
    v = off["capacity_mw"].dropna()
    digits = (v / 10 ** np.floor(np.log10(v))).astype(int)
    freq = np.bincount(digits, minlength=10)[1:10] / len(digits)
    ben = np.log10(1 + 1 / np.arange(1, 10))
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    x = np.arange(1, 10)
    ax.bar(x - 0.18, freq, width=0.36, label="Observed", color="#2D7FF9")
    ax.bar(x + 0.18, ben, width=0.36, label="Benford expected", color="#F59E0B")
    ax.set_xlabel("Leading digit"); ax.set_ylabel("Frequency")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Benford forensics: leading-digit distribution of off-grid capacity", fontsize=11)
    save(fig, "fig16_benford",
         "Figure 16 | Off-grid capacity leading digits vs Benford's law: the overall deviation is significant (affected by lower-bound truncation and"
         "mixed magnitudes; forensic conclusions need cautious reading). Source: IRENA Off-grid Renewable Energy Statistics 2024 dedicated extract.")


def fig17_source_corr(sources):
    """Figure 17: cross-source correlation matrix of the total-renewable indicator."""
    d = pd.read_csv(TAB / "source_independence.csv")
    m = d[d["matrix"].str.startswith("2024")].drop(columns=["matrix"]).set_index("source")
    m = m.astype(float)
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(m.to_numpy(), cmap="Blues", vmin=0.99, vmax=1.0)
    ax.set_xticks(range(len(m.columns)), [c.split("_")[0] for c in m.columns], fontsize=8)
    ax.set_yticks(range(len(m.index)), [c.split("_")[0] for c in m.index], fontsize=8)
    for i in range(len(m.index)):
        for j in range(len(m.columns)):
            ax.text(j, i, f"{m.iloc[i, j]:.4f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, pad=0.02)
    ax.set_title("Multi-source progeny: SDG 7.b.1 correlation matrix", fontsize=11)
    save(fig, "fig17_source_correlation",
         "Figure 17 | UN 7.b.1 metadata states the indicator is fed by IRENA; UN and IRENA detail correlate at ~0.9999,"
         "the published column correlates lower without changing the provenance judgement. 'Independent corroboration' is pseudo-independence. Source: this study.")


def fig18_revision_meta(rev_country):
    """Figure 18: revision magnitude versus GDP and SPI (revision meta-science)."""
    d = rev_country.dropna(subset=["rel_abs_mean"])
    fig, ax = plt.subplots(figsize=(5.8, 4))
    ax.hist(d["rel_abs_mean"] * 100, bins=40, color="#8B5CF6", alpha=0.8)
    ax.axvline(d["rel_abs_mean"].median() * 100, color="k", ls="--", lw=1,
               label=f"median {d['rel_abs_mean'].median():.1%}")
    ax.set_xlabel("Mean relative revision |Δ|/max per country (%)")
    ax.set_ylabel("Number of countries")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Revision-rate distribution (meta-science): whose data rides the rollercoaster", fontsize=11)
    save(fig, "fig18_revision_distribution",
         "Figure 18 | Country distribution of IRENA 2021→2024 revision magnitude."
         "Source: 2024 authoritative off-grid panel vs 2021 generic mirror, aligned cell by cell.")


# ---------------------------------------------------------------- main
def main() -> int:
    """Run the A visualisation suite (fig01-fig18) and write CAPTIONS.md."""
    print("=" * 78)
    print("OffGrid-SDG7 · 11_visualize — full visualisation suite (18 figures)")
    print("=" * 78)
    panel, master = load(CC.OFFGRID_PANEL_FILENAME, "offgrid_master.parquet")
    acc = pd.read_parquet(PROCESSED / "owid_access.parquet")
    fig01_offgrid_stacked(panel)
    fig02_offgrid_vs_access(master, acc)
    fig03_sdg7b1_heatmap(master)
    fig04_quality_heatmap(panel)
    dqi = pd.read_csv(TAB / "dqi_scores.csv")
    fig05_dqi_map(dqi)
    rev_country = pd.read_csv(TAB / "revision_country.csv")
    fig06_revision_map(rev_country)
    attr = pd.read_csv(TAB / "reconciliation_attribution.csv")
    fig07_reconciliation_map(attr)
    ne = pd.read_csv(TAB / "nameplate_vs_energy_index.csv")
    fig08_nameplate_vs_energy_index(ne)
    pen = pd.read_csv(TAB / "penumbra_missing_by_country.csv")
    fig09_penumbra(pen)
    vol = pd.read_csv(TAB / "volatility_cv.csv")
    fig10_volatility_map(vol)
    ineq = pd.read_csv(TAB / "inequality_index.csv")
    fig11_inequality(ineq)
    rank = pd.read_csv(TAB / "sdg7_ranking_with_ci.csv")
    fig12_ranking_ci(rank)
    rupture = pd.read_csv(TAB / "rupture_detection.csv")
    fig13_rupture_timeline(master, rupture)
    mc = pd.read_csv(TAB / "capacity_access_association_by_region.csv")
    fig14_marginal(mc)
    L = pd.read_csv(TAB / "conceptual_ladder.csv")
    fig15_ladder(L)
    fig16_benford(panel)
    sources = pd.read_csv(TAB / "source_independence.csv")
    fig17_source_corr(sources)
    fig18_revision_meta(rev_country)

    with open(FIG / "CAPTIONS.md", "w", encoding="utf-8") as f:
        f.write("# Caption summary (OffGrid-SDG7)\n\n")
        for name, cap in CAP:
            f.write(f"**{name}**  \n{cap}\n\n")
    print(f"\n  {len(CAP)} figures produced (png 300 dpi + svg vector); captions in figures/CAPTIONS.md")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
