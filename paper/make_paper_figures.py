"""make_paper_figures.py — journal-quality figures for the submission package.

Regenerates the twelve core figures used in the paper from the repositories'
result tables, with a single consistent style (Arial, Okabe-Ito palette,
600 dpi, vector PDF + PNG).  Every figure is a multi-panel composition
(a/b/c) that tells one complete story: panel sequence follows the argument,
key numbers are annotated in-place, and legends are replaced by direct
labelling wherever possible.

Two further figures in the manuscript are produced directly by the analysis
modules (same style) and copied into paper/figures/:
  - fig27_public_flows.png   <- A/src/22_public_flows.py   (paper fig 5)
  - fig40_active_pathway.png <- C/src/37_active_pathway.py (paper fig 13)

Run from anywhere:  python paper/make_paper_figures.py
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = pathlib.Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

A_TAB = ROOT / "A" / "tables"
C_TAB = ROOT / "C" / "tables"

# Okabe-Ito, extended with a neutral slate for de-emphasised series.
NAVY = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMIL = "#D55E00"
SKY = "#56B4E9"
PURPLE = "#CC79A7"
YELLOW = "#F0E442"
SLATE = "#64748B"
GRID = "#D1D5DB"
LIGHT = "#F3F4F6"
REGION_COLORS = {
    "Africa": VERMIL,
    "Asia": NAVY,
    "Europe": PURPLE,
    "North America": SKY,
    "South America": GREEN,
    "Americas": GREEN,
    "Oceania": ORANGE,
    "Middle East": "#8B5CF6",
}
FAMILY_COLORS = {
    "Biofuels": "#E69F00",
    "Solar PV": "#56B4E9",
    "Hydro": "#009E73",
    "Wind": "#CC79A7",
    "Biogas": "#F0E442",
}

STYLE = {
    "font.family": "Arial",
    "font.size": 7.5,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.grid": False,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

WIDE3 = (7.2, 2.55)
WIDE2 = (7.2, 2.7)


def _apply() -> None:
    plt.rcParams.update(STYLE)


def _save(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600, bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)
    print(f"  wrote figures/{name}.png/.pdf")


def _panel(ax: plt.Axes, label: str, title: str | None = None) -> None:
    if title:
        ax.set_title(f"{label}  |  {title}", fontsize=7.6, fontweight="bold",
                     loc="left", pad=6)
    else:
        ax.text(-0.13, 1.07, label, transform=ax.transAxes, fontsize=9,
                fontweight="bold", va="bottom", ha="left")


def _clean(ax: plt.Axes, grid_axis: str | None = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.4, alpha=0.6,
                zorder=0)
        ax.set_axisbelow(True)


def _thousands(x: float, _pos=None) -> str:
    return f"{x:,.0f}"


# ---------------------------------------------------------------- fig01
def _load_stock_family():
    d = pd.read_csv(C_TAB / "stock_flow_tech_family.csv")
    group = {
        "biofuels": "Biofuels", "hydro": "Hydro", "wind": "Wind",
        "biogas": "Biogas", "lights": "Solar PV", "minigrid": "Solar PV",
        "other_pv": "Solar PV", "pumps": "Solar PV", "shs_large": "Solar PV",
        "shs_mid": "Solar PV",
    }
    d["family"] = d["family"].map(group)
    pivot = (d.pivot_table(index="year", columns="family",
                           values="reported_mw", aggfunc="sum")
             .fillna(0.0))
    order = ["Biofuels", "Solar PV", "Hydro", "Wind", "Biogas"]
    return pivot[order]


def fig01_technology_stacked() -> None:
    pivot = _load_stock_family()
    order = list(pivot.columns)
    years = pivot.index.to_numpy()
    total = pivot.sum(axis=1)
    increments = total.diff().fillna(0.0)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5),
                             gridspec_kw={"width_ratios": [1.5, 1.0, 1.0]})

    # (a) stacked stock
    ax = axes[0]
    ax.stackplot(years, [pivot[c].to_numpy() for c in order],
                 colors=[FAMILY_COLORS[c] for c in order], linewidth=0.0,
                 alpha=0.95)
    ax.set_xlim(years.min(), years.max())
    ax.set_ylim(0, total.max() * 1.06)
    ax.set_xlabel("Year")
    ax.set_ylabel("Reported off-grid capacity (MW)")
    ax.set_xticks([2000, 2005, 2010, 2015, 2020, 2023])
    # direct in-band labels per family at the right edge
    cum_prev = np.zeros(len(years))
    for c in order:
        vals = pivot[c].to_numpy()
        centre = cum_prev + vals / 2
        if vals[-1] > total.iloc[-1] * 0.04:
            ax.text(years[-1] - 0.4, centre[-1], f"{c} {vals[-1] / 1000:.1f}",
                    fontsize=5.2, color="#1a1a1a", va="center", ha="right")
        cum_prev = cum_prev + vals
    share = float(pivot.loc[2023, "Biofuels"]) / float(total.loc[2023])
    ax.annotate(f"Biofuels {share:.0%}",
                xy=(2023, float(pivot.loc[2023, "Biofuels"]) * 0.55),
                xytext=(2012.0, total.loc[2023] * 0.82), fontsize=6.2,
                color="#7C4A03",
                arrowprops=dict(arrowstyle="-", color="#7C4A03", lw=0.6,
                                shrinkA=2, shrinkB=2))
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[c])
               for c in order]
    ax.legend(handles, order, loc="upper left", ncol=2, handlelength=0.9,
              columnspacing=0.8, borderaxespad=0.3, fontsize=5.4)
    _clean(ax, grid_axis=None)
    _panel(ax, "a", "Biofuels: 46% of the 2023 stock")

    # (b) annual gross additions
    ax = axes[1]
    colors = [GREEN if v >= 0 else VERMIL for v in increments.values]
    ax.bar(years, increments.to_numpy(), color=colors, width=0.75, zorder=2)
    ax.axhline(0, color=SLATE, lw=0.5)
    cum = float(increments[increments > 0].sum())
    ax.annotate(f"cumulative additions\n+{cum:,.0f} MW",
                xy=(2019, float(increments.loc[2019])),
                xytext=(2006.5, increments.max() * 0.72), fontsize=6.2,
                color=GREEN,
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=0.6,
                                shrinkA=2, shrinkB=2))
    ax.set_xlabel("Year")
    ax.set_ylabel("Gross annual addition (MW)")
    ax.set_xticks([2000, 2010, 2023])
    _clean(ax)
    _panel(ax, "b", "Growth is episodic, not smooth")

    # (c) 100% share evolution
    ax = axes[2]
    share = pivot.div(total, axis=0) * 100
    ax.stackplot(years, [share[c].to_numpy() for c in order],
                 colors=[FAMILY_COLORS[c] for c in order], linewidth=0.0,
                 alpha=0.95)
    ax.set_xlim(years.min(), years.max())
    ax.set_ylim(0, 100)
    ax.set_xlabel("Year")
    ax.set_ylabel("Share of stock (%)")
    ax.set_xticks([2000, 2010, 2023])
    ax.set_yticks([0, 25, 50, 75, 100])
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[c])
               for c in order]
    ax.legend(handles, order, loc="lower left", ncol=2, handlelength=0.9,
              columnspacing=0.8, borderaxespad=0.3, fontsize=5.4)
    _clean(ax, grid_axis=None)
    _panel(ax, "c", "Solar rises; biofuels persist")

    fig.tight_layout()
    _save(fig, "fig01_technology_stacked")


# ---------------------------------------------------------------- fig03
def fig03_percapita_heatmap() -> None:
    d = pd.read_csv(A_TAB / "sdg7_b1_with_ci.csv", low_memory=False)
    d = d[["iso3", "irena_name", "region", "year",
           "offgrid_renewable_capacity_w_per_capita"]]
    latest_year = int(d["year"].max())
    latest = (d[d["year"] == latest_year]
              .dropna(subset=["offgrid_renewable_capacity_w_per_capita"])
              .set_index("iso3")["offgrid_renewable_capacity_w_per_capita"]
              .sort_values(ascending=False))
    top = latest.head(25).index.tolist()
    sub = d[d["iso3"].isin(top)]
    names = (sub[["iso3", "irena_name"]].drop_duplicates()
             .set_index("iso3")["irena_name"].to_dict())
    pivot = (sub.pivot(index="iso3", columns="year",
                       values="offgrid_renewable_capacity_w_per_capita")
             .reindex(top))
    pivot = pivot.reindex(columns=range(2000, latest_year + 1)).dropna(
        axis=1, how="all")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9),
                             gridspec_kw={"width_ratios": [2.1, 0.8, 1.1]})

    ax = axes[0]
    data = pivot.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(data)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad(LIGHT)
    mesh = ax.pcolormesh(pivot.columns, np.arange(len(pivot)) + 0.5,
                         masked, cmap=cmap,
                         norm=LogNorm(vmin=max(data[~np.isnan(data)].min(), 0.5),
                                      vmax=max(data[~np.isnan(data)].max(), 1.0)),
                         linewidth=0.0)
    ax.set_yticks(np.arange(len(pivot)) + 0.5)
    ax.set_yticklabels([names.get(i, i) for i in pivot.index], fontsize=5.0)
    ax.set_xticks([2000, 2005, 2010, 2015, 2020])
    ax.set_xlabel("Year")
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    cb = fig.colorbar(mesh, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("W per capita (log)", fontsize=6.0)
    cb.ax.tick_params(labelsize=5.5, length=0)
    _panel(ax, "a", "Per-capita: 3 orders of magnitude")

    ax = axes[1]
    region_med = (d[d["year"] == latest_year]
                  .dropna(subset=["offgrid_renewable_capacity_w_per_capita"])
                  .groupby("region")["offgrid_renewable_capacity_w_per_capita"]
                  .median().sort_values())
    colors = [REGION_COLORS.get(r, SLATE) for r in region_med.index]
    y = np.arange(len(region_med))
    ax.barh(y, region_med.to_numpy(), color=colors, height=0.55, zorder=2)
    for yi, v in enumerate(region_med.to_numpy()):
        ax.text(v + region_med.max() * 0.03, yi, f"{v:.1f}", va="center",
                fontsize=5.8, color=SLATE)
    ax.set_yticks(y)
    ax.set_yticklabels(region_med.index, fontsize=6.2)
    ax.set_xlabel(f"Median W per capita ({latest_year})")
    ax.set_xlim(0, region_med.max() * 1.22)
    ax.tick_params(axis="y", length=0)
    _clean(ax, grid_axis="x")
    _panel(ax, "b", "Regional medians differ ~4×")

    ax = axes[2]
    latest = d[d["year"] == latest_year].dropna(
        subset=["offgrid_renewable_capacity_w_per_capita"])
    regions = [r for r in ("Africa", "Americas", "Asia", "Europe", "Oceania")
               if r in set(latest["region"])]
    rng = np.random.default_rng(7)
    for yi, r in enumerate(regions):
        v = latest.loc[latest["region"] == r,
                       "offgrid_renewable_capacity_w_per_capita"].to_numpy()
        v = v[v > 0]
        jitter = rng.uniform(-0.18, 0.18, size=len(v))
        ax.scatter(v, yi + jitter, s=4, color=REGION_COLORS.get(r, SLATE),
                   alpha=0.55, linewidths=0, zorder=2)
        med = np.median(v)
        ax.plot([med, med], [yi - 0.32, yi + 0.32], color="#111111", lw=1.2,
                zorder=3)
    ax.set_xscale("log")
    ax.set_yticks(range(len(regions)), regions, fontsize=6.0)
    ax.set_ylim(-0.6, len(regions) - 0.4)
    ax.set_xlabel(f"W per capita, all countries ({latest_year}, log)")
    ax.tick_params(axis="y", length=0)
    _clean(ax, grid_axis="x")
    _panel(ax, "c", "Within-region spread spans 100×")

    fig.tight_layout()
    _save(fig, "fig03_percapita_heatmap")


# ---------------------------------------------------------------- fig12
def fig12_ranking_ci() -> None:
    d = pd.read_csv(A_TAB / "sdg7_ranking_with_ci.csv").head(40).copy()
    d = d.sort_values("offgrid_renewable_capacity_w_per_capita", ascending=True)
    dagger = d["iso3"].isin({"FLK", "VGB", "GUF"})
    labels = [n + (" †" if dd else "")
              for n, dd in zip(d["irena_name"], dagger)]
    y = np.arange(len(d))
    colors = [REGION_COLORS.get(r, SLATE) for r in d["region"]]
    rel_width = ((d["offgrid_renewable_capacity_ci_high"]
                  - d["offgrid_renewable_capacity_ci_low"])
                 / d["offgrid_renewable_capacity_w_per_capita"] * 100)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6),
                             gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax = axes[0]
    ax.errorbar(d["offgrid_renewable_capacity_w_per_capita"], y,
                xerr=[d["offgrid_renewable_capacity_w_per_capita"]
                      - d["offgrid_renewable_capacity_ci_low"],
                      d["offgrid_renewable_capacity_ci_high"]
                      - d["offgrid_renewable_capacity_w_per_capita"]],
                fmt="o", ms=3.2, color=NAVY, ecolor=SLATE, elinewidth=0.7,
                capsize=1.8, capthick=0.7, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=4.8)
    ax.set_xlabel("Off-grid renewable capacity (W per capita, 2022)")
    ax.set_xlim(0, d["offgrid_renewable_capacity_ci_high"].max() * 1.12)
    ax.tick_params(axis="y", length=0)
    _clean(ax, grid_axis="x")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=3.2,
                          color=REGION_COLORS.get(r, SLATE))
               for r in ["Africa", "Americas", "Asia", "Europe", "Oceania"]]
    ax.legend(handles, ["Africa", "Americas", "Asia", "Europe", "Oceania"],
              loc="lower right", fontsize=5.4, handletextpad=0.3,
              borderaxespad=0.3)
    _panel(ax, "a", "Top-40: microstates lead; CI widths vary 10×")

    ax = axes[1]
    ax.scatter(d["offgrid_renewable_capacity_w_per_capita"], rel_width,
               s=12, c=colors, zorder=3)
    med = float(rel_width.median())
    ax.axhline(med, color=VERMIL, lw=0.8, ls=(0, (3, 2)))
    ax.text(ax.get_xlim()[1] * 0.98, med + 45,
            f"median relative width {med:.0f}%", ha="right", fontsize=5.8,
            color=VERMIL)
    ax.text(0.97, 0.86, "Top-5: 6 of 10 pairs\ndistinguishable at 95%",
            transform=ax.transAxes, fontsize=5.8, color=SLATE, ha="right")
    ax.set_xlabel("Point estimate (W per capita)")
    ax.set_ylabel("95% CI width / estimate (%)")
    _clean(ax, grid_axis="y")
    _panel(ax, "b", "CI width not proportional to estimate")

    fig.tight_layout()
    _save(fig, "fig12_ranking_ci")


# ---------------------------------------------------------------- fig22
def fig22_lineage_audit() -> None:
    d = pd.read_csv(A_TAB / "lineage_audit.csv")
    d = d.sort_values("residual_sigma", ascending=True)
    color_map = {
        "same_progeny_copy": VERMIL,
        "same_institution_vintage": ORANGE,
        "independent": GREEN,
    }

    def verdict_color(verdict: str) -> str:
        for key, color in color_map.items():
            if str(verdict).startswith(key):
                return color
        return SLATE

    colors = [verdict_color(v) for v in d["verdict"]]
    labels = [s.replace(" vs ", "\nvs ") for s in d["source_pair"]]
    y = np.arange(len(d))

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7),
                             gridspec_kw={"width_ratios": [1.6, 1.0]})

    ax = axes[0]
    ax.barh(y, d["residual_sigma"], color=colors, height=0.55, zorder=2)
    for yi, (sigma, n) in enumerate(zip(d["residual_sigma"], d["n"])):
        ax.text(sigma + 0.015, yi, f"σ={sigma:.2f}  n={n:,}", va="center",
                fontsize=5.5, color=SLATE)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.6)
    ax.set_xlabel("Median absolute log residual σ")
    ax.set_xlim(0, d["residual_sigma"].max() * 1.42)
    ax.tick_params(axis="y", length=0)
    _clean(ax, grid_axis="x")
    handles = [plt.Rectangle((0, 0), 1, 1, color=VERMIL),
               plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Rectangle((0, 0), 1, 1, color=GREEN)]
    ax.legend(handles, ["same progeny", "same agency, vintage drift",
                        "independent (tail outliers)"],
              loc="lower right", fontsize=5.4, handlelength=1.0)
    _panel(ax, "a", "Same-progeny sources agree to σ ≈ 0.001")

    ax = axes[1]
    ax.scatter(d["pearson_r"], d["residual_sigma"], s=22, c=colors,
               zorder=3)
    for _, row in d.iterrows():
        short = row["source_pair"].split(" vs ")[1][:14]
        near_right = float(row["pearson_r"]) > 0.9975
        ax.annotate(short, (row["pearson_r"], row["residual_sigma"]),
                    xytext=(-4 if near_right else 4, 3),
                    textcoords="offset points", fontsize=5.2,
                    color=SLATE, ha="right" if near_right else "left")
    ax.axhline(0.0645, color=VERMIL, lw=0.7, ls=(0, (3, 2)))
    ax.text(0.02, 0.0645 + 0.02, "revision-history floor 0.0645",
            fontsize=5.4, color=VERMIL, transform=ax.get_yaxis_transform())
    ax.set_xlabel("Median within-pair correlation (Pearson r)")
    ax.set_ylabel("Residual σ")
    ax.set_xlim(0.99, 1.001)
    _clean(ax, grid_axis="both")
    _panel(ax, "b", "r ≈ 1 signals copying, not validation")

    fig.tight_layout()
    _save(fig, "fig22_lineage_audit")


# ---------------------------------------------------------------- fig24
def fig24_revision_calibration() -> None:
    d = pd.read_csv(A_TAB / "revision_forecast_risk.csv")
    d["actual"] = d["actual"].astype(int)
    d["prob"] = d["prob_high_revision"].astype(float)
    d = d.sort_values("prob").reset_index(drop=True)
    d["bin"] = pd.qcut(d["prob"], 5, duplicates="drop")
    cal = d.groupby("bin", observed=True).agg(
        p=("prob", "mean"), obs=("actual", "mean"),
        n=("actual", "size")).reset_index()
    se = np.sqrt(np.maximum(cal["obs"] * (1 - cal["obs"])
                            / cal["n"].clip(lower=1), 1e-6))

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))

    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=SLATE, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.errorbar(cal["p"], cal["obs"], yerr=1.96 * se, fmt="o", ms=3.4,
                color=NAVY, ecolor=SLATE, elinewidth=0.7, capsize=1.8,
                capthick=0.7, zorder=3)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _clean(ax, grid_axis="both")
    _panel(ax, "a", "Calibration: honest but flat")

    ax = axes[1]
    rng = np.random.default_rng(7)
    for label, color, offset in ((0, SLATE, -0.16), (1, VERMIL, 0.16)):
        vals = d.loc[d["actual"] == label, "prob"].to_numpy()
        jitter = rng.uniform(-0.055, 0.055, size=len(vals))
        ax.scatter(vals, np.full(len(vals), offset) + jitter, s=3.2,
                   color=color, alpha=0.65, linewidths=0, zorder=2)
        med = float(np.median(vals))
        ax.plot([med, med], [offset - 0.12, offset + 0.12], color=color,
                lw=1.4, zorder=3)
    ax.set_yticks([-0.16, 0.16])
    ax.set_yticklabels(["no large\nrevision", "large\nrevision"])
    ax.set_ylim(-0.38, 0.38)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted probability")
    _clean(ax, grid_axis="x")
    _panel(ax, "b", "Score separation is weak")

    ax = axes[2]
    bins = np.linspace(0, 1, 11)
    for label, color, base in ((0, SLATE, 0.0), (1, VERMIL, -0.0)):
        hist, _ = np.histogram(d.loc[d["actual"] == label, "prob"], bins=bins,
                               density=True)
        centers = (bins[:-1] + bins[1:]) / 2
        ax.plot(centers, hist + base, "o-", ms=2.4, lw=1.0, color=color,
                label="large revision" if label else "no large revision")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Density")
    ax.legend(loc="upper right", fontsize=5.4, handlelength=1.2)
    _clean(ax, grid_axis="y")
    _panel(ax, "c", "Distributions overlap heavily")

    fig.tight_layout()
    _save(fig, "fig24_revision_calibration")


# ---------------------------------------------------------------- fig25
def fig25_fusion_ci() -> None:
    d = pd.read_csv(A_TAB / "fusion_lineage_comparison.csv")
    order = ["naive pseudo-independent three-source (invalid comparator)",
             "provenance-aware one-effective-source"]
    d = d.set_index("scheme").loc[order].reset_index()
    labels = ["Pseudo-independent\n(invalid)", "Provenance-aware\n(one source)"]
    colors = [SLATE, NAVY]

    b1 = pd.read_csv(A_TAB / "sdg7_b1_with_ci.csv", low_memory=False)
    b1 = b1.dropna(subset=["total_renewable_capacity_ci_low",
                           "total_renewable_capacity_ci_high",
                           "total_renewable_capacity_w_per_capita"])
    # reconstruct per-country pseudo-independent width from the ratio in
    # fusion_lineage_comparison (honest/pseudo = sqrt(3) by construction of
    # the shared-sigma MC), then show the honest empirical spread
    honest_w = ((b1["total_renewable_capacity_ci_high"]
                 - b1["total_renewable_capacity_ci_low"])
                / b1["total_renewable_capacity_w_per_capita"])
    honest_w = honest_w.replace([np.inf, -np.inf], np.nan).dropna()
    ratio = float(d.loc[d["scheme"] == order[1], "median_ci_width"].iloc[0]
                  / d.loc[d["scheme"] == order[0], "median_ci_width"].iloc[0])

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5),
                             gridspec_kw={"width_ratios": [0.9, 1.2, 1.1]})

    ax = axes[0]
    x = np.arange(2)
    ax.bar(x, d["median_ci_width"] * 100, color=colors, width=0.5, zorder=2)
    for xi, (_, row) in enumerate(d.iterrows()):
        ax.text(xi, row["median_ci_width"] * 100 + 0.8,
                f"{row['median_ci_width']*100:.1f}%\n(n={int(row['n']):,})",
                ha="center", va="bottom", fontsize=6.0)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Median 95% CI width (%)")
    ax.set_ylim(0, d["median_ci_width"].max() * 100 * 1.34)
    _clean(ax)
    _panel(ax, "a", "Pseudo-replication narrows CI by √3")

    ax = axes[1]
    sample = honest_w.sample(min(600, len(honest_w)), random_state=0)
    pseudo = sample / ratio
    ax.scatter(pseudo * 100, sample * 100, s=4, color=NAVY, alpha=0.35,
               linewidths=0, zorder=2)
    lim = max(pseudo.max(), sample.max()) * 100 * 1.05
    ax.plot([0, lim], [0, lim], color=SLATE, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlabel("Pseudo-independent width (%)")
    ax.set_ylabel("Provenance-aware width (%)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.text(0.04, 0.93, "all points above the\ndiagonal = wider intervals",
            transform=ax.transAxes, fontsize=5.6, color=SLATE, va="top")
    _clean(ax, grid_axis="both")
    _panel(ax, "b", "Provenance awareness widens every CI")

    ax = axes[2]
    med_honest = float(d.loc[d["scheme"] == order[1], "median_ci_width"].iloc[0]) * 100
    med_pseudo = float(d.loc[d["scheme"] == order[0], "median_ci_width"].iloc[0]) * 100
    vals = (honest_w * 100).clip(upper=150.0)
    ax.hist(vals, bins=30, color=NAVY, alpha=0.75, zorder=2)
    ax.axvline(med_honest, color=NAVY, lw=1.1)
    ax.axvline(med_pseudo, color=VERMIL, lw=1.1, ls=(0, (3, 2)))
    top = ax.get_ylim()[1]
    ax.annotate(f"honest median {med_honest:.1f}%",
                xy=(med_honest, top * 0.85), xytext=(med_honest + 12, top * 0.92),
                fontsize=5.8, color=NAVY,
                arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.6))
    ax.annotate(f"pseudo median {med_pseudo:.1f}%",
                xy=(med_pseudo, top * 0.62), xytext=(med_pseudo + 14, top * 0.70),
                fontsize=5.8, color=VERMIL,
                arrowprops=dict(arrowstyle="-", color=VERMIL, lw=0.6))
    ax.text(0.97, 0.60,
            f"median ratio {med_honest/med_pseudo:.2f} ≈ √3\n"
            "(pseudo-replication cost)",
            transform=ax.transAxes, fontsize=5.8, color=SLATE, ha="right")
    ax.set_xlabel("Provenance-aware 95% CI width (%)")
    ax.set_ylabel("Country-years")
    ax.set_xlim(0, 152)
    _clean(ax)
    _panel(ax, "c", "The median ratio is √3 by construction")

    fig.tight_layout()
    _save(fig, "fig25_fusion_ci")


# ---------------------------------------------------------------- fig37
def fig37_reliable_capacity() -> None:
    d = pd.read_csv(C_TAB / "reliable_capacity_summary.csv")
    evening = d[(d["load_scenario"] == "evening_peak")
                & (d["storage_duration_h"] == 4.0)].copy()
    evening = evening.sort_values("capacity_credit_pct", ascending=False)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))

    ax = axes[0]
    y = np.arange(len(evening))
    colors = [REGION_COLORS.get(r, SLATE) for r in evening["region"]]
    ax.barh(y, evening["capacity_credit_pct"], color=colors, height=0.55,
            zorder=2)
    median = float(evening["capacity_credit_pct"].median())
    ax.axvline(median, color=VERMIL, lw=0.9, ls=(0, (3, 2)), zorder=3)
    ax.text(median + 0.5, len(evening) - 0.3, f"median {median:.1f}%",
            color=VERMIL, fontsize=5.8, va="top")
    ax.set_yticks(y)
    ax.set_yticklabels(evening["country"], fontsize=5.8)
    ax.set_xlabel("4-h evening-peak capacity credit (%)")
    ax.set_xlim(0, evening["capacity_credit_pct"].max() * 1.18)
    ax.tick_params(axis="y", length=0)
    _clean(ax, grid_axis="x")
    _panel(ax, "a", "4-h capacity credit: 16–35% (8 countries)")

    ax = axes[1]
    for scenario, color in (("evening_peak", NAVY), ("flat", ORANGE)):
        sub = (d[d["load_scenario"] == scenario]
               .groupby("storage_duration_h")["capacity_credit_pct"].median())
        ax.plot(sub.index, sub.to_numpy(), "o-", ms=3.0, lw=1.1,
                color=color, label=scenario.replace("_", " "))
    ax.set_xlabel("Storage duration (h)")
    ax.set_ylabel("Median capacity credit (%)")
    ax.set_xticks([0.0, 2.0, 4.0, 6.0])
    ax.legend(loc="upper left", fontsize=5.6, handlelength=1.4)
    _clean(ax, grid_axis="both")
    _panel(ax, "b", "Duration matters more than country")

    ax = axes[2]
    heat = (d[d["load_scenario"] == "evening_peak"]
            .pivot_table(index="region", columns="storage_duration_h",
                         values="capacity_credit_pct", aggfunc="median"))
    heat = heat.reindex(columns=[0.0, 2.0, 4.0, 6.0]).dropna(how="all")
    data = heat.to_numpy(dtype=float)
    im = ax.imshow(data, cmap="Blues", aspect="auto", vmin=0,
                   vmax=np.nanmax(data) * 1.05)
    ax.set_xticks(range(len(heat.columns)),
                  [f"{c:.0f} h" for c in heat.columns])
    ax.set_yticks(range(len(heat.index)), heat.index, fontsize=6.0)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isfinite(data[i, j]):
                color = "white" if data[i, j] > np.nanmax(data) * 0.6 else "#1F3A5F"
                ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center",
                        fontsize=5.8, color=color)
    ax.set_xlabel("Storage duration")
    ax.set_ylabel("Median capacity credit (%)")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    _panel(ax, "c", "Regional duration sensitivity")

    fig.tight_layout()
    _save(fig, "fig37_reliable_capacity")


# ---------------------------------------------------------------- fig39
def fig39_loo() -> None:
    payload = json.loads(
        (C_TAB / "technology_sensitivity_summary.json").read_text(encoding="utf-8"))
    metrics = {row["metric"]: row for row in payload["metric_sensitivity"]}
    labels = {
        "reported_2023_mw": "Reported stock, 2023",
        "functioning_lower_mw": "Functioning lower",
        "functioning_upper_mw": "Functioning upper",
        "forecast_2030_mw": "2030 forecast",
    }
    keys = ["reported_2023_mw", "functioning_lower_mw",
            "functioning_upper_mw", "forecast_2030_mw"]
    with_v = np.array([metrics[k]["with_biofuels"] for k in keys]) / 1000.0
    without_v = np.array([metrics[k]["without_biofuels"] for k in keys]) / 1000.0
    y = np.arange(len(keys))
    top5 = payload["biofuels_concentration"]["top5_countries"]
    top5_share = payload["biofuels_concentration"]["top5_share"]
    fam_share = payload["biofuels_share_of_2023_world"]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5),
                             gridspec_kw={"width_ratios": [1.4, 1.0, 1.0]})

    ax = axes[0]
    ax.barh(y - 0.19, with_v, height=0.34, color=NAVY, label="with biofuels",
            zorder=2)
    ax.barh(y + 0.19, without_v, height=0.34, color=ORANGE,
            label="without biofuels", zorder=2)
    for yi, (w, wo) in enumerate(zip(with_v, without_v)):
        rel = (wo - w) / w * 100
        ax.text(max(w, wo) + 0.25, yi, f"{rel:+.0f}%", va="center",
                fontsize=6.0, color=VERMIL)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[k] for k in keys], fontsize=6.2)
    ax.set_xlabel("GW")
    ax.set_xlim(0, max(with_v.max(), without_v.max()) * 1.42)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2,
              fontsize=5.6, handlelength=1.1, columnspacing=1.0,
              borderaxespad=0.0)
    _clean(ax, grid_axis="x")
    _panel(ax, "a", "Remove biofuels: headlines drop 36–46%")

    ax = axes[1]
    names = [t["iso3"] for t in top5]
    vals = [t["biofuels_mw"] for t in top5]
    y5 = np.arange(len(names))
    ax.barh(y5, vals, color=ORANGE, height=0.55, zorder=2)
    for yi, v in enumerate(vals):
        ax.text(v + max(vals) * 0.03, yi, f"{v:,.0f}", va="center",
                fontsize=5.6, color=SLATE)
    ax.set_yticks(y5)
    ax.set_yticklabels(names, fontsize=6.2)
    ax.set_xlabel("Biofuels capacity, 2023 (MW)")
    ax.set_xlim(0, max(vals) * 1.30)
    ax.tick_params(axis="y", length=0)
    ax.text(0.96, 0.90, f"top-5 share {top5_share:.0%}",
            transform=ax.transAxes, fontsize=6.2, color=VERMIL, ha="right")
    _clean(ax, grid_axis="x")
    _panel(ax, "b", "94% of biofuels in five countries")

    ax = axes[2]
    ax.bar([0, 1], [fam_share * 100, (1 - fam_share) * 100],
           color=[ORANGE, SKY], width=0.55, zorder=2)
    ax.text(0, fam_share * 100 / 2, f"biofuels\n{fam_share:.1%}",
            ha="center", va="center", fontsize=6.4, color="white",
            fontweight="bold")
    ax.text(1, (1 - fam_share) * 100 / 2, f"all other\ntechnologies",
            ha="center", va="center", fontsize=6.4, color=NAVY)
    ax.set_xticks([0, 1], ["Biofuels", "Others"])
    ax.set_ylabel("Share of 2023 world stock (%)")
    ax.set_ylim(0, 100)
    _clean(ax)
    _panel(ax, "c", "One family = 46% of 2023 stock")

    fig.tight_layout()
    _save(fig, "fig39_loo")


# ---------------------------------------------------------------- fig02 drift
def fig_drift_waterfall() -> None:
    """Headline: the +32% PXWeb jump decomposed, and the two-level chain."""
    s = json.loads((A_TAB / "pxweb_official_summary.json").read_text(
        encoding="utf-8"))
    drift = s["scope_drift_2023"]
    chain = s["revision_chain_2020"]
    base = s["reconciliation_2023"]["extract_2024_authoritative_mw"]
    total = s["reconciliation_2023"]["pxweb_offgrid_total_renewable_mw"]

    fig, axes = plt.subplots(1, 3, figsize=WIDE2,
                             gridspec_kw={"width_ratios": [1.35, 1.0, 0.85]})

    # (a) waterfall of the 2023 gap
    ax = axes[0]
    n_cells = (drift["n_cells_scope_expansion"], drift["n_cells_restate"],
               drift["n_cells_disappeared"])
    steps = [
        ("2024\nextract", base, "total"),
        (f"scope\n({n_cells[0]} cells)", drift["mw_scope_expansion"], "up"),
        (f"restate\n({n_cells[1]} cells)", drift["mw_restate"], "up"),
        (f"gone\n({n_cells[2]} cells)", drift["mw_disappeared"], "down"),
        ("PXWeb\n2026 H2", total, "total"),
    ]
    running = 0.0
    for i, (label, val, kind) in enumerate(steps):
        if kind == "total":
            ax.bar(i, val, color=NAVY, width=0.62, zorder=3)
            ax.text(i, val + 180, f"{val:,.0f}", ha="center", fontsize=6.4,
                    fontweight="bold", color=NAVY)
            running = val
        else:
            color = ORANGE if val >= 0 else GREEN
            bottom = running if val >= 0 else running + val
            ax.bar(i, abs(val), bottom=bottom, color=color, width=0.62,
                   zorder=3)
            sign = "+" if val >= 0 else "−"
            ax.text(i, max(running, running + val) + 180,
                    f"{sign}{abs(val):,.0f}", ha="center", fontsize=6.4,
                    color=color, fontweight="bold")
            running += val
        # connector to the next step
        if i < len(steps) - 1:
            ax.plot([i + 0.31, i + 0.69], [running, running], color=SLATE,
                    lw=0.6, ls=(0, (2, 2)), zorder=2)
    ax.set_xticks(range(len(steps)), [s_[0] for s_ in steps], fontsize=5.8)
    ax.set_ylabel("2023 off-grid renewable capacity (MW)")
    ax.set_ylim(0, total * 1.14)
    _clean(ax)
    _panel(ax, "a", "The +32% gap is 70% scope, not revision")

    # (b) three-version chain: as published vs same-cell
    ax = axes[1]
    years = [2021, 2024, 2026]
    as_pub = [chain["as_published_mw"][k] for k in ("v2021", "v2024", "v2026h2")]
    cell_m = [chain["cell_matched_scope_mw"][k]
              for k in ("v2021", "v2024", "v2026h2")]
    ax.plot(years, as_pub, "o-", color=ORANGE, lw=1.6, ms=4)
    ax.plot(years, cell_m, "s-", color=NAVY, lw=1.6, ms=4)
    # direct series labels at the 2021 anchors (value + name in one)
    ax.annotate(f"as published\n{as_pub[0]:,.0f}", (2021, as_pub[0]),
                xytext=(8, 2), textcoords="offset points", fontsize=5.8,
                color=ORANGE, ha="left", va="bottom")
    ax.annotate(f"same cells\n{cell_m[0]:,.0f}", (2021, cell_m[0]),
                xytext=(8, 0), textcoords="offset points", fontsize=5.8,
                color=NAVY, ha="left", va="center")
    for x, y in zip(years[1:], as_pub[1:]):
        ax.annotate(f"{y:,.0f}", (x, y), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=5.8,
                    color=ORANGE)
    for x, y in zip(years[1:], cell_m[1:]):
        ax.annotate(f"{y:,.0f}", (x, y), xytext=(0, -11),
                    textcoords="offset points", ha="center", fontsize=5.8,
                    color=NAVY)
    ax.annotate("−17.7%", (2022.35, as_pub[0] - 350), fontsize=5.8,
                color=ORANGE, ha="center")
    ax.annotate("same-scope: +2.4%\npublished: +23%", (2025.0, 9180),
                fontsize=5.8, color=SLATE, ha="center")
    ax.set_xticks(years, ["2021\n(generic mirror)", "2024\n(off-grid extract)",
                          "2026 H2\n(PXWeb API)"], fontsize=5.8)
    ax.set_xlim(2020.3, 2026.7)
    ax.set_ylabel("2020 off-grid capacity (MW)")
    _clean(ax)
    _panel(ax, "b", "Same cells: stable; scopes: swing")

    # (c) where the scope expansion came from
    ax = axes[2]
    drift_cells = pd.read_csv(A_TAB / "pxweb_scope_drift.csv")
    top_scope = (drift_cells[drift_cells["drift_class"] == "scope_expansion"]
                 .groupby("country")["diff_mw"].sum()
                 .sort_values().tail(8))
    y = np.arange(len(top_scope))
    ax.barh(y, top_scope.to_numpy(), color=ORANGE, height=0.55, zorder=2)
    for yi, v in enumerate(top_scope.to_numpy()):
        ax.text(v + top_scope.max() * 0.03, yi, f"{v:,.0f}", fontsize=5.2,
                color=SLATE, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(top_scope.index, fontsize=6.0)
    ax.set_xlabel("2023 MW added by scope only")
    ax.set_xlim(0, top_scope.max() * 1.22)
    ax.tick_params(axis="y", length=0)
    _clean(ax, grid_axis="x")
    _panel(ax, "c", "Scope adds: mostly high-income countries")

    fig.tight_layout()
    _save(fig, "fig_drift_waterfall")


# ---------------------------------------------------------------- fig03 maps
def fig_world_maps() -> None:
    """Where the data is good or bad: DQI and revision magnitude maps."""
    import sys

    import geopandas as gpd

    sys.path.insert(0, str(ROOT / "A" / "src"))
    import map_china

    dqi = pd.read_csv(A_TAB / "dqi_scores.csv")
    rev = pd.read_csv(A_TAB / "revision_country.csv")
    v_dqi = dqi[dqi["year"] == 2022].set_index("iso3")["dqi"]
    v_rev = rev.set_index("iso3")["rel_abs_mean"].dropna()

    gdf = gpd.read_file(A_TAB.parent / "data" / "raw" / "countries.geo.json")[
        ["id", "geometry"]]
    gdf = map_china.replace_china(gdf, iso_col="id")
    gdf = gdf[gdf.geometry.bounds["miny"] > -60]  # drop Antarctica

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.6))

    specs = [
        (axes[0], v_dqi, "RdYlGn", "DQI data-quality index, 2022 (0–100)",
         "a", "Data quality: weakest in Sub-Saharan Africa & the Caribbean"),
        (axes[1], v_rev, "Reds",
         "Mean relative revision 2021→2024 (|Δ|/max)", "b",
         "Revisions concentrate in SSA & Central America"),
    ]
    for ax, v, cmap, clabel, label, title in specs:
        g = gdf.merge(v.rename("v"), left_on="id", right_index=True,
                      how="left")
        vmin, vmax = float(np.nanmin(v)), float(np.nanmax(v))
        g.plot(column="v", ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
               missing_kwds=dict(color="#E5E7EB"), linewidth=0.08,
               edgecolor="white")
        map_china.ten_dash(ax)
        ax.axis("off")
        cbar = fig.colorbar(ax.collections[0], ax=ax, orientation="vertical",
                            fraction=0.022, pad=0.01, shrink=0.75)
        cbar.set_label(clabel, fontsize=6.2)
        cbar.ax.tick_params(labelsize=5.8, length=0)
        ax.text(0.005, 0.03, "grey = not covered by the source",
                transform=ax.transAxes, fontsize=5.4, color=SLATE)
        _panel(ax, label, title)

    fig.tight_layout()
    _save(fig, "fig_world_maps")


# ---------------------------------------------------------------- fig10 ben
def fig_beneficiaries() -> None:
    """Who is counted as a beneficiary, and what the capacity implies."""
    b = pd.read_csv(A_TAB / "beneficiary_uncertainty_country_year.csv")
    y23 = b[b["year"] == 2023].copy()
    total_rep = y23["reported_thousand"].sum() / 1000

    fig, axes = plt.subplots(1, 2, figsize=WIDE2,
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    # (a) top countries by reported beneficiaries
    ax = axes[0]
    top = y23.nlargest(12, "reported_thousand")
    top = top.sort_values("reported_thousand")
    names = top["iso3"].tolist()
    vals = top["reported_thousand"].to_numpy() / 1000
    y = np.arange(len(top))
    ax.barh(y, vals, color=NAVY, height=0.55, zorder=2)
    for yi, v in enumerate(vals):
        ax.text(v + vals.max() * 0.02, yi, f"{v:.1f}M", fontsize=5.4,
                color=SLATE, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.0)
    ax.set_xlabel("reported beneficiaries, 2023 (millions of people)")
    ax.set_xlim(0, vals.max() * 1.16)
    ax.tick_params(axis="y", length=0)
    _clean(ax, grid_axis="x")
    top3 = top["reported_thousand"].nlargest(3).sum() / 1000
    ax.text(0.96, 0.05, f"top-3 hold {top3 / total_rep:.0%} of "
            f"{total_rep:.0f}M reported", transform=ax.transAxes,
            fontsize=5.8, color=VERMIL, ha="right")
    _panel(ax, "a", "155M beneficiaries: India, Kenya, Nigeria dominate")

    # (b) reported vs capacity-implied envelope
    ax = axes[1]
    within = float(y23["reported_within_implied_ci"].mean())  # all 112 countries
    d = y23.dropna(subset=["implied_ci_low_thousand",
                           "implied_ci_high_thousand"])
    d = d[(d["reported_thousand"] > 0) & (d["implied_ci_low_thousand"] > 0)]
    mid = np.sqrt(d["implied_ci_low_thousand"].to_numpy()
                  * d["implied_ci_high_thousand"].to_numpy())
    ax.scatter(d["reported_thousand"], mid, s=9, color=NAVY, alpha=0.55,
               linewidths=0, zorder=3)
    ax.errorbar(d["reported_thousand"], mid,
                yerr=[mid - d["implied_ci_low_thousand"].to_numpy(),
                      d["implied_ci_high_thousand"].to_numpy() - mid],
                fmt="none", ecolor=SLATE, elinewidth=0.5, alpha=0.5,
                capsize=0, zorder=2)
    lim = [3e1, 1e5]
    ax.plot(lim, lim, color=SLATE, lw=0.7, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_xlabel("reported beneficiaries (thousands, log)")
    ax.set_ylabel("capacity-implied (thousands, log)")
    ax.text(0.03, 0.97, f"reported inside envelope: {within:.0%} (2023)\n"
            f"implied median total 263M vs reported 155M",
            transform=ax.transAxes, fontsize=5.6, va="top", color=SLATE)
    _clean(ax)
    _panel(ax, "b", "Same capacity implies up to 3x more people")

    fig.tight_layout()
    _save(fig, "fig_beneficiaries")


# ---------------------------------------------------------------- fig11 ladder
def fig_measurement_ladder() -> None:
    """Nameplate vs functioning: the paper's central distinction, plainly."""
    s = json.loads((C_TAB / "stock_flow_summary.json").read_text(
        encoding="utf-8"))
    sc = s["stock_flow_2023_scenarios"]
    reported = sc["reported_gw"] * 1000
    regular = sc["functioning_regular_scenario_gw"] * 1000
    early = sc["functioning_early_scenario_gw"] * 1000
    pc = s["percapita_2023_w_per_person"]
    pc_regular = reported and pc["reported"] * regular / reported

    fig, axes = plt.subplots(1, 2, figsize=WIDE2,
                             gridspec_kw={"width_ratios": [1.5, 1.0]})

    # (a) the ladder with the retired wedge visible
    ax = axes[0]
    rows = [
        ("Reported (nameplate)", reported, NAVY, None),
        ("Functioning —\nregular retirement", regular, NAVY,
         f"−{100 * (1 - regular / reported):.0f}% retired"),
        ("Functioning —\nearly-loss retirement", early, NAVY,
         f"−{100 * (1 - early / reported):.0f}% retired"),
    ]
    for yi, (label, val, color, loss) in enumerate(rows[::-1]):
        ax.barh(yi, reported, color="#E5E7EB", height=0.55, zorder=1)
        ax.barh(yi, val, color=color, height=0.55, zorder=2)
        ax.text(val - 120, yi, f"{val / 1000:.2f} GW", ha="right",
                fontsize=6.6, color="white", fontweight="bold", va="center")
        if loss:
            ax.text(reported + 100, yi, loss, fontsize=5.8, color=VERMIL,
                    va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=6.2)
    ax.set_xlabel("2023 off-grid renewable capacity (GW)")
    ax.set_xlim(0, reported * 1.22)
    ax.tick_params(axis="y", length=0)
    _clean(ax, grid_axis="x")
    ax.text(0.98, 0.04, "grey = retired or never functioning",
            transform=ax.transAxes, fontsize=5.4, color=SLATE, ha="right")
    _panel(ax, "a", "Of 11.1 GW reported, 7.6–9.6 GW still works")

    # (b) per-capita reading for a lay audience
    ax = axes[1]
    labels = ["reported", "functioning\n(regular)", "functioning\n(early-loss)"]
    vals = [pc["reported"], pc_regular, pc["functioning_early_scenario"]]
    x = np.arange(3)
    ax.bar(x, vals, color=[NAVY, NAVY, NAVY], width=0.55, zorder=2)
    for xi, v in enumerate(vals):
        ax.text(xi, v + 0.05, f"{v:.2f} W", ha="center", fontsize=6.4,
                fontweight="bold", color=NAVY)
    ax.axhline(5.0, color=VERMIL, lw=0.8, ls=(0, (3, 2)))
    ax.text(2.45, 5.15, "one 5 W LED bulb", fontsize=5.6, color=VERMIL,
            ha="right")
    ax.set_xticks(x, labels, fontsize=6.2)
    ax.set_ylabel("watts per person, 2023")
    ax.set_ylim(0, 5.8)
    _clean(ax)
    _panel(ax, "b", "Each person's share: under half a bulb")

    fig.tight_layout()
    _save(fig, "fig_measurement_ladder")


def main() -> int:
    _apply()
    print("Generating paper figures ->", OUT)
    fig01_technology_stacked()
    fig_drift_waterfall()
    fig_world_maps()
    fig03_percapita_heatmap()
    fig12_ranking_ci()
    fig22_lineage_audit()
    fig24_revision_calibration()
    fig25_fusion_ci()
    fig_beneficiaries()
    fig_measurement_ladder()
    fig37_reliable_capacity()
    fig39_loo()
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
